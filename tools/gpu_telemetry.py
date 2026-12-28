"""Advisory GPU clock, temperature and power telemetry for single-stream ratchet trials.

A sampler thread queries `nvidia-smi` at low frequency, only while a measured request is open, never in the timed
path (opening and closing a window take a lock the sampler holds only for bookkeeping, never during a query). It
reports per-window count, min, max and mean of each sensor, or says why it is unavailable. It is evidence for reading
a comparison, never a gate: nothing here changes a decision, and no raw tool output or error text is kept.

Row schema (one `gpu` object per ratchet row; rows written before this existed simply lack it):
  {"source": "nvidia-smi", "available": true, "samples": N, "interval_s": 0.5,
   "clock_mhz": F, "temperature_c": F, "power_w": F}        F = {"count": n, "min": x, "max": x, "mean": x}
  {"source": "nvidia-smi", "available": false, "reason": R}
A sensor nvidia-smi reports as unsupported has F = {"count": 0, "min": null, "max": null, "mean": null}.
"""
import contextlib
import ipaddress
import math
import shutil
import subprocess
import threading
import urllib.parse

INTERVAL_S = 0.5
QUERY = 'clocks.current.graphics,temperature.gpu,power.draw'
FIELDS = ('clock_mhz', 'temperature_c', 'power_w')


class Unavailable(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def unavailable(reason):
    return {'source': 'nvidia-smi', 'available': False, 'reason': reason}


def is_local(url):
    host = urllib.parse.urlparse(url).hostname
    if not host:
        return False
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def number(text):
    try:
        value = float(text)
    except ValueError:
        return None  # "[N/A]", "[Not Supported]", ""
    return value if math.isfinite(value) and value >= 0 else None


def query(timeout=2.0):
    """One reading (clock MHz, temperature C, power W; None for an unsupported sensor) from the only GPU."""
    exe = shutil.which('nvidia-smi')
    if not exe:
        raise Unavailable('nvidia-smi-missing')
    try:
        done = subprocess.run([exe, f'--query-gpu={QUERY}', '--format=csv,noheader,nounits'], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=timeout)
    except (OSError, UnicodeError, subprocess.SubprocessError):
        raise Unavailable('query-failed') from None
    lines = [line for line in done.stdout.splitlines() if line.strip()] if done.returncode == 0 else []
    if len(lines) > 1:
        raise Unavailable('multiple-gpus')  # one reading cannot be attributed to a server on one of several GPUs
    parts = [p.strip() for p in lines[0].split(',')] if lines else []
    if len(parts) != len(FIELDS):
        raise Unavailable('query-failed')
    values = tuple(number(p) for p in parts)
    if all(v is None for v in values):
        raise Unavailable('sensor-unavailable')
    return values


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return {'count': 0, 'min': None, 'max': None, 'mean': None}
    low, high = min(values), max(values)
    return {'count': len(values), 'min': low, 'max': high, 'mean': low if low == high else sum(values) / len(values)}


def summarize(samples, reason, interval=INTERVAL_S):
    if not samples:
        return unavailable(reason or 'no-samples')
    return {'source': 'nvidia-smi', 'available': True, 'samples': len(samples), 'interval_s': interval,
            **{name: stats(s[i] for s in samples) for i, name in enumerate(FIELDS)}}


class Sampler:
    """Samples while a window is open. `reason` names why nothing is measured; when set, windows are no-ops."""

    def __init__(self, url, interval=INTERVAL_S, read=None):
        self.interval, self.read, self.reason = interval, read or query, None
        self._cond = threading.Condition()
        self._gen, self._open, self._closed = 0, False, False
        self._samples, self._failure = [], None
        self._thread = None
        if not is_local(url):
            self.reason = 'remote-server'  # a GPU on this host says nothing about a server elsewhere
            return
        try:
            self.read()  # outside any timed path: finds a missing tool, a second GPU or an unsupported sensor
        except Unavailable as exc:
            self.reason = exc.reason
            return
        self._thread = threading.Thread(target=self._loop, name='gpu-telemetry')
        self._thread.start()

    def _loop(self):
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._open or self._closed)
                if self._closed:
                    return
                gen = self._gen
                # the first reading comes one interval after the request starts, not while the GPU is still idle
                self._cond.wait_for(lambda: self._closed or self._gen != gen, self.interval)
                if self._closed:
                    return
                if self._gen != gen:
                    continue
            try:
                sample, failure = self.read(), None
            except Unavailable as exc:
                sample, failure = None, exc.reason
            with self._cond:
                if self._gen == gen:  # the request is still the one this reading started in
                    if sample:
                        self._samples.append(sample)
                    else:
                        self._failure = failure

    @contextlib.contextmanager
    def window(self):
        """Yields a dict that holds the window's `gpu` object once the block ends; never waits on a sensor."""
        holder = {}
        if self.reason:
            holder['gpu'] = unavailable(self.reason)
            yield holder
            return
        with self._cond:
            self._gen += 1
            self._open, self._samples, self._failure = True, [], None
            self._cond.notify_all()
        try:
            yield holder
        finally:
            with self._cond:
                self._gen += 1
                self._open = False
                samples, failure = self._samples, self._failure
                self._samples = []
                self._cond.notify_all()
            holder['gpu'] = summarize(samples, failure, self.interval)

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._thread:
            self._thread.join()  # outside all measured requests; don't leave a query running into the next trial


def parse(gpu):
    """The summary of a row's gpu object, or None for a legacy row, an unavailable one or a malformed one."""
    if type(gpu) is not dict or gpu.get('available') is not True or gpu.get('source') != 'nvidia-smi':
        return None
    samples = gpu.get('samples')
    if type(samples) is not int or not 0 < samples <= 2**31:
        return None
    readings = 0
    for name in FIELDS:
        f = gpu.get(name)
        if type(f) is not dict or type(f.get('count')) is not int or not 0 <= f['count'] <= samples:
            return None
        if f['count']:
            if any(type(f.get(k)) not in (int, float) or not 0 <= f[k] < math.inf for k in ('min', 'max', 'mean')):
                return None
            if not f['min'] <= f['mean'] <= f['max']:
                return None
            readings += f['count']
    return gpu if readings >= samples else None


def merge(gpus):
    """Coverage and combined per-sensor range of many rows' gpu objects (sample-weighted mean)."""
    out = {'rows': len(gpus), 'rows_with_samples': 0, 'samples': 0}
    parsed = [p for p in map(parse, gpus) if p is not None]
    out['rows_with_samples'] = len(parsed)
    out['samples'] = sum(p['samples'] for p in parsed)
    for name in FIELDS:
        parts = [p[name] for p in parsed if p[name]['count']]
        count = sum(f['count'] for f in parts)
        out[name] = ({'count': count, 'min': min(f['min'] for f in parts), 'max': max(f['max'] for f in parts),
                      'mean': round(sum(f['mean'] * f['count'] for f in parts) / count, 3)} if count else
                     {'count': 0, 'min': None, 'max': None, 'mean': None})
    return out


def comparable(a, b):
    """Per sensor, the range both arms were measured in (None when an arm has no readings or the ranges are disjoint)."""
    out = {}
    for name in FIELDS:
        x, y = a[name], b[name]
        lo = max(x['min'], y['min']) if x['count'] and y['count'] else None
        hi = min(x['max'], y['max']) if lo is not None else None
        out[name] = {'min': lo, 'max': hi} if lo is not None and lo <= hi else None
    return out
