"""Install pinned Linux arm64 tool assets into private project directories."""

import hashlib
import http.client
import os
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from urllib.parse import urlsplit


@dataclass(frozen=True)
class _Asset:
    url: str
    sha256: str
    max_bytes: int
    max_extracted: int

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


_MIB = 1024 * 1024
_TARGET = "aarch64-unknown-linux-gnu"
_UV_DIR = f"uv-{_TARGET}"
_RUST_DIR = f"rust-1.100.1-{_TARGET}"
_FLARE = _Asset(
    "https://github.com/NVIDIA/hyperflare-inference/releases/download/v0.7.7/flare-linux-arm64.tgz",
    "b87f314ceacc53db98f776704edd89122d93cc24e92825dfc4e45ce2d3357484",
    512 * _MIB,
    1024 * _MIB,
)
_UV = _Asset(
    f"https://github.com/astral-sh/uv/releases/download/0.13.6/{_UV_DIR}.tar.gz",
    "229e194255c7958d86d56e8790d969a6f74736592133f0dfd0076f754c642c1d",
    64 * _MIB,
    128 * _MIB,
)
_RUST = _Asset(
    f"https://static.rust-lang.org/dist/{_RUST_DIR}.tar.xz",
    "480fe52727ce7372f0b2597c24e462bb3f25d1dc534a05c3e003cf7254e69153",
    512 * _MIB,
    2048 * _MIB,
)
_HOSTS = {"github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com", "static.rust-lang.org"}


class _AssetRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if (target.scheme != "https" or target.hostname not in _HOSTS
                or target.username is not None or target.port not in (None, 443)):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# Use urllib's normal certificate and hostname verification, without ambient proxy credentials.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _AssetRedirect())


def _download(asset: _Asset, target: BinaryIO) -> None:
    digest = hashlib.sha256()
    remaining = asset.max_bytes
    try:
        with _OPENER.open(asset.url, timeout=60) as response:
            if response.status != 200:
                raise RuntimeError(f"{asset.filename}: HTTP {response.status}, expected the whole asset")
            while chunk := response.read(min(_MIB, remaining + 1)):
                remaining -= len(chunk)
                if remaining < 0:
                    raise RuntimeError(f"{asset.filename}: download size exceeds {asset.max_bytes} bytes")
                digest.update(chunk)
                target.write(chunk)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise RuntimeError(f"{asset.filename}: HTTP {exc.code}") from None
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise RuntimeError(f"{asset.filename}: download failed ({type(exc).__name__})") from None
    if digest.hexdigest() != asset.sha256:
        raise RuntimeError(f"{asset.filename}: SHA-256 mismatch")
    target.seek(0)


def _unpack(root: Path, asset: _Asset, dest: Path, prefixes: tuple[str, ...] = (".",),
            *, skip: tuple[str, ...] = ()) -> None:
    archive_prefixes = tuple(PurePosixPath(prefix) for prefix in prefixes)
    remaining = asset.max_extracted
    with tempfile.TemporaryFile(dir=root) as download:
        _download(asset, download)
        try:
            with tarfile.open(fileobj=download, mode="r|*") as archive:
                for member in archive:
                    name = PurePosixPath(member.name)
                    if name.is_absolute() or ".." in name.parts:
                        raise RuntimeError(f"{asset.filename}: unsafe archive path")
                    for prefix in archive_prefixes:
                        if name.is_relative_to(prefix):
                            relative = name.relative_to(prefix)
                            break
                    else:
                        continue
                    if relative.as_posix() in skip:
                        continue
                    path = dest / relative
                    if member.isdir():
                        path.mkdir(mode=0o700, parents=True, exist_ok=True)
                        continue
                    # Reject links and special files rather than applying archive metadata.
                    if not member.isfile() or not relative.parts or member.size < 0:
                        raise RuntimeError(f"{asset.filename}: unsafe archive member")
                    remaining -= member.size
                    if remaining < 0:
                        raise RuntimeError(f"{asset.filename}: extracted size exceeds {asset.max_extracted} bytes")
                    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    with archive.extractfile(member) as source, path.open("xb") as target:
                        shutil.copyfileobj(source, target)
                    if member.mode & 0o100:
                        path.chmod(0o700)
        except (tarfile.TarError, EOFError) as exc:
            raise RuntimeError(f"{asset.filename}: invalid archive ({type(exc).__name__})") from None


def _executable(path: Path, asset: _Asset) -> Path:
    if not path.is_file() or not os.access(path, os.X_OK):
        raise RuntimeError(f"{asset.filename}: missing executable {path.name}")
    return path


def install_flare(root: Path) -> Path:
    """Install the pinned Flare 0.7.7 arm64 runtime and notices."""
    _unpack(root, _FLARE, root)
    return _executable(root / "flare/flare", _FLARE)


def install_build_tools(root: Path) -> None:
    """Install uv and a Rust host sysroot without executing upstream installers."""
    _unpack(root, _UV, root / "uv", (_UV_DIR,))
    _executable(root / "uv/uv", _UV)
    rust = root / "rust"
    components = tuple(f"{_RUST_DIR}/{name}" for name in ("rustc", "cargo", f"rust-std-{_TARGET}"))
    # Rust's component manifests are inputs to its installer, not payload files.
    _unpack(root, _RUST, rust, components, skip=("manifest.in",))
    _executable(rust / "bin/rustc", _RUST)
    _executable(rust / "bin/cargo", _RUST)
    if not any((rust / "lib" / "rustlib" / _TARGET / "lib").glob("libstd-*.rlib")):
        raise RuntimeError(f"{_RUST.filename}: missing host standard library")
