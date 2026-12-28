#!/usr/bin/env python3
"""Single-user disk trial for scripts/qualify.sh disk-restore. Never writes real conversations or clears a store."""
import argparse
import hashlib
from pathlib import Path
import re
import time
from urllib.parse import urlsplit
import uuid

import client
from receipts import write_receipt


def grade(state, cold, replay):
    if not all(row.get('sha') and row.get('answer') and type(row.get('cached')) is int and
               type(row.get('prompt')) is int and row['prompt'] > 0 for row in (cold, replay)):
        return client.UNCHECKED
    if cold['cached'] or any(cold[k] != replay[k] for k in ('prompt','sha','answer')):
        return client.FAIL
    n = cold['prompt']
    if (type(state.get('tokens')) is not int or state['tokens'] != n or state.get('resume_from') != 'disk'
            or type(state.get('disk_tokens')) is not int or not .9*n <= state['disk_tokens'] <= n
            or type(state.get('ram_tokens')) is not int or not 0 <= state['ram_tokens'] <= .1*n):
        return client.UNCHECKED
    return client.PASS if .9*n <= replay['cached'] <= state['disk_tokens'] else client.FAIL


def measure(body):
    r = client.chat(body['messages'], max_tokens=48, ignore_eos=True, seed=4321)
    if r.finish_reason != 'length' or r.usage.get('completion_tokens') != 48 or not r.content:
        raise client.ApiError('incomplete disk trial')
    return dict(cached=r.cached_tokens, prompt=r.prompt_tokens, sha=r.token_sha if re.fullmatch('[a-fA-F0-9]{1,64}',r.token_sha or '') else None,
                answer=hashlib.sha256(r.content.encode()).hexdigest(), prefill_s=r.prefill_seconds, wall_s=r.seconds,
                drafts=r.tensorfold.get('drafts') is True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--tokens',type=int,default=18000)
    a=p.parse_args(argv)
    if (not 4096 <= a.tokens <= 32000 or urlsplit(client.API_URL).hostname != '127.0.0.1'
            or not client.current_key() or client.settled_load()['lanes']!=1):
        p.error('use the keyed single-lane loopback disk trial and 4096–32000 tokens')
    cpt,valid=client.calibrate(client.sentence,81)
    if not valid:
        raise client.ApiError('need tokenizer')
    def body(seed):
        text = ' '.join(client.filler_units(client.sentence,a.tokens,seed,cpt))
        return client.chat_body([{'role':'user','content':text+'\nDescribe this story in detail.'}],max_tokens=48)
    sample=body(149)
    def status():
        raw=client.post_json('/v1/imprint/resume',sample,timeout=20)
        if not isinstance(raw,dict) or raw.get('disk') is not True:
            raise client.ApiError('endpoint did not confirm an enabled disk cache')
        nums = {k:raw[k] for k in ('tokens','ram_tokens','disk_tokens','disk_bytes') if type(raw.get(k)) is int}
        if raw.get('resume_from') in ('disk','ram','none'):
            nums['resume_from']=raw['resume_from']
        return nums
    initial=status()
    if initial.get('resume_from')!='none':
        raise client.ApiError('use a fresh trial server')
    cold=measure(sample)
    deadline=time.monotonic()+10
    state=status()
    while state.get('disk_tokens',0)<.9*cold['prompt'] and time.monotonic()<deadline:
        time.sleep(.2)
        state=status()
    pressure=measure(body(567))
    after=status()
    replay=measure(sample)
    verdict=grade(after,cold,replay)
    write_receipt(a.receipt,dict(schema='restore-trial-v1',trial=uuid.uuid4().hex,initial=initial,cold=cold,
                                saved=state,pressure=pressure,after=after,replay=replay,verdict=verdict))
    print('RAM/disk/cached:',after.get('ram_tokens'),after.get('disk_tokens'),replay['cached'])
    return verdict


if __name__=='__main__':
    client.run(main)
