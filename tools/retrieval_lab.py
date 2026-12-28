#!/usr/bin/env python3
"""Compare full inputs to indexed snippets on cold prompts, including the work of the retriever.

The source IDs, lookup policy and references are separate. The index never sees a grader, hidden answer or result.
"""
import argparse
import json
from pathlib import Path
import time
from urllib.parse import urlsplit
import uuid

import cache_parity
import client
import context_select
import prefill_quality as pq
import qualification_cases as fixtures
import quality_cases as qc
import quality_lab as lab
from receipts import write_receipt


def problems():
    yield from fixtures.source_questions()
    # Repository extracts with similar names and a call from another module.
    libraries = {f'worker_{i}.py':f'def convert_{i}(seconds):\n    return seconds * {i+1}\n' for i in range(256)}
    libraries.update({'timeout.py':'from units import factor\n\ndef expiry_ms(seconds):\n    return seconds * factor + 200\n',
                      'units.py':'factor = 1000\n', 'obsolete.py':'# Expired contract\nold_factor = 10\n'})
    yield 'repo-join', libraries, ('In timeout.py, what integer does expiry_ms(12) return? Trace factor to units.py. '
                                   'Reply only with JSON, integer field result.'), {'result':12200}
    records = {f'page-{n}':f'No updates to report on shelf {n}.\n'+qc.hay(180,1330+n,[]) for n in range(1,13)}
    records['page-1']='The revised crate BX-209 contains 36 parts.'
    records['page-6']='Superseded: BX-209 once held 39 parts. The new report supersedes this.'
    records['page-12']='There are 4 revised BX-209 crates.'
    yield 'pages', records, 'Return the revised total parts for BX-209 as JSON with integer key parts.', {'parts':144}
    bilingual = {f'page-{i}':f'Record {i}. '+qc.hay(150, 5820+i, []) for i in range(60)}
    bilingual['page-19']='The last passenger train departs the station at 22:35.'
    bilingual['page-32']='The last departure of the airport bus is at 21:10.'
    yield 'semantic', bilingual, 'Когда со станции уходит последний пассажирский поезд? Только JSON, поле time в формате HH:MM.', {'time':'22:35'}


# Public response contracts only, independent of all answer values.
FIELDS = {'shipping':'bay pieces', 'maintenance':'board hours', 'catalogue':'count total',
          'controls':'cluster threads', 'repo-join':'result', 'pages':'parts', 'semantic':'time'}


def compare(ask, sources, question, expected, mode, budget, encoder, fields=None):
    start = time.monotonic()
    if mode=='full':
        text='\n\n'.join(f'[{name}]\n{content}' for name,content in sources.items())
        fallback=False
        citations=[]
    else:
        selected=context_select.select(sources,question,budget=budget,embed=encoder if mode=='semantic' else None)
        text, fallback, citations=selected.text, selected.fallback, selected.citations
        context_select.verify(selected, sources)
    began=time.monotonic()
    prompt=[{'role':'user','content':text+'\n\n'+question}]
    try:
        opts = {}
        if fields:
            properties = {k:{'type':'string' if k in ('board','cluster','time') else 'integer'} for k in fields.split()}
            schema = {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}
            opts['response_format'] = lab.constrained('lookup',schema)
        r=ask(prompt,max_tokens=240,**opts)
        reason=qc.json_grader(expected)(r.content,r.tool_calls) if r.finish_reason=='stop' else 'bad-finish'
    except lab.Truncated:
        reason='truncated'
    return {'method':mode,'seed':None,'correct':reason is None,'reason':reason,'selected_chars':len(text),
            'fallback':fallback, 'citations':len(citations), 'lookup_s':began-start,'elapsed_s':time.monotonic()-start}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--embedding-model',type=Path)
    p.add_argument('--budget',type=int,default=12000)
    p.add_argument('--structured',action='store_true',help='apply the same public JSON schema to all arms')
    p.add_argument('--reserve',type=int,choices=(0,2050),default=0)
    a=p.parse_args(argv)
    if urlsplit(client.API_URL).hostname not in ('127.0.0.1','localhost','::1') or cache_parity.funded()!=0:
        p.error('use a cold dedicated loopback server')
    identity=pq.preflight()
    if a.reserve:
        lab.check_reserve()
    modes=['full','index']
    encoder=None
    init=time.monotonic()
    if a.embedding_model:
        from local_models import Embedder
        encoder=Embedder(a.embedding_model)
        modes.append('semantic')
    rows=[]
    doc={'schema':'retrieval-lab-v1','id':uuid.uuid4().hex,**identity,'budget':a.budget,'results':rows,
         'encoder_init_s':time.monotonic()-init, 'structured':a.structured}
    for index,(title,sources,question,expected) in enumerate(problems()):
        shift=index%len(modes)
        for mode in modes[shift:]+modes[:shift]:
            trial=lab.Trial('balanced',None,reserve=a.reserve)
            row=compare(trial.ask,sources,question,expected,mode,a.budget,encoder,FIELDS[title] if a.structured else None)
            rows.append(dict(row,id=title,requests=trial.requests,source_sha256=pq.sha(sources)))
            print(title,mode,trial.requests[0]['prompt'],row['reason'] or 'pass',row['fallback'],flush=True)
    doc['summary']=lab.summarize(rows)
    write_receipt(a.receipt,doc)
    print(json.dumps(doc['summary']))
    return client.PASS


if __name__=='__main__':
    client.run(main)
