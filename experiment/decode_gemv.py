#!/usr/bin/env python3
"""Decode GEMV only: no Prefill and no host-computed intermediate injection."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from program import Program
from run import ROOT, run_prepared
from audit_architecture import audit


def make_program(k=128,n=16384,managers=1,mapping='parallel_n_prefetch',tu_limit=64,seed=11,gemv_pipeline=False,gemv_coalesce=False):
    if k<=0 or n<=0:raise ValueError('K and N must be positive')
    p=Program(managers=managers,decode_mapping=mapping,decode_tu_limit=tu_limit,seed=seed,gemv_pipeline=gemv_pipeline,gemv_coalesce=gemv_coalesce)
    p.config.update(workload='decode_gemv_only',gemv_k=k,gemv_n=n,requests=1)
    # Only one request's vector and weight matrix are initialized. All output
    # bytes remain zero until the timed TU/TE path computes them.
    a=p.allocate(1,k,'x',p.rng.uniform(-.125,.125,(1,k)))
    b=p.allocate(k,n,'weight',p.rng.uniform(-.125,.125,(k,n)))
    p.mode=1;p.step=1
    switch=[0]*40;switch[:4]=[p.wave,0,1,7];p.tasks.append(switch);p.wave+=1
    p.gemm(a,b,'y')
    return p


def validate_gemv(path):
    path=Path(path)
    manifest=json.loads((path/'manifest.json').read_text());config=manifest['config']
    actual=(path/'output.bin').read_bytes();expected=(path/'golden.bin').read_bytes()
    if actual!=expected:raise AssertionError('GEMV output or untouched HBM bytes differ from independent FP16 oracle')
    trace=list(csv.DictReader((path/'trace.csv').open()))
    if not trace or any(t['mode']!='1' or t['kind']!='1' for t in trace):
        raise AssertionError('GEMV-only run included non-Decode/GEMV work')
    rows=[]
    for t in trace:
        tus=int(t['tu_group_max']) if int(t['decode_parallel_n']) else 1
        if int(t['decode_parallel_n']):
            wanted=(1<<tus)-1
            if int(t['tu_launch_mask'])!=wanted or int(t['tu_completion_mask'])!=wanted:
                raise AssertionError('Actual TU launch/completion IDs differ from mapping')
        rows.append(dict(worker=int(t['worker']),wave=int(t['wave']),tus=tus,
                         tu_ids=list(range(tus)),launches=int(t['array_launches'])))
    # Verify the executed TU group widths/launch counts against task image.
    import struct
    image=(path/'program.bin').read_bytes();h=struct.unpack_from('<4Q',image)
    task_map={}
    for i in range(h[2]):
        t=struct.unpack_from('<40Q',image,32+h[3]+i*320)
        if t[3]==1:task_map[t[0],t[1]]=t
    for row in rows:
        t=task_map[row['wave'],row['worker']];want=(t[8]+63)//64
        if row['tus']!=want or row['launches']!=want*((t[9]+63)//64):
            raise AssertionError('TU execution differs from software mapping')
    start=min(int(t['start_cycle']) for t in trace);end=max(int(t['end_cycle']) for t in trace)
    events=list(csv.DictReader((path/'events.csv').open()))
    begin=int(next(e['cycle'] for e in events if e['event']=='request_begin'))
    mask={str(w):sorted({tu for row in rows if row['worker']==w for tu in row['tu_ids']})
          for w in range(config['workers'])}
    result=dict(passed=True,workload='decode_gemv_only',mapping=config['decode_mapping'],
                tu_limit=config['decode_tu_limit'],k=config['gemv_k'],n=config['gemv_n'],
                workers=config['workers'],bitwise_equal=True,architecture_audit=audit(path)['status'],
                gemv_cycles=end-start,request_cycles=end-begin,mode_switch_cycles=start-begin,
                ticks_per_cycle=1000,unit='cycle',tasks=len(rows),waves=len({r['wave'] for r in rows}),
                max_tus_per_task=max(r['tus'] for r in rows),tu_ids_per_worker=mask,
                executed_groups=rows,
                timing_note='GEMV dispatch to final manager completion, including HBM read/write ACK; request additionally includes initial Decode mode switch',
                utilization_note='TU group width and IDs are spatial allocation evidence, not time-averaged compute utilization')
    (path/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run_gemv(k=128,n=16384,managers=1,mapping='parallel_n_prefetch',tu_limit=64,seed=11,backend='real',out=None,gemv_pipeline=False,gemv_coalesce=False):
    path=Path(out or ROOT/f'experiment/results/decode_gemv_{backend}_k{k}_n{n}_{mapping}_tu{tu_limit}')
    p=make_program(k,n,managers,mapping,tu_limit,seed,gemv_pipeline,gemv_coalesce)
    return run_prepared(p,path,backend,validate_gemv)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--k',type=int,default=128);parser.add_argument('--n',type=int,default=16384)
    parser.add_argument('--managers',type=int,default=1)
    parser.add_argument('--mapping',choices=['serial_n','parallel_n','parallel_n_prefetch'],default='parallel_n_prefetch')
    parser.add_argument('--gemv-coalesce',action='store_true')
    parser.add_argument('--gemv-pipeline',action='store_true')
    parser.add_argument('--tu-limit',type=int,default=64);parser.add_argument('--seed',type=int,default=11)
    parser.add_argument('--backend',choices=['real','interface'],default='real');parser.add_argument('--out')
    result=run_gemv(**vars(parser.parse_args()))
    print(json.dumps({k:v for k,v in result.items() if k not in ('executed_groups','tu_ids_per_worker')},indent=2))
