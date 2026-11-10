#!/usr/bin/env python3
"""Run focused regressions and the independent SST acceptance matrix."""
import json
import hashlib
import numpy as np
import re
import subprocess
import sys
from build import ROOT, BUILD
from run import run

def main():
    BUILD.mkdir(exist_ok=True)
    exp=ROOT/'experiment'
    def execute(args,cwd=ROOT):
        subprocess.run(args,cwd=cwd,check=True)
    execute([sys.executable,'-m','unittest','discover','-s','experiment/tests','-v'])
    cpp=BUILD/'control_test'
    execute(['g++','-std=c++17','-Isrc',str(exp/'tests/control_test.cpp'),'-o',str(cpp)])
    execute([str(cpp)])
    execute([sys.executable,'-m','unittest','test_reuse_window_gemm','-v'],
            ROOT/'test/golem/small/muticore_attention')
    cases=[dict(managers=1,prompt=17,decode=2),dict(managers=2,prompt=65,decode=2),
           dict(managers=3,prompt=17,decode=2),dict(managers=4,prompt=9,decode=3,layers=2)]
    results=[]
    for case in cases:
        layers=case.get('layers',1)
        name=f"m{case['managers']}_s{case['prompt']}_d{case['decode']}_l{layers}"
        path=exp/'results'/name
        r=run(**case,out=path,backend='interface')
        manifest=json.loads((path/'manifest.json').read_text())
        cache_lines=re.findall(r'\[KV_COMMIT\] layer=(\d+) head=(\d+) k=(\d+) v=(\d+) valid=(\d+) prefix_unchanged=1',
                               (path/'sst.log').read_text())
        for entry in manifest['cache']:
            matched=[tuple(map(int,row[2:])) for row in cache_lines if tuple(map(int,row[:2]))==(entry['layer'],entry['head'])]
            expected=[(entry['k_address'],entry['v_address'],n) for n in range(case['prompt'],case['prompt']+case['decode']+1)]
            if matched!=expected:raise AssertionError(f'Unexpected cache commit sequence: {matched}, expected {expected}')
        summary=dict(case=name,prompt=case['prompt'],decode_steps=case['decode'],layers=layers,
                     kv_prefix_preserved=True,**r)
        results.append(summary)
        print(json.dumps(summary),flush=True)
    run(managers=3,heads=12,kv_heads=3,dim=16,prompt=17,decode=3,capacity=20,
        out=exp/'results/dynamic_12_heads',backend='interface')
    summarize(results)

def summarize(results):
    exp=ROOT/'experiment'
    # Same tensors, same input and SFU contract on two different topologies.
    if results[0]['tokens']!=results[2]['tokens']:raise AssertionError('topology-dependent tokens')
    paired_paths=[exp/'results'/results[i]['case'] for i in (0,2)]
    paired=[]
    for path in paired_paths:
        meta=json.loads((path/'manifest.json').read_text());data=(path/'output.bin').read_bytes()
        tensors={}
        for t in meta['checks']:
            tensors[t['name']]=np.ndarray((t['rows'],t['cols']),dtype='<f2' if t['elem']==2 else '<f4',
                                         buffer=data,offset=t['address'],strides=(t['rs'],t['cs'])).tobytes()
        paired.append(tensors)
    if paired[0]!=paired[1]:raise AssertionError('topology-dependent tensor output')
    dynamic_path=exp/'results/dynamic_12_heads'
    dynamic=json.loads((dynamic_path/'validation.json').read_text())
    dynamic_meta=json.loads((dynamic_path/'manifest.json').read_text())
    active={phase:sorted({a['worker'] for a in dynamic_meta['attention'] if a['phase']==phase}) for phase in (0,1)}
    if not dynamic['passed'] or any(ids!=list(range(12)) for ids in active.values()):
        raise AssertionError('12-head dynamic Attention did not cover all 12 workers')
    dynamic.update(prefill_attention_workers=active[0],decode_attention_workers=active[1],
                   prompt=17,decode_steps=3,heads=12,dim=16,capacity=20)
    provenance={name:hashlib.sha256((BUILD/name).read_bytes()).hexdigest() for name in ('libgolem.so','libhybrid.so')}
    (exp/'acceptance.json').write_text(json.dumps(dict(passed=True,cases=results,
        dynamic_attention=dynamic,paired_4_vs_12_workers=dict(tensors_bitwise_equal=True,tensors=len(paired[0]),performance_comparison=False),
        build_sha256=provenance),indent=2)+'\n')

if __name__=='__main__':
    if '--summarize' in sys.argv:
        summarize(json.loads((ROOT/'experiment/acceptance.json').read_text())['cases'])
    else:main()
