#!/usr/bin/env python3
"""Current TE/v5 SFU acceptance, preserving historical hybrid results."""
import hashlib
import json
from pathlib import Path
from run import run, ROOT
from real_check import transport_evidence, tensors
from architecture import CONTRACT

OUT=ROOT/'experiment/architecture_20261109'
CASES=[('real_m1_s17_verified',dict(managers=1,prompt=17,decode=2)),
       ('real_m2_s65_verified',dict(managers=2,prompt=65,decode=2)),
       ('real_m4_l2',dict(managers=4,prompt=9,decode=3,layers=2)),
       ('real_m3_gqa',dict(managers=3,prompt=17,decode=2,heads=12,kv_heads=3,dim=16)),
       ('real_parallel_n',dict(managers=1,prompt=2,decode=2,heads=4,kv_heads=2,dim=16,intermediate=1025,vocab=513,decode_mapping='parallel_n')),
       ('real_parallel_prefetch',dict(managers=1,prompt=2,decode=2,heads=4,kv_heads=2,dim=16,intermediate=1025,vocab=513,decode_mapping='parallel_n_prefetch'))]

def main():
    rows={};build=None
    for name,args in CASES:
        path=OUT/name
        if (path/'validation.json').exists():r=json.loads((path/'validation.json').read_text())
        else:r=run(**args,out=path)
        assert r['passed'] and r['architecture_audit']=='PASS'
        r['transport_evidence']=transport_evidence(path,r)
        p=json.loads((path/'provenance.json').read_text())['sha256']
        binary={k:v for k,v in p.items() if k.endswith('.so')}
        if build is None:build=binary
        assert build==binary,'acceptance changed build'
        for f,h in p.items():
            if f.startswith('src/') or f.startswith('experiment/') and '/build/' not in f and not f.endswith('program.bin'):
                assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h,('stale source',f)
        rows[name]=r
        (OUT/'progress.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(name,'PASS',r['performance']['total_latency_cycles'],'cycles',flush=True)
    assert tensors(OUT/'real_parallel_n')==tensors(OUT/'real_parallel_prefetch')
    interface=OUT/'interface_accepted'
    assert tensors(interface)==tensors(OUT/'real_m1_s17_verified')
    report=dict(status='PASS',architecture=CONTRACT,cases=rows,build_sha256=build,
                real_interface_tensors_bitwise_equal=True,parallel_mappings_tensors_bitwise_equal=True,
                ticks_per_cycle=1000,latency_boundary='HBM-resident prompt admission to final manager completion, including phase switch and write ACKs')
    (OUT/'acceptance.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
