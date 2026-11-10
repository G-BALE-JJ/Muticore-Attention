#!/usr/bin/env python3
"""Reproduce/verify the current Decode-only mapping acceptance."""
import hashlib
import json
from pathlib import Path
from build import ROOT
from decode_gemv import run_gemv,validate_gemv

OUT=ROOT/'experiment/decode_20261109'
CASES=[('real_1',dict(k=128,n=16384,tu_limit=1,backend='real')),
       ('real_64',dict(k=128,n=16384,backend='real')),
       ('interface_64',dict(k=128,n=16384,backend='interface')),
       ('real_tail_multiwave',dict(k=65,n=16385,backend='real')),
       ('interface_tail_multiwave',dict(k=65,n=16385,backend='interface'))]

def main():
    results={};build=None
    for name,args in CASES:
        path=OUT/name
        if not (path/'validation.json').exists():run_gemv(out=path,**args)
        result=validate_gemv(path)
        hashes=json.loads((path/'provenance.json').read_text())['sha256']
        binary={f:h for f,h in hashes.items() if f.endswith('.so') and '/build/lib' in f}
        if build is None:build=binary
        assert binary==build,'Different golem/hybrid build in paired evidence'
        for file,digest in hashes.items():
            if file.startswith('src/') or file.startswith('experiment/') and '/build/' not in file and not file.endswith('program.bin'):
                assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==digest,('Stale evidence',name,file)
        results[name]=result
        print(name,'PASS',result['gemv_cycles'],'cycles',flush=True)
    assert all(len(ids)==64 for ids in results['real_64']['tu_ids_per_worker'].values())
    assert (OUT/'real_1/output.bin').read_bytes()==(OUT/'real_64/output.bin').read_bytes()==(OUT/'interface_64/output.bin').read_bytes()
    assert (OUT/'real_tail_multiwave/output.bin').read_bytes()==(OUT/'interface_tail_multiwave/output.bin').read_bytes()
    a=results['real_1']['gemv_cycles'];b=results['real_64']['gemv_cycles']
    report=dict(status='PASS',cases=results,paired_build_sha256=build,
                output_bits_equal_across_mapping_and_transport=True,
                latency_reduction_percent=(a-b)*100/a,speedup=a/b,
                note='Single-request GEMV-only result, not full-token latency or time-averaged TU utilization')
    (OUT/'acceptance.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
