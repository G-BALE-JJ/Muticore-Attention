"""Post-run audit of the full-shape real Prefill/Decode experiment."""
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiment'))
from run import validate
from real_check import transport_evidence
from tu_utilization import summarize


def main():
    base=Path(__file__).resolve().parent;path=base/'full'
    # validate() checks every stored intermediate, generated token and KV byte.
    v=validate(path);u=summarize(path)
    h=json.loads((path/'provenance.json').read_text())['sha256']
    for f,digest in h.items():
        if f.startswith('src/') or f.startswith('experiment/') and '/build/' not in f and not f.endswith('program.bin'):
            assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==digest,('stale source',f)
    m=json.loads((path/'manifest.json').read_text());c=m['config']
    expected=dict(prompt=1024,hidden=2048,heads=32,kv_heads=8,dim=64,intermediate=8192,layers=2,vocab=128256,workers=16,decode=2,token_id_bytes=4,hbm_node_mib=2048,decode_mapping='parallel_n_prefetch',decode_tu_limit=64)
    assert all(c[k]==x for k,x in expected.items())
    network=json.loads((path/'resolved_network.json').read_text())
    assert network['hbm_node_bytes']==2<<30 and network['hbm_nodes']==4
    result=dict(status='PASS',config=c,validation=v,utilization=u,
                transport_evidence=transport_evidence(path,v),resolved_network=network,
                sha256=h,reference='independent SIMD binary16 oracle, cross-checked against ordered NumPy on tails/rounding/subnormals',
                scope='synthetic dense two-layer LLaMA structure, not pretrained model accuracy',
                input_path='HBM DMA to existing LTCM staging, timed LTCM read, TE programming port, TU operand buffer')
    (base/'acceptance.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS',v['total_cycles'],'cycles',v['bitwise_tensors'],'bitwise tensors',flush=True)

if __name__=='__main__':main()
