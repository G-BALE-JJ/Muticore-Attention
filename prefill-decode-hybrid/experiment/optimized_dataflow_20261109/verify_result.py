import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiment'))
from run import validate
from tu_utilization import summarize
from real_check import transport_evidence
base=Path(__file__).resolve().parent;path=base/'formal'
v=validate(path);u=summarize(path)
manifest=json.loads((path/'manifest.json').read_text());hashes=json.loads((path/'provenance.json').read_text())['sha256']
for file,digest in hashes.items():
    if file.startswith('src/') or file.startswith('experiment/') and '/build/' not in file and not file.endswith('program.bin'):
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==digest,('stale source',file)
text=(path/'sst.log').read_text()
assert '[HYBRID_RESIDENCY]' in text
report=dict(status='PASS',validation=v,utilization=u,config=manifest['config'],dataflow=manifest['dataflow'],
    transport_evidence=transport_evidence(path,v),sha256=hashes,
    limitations=['Software optimization adaptation; upstream dedicated FFN/PV-Wo pipeline not yet fully ported',
                 'No valid same-build formal baseline speedup: original formal run failed numerical verification before underflow fix'])
(base/'acceptance.json').write_text(json.dumps(report,indent=2)+'\n')
print('PASS',v['total_cycles'],'cycles',v['bitwise_tensors'],'bitwise tensors')
