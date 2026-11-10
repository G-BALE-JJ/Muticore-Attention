"""Assign whole globally drained Prefill waves by output tensor category."""
import bisect
import collections
import csv
import json
import struct
from pathlib import Path
p=Path(__file__).resolve().parent/'full'
m=json.loads((p/'manifest.json').read_text())
checks=sorted(m['checks'],key=lambda t:t['address']);addresses=[t['address'] for t in checks];tasks={}
with (p/'program.bin').open('rb') as f:
    h=struct.unpack('<4Q',f.read(32));f.seek(32+h[3])
    for i in range(h[2]):
        t=struct.unpack('<40Q',f.read(320))
        name=checks[max(0,bisect.bisect_right(addresses,t[6])-1)]['name']
        tasks[t[0],t[1]]=(name,t)
waves=collections.defaultdict(list)
for row in csv.DictReader((p/'trace.csv').open()):
    if row['mode']=='0':waves[int(row['wave'])].append(row)
sums=collections.Counter();counts=collections.Counter();bytes_=collections.Counter()
for wave,rows in waves.items():
    start=min(int(r['start_cycle']) for r in rows);end=max(int(r['end_cycle']) for r in rows)
    names=[tasks[wave,int(r['worker'])][0] for r in rows]
    def category(name):
        if '.head' in name:return 'Attention'
        if any('.'+k in name for k in ['gate','up','down','silu']):return 'FFN'
        if 'logit' in name or 'token' in name:return 'LM/token'
        if any('.'+k in name for k in ['q','k','v']):return 'QKV/RoPE/KV'
        return 'Other/Norm/Wo/residual/embedding'
    cats={category(n) for n in names}
    # Boundary waves can combine head-output copies and attention commands.
    cat=next(k for k in ('Attention','FFN','LM/token','QKV/RoPE/KV','Other/Norm/Wo/residual/embedding') if k in cats); sums[cat]+=end-start;counts[cat]+=1
    bytes_[cat]+=sum(int(r['hbm_read_bytes'])+int(r['hbm_write_bytes']) for r in rows)
result=dict(unit='cycle',total_prefill_cycles=sum(sums.values()),waves=len(waves),
    attribution='Whole-wave duration by output tensor names, including wave dispatch, memory, compute and final completion; not isolated hardware-stage latency',
    categories={k:dict(cycles=v,percent=v*100/sum(sums.values()),waves=counts[k],hbm_bytes=bytes_[k]) for k,v in sums.most_common()})
(p.parent/'prefill_wave_breakdown.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
