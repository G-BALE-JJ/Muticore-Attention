"""TU compute occupancy from actual timed TU launch/completion intervals.

The native TU tracer groups simultaneous launches on a worker; client is the
number of TUs in that group. It is not a memory-client ID for these records.
"""
import csv
import json
import re
import struct
from collections import defaultdict
from pathlib import Path


def summarize(path):
    path=Path(path)
    config=json.loads((path/'manifest.json').read_text())['config']
    performance=json.loads((path/'performance.json').read_text())
    workers=config['workers'];total_tus=workers*64;tpc=performance['ticks_per_cycle']
    intervals=[]
    for line in (path/'sst.log').read_text().splitlines():
        if '[RESOURCE_INTERVAL]' not in line:continue
        f=dict(re.findall(r'(\w+)=([^\s]+)',line))
        if f.get('domain')!='array' or f.get('resource')!='compute':continue
        a,b,n,core=(int(f[k]) for k in ('start_tick','done_tick','client','core'))
        if not 0<=core<workers or not 0<n<=64 or b<=a or f['ok']!='1':
            raise AssertionError('Invalid native TU interval')
        intervals.append((a,b,n,core))
    if not intervals:raise AssertionError('Missing native TU compute tracing')
    # Check trace completeness against every GEMM task, including valid M rows.
    image=(path/'program.bin').read_bytes();h=struct.unpack_from('<4Q',image)
    expected=sum(t[7]*((t[8]+63)//64)*((t[9]+63)//64)
                 for i in range(h[2])
                 for t in [struct.unpack_from('<40Q',image,32+h[3]+i*320)] if t[3]==1)
    assert sum(n for _,_,n,_ in intervals)==expected,'Missing/duplicate TU launches'
    assert all(b-a==64*tpc for a,b,_,_ in intervals),'Unexpected native TU timing'

    def region(start,end):
        lo,hi=start*tpc,end*tpc
        changes=defaultdict(int);busy=0;per_core=defaultdict(int)
        for a,b,n,core in intervals:
            a,b=max(a,lo),min(b,hi)
            if a>=b:continue
            busy+=(b-a)*n;per_core[core]+=(b-a)*n
            changes[a]+=n;changes[b]-=n
        active=peak=occupied=integral=0;last=lo
        for tick,delta in sorted(changes.items()):
            integral+=(tick-last)*active
            if active:occupied+=tick-last
            active+=delta
            assert 0<=active<=total_tus
            peak=max(peak,active);last=tick
        assert active==0 and integral==busy
        duration=end-start
        return dict(start_cycle=start,end_cycle=end,duration_cycles=duration,
                    tu_busy_cycles=busy/tpc,total_tus=total_tus,
                    compute_utilization_percent=100*busy/((hi-lo)*total_tus),
                    mean_active_tus=busy/(hi-lo),peak_simultaneously_computing_tus=peak,
                    peak_spatial_utilization_percent=100*peak/total_tus,
                    any_tu_computing_cycles=occupied/tpc,
                    mean_active_tus_when_any_computes=busy/occupied if occupied else 0,
                    per_worker_compute_utilization_percent={str(c):100*per_core[c]/((hi-lo)*64) for c in range(workers)})

    result=dict(definition='sum actual TU compute busy cycles / (phase cycles * workers * 64 TU)',
                source='native TileUnitArrayModel traceMacBegin/traceMacDone; start_tick/done_tick and group count client',
                ticks_per_cycle=tpc,complete_tu_launches=expected,
                limitation='Measures modeled TU compute occupancy, not worker service time or CU useful-MAC utilization; excludes weight programming, memory waiting, SFU and DMA from numerator',
                phases={name:region(performance[name]['start_cycle'],performance[name]['end_cycle']) for name in ('prefill','decode')})
    result['phases']['end_to_end']=region(performance['request_start_cycle'],performance['request_end_cycle'])
    result['decode_steps']=[dict(step=s['step'],**region(s['start_cycle'],s['token_ready_cycle'])) for s in performance['decode']['steps']]
    (path/'tu_utilization.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('path')
    print(json.dumps(summarize(p.parse_args().path),indent=2))
