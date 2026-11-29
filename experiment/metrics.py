"""Architectural-cycle metrics from manager-visible token completions."""
import csv
import json
import re
import struct
from collections import defaultdict
from pathlib import Path

from sst_log import open_sst_log


def summarize(trace, events, expected_decode=None, real=False):
    def cycle(e):
        return int(e['cycle'])
    begins=[e for e in events if e['event']=='request_begin']
    ends=[e for e in events if e['event']=='request_end']
    tokens=[e for e in events if e['event']=='token_ready']
    if len(begins)!=1 or len(ends)!=1 or not tokens:
        raise AssertionError('Missing or duplicate request/token events')
    tokens.sort(key=lambda e:int(e['step']))
    if [int(t['step']) for t in tokens]!=list(range(len(tokens))):
        raise AssertionError('Token steps must be complete and unique')
    n=len(tokens)-1
    if expected_decode is not None and n!=expected_decode:
        raise AssertionError('Decode token count differs from requested steps')
    start,end=cycle(begins[0]),cycle(ends[0])
    times=list(map(cycle,tokens))
    if not start<=times[0] or times[-1]>end or any(a>=b for a,b in zip(times,times[1:])):
        raise AssertionError('Invalid token time ordering')
    switches={name:[e for e in events if e['event']==name]
              for name in ('mode_transition_begin','mode_transition_end')}
    transition=0
    if n:
        if any(len(x)!=1 for x in switches.values()):
            raise AssertionError('Mode transition must occur exactly once')
        switch_begin=cycle(switches['mode_transition_begin'][0])
        switch_end=cycle(switches['mode_transition_end'][0])
        if not times[0]<=switch_begin<=switch_end<=times[1]:
            raise AssertionError('Mode transition crosses token/phase boundaries')
        transition=switch_end-switch_begin
    elif any(switches.values()):
        raise AssertionError('Unexpected mode transition in a Prefill-only run')

    def counters(rows):
        return dict(
            tasks=len(rows),
            gemm_gemv_tasks=sum(r['kind']=='1' for r in rows),
            sfu_vector_tasks=sum(r['kind'] in ('2','9') for r in rows),
            attention_softmax_tasks=sum(r['kind']=='4' for r in rows),
            hbm_read_bytes=sum(int(r['hbm_read_bytes']) for r in rows),
            hbm_write_bytes=sum(int(r['hbm_write_bytes']) for r in rows),
            reuse_windows=sum(int(r['reuse_windows']) for r in rows),
            array_launches=sum(int(r['array_launches']) for r in rows),
            worker_service_sum_cycles=sum(int(r['worker_end_cycle'])-int(r['worker_start_cycle']) for r in rows),
            dispatch_reply_sum_cycles=sum(int(r['worker_start_cycle'])-int(r['start_cycle'])+
                                          int(r['end_cycle'])-int(r['worker_end_cycle']) for r in rows),
        )
    for r in trace:
        a,b,c,d=(int(r[k]) for k in ('start_cycle','worker_start_cycle','worker_end_cycle','end_cycle'))
        step=int(r['step'])
        if not a<=b<=c<=d or not 0<=step<=n or r['mode']!=str(int(step>0)):
            raise AssertionError('Invalid task timeline or phase assignment')
        lower=start if step==0 else times[step-1]
        if not lower<=a<=d<=times[step]:
            raise AssertionError('Task crosses a token boundary')
    pre=[r for r in trace if r['mode']=='0']
    dec=[r for r in trace if r['mode']=='1']
    intervals=[b-a for a,b in zip(times,times[1:])]
    steps=[]
    for i,delta in enumerate(intervals,1):
        rows=[r for r in dec if int(r['step'])==i]
        if not rows:raise AssertionError('Missing Decode tasks')
        steps.append(dict(step=i,start_cycle=times[i-1],token_ready_cycle=times[i],
                          latency_cycles=delta,task_start_cycle=min(int(r['start_cycle']) for r in rows),
                          **counters(rows)))
    ttft=times[0]-start
    decode=times[-1]-times[0]
    drain=end-times[-1]
    total=end-start
    if total!=ttft+decode+drain or decode!=sum(intervals):
        raise AssertionError('Stage latency accounting does not close')
    for key in ('hbm_read_bytes','hbm_write_bytes','tasks'):
        if counters(pre)[key]+counters(dec)[key]!=counters(trace)[key]:
            raise AssertionError('Stage resource accounting does not close')
    return dict(
        unit='cycle',ticks_per_cycle=1000,accelerator_clock='1GHz',
        request_start_cycle=start,request_end_cycle=end,token_ready_cycles=times,
        generated_tokens=len(tokens),decode_steps=n,
        ttft_cycles=ttft,tpot_cycles=decode/n if n else None,
        tpot_min_cycles=min(intervals,default=None),tpot_max_cycles=max(intervals,default=None),
        prefill=dict(start_cycle=start,end_cycle=times[0],latency_cycles=ttft,**counters(pre)),
        decode=dict(start_cycle=times[0],end_cycle=times[-1],latency_cycles=decode,
                    mode_transition_cycles=transition,steps=steps,**counters(dec)),
        final_drain_cycles=drain,total_latency_cycles=total,total_counters=counters(trace),
        accounting_closed=True,
        token_boundary='greedy token HBM write ACK plus completion received by owning manager',
        request_boundary='HBM-resident prompt tokens admitted to final manager completion; excludes initialization/tokenizer/CPU instruction simulation',
        transport='production_GlobalMemory_Merlin_Directory_MemController_Ramulator2' if real else 'interface_model',
    )


def write_metrics(path):
    path=Path(path)
    manifest=json.loads((path/'manifest.json').read_text())
    trace=list(csv.DictReader((path/'trace.csv').open()))
    events=list(csv.DictReader((path/'events.csv').open()))
    result=summarize(trace,events,manifest['config']['decode'],
                     manifest['config']['memory_backend']=='merlin_ramulator2')
    (path/'performance.json').write_text(json.dumps(result,indent=2)+'\n')
    with (path/'phases.csv').open('w') as f:
        fields=['phase','step','start_cycle','end_cycle','latency_cycles','hbm_read_bytes','hbm_write_bytes']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for name in (('prefill','decode') if result['decode_steps'] else ('prefill',)):
            data=result[name]
            writer.writerow({k:v for k,v in dict(phase=name,step=0 if name=='prefill' else 'all',**data).items() if k in fields})
        for step in result['decode']['steps']:
            data=dict(step);data['end_cycle']=data.pop('token_ready_cycle')
            writer.writerow({k:v for k,v in dict(phase='decode_step',**data).items() if k in fields})
    return result


def summarize_tu_utilization(path):
    """Measure TU occupancy from native compute intervals over each phase."""
    # The client field counts simultaneously launched TUs in array records.
    path=Path(path)
    config=json.loads((path/'manifest.json').read_text())['config']
    performance=json.loads((path/'performance.json').read_text())
    workers=config['workers'];total_tus=workers*64;tpc=performance['ticks_per_cycle']
    intervals=[]
    with open_sst_log(path) as log:
        for line in log:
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

    phases=('prefill','decode') if performance['decode']['end_cycle']>performance['decode']['start_cycle'] else ('prefill',)
    result=dict(definition='sum actual TU compute busy cycles / (phase cycles * workers * 64 TU)',
                source='native TileUnitArrayModel traceMacBegin/traceMacDone; start_tick/done_tick and group count client',
                ticks_per_cycle=tpc,complete_tu_launches=expected,
                limitation='Measures modeled TU compute occupancy, not worker service time or CU useful-MAC utilization; excludes weight programming, memory waiting, SFU and DMA from numerator',
                phases={name:region(performance[name]['start_cycle'],performance[name]['end_cycle']) for name in phases})
    result['phases']['end_to_end']=region(performance['request_start_cycle'],performance['request_end_cycle'])
    result['decode_steps']=[dict(step=s['step'],**region(s['start_cycle'],s['token_ready_cycle'])) for s in performance['decode']['steps']]
    (path/'tu_utilization.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
