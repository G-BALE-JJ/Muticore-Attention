#!/usr/bin/env python3
"""Offline, hindsight-only byte-version liveness within physical 4 KiB GM blocks.

No allocator decision is made. Fixed reservations, initialized storage, future-
needed storage, resident release, and DMA pins are reported separately.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiment'))
from sst_log import has_sst_log, open_sst_log

FIELDS = 'worker kind request client submit start done address bytes ok'.split()
DTYPE = np.dtype([(k, '<u8') for k in FIELDS])
BLOCK = 4096
CAPACITY = 2 << 20
# Address ownership, NOT a claim that every byte is allocated at all times.
REGIONS = [(0,0x10000,'control_reserved'),(0x10000,0x90000,'input_scratch'),
           (0x90000,0x98000,'weight_staging'),(0x98000,0xa0000,'weight_share'),
           (0xa0000,0xb0000,'gemm_partial_c'),(0xb0000,0x110000,'resident'),
           (0x110000,0x120000,'score_scratch'),(0x120000,0x160000,'resident'),
           (0x160000,0x180000,'kv_cache_or_resident'),(0x180000,0x190000,'dma_staging'),
           (0x190000,0x1ff000,'unassigned'),(0x1ff000,0x200000,'dma_status_reserved')]


def role(block):
    return next(name for a,b,name in REGIONS if a <= block*BLOCK < b)


def block_versions(rows, end, consumer=None):
    """Exact partial-write ownership; reads update every intersecting version.

    A version's last use is conservative across all its byte fragments. Later
    writes never destroy unrelated bytes in the same block. Kind 2/3 are DMA
    destination/source pins, not data-producing writes.
    """
    segments=[];versions=[];pins=[];uninitialized=0;failed=0
    for r in rows:
        kind,request,client,submit,start,done,lo,hi,ok=r
        if not ok:
            failed+=1
            continue
        if kind in (2,3):
            pins.append((submit,done))
            continue
        if kind in (4,5):
            # Untimed data is an audit failure, not a fabricated lifetime.
            continue
        if kind == 1:
            pins.append((submit,done))
            kept=[]
            for a,b,v in segments:
                if a < hi and lo < b:
                    x,y=max(a,lo),min(b,hi)
                    versions[v]['fragments'].append((x,y,done))
                    if a < x: kept.append((a,x,v))
                    if y < b: kept.append((y,b,v))
                else: kept.append((a,b,v))
            v=len(versions)
            versions.append(dict(generation=v+1,producer_request=request,producer_client=client,
                                 born=done,last=done,readers=0,clients=set(),fragments=[]))
            kept.append((lo,hi,v));segments=kept
        elif kind == 0:
            covered=0;seen=collections.Counter()
            for a,b,v in segments:
                if a < hi and lo < b:
                    overlap=min(b,hi)-max(a,lo);covered+=overlap;seen[v]+=overlap
            for v,n in seen.items():
                versions[v]['last']=max(versions[v]['last'],done)
                versions[v]['readers']+=1
                versions[v]['clients'].add(client)
                if consumer: consumer(versions[v]['generation'],request,client,submit,done,n)
            uninitialized+=hi-lo-covered
    for a,b,v in segments: versions[v]['fragments'].append((a,b,end))
    return versions,pins,uninitialized,failed


def block_timeline(versions,pins,end):
    changes=collections.defaultdict(lambda:[0,0,0])
    for v in versions:
        for a,b,expiry in v['fragments']:
            born=v['born'];last=min(expiry,v['last'])
            if expiry > born:
                changes[born][0]+=b-a;changes[expiry][0]-=b-a
                if last > born:
                    changes[born][1]+=b-a;changes[last][1]-=b-a
    for a,b in pins:
        if b>a: changes[a][2]+=1;changes[b][2]-=1
    state=[0,0,0];prev=(0,0,0);out=[]
    for tick,delta in sorted(changes.items()):
        state=[a+b for a,b in zip(state,delta)]
        assert min(state)>=0, ('negative block accounting',tick,state)
        held=state[0]>0;needed=state[1]>0 or state[2]>0
        current=(int(held),int(needed),int(held and not needed))
        if current != prev: out.append((tick,current));prev=current
    return out


def resident_intervals(path,end):
    active={};intervals=[];completions={};issues=[]
    with (path/'trace.csv.memory.csv').open() as f:
        for r in csv.DictReader(f):
            e=r['event'];key=(int(r['worker']),int(r['task']),int(r['logical_address']))
            tick=int(r['cycle'])*1000
            if e=='task_complete': completions[int(r['task'])]=tick
            elif e=='resident_acquire':
                if key in active: issues.append('duplicate resident acquire')
                active[key]=(tick,int(r['physical_address']),int(r['bytes']))
            elif e=='resident_release':
                if key not in active: issues.append('release without acquire')
                else:
                    begin,addr,n=active.pop(key);intervals.append((*key,begin,tick,addr,n,True))
    for key,(begin,addr,n) in active.items(): intervals.append((*key,begin,end,addr,n,False))
    return intervals,completions,issues


def intersect_blocks(resident, view):
    _,local,_,address,rows,cols,rs,cs,elem=resident
    a,r,c,stride,step,e=view
    if stride==e and step!=e: r,c,stride,step=c,r,step,stride
    if e!=elem: return set()
    if step!=e:
        # Unsupported gathers retain the whole overlapping object conservatively.
        return set(range(local//BLOCK,(local+rows*cols*elem-1)//BLOCK+1))
    found=set();j=0
    for i in range(rows):
        lo=address+i*rs;hi=lo+cols*elem
        while j<r and a+j*stride+c*e<=lo:j+=1
        k=j
        while k<r and a+k*stride<hi:
            x,y=max(lo,a+k*stride),min(hi,a+k*stride+c*e)
            if y>x:
                offset=local+i*cols*elem+x-lo
                found.update(range(offset//BLOCK,(offset+y-x-1)//BLOCK+1))
            k+=1
    return found


def planned_readers(path,completions,out):
    # Use descriptor memory views, not a largest-index reader approximation.
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'experiment'))
    from dataflow_plan import memory_views,extent
    with (path/'program.bin').open('rb') as f: header=np.fromfile(f,dtype='<u8',count=4)
    tasks=np.memmap(path/'program.bin',mode='r',dtype='<u8',offset=32+int(header[3]),shape=(int(header[2]),40))
    reads=[]
    for tid,t in enumerate(tasks):
        rr,_=memory_views(list(map(int,t)))
        for view in rr:
            lo,hi=extent(view);reads.append((lo,hi,tid,int(t[1]),view))
    low=np.array([r[0] for r in reads]);high=np.array([r[1] for r in reads]);ids=np.array([r[2] for r in reads])
    with (path/'residency.bin').open('rb') as f:
        count=int(np.fromfile(f,dtype='<u8',count=1)[0]);res=np.fromfile(f,dtype='<u8').reshape(count,9)
    result={};issues=[]
    with gzip.open(out/'planned_consumers.csv.gz','wt',compresslevel=1) as f:
        writer=csv.writer(f);writer.writerow(['worker','producer_task','logical_address','block','reader_task','reader_worker','reader_complete_cycle'])
        for raw in res:
            rec=list(map(int,raw));producer,local,last,a,rows,cols,rs,cs,e=rec
            key=(int(tasks[producer][1]),producer,a);byblock=collections.defaultdict(set)
            end=a+(rows-1)*rs+(cols-1)*cs+e
            for index in np.flatnonzero((low<end)&(high>a)&(ids>producer)):
                _,_,tid,worker,view=reads[index]
                blocks=intersect_blocks(rec,view)
                for block in blocks: byblock[block].add(tid)
                if blocks and tid>last: issues.append(f'reader beyond declared fence: {producer} -> {tid}')
                if blocks and tid not in completions: issues.append(f'missing task completion: {tid}')
                if blocks and worker!=key[0]: issues.append(f'cross-worker reader of private resident: {producer} -> {tid}')
                for block in blocks:writer.writerow([key[0],producer,a,block,tid,worker,completions.get(tid,0)/1000])
            result[key]=byblock
    return result,issues


def analyze(path,out,progress=False):
    path=Path(path);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    size=(path/'ltcm_blocks.bin').stat().st_size
    if size % DTYPE.itemsize: raise ValueError('truncated binary trace')
    data=np.memmap(path/'ltcm_blocks.bin',mode='r',dtype=DTYPE)
    validation=json.loads((path/'validation.json').read_text())
    workers=validation['workers'];end=validation['last_ack_cycle']*1000
    if not (validation['passed'] and validation.get('cache_exact',False) and
            validation.get('architecture_audit')=='PASS' and validation.get('bitwise_tensors')==validation.get('total_tensors')):
        raise ValueError('hindsight analysis requires completed bitwise/KV/architecture acceptance')
    manifest=json.loads((path/'manifest.json').read_text()) if (path/'manifest.json').exists() else {}
    resident_regions=manifest.get('dataflow',{}).get('reserved_ltcm_regions',[(0xb0000,0x110000),(0x120000,0x160000)])
    resident_pool={b for a,z in resident_regions for b in range((a+BLOCK-1)//BLOCK,z//BLOCK)}
    reservations,completions,issues=resident_intervals(path,end)
    planned,plan_issues=planned_readers(path,completions,out);issues.extend(plan_issues)
    native={};banked=False
    if has_sst_log(path):
        with open_sst_log(path) as log:
            for line in log:
                if 'GOLEM_LOCAL_GM_BANK_STATS' in line: banked=True
                if 'GOLEM_LOCAL_GM_STATS ' in line:
                    fields={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)}
                    native[fields['core']]=fields
    if banked: issues.append('banked GM snapshots require beat-level tracing; unsupported by this analyzer')
    report=dict(schema=1,analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),trace_bytes=size,resident_block_pool_capacity_bytes=len(resident_pool)*BLOCK,block_bytes=BLOCK,ticks_per_cycle=1000,workers=[],
                scope='Offline hindsight for this completed execution. Not an online free list or guaranteed speedup.',
                layout=[dict(begin=a,end=b,role=n) for a,b,n in REGIONS],
                resident_accounting_issues=issues,records=len(data))
    with gzip.open(out/'byte_versions.csv.gz','wt',compresslevel=1) as vf, gzip.open(out/'timeline.csv.gz','wt',compresslevel=1) as tf, gzip.open(out/'consumers.csv.gz','wt',compresslevel=1) as cf, gzip.open(out/'role_timeline.csv.gz','wt',compresslevel=1) as rf:
        vw=csv.writer(vf);tw=csv.writer(tf);cw=csv.writer(cf);rw=csv.writer(rf)
        rw.writerow(['worker','cycle','role','initialized_block_bytes','future_needed_or_pinned_block_bytes','hindsight_reclaimable_block_bytes'])
        cw.writerow(['worker','block','generation','reader_request','reader_client','submit_cycle','ack_cycle','overlap_bytes'])
        vw.writerow(['worker','block','role','generation','producer_request','producer_client','born_cycle',
                     'last_reader_ack_cycle','reader_requests','reader_clients','begin_byte','end_byte','overwrite_or_end_cycle'])
        tw.writerow(['worker','cycle','initialized_block_bytes','future_needed_or_pinned_block_bytes',
                     'hindsight_reclaimable_block_bytes','largest_unneeded_run_bytes'])
        for worker in range(workers):
            selected=data[data['worker']==worker]
            if progress: print(f'worker {worker}: {len(selected):,} intervals',flush=True)
            buckets=collections.defaultdict(list);counts=collections.Counter();traffic=collections.Counter()
            for r in selected:
                vals=[int(r[k]) for k in FIELDS];_,kind,req,client,submit,start,done,addr,n,ok=vals
                counts[str(kind)]+=1;traffic[str(kind)]+=n
                addr-=worker*CAPACITY
                if addr<0 or addr+n>CAPACITY: raise ValueError(('address outside worker GM',vals))
                for block in range(addr//BLOCK,(addr+n-1)//BLOCK+1):
                    buckets[block].append((kind,req,client,submit,start,done,max(addr,block*BLOCK)-block*BLOCK,
                                          min(addr+n,(block+1)*BLOCK)-block*BLOCK,ok))
            changes=collections.defaultdict(list);peak_held=peak_live=peak_dead=0
            missing=failed=versions_count=0;block_dead_area=0;max_window=0;windows=0
            # Retain per-block last reader/pin for resident release comparison.
            observations=collections.defaultdict(list)
            for block,rows in sorted(buckets.items()):
                # Completion file order is the actual callback/snapshot order.
                versions,pins,miss,bad=block_versions(rows,end,lambda g,r,c,a,b,n: cw.writerow([worker,block,g,r,c,a/1000,b/1000,n]))
                missing+=miss;failed+=bad;versions_count+=len(versions)
                for v in versions:
                    for lo,hi,expiry in v['fragments']:
                        vw.writerow([worker,block,role(block),v['generation'],v['producer_request'],v['producer_client'],
                                     v['born']/1000,v['last']/1000,v['readers'],'|'.join(map(str,sorted(v['clients']))),
                                     lo,hi,expiry/1000])
                        observations[block].append((v['born'],min(v['last'],expiry),expiry))
                for a,b in pins: observations[block].append((a,b,b))
                previous_tick=0;previous=(0,0,0);dead_begin=None
                for tick,state in block_timeline(versions,pins,end):
                    if previous[2]: block_dead_area+=(tick-previous_tick)*BLOCK/1000
                    if state[2] and not previous[2]: dead_begin=tick
                    if previous[2] and not state[2]:
                        windows+=1;max_window=max(max_window,(tick-dead_begin)/1000)
                    changes[tick].append((block,state));previous_tick=tick;previous=state
            block_state={};previous_tick=0;held_area=live_area=dead_area=0
            held=live=dead=0;role_counts=collections.defaultdict(lambda:[0,0,0])
            positions={block:block+next(i for i,(a,b,_) in enumerate(REGIONS) if a<=block*BLOCK<b) for block in range(CAPACITY//BLOCK)}
            eligible={b for b in positions if role(b) not in ('control_reserved','dma_status_reserved','unassigned')}
            free_bits=sum(1<<positions[b] for b in eligible)
            for tick,updates in sorted(changes.items()):
                dt=(tick-previous_tick)/1000
                held_area+=held*dt;live_area+=live*dt;dead_area+=dead*dt
                affected=set()
                for block,state in updates:
                    name=role(block);affected.add(name)
                    old=block_state.get(block,(0,0,0));block_state[block]=state
                    held+=(state[0]-old[0])*BLOCK;live+=(state[1]-old[1])*BLOCK;dead+=(state[2]-old[2])*BLOCK
                    for j in range(3):role_counts[name][j]+=(state[j]-old[j])*BLOCK
                    if block in eligible:
                        if state[1]: free_bits &= ~(1<<positions[block])
                        else: free_bits |= 1<<positions[block]
                peak_held=max(peak_held,held);peak_live=max(peak_live,live);peak_dead=max(peak_dead,dead)
                # Exclude control/status and undeclared space from allocator candidates.
                longest=0;bits=free_bits
                while bits:
                    bits &= bits << 1;longest+=BLOCK
                tw.writerow([worker,tick/1000,held,live,dead,longest])
                for name in sorted(affected):rw.writerow([worker,tick/1000,name,*role_counts[name]])
                previous_tick=tick
            assert abs(dead_area-block_dead_area) < max(1,abs(dead_area)*1e-10), (dead_area,block_dead_area)
            gaps=[];task_gaps=[];actual_releases=0;end_censored=0;resident_changes=collections.defaultdict(list)
            for w,producer,logical,begin,release,addr,n,actual_release in reservations:
                if w!=worker: continue
                last=begin
                for block in range(addr//BLOCK,(addr+n-1)//BLOCK+1):
                    # Conservative: any data generation/pin in this block before
                    # release delays block reuse, including unrelated fragments.
                    for born,used,expiry in observations.get(block,[]):
                        if expiry>begin and born<release: last=max(last,min(used,release))
                actual_releases+=int(actual_release);end_censored+=int(not actual_release)
                if actual_release:gaps.append(max(0,(release-last)/1000))
                readers={tid for tids in planned.get((w,producer,logical),{}).values() for tid in tids}
                task_end=max((completions.get(tid,end) for tid in readers),default=release)
                if actual_release:task_gaps.append(max(0,(release-max(last,task_end))/1000))
                if task_end>release: issues.append(f'resident released before planned reader completion: {producer}')
                for block in range(addr//BLOCK,(addr+n-1)//BLOCK+1):
                    resident_changes[begin].append((block,1,1,1))
                    resident_changes[max(begin,last)].append((block,0,-1,0))
                    resident_changes[max(begin,last,task_end)].append((block,0,0,-1))
                    resident_changes[release].append((block,-1,0,0))
            resident_states=collections.defaultdict(lambda:[0,0,0]);resident_peak=resident_dead_peak=resident_fenced_peak=0
            resident_area=resident_dead_area=resident_fenced_area=0;previous=0;previous_counts=(0,0,0)
            resident_free_bits=sum(1<<b for b in resident_pool);min_free=len(resident_pool)*BLOCK;min_largest=len(resident_pool)*BLOCK;max_fragmentation=0
            with gzip.open(out/f'resident_timeline_w{worker}.csv.gz','wt',compresslevel=1) as f:
                writer=csv.writer(f);writer.writerow(['cycle','allocated_block_bytes','hindsight_reclaimable_block_bytes','task_fenced_reclaimable_block_bytes','whole_block_free_bytes','largest_whole_block_free_run_bytes','whole_block_external_fragmentation'])
                for tick,updates in sorted(resident_changes.items()):
                    duration=(tick-previous)/1000
                    resident_area+=previous_counts[0]*duration;resident_dead_area+=previous_counts[1]*duration;resident_fenced_area+=previous_counts[2]*duration
                    for block,a,b,c in updates:
                        state=resident_states[block];state[0]+=a;state[1]+=b;state[2]+=c
                        if block not in resident_pool: issues.append(f'resident outside declared block pool: {worker}/{block}')
                        elif state[0]>0: resident_free_bits &= ~(1<<block)
                        else: resident_free_bits |= 1<<block
                        assert min(state)>=0, ('resident lifetime underflow',worker,block,tick,state)
                    resident_counts=(sum(v[0]>0 for v in resident_states.values())*BLOCK,
                            sum(v[0]>0 and v[1]==0 for v in resident_states.values())*BLOCK,
                            sum(v[0]>0 and v[2]==0 for v in resident_states.values())*BLOCK)
                    resident_peak=max(resident_peak,resident_counts[0]);resident_dead_peak=max(resident_dead_peak,resident_counts[1]);resident_fenced_peak=max(resident_fenced_peak,resident_counts[2])
                    free=resident_free_bits.bit_count()*BLOCK;bits=resident_free_bits;largest=0
                    while bits:bits &= bits<<1;largest+=BLOCK
                    fragmentation=1-largest/free if free else 0
                    min_free=min(min_free,free);min_largest=min(min_largest,largest);max_fragmentation=max(max_fragmentation,fragmentation)
                    writer.writerow([tick/1000,*resident_counts,free,largest,fragmentation]);previous=tick;previous_counts=resident_counts
            dma_landing_bytes=sum(int(n) for n in selected['bytes'][(selected['kind']==1)&(selected['client']==0)])
            dma_extract_bytes=sum(int(n) for n in selected['bytes'][(selected['kind']==0)&(selected['client']==0)])
            dma_pin_ok=traffic['2']==dma_landing_bytes and traffic['3']==dma_extract_bytes
            if not dma_pin_ok: issues.append(f'DMA pin/physical-port bytes differ (unsupported DMA path): {worker}')
            native_ok=None
            if has_sst_log(path) and worker not in native: issues.append(f'missing native GM counters: {worker}')
            if worker in native:
                stats=native[worker]
                native_ok=(counts['0']==stats['gmem_local_read_requests'] and counts['1']==stats['gmem_local_write_requests'] and
                           traffic['0']==stats['gmem_local_read_bytes'] and traffic['1']==stats['gmem_local_write_bytes'])
                if not native_ok: issues.append(f'physical port trace/native counters differ: {worker}')
            report['workers'].append(dict(worker=worker,capacity_bytes=CAPACITY,native_port_counters_match=native_ok,dma_pin_bytes_match=dma_pin_ok,
                retention_end='overwrite_or_request_end_censor',requests_by_kind=dict(counts),bytes_by_kind=dict(traffic),byte_versions=versions_count,
                uninitialized_read_bytes=missing,failed_records=failed,
                peak_initialized_block_bytes=peak_held,peak_future_needed_or_pinned_block_bytes=peak_live,
                peak_hindsight_reclaimable_block_bytes=peak_dead,
                initialized_block_byte_cycles=held_area,future_needed_block_byte_cycles=live_area,
                hindsight_reclaimable_block_byte_cycles=dead_area,
                block_reclaim_windows=windows,max_block_reclaim_window_cycles=max_window,
                resident_allocated_block_bytes_peak=resident_peak,
                resident_pool_whole_block_free_bytes_min=min_free,
                resident_pool_largest_whole_block_free_run_bytes_min=min_largest,
                resident_largest_object_bytes=max((r[6] for r in reservations if r[0]==worker),default=0),
                resident_pool_whole_block_external_fragmentation_max=max_fragmentation,
                resident_hindsight_reclaimable_block_bytes_peak=resident_dead_peak,
                resident_task_fenced_reclaimable_block_bytes_peak=resident_fenced_peak,
                resident_allocated_block_byte_cycles=resident_area,
                resident_hindsight_reclaimable_block_byte_cycles=resident_dead_area,
                resident_task_fenced_reclaimable_block_byte_cycles=resident_fenced_area,
                resident_intervals=actual_releases+end_censored,resident_actual_releases=actual_releases,resident_end_censored=end_censored,resident_release_gap_cycles_max=max(gaps,default=0),
                resident_release_gap_cycles_mean=sum(gaps)/len(gaps) if gaps else 0,
                conservative_task_fenced_release_gap_cycles_max=max(task_gaps,default=0),
                conservative_task_fenced_release_gap_cycles_mean=sum(task_gaps)/len(task_gaps) if task_gaps else 0))
    report['audit_passed']=not issues and all(w['uninitialized_read_bytes']==0 and w['failed_records']==0
                         and not any(w['requests_by_kind'].get(k,0) for k in ('4','5')) for w in report['workers'])
    report['limitations']=[
        'Future consumers are reconstructed from the full physical request stream; this is an oracle for evaluation, not an implementable prediction policy.',
        'Scratch/cache storage has fixed ownership and no dynamic release call. Retention ends at overwrite or request end; only resident intervals have actual allocator release events.',
        'A block can contain multiple byte versions. All future reader ACKs and DMA pins must finish before the whole block is counted as hindsight reclaimable.',
        'DMA pin coverage is audited against all DMA-client landing/extraction port bytes. Token-only or controlled DMA paths without a matching pin make this audit fail.',
        'TE private C SRAM and SFU pipeline capacity are separate address spaces and excluded from this 2 MiB GM accounting.',
        'Resident acquire/release and task completion metadata uses Driver cycle timestamps (1-cycle resolution); physical port/pin intervals retain native 1-ps ticks.',
        'Largest unneeded run is hindsight in declared data regions; it is not a runtime free list or authorization to cross ownership boundaries.'
    ]
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();r=analyze(a.run,a.out,progress=True);print(json.dumps(dict(audit_passed=r['audit_passed'],records=r['records'],workers=len(r['workers']))))
