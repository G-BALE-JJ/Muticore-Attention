"""Software dependencies and fixed-capacity LTCM residency. No new storage."""
from bisect import bisect_right
from collections import defaultdict
import struct
import os

# Two disjoint unused regions in the existing 2 MiB worker GM. All original
# A/B/C buffers, score scratch and 16 DMA landing slots stay disjoint.
REGIONS=((0xb0000,0x110000),(0x120000,0x180000))

def memory_views(t):
    # (address, rows, cols, row stride, column stride, elem bytes)
    kind=t[3];a=(t[4],t[7],t[9] if kind==1 else t[8],t[10],t[11],4 if kind==4 else 2)
    reads=[];writes=[]
    if kind==1:
        reads=[a,(t[5],t[9],t[8],t[12],t[13],2)]
        writes=[(t[6],t[7],t[8],t[14],t[15],t[26])]
    elif kind==2:
        reads=[a,(t[5],t[7] if t[16] in (1,3,4,6) else 1,t[8],t[12],t[13],2)]
        writes=[(t[6],t[7],t[8],t[14],t[15],2)]
    elif kind==9:
        reads=[a,(t[5],t[7],t[8],t[12],t[13],2),(t[34],1,t[8],t[36],t[37],2)]
        writes=[(t[35],t[7],t[8],t[14],t[15],2),(t[6],t[7],t[8],t[14],t[15],2)]
    elif kind==3:reads=[a];writes=[(t[6],t[7],t[8],t[14],t[15],2)]
    elif kind==4:
        reads=[a];writes=[(t[6],t[7],t[8],t[14],t[15],2),(t[27],t[7],t[20],t[20]*2,2,2)]
    elif kind==5:
        reads=[(t[4],1,1,t[32] or 2,t[32] or 2,t[32] or 2)]
        # Embedding is immutable; runtime token selects its row.
        writes=[(t[6],1,t[8],t[14],t[15],2)]
    elif kind==6:
        reads=[a];writes=[(t[6],1,1,t[32] or 2,t[32] or 2,t[32] or 2)]
    elif kind==8:
        reads=[(t[4],t[16]+t[7],t[8],t[8]*2,2,2),(t[5],t[16]+t[7],t[8],t[8]*2,2,2)]
    return reads,writes

def extent(v):
    a,r,c,rs,cs,e=v
    return a,a+(r-1)*rs+(c-1)*cs+e

def rectangles_overlap(v,w,storage):
    """Exact byte rectangles in an allocated tensor's physical rows.

    Unsupported strided views conservatively overlap. Transposed views are
    normalized before checking, so ordinary N slices do not become false WAWs.
    """
    def rectangle(view):
        a,r,c,rs,cs,e=view
        if rs==e and cs!=e:r,c,rs,cs=c,r,cs,rs
        if cs!=e or (r!=1 and rs!=storage.rs):return None
        row,col=divmod(a-storage.address,storage.rs)
        if row<0 or col+c*e>storage.rs:return None
        return row,row+r,col,col+c*e
    a,b=rectangle(v),rectangle(w)
    if a is None or b is None:return True
    return a[0]<b[1] and b[0]<a[1] and a[2]<b[3] and b[2]<a[3]

def plan(program,path):
    program.config['attention_residency']=os.environ.get('HYBRID_ATTENTION_RESIDENCY')=='1'
    program.config['attention_softmax_lookahead']=os.environ.get('HYBRID_ATTENTION_SOFTMAX_LOOKAHEAD')=='1'
    program.config['attention_task_completion']=os.environ.get('HYBRID_ATTENTION_TASK_COMPLETION')=='1'
    program.config['attention_direct_score']=os.environ.get('HYBRID_ATTENTION_DIRECT_SCORE')=='1'
    program.config['attention_packed_local']=os.environ.get('HYBRID_ATTENTION_PACKED_LOCAL')=='1'
    kv_cache=os.environ.get('HYBRID_ATTENTION_KV_CACHE')=='1'
    program.config['attention_kv_cache']=kv_cache
    program.config['attention_q_reuse']=kv_cache and os.environ.get('HYBRID_ATTENTION_Q_REUSE')=='1'
    program.config['attention_kv_prefetch']=kv_cache and os.environ.get('HYBRID_ATTENTION_KV_PREFETCH')=='1'
    regions=((0xb0000,0x110000),(0x120000,0x160000)) if kv_cache else REGIONS
    deep=os.environ.get('HYBRID_ATTENTION_DEEP')=='1'
    program.config['attention_deep']=deep
    concurrent=deep or os.environ.get('HYBRID_ATTENTION_CONCURRENT')=='1'
    program.config['attention_concurrent']=concurrent
    ffn_pipeline=os.environ.get('GOLEM_FFN_PRODUCER_PIPELINE')=='1'
    tasks=program.tasks;views=[memory_views(t) for t in tasks]
    checks=sorted(program.checks,key=lambda x:x[1].address)
    bases=[t.address for _,t in checks]
    def tensor(v):return bisect_right(bases,v[0])-1
    exact=program.config.get('exact_dependencies',False)
    def overlap(v,old,key):
        return not exact or rectangles_overlap(v,old,checks[key][1])
    # Coarse row intervals, with exact output/input rectangle bounding boxes.
    # Dependencies are conservative; only actual producers create RAW edges.
    writers=defaultdict(list);readers=defaultdict(list);dependencies=[]
    consumer_workers=defaultdict(set);consumers=defaultdict(set);last_use={};producer_by_task={}
    lane_last={}
    for i,(t,(rr,ww)) in enumerate(zip(tasks,views)):
        deps=set()
        if t[3]==7:dependencies.append([]);continue
        # Only Prefill QK and online Softmax may overlap. Other operations
        # drain both lanes. Softmax order preserves online job state updates.
        eligible=concurrent and t[2]==0 and (t[3]==4 or (t[3]==1 and (t[16]==1 or (deep and t[16]==2) or (ffn_pipeline and t[16]==0))) or (deep and t[3]==2))
        lanes=('sfu',) if eligible and t[3] in (2,4) else ('te',) if eligible else ('te','sfu')
        for lane in lanes:
            if (t[1],lane) in lane_last:deps.add(lane_last[t[1],lane])
            lane_last[t[1],lane]=i
        for v in rr:
            lo,hi=extent(v);key=tensor(v)
            for a,b,j,old in writers[key]:
                if lo<b and a<hi and overlap(v,old,key):
                    deps.add(j);consumer_workers[j].add(t[1]);consumers[j].add(i);last_use[j]=i
            readers[key].append((lo,hi,i,v))
        for v in ww:
            lo,hi=extent(v);key=tensor(v)
            for a,b,j,old in writers[key]+readers[key]:
                if lo<b and a<hi and overlap(v,old,key):deps.add(j)
            writers[key].append((lo,hi,i,v))
            producer_by_task[i]=v
        dependencies.append(sorted(deps-{i}))
    if concurrent:
        # Keep a QK score slot until the next full-lane operation, permitting
        # the following QK to use a distinct existing slot while SFU reads it.
        for i,t in enumerate(tasks):
            if t[2]==0 and t[3]==1 and t[16]==1 and i in last_use:
                barrier=next((j for j in range(i+1,len(tasks)) if tasks[j][1]==t[1]
                              and not (tasks[j][3]==4 or (tasks[j][3]==1 and tasks[j][16]==1))),None)
                if barrier is not None:last_use[i]=max(last_use[i],barrier)
    def output_consumers(i,v):
        lo,hi=extent(v);key=tensor(v)
        return {j for j in consumers[i] if any(lo<extent(r)[1] and extent(r)[0]<hi
                and tensor(r)==key and overlap(r,v,key) for r in views[j][0])}
    # Allocate pinned producer outputs only when every future reader is on
    # that same worker. Slots cannot be reused before the final consumer task
    # has retired (per-worker task order is an explicit dependency above).
    rotate_ffn=ffn_pipeline and os.environ.get('GOLEM_FFN_ROTATE_RESIDENT')=='1'
    resident_cursor={}
    free={w:list(regions) for w in range(program.workers)};live=defaultdict(list);resident={}
    def release(w,i):
        keep=[]
        for end,a,b in live[w]:
            if end<i:free[w].append((a,b))
            else:keep.append((end,a,b))
        live[w]=keep;free[w].sort();merged=[]
        for a,b in free[w]:
            if merged and merged[-1][1]==a:merged[-1]=(merged[-1][0],b)
            else:merged.append((a,b))
        free[w]=merged
    for i,t in enumerate(tasks):
        w=t[1];release(w,i)
        rr,ww=views[i]
        multi=os.environ.get('HYBRID_ATTENTION_RESIDENCY')=='1' and t[3]==4
        if (len(ww)!=1 and not multi) or t[3] in (5,6,8) or consumer_workers[i]!={w}:continue
        for output_index,v in enumerate(ww):
            a,r,c,rs,cs,e=v
            # Producer outputs are packed when stored locally. Admission does not
            # allow arbitrary address aliasing or cross-worker zero-cost sharing.
            if cs!=e:continue
            # KV is shared persistent HBM state, never an elided private output.
            if any(lo<rec[key]+rec['capacity']*rec['dim']*2 and rec[key]<hi
                   for rec in program.cache_records for key in ('k_address','v_address')
                   for lo,hi in [extent(v)]):continue
            size=(r*c*e+63)//64*64
            users=output_consumers(i,v)
            if not users:continue
            end=max(users)
            if concurrent and t[2]==0 and t[3]==1 and t[16]==1:end=max(end,last_use[i])
            rotating=rotate_ffn and t[2]==0 and t[3]==1 and t[16]==0 and t[7]==64 and t[9]==2048 and t[14]==16384 and t[8]==512
            choices=[(j,lo,hi) for j,(lo,hi) in enumerate(free[w]) if hi-lo>=size]
            if rotating:
                cursor=resident_cursor.get(w,regions[0][0])
                ahead=[(j,max(lo,cursor),hi) for j,lo,hi in choices if hi-max(lo,cursor)>=size]
                choices=sorted(ahead,key=lambda x:x[1]) if ahead else choices
            for j,lo,hi in choices:
                resident[(i,output_index)]=(lo,end,v)
                original_lo=free[w][j][0]
                fragments=[(original_lo,lo)] if original_lo<lo else []
                free[w][j:j+1]=fragments+[(lo+size,hi)]
                live[w].append((end,lo,lo+size))
                if rotating:resident_cursor[w]=lo+size
                break
    if concurrent:
        # Task indices are topological labels, not completion order across
        # TE/SFU lanes. The release fence must follow every reader, including
        # PV when a later-index scale operation can otherwise finish first.
        # P and scale have separate reader sets, so their lifetimes do not
        # force the independent SFU scale computation to wait for PV.
        for (producer,_),(_,end,v) in resident.items():
            dependencies[end]=sorted(set(dependencies[end])|(output_consumers(producer,v)-{end}))
        allocations=sorted((i,local,local+v[1]*v[2]*v[5],last,tasks[i][1])
                           for (i,_),(local,last,v) in resident.items())
        for j,(i,a,b,last,w) in enumerate(allocations):
            for old,c,d,end,ww in allocations[:j]:
                if old<i and ww==w and a<d and c<b:
                    dependencies[i]=sorted(set(dependencies[i])|{end})
    if os.environ.get('HYBRID_DISABLE_RESIDENCY')=='1':resident={}
    with (path/'schedule.bin').open('wb') as f:
        f.write(struct.pack('<Q',len(tasks)))
        for deps in dependencies:
            f.write(struct.pack('<Q',len(deps)))
            if deps:f.write(struct.pack('<'+'Q'*len(deps),*deps))
    with (path/'residency.bin').open('wb') as f:
        f.write(struct.pack('<Q',len(resident)))
        for (i,_),(local,last,v) in resident.items():f.write(struct.pack('<9Q',i,local,last,*v))
    return dict(dependency_edges=sum(map(len,dependencies)),resident_outputs=len(resident),
                dependency_precision='aligned byte rectangles with conservative strided fallback' if exact else 'conservative extent bounding boxes',
                reserved_ltcm_regions=regions,reserved_bytes=sum(b-a for a,b in regions),
                attention_kv_cache_region=(0x160000,0x180000) if kv_cache else None,
                residency='Pinned single-worker producer-consumer intervals; no HBM write/read for admitted outputs',
                scheduling='Task dependency DAG with per-worker order, global barrier only for phase switch',
                resident_tasks=sorted({i for i,_ in resident}))

def fuse_add_norm(program):
    """One SFU Add then RMSNorm descriptor, preserving rounded Add output."""
    by_wave=defaultdict(list)
    for i,t in enumerate(program.tasks):by_wave[t[0]].append((i,t))
    remove=set();count=0
    for wave in sorted(by_wave):
        before={t[1]:(i,t) for i,t in by_wave[wave] if t[3]==2 and t[16]==3}
        for j,n in by_wave.get(wave+1,[]):
            if n[3]!=2 or n[16]!=2 or n[1] not in before:continue
            i,a=before[n[1]]
            if a[6]!=n[4] or a[7:9]!=n[7:9] or a[14:16]!=n[10:12]:continue
            a[3]=9;a[34]=n[5];a[35]=a[6];a[6]=n[6];a[36]=n[12];a[37]=n[13]
            remove.add(j);count+=1
    program.tasks=[t for i,t in enumerate(program.tasks) if i not in remove]
    return count
