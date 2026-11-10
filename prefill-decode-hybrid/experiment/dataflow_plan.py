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
    tasks=program.tasks;views=[memory_views(t) for t in tasks]
    checks=sorted(program.checks,key=lambda x:x[1].address)
    bases=[t.address for _,t in checks]
    def tensor(v):return bisect_right(bases,v[0])-1
    exact=program.config.get('exact_dependencies',False)
    def overlap(v,old,key):
        return not exact or rectangles_overlap(v,old,checks[key][1])
    # Coarse row intervals, with exact output/input rectangle bounding boxes.
    # Dependencies are conservative; only actual producers create RAW edges.
    writers=defaultdict(list);readers=defaultdict(list);last_worker={};dependencies=[]
    consumer_workers=defaultdict(set);last_use={};producer_by_task={}
    for i,(t,(rr,ww)) in enumerate(zip(tasks,views)):
        deps=set()
        if t[3]==7:dependencies.append([]);continue
        if t[1] in last_worker:deps.add(last_worker[t[1]])
        last_worker[t[1]]=i
        for v in rr:
            lo,hi=extent(v);key=tensor(v)
            for a,b,j,old in writers[key]:
                if lo<b and a<hi and overlap(v,old,key):
                    deps.add(j);consumer_workers[j].add(t[1]);last_use[j]=i
            readers[key].append((lo,hi,i,v))
        for v in ww:
            lo,hi=extent(v);key=tensor(v)
            for a,b,j,old in writers[key]+readers[key]:
                if lo<b and a<hi and overlap(v,old,key):deps.add(j)
            writers[key].append((lo,hi,i,v))
            producer_by_task[i]=v
        dependencies.append(sorted(deps-{i}))
    # Allocate pinned producer outputs only when every future reader is on
    # that same worker. Slots cannot be reused before the final consumer task
    # has retired (per-worker task order is an explicit dependency above).
    free={w:list(REGIONS) for w in range(program.workers)};live=defaultdict(list);resident={}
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
        if len(ww)!=1 or t[3] in (5,6,8) or consumer_workers[i]!={w}:continue
        v=ww[0];a,r,c,rs,cs,e=v
        # Producer outputs are packed when stored locally. Admission does not
        # allow arbitrary address aliasing or cross-worker zero-cost sharing.
        if cs!=e:continue
        # KV is shared persistent HBM state, never an elided private output.
        if any(lo<rec[key]+rec['capacity']*rec['dim']*2 and rec[key]<hi
               for rec in program.cache_records for key in ('k_address','v_address')
               for lo,hi in [extent(v)]):continue
        size=(r*c*e+63)//64*64
        for j,(lo,hi) in enumerate(free[w]):
            if hi-lo>=size:
                resident[i]=(lo,last_use[i],v)
                free[w][j]=(lo+size,hi);live[w].append((last_use[i],lo,lo+size));break
    if os.environ.get('HYBRID_DISABLE_RESIDENCY')=='1':resident={}
    with (path/'schedule.bin').open('wb') as f:
        f.write(struct.pack('<Q',len(tasks)))
        for deps in dependencies:
            f.write(struct.pack('<Q',len(deps)))
            if deps:f.write(struct.pack('<'+'Q'*len(deps),*deps))
    with (path/'residency.bin').open('wb') as f:
        f.write(struct.pack('<Q',len(resident)))
        for i,(local,last,v) in resident.items():f.write(struct.pack('<9Q',i,local,last,*v))
    return dict(dependency_edges=sum(map(len,dependencies)),resident_outputs=len(resident),
                dependency_precision='aligned byte rectangles with conservative strided fallback' if exact else 'conservative extent bounding boxes',
                reserved_ltcm_regions=REGIONS,reserved_bytes=sum(b-a for a,b in REGIONS),
                residency='Pinned single-worker producer-consumer intervals; no HBM write/read for admitted outputs',
                scheduling='Task dependency DAG with per-worker order, global barrier only for phase switch',
                resident_tasks=list(resident))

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
