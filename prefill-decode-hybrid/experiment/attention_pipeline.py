"""Attention scheduling candidates with explicit dependencies and fixed resources.

Same-worker lookahead, KV-head affinity and single-reader score handoff are
independent candidates. The older cross-worker split remains opt-in; it uses
actual HBM and requires its own end-to-end acceptance.
"""
from bisect import bisect_right


def split_stages(program):
    workers=program.workers
    if workers<2 or workers%2:
        raise ValueError('Attention stage split requires an even worker count')
    checks=sorted(program.checks,key=lambda item:item[1].address)
    bases=[t.address for _,t in checks]
    def attention_output(t):
        index=bisect_right(bases,t[6])-1
        if index<0:return False
        name=checks[index][0]
        return '.head' in name and '.q' in name
    count=0
    for t in program.tasks:
        if t[2]!=0:continue
        # Preserve job ownership for all online state and output recurrences.
        if t[3]==4 or (t[3] in (1,2) and attention_output(t)):
            if t[3]==1 and t[16]==1:
                t[1]%=workers//2
            else:
                t[1]=t[1]%(workers//2)+workers//2
            count+=1
    program.config['attention_pipeline_tasks']=count
    return count


def lookahead_qk(program):
    """Move only next-tile QK before previous PV/update, preserving SFU order."""
    tasks=program.tasks[:]
    # Per-worker lookahead avoids changing ownership or FP16 recurrence order.
    for worker in range(program.workers):
        qks=[t for t in tasks if t[1]==worker and t[2]==0 and t[3]==1 and t[16]==1]
        for qk in qks:
            index=next(i for i,t in enumerate(tasks) if t is qk)
            # Same query band and layer: identical input base/shape/strides.
            previous=None
            for j in range(index-1,-1,-1):
                t=tasks[j]
                if t[1]!=worker:continue
                if t[3]==1 and t[16]==1:
                    if (t[4],t[7],t[10],t[11])==(qk[4],qk[7],qk[10],qk[11]):previous=j
                    break
            if previous is None:continue
            soft=next((j for j in range(previous+1,index) if tasks[j][1]==worker and tasks[j][3]==4),None)
            if soft is not None:
                insert=soft+1
                windowed=__import__('os').environ.get('HYBRID_ATTENTION_SOFTMAX_LOOKAHEAD')=='1'
                if windowed:
                    # A bounded one-tile lookahead: do not gather every QK
                    # ahead of every PV. Alternate QK(j+1) then PV(j).
                    insert=next((j for j in range(soft+1,index) if tasks[j][1]==worker and tasks[j][3]==1 and tasks[j][16]==2 and tasks[j][4]==tasks[soft][6]),insert)
                tasks.pop(index);tasks.insert(insert,qk)
                if windowed:
                    next_soft=next((j for j in range(insert+1,len(tasks)) if tasks[j][1]==worker and tasks[j][3]==4 and tasks[j][4]==qk[6]),None)
                    if next_soft is not None:
                        task=tasks.pop(next_soft);tasks.insert(insert+1,task)
    # Wave is a label in DAG mode; keep trace keys unique after reordering.
    for i,t in enumerate(tasks):t[0]=i
    program.tasks=tasks
    program.config['attention_qk_lookahead']=True


def kv_affinity(program):
    """Balance query bands inside disjoint KV-head worker pools for GQA reuse."""
    import re
    from collections import defaultdict
    hk=program.config['kv_heads'];hq=program.config['heads']
    if program.workers<hk or program.workers%hk:
        raise ValueError('KV affinity requires workers divisible by KV heads')
    checks=sorted(program.checks,key=lambda item:item[1].address)
    bases=[t.address for _,t in checks];jobs=defaultdict(list)
    for t in program.tasks:
        if t[2]!=0 or t[3] not in (1,2,4):continue
        j=bisect_right(bases,t[6])-1
        if j<0:continue
        match=re.fullmatch(r'prefill\.l(\d+)\.head(\d+)\.q(\d+)\..+',checks[j][0])
        if match:jobs[tuple(map(int,match.groups()))].append(t)
    loads=defaultdict(int);pool=program.workers//hk
    for key,commands in sorted(jobs.items(),key=lambda kv:(kv[0][0],-len(kv[1]),kv[0][1:])):
        layer,head,q=key;group=head//(hq//hk)
        worker=min(range(group*pool,(group+1)*pool),key=lambda w:loads[layer,w])
        loads[layer,worker]+=len(commands)
        for t in commands:t[1]=worker
    program.config['attention_kv_affinity_jobs']=len(jobs)
    return len(jobs)


def direct_scores(program):
    """Destructive SFU handoff only for a score with one exact reader."""
    from dataflow_plan import memory_views,extent
    readers=[]
    for i,t in enumerate(program.tasks):
        rr,_=memory_views(t)
        readers.extend((i,v) for v in rr)
    admitted=0
    for i,t in enumerate(program.tasks):
        if t[2]!=0 or t[3]!=4:continue
        score=(t[4],t[7],t[8],t[10],t[11],4);a,b=extent(score)
        uses=[(j,v) for j,v in readers if extent(v)[0]<b and a<extent(v)[1]]
        if uses==[(i,score)]:t[38]=1;admitted+=1
    program.config['attention_direct_score_tasks']=admitted
    return admitted
