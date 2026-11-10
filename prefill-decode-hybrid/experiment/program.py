"""Compile a single-request decoder graph and an independent FP16 reference.

Only the SST TU/TE/SFU execute the simulation graph. NumPy prepares inputs and
an oracle; its results are never copied into the simulator's input image.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import os
import struct
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'test/attention_cluster_8qk_8pv'))
from sfu_fp16_v5_reference import rmsnorm, silu_lut, exp_lut
from architecture import CONTRACT, LTCM_LAYOUT
from decode_mapping import partition_n
from sfu_fp16_v2_reference import online_tile, fp16_gemm, float_array_gemm, rope, half, mul, add

@dataclass
class Tensor:
    address: int
    rows: int
    cols: int
    rs: int
    cs: int = 2
    elem: int = 2
    def view(self, row=0, col=0, rows=None, cols=None):
        return Tensor(self.address+row*self.rs+col*self.cs,
                      self.rows-row if rows is None else rows,
                      self.cols-col if cols is None else cols, self.rs, self.cs, self.elem)
    def transpose(self):
        return Tensor(self.address, self.cols, self.rows, self.cs, self.rs, self.elem)

class Program:
    def __init__(self, managers=1, prompt=17, decode=2, layers=1, heads=4, kv_heads=2,
                 dim=64, intermediate=256, vocab=128, capacity=None, seed=11,decode_mapping='serial_n',
                 prefill_mapping='adaptive_2d',decode_tu_limit=64,hbm_node_mib=128,optimized_dataflow=False,
                 gemv_pipeline=False,prefill_single_row_n=False,gemv_coalesce=False,packed_weights=False,retain_prefill_input=False,prefill_n_split=False,exact_dependencies=False):
        if gemv_coalesce and not gemv_pipeline:raise ValueError('gemv_coalesce requires gemv_pipeline')
        if not 1 <= decode_tu_limit <= 64:raise ValueError('decode_tu_limit must be 1..64')
        if hbm_node_mib not in (128,256,512,1024,2048):raise ValueError('unsupported HBM node capacity')
        capacity = capacity if capacity is not None else prompt+decode+3
        if not 1 <= managers <= 16 or min(prompt, decode, layers, heads, kv_heads, dim, intermediate, vocab) <= 0:
            raise ValueError('positive shape and 1..16 managers required')
        if heads % kv_heads or dim % 2 or capacity < prompt+decode or vocab > 1048576:
            raise ValueError('invalid GQA/head dimension/KV capacity')
        if decode_mapping not in ('serial_n','parallel_n','parallel_n_prefetch'):raise ValueError('invalid Decode mapping')
        if prefill_mapping not in ('row_m','adaptive_2d'):raise ValueError('invalid Prefill mapping')
        self.config = dict(managers=managers, workers=managers*4, prompt=prompt, decode=decode,
                           layers=layers, heads=heads, kv_heads=kv_heads, dim=dim,
                           hidden=heads*dim, intermediate=intermediate, vocab=vocab,
                           capacity=capacity, seed=seed, requests=1,decode_mapping=decode_mapping,
                           prefill_mapping=prefill_mapping,decode_tu_limit=decode_tu_limit,hbm_node_mib=hbm_node_mib,optimized_dataflow=optimized_dataflow,token_id_bytes=4 if vocab>65536 else 2,
                           gemv_pipeline=gemv_pipeline,prefill_single_row_n=prefill_single_row_n,gemv_coalesce=gemv_coalesce,packed_weights=packed_weights,retain_prefill_input=retain_prefill_input,prefill_n_split=prefill_n_split,exact_dependencies=exact_dependencies,
                           memory_backend='bounded_interface_not_noc_or_ramulator',
                           architecture=CONTRACT,ltcm=LTCM_LAYOUT,attention_contract='hybrid-online-tile64-fp16-v5',
                           sfu_precision='fp16', sfu_nonlinear='lut', norm_reduction='tree')
        self.projection_reference=fp16_gemm
        if os.environ.get('HYBRID_REFERENCE_BACKEND','numpy')=='simd':
            from reference_gemm import fp16_gemm as simd_gemm
            self.projection_reference=simd_gemm
        self.config['reference_backend']=os.environ.get('HYBRID_REFERENCE_BACKEND','numpy')
        self.step=0; self.sticky=None; self.workers=managers*4; self.mode=0; self.wave=0; self.tasks=[]; self.names={}
        self.initial=bytearray(4096); self.golden=bytearray(4096);self.checks=[];self.rng=np.random.default_rng(seed)
        self.cache_records=[];self.caches=[];self.phase_tokens=[];self.attention_assignment=[];self.attention_segments=[]
    def array(self,t,buf=None):
        return np.ndarray((t.rows,t.cols), dtype='<f2' if t.elem==2 else '<f4',
                          buffer=self.golden if buf is None else buf,
                          offset=t.address, strides=(t.rs,t.cs))
    def allocate(self,rows,cols,name,values=None,elem=2):
        a=(len(self.initial)+63)//64*64;size=rows*cols*elem
        # No exported ndarray survives buffer resizing.
        self.initial.extend(bytes(a+size-len(self.initial)));self.golden.extend(bytes(a+size-len(self.golden)))
        t=Tensor(a,rows,cols,cols*elem,elem,elem);self.names[name]=t
        if values is not None:
            v=np.asarray(values).reshape(rows,cols);self.array(t)[:]=v;self.array(t,self.initial)[:]=v
        self.checks.append((name,t))
        return t
    def batch(self,kind,jobs,operation):
        for worker,args,fields in jobs:
            if not 0<=worker<self.workers:raise ValueError('worker index')
            f=[0]*40;f[:4]=[self.wave,worker,self.mode,kind];f[30]=self.step
            for k,v in fields.items():f[k]=int(v)
            if any(t[0]==self.wave and t[1]==worker for t in self.tasks[-self.workers:]):
                raise ValueError('two live tasks on one worker')
            self.tasks.append(f);operation(*args)
        self.wave+=1
    @staticmethod
    def fields(a,b,c):
        return {4:a.address,5:b.address if b else 0,6:c.address,7:a.rows,8:c.cols,
                10:a.rs,11:a.cs,12:b.rs if b else 0,13:b.cs if b else 0,14:c.rs,15:c.cs}
    def row_jobs(self,rows,max_rows=64):
        if self.sticky is not None:
            for start in range(0,rows,max_rows):yield [(self.sticky,start,min(max_rows,rows-start))]
            return
        if self.config.get('optimized_dataflow'):
            # Stable 64-row ownership aligns Norm/residual chunks with GEMM
            # row bands across the layer, enabling bounded local forwarding.
            groups={}
            for band in range(0,rows,64):
                worker=(band//64)%self.workers
                for j,start in enumerate(range(band,min(rows,band+64),max_rows)):
                    groups.setdefault((band//(64*self.workers),j),[]).append((worker,start,min(max_rows,rows-start,band+64-start)))
            for key in sorted(groups):yield groups[key]
            return
        chunk=min(max_rows,max(1,(rows+self.workers-1)//self.workers))
        jobs=[(j%self.workers,start,min(chunk,rows-start)) for j,start in enumerate(range(0,rows,chunk))]
        for begin in range(0,len(jobs),self.workers):yield jobs[begin:begin+self.workers]
    def copy(self,a,c):
        for chunk in self.row_jobs(a.rows):
            jobs=[]
            for w,r,n in chunk:
                x=a.view(r,0,n);y=c.view(r,0,n)
                jobs.append((w,(x,y),self.fields(x,None,y)))
            self.batch(3,jobs,lambda x,y:self.array(y).__setitem__(slice(None),self.array(x).copy()))
    def gemm(self,a,b,name,semantics=0,elem=2):
        assert a.cols==b.rows
        c=self.allocate(a.rows,b.cols,name,elem=elem)
        raw=[]
        single_row_n=self.mode==0 and semantics==0 and a.rows==1 and self.config['prefill_single_row_n'] and b.cols>=self.workers*2048 and a.cols%64==0
        if single_row_n:
            raw=[(worker,0,1,start,count) for worker,start,count in
                 partition_n(b.cols,self.workers,'parallel_n_prefetch',self.config['decode_tu_limit'])]
        elif self.mode==0:
            if semantics==0 and self.config['prefill_mapping']=='adaptive_2d':
                if a.rows<=64:
                    n_tiles=(b.cols+63)//64
                    tiles_per_worker=(n_tiles+self.workers-1)//self.workers
                    width=64*tiles_per_worker
                    for worker,start in enumerate(range(0,b.cols,width)):
                        raw.append((worker,0,a.rows,start,min(width,b.cols-start)))
                else:
                    chunks=[(start,min(64,a.rows-start)) for start in range(0,a.rows,64)]
                    for j,(r,n) in enumerate(chunks):raw.append((j%self.workers,r,n,0,b.cols))
            else:
                for group in self.row_jobs(a.rows):
                    raw += [(w,r,n,0,b.cols) for w,r,n in group]
        else:
            assert a.rows==1
            mapping=self.config['decode_mapping'] if semantics==0 else 'serial_n'
            raw=[(worker,0,1,start,count) for worker,start,count in
                 partition_n(b.cols,self.workers,mapping,self.config['decode_tu_limit'])]
        # Batch at most one task per worker, respecting row/N dependencies.
        pending=[]; used=set()
        def flush():
            if pending:
                def compute(x,y,z):
                    v=self.projection_reference(self.array(x),self.array(y)) if semantics==0 else float_array_gemm(self.array(x),self.array(y))
                    self.array(z)[:]=v
                self.batch(1,pending,compute);pending.clear();used.clear()
        for w,r,n,col,ncol in raw:
            if w in used:flush()
            x=a.view(r,0,n);y=b.view(0,col,cols=ncol);z=c.view(r,col,n,ncol)
            f=self.fields(x,y,z);f.update({9:a.cols,16:semantics,26:elem})
            parallel=single_row_n or (self.mode==1 and semantics==0 and self.config['decode_mapping']!='serial_n')
            f[31]=((13 if self.config['gemv_coalesce'] else 5) if self.config['gemv_pipeline'] else (3 if single_row_n or self.config['decode_mapping']=='parallel_n_prefetch' else 1)) if parallel else 0
            pending.append((w,(x,y,z),f));used.add(w)
        flush();return c
    def vector(self,a,b,name,op,out=None):
        c=out or self.allocate(a.rows,a.cols,name)
        def compute(x,y,z):
            av=self.array(x).copy();bv=self.array(y).copy()
            if op==1:
                out=av.copy()
                out[:,::2]=half(mul(av[:,::2],bv[:,::2])-mul(av[:,1::2],bv[:,1::2]))
                out[:,1::2]=add(mul(av[:,::2],bv[:,1::2]),mul(av[:,1::2],bv[:,::2]))
            elif op==2:out=rmsnorm(av,bv[0])
            elif op==3:out=add(av,bv)
            elif op==4:out=mul(av,bv)
            elif op==5:out=silu_lut(av)
            elif op==6:out=mul(silu_lut(av),bv)
            else:raise ValueError(op)
            self.array(z)[:]=out
        for chunk in self.row_jobs(a.rows,max_rows=max(1,min(64,8192//a.cols))):
            jobs=[]
            for w,r,n in chunk:
                x=a.view(r,0,n);y=b.view(r,0,n) if op in (1,3,4,6) else b;z=c.view(r,0,n)
                f=self.fields(x,y,z);f[16]=op;jobs.append((w,(x,y,z),f))
            self.batch(2,jobs,compute)
        return c
    def rope_table(self,position,rows,name):
        dim=self.config['dim'];p=np.arange(position,position+rows)[:,None];freq=10000.**(-np.arange(0,dim,2)/dim)
        table=np.empty((rows,dim));table[:,::2]=np.cos(p*freq);table[:,1::2]=np.sin(p*freq)
        return self.allocate(rows,dim,name,table)
    def attention(self,q,k,v,name,position,head):
        # Each query/head job keeps all K tiles on one worker. QK and PV use
        # the production Attention FP32 TU contract; the SFU stays full FP16.
        outputs=[];dim=q.cols;kv_tiles=(k.rows+63)//64
        for start in range(0,q.rows,64):
            n=min(64,q.rows-start);query=q.view(start,0,n);worker=(head*((q.rows+63)//64)+start//64)%self.workers
            segment_begin=len(self.tasks)
            self.sticky=worker
            self.attention_assignment.append(dict(phase=self.mode,head=head,query_begin=position+start,worker=worker,manager=worker//4))
            out=self.allocate(n,dim,f'{name}.q{start}.zero',np.zeros((n,dim)))
            m=l=None;job=1+len(self.attention_assignment)
            for kt,kbegin in enumerate(range(0,k.rows,64)):
                count=min(64,k.rows-kbegin)
                # For causal Prefill, never submit a tile fully masked for any
                # row. Split query bands at 64 so its last tile begins <= first query.
                if kbegin>position+start:break
                key=k.view(kbegin,0,count);value=v.view(kbegin,0,count)
                score=self.allocate(n,count,f'{name}.q{start}.k{kt}.score',elem=4)
                f=self.fields(query,key.transpose(),score);f.update({9:dim,16:1,26:4})
                self.batch(1,[(worker,(),f)],lambda:self.array(score).__setitem__(slice(None),float_array_gemm(self.array(query),self.array(key).T)))
                p=self.allocate(n,count,f'{name}.q{start}.k{kt}.p')
                scale=self.allocate(n,dim,f'{name}.q{start}.k{kt}.scale')
                # Last causal tile is defined per query band, not global KV count.
                effective_tiles=min(kv_tiles,(position+start)//64+1)
                state=online_tile(self.array(score).copy(),dim,m,l,final=kt+1==effective_tiles,key_begin=kbegin,row_begin=position+start,causal=True,exponential=exp_lut)
                m,l=state['m'],state['l']
                f=self.fields(score,None,p);f.update({20:dim,21:kt,22:effective_tiles,23:job,24:kbegin,25:position+start,27:scale.address})
                def soft_ref():
                    self.array(p)[:]=state['p'];self.array(scale)[:]=state['old_scale'][:,None]
                self.batch(4,[(worker,(),f)],soft_ref)
                partial=self.allocate(n,dim,f'{name}.q{start}.k{kt}.pv')
                f=self.fields(p,value,partial);f.update({9:count,16:2,26:2})
                self.batch(1,[(worker,(),f)],lambda:self.array(partial).__setitem__(slice(None),float_array_gemm(self.array(p),self.array(value))))
                scaled=self.vector(out,scale,f'{name}.q{start}.k{kt}.old',4)
                out=self.vector(scaled,partial,f'{name}.q{start}.k{kt}.out',3)
            outputs.append((start,out))
            self.attention_segments.append((segment_begin,len(self.tasks)))
        joined=self.allocate(q.rows,dim,name)
        for start,out in outputs:
            self.sticky=(head*((q.rows+63)//64)+start//64)%self.workers
            self.copy(out,joined.view(start,0,out.rows))
        self.sticky=None
        return joined
    def build(self):
        c=self.config;token_bytes=c['token_id_bytes'];token_dtype='<u4' if token_bytes==4 else '<u2';h=c['hidden'];d=c['dim'];hk=c['kv_heads'];heads=c['heads'];cap=c['capacity']
        weights=[]
        def weight(rows,cols,name):
            # Static projections are physically [N,K], matching the existing
            # TU tile packing and avoiding pathological strided HBM reads.
            values=self.rng.normal(0,1/np.sqrt(rows),(rows,cols))
            return self.allocate(cols,rows,name,values.T).transpose()
        embedding=self.allocate(c['vocab'],h,'embedding',self.rng.normal(0,1/np.sqrt(c['vocab']),(c['vocab'],h)))
        for layer in range(c['layers']):
            w={name:weight(rows,cols,f'l{layer}.{name}') for name,rows,cols in
               [('q',h,h),('k',h,hk*d),('v',h,hk*d),('o',h,h),('gate',h,c['intermediate']),('up',h,c['intermediate']),('down',c['intermediate'],h)]}
            w['norm1']=self.allocate(1,h,f'l{layer}.gamma1',np.ones(h));w['norm2']=self.allocate(1,h,f'l{layer}.gamma2',np.ones(h))
            weights.append(w)
            caches=[]
            for head in range(hk):
                kt=self.allocate(cap,d,f'l{layer}.h{head}.K',np.full((cap,d),-7.25));vt=self.allocate(cap,d,f'l{layer}.h{head}.V',np.full((cap,d),-6.5))
                caches.append((kt,vt));self.cache_records.append(dict(layer=layer,head=head,k_address=kt.address,v_address=vt.address,capacity=cap,dim=d))
            self.caches.append(caches)
        final_gamma=self.allocate(1,h,'final.gamma',np.ones(h));lm=weight(h,c['vocab'],'lm_head')
        tokens=self.rng.integers(0,c['vocab'],c['prompt'])
        token_input=self.allocate(1,c['prompt'],'prompt.tokens',np.zeros(c['prompt']),elem=token_bytes)
        self.array(token_input).view(token_dtype)[:]=tokens
        self.array(token_input,self.initial).view(token_dtype)[:]=tokens
        x=self.allocate(c['prompt'],h,'prefill.embedding')
        for begin in range(0,c['prompt'],self.workers):
            jobs=[]
            for row in range(begin,min(begin+self.workers,c['prompt'])):
                out=x.view(row,0,1);inp=token_input.view(0,row,1,1)
                f=self.fields(inp,embedding,out);f.update({8:h,9:c['vocab'],32:token_bytes})
                jobs.append((row-begin,(row,),f))
            self.batch(5,jobs,lambda row:self.array(x).__setitem__(row,self.array(embedding)[tokens[row]].copy()))
        previous=None
        for step in range(c['decode']+1):
            self.step=step
            pos=0 if step==0 else c['prompt']+step-1
            prefix='prefill' if step==0 else f'decode{step}'
            if step:
                if step==1:
                    self.mode=1;f=[0]*40;f[:4]=[self.wave,0,1,7];self.tasks.append(f);self.wave+=1
                token=int(self.array(previous).view(token_dtype)[0,0])
                x=self.allocate(1,h,f'{prefix}.embedding')
                f=self.fields(previous,embedding,x);f.update({8:h,9:c['vocab'],32:token_bytes})
                self.batch(5,[(0,(),f)],lambda:self.array(x).__setitem__(slice(None),self.array(embedding)[token:token+1].copy()))
            rows=x.rows
            rope_table=self.rope_table(pos,rows,f'{prefix}.rope_table')
            for layer,w in enumerate(weights):
                tag=f'{prefix}.l{layer}';residual=x
                norm=self.vector(x,w['norm1'],tag+'.rms1',2)
                q=self.gemm(norm,w['q'],tag+'.q');k=self.gemm(norm,w['k'],tag+'.k');v=self.gemm(norm,w['v'],tag+'.v')
                qr=self.allocate(rows,h,tag+'.qr');kr=self.allocate(rows,hk*d,tag+'.kr')
                for head in range(heads):self.vector(q.view(0,head*d,cols=d),rope_table,tag+'.ropeq',1,out=qr.view(0,head*d,cols=d))
                for head in range(hk):
                    self.vector(k.view(0,head*d,cols=d),rope_table,tag+'.ropek',1,out=kr.view(0,head*d,cols=d))
                    kc,vc=self.caches[layer][head]
                    self.copy(kr.view(0,head*d,cols=d),kc.view(pos,0,rows));self.copy(v.view(0,head*d,cols=d),vc.view(pos,0,rows))
                    fields={4:kc.address,5:vc.address,7:rows,8:d,9:cap,16:pos,20:layer,21:head}
                    self.batch(8,[(head%self.workers,(),fields)],lambda:None)
                attn=self.allocate(rows,h,tag+'.attention')
                # Independent head programs are packed onto available workers.
                # Only same-worker collisions delay a head; no fixed QK/PV roles.
                head_programs=[];base_wave=self.wave;base_task=len(self.tasks);base_segment=len(self.attention_segments)
                for head in range(heads):
                    begin=len(self.tasks);first_wave=self.wave
                    kc,vc=self.caches[layer][head//(heads//hk)]
                    o=self.attention(qr.view(0,head*d,cols=d),kc.view(0,0,pos+rows),vc.view(0,0,pos+rows),tag+f'.head{head}',pos,head)
                    self.sticky=(head*((rows+63)//64))%self.workers
                    self.copy(o,attn.view(0,head*d,cols=d));self.sticky=None
                    head_programs.append((first_wave,self.tasks[begin:]))
                if self.config['optimized_dataflow']:
                    # Each query-band/head online state remains contiguous on
                    # one worker. Pack independent jobs, rather than globally
                    # serializing all bands of a head before the next head.
                    load=[base_wave]*self.workers;packed=[];covered=set()
                    segments=self.attention_segments[base_segment:]
                    # Longest independent jobs first balances causal tail work.
                    segments=sorted(segments,key=lambda x:self.tasks[x[1]-1][0]-self.tasks[x[0]][0],reverse=True)
                    for first,last in segments:
                        commands=self.tasks[first:last];worker=min(range(self.workers),key=lambda w:load[w])
                        original=commands[0][0];end=max(t[0] for t in commands)
                        for task in commands:
                            copied=list(task);copied[0]=load[worker]+task[0]-original;copied[1]=worker
                            packed.append(copied)
                        load[worker]+=end-original+1;covered.update(range(first,last))
                    # Join/copy consumers follow all producing online jobs.
                    joins=[t for i,t in enumerate(self.tasks[base_task:],base_task) if i not in covered]
                    join_base=max(load);old_join=sorted({t[0] for t in joins});remap={w:join_base+i for i,w in enumerate(old_join)}
                    for task in joins:
                        copied=list(task);copied[0]=remap[task[0]];packed.append(copied)
                    self.tasks[base_task:]=sorted(packed,key=lambda t:(t[0],t[1]))
                    self.wave=1+max(t[0] for t in packed)
                else:
                    packed=[];occupied=set();last_wave=base_wave
                    for first_wave,commands in head_programs:
                        offset=0
                        while any((t[0]-first_wave+base_wave+offset,t[1]) in occupied for t in commands):offset+=1
                        for task in commands:
                            task[0]=task[0]-first_wave+base_wave+offset
                            occupied.add((task[0],task[1]));last_wave=max(last_wave,task[0]);packed.append(task)
                    self.tasks[base_task:]=sorted(packed,key=lambda t:(t[0],t[1]))
                    self.wave=last_wave+1
                o=self.gemm(attn,w['o'],tag+'.wo');x=self.vector(o,residual,tag+'.residual1',3)
                residual=x;norm=self.vector(x,w['norm2'],tag+'.rms2',2)
                gate=self.gemm(norm,w['gate'],tag+'.gate');up=self.gemm(norm,w['up'],tag+'.up')
                activation=self.vector(gate,up,tag+'.swiglu',6)
                down=self.gemm(activation,w['down'],tag+'.down');x=self.vector(down,residual,tag+'.residual2',3)
            norm=self.vector(x,final_gamma,prefix+'.finalnorm',2)
            logits=self.gemm(norm.view(rows-1,0,1),lm,prefix+'.logits')
            previous=self.allocate(1,1,prefix+'.token',elem=token_bytes)
            f=self.fields(logits,None,previous);f[8]=c['vocab'];f[32]=token_bytes
            token=int(np.argmax(self.array(logits)))
            self.batch(6,[(0,(),f)],lambda:self.array(previous).view(token_dtype).__setitem__((0,0),token))
            self.phase_tokens.append(token)
        if self.config.get('optimized_dataflow'):
            from dataflow_plan import fuse_add_norm
            self.config['fused_add_norm_tasks']=fuse_add_norm(self)
        if self.config.get('prefill_n_split'):
            from prefill_mapping import split_n
            self.tasks=split_n(self.tasks,self.workers)
        if self.config.get('packed_weights'):
            from weight_layout import prepare
            prepare(self)
        return self
    def save(self,path):
        path=Path(path);path.mkdir(parents=True,exist_ok=True)
        image=path/'program.bin'
        with image.open('wb') as f:
            f.write(struct.pack('<4Q',0x4859425249443031,self.workers,len(self.tasks),len(self.initial)))
            f.write(self.initial)
            for task in self.tasks:f.write(struct.pack('<40Q',*task))
        (path/'golden.bin').write_bytes(self.golden)
        manifest=dict(config=self.config,tasks=len(self.tasks),waves=self.wave,
                      tokens=self.phase_tokens,cache=self.cache_records,attention=self.attention_assignment,
                      checks=[dict(name=name,**vars(t)) for name,t in self.checks])
        if self.config.get('optimized_dataflow'):
            from dataflow_plan import plan
            manifest['dataflow']=plan(self,path)
        (path/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        return image
