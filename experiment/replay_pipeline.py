#!/usr/bin/env python3
"""Replay accepted inputs/oracle without host recomputation or output injection.
Projection scheduling descriptors may change. Optional static weight packing
permutes initialized weights and their oracle bytes in place; all computed
expected outputs and KV bytes remain unchanged from the accepted request.
"""
import argparse,itertools,json,os,shutil,struct
from pathlib import Path
from types import SimpleNamespace
from run import run_prepared
from dataflow_plan import plan
from scheduling import partition_n, split_n

class Replay:
 def __init__(self,source,pipeline=False,coalesce=False,prefill=False,preserve_owner=False,packed_weights=False,retain_prefill_input=False,prefill_n_split=False,exact_dependencies=False):
  self.source=Path(source).resolve();self.manifest=json.loads((self.source/'manifest.json').read_text())
  self.config=dict(self.manifest['config'],gemv_pipeline=pipeline,gemv_coalesce=coalesce,prefill_single_row_n=prefill,prefill_preserve_owner=preserve_owner)
  if packed_weights and self.config.get('packed_weights'):raise ValueError('source weights are already packed')
  self.pack_weights=packed_weights
  self.config['packed_weights']=packed_weights or self.config.get('packed_weights',False)
  self.config['retain_prefill_input']=retain_prefill_input
  self.config['prefill_n_split']=prefill_n_split
  self.config['exact_dependencies']=exact_dependencies
  self.workers=self.config['workers'];self.cache_records=self.manifest['cache']
  self.checks=[(c['name'],SimpleNamespace(**{k:v for k,v in c.items() if k!='name'})) for c in self.manifest['checks']]
  with open(self.source/'program.bin','rb') as f:
   self.header=struct.unpack('<4Q',f.read(32));f.seek(32+self.header[3])
   tasks=[list(struct.unpack('<40Q',f.read(320))) for _ in range(self.header[2])]
  self.initial=range(self.header[3]) # length only, never used as simulation data
  self.tasks=[];shift=0
  for wave,group in itertools.groupby(tasks,key=lambda t:t[0]):
   group=list(group)
   if prefill and all(t[2]==0 and t[3]==1 and t[7]==1 and t[16]==0 and t[9]%64==0 for t in group) and sum(t[8] for t in group)>=self.workers*2048:
    if preserve_owner:
     stripes=(max(t[8] for t in group)+4095)//4096
     for stripe in range(stripes):
      for old in sorted(group,key=lambda t:t[1]):
       col=stripe*4096
       if col>=old[8]:continue
       t=old.copy();t[0]=wave+shift+stripe;t[8]=min(4096,old[8]-col)
       t[5]=old[5]+col*t[13];t[6]=old[6]+col*t[15]
       t[31]=13 if coalesce else 5 if pipeline else 3;self.tasks.append(t)
     shift+=stripes-1
    else:
     template=min(group,key=lambda t:t[5]);n=sum(t[8] for t in group)
     jobs=partition_n(n,self.workers,'parallel_n_prefetch',self.config['decode_tu_limit'])
     for j,(worker,col,count) in enumerate(jobs):
      t=template.copy();t[0]=wave+shift+j//self.workers;t[1]=worker;t[8]=count
      t[5]=template[5]+col*t[13];t[6]=template[6]+col*t[15]
      t[31]=13 if coalesce else 5 if pipeline else 3;self.tasks.append(t)
     shift+=(len(jobs)+self.workers-1)//self.workers-1
   else:
    for old in group:
     t=old.copy();t[0]+=shift
     if pipeline and t[2]==1 and t[3]==1 and t[31]:t[31]=13 if coalesce else 5
     self.tasks.append(t)
  if prefill_n_split:
   self.tasks=split_n(self.tasks,self.workers)
  if __import__('os').environ.get('HYBRID_ATTENTION_KV_AFFINITY')=='1':
   from attention_pipeline import kv_affinity
   kv_affinity(self)
  if __import__('os').environ.get('HYBRID_ATTENTION_CONCURRENT')=='1' or __import__('os').environ.get('HYBRID_ATTENTION_DEEP')=='1':
   from attention_pipeline import lookahead_qk
   lookahead_qk(self)
  if __import__('os').environ.get('HYBRID_ATTENTION_DIRECT_SCORE')=='1':
   from attention_pipeline import direct_scores
   direct_scores(self)
 def link_program(self,image,existing):
  if self.pack_weights or os.environ.get('HYBRID_ATTENTION_PIPELINE')=='1':
   raise ValueError('Shared replay image requires the final unchanged weight layout and task list')
  with existing.open('rb') as reference,(self.source/'program.bin').open('rb') as source:
   source.seek(32)
   if reference.read(32)!=struct.pack('<4Q',self.header[0],self.header[1],len(self.tasks),self.header[3]):
    raise ValueError('Shared replay image header differs')
   left=self.header[3]
   while left:
    chunk=min(left,4*1024*1024)
    if reference.read(chunk)!=source.read(chunk):
     raise ValueError('Shared replay image input differs')
    left-=chunk
   if reference.read()!=b''.join(struct.pack('<40Q',*task) for task in self.tasks):
    raise ValueError('Shared replay image task list differs')
  os.link(existing,image)

 def save(self,path):
  path=Path(path);path.mkdir(parents=True,exist_ok=True)
  image=path/'program.bin'
  shared_image=os.environ.get('HYBRID_REPLAY_IMAGE')
  if shared_image:
   self.link_program(image,Path(shared_image))
  else:
   shutil.copyfile(self.source/'program.bin',image)
  if __import__('os').environ.get('HYBRID_SHARED_ORACLE')=='1' and not self.pack_weights:
   __import__('os').link(self.source/'golden.bin',path/'golden.bin')
  else:shutil.copyfile(self.source/'golden.bin',path/'golden.bin')
  if self.pack_weights:
   from weight_layout import prepare_files
   prepare_files(self,image,path/'golden.bin')
  if not shared_image:
   with open(image,'r+b') as f:
    f.write(struct.pack('<4Q',self.header[0],self.header[1],len(self.tasks),self.header[3]))
    f.seek(32+self.header[3])
    for task in self.tasks:f.write(struct.pack('<40Q',*task))
    f.truncate()
  manifest=dict(self.manifest,config=self.config,tasks=len(self.tasks),waves=1+max(t[0] for t in self.tasks))
  if __import__('os').environ.get('HYBRID_ATTENTION_PIPELINE')=='1':
   from attention_pipeline import split_stages
   split_stages(self)
   # Persist changed descriptors before generating the dependency graph.
   with open(image,'r+b') as f:
    f.seek(32+self.header[3])
    for task in self.tasks:f.write(struct.pack('<40Q',*task))
   manifest['config']=self.config
  manifest['dataflow']=plan(self,path)
  if not self.config.get('attention_concurrent') and not self.config.get('attention_pipeline_tasks') and not self.config.get('attention_residency') and not self.config['prefill_single_row_n'] and not self.config['prefill_n_split'] and not self.config['exact_dependencies']:
   for name in ('schedule.bin','residency.bin'):
    assert (path/name).read_bytes()==(self.source/name).read_bytes(),'Replay changed original dependency/residency graph'
  (path/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
  unchanged=('Computed oracle outputs, KV bytes and non-weight initialization; static weights permuted in place' if self.pack_weights else 'Initial HBM bytes and full independent expected tensor image')
  changes=('Static projection weight layout and descriptor field 38; no additional HBM capacity' if self.pack_weights else 'Projection scheduling descriptors only')
  if self.config.get('attention_qk_lookahead'):changes+='; Attention QK/Softmax lookahead with explicit TE/SFU dependencies'
  if self.config.get('attention_kv_affinity_jobs'):changes+='; KV-head worker affinity'
  if self.config.get('attention_direct_score_tasks'):changes+='; single-reader destructive score handoff'
  if self.config['exact_dependencies']:changes+='; aligned rectangle dependency proof'
  if self.config['prefill_n_split']:changes+='; disjoint projection N stripes on idle workers'
  if self.config['retain_prefill_input']:changes+='; retain existing complete A scratch across N windows'
  (path/'replay.json').write_text(json.dumps(dict(source=str(self.source),unchanged=unchanged,changes=changes,packed_weights=self.pack_weights,pipeline=self.config['gemv_pipeline'],coalesce=self.config['gemv_coalesce'],prefill_single_row_n=self.config['prefill_single_row_n']),indent=2)+'\n')
  return image

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,help='Existing request with program.bin and golden.bin')
 p.add_argument('--out',required=True);p.add_argument('--gemv-pipeline',action='store_true');p.add_argument('--gemv-coalesce',action='store_true');p.add_argument('--prefill-single-row-n',action='store_true');p.add_argument('--prefill-preserve-owner',action='store_true');p.add_argument('--packed-weights',action='store_true');p.add_argument('--retain-prefill-input',action='store_true');p.add_argument('--prefill-n-split',action='store_true');p.add_argument('--exact-dependencies',action='store_true')
 a=p.parse_args()
 if a.gemv_coalesce and not a.gemv_pipeline:p.error('--gemv-coalesce requires --gemv-pipeline')
 program=Replay(a.source,a.gemv_pipeline,a.gemv_coalesce,a.prefill_single_row_n,a.prefill_preserve_owner,a.packed_weights,a.retain_prefill_input,a.prefill_n_split,a.exact_dependencies)
 print(json.dumps(run_prepared(program,a.out,sim_timeout=86400,max_cycles=10000000000),indent=2))
