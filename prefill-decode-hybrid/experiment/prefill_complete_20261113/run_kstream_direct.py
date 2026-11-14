"""K-stream with bounded producer-to-Down LTCM forwarding."""
import argparse, bisect, os, runpy, sys
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'ffn_pipeline_20261111'))
import tile_producers
original=tile_producers.transform
ap=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
ap.add_argument('--kstream',action='store_true')
ap.add_argument('--share-width',type=int,choices=[0,2,4],default=2);ap.add_argument('--tiled-share',action='store_true')
ap.add_argument('--spread-vector',action='store_true');ap.add_argument('--parallel-lm-head',action='store_true')
a,rest=ap.parse_known_args()
def transform(r,width=512):
 original(r,width)
 if not a.kstream:return
 checks=sorted(r.checks,key=lambda x:x[1].address);bs=[t.address for _,t in checks]
 def name(t):return checks[bisect.bisect_right(bs,t[6])-1][0]
 out=[];i=0
 while i<len(r.tasks):
  old=r.tasks[i];nm=name(old)
  if old[2]!=0 or not nm.endswith('.gate'):out.append(old);i+=1;continue
  prefix=nm[:-4];j=i
  while j<len(r.tasks) and name(r.tasks[j]) in {prefix+s for s in ['gate','up','swiglu','down']}:j+=1
  jobs=r.tasks[i:j];down=[t for t in jobs if name(t)==prefix+'down'];assert len(down)==16
  swi=next(x.address for n,x in checks if n==prefix+'swiglu')
  for col in range(0,8192,width):
   local=0
   for stage in ['gate','up','swiglu']:
    for task in jobs:
     if name(task)!=prefix+stage:continue
     base=next(x.address for n,x in checks if n==prefix+stage)
     if ((task[6]-base)%task[14])//2!=col:continue
     t=task.copy()
     out.append(t)
   for task in down:
    t=task.copy();t[4]+=col*task[11];t[5]+=(col//64)*8192;t[9]=width
    t[33]=(1 if col+width<8192 else 0)|(2 if col else 0)
    out.append(t)
  i=j
 r.tasks=out;r.config['ffn_kstream']=True
tile_producers.transform=transform
os.environ.update(GOLEM_FFN_OUTPUT_PIPELINE='1',GOLEM_REUSE_WINDOW_OUTPUT_OVERLAP='1',
                  GOLEM_HYBRID_WEIGHT_SHARE=str(a.share_width),
                  GOLEM_HYBRID_WEIGHT_SHARE_TILED=str(int(a.tiled_share)))
script=P.parent/'ffn_pipeline_20261111/run_pipeline.py'
sys.argv=[str(script),*rest];runpy.run_path(str(script),run_name='__main__')
