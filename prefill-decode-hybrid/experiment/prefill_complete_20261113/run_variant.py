"""Fixed-resource complete campaign; configure software scheduling together."""
import argparse,os,runpy,sys
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
import run as run_module
# Freeze validated transports, avoiding races in the shared make tree.
run_module.network_libraries=lambda:[P/'network_libs']
p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
p.add_argument('--norm-gap',type=int,default=0);p.add_argument('--norm-rows',type=int,default=4)
p.add_argument('--scatter-wave',type=int,choices=[0,1],default=1)
p.add_argument('--tiled-share',action='store_true')
p.add_argument('--spread-vector',action='store_true')
p.add_argument('--parallel-lm-head',action='store_true')
p.add_argument('--math-interleave',action='store_true')
a,rest=p.parse_known_args()
os.environ['GOLEM_HYBRID_WEIGHT_SHARE_TILED']=str(int(a.tiled_share))
os.environ['HYBRID_SFU_MATH_INTERLEAVING']=str(int(a.math_interleave))
assert a.norm_gap>=0 and 1<=a.norm_rows<=4
os.environ.update(HYBRID_NORM_ADMISSION_GAP=str(a.norm_gap),HYBRID_NORM_ACTIVE_ROWS=str(a.norm_rows),GOLEM_REUSE_WINDOW_SCATTER_WAVE=str(a.scatter_wave),HYBRID_NOC_BW='512GB/s',HYBRID_NOC_XBAR_BW='1024GB/s',HYBRID_GM_LINK_BW='256GB/s',HYBRID_HBM_NIC_BW='512GB/s')
if a.spread_vector or a.parallel_lm_head:
 from replay_pipeline import Replay
 from spread_vectors import transform
 original_init=Replay.__init__
 def spread_init(self,*args,**kwargs):
  if a.parallel_lm_head:kwargs['prefill']=True
  original_init(self,*args,**kwargs)
  if a.spread_vector:transform(self)
 Replay.__init__=spread_init
script=P.parent/'ffn_fine_20261112/run_fine.py'
sys.argv=[str(script),*rest];runpy.run_path(str(script),run_name='__main__')
