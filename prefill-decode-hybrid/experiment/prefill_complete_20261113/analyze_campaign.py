"""Complete campaign acceptance, native occupancy, stages and fixed-resource floors."""
import json,sys,math,csv,re,hashlib,collections
from pathlib import Path
P=Path(__file__).resolve().parent;E=P.parent
sys.path.insert(0,str(E/'ltcm_bandwidth_20261113'))
from analyze import analyze,sha
NAMES=['norm0','scatter_v2','combined_v2','shared','norm1','control_new','combined_new','tiled_share','spread_fixed','spread_lm','spread_lm_base_scatter','lm_only','final_share','final_share_scatter','final_norm','final_tile1024','final_math','final_math_gap','vector_only','final_all']
FLAGS={'baseline':(1024,4,0,0,0),'norm0':(0,4,0,0,0),'scatter_v2':(1024,4,1,0,0),'combined_v2':(0,4,1,0,0),'shared':(0,4,1,2,0),'norm1':(0,1,1,0,0),'control_new':(1024,4,0,0,0),'combined_new':(0,4,1,0,0),'tiled_share':(0,4,1,2,1),'spread_fixed':(1024,4,1,0,0),'spread_lm':(1024,4,1,0,0),'spread_lm_base_scatter':(1024,4,0,0,0),'lm_only':(1024,4,0,0,0),'final_share':(1024,4,0,2,1),'final_share_scatter':(1024,4,1,2,1),'final_norm':(0,4,0,0,0),'final_tile1024':(1024,4,0,0,0),'final_math':(0,4,0,0,0),'final_math_gap':(1024,4,0,0,0),'vector_only':(1024,4,0,0,0),'final_all':(0,4,1,2,1)}
def one(path,name):
 cache=P/f'{name}_analysis.json'
 if cache.exists():
  r=json.loads(cache.read_text())
  r['flags']['math_interleave']=int(name in ['final_math','final_math_gap','final_all'])
  r['mapping_config']={k:v for k,v in json.load(open(path/'manifest.json'))['config'].items() if k in ['prefill_vector_spread','prefill_vector_moved_tasks','prefill_single_row_n','ffn_producer_tile_n']}
  return r
 r=analyze(path,256);r['name']=name;r['mapping_config']={k:v for k,v in json.load(open(path/'manifest.json'))['config'].items() if k in ['prefill_vector_spread','prefill_vector_moved_tasks','prefill_single_row_n','ffn_producer_tile_n']};r['flags']=dict(zip(['norm_gap','norm_rows','scatter_wave','share_width','tiled_share'],FLAGS[name]));r['flags']['math_interleave']=int(name in ['final_math','final_math_gap','final_all']);r['host_wall_time']=json.load(open(path/'host_timing.json'))
 b=r['bounds'];b['current_noc_cut']=math.ceil(max(r['hbm_read_bytes'],r['hbm_write_bytes'])/2048);b['combined_resource_floor']=max(b[k] for k in ['scheduled_tu_compute','current_hbm','current_noc_cut']);r['measured_over_resource_floor']=r['prefill_cycles']/b['combined_resource_floor']
 for l in r['ffn_layers']:
  b=l['bounds'];b['current_noc_cut']=math.ceil(max(b['current_read_bytes'],b['current_write_bytes'])/2048);b['noc_cut_bytes_per_cycle']=2048;b['ideal_io_noc_cut']=math.ceil(b['ideal_weights_only_bytes']/2048)
  b['algorithmic_resource_floor']=max(b[k] for k in ['compute','silu_rom','gate_multiply_alu','ideal_hbm','ideal_io_noc_cut']);b['current_traffic_resource_floor']=max(b['algorithmic_resource_floor'],b['current_noc_cut'],b['current_hbm'])
 flow=collections.Counter();share=collections.Counter()
 for line in open(path/'sst.log'):
  if line.startswith('[GEMM_WINDOW_FLOW]'):
   d=dict(re.findall(r'(\w+)=([^\s]+)',line))
   for k,v in d.items():
    if k.startswith(('phase_','wait_')) or k in ['active_cycles','output_compute_overlap']:flow[k]+=int(v)
  if line.startswith('[HYBRID_WEIGHT_SHARE]'):
   d=dict(re.findall(r'(\w+)=(\d+)',line));share['records']+=1
   assert int(d['released'])==1
   for k in ['requests','hbm_bytes','gm_read','gm_write']:share[k]+=int(d[k])
 r['whole_request_gemm_flow_core_cycles']=dict(flow);r['weight_sharing']=dict(share)
 cache.write_text(json.dumps(r,indent=2)+'\n');return r
if __name__=='__main__':
 rows=[one(E/'network_reference512_20261113/run','baseline')]
 for name in NAMES:
  path=P/name
  if not(path/'validation.json').exists():continue
  v=json.load(open(path/'validation.json'))
  if not v['passed']:raise AssertionError((name,v['failures']))
  rows.append(one(path,name))
 for r in rows:
  assert r['golden_sha256']==rows[0]['golden_sha256']
  # Sharing changes internal readiness; it does not change numerical work/program.
  if r['name'] not in ['spread_fixed','spread_lm','spread_lm_base_scatter','lm_only','final_share','final_share_scatter','final_norm','final_tile1024','final_math','final_math_gap','vector_only','final_all']:assert r['program_sha256']==rows[0]['program_sha256']
  assert r['bounds']['gemm_macs']==rows[0]['bounds']['gemm_macs']
 if any(r['name']=='control_new' for r in rows):assert (P/'control_new/trace.csv').read_bytes()==(E/'network_reference512_20261113/run/trace.csv').read_bytes()
 for r in rows:
  if r['name'] in ['control_new','combined_new','tiled_share','spread_fixed','spread_lm','spread_lm_base_scatter','lm_only','final_share','final_share_scatter','final_norm','final_tile1024','final_math','final_math_gap','vector_only','final_all']:
   control=next((x for x in rows if x['name']=='control_new'),None)
   if control is None:continue
  else:control=rows[0]
  assert r['libraries']==control['libraries'],r['name']
 # Both source revisions preserve defaults. Match each launch to an archived
 # source, and inspect instantiated SFU parameters rather than trusting flags.
 sources=[P/'real_config_initial.py',P/'real_config_math.py']
 hashes={sha(p) for p in sources}
 for r in rows:
  if r['name']=='baseline':continue
  path=E.parent/r['path']
  prov=json.load(open(path/'provenance.json'))
  assert prov['sha256']['experiment/real_config.py'] in hashes,r['name']
  norm=[];interleave=[]
  for line in open(path/'sst.log'):
   if line.startswith('[SFU_NORM_SCHEDULING]'):
    d=dict(re.findall(r'(\w+)=([^\s]+)',line));norm.append((int(d['active_rows']),int(d['admission_gap_cycles'])))
   if line.startswith('[SFU_MATH_INTERLEAVING]'):
    interleave.append(int(dict(re.findall(r'(\w+)=(\d+)',line))['enabled']))
  assert len(norm)==16 and set(norm)=={(r['flags']['norm_rows'],r['flags']['norm_gap'])},r['name']
  assert len(interleave)==16 and set(interleave)=={r['flags']['math_interleave']},r['name']
 selected=min(rows,key=lambda r:r['prefill_cycles'])['name']
 result=dict(unit='cycles',ticks_per_cycle=1000,rows=rows,selected_by_prefill=selected,all_candidate_names=NAMES,complete=len(rows)==len(NAMES)+1,wall_time_scope='Full Prefill+2Decode host run_prepared; concurrent campaign processes, not controlled host comparison.')
 (P/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
 for r in rows:print(r['name'],r['prefill_cycles'],r['full_request_cycles'],r['native_tu']['compute_utilization_percent'],r['hbm_read_bytes'],r['bounds'])
