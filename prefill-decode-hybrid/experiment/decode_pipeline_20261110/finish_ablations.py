import json,os,subprocess,sys,time,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OUT=ROOT.parent/'docs/group_meeting_20261109/decode_pipeline_20261110'
env=dict(os.environ,PYTHONPATH='/tmp/jjgong-plot-tools'+(':'+os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''))
# Preserve the completed first comparison before the all-variant index replaces it.
while not (OUT/'comparison.json').exists():time.sleep(5)
initial=['REPORT.md','comparison.json','latency.csv','latency.png','latency.pdf','latency.svg','worker_0_utilization.png','worker_0_utilization.pdf','worker_0_utilization.svg','pipeline_overlap.png','pipeline_overlap.pdf','pipeline_overlap.svg','baseline','candidate']
detail=OUT/'combined_details';detail.mkdir(exist_ok=True)
for name in initial:
 src=OUT/name
 if not src.exists():continue
 if src.is_dir():shutil.copytree(src,detail/name,dirs_exist_ok=True)
 else:shutil.copyfile(src,detail/name)
for name,folder in [('formal_decode_only','decode_only_details'),('formal_owner_preserved','owner_preserved_details'),('formal_stream_only','stream_only_details')]:
 while True:
  try:v=json.loads((HERE/name/'validation.json').read_text())
  except (OSError,json.JSONDecodeError):time.sleep(5);continue
  if not v.get('passed'):raise RuntimeError(name+' validation failed')
  if v.get('architecture_audit')=='PASS':break
  time.sleep(5)
 print('Finalizing',name,flush=True)
 subprocess.run([sys.executable,str(HERE/'finalize.py'),'--candidate',name,'--out',str(OUT/folder)],env=env,check=True)
subprocess.run([sys.executable,str(HERE/'ablation_report.py')],env=env,check=True)
print('All formal ablations validated and summarized.',flush=True)
