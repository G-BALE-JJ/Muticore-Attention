import json,os,subprocess,sys,time
from pathlib import Path
here=Path(__file__).resolve().parent
while True:
 ready=True
 for name in ('formal_baseline','formal_candidate'):
  try:d=json.loads((here/name/'validation.json').read_text())
  except (OSError,json.JSONDecodeError):ready=False;continue
  if not d.get('passed'):raise RuntimeError(name+' failed numerical validation')
  if d.get('architecture_audit')!='PASS':ready=False
 if ready:break
 time.sleep(5)
env=dict(os.environ,PYTHONPATH='/tmp/jjgong-plot-tools'+(':'+os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''))
subprocess.run([sys.executable,str(here/'finalize.py')],env=env,check=True)
