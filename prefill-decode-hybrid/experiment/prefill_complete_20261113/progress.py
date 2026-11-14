import csv,json,struct
from pathlib import Path
P=Path(__file__).resolve().parent
for p in sorted(P.iterdir()):
 if not p.is_dir() or not (p/'trace.csv').exists():continue
 if (p/'INCOMPLETE.json').exists():
  print(p.name,'excluded:',json.load(open(p/'INCOMPLETE.json'))['status']);continue
 try:
  rows=list(csv.DictReader(open(p/'trace.csv')))
  if not rows:continue
  pre=[r for r in rows if r['mode']=='0'];v=json.load(open(p/'validation.json')) if (p/'validation.json').exists() else None
  with open(p/'program.bin','rb') as f:
   header=struct.unpack('<4Q',f.read(32));f.seek(32+header[3]);expected=0
   for _ in range(header[2]):expected+=struct.unpack('<40Q',f.read(320))[2]==0
  print(p.name,len(rows),'last_cycle',rows[-1]['end_cycle'],'prefill_tasks',f'{len(pre)}/{expected}',
        'complete_prefill_cycles' if len(pre)==expected else 'partial_progress_cycle',
        max(int(r['end_cycle']) for r in pre)-1,'PASS' if v and v['passed'] else 'running')
 except (ValueError,KeyError):pass
