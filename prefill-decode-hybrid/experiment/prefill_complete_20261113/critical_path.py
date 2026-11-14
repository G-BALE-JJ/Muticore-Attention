"""Observed DAG predecessor accounting, not a causal resource-wait graph."""
import bisect, collections, json, sys
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'ffn_weight_share_20261111'))
from analyze_candidates import load_ordered

def analyze(path):
 tasks,rows,deps,_=load_ordered(path)
 checks=sorted(json.loads((path/'manifest.json').read_text())['checks'],key=lambda c:c['address'])
 bases=[c['address'] for c in checks]
 def name(i):return checks[bisect.bisect_right(bases,tasks[i][6])-1]['name']
 i=max((i for i in rows if tasks[i][2]==0),key=lambda i:rows[i]['end_cycle'])
 total=rows[i]['end_cycle']-1
 chain=[];categories=collections.Counter();operators=collections.Counter()
 while i in rows:
  r=rows[i];parent=max((j for j in deps[i] if j in rows),key=lambda j:rows[j]['end_cycle'],default=None)
  ready=rows[parent]['end_cycle'] if parent is not None else 1
  bs=[ready,r['start_cycle'],r['worker_start_cycle'],r['worker_end_cycle'],r['end_cycle']]
  assert bs==sorted(bs),(i,bs)
  for a,b,cat in zip(bs,bs[1:],['admission','dispatch','execution','completion']):
   if a==b:continue
   chain.append(dict(task=i,name=name(i),category=cat,start=a,end=b,cycles=b-a))
   categories[cat]+=b-a
   if cat=='execution':operators[name(i)]+=b-a
  if parent is None:break
  i=parent
 assert sum(categories.values())==total
 return dict(prefill_cycles=total,categories=dict(categories),execution_by_tensor=dict(operators),chain=sorted(chain,key=lambda z:z['start']),limitation='Execution includes opaque resource waits. Latest predecessor accounting closes latency but is not a fully causal resource DAG.')

if __name__=='__main__':
 c=json.loads((P/'comparison.json').read_text())
 assert c['complete']
 names=['control_new',c['selected_by_prefill']]
 result={n:analyze(P/n if n!='baseline' else P.parent/'network_reference512_20261113/run') for n in dict.fromkeys(names)}
 (P/'critical_path.json').write_text(json.dumps(result,indent=2)+'\n')
 for n,r in result.items():print(n,r['categories'],r['execution_by_tensor'])
