"""Plot measured events, not a schematic or a synthesized timing claim."""
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/'docs/group_meeting_20261109/decode_pipeline_20261110'
OUT.mkdir(parents=True,exist_ok=True)
events=defaultdict(list)
for line in open(HERE/'final_micro_adaptive/sst.log'):
 if 'domain=array ' not in line:continue
 f=dict(s.split('=',1) for s in line.split() if '=' in s)
 if f.get('core')!='0' or f['resource'] not in ('compute','matrix_broadcast','input_scatter'):continue
 if len(events[f['resource']])<4:events[f['resource']].append((int(f['start_tick'])/1000,int(f['done_tick'])/1000))
 if all(len(events[k])==4 for k in ('compute','matrix_broadcast','input_scatter')):break
origin=min(a for a,b in events['matrix_broadcast'])
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
fig,ax=plt.subplots(figsize=(8.5,3.7))
for y,(key,label,color) in enumerate([('matrix_broadcast','Weight programming','#527B9F'),('input_scatter','Input scatter','#B7C1CB'),('compute','Native TU computation','#5C9587')]):
 for i,(a,b) in enumerate(events[key]):
  row=y+i if key=='compute' else y
  ax.broken_barh([(a-origin,b-a)],(row-.28,.56),facecolors=color,edgecolors='#33404A',linewidth=.6,zorder=3)
  if key!='input_scatter':ax.text((a+b)/2-origin,row,str(i),ha='center',va='center',fontsize=9,color='white')
end=max(b-origin for v in events.values() for a,b in v)
ax.set_xlim(-3,end+3);ax.set_ylim(5.55,-.6);ax.set_yticks([0,1,2,3,4,5],['Weight programming','Input scatter','TU 0 compute','TU 1 compute','TU 2 compute','TU 3 compute'])
ax.set_xlabel('Cycles since first weight-programming event');ax.set_title('Measured programming / computation overlap — worker 0, first four N tiles',fontsize=10)
ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.grid(axis='x',linewidth=.5,linestyle='--',color='#D0D6DC',zorder=0)
fig.tight_layout()
for ext in ('png','pdf','svg'):fig.savefig(OUT/f'pipeline_overlap.{ext}',dpi=400,bbox_inches='tight')
plt.close(fig)
print(OUT/'pipeline_overlap.png')
