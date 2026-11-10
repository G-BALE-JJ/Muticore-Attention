"""Show actual native programming/computation overlap of selected formal run."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE.parents[2]/'docs/group_meeting_20261109/decode_pipeline_20261110'
source=HERE/'formal_stream_only';perf=json.loads((source/'performance.json').read_text());lo=perf['decode']['start_cycle']*1000
compute=[];program=[];scatter=[]
for line in open(source/'sst.log'):
 if 'domain=array ' not in line or 'core=0 ' not in line:continue
 f=dict(s.split('=',1) for s in line.split() if '=' in s)
 if f.get('core')!='0':continue
 a,b=int(f['start_tick']),int(f['done_tick'])
 if a<lo:continue
 if f['resource']=='compute':compute.append((a/1000,b/1000))
 elif f['resource']=='matrix_broadcast':program.append((a/1000,b/1000))
 elif f['resource']=='input_scatter':scatter.append((a/1000,b/1000))
 if len(compute)>=300 and len(program)>=300:break
match=next((c,p) for c in compute for p in program if max(c[0],p[0])<min(c[1],p[1]))
start=min(match[0][0],match[1][0])-20;end=max(match[0][1],match[1][1])+60
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
fig,ax=plt.subplots(figsize=(8.5,2.8))
for y,(vals,label,color) in enumerate([(program,'Weight programming','#527B9F'),(scatter,'Input scatter','#B7C1CB'),(compute,'Native TU computation','#5C9587')]):
 for a,b in vals:
  if a>=end or b<=start:continue
  ax.broken_barh([(a-start,b-a)],(y-.27,.54),facecolors=color,edgecolors='#33404A',linewidth=.6,zorder=3)
ax.set_xlim(0,end-start);ax.set_ylim(2.5,-.6);ax.set_yticks([0,1,2],['Weight programming','Input scatter','TU computation']);ax.set_xlabel('Cycles from selected interval start');ax.set_title('Selected formal Decode: native programming / computation overlap — worker 0',fontsize=10)
ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.grid(axis='x',linewidth=.5,linestyle='--',color='#D0D6DC',zorder=0)
fig.tight_layout()
for ext in ('png','pdf','svg'):fig.savefig(OUT/f'selected_pipeline_overlap.{ext}',dpi=400,bbox_inches='tight')
plt.close(fig)
(OUT/'selected_pipeline_overlap.json').write_text(json.dumps(dict(source=str(source),worker=0,phase='decode',absolute_start_cycle=start,absolute_end_cycle=end,computation_interval_cycles=match[0],programming_interval_cycles=match[1]),indent=2)+'\n')
print(OUT/'selected_pipeline_overlap.png')
