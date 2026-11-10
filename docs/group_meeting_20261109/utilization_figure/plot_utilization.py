"""Paper-style TU utilization plot, sourced from formal acceptance statistics."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
SOURCE=ROOT/'prefill-decode-hybrid/experiment/optimized_dataflow_20261109/formal/tu_utilization.json'
a=json.loads(SOURCE.read_text())
keys=['prefill','decode','end_to_end']
labels=['Prefill','Decode','End-to-end']
phases=[a['phases'][k] for k in keys]
peak=[p['peak_spatial_utilization_percent'] for p in phases]
avg=[p['compute_utilization_percent'] for p in phases]
for p in phases:
 assert p['total_tus']==1024
 assert abs(p['compute_utilization_percent']-100*p['tu_busy_cycles']/(p['duration_cycles']*1024))<1e-9
 assert abs(p['peak_spatial_utilization_percent']-100*p['peak_simultaneously_computing_tus']/1024)<1e-9
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
 'font.size':11,'axes.labelsize':11,'xtick.labelsize':10.5,'ytick.labelsize':10,
 'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
 'savefig.facecolor':'white','hatch.linewidth':.7})
fig,axs=plt.subplots(1,2,figsize=(8.4,3.4))
colors=['#527B9F','#5C9587','#A9B1BB']
for ax,vals,limit,step,title,offset in [
 (axs[0],peak,50,10,'(a) Peak spatial utilization',.8),
 (axs[1],avg,5.5,1,'(b) Average TU compute utilization',.12)]:
 bars=ax.bar(range(3),vals,width=.54,color=colors,edgecolor='#303B44',linewidth=.7,zorder=3)
 for bar,hatch in zip(bars,['','///','..']):bar.set_hatch(hatch)
 ax.set_xticks(range(3),labels)
 ax.set_ylim(0,limit)
 ax.yaxis.set_major_locator(MultipleLocator(step))
 ax.set_ylabel('Utilization (%)')
 ax.set_title(title,fontsize=11.5,pad=12)
 ax.grid(axis='y',linewidth=.5,linestyle='--',color='#CED3D7',zorder=0)
 ax.spines[['top','right']].set_visible(False)
 ax.tick_params(direction='out',length=3,width=.7)
 for bar,v in zip(bars,vals):
  label=f'{v:.3f}%' if v<1 else f'{v:.2f}%'
  ax.text(bar.get_x()+bar.get_width()/2,v+offset,label,ha='center',va='bottom',fontsize=10)
fig.subplots_adjust(left=.085,right=.985,bottom=.16,top=.84,wspace=.35)
for ext in ['png','pdf','svg']:
 fig.savefig(OUT/f'tu_utilization.{ext}',dpi=600,bbox_inches='tight',pad_inches=.08)
plt.close(fig)
with (OUT/'tu_utilization.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['phase','peak_spatial_utilization_percent','average_tu_compute_utilization_percent','peak_simultaneous_tus','total_tus'])
 for name,p in zip(labels,phases):w.writerow([name,p['peak_spatial_utilization_percent'],p['compute_utilization_percent'],p['peak_simultaneously_computing_tus'],p['total_tus']])
print(OUT/'tu_utilization.png')
