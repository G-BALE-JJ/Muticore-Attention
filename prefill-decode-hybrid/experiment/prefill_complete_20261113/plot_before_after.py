from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

out = Path(__file__).resolve().parent
labels = ['Before\n(control_new)', 'After\n(final_share_scatter)']
tu = [16.51687, 18.934248727204775]
prefill = [5889203, 5137315]
colors = ['#9aa6b2', '#1f6f8b']
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 180,
    'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=True)

# TU utilization
ax = axes[0]
bars = ax.bar(labels, tu, color=colors, width=0.58, edgecolor='white', linewidth=0.8)
ax.set_ylabel('Native TU utilization (%)')
ax.set_title('(a) TU utilization')
ax.set_ylim(0, 24)
ax.grid(axis='y', color='#d9dee3', linewidth=0.7, alpha=0.8)
ax.set_axisbelow(True)
for b, v in zip(bars, tu):
    ax.text(b.get_x()+b.get_width()/2, v+0.55, f'{v:.2f}%', ha='center', va='bottom', fontsize=10)
ax.annotate('+2.42 percentage points\n(+14.65%)', xy=(1, tu[1]), xytext=(0.45, 21.5),
            arrowprops=dict(arrowstyle='->', color='#1f6f8b', lw=1.0),
            ha='center', va='center', color='#1f6f8b', fontsize=9)

# Prefill latency
ax = axes[1]
bars = ax.bar(labels, prefill, color=colors, width=0.58, edgecolor='white', linewidth=0.8)
ax.set_ylabel('Prefill latency (cycles)')
ax.set_title('(b) End-to-end Prefill latency')
ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x/1e6:.1f}M'))
ax.set_ylim(0, 6.7e6)
ax.grid(axis='y', color='#d9dee3', linewidth=0.7, alpha=0.8)
ax.set_axisbelow(True)
for b, v in zip(bars, prefill):
    ax.text(b.get_x()+b.get_width()/2, v+0.16e6, f'{v/1e6:.3f}M', ha='center', va='bottom', fontsize=10)
reduction = 100*(prefill[0]-prefill[1])/prefill[0]
ax.annotate(f'−{prefill[0]-prefill[1]:,} cycles\n(−{reduction:.2f}%)', xy=(1, prefill[1]), xytext=(0.52, 6.0e6),
            arrowprops=dict(arrowstyle='->', color='#1f6f8b', lw=1.0),
            ha='center', va='center', color='#1f6f8b', fontsize=9)

fig.suptitle('Prefill optimization: before vs. accepted configuration', fontsize=13, y=1.03)
fig.text(0.5, -0.045, 'S512/H2048/L2/16 workers, FP16, same hardware and memory configuration',
         ha='center', fontsize=8.5, color='#4f5b66')
for ext in ('pdf', 'svg', 'png'):
    fig.savefig(out / f'before_after_tu_prefill.{ext}', bbox_inches='tight')
