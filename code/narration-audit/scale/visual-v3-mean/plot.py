import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import csv
from pathlib import Path
p=Path('results')
def read(name):
    with (p/name).open() as f:return list(csv.DictReader(f))
runs=read('comparison.csv')


plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#34465b','text.color':'#162f46','xtick.color':'#40546b','ytick.color':'#40546b'})
fig,axs=plt.subplots(2,2,figsize=(12,8))
fig.subplots_adjust(left=.07,right=.97,top=.775,bottom=.105,hspace=.47,wspace=.22)
fig.text(.07,.937,'Ego4D  /  Mean pooling vs. vision_end',fontsize=21,weight='bold')
fig.text(.07,.892,'Step 2     •     24 held-out videos     •     12,288 query images     •     64 candidate chunks per bank',color='#526679')
palette={'V3 mean QK':'#932f70','V3 Q112':'#007d72','V3 single':'#d56825','Slots':'#59639c'}
def get(rows,k,m=1):return [float(r[k])*m for r in rows]
for a,title in zip(axs.flat,['Chunk R@1','Access loss per query and head','Chunk R@1 from sparse reads','Gold chunk probability before top-k']):
    a.set_title(title,loc='left',fontsize=13,weight='bold',pad=10)
    a.grid(axis='y',c='#e3eaf0')
    a.set_axisbelow(True)
    a.tick_params(length=0,pad=6)
    a.set_xticks([0,256,512,768,1024])
    a.set_xlabel('Training step')
    if a!=axs[0,1]:
        a.yaxis.set_major_formatter(mt.PercentFormatter(100,decimals=0))
        a.set_ylim(bottom=0,auto=True)
for a,k,scale in [(axs[0,0],'R1',100),(axs[0,1],'access',1),(axs[1,0],'sparse_R1',100),(axs[1,1],'mass',100)]:
    for name,c in palette.items():
        rows=[r for r in runs if r['run']==name]
        a.plot(get(rows,'step'),get(rows,k,scale),color=c,lw=2,marker='o',ms=4,label='V3 vision_end' if name=='V3 single' else name)
    if a==axs[0,0]:fig.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.52,.888),frameon=False,ncol=4,fontsize=10)
fig.text(.07,.023,'V3 mean QK and V3 vision_end use one query per image. Q112 retrieves independently at 112 positions. Slots uses a different memory architecture.',fontsize=9,color='#526679')
plt.savefig(p/'comparison.png',dpi=170)
