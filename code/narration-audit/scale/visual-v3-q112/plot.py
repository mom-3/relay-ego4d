import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import csv
from pathlib import Path
p=Path('results')
def read(name):
    with (p/name).open() as f:return list(csv.DictReader(f))
runs=read('three_runs.csv')
curve=[r for r in read('curve.csv') if r['split']=='val']
agg=read('aggregation.csv')
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#34465b','text.color':'#162f46','xtick.color':'#40546b','ytick.color':'#40546b'})
fig,axs=plt.subplots(2,2,figsize=(12,8))
fig.subplots_adjust(left=.07,right=.97,top=.81,bottom=.105,hspace=.47,wspace=.22)
fig.text(.07,.937,'Ego4D  /  Frame retrieval with 112 visual queries',fontsize=21,weight='bold')
fig.text(.07,.892,'Step 2     •     24 held-out videos     •     12,288 query images     •     64 candidate chunks per bank',color='#526679')
palette={'V3 Q112':'#007d72','V3 single':'#d56825','Slots':'#59639c'}
def get(rows,k,m=1):return [float(r[k])*m for r in rows]
for a,title in zip(axs.flat,['Chunk R@1','Access loss per query and head','R@1 by number of positions averaged','Q112 retrieval during training']):
    a.set_title(title,loc='left',fontsize=13,weight='bold',pad=10)
    a.grid(axis='y',c='#e3eaf0')
    a.set_axisbelow(True)
    a.tick_params(length=0,pad=6)
    if a!=axs[1,0]:
        a.set_xticks([0,256,512,768,1024])
        a.set_xlabel('Training step')
    if a!=axs[0,1]:
        a.yaxis.set_major_formatter(mt.PercentFormatter(100,decimals=0))
        a.set_ylim(bottom=0,auto=True)
for a,k,scale in [(axs[0,0],'R1',100),(axs[0,1],'access',1)]:
    for name,c in palette.items():
        rows=[r for r in runs if r['run']==name]
        a.plot(get(rows,'step'),get(rows,k,scale),color=c,lw=2,marker='o',ms=4,label=name)
    a.legend(loc='best',frameon=False,fontsize=9)
a=axs[1,0]
x=get(agg,'positions')
a.set_xscale('log',base=2)
a.fill_between(x,get(agg,'lo',100),get(agg,'hi',100),color='#d0eee8')
a.plot(x,get(agg,'R1',100),color=palette['V3 Q112'],lw=2,marker='o',ms=5)
a.set_xticks(x,[str(int(i)) for i in x])
a.set_xlabel('Positions per group at step 1,024')
a=axs[1,1]
for name,k,c in [('Whole image','R1','#007d72'),('Single position','token_R1','#8f538d'),('Top-16 read','sparse_R1','#407ec4')]:
    a.plot(get(curve,'step'),get(curve,k,100),color=c,lw=2,marker='o',ms=4,label=name,ls='--' if k=='sparse_R1' else '-')
a.legend(loc='best',frameon=False,fontsize=9)
fig.text(.07,.023,'Shading shows 95% video bootstrap intervals. Each group averages chunk probabilities across four heads and the indicated positions.',fontsize=9,color='#526679')
plt.savefig(p/'comparison.png',dpi=170)
