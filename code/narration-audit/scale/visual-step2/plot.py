import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as pl
import numpy as np,json, pathlib
p=pathlib.Path('results')
rows=[json.loads(l) for l in open(p/'metrics.jsonl')]
val=[r for r in rows if r['split']=='val']
final=next(r for r in rows if r['split']=='train_final')
data=[json.loads(l) for l in open(p/'details.jsonl')]
X=np.arange(len(val))
def curve(k):
    return np.array([v[k] for v in val])
navy='#122C44';teal='#00786E';blue='#406AC8';gold='#C4580F'
mpl.rcParams.update({'font.family':'DejaVu Sans','text.color':navy,'xtick.color':navy,'ytick.color':navy,'font.size':11,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.titlecolor':navy,'axes.titleweight':'bold'})
fig,axs=pl.subplots(2,2,figsize=(12,7.6))
fig.subplots_adjust(left=.075,right=.965,top=.805,bottom=.13,hspace=.58,wspace=.21)
fig.text(.075,.926,'Ego4D    /    Visual memory pretraining     •     Step 2',fontsize=21,weight='bold')
fig.text(.075,.875,'128 training videos    /    24 held-out videos    /    64 chunks per bank    /    12,288 validation queries per epoch',fontsize=12)
for ax in axs.flat:
    ax.grid(axis='y',color='#DFE8EB',lw=.8);ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True);ax.set_xticks(X);ax.set_xlim(-.15,8.15)
a,b,c,d=axs.flat
a.set_title('Validation retrieval    /    epoch',loc='left',pad=10)
for k,label,col in [('R5','R@5',blue),('R1','R@1',teal),('sparse_R1','Top-64 read R@1',gold)]:
    a.plot(X,100*curve(k),'o-',color=col,lw=2,ms=4,label=label)
a.set_ylim(0,105);a.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(100,0));a.legend(frameon=False,fontsize=9)
for ax,k,title in [(b,'access','Access NLL'),(c,'rec','Reconstruction loss')]:
    ax.set_title(title+'    /    epoch',loc='left',pad=10)
    ax.plot(X,curve(k),'o-',color=teal,lw=2,ms=5)
    ax.set_ylim(0,max(curve(k))*1.08)
    ax.text(.95,.85,'Final   %.3f'%curve(k)[-1],ha='right',transform=ax.transAxes,color=teal,weight='bold')
d.set_title('Final R@1    /    held-out videos, sorted',loc='left',pad=10)
y=sorted(np.mean(v['frames'],axis=0)[2]*100 for v in data if v['split']=='val' and v['step']==1024)
d.bar(np.arange(1,25),y,color=teal)
d.set_xticks([1,6,12,18,24]);d.set_xlim(.25,24.75);d.set_ylim(0,105)
d.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(100,0))
fig.text(.075,.04,'Final dense R@1     Train  %.2f%%      Validation  %.2f%%          |          Random  1.56%%          |          1,024 optimizer steps'%(100*final['R1'],100*val[-1]['R1']),weight='bold')
fig.savefig(p/'curves.png',dpi=160)
