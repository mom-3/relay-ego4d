from pathlib import Path
import csv,json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
p=Path('results')
def load(file):
    return np.genfromtxt(p/file,delimiter=',',names=True,dtype=float)
a=load('previous.csv')
b=np.array([tuple(float(r[k]) for k in ['step','R1','R5','access','mass','sparse_R1']) for r in csv.DictReader(open(p/'curve.csv')) if r['split']=='val'],dtype=a.dtype)
f=load('by_query.csv')
matrix=np.loadtxt(p/'read_pos.csv',skiprows=1,delimiter=',')[:,1:]*100
navy='#102d46';green='#00796b';grey='#647994'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':navy,'xtick.color':navy,'ytick.color':navy,'axes.titlecolor':navy,'axes.titleweight':'bold','axes.labelcolor':navy})
fig,axes=plt.subplots(2,2,figsize=(13,9))
fig.subplots_adjust(left=.072,right=.96,top=.80,bottom=.12,wspace=.23,hspace=.54)
fig.text(.072,.93,'Ego4D    /    Frame retrieval vs. slot retrieval',fontsize=21,weight='bold')
fig.text(.072,.885,'Same 24 validation videos   •   12,288 image queries   •   64 candidate chunks per video   •   1,024 steps',fontsize=12)
fig.text(.072,.843,'V3   frame keys',weight='bold',color=green)
fig.text(.23,.843,'Previous   slot keys',weight='bold',color=grey)
for ax in axes.flat:ax.tick_params(length=0,pad=6)
for ax,key,title in [(axes[0,0],'R1','Chunk R@1'),(axes[0,1],'R5','Chunk R@5')]:
    ax.set_title(title+'   /   validation by epoch',loc='left',pad=12)
    for data,color in [(a,grey),(b,green)]:
        ax.plot(data['step']/128,data[key]*100,marker='o',ms=4,lw=2.2,color=color)
    ax.set_xticks(range(9));ax.set_ylim(0,105);ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(100,0))
ax=axes[1,0]
ax.set_title('Chunk R@1   /   query position in clip',loc='left',pad=12)
for offset,key,col in [(-.18,'previous_R1',grey),(.18,'V3_R1',green)]:
    ax.bar(f['frame']+offset,100*f[key],width=.35,color=col)
ax.set_xticks(range(1,9));ax.set_ylim(0,105);ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(100,0))
for ax in axes.flat:
    ax.grid(axis='y',color='#dee6ea');ax.set_axisbelow(True)
ax=axes[1,1];ax.grid(False)
ax.set_title('V3   /   read weight by frame position (%)',loc='left',pad=12)
ax.imshow(matrix,cmap='GnBu',aspect='auto',vmin=0,vmax=matrix.max())
for i,j in np.ndindex((8,8)):
    ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',color='white' if matrix[i,j]>.64*matrix.max() else navy,fontsize=9)
ax.set_xticks(range(8),range(1,9));ax.set_yticks(range(8),range(1,9));ax.set_xlabel('Retrieved frame position, all chunks');ax.set_ylabel('Query frame')
fig.text(.072,.038,'Final R@1     V3  %.2f%%      Previous  %.2f%%         |         Final R@5     V3  %.2f%%      Previous  %.2f%%'%(100*b['R1'][-1],100*a['R1'][-1],100*b['R5'][-1],100*a['R5'][-1]),weight='bold')
fig.savefig(p/'comparison.png',dpi=150)
