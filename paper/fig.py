import matplotlib.pyplot as p, csv
from pathlib import Path
p.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','axes.labelcolor':'black','axes.edgecolor':'#688099','axes.axisbelow':True})
def rows(f):return list(csv.DictReader(open(str(Path(__file__).resolve().parents[1]/'results')+'/'+f+'.csv')))
def save(n):
 p.tight_layout(pad=.55); p.savefig(n+'.pdf'); p.savefig(n+'.png',dpi=300);p.close()
teal='#00776d';navy='#29416a';orange='#b64c20'
f,axs=p.subplots(2,1,figsize=(5.4,3.6),sharex=True)
r=[v for v in rows('Relay-pretrain') if v['val/R1']]
for ax,m,t,col in zip(axs,['R1','rec'],['Source clip ranked first (%)','Reconstruction loss'],[teal,navy]):
 ax.plot([int(v['step'])/1000 for v in r],[float(v['val/'+m])*(100 if m=='R1' else 1) for v in r],color=col);ax.set_title(t,fontsize=10);ax.grid(axis='y',alpha=.2)
axs[1].set_xlabel('Pretraining updates (thousands)');save('pretrain')
