import matplotlib.pyplot as p, csv
from pathlib import Path
p.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','axes.labelcolor':'#21344b','axes.edgecolor':'#688099','axes.axisbelow':True})
def rows(f):return list(csv.DictReader(open(str(Path(__file__).resolve().parents[1]/'results')+'/'+f+'.csv')))
def save(n):
 p.tight_layout(pad=.55); p.savefig(n+'.png',dpi=300);p.close()
teal='#00776d';navy='#29416a';orange='#b64c20'
f,a=p.subplots(figsize=(5.6,3.2))
for i,(r,name,lo,hi) in enumerate(zip(rows('HourVideo-unseen'),['Relay','K=2','K=4','K=8','K=16','Recent 768'],[21.12,17.23,20.15,21.16,23.94,25.04],[27.06,25.55,30.24,29.84,32.74,35.45])):
 x=float(r['single_prefill_median_ms']);y=float(r['accuracy_pct']);c=teal if not i else orange if i==5 else navy
 a.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt='o',color=c,capsize=3)
 a.annotate(name,(x,hi),xytext=(0,5),textcoords='offset points',ha='center',color=c,weight='bold')
a.axhline(20,ls=':',color='#979797');a.set(xscale='log',xlabel='Median time to first token (ms, log scale)',ylabel='Accuracy (%)',ylim=(16,39),xlim=(26,8900));a.grid(axis='y',alpha=.18);save('latency')
f,axs=p.subplots(2,1,figsize=(5.5,4.2),sharex=True)
for k,col,c in [('Pretrained',teal,'o'),('Scratch',navy,'s')]:
 r=[v for v in rows('ego-transfer-8') if v['init']==k]
 for ax,m,title in zip(axs,['prompt_R1','gold_mass'],['Evidence ranked first (%)','Probability on annotated evidence (%)']):
  ax.plot([int(v['step']) for v in r],[100*float(v[m]) for v in r],color=col,marker=c,ms=4,label=k);ax.set_title(title,fontsize=10);ax.grid(axis='y',alpha=.2)
axs[0].legend(frameon=False,ncol=2,loc='lower right');axs[1].set_xlabel('Supervised updates');save('transfer')
f,axs=p.subplots(2,1,figsize=(5.4,3.6),sharex=True)
r=[v for v in rows('Relay-pretrain') if v['val/R1']]
for ax,m,t,col in zip(axs,['R1','rec'],['Source clip ranked first (%)','Reconstruction loss'],[teal,navy]):
 ax.plot([int(v['step'])/1000 for v in r],[float(v['val/'+m])*(100 if m=='R1' else 1) for v in r],color=col);ax.set_title(t,fontsize=10);ax.grid(axis='y',alpha=.2)
axs[1].set_xlabel('Pretraining updates (thousands)');save('pretrain')
f,a=p.subplots(figsize=(5.6,3.1))
r=rows('HourVideo-unseen')[::-1]
for i,v in enumerate(r):
 x=0
 for n,c,l in zip([int(v['hits']),511-int(v['hits'])-int(v['truncated']),int(v['truncated'])],[teal,'#cddae4',orange],['Correct','Other completed','Truncated']):
  a.barh(i,n,left=x,color=c,height=.73,label=l if not i else None);a.text(x+n/2,i,str(n),ha='center',va='center',color='black' if c=='#cddae4' else 'white',fontsize=8);x+=n
a.set_yticks(range(6),['Recent 768','RAG@16','RAG@8','RAG@4','RAG@2','Relay']);a.set_xticks([]);a.legend(loc='lower center',bbox_to_anchor=(.45,1),ncol=3,frameon=False,fontsize=8);a.spines[['left','bottom']].set_visible(False);save('completion')
