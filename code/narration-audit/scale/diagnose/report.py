import csv, numpy as np,json
from pathlib import Path
records=[]
for l in Path('analysis.log').read_text().splitlines()[1:]:
 p=l.split()
 if len(p)==10 and p[1].isdigit():
  records.append(dict(zip('condition tokens loss R1 R5 unmasked_loss neighbor_top1 uniform_loss mean_gold_probability head_ensemble_loss'.split(),[p[0],int(p[1])]+list(map(float,p[2:])))))
with open('/mnt/data/relay-access-diagnostics.csv','w') as f:
 w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(11,4.65))
fig.subplots_adjust(left=.075,right=.98,bottom=.21,top=.75,wspace=.28)
fig.text(.055,.904,'What drives retrieval loss?',weight='bold',color='#132f49',size=17)
fig.text(.055,.83,'Relay   /   Step 8,803   /   3,709 held-out narrations from 47 videos',color='#40566b',size=11)
for ax in axs:
 ax.spines[:].set_visible(False);ax.grid(axis='y',color='#dfe6ed');ax.set_axisbelow(True);ax.tick_params(length=0,pad=5,labelcolor='#4c6070')
d={r['condition']:r for r in records}
x=np.arange(11)
ax=axs[0]
ax.axvspan(-.4,3.5,color='#f6ead8');ax.set_xlim(-.4,10.4)
for m,c,l in [('uniform_loss','#8896a3','Uniform'),('loss','#1269a3','Trained')]:
 ax.plot(x,[d['pos'+str(i)][m] for i in x],color=c,label=l,marker='o',ms=4)
ax.set_xticks(x);ax.set_title('Access loss by prediction position',loc='left',fontsize=12,weight='bold')
ax.set_xlabel('Current narration tokens already seen');ax.legend(frameon=False,loc='best')
ax=axs[1]
x=np.arange(3);a=['pre','later','last']
for i,(key,c,l) in enumerate([('best','#1269a3','Same video'),('cross','#359980','Other videos')]):
 bars=ax.bar(x+.36*(i-.5),[d[key+'_'+q]['loss'] for q in a],.35,color=c,label=l)
 ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
ax.set_xticks(x,['Before action','Later states','Last state']);ax.set_ylim(0,max(4.9,max(r['loss'] for r in records if r['condition'].startswith('cross'))+1))
ax.set_title('Access loss by negative source',loc='left',fontsize=12,weight='bold')
ax.legend(frameon=False,ncol=2,fontsize=9)
fig.text(.055,.045,'Shading marks the first four states. Later positions include fewer examples. Cross-video controls average three draws.',size=9,color='#4c6070')
fig.savefig('/mnt/data/relay-access-diagnostics.png',dpi=150)
