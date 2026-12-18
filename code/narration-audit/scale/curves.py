import json,csv,math,sys
from pathlib import Path
logs=[json.loads(l) for l in open('train.log') if l.startswith('{')]
steps=logs[0]['total']
assert steps==8803 and logs[-1]['finished']
warm=round(.04*steps)
def lr(i):
 if i<=warm:return 1e-4*i/warm
 return 1e-4*(.1+.9*.5*(1+math.cos(math.pi*(i-warm)/(steps-warm))))
hist={0:{}}
for i in range(1,steps+1):hist[i]={'train/lr':lr(i)}
last=0;elapsed=0;seen=0
for r in logs[1:-1]:
 i=r['step'];k=hist[i]
 if 'train_loss' in r:
  assert math.isclose(r['lr'],lr(i),rel_tol=1e-12)
  k.update({'train/access':r['train_loss'],'train/loss':.1*r['train_loss'],'train/grad_norm':r['norm'],'progress/seen':r['seen'],'progress/seconds':r['seconds'],'progress/epoch':r['seen']/100000,'progress/examples_per_update':(r['seen']-seen)/(i-last)})
  if last:k.update({'speed/examples_per_s':(r['seen']-seen)/(r['seconds']-elapsed),'speed/seconds_per_step':(r['seconds']-elapsed)/(i-last)})
  last=i;elapsed=r['seconds'];seen=r['seen']
 if 'val_loss' in r:
  k['val/access']=r['val_loss']
  for t in ('token_R1','token_R5','last_R1','last_R5'):k['val/'+t]=r[t]
assert sum('train/access' in x for x in hist.values())==90
assert sum('val/access' in x for x in hist.values())==10
def series(k):return [(i,d[k]) for i,d in hist.items() if k in d]
keys=sorted(set.union(*(set(v) for v in hist.values())))
with open('/mnt/data/relay-narration-curves.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=['step']+keys);w.writeheader()
 for i,d in hist.items():w.writerow(dict(step=i,**d))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
fig,axs=plt.subplots(2,3,figsize=(15,8.4));fig.patch.set_facecolor('#fafbfd')
fig.subplots_adjust(top=.83,bottom=.135,hspace=.48,wspace=.24,left=.062,right=.98)
fig.text(.04,.93,'Relay   /   Narration pretraining',fontsize=22,weight='bold',color='#172b43')
fig.text(.04,.885,'100,000 examples    •    8,803 updates    •    448 × 256    •    Validation on 3,709 examples from 47 held-out videos',fontsize=12,color='#42556a')
for ax,(title,lines) in zip(axs.flat,[
 ('Access loss',[('train/access','Train'),('val/access','Validation')]),
 ('Validation Recall@1',[('val/token_R1','All tokens'),('val/last_R1','Last state')]),
 ('Validation Recall@5',[('val/token_R5','All tokens'),('val/last_R5','Last state')]),
 ('Learning rate',[('train/lr','')]),('Gradient norm before clipping',[('train/grad_norm','')]),('Throughput  ·  examples/s',[('speed/examples_per_s','')])]):
 ax.set_title(title,loc='left',fontsize=13,pad=10,weight='bold',color='#172b43')
 for (key,label),color in zip(lines,['#196aaa','#d35224']):
  x,y=zip(*series(key));ax.plot(x,y,color=color,marker='o' if key.startswith('val') else None,ms=4,lw=2 if len(x)<11 or key=='train/lr' else 1.25,label=label)
 ax.grid(axis='y',color='#e1e8ee');ax.spines[:].set_visible(False);ax.tick_params(colors='#52667a',length=0,pad=5)
 ax.set_xticks([0,2000,4000,6000,8000],['0','2k','4k','6k','8k']);ax.set_xlim(-120,9000)
 if len(lines)>1:ax.legend(loc='upper right' if title=='Access loss' else 'lower right',frameon=False)
 if 'Recall' in title:ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.set_ylim(bottom=0)
 if title=='Learning rate':ax.axvline(warm,color='#95a6b4',ls='--');ax.ticklabel_format(axis='y',style='sci',scilimits=(-4,-4));ax.yaxis.get_offset_text().set_visible(False);ax.set_ylabel('× 10⁻⁴')
fig.text(.043,.048,'X axis shows optimizer steps. Learning rate reconstructed from the schedule. Throughput includes validation pauses. Lines connect logged observations.',fontsize=10,color='#46576b')
fig.savefig('/mnt/data/relay-narration-curves.png',dpi=140)
if '--upload' not in sys.argv:sys.exit()
import wandb
config=dict(steps=steps,epochs=1,train_examples=100000,val_examples=3709,val_parents=47,size='448x256',frames_per_chunk=8,max_chunks=64,max_examples_per_update=16,seed=372112,optimizer='fused AdamW',betas=[.9,.95],weight_decay=.01,clip_norm=1,lr_peak=.0001,lr_end=.00001,warmup=warm,schedule='linear warmup then cosine decay',writer_frozen=True,reader_frozen=True,loss='0.1 * access',language_model_ce=False,layer=26,source='historical logs',gpu='1x H200')
notes="""Backfilled from train.log. LR reconstructed for each update and checked against all logged LR values. Train access is the interval mean. Train loss is derived as 0.1 times access. Gradient norm is a pre-clip snapshot. Speed includes evaluation pauses after the initial validation. Validation ranks all chunks using mean probability across heads. Last means the prediction state before the final token. Token means all target prediction states. No LM cross-entropy or top-k slot doc_access_acc was logged. The W&B upload timestamp and runtime describe the import. See progress/seconds for training time."""
with wandb.init(entity='YOUR_WANDB_ENTITY',project='video-memory-phase4',name='relay-narration-100k-448x256-h200',job_type='pretrain',tags=['relay','ego4d','narration','backfill'],config=config,notes=notes,save_code=False) as run:
 Path('runurl.txt').write_text(run.url)
 print(run.url,flush=True)
 for i,d in hist.items():run.log(d,step=i)
 for key in ['val/access','val/token_R1','val/token_R5','val/last_R1','val/last_R5']:
  i,v=(min if key=='val/access' else max)(series(key),key=lambda x:x[1])
  run.summary['best/'+key[4:]]=v;run.summary['best/'+key[4:]+'_step']=i
 run.summary['training_seconds']=elapsed
 run.summary['overview']=wandb.Image('/mnt/data/relay-narration-curves.png')
