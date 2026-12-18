from pathlib import Path as P
import tarfile,json,statistics as st,csv,random,os
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
dest=P('/mnt/data/relay-talk');dest.mkdir(exist_ok=True)
refs={x['index']:x for x in json.load(open('../references.json'))}
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#304257','text.color':'#102840','xtick.color':'#40566a','ytick.color':'#40566a','axes.axisbelow':True,'axes.grid':True,'grid.color':'#e6edf1','font.family':'DejaVu Sans','svg.fonttype':'none'})
blue='#1264ac';orange='#d66318';teal='#087f74'
def save(fig,name,title,sub):
 fig.subplots_adjust(top=.76,left=.105,bottom=.16,right=.96,wspace=.35)
 fig.text(.05,.92,title,fontsize=20,weight='bold');fig.text(.05,.84,sub,fontsize=11,color='#506679')
 for ext in ['png','pdf']:fig.savefig(dest/(name+'.'+ext),dpi=185,facecolor='white',bbox_inches='tight')
 plt.close(fig)
def write(name,rows):
 with (dest/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def coverage():
 path=P('rag2-ranks.json')
 if not path.exists():
  with tarfile.open('../baselines/latest.tar') as t:
   items=[json.load(t.extractfile(m)) for m in t if m.name.startswith('rag2/') and m.name.endswith('.json')]
   assert len(items)==574
   path.write_text(json.dumps({x['id']:x['ranked'] for x in items}))
 ranks=json.load(open(path));out=[]
 fig,ax=plt.subplots(figsize=(10.5,5.6))
 for hop,c in [('single',blue),('multi',orange)]:
  a=[(set(r['gold_chunk_ids']),ranks[str(i)])for i,r in refs.items() if r['hop_type']==hop]
  assert all(len(g)==(1 if hop=='single' else 2) and g<=set(rank) for g,rank in a)
  y=[]
  for k in [2,4,8,16]:
   hit=sum(g<=set(rank[:k]) for g,rank in a);y.append(hit/len(a)*100)
   out.append(dict(hop=hop,k=k,n=len(a),all_hit=hit,coverage_pct=y[-1],any_hit=sum(bool(g.intersection(rank[:k])) for g,rank in a)))
  ax.plot(range(4),y,'o-',lw=3,color=c,label=f'{hop.capitalize()}-hop   (n = {len(a)})')
  for i,v in enumerate(y):ax.text(i,v+3,f'{v:.1f}%',ha='center',color=c,weight='bold')
 ax.set(xticks=range(4),xticklabels=['2','4','8','16'],xlabel='Retrieved clips per question (K)',ylabel='All annotated clips retrieved (%)',ylim=(0,84),xlim=(-.2,3.2))
 ax.legend(frameon=False);write('coverage',out)
 save(fig,'coverage','How often does RAG retrieve all the evidence?','Ego4D  •  574 questions  •  6-second clips  •  Retrieval coverage is measured before answer generation.')
def transfer():
 fig,axes=plt.subplots(1,2,figsize=(11.6,5.6));out=[]
 for label,path,c in [('Visual pretraining','../../archive/metrics.jsonl',blue),('Scratch','scratch/metrics.jsonl',orange)]:
  if not P(path).exists():plt.close(fig);return
  rows=[r for r in map(json.loads,open(path)) if 'prompt_R1' in r]
  assert [r['step'] for r in rows]==[100,500,1000,1500,2000,2500,2615,2906]
  for r in rows:out.append(dict(init=label,step=r['step'],R1=r['prompt_R1'],answer_ce=r['answer_ce'],gold_mass=r['prompt_mass']))
  for ax,k,title in zip(axes,['prompt_R1','answer_ce'],['Prompt retrieval R@1 (%)','Answer cross-entropy']):
   ax.plot([x['step'] for x in rows],[x[k]*(100 if k=='prompt_R1' else 1) for x in rows],'o-',color=c,label=label,lw=2.6);ax.set(ylabel=title,xlabel='SFT update')
 axes[0].legend(frameon=False);write('transfer',out)
 save(fig,'transfer','Does visual pretraining transfer to language queries?','Same Qwen backbones, QA order and schedule  •  574 validation questions  •  One seed per initialization')
def dynamic():
 if not P('sampled/mem/verified').exists():return
 with tarfile.open('sampled/mem/results.tar') as t:
  # Select a representative example, without filtering for correctness or movement.
  ids=sorted(i for i,r in refs.items() if r['hop_type']=='multi')
  samples=[];summ=[]
  for i in ids:
   r=json.load(t.extractfile(f'trace/{i}.json'));a=np.asarray(r['trace']);g=refs[i]['gold_chunk_ids']
   assert np.allclose(a.sum(1),1,atol=2e-5)
   variation=np.abs(a[1:]-a[:-1]).sum(1).mean()/2 if len(a)>1 else 0
   summ.append(dict(id=i,mean_adjacent_tv=variation,unique_top1=len(set(a.argmax(1))),gold_mass=a[:,g].sum(1).mean()))
   if r['finished'] and r['answer'] and len(a)>12:samples.append((variation,i))
  write('retrieval-movement',summ)
  _,i=sorted(samples)[len(samples)//2];r=json.load(t.extractfile(f'trace/{i}.json'))
  a=np.asarray(r['trace']);g=refs[i]['gold_chunk_ids']
  import textwrap
  fig,ax=plt.subplots(figsize=(11.6,6))
  im=ax.imshow(a.T,origin='lower',aspect='auto',cmap='Blues',vmin=0,vmax=max(.05,np.quantile(a,.998)))
  for j,k in enumerate(g):ax.axhline(k,color=orange,lw=1.3,ls='--',label='Annotated evidence' if not j else None)
  vocab={v:k for k,v in json.load(open('../vocab.json')).items()}
  labels=[];ticks=[]
  for j,tok in enumerate(r['tokens']):
   word=vocab.get(tok,'').replace('Ġ','').strip()
   if word.isascii() and word.isalpha() and len(word)>2 and (not ticks or j-ticks[-1]>=len(a)/9):
    ticks.append(j);labels.append(word)
  if ticks:
   ax.set_xticks(ticks,[f'{w}\n{t+1}' for w,t in zip(labels,ticks)],fontsize=9)
  ax.grid(False);ax.set(xlabel='Generated token and step',ylabel='Clip index (6 seconds each)');fig.colorbar(im,ax=ax,label='Read weight averaged over four heads',extend='max')
  ax.legend(loc='upper right',framealpha=.9,fontsize=10)
  fig.text(.05,.04,'Model answer: '+textwrap.shorten(r['answer'],width=110),fontsize=11)
  save(fig,'dynamic','Which clips does Relay read while generating?',textwrap.fill(r['question'],105)+'\nMedian movement among completed multi-hop examples  •  ID '+str(i))
  np.savetxt(dest/'dynamic-weights.csv',a,delimiter=',',fmt='%.7g')
def main():
 coverage();transfer();dynamic()
if __name__=='__main__':main()
