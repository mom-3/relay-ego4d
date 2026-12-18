from figures import *
import shutil
root=P.home()/'paper-overleaf'
dest=root/'data/ego4d';figs=root/'figures/ego4d'
def csvfile(name,rows):
 with (dest/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def select(src,name,fields,pred):
 rows=[{k:r[k] for k in fields.split()} for r in map(json.loads,open('../../archive/'+src+'.jsonl')) if pred(r)]
 csvfile(name,rows);return rows
pilot=select('qa500-recovered','pilot','arm step prompt_R1 prompt_R5 prompt_access prompt_mass ce',lambda r:True)
sft=select('metrics','sft','step prompt_R1 prompt_R5 prompt_access prompt_mass answer_ce ce multi_all5',lambda r:'prompt_R1'in r)
rl=select('rl','rl-dev','step greedy_judge greedy_em length',lambda r:r['event']=='dev' and len(r['hits'])==64)
assert len(pilot)==10 and len(sft)==8 and len(rl)==2
with tarfile.open('sample.tar') as t:
 for i in [2849,2880]:
  r=json.load(t.extractfile(f'trace/{i}.json'));a=np.array(r['trace'])
  assert np.allclose(a.sum(1),1,atol=1e-5) and len(a)==len(r['tokens'])
  csvfile(f'example-{i}',[dict(step=j+1,token_id=r['tokens'][j],top_clip=int(x.argmax()),gold_mass=x[refs[i]['gold_chunk_ids']].sum(),**{f'clip_{k}':float(w) for k,w in enumerate(x)})for j,x in enumerate(a)])
ranks=json.load(open('rag2-ranks.json'))
out=[]
for i,r in refs.items():
 rank=ranks[str(i)];ids=r['gold_chunk_ids'];positions=sorted(rank.index(g)+1 for g in ids)
 out.append(dict(question_id=i,hop=r['hop_type'],bank_size=len(rank),first_evidence_rank=min(positions),last_evidence_rank=max(positions)))
csvfile('evidence-ranks',out)
for r in csv.DictReader(open('/mnt/data/relay-talk/coverage.csv')):
 group=[x for x in out if x['hop']==r['hop']]
 assert len(group)==int(r['n']) and sum(x['last_evidence_rank']<=int(r['k']) for x in group)==int(r['all_hit'])
for name in ['coverage','example-2849','example-2880']:
 for ext in ['pdf','png']:shutil.copyfile('/mnt/data/relay-talk/'+name+'.'+ext,figs/(name+'.'+ext))
shutil.copyfile('/mnt/data/relay-talk/coverage.csv',dest/'coverage.csv')
fig,axes=plt.subplots(1,2,figsize=(11.6,5.4))
for key,label,color in [('mean_qk','Visual pretraining',blue),('scratch','Scratch',orange)]:
 rows=[x for x in pilot if x['arm']==key];assert [x['step'] for x in rows]==[0,50,100,150,200]
 for ax,k,title in zip(axes,['prompt_R1','prompt_mass'],['Prompt R@1 (%)','Probability on annotated clips (%)']):
  ys=[x[k]*100 for x in rows]
  ax.plot([x['step'] for x in rows],ys,'o-',color=color,label=label,lw=2.6)
  ax.text(207,ys[-1],f'{ys[-1]:.1f}%',va='center',color=color,weight='bold',fontsize=10)
  ax.set(xlim=(-6,244),xticks=[0,50,100,150,200],ylim=(0,25 if k=='prompt_R1' else 13),xlabel='QA supervised fine-tuning step',ylabel=title)
axes[0].legend(frameon=False,loc='upper left')
save(fig,'pilot','Visual pretraining and early QA retrieval','Pilot  •  574 validation questions  •  Five paired checkpoints through step 200  •  One run per initialization')
for ext in ['png','pdf']:shutil.move('/mnt/data/relay-talk/pilot.'+ext,figs/('pilot.'+ext))
from PIL import Image
im=Image.open(figs/'pilot.png');im.thumbnail((760,370));im.save('pilot-thumb.png')
