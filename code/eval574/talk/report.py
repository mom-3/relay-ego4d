from figures import *
def load(p):return {r['id']:r for r in map(json.loads,open(p))}
def summary():
 data=defaultdict(dict)
 for method,root in [('rl','..'),('sft','..'),('pre','..'),('context','../baselines'),('rag2','../baselines')]:
  root=P(root)
  if not (root/'paired.jsonl').exists():continue
  scores=load(root/'paired.jsonl')
  if len(scores)!=574:continue
  for i,x in scores.items():
   folder=('timed_'+method) if method in ['rl','sft','pre'] and x['split']=='original' else method
   r=json.load(open(root/folder/f'{i}.json'));data[method][i]={**r,'score':x[method]}
 for job in ['mem','rag','scratch']:
  path=P(job+'/judged.jsonl')
  if path.exists():
   for r in map(json.loads,open(path)):data[r['method']][r['id']]=r
 out=[];paired=[]
 for method,items in data.items():
  for group in ['all','single','multi','original','new510']:
   sub={i:v for i,v in items.items() if group=='all' or refs[i]['hop_type']==group or group=='original' and v['split']=='original' or group=='new510' and v['split']!='original'}
   if not sub:continue
   vals=list(sub.values());r=dict(method=method,group=group,n=len(vals),accuracy=st.mean(v['score'] for v in vals),truncated=sum(not v['finished'] for v in vals))
   for field in ['ttft_ms','e2e_ms','build_ms','cold_e2e_est_ms','peak_GB','length']:
    r[field+'_p50']=st.median(v[field] for v in vals) if all(field in v for v in vals) else ''
   out.append(r)
   base={'scratch':'sft','sft':'rl','off':'trace','shuffled':'trace'}.get(method,'rag2' if method.startswith('ragplus') else 'rl')
   if base==method or not set(sub)<=set(data.get(base,{})):continue
   groups=defaultdict(list)
   for i,v in sub.items():groups[refs[i]['video_uid']].append(v['score']-data[base][i]['score'])
   g=np.array([[sum(x),len(x)]for x in groups.values()])
   bs=g[np.random.default_rng(443).integers(len(g),size=(10000,len(g)))].sum(1)
   lo,hi=np.percentile(100*bs[:,0]/bs[:,1],[2.5,97.5])
   paired.append(dict(method=method,baseline=base,group=group,n=len(sub),videos=len(g),delta_pp=100*g[:,0].sum()/len(sub),low=lo,high=hi))
 if out:write('scores',out)
 if paired:write('paired-deltas',paired)
 methods=['rl','rag2','rag4','rag8','rag16','context']
 if all(m in data for m in methods):
  table={r['method']:r for r in out if r['group']=='original'}
  fig,axes=plt.subplots(1,2,figsize=(12.5,5.6))
  for ax,metric,title in zip(axes,['ttft_ms_p50','e2e_ms_p50'],['Median time to first token (ms)','Median end-to-end latency (ms)']):
   for j,m in enumerate(methods):
    r=table[m];assert r['n']==64
    x=r[metric];y=100*r['accuracy'];c=blue if not j else teal if j==5 else orange
    ax.scatter(x,y,c=c,s=90,zorder=3)
    ax.annotate(['Relay','K=2','K=4','K=8','K=16','Context'][j],(x,y),xytext=(4,8 if j%2==0 else -15),textcoords='offset points',fontsize=10,color=c,weight='bold')
   pts=sorted((table[m][metric],table[m]['accuracy']*100) for m in methods)
   frontier=[]
   for x,y in pts:
    if not frontier or y>frontier[-1][1]:frontier.append((x,y))
   ax.plot(*zip(*frontier),color='#8b9cac',ls='--',lw=1.5,zorder=1);ax.set(xscale='log',xlabel=title,ylabel='Judge accuracy (%)');ax.margins(.24)
  save(fig,'pareto','Accuracy and latency on the same 64 questions','H100  •  Warm bank  •  Greedy decoding with a 384-token cap  •  Orange points show RAG  •  Dashed line marks the frontier')
 if all(m in data for m in ['trace','plus64','plus256','plus512','rag2','ragplus64','ragplus256','ragplus512']):
  table={r['method']:r for r in out if r['group']=='original'}
  fig,axes=plt.subplots(1,2,figsize=(11.6,5))
  for prefix,name,c in [('','Relay',blue),('rag','RAG@2',orange)]:
   seq=[table['rag2' if prefix else 'trace']]+[table[prefix+'plus'+str(k)] for k in [64,256,512]]
   for ax,key,scale,title in zip(axes,['accuracy','ttft_ms_p50'],[100,1],['Judge accuracy (%)','Median time to first token (ms)']):
    ax.plot([0,64,256,512],[r[key]*scale for r in seq],'o-',label=name,c=c,lw=2.6)
    ax.set(xlabel='Additional clips from other videos',ylabel=title,xticks=[0,64,256,512]);ax.legend(frameon=False)
  save(fig,'scaling','How does extra memory affect retrieval?','Same 64 questions  •  Original evidence retained  •  Up to 51.2 minutes of distractors  •  Prebuilt banks')
if __name__=='__main__':main();summary()
