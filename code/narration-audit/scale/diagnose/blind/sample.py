import numpy as np, json, random,collections, math
from pathlib import Path
rows=json.load(open('data.json'));tags=json.load(open('tags.json'))
scores,lens,full=[np.load(s+'.npz') for s in ['best','lengths','full']]
def probs(s):
 v=np.exp(s-s.max(-1,keepdims=True));return (v/v.sum(-1,keepdims=True)).mean(1)
cases=[]
for i,(c,lo,qs,_) in enumerate(rows):
 l=lens[str(i)];s=probs(scores[str(i)][np.cumsum(l)-1]);f=probs(full[str(i)][np.cumsum(l+1)-1])
 for j,(g,h,t) in enumerate(qs):
  p=s[j];pred=int(p.argmax());par,pr,edge,rid=tags[i][j]
  cases.append(dict(id=rid,parent=par,clip=c,lo=lo,history=h,text=t,gold=g+lo,pred=pred+lo,delta=pred-g,top=float(p[pred]),p_gold=float(p[g]),full=int(f[j].argmax())+lo,priority=pr,edge=edge))
print('N',len(cases),'wrong',sum(x['delta']!=0 for x in cases),'adjacent',sum(abs(x['delta'])==1 for x in cases))
pool=sorted([x for x in cases if abs(x['delta'])>1],key=lambda x:-x['top'])
high=pool[:math.ceil(len(pool)*.1)]
rng=random.Random(81337)
selected=rng.sample(high,40)
for v in [pool,high,selected]:
 print(len(v),min(x['top'] for x in v),np.median([x['top'] for x in v]),len(set(x['parent'] for x in v)),sum(x['pred']==x['full'] for x in v),sum(x['gold']==x['full'] for x in v),len(set((x['clip'],x['pred'])for x in v)))
for i,x in enumerate(selected,1):
 x['n']=i;x['a_gold']=bool(rng.randrange(2))
json.dump(selected,open('blind/key.json','w'));json.dump(high,open('blind/pool.json','w'))
