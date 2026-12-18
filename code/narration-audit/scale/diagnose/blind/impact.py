import numpy as np,json,csv
s,l,g=[np.load(x+'.npz') for x in ('best','lengths','gold')]
sel=json.load(open('blind/pool.json'))
top={r['id']:r for r in sel}
groups={'high':set(top),'all':set(),'clear':set(),'supported':set()}
for x in csv.DictReader(open('/mnt/data/relay-blind-review.csv')):
 if x['pred_rating']=='Y':
  groups['supported'].add(int(x['id']))
  if x['gold_rating']=='Y':groups['clear'].add(int(x['id']))
rows=json.load(open('data.json'));tags=json.load(open('tags.json'))
gains={};n=0
for i,t in enumerate(tags):
 a=s[str(i)];b=l[str(i)];gold=g[str(i)]
 prob=np.exp(a-a.max(-1,keepdims=True));pred=(prob/prob.sum(-1,keepdims=True)).mean(1).argmax(1)[b.cumsum()-1]
 n+=len(a)
 for x,gt,p,h in zip(np.split(a,b.cumsum()[:-1]),gold[b.cumsum()-1],pred,t):
  if abs(gt-p)<=1:continue
  groups['all'].add(h[-1])
  if h[-1] in top:assert p+rows[i][1]==top[h[-1]]['pred']
  gains[h[-1]]=np.logaddexp(0,x[:,:,p]-x[:,:,gt]).mean(-1).sum()
for k,v in groups.items():print(k,len(v),sum(float(gains[i]) for i in v)/n)
