import numpy as np,json
from pathlib import Path
D=Path('../diagnose')
rows=json.load(open(D/'data.json'))
parents=[q[0] for bank in json.load(open(D/'tags.json')) for q in bank]
_,ix=np.unique(parents,return_inverse=True)
B=np.random.default_rng(212).multinomial(ix.max()+1,np.ones(ix.max()+1)/(ix.max()+1),5000)
def summary(name,arr):
 a=np.concatenate(arr)
 print(name,*(np.round(a.mean(0)*100,2)),flush=True)
 return a
def diff(a,b):
 d=(a-b)[:,0]
 print('deltaR1 pp,CI',np.round(100*np.r_[d.mean(),np.percentile((B@np.bincount(ix,d))/(B@np.bincount(ix)),[2.5,97.5])],2))
def stat(s,g):
 r=np.argsort(np.argsort(-s,axis=-1),axis=-1)[np.arange(len(g)),g]
 return np.stack([r==0,r<5,1/(r+1)],axis=1).astype(float)
def ens(s):
 a=np.exp(s-s.max(-1,keepdims=True))
 return (a/a.sum(-1,keepdims=True)).mean(1)
def load(n):
 with np.load(str(n)+'.npz') as f:return [f[str(i)] for i in range(len(rows))]
gold=[np.array([q[0] for q in r[2]]) for r in rows]
lens=load(D/'lengths')
print('name R1 R5 MRR (%)')
base={}
for mode in ['last','full','blank']:
 ref=load(D/('best' if mode=='last' else mode))
 orig=[s[np.cumsum(l+int(mode!='last'))-1] for s,l in zip(ref,lens)]
 base[mode]=summary(mode,[stat(ens(s),g) for s,g in zip(orig,gold)])
 if not Path('time-'+mode+'.npz').exists():continue
 t=load('time-'+mode)
 for name,func in [('all',lambda x:np.logaddexp.reduce(x[...,0],-1)),('max',lambda x:x[...,1].max(-1)),('sharper',lambda x:np.logaddexp.reduce(x[...,2],-1)/2)]+[(str(j),lambda x,j=j:x[...,j,0]) for j in range(4)]:
  ss=[func(x) for x in t]
  z=summary(mode+' '+name,[stat(ens(s),g) for s,g in zip(ss,gold)])
  if name=='all':print('mean absolute logit error',np.mean([np.abs(a-b).mean() for a,b in zip(ss,orig)]))
  diff(z,base[mode])
if Path('over.npy').exists():print('top64 overlap',np.load('over.npy').mean())
for name in ['trainprompt','standard']:
 if not Path(name+'.npz').exists():continue
 s=load(name)
 for k,query in enumerate(['complete','cut','context+complete','context']):
  for j,pool in enumerate(['final','mean','max','lse']):
   z=summary(name+' '+query+' '+pool,[stat(a[j,:,k],g) for a,g in zip(s,gold)])
   if j==0 and k in [0,2]:diff(z,base['blank' if k==0 else 'full'])
def norm(x):
 return (x-x.mean(-1,keepdims=True))/x.std(-1,keepdims=True).clip(1e-8)
for mode,k in [('full',2),('blank',0)]:
 mem=[s[np.cumsum(l+1)-1].mean(1) for s,l in zip(load(D/mode),lens)]
 for name in ['trainprompt','standard']:
  if not Path(name+'.npz').exists():continue
  wr=[a[0,:,k] for a in load(name)]
  z=summary(mode+' + '+name+' fixed equal z',[stat(norm(m)+norm(w),g) for m,w,g in zip(mem,wr,gold)])
  diff(z,base[mode])
for name in ['trainprompt','standard']:
 if not Path(name+'-extra.npz').exists():continue
 raw=load(name+'-extra')
 for k,mode in enumerate(['last','preverb']):
  mem=[s[np.cumsum(l)-(1 if k==0 else l-3)] for s,l in zip(load(D/'best'),lens)]
  wr=[a[:,k] for a in raw]
  v=summary(mode+' memory',[stat(ens(m),g) for m,g in zip(mem,gold)])
  w=summary(mode+' '+name,[stat(x,g) for x,g in zip(wr,gold)])
  diff(w,v)
  z=summary(mode+' combined '+name,[stat(norm(m.mean(1))+norm(x),g) for m,x,g in zip(mem,wr,gold)])
  diff(z,v);diff(z,w)
