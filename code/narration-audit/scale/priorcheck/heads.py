import numpy as np, json,itertools
from pathlib import Path
def load(n):
 with np.load(n+'.npz') as f:return [x for x in f.values()]
lens=load('lengths');golds=load('gold');pairs=list(itertools.combinations(range(4),2))
for name in ('init','partial','best'):
 score=load(name)
 for mode in ('all','last'):
  arr=[]
  for s,l,g in zip(score,lens,golds):
   if mode=='last':
    ii=l.cumsum()-1;s=s[ii];g=g[ii]
   d=np.abs(np.arange(s.shape[-1])-g[:,None])
   z=np.exp(s.astype('float64')-s.max(-1,keepdims=True))
   p=z/z.sum(-1,keepdims=True);q=p.mean(1,keepdims=True)
   v=z*(d[:,None,:]!=1);v/=v.sum(-1,keepdims=True)
   nll=-np.log(np.take_along_axis(v,g[:,None,None],2).squeeze(-1))
   ens=-np.log(np.take_along_axis(v.mean(1),g[:,None],1)[:,0])
   ranks=p.argmax(-1)
   match=np.stack([ranks[:,i]==ranks[:,j] for i,j in pairs],axis=-1).mean(-1)
   arr.append(np.column_stack([match,(p*np.log(p/q)).sum(-1).mean(-1),nll.mean(-1),ens,nll.min(-1),(ranks==g[:,None]).mean(-1),q[:,0,:].argmax(-1)==g,(ranks==g[:,None]).any(-1)]))
  print(name,mode,len(np.concatenate(arr)),np.round(np.concatenate(arr).mean(0),6))
