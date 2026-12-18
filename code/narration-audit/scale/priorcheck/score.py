import numpy as np
import json
from pathlib import Path
import collections
out=Path('../priorcheck')
tags=json.load(open('tags.json'))
allrows=json.load(open('data.json'))
def load(n):
 with np.load(n+'.npz') as f:return [x for x in f.values()]
lens=load('lengths');golds=load('gold');blank=load('blank');base=load('best')
def metrics(s,g):
 d=np.abs(np.arange(s.shape[-1])-g[:,None]);x=np.exp(s.astype(float)-s.max(-1,keepdims=True))
 q=x/x.sum(-1,keepdims=True)
 p=q.mean(1)
 rank=(p>np.take_along_axis(p,g[:,None],1)).sum(-1)
 loss=-np.log(np.take_along_axis(x,g[:,None,None],2).squeeze(-1)/(x*(d!=1)[:,None]).sum(-1)).mean(1)
 return np.stack([loss,rank==0,rank<5],-1)
results=collections.defaultdict(list);parent=[];heads=[];stats=[]
for l,g,b,s,t in zip(lens,golds,blank,base,tags):
 end=np.cumsum(l)-1;fst=end+1-l
 gt=g[end];n=len(gt);C=b.shape[-1];parent+=([t[0][0]]*n)
 final=s[end];prefix=b[:4].mean(0,keepdims=True)
 results['base'].append(metrics(final,gt))
 results['const'].append(metrics(prefix.repeat(n,0),gt))
 results['hist'].append(metrics(s[fst],gt))
 results['blank_final'].append(metrics(b[np.cumsum(l+1)-2],gt))
 pick=final.mean(0,keepdims=True)
 # Within-bank exchangeable permutation expectation for each ground truth.
 uniq,ix=np.unique(gt,return_inverse=True)
 per=np.stack([metrics(final,np.full(n,j)).mean(0) for j in uniq])
 results['swap'].append(per[ix])
 # Average all other queries, without the current caption. Diagnostic only.
 loo=(pick*n-final)/max(n-1,1)
 for a in [0.1,.25,.5,.75,1.,1.25]:
  results[f'loo_{a}'].append(metrics(final-a*loo,gt))
  results[f'const_{a}'].append(metrics(final-a*prefix,gt))
 p=np.exp(final-final.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
 heads.append(np.stack([((p.argmax(-1)==p.argmax(-1)[:,:1])[:,1:]).mean(1),(p*np.log(p/p.mean(1,keepdims=True))).sum(-1).mean(1)],1))
 if n>=10:
  top=p.mean(1).argmax(-1);co=lambda z:np.sum(np.bincount(z)*(np.bincount(z)-1))/(n*(n-1))
  stats.append((n,co(gt),co(top),1/C))
outcome={k:np.concatenate(v) for k,v in results.items()}
pa,ix=np.unique(parent,return_inverse=True)
samples=np.random.default_rng(199713).integers(0,len(pa),(5000,len(pa)))
def ci(a):
 totals=np.bincount(ix,weights=a)[samples].sum(1)/np.bincount(ix)[samples].sum(1)
 return np.quantile(totals,[.025,.975])
for k,x in outcome.items():
 dif=x-outcome['base']
 print(k,np.round(x.mean(0),5),np.round(ci(dif[:,0]),4),np.round(ci(dif[:,1]),4))
print('agreement and KL',np.vstack(heads).mean(0))
st=np.array(stats);print('pair collision: number of banks, number of examples, gold, retrieved, uniform',len(st),sum(st[:,0]),np.average(st[:,1:],axis=0,weights=st[:,0]))
