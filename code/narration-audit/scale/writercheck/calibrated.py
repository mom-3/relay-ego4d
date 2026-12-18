"""Out-of-parent temperature selection for the last prediction state only."""
exec(open('eval_scores.py').read().split("print('name R1")[0])
gold=[np.array([q[0] for q in r[2]]) for r in rows]
lens=load(D/'lengths')
mem=[s[np.cumsum(l)-1].mean(1) for s,l in zip(load(D/'best'),lens)]
def z(x):return (x-x.mean(-1,keepdims=True))/x.std(-1,keepdims=True).clip(1e-8)
def cv(label,seq):
 loss=[]
 for x,g in zip(seq,gold):
  rel=(x-x[np.arange(len(g)),g,None]).astype(float)
  rel[np.abs(np.arange(x.shape[1])-g[:,None])==1]=-np.inf
  loss.append(np.log(np.exp(np.arange(.05,3.01,.05)[:,None,None]*rel).sum(-1)))
 L=np.concatenate(loss,axis=1)
 train=L.sum(1)[:,None]-np.array([np.bincount(ix,row) for row in L])
 beta=train.argmin(0)
 nll=L[beta[ix],np.arange(len(ix))]
 print(label,'NLL',nll.mean(),'beta range',.05*(beta.min()+1),.05*(beta.max()+1))
 return nll
base=cv('memory raw ensemble logits',mem)
cv('memory standardized',list(map(z,mem)))
for name in ['trainprompt','standard']:
 if not Path(name+'-extra.npz').exists():continue
 w=[x[:,0] for x in load(name+'-extra')]
 cv(name+' standardized',list(map(z,w)))
 comb=cv(name+' fixed equal sum',[z(a)+z(b) for a,b in zip(mem,w)])
 print('combined minus memory')
 d=comb-base; print('delta NLL and bootstrap CI',np.round(np.r_[d.mean(),np.percentile((B@np.bincount(ix,d))/(B@np.bincount(ix)),[2.5,97.5])],4))
