"""Held-out parent confidence calibration comparing a memory logit and a Writer cosine on matched slices."""
from core import *

W=S/'writercheck'
fh=logits('full');fb=logits('blank');h=fh.mean(1);b=fb.mean(1)
valid=np.arange(64)<C[:,None];trainmask=valid&(abs(np.arange(64)-g[:,None])!=1)
def calc(a):
 m=np.where(valid,a,0).sum(1)/C
 d=np.where(valid,a-m[:,None],0)
 return d / np.sqrt((d**2).sum(1)/C).clip(1e-6)[:,None]
def cal(z):
 z=np.where(trainmask,z-z[I,g,None],-np.inf)
 # Bootstrap-free leave-parent-out minimization using cached total losses per parent.
 grid=np.arange(.05,4.001,.025)
 allv=np.array([np.log(np.exp(z*t).sum(1)) for t in grid])
 stats=np.array([np.bincount(pid,weights=v) for v in allv])
 k=(stats.sum(1,keepdims=True)-stats).argmin(0)
 assert k.min()>0 and k.max()<len(grid)-1
 return allv[k[pid],I]
def loadw(mode):
 gathered=[]
 with np.load(W/(mode+'.npz')) as r:
  for i,c in enumerate(CB):
   x=r[str(i)]
   if x.ndim==4:x=x[0]
   gathered.append(np.pad(x,[(0,0),(0,0),(0,64-c)],constant_values=-np.inf))
 return np.concatenate(gathered)
for mode in ('trainprompt','standard'):
 if not (W/(mode+'-extra.npz')).exists():continue
 w=loadw(mode);extra=loadw(mode+'-extra')
 for q,base,wr in [('full',h[end],w[:,2]),('blank',b[end],w[:,0]),('last',h[end-1],extra[:,0]),('prefix3',h[start+3],extra[:,1])]:
  a=calc(base);d=calc(wr)
  l=cal(a);u=cal(d);f=cal((a+d)/2)
  print(mode,q,'memory/writer/mean NLL (z-score then 1 temperature per LOO parent fold)',np.round([l.mean(),u.mean(),f.mean()],5),'memory-writer',boot(l-u),'memory-mean',boot(l-f),flush=True)
  orig=results((fb if q=='blank' else fh)[{'prefix3':start+3,'last':end-1}.get(q,end)])[0]
  print("   raw memory vs calibrated normalized fusion",np.round(orig.mean(),5),boot(orig-f))
