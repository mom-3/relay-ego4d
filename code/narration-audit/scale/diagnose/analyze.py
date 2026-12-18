import numpy as np,json,sys,math
from pathlib import Path
rows=json.load(open('data.json'));tags=json.load(open('tags.json'))
def load(n):return [x for x in np.load(n+'.npz').values()]
lens=load('lengths');golds=load('gold')
def metrics(s,g):
 diff=np.abs(np.arange(s.shape[-1])-g[:,None])
 sg=np.take_along_axis(s,g[:,None,None],2)
 v=np.exp((s-sg).astype('float64'))
 z=v.sum(-1)
 loss=np.log((v*(diff!=1)[:,None,:]).sum(-1)).mean(1)
 p=(v/z[:,:,None]).mean(1)
 r=(p>np.take_along_axis(p,g[:,None],1)).sum(-1)
 top=np.argmax(p,axis=1)
 return np.stack([loss,(r==0),(r<5),np.log(z).mean(1),np.abs(top-g)==1,np.log((diff!=1).sum(-1)),np.take_along_axis(p,g[:,None],1)[:,0],-np.log(np.take_along_axis(p,g[:,None],1)[:,0])],1)
def join(n):
 full=n in ('full','blank','wrong')
 out=[]
 for s,g,l in zip(load(n),golds,lens):
  if full:g=np.repeat(g[np.cumsum(l)-1],l+1)
  if n=='wrong_target':g=g[np.cumsum(l)-1]
  assert len(s)==len(g)
  out.append(metrics(s,g))
 return np.concatenate(out)
def show(label,x):
 print(label,len(x),' '.join('%.4f'%v for v in x.mean(0)))
print('name N loss R1 R5 unmasked_loss near1 uniform meanP ensemble_loss')
L=np.concatenate(lens);last=np.cumsum(L)-1;pos=np.arange(L.sum())-np.repeat(np.cumsum(L)-L,L)
parents=np.array([x[0] for t in tags for x in t])
def compare(name,x):
 show(name,x);show(name+'_pre',x[pos<4]);show(name+'_later',x[pos>=4]);show(name+'_last',x[last])
a=join('best');compare('best',a)
for i in range(11):show('pos'+str(i),a[pos==i])
for n in ['init','partial']:
 if Path(n+'.npz').exists():compare(n,join(n))
if not Path('cross2.npz').exists():sys.exit()
cross=np.mean([join('cross'+str(i)) for i in range(3)],0);compare('cross',cross)
end=np.cumsum(L+1)-1;mask=np.ones((L+1).sum(),bool);mask[end]=False
alts={}
for n in ['full','blank','wrong']:
 if not Path(n+'.npz').exists():sys.exit()
 x=join(n);alts[n]=x
 compare(n,x[mask]);show(n+'_end',x[end])
qs=[q for r in rows for q in r[2]]
assert len(qs)==len(parents)
ok=np.array([q[0]!=r[2][(j+1)%len(r[2])][0] and q[1]!=r[2][(j+1)%len(r[2])][1] and q[2]!=r[2][(j+1)%len(r[2])][2] for r in rows for j,q in enumerate(r[2])])
if Path('wrong_target.npz').exists():
 for n in alts:show('matched_'+n,alts[n][end][ok])
 show('matched_wrong_target',join('wrong_target')[ok])
for label,k,j in [('review',1,'review'),('candidate',1,'candidate'),('edge',2,1),('center',2,0)]:
 pick=np.array([x[k]==j for t in tags for x in t]);show(label,a[np.repeat(pick,L)])
for label,pick in [('nohist',np.array([not x[1] for x in qs])),('hist',np.array([bool(x[1]) for x in qs]))]:show(label,a[np.repeat(pick,L)])
byp=np.repeat(parents,L)
def ci(name,delta,p):
 unique,ix=np.unique(p,return_inverse=True);n=len(unique)
 samples=np.random.default_rng(58).integers(0,n,(4000,n))
 f=np.bincount(ix,weights=delta)[samples].sum(1)/np.bincount(ix)[samples].sum(1)
 print('paired delta',name,np.round([delta.mean(),*np.quantile(f,[.025,.975])],4))
ci('own - cross loss',a[:,0]-cross[:,0],byp)
ci('drop history - true loss',alts['blank'][mask,0]-a[:,0],byp)
ci('last - full loss',a[last,0]-alts['full'][end,0],parents)
ci('last - full R1',a[last,1]-alts['full'][end,1],parents)
def calibration(n):
 scores=load(n);diff=[];cnt=[]
 for s,g in zip(scores,golds):
  d=np.arange(s.shape[-1])-g[:,None]
  raw=s-np.take_along_axis(s,g[:,None,None],2)
  tmp=raw.astype('float64')
  tmp[np.broadcast_to((abs(d)==1)[:,None],raw.shape)]=-np.inf
  diff.append(np.pad(tmp,((0,0),(0,0),(0,64-s.shape[-1])),constant_values=-np.inf))
  cnt.append((abs(d)>1).sum(1))
 d=np.concatenate(diff);neg=np.concatenate(cnt)
 auc=1-(d>0).sum(-1).mean(1)/neg
 print(n,'per head AUC',auc.mean(),'early',auc[pos<4].mean(),'later',auc[pos>=4].mean())
 for beta in (.5,.75,1,1.25,1.5,2,3):
  loss=np.log(np.exp(beta*d).sum(-1)).mean(1)
  print(n,beta, np.round([loss.mean(),loss[pos<4].mean(),loss[pos>=4].mean(),loss[last].mean()],4))
calibration('best');calibration('cross0')
