import numpy as np, json
def load(n):
 with np.load(n+'.npz') as f:return list(f.values())
lens=load('lengths');golds=load('gold');tags=json.load(open('tags.json'))
parents=np.array([x[0] for tag in tags for x in tag])
L=np.concatenate(lens)
parent=np.repeat(parents,L)
idx=np.arange(L.sum())-np.repeat(np.cumsum(L)-L,L)
last=np.zeros(len(idx),bool);last[L.cumsum()-1]=True
def compute(score):
 out=[]
 for s,g,l in zip(score,golds,lens):
  c=s.shape[-1]
  diff=np.abs(np.arange(c)-g[:,None])
  z=np.exp(s.astype('float64')-np.take_along_axis(s,g[:,None,None],2))
  data=[]
  for r in [2,4,8,16,32,64]:
   inside=(diff<=r)&(diff!=1)
   n=inside.sum(1)
   loss=np.log((z*inside[:,None,:]).sum(-1)).mean(-1)
   data.append(np.stack((loss,np.log(n)),axis=-1))
  out.append(np.stack(data,axis=1))
 return np.concatenate(out)
def printrow(label,x):
 vals=x.mean(0)
 print(label,'N',len(x))
 for i,r in enumerate([2,4,8,16,32,64]):
  l,base=vals[i]
  print('  %2d local NLL %.4f / %.4f gain %.4f, normalized %.3f. Outer gain %.4f / %.4f'%(r,l,base,base-l,1-l/base,vals[-1,1]-vals[-1,0]-(base-l),vals[-1,1]-base))
a=compute(load('best'))
for label,sel in [('all',idx>=0),('last',last),('early',idx<4),('later',idx>=4)]:printrow(label,a[sel])
# Paired residual at radius 8 by parent.
for sel in [idx>=0,last]:
 v=a[sel];p=parent[sel]
 _,ix=np.unique(p,return_inverse=True);n=ix.max()+1
 r=np.random.default_rng(2123).integers(0,n,size=(5000,n))
 def avg(t):return np.bincount(ix,weights=t)[r].sum(1)/np.bincount(ix)[r].sum(1)
 local=avg(v[:,2,0]);base=avg(v[:,2,1]);full=avg(v[:,-1,0]);unif=avg(v[:,-1,1])
 print('local fraction of all gain, normalized local, normalized global',np.quantile(np.array([(base-local)/(unif-full),1-local/base,1-(full-local)/(unif-base)]),[.025,.5,.975],axis=1))
