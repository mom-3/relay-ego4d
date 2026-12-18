exec(open('analyze.py').read().split("a=join('best')")[0])
import re,collections
stop=set('the camera wearer a an of to in up down and on at into back off out right left with his her hands hand from it around over under their for both on top aside by away onto other'.split())
def cue(s):
 a=re.findall('[a-z]+',s.lower())[3:]
 return set(a[1:])-stop
def calc(s,g,idx):
 x=s[:,[g]+list(idx)]
 z=np.exp(x.astype(float)-x[:,0:1])
 loss=np.log(z.sum(1)).mean()
 p=(z/z.sum(1,keepdims=True)).mean(0)
 return np.array([loss,float(p.argmax()==0)])
data=collections.defaultdict(list)
for i,(s,g,l) in enumerate(zip(load('best'),golds,lens)):
 q=rows[i][2]; C=s.shape[-1];chunk=collections.defaultdict(set)
 for j,h,t in q:chunk[j]|=cue(t)
 for v,(j,h,t),tag in zip(s[np.cumsum(l)-1],q,tags[i]):
  neg=sorted([k for k in range(C) if abs(k-j)>1],key=lambda k:abs(k-j))
  if len(neg)>=16:
   data['time'].append((tag[0],calc(v,j,neg[:8]),calc(v,j,neg[-8:])))
  a=cue(t)
  if not a:continue
  sim=[k for k in neg if chunk[k]&a];dis=[k for k in neg if chunk[k] and not chunk[k]&a]
  # Compare a shared-word and a no-shared-word labeled distractor at equal temporal distance, opposing sides.
  ks=[k for k in sim if (2*j-k) in dis]
  if ks:
   x=np.mean([calc(v,j,[k]) for k in ks],0)
   y=np.mean([calc(v,j,[2*j-k]) for k in ks],0)
   data['word'].append((tag[0],x,y))
for name,d in data.items():
 p,x,y=zip(*d);x=np.array(x);y=np.array(y)
 print(name,len(p),len(set(p)),x.mean(0),y.mean(0))
 u,ix=np.unique(p,return_inverse=True);n=len(u)
 samples=np.random.default_rng(58).integers(0,n,(4000,n))
 for delta in (x-y).T:
  f=np.bincount(ix,weights=delta)[samples].sum(1)/np.bincount(ix)[samples].sum(1)
  print(np.round([delta.mean(),*np.quantile(f,[.025,.975])],4))
