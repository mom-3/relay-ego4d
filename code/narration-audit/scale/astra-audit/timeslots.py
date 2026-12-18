"""Timestamps in Ego4D are point annotations. No supervision is given within the six-second chunk."""
from chronology import *
W=S/'writercheck'
meta=source()
grid={r['clip']:bounds(r['clip']) for r in val}
interval=np.array([grid[r['clip']][r['chunk']] for r in val])
width=interval[:,1]-interval[:,0]
offset=np.array([r['time']-meta[r['clip']][1] for r in val])-interval[:,0]
label=(offset/width*4).astype(int).clip(0,3)
print('label histogram',np.bincount(label),'width extremes',width.min(),width.max())
# Among distinct targets in the same chunk, ask whether their *relative* time is ordered.
i,j=np.array([(a,b) for b in I for a in np.flatnonzero((B==B[b])&(g==g[b])&(label<label[b]))]).T
print('pairs,parents',len(i),len(set(pid[i])))
for name in ('full','last','blank'):
 fn=W/('time-'+name+'.npz')
 if not fn.exists():continue
 with np.load(fn) as f:
  s=np.zeros((N,4,64,4,3))
  for k,c in enumerate(CB):
   x=f[str(k)]
   assert x.shape==(sum(B==k),4,c,4,3)
   s[B==k,:,:c]=x
  s[:,:,np.arange(64),:,:]=np.where((C[:,None]>np.arange(64))[:,None,:,None,None],s,-np.inf)
 lse=s[...,0];summed=np.logaddexp.reduce(lse,axis=3)
 y=logits('blank' if name=='blank' else 'full')[end-(name=='last')]
 diff=np.abs(summed[np.isfinite(y)]-y[np.isfinite(y)])
 print(name,'repro MAE / max / loss',diff.mean(),diff.max(),results(summed)[0].mean())
 for metric,h in (('sum',lse),('max',s[...,1]),('sum2',s[...,2])):
  gold=h[I,:,g]
  p=np.exp(gold-np.logaddexp.reduce(gold,axis=-1,keepdims=True)).mean(1)
  goldlog=gold.mean(1)
  top=p.argmax(1)
  first=top==label
  print(name,metric,'mean p, argmax hist',np.round(p.mean(0),4),np.bincount(top,minlength=4))
  print('  raw H@1',boot(first,pid),'mean mass on true group',boot(p[I,label],pid),'mass by true bin')
  print(np.round(np.array([p[label==k].mean(0) for k in range(4)]),4))
  print('  raw recall per bin',[round(np.mean(top[label==k]==k),3) for k in range(4)])
  for tag,ix in [('all',np.ones(len(i),bool)),('d>=2',label[j]-label[i]>=2),('d=3',label[j]-label[i]==3)]:
   d=goldlog[i,label[i]]-goldlog[i,label[j]]+goldlog[j,label[j]]-goldlog[j,label[i]]
   e=(p@np.arange(4))[j]-(p@np.arange(4))[i]
   print('  within-gold',tag,ix.sum(),'assignment',boot(auc(d[ix]),pid[i[ix]]),'time ordering',boot(auc(e[ix]),pid[i[ix]]),'margin',boot(d[ix],pid[i[ix]]))
  if metric!='sum':continue
  # Query-independent per-gold preference control among all queries in the bank, using log probabilities to remove global shifts.
  prior=np.zeros_like(goldlog)
  for b in range(len(rows)):
   ix=np.flatnonzero(B==b)
   prior[ix]=h[ix].mean((0,1))[g[ix]]
  rel=goldlog-prior
  reltop=rel.argmax(1)
  print('  after subtracting within-bank temporal score profile',boot((reltop==label),pid))
  print('  recall by bin',[round(np.mean(reltop[label==k]==k),3) for k in range(4)])
