"""2x2 matched-vs-swapped assignment. Query and candidate additive biases cancel."""
from core import *
W=S/'writercheck'
pairs=[]
for b in range(len(rows)):
 z=np.flatnonzero(B==b)
 for a,x in enumerate(z):
  for y in z[:a]:
   if abs(g[x]-g[y])>1 and cues[x] and cues[y]:pairs.append((x,y))
i,j=np.array(pairs).T
tails=[tuple(re.findall('[a-z]+',r['text'].lower())[4:]) for r in val]
raw=(v[i]!=v[j]) & np.array([tails[x]==tails[y] for x,y in pairs])
action=(v[i]!=v[j]) & np.array([cues[x]==cues[y] for x,y in pairs])
obj=(v[i]==v[j]) & np.array([set(cues[x]).isdisjoint(cues[y]) for x,y in pairs])
allpairs=np.ones(len(i),bool)
def metrics(s):
 return auc(corrected(s.astype('float64'),(i,j)))
bl=logits('blank',True)
full=logits('full',True)
# Note Writer history-only input does not contain the generic target phrase, and different models have different prompts.
mem=[metrics(x) for x in (bl[end],bl[end-1],full[end],full[start])]
names=['caption','minus_last','history_caption','history']
M={'all':allpairs,'action':action,'raw_action':raw,'object':obj}
for key,mask in M.items():
 print(key,mask.sum(),len(set(pid[i[mask]])),'memory',np.round([s[mask].mean() for s in mem],5))
 if key=='action':print('paired diff memory w/hist prefix through The camera wearer minus full',boot((metrics(full[start+3])-mem[2])[mask],pid[i[mask]]))
for mode in ('trainprompt','standard'):
 if not (W/(mode+'.npz')).exists():continue
 scores=np.zeros((4,N,4,64))
 with np.load(W/(mode+'.npz')) as r:
  for k,c in enumerate(CB):
   x=r[str(k)]
   assert x.shape==(4,sum(B==k),4,c)
   scores[:,B==k,:,:c]=x
 for m,label in enumerate(('final','mean','max_region','lse_region')):
  for q,what in enumerate(names):
   values=metrics(scores[m,:,q,:])
   print(mode,label,what,'ALL action raw_action object',np.round([values[z].mean() for z in M.values()],5))
   if m==0 and q in (0,2):
    for key,z in M.items():
     print('   ',key,'writer',boot(values[z],pid[i[z]]),'vs memory Δ',boot((values[z]-mem[q][z]),pid[i[z]]))
 extra=W/(mode+'-extra.npz')
 if extra.exists():
  with np.load(extra) as r:
   for k,c in enumerate(CB):
    x=r[str(k)]
    assert x.shape==(sum(B==k),4,c)
    scores[0,B==k,:,:c]=x
  for q,(what,query) in enumerate((('last_history',full[end-1]),('prefix3',full[start+3]))):
   m=metrics(query)
   w=metrics(scores[0,:,q,:])
   for key,z in M.items():
    print(mode,what,key,'writer vs memory',boot(w[z],pid[i[z]]),boot(m[z],pid[i[z]]),'Δ',boot((w[z]-m[z]),pid[i[z]]))
