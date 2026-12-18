from core import *
print('tokens',N,L.sum(),'after predicate seen',((L-nverb).sum()/L.sum()),'after at least first lexical cue seen',np.maximum(0,L-ncue).sum()/L.sum(),'last before lexical cue',np.mean(ncue>=L),'no cues',sum(not c for c in cues))
pred=logits('best')
ll,r=results(pred,G);print('loss r1',ll.mean(),r.mean())
pos=np.arange(len(G))-np.repeat(np.cumsum(L)-L,L)
for name,h in [('generic',pos<4),('verb', (pos>=np.repeat(nverb,L))&(pos<np.repeat(ncue,L))),('cue',pos>=np.repeat(ncue,L))]:
 print('true token observations',name,h.sum(),h.mean(),ll[h].mean(),r[h].mean(),np.log(np.repeat(C-1-((g!=0)&(g!=C-1)),L)[h]).mean())
for mode in ('full','blank','wrong'):
 f=logits(mode)
 loss,rec=results(f,np.repeat(g,L+1))
 print(mode)
 def report(label,a,b,h):
  a=a[h];b=b[h];p=pid[h]
  print(label,len(a), 'before loss/r1, after loss/r1',np.round([loss[a].mean(),rec[a].mean(),loss[b].mean(),rec[b].mean()],5),'paired gain loss',boot(loss[a]-loss[b],p),'r1',boot(rec[b]-rec[a],p))
 for name,a,b,h in [('generic3',start,start+3,L>3),('verb',start+3,start+nverb,L>=nverb),('first_cue',start+nverb,start+ncue,L>=ncue),('first_cue_prev',start+ncue-1,start+ncue,L>=ncue),('after_cue',start+ncue,end,L>=ncue),('end_reveals_cue',end-1,end,L==ncue),('end_not_first_cue',end-1,end,L>ncue),('all',start,end,L>0)]:
  report(name,a,b,h)
 if mode=='full':
  l1=logits('best',True)
  print('causality_abs_diff_proxy',np.quantile(abs(l1[np.isfinite(l1)]-np.delete(f.mean(1),end,axis=0)[np.isfinite(l1)]),[.5,.99,1]))
# Pairs using disjoint gold chunks in the same video bank, ignoring adjacency
i,j=np.nonzero(np.triu((B[:,None]==B)&(np.abs(g[:,None]-g)>1),1))
mask=np.array([bool(cues[k]) for k in i]) & np.array([bool(cues[k]) for k in j])
i,j=i[mask],j[mask]
disjoint=np.array([set(cues[a]).isdisjoint(cues[b]) for a,b in zip(i,j)])
sameobj=np.array([cues[a]==cues[b] for a,b in zip(i,j)])
samefirst=np.array([cues[a][0]==cues[b][0] for a,b in zip(i,j)])
samev=v[i]==v[j]
X={}
for mode in ('full','blank'):
 f=logits(mode,True)
 for k,a in [('prefix',start+3),('predicate',start+nverb),('complete',end),('last',end-1)]:X[mode+'_'+k]=corrected(f[a],(i,j))
# Pair score: whether the sum of the two matched log probabilities is larger than after swapping assignments.
for group,cond in [('all',np.ones(len(i),bool)),('same_v_disjoint_cues',samev&disjoint),('different_v_identical_cues',~samev&sameobj),('different_v_same_first',~samev&samefirst),('different_v_disjoint',~samev&disjoint),('same_v_overlap',samev&~disjoint),('near_same_v_disjoint',samev&disjoint&(abs(g[i]-g[j])<=8)),('near_diff_v_identical',~samev&sameobj&(abs(g[i]-g[j])<=8)),('near_diff_v_disjoint',~samev&disjoint&(abs(g[i]-g[j])<=8))]:
 p=pid[i[cond]]
 print('PAIR',group,'n_pair,n_parent,n_unique_caption,avg_d',len(p),len(np.unique(p)),len(set(i[cond])|set(j[cond])),abs(g[i[cond]]-g[j[cond]]).mean())
 for name,delta in X.items():
  print(name,boot(auc(delta[cond]),p),'margin',boot(delta[cond],p))
 print('delta full vs blank, complete',boot(auc(X['full_complete'][cond])-auc(X['blank_complete'][cond]),p))
# Tight comparisons. Keep anchor, bank, and distance. Restrict the raw tail to hold all subsequent words fixed.
import itertools
def rawtail(text):return tuple(re.findall('[a-z]+',text.lower())[4:])
tails=[rawtail(r['text']) for r in val]
exact=np.array([tails[a]==tails[b] for a,b in zip(i,j)])
for use_filtered in (False,True):
 target=~samev&(sameobj if use_filtered else exact)
 obj=samev&disjoint
 print('FILTERED',use_filtered,'action only',target.sum(),'parents',len(set(pid[i[target]])))
 for name in ('blank_complete','blank_predicate','full_prefix','full_predicate','full_complete'):
  print(name,'two-way acc',boot(auc(X[name][target]),pid[i[target]]))
 # Each anchor has two alternative partners. First keep one matched pair-of-pairs for each anchor with a distance mismatch <=2, breaking ties by input order.
 for dd in (0,2):
  pairs=collections.defaultdict(lambda:[[],[]])
  for z,h in enumerate((target,obj)):
   for t in np.flatnonzero(h):
    for a,b in ((i[t],j[t]),(j[t],i[t])):pairs[a][z].append((t,abs(g[a]-g[b])))
  matched=[]
  for a,(x,y) in pairs.items():
   if not x or not y:continue
   opts=sorted((abs(da-db),m,n) for (m,da),(n,db) in itertools.product(x,y))
   dist,m,n=opts[0]
   if dist<=dd:matched.append((a,m,n))
  if not matched:continue
  a,u,w=np.array(matched).T
  print('matched',len(a),'parents',len(set(pid[a])),'max dist mismatch',dd, 'mean distances',abs(g[i[u]]-g[j[u]]).mean(),abs(g[i[w]]-g[j[w]]).mean())
  for name in ('blank_complete','blank_predicate','full_prefix','full_predicate','full_complete'):
   av=auc(X[name][u]);ob=auc(X[name][w])
   print(name,'action/object/gap',av.mean(),ob.mean(),boot(ob-av,pid[a]))
