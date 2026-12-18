"""Proxy using the other narration pass per video, no same-pass target text in the search corpus.
No trained transform of licensed labels. The only fitted scalar is a CV temperature."""
from chronology import *
from scipy.optimize import minimize_scalar
passes,events,_=build_shifts()
opposite=lambda p:'narration_pass_2' if p=='narration_pass_1' else 'narration_pass_1'
meta=source()
sub=np.array([len(events[p,opposite(a)])>0 for p,a in zip(parents,passes)])
def terms(text):
 return set(w for w in re.findall('[a-z]+',text.lower())[3:] if w not in skip and len(w)>1)
def doc(p,pa,c,lo):
 start=meta[c][1];grid=bounds(c)[lo:lo+64]
 docs=[[] for _ in grid]
 for t,x in events[p,opposite(pa)]:
  j=np.searchsorted(grid[:,0],t-start,side='right')-1
  if j<0 or t-start>=grid[j,1]: continue
  docs[j].append(terms(x))
 return docs
alltext=np.zeros((N,64))
terms_match=np.zeros((N,64),int)
union=np.zeros(N,int);verbi=np.zeros(N,int);events_in_gold=np.zeros(N,int)
for k,(c,lo,qs,_) in enumerate(rows):
 ix=np.flatnonzero(B==k);p=parents[ix[0]]
 for pa in set(passes[a] for a in ix):
  docs=doc(p,pa,c,lo)
  vocab=[set.union(set(),*d) for d in docs]
  freq=collections.Counter(x for words in vocab for x in words)
  def idf(x):return 1+np.log((len(docs)+1)/(freq[x]+1))
  def norm(a):return np.sqrt(sum(idf(w) for w in a))
  def cos(a,b):return sum(idf(w) for w in (a&b))/max(1,norm(a)*norm(b))
  for a in ix:
   if pa!=passes[a]:continue
   q=terms(val[a]['text'])
   events_in_gold[a]=len(docs[g[a]])
   union[a]=bool(vocab[g[a]]&set(cues[a]))
   verbi[a]=v[a] in vocab[g[a]]
   for j,d in enumerate(docs):
    alltext[a,j]=max((cos(q,x) for x in d),default=0)
    terms_match[a,j]=bool(set(cues[a])&vocab[j])
valid=np.arange(64)<C[:,None]
ignore=(abs(np.arange(64)-g[:,None])==1)
neg=(abs(np.arange(64)-g[:,None])>1)&valid
mem=logits('blank',True)[end]
orig=logits('full',True)[end]
def evalx(scores,scale=False):
 d=np.where(valid,scores,-np.inf)
 top=d.max(1);r=(d[I,g]==top)/(d==top[:,None]).sum(1)
 d0=np.where(ignore,-np.inf,d-d[I,g,None]);y=np.zeros(N)
 if scale:
  temp=[]
  for p in set(pid[sub]):
   train=d0[(pid!=p)&sub];test=(pid==p)&sub
   fn=lambda t:np.mean(np.log(np.exp(train*t).sum(1)))
   opt=minimize_scalar(fn,method='bounded',bounds=(.01,20))
   y[test]=np.log(np.exp(d0[test]*opt.x).sum(1));temp.append(opt.x)
  print('scale min/mean/max',np.round([min(temp),np.mean(temp),max(temp)],4))
 else:y=np.log(np.exp(d0).sum(1))
 return y,r
new=evalx(alltext,True);memval=evalx(mem);fullval=evalx(orig)
print('n,Nparents',sub.sum(),len(set(pid[sub])),'empty alt-pass gold',np.mean(events_in_gold[sub]==0),'overlap nonverb/verb',union[sub].mean(),verbi[sub].mean())
for label,h in [('available',sub),('covered',sub&(events_in_gold>0)),('has_lexical',sub&(union==1)),('lexical_unique',sub&(union==1)&((neg*terms_match).sum(1)==0)),('many_lexical',sub&(union==1)&((neg*terms_match).sum(1)>=4)),('no_lexical',sub&(union==0))]:
 print(label,h.sum(),len(set(pid[h])))
 for key,(loss,r) in [('other_pass',new),('nohist',memval),('withhist',fullval)]:
  print(' ',key,'NLL',boot(loss[h],pid[h]),'tie-adjusted R1',boot(r[h],pid[h]))
 print('  nohist minus other_pass',boot((memval[0]-new[0])[h],pid[h]),boot((memval[1]-new[1])[h],pid[h]))
# Event support overlap among the top-1 errors, stratified by time.
for mode,z in [('blank',mem),('full',orig)]:
 x=np.where(neg,z,-np.inf);k=x.argmax(1)
 held=sub&(z[I,k]>z[I,g])
 random=(neg*terms_match).sum(1)/neg.sum(1)
 print(mode,held.sum(),'other-pass any shared content term in wrong top vs all eligible',boot(terms_match[I,k][held],pid[held]),boot(random[held],pid[held]))
 mirror=2*g-k
 ok=held&(mirror>=0)&(mirror<C)
 print(' same distance comparison',ok.sum(),len(set(pid[ok])),boot(terms_match[I,k][ok],pid[ok]),boot(terms_match[I[ok],mirror[ok]],pid[ok]),boot((terms_match[I,k][ok]-terms_match[I[ok],mirror[ok]]),pid[ok]))
