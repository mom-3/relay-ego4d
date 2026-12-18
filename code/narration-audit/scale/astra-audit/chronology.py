from core import *
from functools import lru_cache
import math
@lru_cache(None)
def source():
 meta=json.load(open(data/'ego4d_meta/ego4d.json'))
 return {r['clip_uid']:(r['video_uid'],r['video_start_sec'],r['video_end_sec']) for r in meta['clips']}
def build_shifts():
 check=collections.defaultdict(list)
 def clean(s):return re.sub(r'^#c\s+c\s+','The camera wearer ',' '.join(s.split()),flags=re.I)
 for r in csv.DictReader(open(S/'screened.tsv'),delimiter='\t'):
  if r['parent'] in vpids:
   check[(r['clip'],int(r['chunk']),float(r['center_s']),clean(r['text']))].append(r['pass'])
 passes=[];ambig=0
 for r in val:
  found=check[(r['clip'],r['chunk'],r['time'],r['text'])]
  if len(found)!=1:ambig+=1
  passes.append(found[0])
 print('ambiguous_source_pass',ambig)
 events=collections.defaultdict(list)
 for p,a,t,x in csv.reader(open(S.parent/'events.tsv'),delimiter='\t'):
  if p in vpids and re.match(r'^#C\s+C\s+',x,re.I) and 'unsure' not in x.lower():
   events[p,a].append((float(t),clean(x)))
 for h in events.values():h.sort()
 print('passes',collections.Counter(passes),'available',collections.Counter(a for p,a in events))
 meta=source()
 history=[]
 for i,(r,pa) in enumerate(zip(val,passes)):
  p=r['parent'];c=r['clip'];t=r['time'];start=meta[c][1]
  h=events[p,pa]
  j=bisect.bisect_left(h,(t-.01,))
  prev=[(tt,text) for tt,text in h[max(0,j-2):j] if tt>=start and text.lower()!=r['text'].lower()]
  assert [z[1] for z in prev]==r['history']
  history.append([z[0] for z in prev])
 return passes,events,history
vpids=set(parents)
def timing():
 meta=source()
 checks={q['id']:q for q in map(json.loads,open(S/'verdicts.jsonl'))}
 out={}
 for split in ('train','val'):
  cnt=collections.Counter()
  dataset=list(map(json.loads,open(S/(split+'.jsonl'))))
  out[split]={r['parent'] for r in dataset}
  grids={c:bounds(c) for c in {r['clip'] for r in dataset}}
  banks=collections.defaultdict(list);tokens_per_bank=collections.defaultdict(list)
  for r in dataset:
   c=r['clip'];p=r['parent'];j=r['chunk'];t=r['time']
   assert all(checks[r['id']][k] is True for k in ('grounded','accurate','specific'))
   assert p==meta[c][0]
   a,b=grids[c][j]+meta[c][1]
   if not a<=t<b:cnt['offset_error']+=1
   if not a-.0001<=t<b+.0001:cnt['offset_error_tolerance']+=1
   n=len(grids[c]);lo=min(j//64*64,max(0,n-64)); C0=min(64,n)
   assert 0<=j-lo<C0
   if lo>0 and lo%64:cnt['overlap_tail']+=1
   if lo%64 and j-lo<64-lo%64:cnt['tail_bad']+=1
   z=rt.encode(r['text'],add_special_tokens=False).ids
   tokens_per_bank[c,lo].append(len(z));banks[c,lo].append(j-lo)
   cnt['rows']+=1;cnt['tokens']+=len(z)
   if not r['history']:cnt['empty_history']+=1
   if C0<64:cnt['short']+=1
   if len(z)<4 or z[:3]!=tokens[0].ids[:3]:cnt['wrong_prefix']+=1
  print('rows',split,cnt,'banks',len(banks),'parents',len(out[split]))
  sizes=np.array([len(b) for bank in banks.values() for b in [bank[i:i+16] for i in range(0,len(bank),16)]])
  tsizes=np.array([sum(b) for bank in tokens_per_bank.values() for b in [bank[i:i+16] for i in range(0,len(bank),16)]])
  per_token_w=tsizes.sum()/len(tsizes)/tsizes
  print('batch_sizes',np.bincount(sizes),'tsize',summary(tsizes),'rel_pertoken_w',summary(per_token_w),'ratio token ESS',sum(tsizes)/sum(tsizes*per_token_w**2))
  print('small batch <=4 fraction steps, examples, tokens',np.mean(sizes<=4),sizes[sizes<=4].sum()/sizes.sum(),tsizes[sizes<=4].sum()/tsizes.sum())
  print('singleton',np.mean(sizes==1),sum(sizes==1)/sizes.sum(),tsizes[sizes==1].sum()/tsizes.sum())
  print('mean updates per bank and longest streak',len(sizes)/len(banks),max(math.ceil(len(x)/16) for x in banks.values()))
 print('parent leakage count',len(out['train']&out['val']))
if __name__=='__main__':
 timing()
 passes,events,history=build_shifts()
 t=np.array([r['time'] for r in val])
 starts=np.array([source()[r['clip']][1] for r in val])
 offset=t-starts-np.array([r['chunk'] for r in val])*6
 prev=np.array([h[-1] if h else np.nan for h in history])
 lag=t-prev
 lagc=np.where(np.isfinite(lag),-np.floor((offset-lag)/6),9999).astype(int)
 print('lag seconds',summary(lag[np.isfinite(lag)]),'previous lag chunks',collections.Counter(lagc))
 scores=logits('full')
 blank=logits('blank')
 for group,ix in [('prefix',start+3),('predicate',start+nverb),('last',end-1),('complete',end)]:
  s=scores[ix]
  l,r=results(s);bl,br=results(blank[ix])
  means=s.mean(1).argmax(1)
  print('history profiles',group,'prev/next hits',np.mean(means==g-1),np.mean(means==g+1),'here',np.mean(means==g))
  for label,h in [('same',lagc==0),('adjacent',lagc==1),('far',(lagc>1)&(lagc<9999)),('left_boundary',offset<1),('right_boundary',offset>=5),('middle',(offset>=1)&(offset<5))]:
   h&=(g>=1)&(g<C-1)
   print(label,h.sum(),'loss,rec,history gain,top prev,next,prefer prev to next',np.round([l[h].mean(),r[h].mean(),(bl-l)[h].mean(),(means[h]==g[h]-1).mean(),(means[h]==g[h]+1).mean(),auc((s[I,:,np.maximum(g-1,0)]-s[I,:,np.minimum(g+1,63)]).mean(1))[h].mean()],4))
  for d in (1,2):
   sel=(lagc==d)&(g>=d)&(g<C-d)
   diff=(s[I,:,g]-s[I,:,g-lagc.clip(0,d)]).mean(1)
   print('lag',d,'n',sel.sum(),'prefer current over prev chunk',boot(auc(diff[sel]),pid[sel]))
