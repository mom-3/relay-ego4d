import json,collections,math,random,sys,os
from pathlib import Path
import numpy as np
def main():
 rows=json.load(open('manifest.json'))
 checks={x['id']:x for x in map(json.loads,open('verdicts.jsonl'))}
 assert all(i==r['id'] for i,r in enumerate(rows,1))
 assert set(checks)<=set(range(1,len(rows)+1))
 passed=[r for r in rows if r['id'] in checks and all(checks[r['id']][f] is True for f in ('grounded','specific','accurate'))]
 rng=random.Random(372112)
 splits={};pairs=[];stats={}
 for split in ('val','train'):
  keep=[r for r in passed if r['split']==split]
  by=collections.defaultdict(list)
  for r in keep:by[r['clip']].append(r)
  windows=[];used=[]
  for c,rs in by.items():
   n=len(np.load('chunks/'+c+'.idx.npy',mmap_mode='r'))
   if n<4:continue
   banks=collections.defaultdict(list)
   for r in rs:
    j=r['chunk'];assert 0<=j<n
    lo=min(j//64*64,max(0,n-64))
    banks[lo].append((j-lo,' '.join(r['history']),r['text'],r))
   for lo,qs in banks.items():
    rng.shuffle(qs)
    if split=='train':qs=qs[:100000-len(used)]
    if not qs:break
    windows.append((c,lo,[q[:3] for q in qs],split))
    used.extend(q[3] for q in qs)
  rng.shuffle(windows)
  splits[split]={r['parent'] for r in used}
  stats[split]=dict(rows=len(used),parents=len(splits[split]),banks=len(windows),steps=sum(math.ceil(len(q)/16) for _,_,q,_ in windows),flags=dict(collections.Counter(r['priority'] for r in used)))
  with open(split+'.jsonl','w') as f:
   for r in used:print(json.dumps(r),file=f)
  pairs.extend(windows)
 assert not splits['val']&splits['train']
 assert len(pairs)>0
 print(stats,flush=True)
 json.dump(stats,open('stats.json','w'))
 json.dump(pairs,open('data.json','w'))
if __name__=='__main__':main()
