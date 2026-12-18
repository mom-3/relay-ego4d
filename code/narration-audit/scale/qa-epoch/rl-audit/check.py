from pathlib import Path
import json,collections as c,re,random
import numpy as np
base=Path('../../..')
held=set(json.load(open('../heldout.json')))
def read(s):return map(json.loads,open(base/('stage2_2b_cot_wave1_1b'+s+'.jsonl')))
def norm(x):return ' '.join(x.lower().split()).strip(' .?!')
def key(r):return r['clip_uid'],norm(r['question'])
used=set();seen=set();clips=set()
for r in read('_passed_cleaned'):
 used.add(key(r));seen.add(norm(r['question']));clips.add(r['clip_uid'])
labels=c.defaultdict(set);cand={};n=c.Counter()
files={p.name.split('.')[0]:p.parent for p in Path.home().glob('data/ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
for i,r in enumerate(read('')):
 k=key(r);labels[k].add((norm(r['answer']),tuple(sorted(r['gold_chunk_ids']))))
 n['raw']+=1
 if r['passed']:continue
 n['not_passed']+=1
 if r['video_uid'] in held:continue
 n['not_held']+=1
 if k in used or norm(r['question']) in seen:continue
 n['new']+=1
 if not r['answer'].strip() or not r['question'].strip() or r['clip_uid'] not in files:continue
 if any(x in r['question']+r['answer'] for x in ['<think>','</think>','<|im_','<|endoftext|>']):continue
 g=sorted(set(r['gold_chunk_ids']))
 if not g or (len(g)>1 and max(g)-min(g)<=1):continue
 cand[k]=(i,r)
cand=[v for k,v in cand.items() if len(labels[k])==1]
print(n,'filtered',len(cand),flush=True)
ready=[(i,r) for i,r in cand if r['clip_uid'] in clips]
print('same clip',len(ready),'new clip',len(cand)-len(ready),flush=True)
qa=json.load(open('qa.json'))
loc={r['clip_uid']:r['loc'] for b in qa['steps'] for r in b}
def cache(r):
 a,o,k=loc[r['clip_uid']]
 return o+k<=[115*512,113*512][a]
fast=[(i,r) for i,r in ready if cache(r)]
print('cached',len(fast),len(set(r['clip_uid'] for _,r in fast)),len(set(r['video_uid'] for _,r in fast)),flush=True)
valid=[]
for i,r in fast:
 g=r['gold_chunk_ids'];m=loc[r['clip_uid']][2]
 if min(g)<0 or max(g)>=m or len(g)!=len(r['spans']):continue
 if not all(abs(6*a-b[0])<.01 and 0<b[1]-b[0]<=6.01 for a,b in zip(g,r['spans'])):continue
 valid.append((i,r))
print('cached screened',len(valid),c.Counter(r['hop_type'] for _,r in valid),len(set(r['video_uid'] for _,r in valid)))
random.Random(42).shuffle(valid)
seenq=set();parents=set();pool=[]
for i,r in valid:
 q=norm(r['question'])
 if q in seenq or r['video_uid'] in parents:continue
 seenq.add(q);parents.add(r['video_uid'])
 pool.append(dict(source_index=i,loc=loc[r['clip_uid']],hop_type=r['hop_type']))
print('one per parent',len(pool),c.Counter(x['hop_type'] for x in pool))
json.dump(pool,open('rl-audit/candidates.json','w'))
