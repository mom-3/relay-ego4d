import json,random,statistics,collections
from pathlib import Path
a=json.load(open('eval.json'))
ref={x['index']:x for x in json.load(open('references.json'))}
videos=collections.defaultdict(set)
for row in a['rows']:
 videos[ref[row['id']]['video_uid']].add(tuple(row['loc']))
def build(row,count=4):
 parent=ref[row['id']]['video_uid']
 target=tuple(row['loc'])
 rng=random.Random('relay-v1-'+str(target))
 for _ in range(500):
  others=rng.sample(sorted(set(videos)-{parent}),count-1)
  clips=[target]+[rng.choice(sorted(videos[k])) for k in others]
  if sum(c[1] for c in clips)<=500:break
 else:raise RuntimeError
 rng.shuffle(clips)
 offset=sum(n for a,n in clips[:clips.index(target)])
 return dict(id=row['id'],clips=clips,gold=[offset+i for i in row['gold_chunk_ids']],target=clips.index(target))
out=[build(r) for r in a['rows']]
n=[sum(x[1] for x in r['clips']) for r in out]
print(min(n),statistics.mean(n),max(n),collections.Counter(r['target'] for r in out))
json.dump(out,open('mix4.json','w'))
