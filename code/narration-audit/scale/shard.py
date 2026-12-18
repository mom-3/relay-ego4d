import json,collections,hashlib,itertools
from pathlib import Path
rows=json.load(open('manifest.json'))
pilots={x['id'] for x in map(json.loads,open('seed.jsonl'))}
shards=[[],[],[]];counts=[-25000,0,0]
owners={}
for c,group in itertools.groupby(rows,key=lambda r:r['clip']):
 a=[x for x in group if x['id'] not in pilots]
 if not a:continue
 assert c not in owners
 w=counts.index(min(counts));owners[c]=w;counts[w]+=len(a)
 shards[w].extend(r['id'] for r in a)
assert len(set.union(*map(set,shards),pilots))==len(rows)==sum(len(a) for a in shards)+len(pilots)
for i,folder in enumerate(['.','w2','w3']):
 p=Path(folder); ids=shards[i]
 print(p,len(ids),ids[0],ids[-1])
 json.dump(ids,open(p/'ids.json','w'))
 if i:
  json.dump([c for c,w in owners.items() if w==i],open(p/'clips.json','w'))
print(hashlib.sha256(Path('manifest.json').read_bytes()).hexdigest())
