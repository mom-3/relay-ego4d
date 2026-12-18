import json,random,collections,numpy as np
from pathlib import Path
paths={p.name.split('.')[0]:p.parent for p in (Path.home()/'data').glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
groups=collections.defaultdict(list)
for l in open('../val.jsonl'):
 r=json.loads(l);c=r['clip'];n=len(np.load(paths[c]/(c+'.idx.npy')))
 j=r['chunk'];lo=min(j//64*64,max(0,n-64))
 groups[c,lo].append([j-lo,' '.join(r['history']),r['text'],r['parent'],r['priority'],r['edge'],r['id']])
a=list(groups.items());random.Random(372112).shuffle(a)
rows=[[c,lo,[v[:3] for v in qs],'val'] for (c,lo),qs in a]
tags=[[v[3:] for v in qs] for _,qs in a]
clips=list(dict.fromkeys(r[0] for r in rows))
print(len(clips),len(rows),sum(len(r[2]) for r in rows),sum((paths[c]/(c+'.jpegs.bin')).stat().st_size for c in clips)/1e9)
for name,x in [('data',rows),('tags',tags),('clips',clips)]:json.dump(x,open(name+'.json','w'))
