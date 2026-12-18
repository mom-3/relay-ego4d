import json,random,numpy as np,collections
from pathlib import Path
paths={p.name.split('.')[0]:p.parent for p in (Path.home()/'data').glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
rng=random.Random(372112)
rows=[]
for split,n in [('val',24),('train',128)]:
 groups=collections.defaultdict(set)
 for line in open('../'+split+'.jsonl'):
    r=json.loads(line)
    groups[r['parent']].add(r['clip'])
 candidates=[]
 for parent in sorted(groups):
    choices=[]
    for c in sorted(groups[parent]):
        p=paths[c]/(c+'.bounds.npy')
        b=np.load(p)[:64]
        if b.shape==(64,2) and np.array_equal(b,np.arange(64)[:,None]*6+np.array([0,6])): choices.append(c)
    if choices:candidates.append((parent,rng.choice(choices)))
 print(split,len(candidates),flush=True)
 rng.shuffle(candidates)
 assert len(candidates)>=n
 for p,c in candidates[:n]:rows.append(dict(split=split,parent=p,clip=c))
assert len(set(r['parent'] for r in rows))==len(rows)
json.dump(rows,open('manifest.json','w'))
Path('banks').mkdir(exist_ok=True)
for i,r in enumerate(rows):
 c=r['clip'];root=paths[c]
 idx=np.load(root/(c+'.idx.npy'))[:64]
 assert idx.shape==(64,8,2)
 with open(root/(c+'.jpegs.bin'),'rb') as f,open(f'banks/{i:03d}.bin','wb') as out:
    out.write(idx[:,:,1].astype('<i4').tobytes())
    for o,n in idx.reshape(-1,2):
        f.seek(o);a=f.read(n);assert len(a)==n;out.write(a)
