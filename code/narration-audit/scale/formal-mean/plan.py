import json,random,numpy as np
from pathlib import Path
rows=list(map(json.loads,open('../../../stage2_2b_cot_wave1_1b_passed_cleaned.jsonl')))
h=set(json.load(open('../heldout.json')))
v=json.load(open('../visual-v3-mean/manifest.json'))[:24]
assert {r['parent'] for r in v}<=h
clips={r['clip_uid']:r['video_uid'] for r in rows if r['video_uid'] not in h}
assert len(clips)==10907 and set(clips.values()).isdisjoint(h)
paths={p.name.split('.')[0]:p.parent for p in (Path.home()/'data').glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
order=sorted(clips)
random.Random(372112).shuffle(order)
source=[];banks=[]
for r in v:
    c=r['clip']
    source.append([c,64,str(paths[c])])
for c in order:
    root=paths[c]
    bounds=np.load(root/(c+'.bounds.npy'))
    idx=np.load(root/(c+'.idx.npy'),mmap_mode='r')
    n=len(bounds)
    assert np.allclose(bounds[:,0],np.arange(n)*6)
    assert idx.shape==(n,8,2) and n>=5
    source.append([c,n,str(root)])
    count=(n+63)//64
    for i in range(count):
        start,end=n*i//count,n*(i+1)//count
        banks.append(dict(clip=c,parent=clips[c],start=start,n=end-start))
total=sum(b['n'] for b in banks)
assert total==685397 and 5<=min(r['n'] for r in banks)<=max(r['n'] for r in banks)<=64
steps=8*len(banks)
cfg=dict(seed=42,shuffle=372112,total=steps,warm=round(steps*.05),stable_end=round(steps*.9),peak=1e-4,floor=1e-5,chunks=total)
print(cfg,len(banks),len(source),total*8)
json.dump(dict(cfg=cfg,val=v,banks=banks),open('plan.json','w'))
json.dump(source,open('sources.json','w'))
