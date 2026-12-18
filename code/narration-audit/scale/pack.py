from pathlib import Path
import numpy as np, json,collections,sys
rows=json.load(open('manifest.json'))
paths={p.name.split('.')[0]:p.parent for p in (Path.home()/'data').glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
folder=Path(sys.argv[1]);jobs=collections.defaultdict(set)
for i in json.load(open(folder/'ids.json')):
 r=rows[i-1];assert i==r['id'];jobs[r['clip']].add(r['chunk'])
dst=folder/'payload';dst.mkdir(exist_ok=True)
assert list(jobs)==json.load(open(folder/'clips.json'))
for k,(c,idx) in enumerate(jobs.items()):
 orig=np.load(paths[c]/(c+'.idx.npy'))
 new=np.zeros(orig.shape,dtype='int64')
 with open(paths[c]/(c+'.jpegs.bin'),'rb') as f,open(dst/(c+'.jpegs.bin'),'wb') as g:
  for j in sorted(idx):
   for n,(off,l) in enumerate(orig[j]):
    f.seek(int(off));data=f.read(int(l));assert len(data)==l and data[:2]==b'\xff\xd8'
    new[j,n]=[g.tell(),len(data)]
    g.write(data)
 np.save(dst/(c+'.idx.npy'),new)
 if k%100==0:print(k,flush=True)
 (folder/'packed').write_text(str(k+1))
print('done',len(jobs))
