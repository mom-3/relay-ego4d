import csv,collections,math,numpy as np
from pathlib import Path
files={p.name.split('.')[0]:p for p in (Path.home()/'data').glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
groups=collections.Counter((r['clip'],int(r['chunk'])//64) for r in csv.DictReader(open('../cpu/work/screened.tsv'),delimiter='\t') if r['priority']=='candidate')
sizes={k:min(64,len(np.load(files[k[0]]))-64*k[1]) for k in groups}
print(len(groups),sum(sizes.values()),sum(groups.values()),min(sizes.values()))
for K in (1,8,16,32):
 print(K,sum(math.ceil(n/K) for n in groups.values()),sum(sizes[k]*math.ceil(n/K) for k,n in groups.items()),sum(sizes[k]<4 for k in groups))
