import numpy as np, random,json,collections,os,csv,math,bisect,re
from pathlib import Path
rng=random.Random(3721)
D=Path.home()/'data'
dirs={p.name.split('.')[0]:p.parent for p in D.glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
meta=json.load(open(D/'ego4d_meta/ego4d.json'))
m={x['clip_uid']:x for x in meta['clips']}
by=collections.defaultdict(list)
for r in csv.DictReader(open('../cpu/work/screened.tsv'),delimiter='\t'):
 if r['priority']=='candidate':by[r['clip']].append(r)
sizes={c:len(np.load(dirs[c]/(c+'.idx.npy'))) for c in by}
print('all',len(by),sum(map(len,by.values())),sum(sizes.values()),sum(min(64,k) for k in sizes.values()),flush=True)
for n in [1,4,8,16,32]:
 print(n,'clips >=n, labels in them, steps/epoch incl remainders',sum(len(v)>=n for v in by.values()),sum(len(v) for v in by.values() if len(v)>=n),sum(math.ceil(len(v)/n) for v in by.values()),flush=True)
print('len>=64, >=32labels',sum(sizes[c]>=64 and len(by[c])>=32 for c in by),flush=True)
clips=[]
for c in sorted(by):
 if sizes[c]<64:continue
 v=[r for r in by[c] if int(r['chunk'])<64]
 if len(v)>=32:clips.append((c,v))
sample=rng.sample(clips,32)
pars={m[c]['video_uid'] for c,v in sample};hist=collections.defaultdict(list)
for p,pa,t,txt in csv.reader(open('../events.tsv'),delimiter='\t'):
 if p in pars:hist[p,pa].append((float(t),txt))
for v in hist.values():v.sort()
def clean(s):return re.sub(r"^#[Cc]\s+[Cc]\s+",'The camera wearer ',s)
Path('chunks').mkdir(exist_ok=True)
data=[]
for c,v in sample:
 origin=m[c]['video_start_sec'];qs=[]
 for r in rng.sample(v,32):
  h=hist[r['parent'],r['pass']];t=float(r['center_s'])
  i=bisect.bisect_left(h,(t-0.01,))
  prev=[clean(s) for tp,s in h[max(0,i-2):i] if tp>=origin]
  qs.append([int(r['chunk']),' '.join(prev),clean(r['text'])])
 data.append([c,qs])
 for ext in ['bounds.npy','idx.npy','jpegs.bin']:
  f=dirs[c]/(c+'.'+ext);target=Path('chunks')/f.name
  if not target.exists():target.symlink_to(f)
json.dump(data,open('data.json','w'))
print('parents',len(pars),'hist',sum(bool(h) for _,v in data for _,h,_ in v))
