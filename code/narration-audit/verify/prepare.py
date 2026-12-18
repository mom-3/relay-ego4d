from pathlib import Path
import csv,collections,random,hashlib,numpy as np,json,re
rng=random.Random(62553)
d=Path.home()/'data'
meta=json.load(open(d/'ego4d_meta/ego4d.json'))
scenario={x['video_uid']:x.get('scenarios') or [] for x in meta['videos']}
dirs={p.name.split('.')[0]:p.parent for p in d.glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
out=Path('frames');out.mkdir(exist_ok=True)
def frames(c,j):
 j=int(j);name=f'{c}_{j}'
 if not (out/name).exists():
  idx=np.load(dirs[c]/(c+'.idx.npy'));buf=[]
  with (dirs[c]/(c+'.jpegs.bin')).open('rb') as f:
   for offset,n in idx[j]:
    f.seek(int(offset));b=f.read(int(n));assert b[:2]==b'\xff\xd8';buf.append(b)
  (out/name).mkdir()
  for i,b in enumerate(buf):(out/name/f'{i}.jpg').write_bytes(b)
 return name
avoid=set()
examples={}
for x in csv.DictReader(open('../sample.csv')):
 if x['id'] in ('17','31'):
  examples[x['id']]=frames(x['clip'],x['chunk']);avoid.add(x['video'])
json.dump(examples,open('examples.json','w'))
a=list(csv.DictReader(open('../cpu/work/pilot.tsv'),delimiter='\t'))
rng.shuffle(a)
pick={}
for r in a:
 if r['parent'] not in avoid:pick.setdefault(r['parent'],r)
selected=rng.sample(list(pick.values()),1000)
by=collections.defaultdict(list)
for r in csv.DictReader(open('../cpu/work/screened.tsv'),delimiter='\t'):
 if r['quality']=='pass':by[r['clip']].append(r)
rows=[]
def make(idx,r,v,kind):
 text=re.sub(r'^#c\s+c\s+','',r['text'],flags=re.I)
 rows.append(dict(id=len(rows)+1,source_index=idx,kind=kind,video=v['parent'],frames=frames(v['clip'],v['chunk']),origin=r['parent'],source_chunk=int(r['chunk']),text='The camera wearer '+text))
for idx,r in enumerate(selected):make(idx,r,r,'original')
ids=rng.sample(range(1000),1000)
for i in ids:
 r=selected[i]
 candidates=[v for v in by[r['clip']] if abs(int(v['chunk'])-int(r['chunk']))>=4 and v['text'].lower()!=r['text'].lower()]
 if candidates:make(i,r,rng.choice(candidates),'same_clip')
 if len(rows)==1100:break
assert len(rows)==1100
used={x['source_index'] for x in rows[1000:]}
for i in [i for i in ids if i not in used][:100]:
 r=selected[i];v=rng.choice([t for t in selected if t['parent']!=r['parent'] and not set(scenario[t['parent']])&set(scenario[r['parent']])])
 make(i,r,v,'different_parent')
assert len(rows)==1200 and not avoid&{x['video'] for x in rows}
json.dump(rows,open('manifest.json','w'))
print(len(rows),len(list(out.iterdir())))
