import json,csv,collections,random,bisect,re,hashlib,math
from pathlib import Path
import numpy as np
data=Path.home()/'data'
paths={p.name.split('.')[0]:p.parent for p in data.glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
m={x['clip_uid']:x for x in json.load(open(data/'ego4d_meta/ego4d.json'))['clips']}
avoid={m[n.split('_')[0]]['video_uid'] for n in json.load(open('examples.json')).values()}
rng=random.Random(372112)
parents=collections.defaultdict(list)
stats=collections.Counter()
pilot={ (r['frames'],r['text']):r['id'] for r in json.load(open('../verify/manifest.json')) if r['kind']=='original' }
decisions={x['id']:x for x in map(json.loads,open('../verify/eu/verdicts.jsonl'))}
def clean(s):
 return re.sub(r'^#c\s+c\s+','The camera wearer ',' '.join(s.split()),flags=re.I)
for r in csv.DictReader(open('screened.tsv'),delimiter='\t'):
 c=r['clip'];p=r['parent']
 if p in avoid or r['quality']!='pass':continue
 assert m[c]['video_uid']==p
 parents[p].append(r)
hist=collections.defaultdict(list)
for p,pa,t,x in csv.reader(open('../events.tsv'),delimiter='\t'):
 if p in parents and re.match(r'^#C\s+C\s+',x,re.I) and 'unsure' not in x.lower():hist[p,pa].append((float(t),clean(x)))
for h in hist.values():h.sort()
order=sorted(parents);rng.shuffle(order)
val=set(order[:round(len(order)*.03)])
out=[];confirmed=[];seen=set();clips=[];gb=0
for p in order:
 groups=collections.defaultdict(list)
 for r in parents[p]:groups[r['clip']].append(r)
 for c,rs in sorted(groups.items()):
  clips.append(c);gb+=(paths[c]/(c+'.jpegs.bin')).stat().st_size
  a=m[c]['video_start_sec']
  for r in sorted(rs,key=lambda r:(int(r['chunk']),float(r['center_s']))):
   j=int(r['chunk']);t=float(r['center_s']);h=hist[p,r['pass']]
   i=bisect.bisect_left(h,(t-.01,))
   text=clean(r['text'])
   k=(p,round(t,3),text.lower())
   if k in seen:continue
   seen.add(k)
   history=[s for tp,s in h[max(0,i-2):i] if tp>=a and s.lower()!=text.lower()]
   name=f'{c}_{j}'
   new=dict(id=len(out)+1,parent=p,clip=c,chunk=j,frames=name,text=text,history=history,time=t,split='val' if p in val else 'train',priority=r['priority'],edge=int(r['edge']))
   out.append(new);stats[(new['split'],new['priority'])]+=1
   if (name,text) in pilot:
    d=decisions[pilot[name,text]]
    confirmed.append(dict(id=new['id'],pilot=d['id'],**{f:d[f] for f in ('grounded','specific','accurate')}))
print(len(out),stats,len(order),len(val),len(clips),gb/1e9,len(confirmed))
assert len(set(clips))==len(clips) and len(out)>150000
json.dump(out,open('manifest.json','w'))
json.dump(clips,open('clips.json','w'))
json.dump(sorted(val),open('heldout.json','w'))
with open('seed.jsonl','w') as f:
 for r in confirmed:print(json.dumps(r),file=f)
