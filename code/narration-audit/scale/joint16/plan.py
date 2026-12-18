from pathlib import Path
from collections import defaultdict,Counter
import json,random,math,hashlib
q=json.load(open('../qa-epoch/qa.json'))
rows=[r for b in q['steps'] for r in b]
rng=random.Random(42)
by=defaultdict(list)
for r in rows:by[r['clip_uid']].append(r)
old=sum(sum(x['loc'][2] for x in {r['clip_uid']:r for r in rows[i:i+16]}.values()) for i in range(0,len(rows),16))
print('old',old,len(by),Counter(map(len,by.values())))
groups=defaultdict(list)
for c,b in by.items():
 rng.shuffle(b)
 for i in range(0,len(b),16):groups[len(b[i:i+16])].append(b[i:i+16])
for l in groups.values():rng.shuffle(l)
order=[]
while any(groups.values()):
 step=[]
 while len(step)<16:
    k=max((k for k,v in groups.items() if v and k+len(step)<=16),default=None)
    if not k:break
    step+=groups[k].pop()
 order.append(step)
print('packed',len(order),Counter(map(len,order)))
if len(order)!=2906:
 flat=sum(order,[]);order=[flat[i:i+16] for i in range(0,len(flat),16)]
last=order.pop();rng.shuffle(order);order.append(last)
sources=[]
oldloc={}
for i in range(2):
 off=0
 for c,n,path in json.load(open('../qa-epoch/shard%d.json'%i)):
    oldloc[c]=(i,off,n,path);off+=n
seen=set();new={};total=0
def convert(r):
 global total
 c=r['clip_uid']
 assert list(oldloc[c][:3])==r['loc']
 if c not in new:
    _,_,n,path=oldloc[c]
    new[c]=[total,n]
    sources.append([c,n,path]);total+=n
 return dict(index=r['index'],loc=new[c],gold_chunk_ids=r['gold_chunk_ids'],p=r['p'],y=r['y'],n=r['n'])
val=[convert(r) for r in q['val']]
print('val',total)
steps=[[convert(r) for r in b] for b in order]
assert len({r['index'] for b in steps for r in b})==sum(map(len,steps))==46485
assert len(steps)==2906 and len(steps[-1])==5 and all(len(b)==16 for b in steps[:-1])
assert not {x['video_uid'] for x in rows}&{x['video_uid'] for x in q['val']}
def cost(b):return sum(n for o,n in set(tuple(r['loc']) for r in b))
print('total',total,'train',sum(map(cost,steps)),'max',max(map(cost,steps)),'first',list(map(cost,steps[:10])))
print('size GB',sum((Path(p)/(c+'.jpegs.bin')).stat().st_size for c,n,p in sources)/1e9)
json.dump(dict(val=val,steps=steps,total=total),open('plan.json','w'))
json.dump(sources,open('sources.json','w'))
