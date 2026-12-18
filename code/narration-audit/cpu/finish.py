from pathlib import Path
import csv,collections,sys,json,random,re,math
out=Path(sys.argv[1])
def read(f):return list(csv.DictReader(open(out/f),delimiter='\t' if 'tsv' in f else ','))
def key(r):return r['clip'],r['chunk']
quality=read('quality.csv');q={key(x):x for x in quality}
a=read('cached.tsv');b=read('missing.tsv')
assert len(q)==len(quality) and set(q)==set(map(key,a))
assert not ({x['parent'] for x in a}&{x['parent'] for x in b})
assert all(x['decoded']=='8' for x in quality if x['quality']!='reject')
def save(f,rows):
 with open(out/f,'w') as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def priority(x):
 text=x['text'].lower()
 if q[key(x)]['quality']=='reject':return 'exclude'
 if q[key(x)]['quality']!='pass' or int(x['edge']):return 'review'
 if re.search(r'\b(hands?|arms?|legs?|fingers?|head|eyes?|body|steps?|mouth|nose|foot|feet|waist|hair|man|woman|boy|girl|person|x|y|z)\b',text) and not re.search(r'\bwith (the |his |her )?(left |right )?hand',text):return 'review'
 if re.search(r'\b(around|forwards?|backwards?|something|stuff|somewhere|this|that|there|him|himself|herself|them|things?|it|unsure)\b',text):return 'review'
 return 'candidate'
for x in a:x.update(priority=priority(x),quality=q[key(x)]['quality'])
save('screened.tsv',a)
rng=random.Random(12319)
v=collections.defaultdict(list)
rng.shuffle(a)
for x in a:
 if x['priority']=='candidate':v[x['parent']].append(x)
picked=[];seen=set()
while len(picked)<10000 and v:
 for parent in rng.sample(sorted(v),len(v)):
  if len(picked)==10000:break
  while v[parent]:
   x=v[parent].pop()
   if key(x) not in seen:
    seen.add(key(x));picked.append(x);break
  if not v[parent]:del v[parent]
save('pilot.tsv',picked)
assert len(seen)==len(picked) and all(x['quality']=='pass' and x['edge']=='0' for x in picked)
def summary(a):
 return dict(rows=len(a),parents=len(set(r['parent'] for r in a)),chunks=len(set(map(key,a))) if a[0]['clip'] else None,source=collections.Counter(x['source'] for x in a))
data=dict(quality=collections.Counter(x['quality'] for x in quality),flags=collections.Counter(x['flags'] for x in quality),priority=collections.Counter(x['priority'] for x in a),cached=summary(a),missing=summary(b),candidate=summary([x for x in a if x['priority']=='candidate']),pilot=summary(picked),outside=summary([x for x in a if x['source']=='new']))
print(data)
json.dump(data,open(out/'summary.json','w'),indent=2)
