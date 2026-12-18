import json,collections,random,csv
from pathlib import Path
ref={x['index']:x for x in json.load(open('references.json'))}
def compare(records,base="sft",target="rl"):
 print(target,"vs",base)
 previous={ref[r['id']]['video_uid'] for r in records if r['split']=='original'}
 for label,rows in [('new510',[r for r in records if r['split']!='original']),('all574',records),('new_bank292',[r for r in records if r['split']=='new_bank']),('new_video106',[r for r in records if ref[r['id']]['video_uid'] not in previous]),('original64',[r for r in records if r['split']=='original'])]:
  assert len(rows)==int(''.join(x for x in label if x.isdigit()))
  groups=collections.defaultdict(list)
  for r in rows:groups[ref[r['id']]['video_uid']].append(r[target]-r[base])
  g=[(sum(v),len(v)) for v in groups.values()]
  rng=random.Random(443)
  boot=[]
  for _ in range(10000):
   sums,counts=zip(*rng.choices(g,k=len(g)))
   boot.append(100*sum(sums)/sum(counts))
  boot.sort()
  print(label,dict(n=len(rows),videos=len(g),pre=sum(r['pre'] for r in rows),sft=sum(r['sft'] for r in rows),rl=sum(r['rl'] for r in rows),wins=sum(r[target]>r[base] for r in rows),losses=sum(r[target]<r[base] for r in rows),em=[sum(r['em'][i] for r in rows) for i in (0,1,2)],delta_pp=100*sum(x for x,n in g)/len(rows),ci95_pp=[boot[250],boot[9749]]))
if __name__=='__main__':
 rows=list(map(json.loads,open('paired.jsonl')))
 assert len(set(r['id'] for r in rows))==len(rows)==574
 compare(rows)
 compare(rows,"pre","sft")
 compare(rows,"pre","rl")
 with open('results.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['id','subset','hop','question','reference','sft_answer','rl_answer','pre_answer','sft_judge','rl_judge','pre_judge','sft_em','rl_em','pre_em'])
  for r in rows:
   i=r['id'];a,b,c=[json.load(open(f'{arm}/{i}.json')) for arm in ['sft','rl','pre']]
   w.writerow([i,r['split'],ref[i]['hop_type'],a['question'],a['reference'],a['answer'],b['answer'],c['answer'],r['sft'],r['rl'],r['pre'],*r['em']])
