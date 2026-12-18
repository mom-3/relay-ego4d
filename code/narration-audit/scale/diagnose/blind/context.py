import json,csv,collections
r=[x for x in json.load(open('blind/key.json')) if x['n'] in (5,10,12,26,35,39)]
m={x['clip_uid']:x for x in json.load(open('/home/researcher/data/ego4d_meta/ego4d.json'))['clips']}
parents={x['parent'] for x in r}
d=collections.defaultdict(list)
for p,k,t,x in csv.reader(open('../../events.tsv'),delimiter='\t'):
 if p in parents:d[p,k].append((float(t),x))
for x in r:
 print(x['n'],x['history'])
 for mode in ['gold','pred']:
  origin=m[x['clip']]['video_start_sec']+6*x[mode]
  for pa in ('narration_pass_1','narration_pass_2'):
   items=sorted((round(t-origin,1),z) for t,z in d[x['parent'],pa] if -10<t-origin<6)
   print(mode,pa[-1],items[-6:])
