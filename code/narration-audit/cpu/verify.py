import csv,json,sys,collections
from pathlib import Path
D=Path(sys.argv[1])
m=json.load(open(D/'ego4d_meta/ego4d.json'))
cl={x['clip_uid']:x for x in m['clips']}
par={x['video_uid']:x for x in m['videos']}
q={x['video_uid'] for x in map(json.loads,open(sys.argv[2]))}
stats=collections.Counter()
for src in ['screened','missing','pilot']:
 count=0
 for r in csv.DictReader(open('work/'+src+'.tsv'),delimiter='\t'):
  count+=1;v=r['parent'];p=par[v];splits={p[k] for k in ('split_em','split_av','split_fho','split_goalstep')}
  assert 'train' in splits and splits<={'train',None} and (v in q)==(r['source']=='qa')
  if src=='missing':continue
  c=cl[r['clip']];assert v==c['video_uid']
  assert abs(float(r['center_s'])-float(r['offset_s'])-6*int(r['chunk'])-c['video_start_sec'])<.002
  if src=='pilot':
   assert r['priority']=='candidate' and r['edge']=='0'
   stats[(p['scenarios'] or ['unknown'])[0]]+=1
 print(src,count)
print(stats.most_common(6))
