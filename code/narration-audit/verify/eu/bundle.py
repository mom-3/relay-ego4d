import csv, json, pathlib, re, zipfile, shutil
from pathlib import Path
out=Path('/mnt/data')
a=list(csv.DictReader(open('pilot-verdicts.csv')))
pair=list(csv.DictReader(open('paired.csv')))
assert len(pair)==200 and len(a)==1200
dup={int(x['original_id']) for x in pair if x['control_kind']=='same_clip' and x['control_accept']=='True'}
orig=[x for x in a if x['kind']=='original' and x['accepted']=='True']
with open('retained-for-review.csv','w') as f:
 w=csv.writer(f);w.writerow(['id','parent','clip','chunk','claim','overlapping_control_accept','repeat_disagreement','manual_concern'])
 def read(p):return {r['id']:all(r[k] for k in ['grounded','specific','accurate']) for r in map(json.loads,open(p+'/verdicts.jsonl'))}
 r1=read('repeat');r2=read('gpuplace')
 for x in orig:
  i=int(x['id']);w.writerow([i,x['origin'],x['frames'].rsplit('_',1)[0],x['source_chunk'],x['text'],i in dup if i in {int(p['original_id']) for p in pair if p['control_kind']=='same_clip'} else '',r1[i]!=r2[i] if i in r1 else '',i in {419,974} if i in {419,974,594,172} else ''])
print('flagged overlapping',len(dup & {int(x['id']) for x in orig}))
with zipfile.ZipFile(out/'relay-qwen4-pilot.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in ['README.md','visual-notes.md','summary.txt','timing.txt','stability.txt','controls.txt','serve.sh','gpu.sh','compare.sh','pilot.sh','client.py','model.json','fetch.py','timing.py','repeat_check.py','summarize.py','pairs.py','bundle.py','pilot-verdicts.csv','paired.csv','retained-for-review.csv','accepted.jsonl','verdicts.jsonl','cpuplace.log','gpuplace.log','pilot.log','repeat.log','smoke.log','smoke-verdicts.jsonl','../prepare.py','../manifest.json','../examples.json']:
  z.write(p,Path(p).name)
 for m in ['cpuplace','gpuplace','repeat']:z.write(m+'/verdicts.jsonl')
for p in ['pilot-verdicts.csv','retained-for-review.csv']:shutil.copy(p,out/('relay-'+p))
with zipfile.ZipFile(out/'relay-qwen4-pilot.zip') as z:assert z.testzip() is None
