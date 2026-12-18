import csv,json,collections,math
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
p=Path('/mnt/data')
q={r['index']:r for r in json.load(open('val.json'))}
rows=[json.loads(l) for l in open('slots.jsonl')]
summary=list(csv.DictReader(open(p/'ego4d-final-retrieval.csv')))
with open('per_query.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['qa_number','gold_chunks','mode','positions']+list(summary[0])[4:])
 ids={k:i for i,k in enumerate(q)}
 for i,*rest in rows:w.writerow([ids[i],*rest])
for a in (0,1,2):
 r=[v for v in rows if v[2]=='prompt' and (not a or v[1]==a)]
 print(a,len(r),collections.Counter(int(x[6]*4) for x in r),sum(int(x[8]) for x in r),sum(int(x[7]) for x in r))
r=[v for v in rows if v[2]=='targets']
print('total matches',round(sum(v[3]*64*v[4] for v in r)),sum(v[3]*64 for v in r))
