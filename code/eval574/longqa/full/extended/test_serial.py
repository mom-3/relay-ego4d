import os,json,tempfile,tarfile,hashlib,runpy
from pathlib import Path as P
from report_full import read_results,summarize
data=json.load(open('questions.json'));truth=json.load(open('../../dev.json'));seen=json.load(open('../../dev_exposure.json'))
assert len(data)==50
with tarfile.open('bundle.tar') as bundle:
 for n in ['questions.json','pipeline.py','evaluate_hour.py']:
  assert bundle.extractfile(n).read()==P(n).read_bytes()
 assert all(x in bundle.getnames() for x in ['sampling.py','bench.py'])
 assert all(p in bundle.getnames() for v in data.values() for q in v['rows'] for p in q['images'])
template=json.loads(next(P('../partial').glob('*_rl.jsonl')).read_text().splitlines()[0])
with tempfile.TemporaryDirectory() as temp:
 os.chdir(temp);P('out').mkdir();P('extra/out').mkdir(parents=True);os.chdir('extra')
 for uid,v in data.items():
  for arm in ['rl','rag2','rag4','rag8','rag16','recent768']:
   path=(P('../out') if arm in ['rl','rag2'] else P('out'))/(uid+'_'+arm+'.jsonl')
   with path.open('w') as f:
    for q in v['rows']:
     n=q['chunks'];r=dict(template,id=q['id'],chunks=n,build_ms=0)
     if arm.startswith('rag'):r['top']=list(range(min(n,int(arm[3:]))))
     if arm=='recent768':r.update(frames=min(768,n*8),window_start=max(0,n*8-768),window_end_exclusive=n*8)
     print(json.dumps(r),file=f)
 rows=read_results(data,truth,seen,P('out'))
 assert len(rows)==7092 and sum(x['subset']=='unseen' for x in rows)==3066
 a,b=summarize(rows)
 assert len(a)==18 and len(b)==15 and all(x['rl_minus_baseline_pp']==0 for x in b)
 print('synthetic report OK',len(rows),len(a),len(b))
