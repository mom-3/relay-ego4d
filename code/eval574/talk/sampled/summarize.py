from pathlib import Path as P
import time,subprocess as sp,os,traceback
os.environ['OPENBLAS_NUM_THREADS']='1'
jobs=['main','rag','mem','scratch']
def changed():
 paths=[P(j)/x for j in jobs for x in ['matched.jsonl','judged.jsonl']]+[P('../scratch/metrics.jsonl'),P('../../longqa/full/verified')]
 return [p.stat().st_mtime_ns if p.exists() else None for p in paths]
prior=None
while True:
 try:
  for j in jobs:
   d=P(j);d.mkdir(exist_ok=True)
   if (d/'judged.jsonl').exists():continue
   if ((d if j!='scratch' else P('../scratch'))/'verified').exists():phase='results'
   elif (d/'matched.tar').exists() and not (d/'matched.jsonl').exists():phase='matched'
   else:continue
   print(time.ctime(),'scoring',j,phase,flush=True)
   sp.run(['python3','score_sampled.py',j,phase],check=True)
  cur=changed()
  if any(cur) and cur!=prior:
   sp.run(['chartsenv/bin/python','report_sampled.py'],cwd='..',check=True)
   sp.run(['python3','sync_paper.py'],cwd='..',check=True)
   prior=cur
  if all((P(j)/'judged.jsonl').exists() for j in jobs) and P('../../longqa/full/verified').exists():break
 except Exception:traceback.print_exc()
 time.sleep(120)
