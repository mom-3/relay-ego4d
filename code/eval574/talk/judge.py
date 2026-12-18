from pathlib import Path as P
import os,sys,json,tarfile
d=P.cwd();job=sys.argv[1]
os.chdir('../../judged');sys.path.insert(0,os.getcwd())
import broker
def judge(x):
 assert not any(a in x[k] for a in ('<think>','</think>','<|') for k in ('question','reference','answer'))
 return broker.verdict(x['question'],x['reference'],x['answer'])
path=d/job/'judged.jsonl'
with tarfile.open(d/job/'results.tar') as t,path.with_suffix('.tmp').open('w') as f:
 paths=sorted(x.name for x in t if x.name.endswith('.json'))
 for j in range(0,len(paths),16):
  names=paths[j:j+16];rows=[json.load(t.extractfile(x)) for x in names]
  for p,r,v in zip(names,rows,broker.workers.map(judge,rows)):
   r.pop('trace',None);r.pop('tokens',None);r.pop('ranked',None)
   print(json.dumps(dict(**r,method=p.split('/')[0],score=v['score'],judge=v['model'])),file=f)
path.with_suffix('.tmp').replace(path)
