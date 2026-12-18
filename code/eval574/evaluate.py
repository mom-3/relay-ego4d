from pathlib import Path
import os,subprocess as sp,sys,tarfile,json
bucket=os.environ['B']
ids={str(x['id']) for x in json.load(open('eval.json'))['rows']}
assert len(ids)==574
def publish(arm,partial=False):
 paths=list(Path(arm).glob('*.json'))
 if not paths and partial:return
 if not partial:assert {p.stem for p in paths}==ids
 name=arm+('-progress.tar' if partial else '.tar')
 with tarfile.open(name,'w') as tar:
  for p in paths:tar.add(p)
 sp.run(['gcloud','storage','cp',name,bucket+'/'+name],check=not partial,timeout=120)
if __name__=='__main__':
 arm=sys.argv[1]
 assert arm in ('sft','rl')
 sp.run([sys.executable,'run_arm.py',arm],check=True)
 if arm=='rl':
  publish('rl')
  sp.run(['sha256sum','-c','init.pt.sha256'],check=True)
  with sp.Popen([sys.executable,'run_arm.py','pre']) as p:
   while True:
    try:
     assert p.wait(timeout=45)==0
     break
    except sp.TimeoutExpired:
     try:publish('pre',True)
     except (sp.TimeoutExpired,OSError) as e:print(type(e).__name__,flush=True)
  publish('pre')
