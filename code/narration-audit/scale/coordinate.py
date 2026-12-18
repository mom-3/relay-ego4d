import json,subprocess,time,os,concurrent.futures,traceback
from pathlib import Path
nodes=[Path('.'),Path('w2'),Path('w3')]
records=json.load(open('manifest.json'))
training={r['id'] for r in records if r['split']=='train'}
assigned={p:set(json.load(open(p/'ids.json'))) for p in nodes}
assigned[nodes[0]].update(r['id'] for r in map(json.loads,open('seed.jsonl')))
assert sum(map(len,assigned.values()))==len(records)==len(set.union(*assigned.values()))
def remote(p,cmd,timeout=60):
 return subprocess.check_output(['./remote',cmd],cwd=p,timeout=timeout,text=True).strip()
def collect(p):
 if (p/'finished.local').exists():return 'finished'
 try:
  s=remote(p,'if test -f complete;then echo complete;elif test -f failure;then echo failure;else echo running;fi; if test -f verdicts.jsonl;then wc -l <verdicts.jsonl;else echo 0;fi').split()
  status,n=s[0],int(s[1])
  if p!=nodes[0] and n>0:
   subprocess.run(['bash','sync.sh'],cwd=p,timeout=70,check=True,stdout=subprocess.DEVNULL)
  if status=='complete' and n==len((p/'verdicts.jsonl').read_bytes().splitlines()):return 'finished'
  return status
 except Exception as e:
  print('warning',p,str(e),flush=True);return 'offline'
def load(p):
 path=p/'verdicts.jsonl'
 out={}
 if path.exists():
  for line in path.read_bytes().splitlines(keepends=True):
   if not line.endswith(b'\n'):break
   d=json.loads(line);i=d['id']
   assert i in assigned[p] and i not in out
   assert all(type(d[k])==bool for k in ['grounded','specific','accurate'])
   out[i]=d
 return out
def cleanup(p):
 if not (p/'removed').exists():
  with open(p/'cleanup.log','a') as f:
   if subprocess.call(['bash','cleanup.sh'],cwd=p,stdout=f,stderr=f)==0:(p/'removed').touch()
def join(results):
 with open('auxiliary.jsonl','w') as f:
  for p in nodes[1:]:
   for r in results[p].values():print(json.dumps(r),file=f)
 subprocess.run(['bash','-c','set -o pipefail;tar czf - auxiliary.jsonl join.py join.sh | ./remote "tar xzf - && bash join.sh"'],check=True,timeout=150)
 Path('joined').touch()
if __name__=='__main__':
 last={p:time.time() for p in nodes};count={p:0 for p in nodes}
 with concurrent.futures.ThreadPoolExecutor(6) as pool:
  while not Path('joined').exists():
   try:
    states=dict(zip(nodes,pool.map(collect,nodes)))
    results={p:load(p) for p in nodes}
    good=0
    for p,data in results.items():
     if len(data)>count[p]:count[p]=len(data);last[p]=time.time()
     good+=sum(i in training and d['grounded'] and d['specific'] and d['accurate'] for i,d in data.items())
    print(time.ctime(),[(str(p),states[p],count[p]) for p in nodes],good,flush=True)
    for p in nodes:
     if (p/'finished.local').exists():continue
     if states[p]=='finished':
      (p/'finished.local').touch()
      if p!=nodes[0]:pool.submit(cleanup,p)
     elif p!=nodes[0] and (states[p]=='failure' or time.time()-last[p]>1800):
      print('fall back to primary',p,flush=True)
      (p/'finished.local').touch();pool.submit(cleanup,p)
     elif good>=100000 or (p!=nodes[0] and (nodes[0]/'finished.local').exists() and time.time()-(nodes[0]/'finished.local').stat().st_mtime>420):
      remote(p,'touch halt')
    if all((p/'finished.local').exists() for p in nodes):
     join(results);break
   except Exception:
    traceback.print_exc()
   time.sleep(50)
