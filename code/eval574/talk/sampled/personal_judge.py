import os,sys,runpy,json,getpass,time,resource,urllib.request as req
from pathlib import Path
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
os.umask(0o077)
root=Path.cwd()
assert sys.stdin.isatty()
for job in ('rag','scratch'):
 sys.argv=['score_sampled.py',job,'results']
 script=(root/'score_sampled.py').read_text()
 ns={}
 exec(script.split('os.chdir(')[0],ns)
 assert len(ns['records'])=={'rag':3062,'scratch':574}[job]
print('Ready for RAG + Scratch only. Personal OpenRouter key, Sonnet 5. Stop at $1.50 of additional usage.')
if '--check' in sys.argv or os.getenv('CHECK_ONLY'):sys.exit()
os.chdir('../../../judged')
sys.path.insert(0,os.getcwd())
while True:
 k=getpass.getpass('Personal OpenRouter key (hidden, press Enter to run): ').strip()
 if not k.startswith('sk-or-') or not k.isascii() or not k.isprintable():continue
 try:
  with req.urlopen(req.Request('https://openrouter.ai/api/v1/key',headers={'Authorization':'Bearer '+k}),timeout=15) as r:
   data=json.load(r)['data']
  if data.get('limit_remaining')==0:print('Key has no remaining allowance.');continue
 except Exception:print('Key verification failed.');continue
 while True:
  try:import broker;break
  except BlockingIOError:time.sleep(2)
 if broker.token==k:print('Same key as previous run. No charges.');continue
 break
broker.token=k
del k
broker.charges=Path('personal-sonnet-usage.jsonl')
broker.cost=7.8-1.50+sum(x['cost'] for x in broker.records(broker.charges))
broker.use_sampled_sonnet()
for job in ('rag','scratch'):
 os.chdir(root)
 sys.argv=['score_sampled.py',job,'results']
 if Path(job,'judged.jsonl').exists():continue
 print('Scoring',job,flush=True)
 runpy.run_path('score_sampled.py',run_name='__main__')
 print('Finished',job,flush=True)
print('Done. Key discarded.')
