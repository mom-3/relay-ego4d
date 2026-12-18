import sys,os
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from audit_off import groups,o
from rubric import *
os.chdir('../../../judged');sys.path.insert(0,os.getcwd())
src=Path('broker.py').read_text().split('workers=')[0].replace("'broker.lock'","'v2-ego.lock'").replace('sampled-sonnet5-default-v1.jsonl','ego-sonnet5-v2.jsonl')
exec(src)
from rubric import JUDGE_SYSTEM_PROMPT,JUDGE_USER_TEMPLATE
use_sampled_sonnet()
def key(x):return x['question'],x['reference'],x['answer']
todo=list(dict.fromkeys(key(groups[m][i]) for m in ['off','rl','shuffled','sft','context'] for i in sorted(o,key=lambda i:i not in [20065,41607,39525])))
def job(t):return verdict(*t)
print(len(todo),len(cache),cost,flush=True)
with concurrent.futures.ThreadPoolExecutor(20) as ex:
 for n,v in enumerate(ex.map(job,todo)):
  if n<3 or n%100==0:print(n,v['score'],cost,flush=True)
print('done',cost,flush=True)
