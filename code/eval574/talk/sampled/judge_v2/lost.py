from pathlib import Path
import sys,csv,random
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from audit_off import *
import rubric,specific
refs={r['index']:r['video_uid'] for r in json.load(open('../../references.json'))}
def load(name):
 return {x['hash']:x['score'] for x in map(json.loads,open('../../../judged/ego-sonnet5-'+name+'.jsonl')) if x['model']=='anthropic/claude-sonnet-5'}
c={rubric:load('v2'),specific:load('specific')}
def get(x,p):
 if not x['answer']:return 0
 return c[p].get(hashlib.sha256((p.JUDGE_SYSTEM_PROMPT+p.JUDGE_USER_TEMPLATE.format(question=x['question'],ground_truth=x['reference'],answer=x['answer'])).encode()).hexdigest())
ms=['off','rl','shuffled','sft','context']
out=[]
scores={}
for m in ms:
 assert set(groups[m])==set(o)
 for i,x in groups[m].items():
  assert all(x[k]==o[i][k] for k in ['question','reference'])
  old=x['score'];new=get(x,rubric);filtered=get(x,specific) if old else 0
  scores[m,i]=(old,new,filtered)
  out.append([m,i,x['question'],x['reference'],x['answer'],old,new,filtered])
 print(m,[(len([i for i in o if scores[m,i][j]!=None]),sum(scores[m,i][j] or 0 for i in o)) for j in range(3)])
for i in [20065,39525,41607,22496,3230]:print(i,scores['off',i])
for a in out:
 if a[0]=="off" and a[5] and a[7]==0: print(*a[1:5],sep=" | ")
