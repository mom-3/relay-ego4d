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
if any(None in v for v in scores.values()):sys.exit()
dest=P('/mnt/data')
with (dest/'ego-judge-audit.csv').open('w',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow('method id question reference answer original full_rejudge original_and_specific'.split());w.writerows(sorted(out,key=lambda a:(a[1] not in [20065,39525,41607],a[5]==a[7],a[0],a[1])))
(dest/'ego-judge-prompts.txt').write_text('Sonnet 5, original answers, 510 held-out questions per method. Empty answers score zero.\n\n'+ '\n\n'.join(label+'\n'+p.JUDGE_SYSTEM_PROMPT+'\n\n'+p.JUDGE_USER_TEMPLATE for p,label in [(rubric,'full_rejudge (independent scoring of every nonempty answer)'),(specific,'original_and_specific (additional check only for original passes, retain original failures)')]))
for j in range(3):
 videos=collections.defaultdict(list)
 for i in o:videos[refs[i]].append(scores['rl',i][j]-scores['off',i][j])
 pairs=[(sum(v),len(v)) for v in videos.values()]
 rng=random.Random(1234)
 ds=[]
 for _ in range(10000):
  a,b=zip(*rng.choices(pairs,k=len(pairs)));ds.append(100*sum(a)/sum(b))
 print(j,len(videos),sum(map(sum,videos.values()))/5.1,sorted(ds)[250],sorted(ds)[9749])
