from pathlib import Path
import sys,csv,random
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from audit_off import *
from rubric import *
refs={r['index']:r['video_uid'] for r in json.load(open('../../references.json'))}
cache={x['hash']:x['score'] for x in map(json.loads,open('../../../judged/ego-sonnet5-v2.jsonl'))}
def get(x):
 if not x['answer']:return 0
 return cache.get(hashlib.sha256((JUDGE_SYSTEM_PROMPT+JUDGE_USER_TEMPLATE.format(question=x['question'],ground_truth=x['reference'],answer=x['answer'])).encode()).hexdigest())
ms=['off','rl','shuffled','sft','context']
out=[]
for m in ms:
 assert set(groups[m])==set(o)
 d=collections.Counter()
 for i,x in groups[m].items():
  assert all(x[k]==o[i][k] for k in ['question','reference'])
  v=get(x)
  if v is None:continue
  d[x['score'],v]+=1
  out.append([m,i,x['question'],x['reference'],x['answer'],x['score'],v,v-x['score']])
 print(m,sum(d.values()),d[1,1]+d[1,0],d[1,1]+d[0,1],'-',d[1,0],'+',d[0,1])
for i in (20065,39525,41607):print(i,get(o[i]))
if len(out)<2550:sys.exit()
dest=P('/mnt/data')
with (dest/'ego-judge-v2.csv').open('w',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow('method id question reference answer v1 v2 delta'.split());w.writerows(sorted(out,key=lambda a:(a[-1],a[0],a[1])))
(dest/'ego-judge-v2-prompt.txt').write_text(JUDGE_SYSTEM_PROMPT+'\n\n'+JUDGE_USER_TEMPLATE)
videos=collections.defaultdict(list)
for i in o:videos[refs[i]].append(get(groups['rl'][i])-get(o[i]))
pairs=[(sum(v),len(v)) for v in videos.values()]
rng=random.Random(1234)
ds=[]
for _ in range(10000):
 a,b=zip(*rng.choices(pairs,k=len(pairs)));ds.append(100*sum(a)/sum(b))
print(len(videos),sorted(ds)[250],sorted(ds)[9749])
