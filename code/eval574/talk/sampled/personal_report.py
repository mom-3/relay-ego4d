import json,csv,statistics as st,collections,random,hashlib,sys
from pathlib import Path
sys.path.insert(0,'../../../judged')
from rag20_judge_prompt import JUDGE_SYSTEM_PROMPT,JUDGE_USER_TEMPLATE
cache={r['hash']:r['score'] for r in map(json.loads,open('../../../judged/sampled-sonnet5-default-v1.jsonl')) if r['model']=='anthropic/claude-sonnet-5'}
qs={r['index']:r['question'] for r in json.load(open('../../references.json'))}
refs={r['id']:dict(r,question=qs[r['id']]) for r in json.load(open('../../eval.json'))['rows'] if r['split']!='original'}
video={r['index']:r['video_uid'] for r in json.load(open('../../references.json'))}
a=collections.defaultdict(dict)
for group in ['main','mem','scratch','rag']:
 for x in map(json.loads,open(group+'/judged.jsonl')):
  if x['split']=='original':continue
  i=x['id'];q=refs[i];m=x['method']
  assert x['question']==q['question'] and x['reference']==q['reference'] and i not in a[m]
  if x['answer']:
   h=hashlib.sha256((JUDGE_SYSTEM_PROMPT+JUDGE_USER_TEMPLATE.format(question=x['question'],ground_truth=x['reference'],answer=x['answer'])).encode()).hexdigest()
   assert x['judge']=='anthropic/claude-sonnet-5' and x['score']==cache[h]
  else:assert x['score']==0
  a[m][i]=x
with open('/mnt/data/ego510-sonnet.csv','w') as f:
 w=csv.writer(f);w.writerow('method n correct accuracy_pct median_TTFT_ms median_E2E_ms truncated'.split())
 for m in ['scratch','sft','rl','off','shuffled','rag2','rag4','rag8','rag16','context','pre']:
  d=a[m];assert d.keys()==refs.keys() and len(d)==510
  c=sum(x['score'] for x in d.values());v=[m,510,c,round(c/5.1,2),*[round(st.median(x[k] for x in d.values()),1) for k in ('ttft_ms','e2e_ms')],sum(not x['finished'] for x in d.values())]
  print(v);w.writerow(v)
by=collections.defaultdict(list)
for i in refs:by[video[i]].append(a['sft'][i]['score']-a['scratch'][i]['score'])
b=[(sum(x),len(x))for x in by.values()];rng=random.Random(443);d=[]
for _ in range(10000):
 x,y=zip(*rng.choices(b,k=len(b)));d.append(100*sum(x)/sum(y))
print('SFT vs scratch 95% paired video bootstrap',len(b),sorted(d)[250],sorted(d)[9749])
usage=list(map(json.loads,open('../../../judged/personal-sonnet-usage.jsonl')))
print('charges',len(usage),sum(x['cost'] for x in usage))
