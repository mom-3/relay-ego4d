from pathlib import Path
import json,sys,os
root=Path(__file__).resolve().parent
os.chdir(root.parent.parent/'judged')
sys.path.insert(0,os.getcwd())
import broker
inputs=json.load(open(root/'eval.json'))['rows']
def get(arm,i):return json.loads((root/arm/(str(i)+'.json')).read_text())
def score(x):
 assert all(a not in x[k] for a in ('<think>','</think>','<|') for k in ('question','reference','answer'))
 return broker.verdict(x['question'],x['reference'],x['answer'])
arms=['rag2','context']
pairs=[]
for row in inputs:
 i=row['id']
 items=[get(arm,i) for arm in arms]
 assert all(x['id']==i and x['reference']==row['reference'] and x['question']==items[0]['question'] for x in items)
 pairs.append((row,items))
with (root/'paired.tmp').open('w') as f:
 for row,items in pairs:
  unique={x['answer']:x for x in items}
  by_answer=dict(zip(unique,broker.workers.map(score,unique.values())))
  results=[by_answer[x['answer']] for x in items]
  record=dict(id=row['id'],loc=row['loc'],split=row['split'],models=[x['model'] for x in results],em=[x['em'] for x in items])
  record.update({arm:r['score'] for arm,r in zip(arms,results)})
  print(json.dumps(record),file=f,flush=True)
(root/'paired.tmp').replace(root/'paired.jsonl')
