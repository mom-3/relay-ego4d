from pathlib import Path
import json,math,re
d=json.load(open('../dev.json'));seen=json.load(open('../dev_exposure.json'))
order=sorted(d,key=lambda uid:(bool(seen[uid]),-sum(q['task'].endswith('_image') for q in d[uid]['benchmark_dataset']),uid))
data={}
for uid in order:
 v=d[uid];dur=v['video_metadata']['duration_in_seconds']
 rows=[]
 for j,x in enumerate(v['benchmark_dataset']):
  assert x['video_uid']==uid and x['correct_answer_label'] in list('ABCDE')
  images=[]
  if x['task'].endswith('_image'):
   images=[z.strip()[3:].strip() for z in x['mcq_test'].strip().splitlines()]
   assert len(images)==5 and all((Path('../')/s).is_file() for s in images)
  n=math.ceil(dur/6)
  if x['task']=='reasoning/predictive':
   h,m,s=map(int,x['relevant_timestamps'].split(':'))
   limit=h*3600+m*60+s
   assert limit%6==0 and limit<=dur,(uid,limit)
   n=limit//6
  q=x['question'].strip()
  rows.append(dict(id=j,query=q,question=q if images else q+'\n'+x['mcq_test'].strip(),images=images,chunks=n))
 data[uid]=dict(duration=dur,rows=rows)
assert len(data)==50 and sum(len(r['rows']) for r in data.values())==1182
json.dump(data,open('questions.json','w'))
print('videos',len(data),'unseen',sum(not seen[i] for i in data),'images',sum(bool(q['images']) for v in data.values() for q in v['rows']))
