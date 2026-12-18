from pathlib import Path
import json,math,re,sys
d=json.load(open('dev.json'))
e=json.load(open('dev_exposure.json'))
assert len(d)==50 and sum(len(v['benchmark_dataset']) for v in d.values())==1182
for name,ids in [('unseen',[i for i in d if not e[i]]),('remaining',[i for i in d if i!='6fd90f8d-7a4d-425d-a812-3268db0b0342'])]:
 Path(name+'.txt').write_text(''.join(i+'\n' for i in ids))
def plan(uid):
 v=d[uid]
 n=math.ceil(v['video_metadata']['duration_in_seconds']/6)
 rows=[]
 for j,x in enumerate(v['benchmark_dataset']):
  assert x['video_uid']==uid and x['correct_answer_label'] in list('ABCDE')
  if x['task'].endswith('_image'):continue
  num=n
  if x['task']=='reasoning/predictive':
   h,m,s=map(int,x['relevant_timestamps'].split(':'))
   num=(h*3600+m*60+s)//6
   if num==0:continue
   assert 0<num<=n
  options=x['mcq_test']
  assert 'navigation_images/' not in options
  question=x['question'].strip()+'\n'+options.strip()+'\nAnswer with only the letter of the correct option (A, B, C, D, or E).'
  rows.append(dict(id=j,question=question,query=x['question'].strip(),task=x['task'],chunks=num))
 return dict(uid=uid,duration=v['video_metadata']['duration_in_seconds'],rows=rows)
if __name__=='__main__':
 for uid in d:plan(uid)
 v=plan('6fd90f8d-7a4d-425d-a812-3268db0b0342')
 json.dump(v,open('hour_input.json','w'))
 print('demo',len(v['rows']),'all',sum(len(plan(i)['rows']) for i in d),'unseen',sum(len(plan(i)['rows']) for i in d if not e[i]))
