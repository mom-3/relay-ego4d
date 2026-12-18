import json,statistics as st,csv
from pathlib import Path
def load(path):return {r['id']:r for r in map(json.loads,open(path))}
main=load('../paired.jsonl')
base=load('paired.jsonl')
data={r['id']:r for r in json.load(open('eval.json'))['rows']}
assert set(main)==set(base)==set(data) and len(data)==574
arms=['pre','sft','rl','rag2','context']
out=[];details=[]
for arm in arms:
 records=main if arm in arms[:3] else base
 folder=Path('../timed_'+arm) if records is main else Path(arm)
 samples=[json.load(open(p)) for p in folder.glob('*.json')]
 timed=[r for r in samples if r['split']=='original']
 assert len(timed)==64
 metrics=['ttft_ms','decode_ms','e2e_ms','decode_tps','length','peak_GB','build_ms','cold_ttft_est_ms','cold_e2e_est_ms','cold_peak_GB','prompt_tokens']
 for r in samples:
  details.append(dict(arm=arm,id=r['id'],split=r['split'],**{k:r[k] for k in metrics},retrieve_ms=r.get('retrieve_ms','')))
 for group,rows in [('matched64',timed)]+([('all574',samples)] if len(samples)==574 else []):
  result=dict(arm=arm,group=group,n=len(rows),accuracy574=sum(r[arm] for r in records.values())/574,accuracy510=st.mean(r[arm] for r in records.values() if r['split']!='original'))
  for k in metrics:
   values=[r[k] for r in rows]
   for label,x in [('mean',st.mean(values)),('p50',st.median(values)),('p95',st.quantiles(values,n=100,method='inclusive')[94])]:result[k+'_'+label]=round(x,4)
  out.append(result);print(arm,group,result['accuracy574'],result['ttft_ms_mean'],result['e2e_ms_mean'])
 if arm=='rag2':
  for k in [1,2,4,8,16]:
   hits=[len(set(r['ranked'][:k])&set(data[r['id']]['gold_chunk_ids']))/len(data[r['id']]['gold_chunk_ids']) for r in samples]
   print(k,'any',st.mean(x>0 for x in hits),'all',st.mean(x==1 for x in hits),'recall',st.mean(hits),'multi_all',st.mean(x==1 for r,x in zip(samples,hits) if len(data[r['id']]['gold_chunk_ids'])==2))
for file,rows in [('summary.csv',out),('timings.csv',details),('accuracy.csv',[dict(id=i,split=data[i]['split'],**{arm:(main if arm in arms[:3] else base)[i][arm] for arm in arms}) for i in data])]:
 with open(file,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
