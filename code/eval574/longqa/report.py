from prepare_hour import d,e,plan
import json,re,statistics as st,csv
uid='6fd90f8d-7a4d-425d-a812-3268db0b0342'
indices={x['id'] for x in plan(uid)['rows']}
assert e[uid] and len(indices)==38
def letter(s):
 s=s.strip().replace('**','').replace('\\boxed{','').replace('}','')
 m=re.fullmatch(r'(?:answer\s*:?\s*)?\(?([A-E])\)?[\s.]*',s,re.I)
 return m[1].upper() if m else ''
with open('pilot.csv','w') as f:
 out=csv.writer(f)
 out.writerow(['model','idx','task','prediction','correct','ttft_ms','e2e_ms','peak_GB','build_ms','tokens'])
 for arm in ['rl','rag2']:
  rows=list(map(json.loads,open('hour_'+arm+'.jsonl')))
  assert len(rows)==38 and {r['id'] for r in rows}==indices
  hit=invalid=0
  for r in rows:
   x=d[uid]['benchmark_dataset'][r['id']]
   pred=letter(r['answer'])
   invalid+=int(not pred)
   ok=int(pred==x['correct_answer_label']);hit+=ok
   out.writerow([arm,r['id'],x['task'],pred,ok,r['ttft_ms'],r['e2e_ms'],r['cold_peak_GB'],r['build_ms'],r['length']])
  print(arm,'hits',hit,'of',len(rows),'invalid',invalid,'max GB',max(r['cold_peak_GB'] for r in rows),'mean ttft ms',st.mean(r['ttft_ms'] for r in rows),'mean e2e ms',st.mean(r['e2e_ms'] for r in rows))
