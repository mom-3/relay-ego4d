import json,csv,math,re,random,statistics as st
from pathlib import Path
from collections import defaultdict
def parse(text):
 s=text.strip().replace('**','').replace('\\boxed{','').replace('}','').strip('$ ')
 m=re.fullmatch(r'(?:answer\s*:?\s*)?\(?([A-E])\)?[\s.]*',s,re.I)
 return m[1].upper() if m else ''
def write_csv(path,rows):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read_results(data,truth,seen,folder):
 rows=[]
 for uid,video in data.items():
  for arm in ['rl', 'rag2', 'rag4', 'rag8', 'rag16', 'recent768']:
   folder=Path('../out') if arm in ('rl','rag2') else Path('out')
   recs=list(map(json.loads,(folder/f'{uid}_{arm}.jsonl').read_text().splitlines()))
   assert len(recs)==len(video['rows'])
   for i,(rec,question) in enumerate(zip(recs,video['rows'])):
    assert rec['decoding']['do_sample'] is True and rec['decoding']['temperature']==0.6
    assert rec['decoding']['max_new_tokens']==1024 and rec['decoding']['top_p']==0.95 and rec['decoding']['top_k']==20
    assert rec['finished'] or rec['length']==1024
    if arm=='rl':question['draw_seed']=rec['draw_seed']
    else:assert question['draw_seed']==rec['draw_seed']
    gold=truth[uid]['benchmark_dataset'][i]
    assert rec['id']==question['id']==i and rec['chunks']==question['chunks']
    assert rec['e2e_ms']>=rec['ttft_ms']>0 and 0<rec['length']<=1024
    assert math.isclose(rec['ttft_ms']+rec['decode_ms'],rec['e2e_ms'])
    if arm.startswith('rag'):
     ids=rec.get('top',[])
     assert len(set(ids))==min(question['chunks'],int(arm[3:])) and all(0<=k<question['chunks'] for k in ids)
    if arm=='recent768':
     end=8*question['chunks']
     assert rec.get('window_start',0)==max(0,end-768) and rec.get('window_end_exclusive',0)==end
     assert rec.get('frames',0)==min(768,8*question['chunks']) and rec['build_ms']==0
    pred=parse(rec['answer']) if rec['finished'] else ''
    rows.append(dict(video=uid,idx=i,arm=arm,decode_batch=rec.get('decode_batch',1),timing_mode='single' if 'decode_batch' not in rec else 'single_prefill_batched_decode',subset='seen' if seen[uid] else 'unseen',task=gold['task'],duration_s=video['duration'],chunks=rec['chunks'],prediction=pred,hit=int(pred==gold['correct_answer_label']),invalid=int(not pred),truncated=int(not rec['finished']),**{k:v for k,v in rec.items() if k.endswith(('_ms','_GB','_tps')) and k!='retrieve_ms'},retrieve_ms=rec.get('retrieve_ms',''),tokens=rec['length'],prompt_tokens=rec['prompt_tokens']))
 return rows
def summarize(rows):
 summary=[];comparisons=[]
 for grp in ['unseen','all','seen']:
  g=[x for x in rows if grp=='all' or x['subset']==grp]
  by=defaultdict(dict)
  for arm in ['rl', 'rag2', 'rag4', 'rag8', 'rag16', 'recent768']:
   a=[x for x in g if x['arm']==arm]
   for x in a:
    by[x['video']].setdefault(arm,[]).append(x['hit'])
   s=dict(subset=grp,arm=arm,videos=len(by),questions=len(a),correct=sum(x['hit'] for x in a),accuracy=st.mean(x['hit'] for x in a),invalid=sum(x['invalid'] for x in a),truncated=sum(x['truncated'] for x in a))
   for k in ['build_ms','ttft_ms','decode_ms','e2e_ms','cold_ttft_est_ms','cold_e2e_est_ms','decode_tps','tokens','peak_GB','cold_peak_GB']:
    values=[x[k] for x in a]
    for stat,value in [('mean',st.mean(values)),('p50',st.median(values)),('p95',st.quantiles(values,n=100,method='inclusive')[94]),('max',max(values))]:s[k+'_'+stat]=round(value,4)
   summary.append(s)
  for other in ['rag2','rag4','rag8','rag16','recent768']:
   vals=[(sum(d['rl'])-sum(d[other]),len(d['rl'])) for d in by.values()]
   rng=random.Random(443)
   def diff(v):return 100*sum(x for x,n in v)/sum(n for x,n in v)
   boots=sorted(diff(rng.choices(vals,k=len(vals))) for _ in range(10000))
   comparisons.append(dict(subset=grp,baseline=other,rl_minus_baseline_pp=diff(vals),ci_low=boots[250],ci_high=boots[9749]))
 return summary,comparisons
if __name__=='__main__':
 data=json.load(open('questions.json'));truth=json.load(open('../../dev.json'));seen=json.load(open('../../dev_exposure.json'))
 rows=read_results(data,truth,seen,Path('out'))
 assert len(rows)==7092 and sum(x['subset']=='unseen' for x in rows)==3066
 s,c=summarize(rows)
 for r in rows+s:
  if r['arm'] not in ['rl','rag2']:
   for k in r:
    if k.startswith(('e2e_ms','cold_e2e_est_ms','decode_ms','decode_tps','peak_GB','cold_peak_GB')):r[k]=''

 write_csv('metrics.csv',rows);write_csv('summary.csv',s);write_csv('comparison.csv',c)
 print(c)
