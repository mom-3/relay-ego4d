import json,statistics as s,collections
a=list(map(json.loads,open('main/early-rl.jsonl')))
assert len(a)==len(set(x['id'] for x in a))==574
for k in ['all','held','original','same_bank','new_bank']:
 r=[x for x in a if k=='all' or k=='held' and x['split']!='original' or k==x['split']]
 print(k,len(r),sum(x['score'] for x in r),round(100*s.mean(x['score'] for x in r),1),sum(not x['finished'] for x in r),sum(x['em'] for x in r),*[round(s.median(x[t] for x in r),1) for t in ['ttft_ms','e2e_ms','cold_ttft_est_ms']])
print(collections.Counter(x['judge'] for x in a))
