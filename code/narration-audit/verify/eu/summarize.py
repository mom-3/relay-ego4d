import json,csv,statistics,sys
from collections import Counter
from pathlib import Path
a=json.load(open('manifest.json' if Path('manifest.json').exists() else '../manifest.json'))
v=[json.loads(l) for l in open('verdicts.jsonl') if l.strip()]
results={r['id']:r for r in v}
assert len(v)==len(results)
fields=['grounded','specific','accurate']
data=[]
for r in a:
 if r['id'] not in results:continue
 s=results[r['id']]
 assert all(type(s[k])==bool for k in fields)
 data.append(dict(**r,**{k:s[k] for k in fields},accepted=all(s[k] for k in fields)))
with open('pilot-verdicts.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
with open('accepted.jsonl','w') as f:
 for r in data:
  if r['kind']=='original' and r['accepted']:print(json.dumps(r),file=f)
for kind in ['original','different_parent','same_clip']:
 group=[r for r in data if r['kind']==kind]
 print(kind,len(group),{k:sum(r[k] for r in group) for k in fields+['accepted']})
 p={r['source_index']:r['accepted'] for r in data if r['kind']=='original'}
 if kind!='original':print('original vs control',Counter((p.get(r['source_index']),r['accepted']) for r in group))
print('tokens',[(k,round(statistics.mean(r['usage'][k] for r in v),1)) for k in ['prompt_tokens','completion_tokens']])
print('combos',Counter(tuple(r[k] for k in fields) for r in data))
if '--final' in sys.argv:assert len(data)==1200 and Counter(r['kind'] for r in data)=={'original':1000,'different_parent':100,'same_clip':100}
