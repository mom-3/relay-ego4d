import json,re,random
from pathlib import Path
p=json.load(open('manifest.json' if Path('manifest.json').exists() else '../manifest.json'))
random.Random(11).shuffle(p)
data={}
for mode in ['cpuplace','gpuplace']:
 rows=[json.loads(x) for x in open(mode+'/verdicts.jsonl')]
 assert {r['id'] for r in rows}=={r['id'] for r in p[:120]} and len(rows)==120
 test={x['id'] for x in p[24:120]}
 assert {r['id'] for r in rows[24:]}==test
 d=float(re.search(r'completed 96 ([.\d]+)',open(mode+'.log').read())[1])
 print(mode,'s',round(d,3),'pairs/s',round(96/d,3),'GPU $/1000',round(2.301*d/3600*1000/96,4))
 data[mode]={r['id']:tuple(r[k] for k in ('grounded','specific','accurate')) for r in rows if r['id'] in test}
a,b=data.values()
print('matched all flags',sum(a[i]==b[i] for i in a),'matched acceptance',sum(all(a[i])==all(b[i]) for i in a),'of',len(a))
