from pathlib import Path
import json,statistics as st,datetime as dt
a=[json.loads(l) for l in open('perf-metrics.jsonl')]
saved={int(x[1]):float(x[2]) for x in map(str.split,open('perf-saves.log')) if x[0]=='saved'}
d=[r for r in a if r['split']=='train']
elapsed={r['step']:saved[r['step']]-r['time'] for r in d if r['step'] in saved}
before=st.median([elapsed[i] for i in range(300,1500,100)])
after=elapsed[1500]
print(elapsed)
print('before',before,'after',after,'speedup',before/after,'reduced',1-after/before)
print('estimated minutes saved across 15-17 events',[(before-after)*n/60 for n in (15,17)])
cost=689413-sum(r['chunks'] for r in d)
valid=[r for r in a if r['split']=='val']
print('val',[(r['step'],r['seconds'],r['prompt_R1'],r['top16_mass'],r['access']) for r in valid])
compute=cost*sum(r['seconds'] for r in d)/sum(r['chunks'] for r in d)
eta=compute+st.mean(r['seconds'] for r in valid)*(8-len(valid))+14*after+2*before+14
print('remaining hours',eta/3600,'ETA',dt.datetime.fromtimestamp(a[-1]['time']+eta,dt.timezone.utc))
