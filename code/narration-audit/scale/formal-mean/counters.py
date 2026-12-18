from statistics import mean
from pathlib import Path
import json
r=[json.loads(l) for l in open('results/live.jsonl')]
end=r[-1]['at']
for begin,stop in [(1797213188,1797213235),(1797213240,end)]:
 rows=[]
 for l in open('results/dmon_live.log'):
    p=l.split()
    if begin<=int(p[0])<stop:rows.append(list(map(float,p[3:8])))
 print(begin,stop,len(rows),[round(mean(c)*100,2) for c in zip(*rows)])
