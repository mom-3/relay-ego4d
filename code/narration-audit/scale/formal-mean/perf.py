import json,statistics,datetime
from pathlib import Path
rows=[json.loads(l) for l in Path('results/live.jsonl').read_text().splitlines()]
t=[r for r in rows if r['split']=='train']
for k,arr in [('before',[r for r in t if 32768<r['step']<=38400]),('after',[r for r in t if r['step']>38912])]:
    if not arr:continue
    base=t[t.index(arr[0])-1]
    chunks=(arr[-1]['queries']-base['queries'])/8
    enc=sum(x['cache_seconds'] for x in arr)
    dt=enc+sum(x['train_seconds'] for x in arr)
    print(k,len(arr),arr[-1]['step'],chunks,'chunks/s',chunks/dt,'encode',chunks/enc,'ETA hours',(5483176-arr[-1]['queries'])/8*dt/chunks/3600)
