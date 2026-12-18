import json,statistics as st
from pathlib import Path
rows=[json.loads(l) for l in Path('results/live.jsonl').read_text().splitlines()]
t=[r for r in rows if r['split']=='train']
def selected(lo,hi):
    return [r for r in t if lo<r['step']<=hi]
out={}
for k,arr in [('original',selected(32768,38400)),('cached',selected(38912,39680)),('rope',selected(41216,41984)),('rms',selected(43008,45056))]:
    if not arr:continue
    base=t[t.index(arr[0])-1]
    chunks=(arr[-1]['queries']-base['queries'])/8
    enc=sum(x['cache_seconds'] for x in arr)
    dt=enc+sum(x['train_seconds'] for x in arr)
    out[k]=dict(start=base['step'],end=arr[-1]['step'],chunks=chunks,chunks_s=chunks/dt,encode_s=chunks/enc,seconds=dt,eta=(5483176-arr[-1]['queries'])/8*dt/chunks/3600)
    print(k,out[k])
print('continuous',len(t),all(b['step']-a['step']==256 for a,b in zip(t[1:],t[2:])))
Path('results/perf.json').write_text(json.dumps(out,indent=2))
