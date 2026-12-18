import json,statistics as st,ast
from pathlib import Path
p=Path('results')
t=[r for r in map(json.loads,(p/'live.jsonl').read_text().splitlines()) if r['split']=='train']
def segment(lo,hi):
    rows=[r for r in t if lo<=r['step']<=hi]
    assert [r['step'] for r in rows]==list(range(lo,hi+1,256))
    chunks=(rows[-1]['queries']-rows[0]['queries'])//8
    sec=sum(r['cache_seconds']+r['train_seconds'] for r in rows[1:])
    enc=sum(r['cache_seconds'] for r in rows[1:])
    return dict(start=lo,end=hi,chunks=chunks,sec=sec,chunks_s=chunks/sec,encoding_fraction=enc/sec,peak=max(r['peak_GB'] for r in rows[1:]))
times={}
for log in ['graph','gate2']:
    for line in (p/(log+'.log')).read_text().splitlines():
        if line.startswith(('measure ','gate ')):
            _,key,values=line.split(' ',2)
            times.setdefault(key,[]).extend(ast.literal_eval(values))
print({k:st.median(v) for k,v in times.items()})
for low,high in [(32768,38400),(43264,44032),(43264,44288),(47360,48128),(47360,48384)]:
    if high<=t[-1]['step']:print(segment(low,high))
print('resume',[(r['step'],r['queries']) for r in t if r['step']>=46848])
