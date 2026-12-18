import datetime as dt,json,statistics as st
from pathlib import Path
p=Path('results')
rows=[json.loads(l) for l in (p/'fit.log').read_text().splitlines() if l.startswith('{')]
frames=rows[-8:]
assert [r['step'] for r in frames]==['frame'+str(i) for i in range(8)]
print({k:st.mean(r[k] for r in frames) for k in frames[0] if k!='step'})
times=[float(l.split()[1]) for l in (p/'overlap.log').read_text().splitlines() if l.startswith(('start_pipeline','end_pipeline'))]
a,b=times
val=[]
for l in (p/'gpu.csv').read_text().splitlines()[1:]:
    stamp,gpu,mem,used,power,clock=l.split(', ')
    if a<dt.datetime.strptime(stamp,'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=dt.timezone.utc).timestamp()<b:
        val.append([float(z.split()[0]) for z in (gpu,mem,used,power,clock)])
print('samples, chunks/s, gpu%,mem%,MiB,W,MHz',len(val),12*64/(b-a),*map(st.mean,zip(*val)))
