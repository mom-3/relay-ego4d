import json,datetime,statistics,csv
import numpy as np
from pathlib import Path
p=Path('results')
rows=[json.loads(l) for l in open(p/'metrics.jsonl')]
values=[json.loads(l) for l in open(p/'details.jsonl')]
val=[r for r in rows if r['split']=='val']
assert rows[-1]['split']=='complete' and len(val)==9
online=[r for r in rows if r['split']=='train_online']
end=next(r for r in rows if r['split']=='train_final')
keys=values[0]['keys']
def matrix(row):
    sub=[v for v in values if v['step']==row['step'] and v['split']==row['split']]
    assert len(sub)==len(set(v['bank'] for v in sub))==row['queries']//512
    mat=np.stack([v['frames'] for v in sub])
    assert mat.shape==(len(sub),8,len(keys))
    np.testing.assert_allclose(mat.mean((0,1)),[row[k] for k in keys],atol=2e-6,rtol=2e-6)
    return mat
for row in val+[end]:matrix(row)
best=min(val[1:],key=lambda x:x['rec']+.1*x['access'])
print('best step',best['step'])
with open(p/'curve.csv','w') as f:
    w=csv.writer(f);w.writerow(['split','step','queries']+keys)
    for row in val+[end]:w.writerow([row[k] for k in ['split','step','queries']+keys])
rng=np.random.default_rng(372112)
idx=rng.integers(24,size=(10000,24))
stats={}
for name,row in [('initial',val[0]),('selected',best),('final',val[-1])]:
    array=matrix(row)
    avg=array.mean(1)
    bounds=np.quantile(avg[idx].mean(1),[.025,.975],axis=0)
    stats[name]={k:dict(mean=a,lo=l,hi=h) for k,a,l,h in zip(keys,avg.mean(0),*bounds)}
    print(name,'R1',stats[name]['R1'],'frame R1',array.mean(0)[:,2].round(4),'by video R1',np.sort(avg[:,2]).round(4))
    with open(p/(name+'_per_video.csv'),'w') as f:
        w=csv.writer(f);w.writerow(['bank']+keys)
        for i,line in enumerate(avg):w.writerow([i]+line.tolist())
    with open(p/(name+'_per_frame.csv'),'w') as f:
        w=csv.writer(f);w.writerow(['frame']+keys)
        for i,line in enumerate(array.mean(0)):w.writerow([i]+line.tolist())
lines=(p/'train.log').read_text().splitlines()
a=float(next(l for l in lines if l.startswith('cache_start ')).split()[-1])
b=float(next(l for l in lines if l.startswith('cache 152 ')).split()[-1])
phases={'cache':[(a,b)],'train':[(r['at']-r['seconds'],r['at']) for r in online]}
for phase,times in phases.items():
    samples=[]
    for line in (p/'gpu.csv').read_text().splitlines()[1:]:
        stamp,*v=line.split(', ')
        t=datetime.datetime.strptime(stamp,'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc).timestamp()
        if any(s<t<e for s,e in times):samples.append([float(x.split()[0]) for x in v])
    dur=sum(e-s for s,e in times)
    stats[phase]=dict(seconds=dur,chunks_per_second=(152 if phase=='cache' else 1024)*64/dur,samples=len(samples),avg_gpu_percent=np.mean(samples,axis=0)[0],avg_watts=np.mean(samples,axis=0)[3])
    print(phase,stats[phase])
print('elapsed',rows[-1]['at']-a)
json.dump(stats,open(p/'summary.json','w'),indent=2)
