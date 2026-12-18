import csv,json,math,numpy as np
from pathlib import Path
a=np.load('scores.npz')
g=a['gold'].astype('float64')
p=a['chunk']
m=dict(zip(a['keys'],a['stats'].transpose(3,0,1,2)))
assert g.shape==(24,8,64,112,4) and np.isfinite(g).all() and (g>0).all()
np.testing.assert_allclose(g.mean((-2,-1)),p.diagonal(axis1=2,axis2=3),rtol=2e-6,atol=1e-8)
loss={'raw':-np.log(g).mean((-1,-2)),'heads':-np.log(g.mean(-1)).mean(-1),'tokens':-np.log(g.mean(-2)).mean(-1),'both':-np.log(g.mean((-1,-2)))}
assert np.all(loss['raw']>=loss['heads']-1e-7) and np.all(loss['tokens']>=loss['both']-1e-7)
ref=[json.loads(l) for l in open('../results/details.jsonl') if '"step": 1024' in l and '"split": "val"' in l]
assert len(ref)==24
for r in ref:
    i=r['bank']
    for key,metric in [('access',loss['raw']),('R1',m['both_R1']),('R5',m['both_R5']),('rec',m['rec']),('mass',g.mean((-1,-2)))]:
        np.testing.assert_allclose(metric[i].mean(-1),np.array(r['frames'])[:,r['keys'].index(key)],atol=2e-6,rtol=1e-6)
print('192 bank-frame groups verified')
hits=m['both_R1'].astype(bool)
gap=loss['raw']-loss['both']
rng=np.random.default_rng(372112)
idx=rng.integers(24,size=(10000,24))
def summary(name,mask):
    out={'slice':name,'n':int(mask.sum())}
    for k,v in loss.items():
        out[k+'_NLL']=v[mask].mean()
        out[k+'_R1']=m[k+'_R1'][mask].mean(dtype='float64')
        out[k+'_R5']=m[k+'_R5'][mask].mean(dtype='float64')
    out['mean_mass']=g.mean((-1,-2))[mask].mean()
    out['gap']=gap[mask].mean()
    return out
allq=np.ones_like(hits)
rows=[summary('all',allq),summary('correct',hits),summary('wrong',~hits)]
for i in range(8):rows.append(summary('frame_'+str(i+1),np.broadcast_to(np.arange(8)[None,:,None]==i,hits.shape)))
for i in range(24):rows.append(summary('video_'+str(i+1),np.broadcast_to(np.arange(24)[:,None,None]==i,hits.shape)))
with open('aggregation.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for r in rows[:3]: print(r)
for k,v in {**loss,'gap':gap}.items():
    print(k,'95% CI',np.quantile(v.mean((1,2))[idx].mean(-1),[.025,.975]))
print('per-frame',[(round(r['raw_NLL'],3),round(r['both_NLL'],3)) for r in rows[3:11]])
print('loss reduction',100*gap.mean()/loss['raw'].mean(),'spatial portion',100*(loss['raw']-loss['tokens']).mean()/gap.mean())
print('geometric mass',np.exp(-loss['raw'].mean()),np.exp(-loss['both'].mean()))
print('below uniform', (g<1/64).mean(),(g.mean((-1,-2))<1/64).mean())
