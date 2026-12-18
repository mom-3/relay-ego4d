from pathlib import Path
import numpy as np,csv,json
p=Path('results')
old=Path('../visual-v3-step2/results')
def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]
def arrays(folder):
    records=read(folder/'details.jsonl')
    data=sorted([r for r in records if r['step']==1024 and r['split']=='val'],key=lambda r:r['bank'])
    assert [r['bank'] for r in data]==list(range(24))
    return dict(zip(data[0]['keys'],np.array([r['frames'] for r in data]).transpose(2,0,1)))
a,b=arrays(old),arrays(p)
assert Path('manifest.json').read_bytes()==(old.parent/'manifest.json').read_bytes()
for g in ['read_pos','top1_pos']:
    mat=np.stack([b[f'{g}_{i}'].mean(0) for i in range(1,9)],1)
    np.testing.assert_allclose(mat.sum(1),1,atol=1e-5)
    with open(p/(g+'.csv'),'w') as f:
        w=csv.writer(f);w.writerow(['query_frame']+list(range(1,9)))
        for i,row in enumerate(mat):w.writerow([i+1,*row])
    print(g,mat.mean(0).round(4))
rng=np.random.default_rng(372112)
ix=rng.integers(24,size=(10000,24))
with open(p/'paired.csv','w') as f:
    w=csv.writer(f);w.writerow(['metric','v3_single','v3_q112','delta','low','high','improved_videos'])
    for k in ['R1','R5','mass','sparse_R1','sparse_mass','access','rec','frame_R1']:
        delta=(b[k]-a[k]).mean(1)
        row=[k,a[k].mean(),b[k].mean(),delta.mean(),*np.quantile(delta[ix].mean(1),[.025,.975]),int(((delta if k not in ['access','rec'] else -delta)>0).sum())]
        w.writerow(row);print(*row)
print('matched-frame mass / gold mass',b['self_mass'].mean()/b['sparse_mass'].mean())
print('frame R1',b['frame_R1'].mean(),'retrieval by query frame',b['R1'].mean(0))
with open(p/'by_query.csv','w') as f:
    w=csv.writer(f);w.writerow(['frame','previous_R1','Q112_R1','Q112_R5','exact_frame_R1','top16_self_mass','top16_chunk_mass'])
    for i in range(8):
        w.writerow([i+1,a['R1'][:,i].mean(),*[b[k][:,i].mean() for k in ['R1','R5','frame_R1','self_mass','sparse_mass']]])
previous=[r for r in read(old/'metrics.jsonl') if r['split']=='val']
with open(p/'previous.csv','w') as f:
    w=csv.writer(f);w.writerow(['step','R1','R5','access','mass','sparse_R1'])
    for r in previous:w.writerow([r[k] for k in ['step','R1','R5','access','mass','sparse_R1']])
slot=Path('../visual-step2/results')
assert (slot.parent/'manifest.json').read_bytes()==Path('manifest.json').read_bytes()
c=arrays(slot)
with open(p/'aggregation.csv','w') as f:
    w=csv.writer(f);w.writerow(['positions','R1','lo','hi'])
    for n in [1,2,4,8,16,28,56,112]:
        key={1:'token_R1',112:'R1'}.get(n,f'group_{n}_R1')
        r=b[key].mean(1)
        w.writerow([n,r.mean(),*np.quantile(r[ix].mean(1),[.025,.975])])
with open(p/'effects.csv','w') as f:
    w=csv.writer(f);w.writerow(['comparison','delta_R1','lo','hi','videos_improved'])
    for name,base in [('vs_single',a['R1']),('vs_token',b['token_R1']),('vs_slots',c['R1'])]:
        d=(b['R1']-base).mean(1)
        row=[name,d.mean(),*np.quantile(d[ix].mean(1),[.025,.975]),int((d>0).sum())]
        w.writerow(row);print(*row)
with open(p/'three_runs.csv','w') as f:
    w=csv.writer(f)
    cols=['step','R1','R5','access','mass','sparse_R1','sparse_mass','rec']
    w.writerow(['run']+cols)
    for name,folder in [('Slots',slot),('V3 single',old),('V3 Q112',p)]:
        for r in read(folder/'metrics.jsonl'):
            if r['split']=='val':w.writerow([name]+[r[k] for k in cols])
