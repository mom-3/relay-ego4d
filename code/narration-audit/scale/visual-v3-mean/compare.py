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
    w=csv.writer(f);w.writerow(['metric','vision_end','mean_qk','delta','low','high','improved_videos'])
    for k in ['R1','R5','mass','sparse_R1','sparse_mass','access','rec','frame_R1']:
        delta=(b[k]-a[k]).mean(1)
        row=[k,a[k].mean(),b[k].mean(),delta.mean(),*np.quantile(delta[ix].mean(1),[.025,.975]),int(((delta if k not in ['access','rec'] else -delta)>0).sum())]
        w.writerow(row);print(*row)
print('matched-frame mass / gold mass',b['self_mass'].mean()/b['sparse_mass'].mean())
print('frame R1',b['frame_R1'].mean(),'retrieval by query frame',b['R1'].mean(0))
with open(p/'by_query.csv','w') as f:
    w=csv.writer(f);w.writerow(['frame','previous_R1','mean_R1','mean_R5','exact_frame_R1','top16_self_mass','top16_chunk_mass'])
    for i in range(8):
        w.writerow([i+1,a['R1'][:,i].mean(),*[b[k][:,i].mean() for k in ['R1','R5','frame_R1','self_mass','sparse_mass']]])
previous=[r for r in read(old/'metrics.jsonl') if r['split']=='val']
with open(p/'previous.csv','w') as f:
    w=csv.writer(f);w.writerow(['step','R1','R5','access','mass','sparse_R1'])
    for r in previous:w.writerow([r[k] for k in ['step','R1','R5','access','mass','sparse_R1']])
variants={'V3 mean QK':p,'V3 single':old,'V3 Q112':Path('../visual-v3-q112/results'),'Slots':Path('../visual-step2/results')}
with open(p/'comparison.csv','w') as f,open(p/'effects.csv','w') as h:
    w=csv.writer(f)
    z=csv.writer(h)
    cols=['step','R1','R5','access','mass','sparse_R1','sparse_mass','rec']
    w.writerow(['run']+cols)
    z.writerow(['mean_QK_vs','delta_R1','lo','hi','videos_improved'])
    for name,folder in variants.items():
        assert (folder.parent/'manifest.json').read_bytes()==Path('manifest.json').read_bytes()
        for r in read(folder/'metrics.jsonl'):
            if r['split']=='val':w.writerow([name]+[r[k] for k in cols])
        if folder!=p:
            d=(b['R1']-arrays(folder)['R1']).mean(1)
            row=[name,d.mean(),*np.quantile(d[ix].mean(1),[.025,.975]),int((d>0).sum())]
            z.writerow(row);print(*row)
with open(p/'read_mass.csv','w') as f:
    w=csv.writer(f);w.writerow(['variant','self','other_7','gold','self_share','exact_frame_R1'])
    for name,folder in list(variants.items())[:3]:
        x=arrays(folder)
        own=x['self_mass'].mean()
        gold=x['sparse_mass'].mean()
        row=[name,own,gold-own,gold,own/gold,x['frame_R1'].mean()]
        print(*row);w.writerow(row)
    diff=((b['sparse_mass']-b['self_mass'])-(a['sparse_mass']-a['self_mass'])).mean(1)
    print('other 7 delta',diff.mean(),np.quantile(diff[ix].mean(1),[.025,.975]))
