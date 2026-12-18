import numpy as np,csv
s=np.load('video.npz')
out=[]
for i,r in enumerate(s['scale']):
 x=s['arr'][:,:,i].astype(float)
 row=dict(mult=float(r),beta=float(s['beta'])*r,**dict(zip(s['keys'],x.mean((0,1,2)))))
 out.append(row)
 print(' '.join(f'{k}={v:.5f}' for k,v in row.items()))
ref=out[1]
for name,v in [('access',3.13537195),('agg',2.80443322),('R1',5242/12288),('mass',.07922492),('sparse_gold',.096316777)]:
 assert abs(ref[name]-v)<2e-6,(name,ref[name],v)
assert np.isfinite(s['arr']).all()
with open('video_scale.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(ref));w.writeheader();w.writerows(out)
