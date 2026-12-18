from lookup import run
import tensorstore as ts,numpy as np,json,torch
db=ts.KvStore.open({'driver':'ocdbt','base':f'gs://YOUR_BUCKET/{run}/qwen3_mem_embed/10000/default/'}).result()
def weight(i,c):
 key=f'weights.main_model.layers.{i}.mem_{c}_norm/'
 w=ts.open({'driver':'zarr'},kvstore=db/key,read=True,write=False).result()
 return np.asarray(w.read().result(),dtype='float32')
def metrics(q,k):
 return dict(beta=float(32*(q*k).mean()),q_rms=float(np.sqrt((q*q).mean())),k_rms=float(np.sqrt((k*k).mean())))
out={str(i):metrics(weight(i,'q'),weight(i,'k')) for i in [34,35]}
m=torch.load('../best.pt',map_location='cpu',weights_only=True)['model']
out['video']=metrics(m['mem.mem_q_norm'].numpy(),m['mem.mem_k_norm'].numpy())
print(out)
json.dump(out,open('beta.json','w'))
