import numpy as np
from pathlib import Path
p=next((Path.home()/'data/ego4d_wave1_sft_chunks_jpeg').glob('08190fff*.idx.npy'))
idx=np.load(p)[:64]
b=np.load(str(p).replace('idx.npy','bounds.npy'))[:64]
print(b[:2],b[-1],np.diff(b[:,0]).min())
with open(str(p).replace('idx.npy','jpegs.bin'),'rb') as f,open('bank.bin','wb') as out:
 for o,n in idx.reshape(-1,2):
  f.seek(o);out.write(f.read(n))
np.savez('bank.npz',length=idx[:,:,1],bounds=b)
