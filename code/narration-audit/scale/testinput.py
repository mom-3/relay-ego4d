from pathlib import Path
import torch,cv2,numpy as np,json,sys,os
from torch.utils.data import Dataset
from torch import nn
from transformers import AutoProcessor
from video_memory.phase4_video_inputs import resize_chunk,writer_slots,chunk_video_metadata
src=Path('train.py').read_text()
os.chdir('mock-split-test')
def model(m):
 return str(next((Path.home()/('.cache/huggingface/hub/models--Qwen--'+m+'/snapshots')).iterdir()))
exec(src[src.index('size=sys.argv'):src.index('loader=iter')].replace("'./Qwen3-VL-Embedding-2B'","model('Qwen3-VL-Embedding-2B')").replace("'./Qwen3-VL-2B-Thinking'","model('Qwen3-VL-2B-Thinking')"))
files={p.name.split('.')[0]:p.parent for p in (Path.home()/'data').glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
torch.set_num_threads(2)
for i in [0,next(i for i,r in enumerate(rows) if r[1]>0),max(range(len(rows)),key=lambda i:len(rows[i][2])),next(i for i,r in enumerate(rows) if len(r[2])==1)]:
 c=rows[i][0]
 for ext in ('.jpegs.bin','.bounds.npy'):
  f=Path('chunks')/(c+ext)
  if not f.exists():f.symlink_to(files[c]/f.name)
 mm,ids,mask,b,t,g,l=Clips()[i]
 assert len(g)==sum(l) and t.max()<ids.shape[1] and mask[b,t].all()
 print(i,rows[i][1],len(mm['input_ids']),ids.shape,len(g),flush=True)
