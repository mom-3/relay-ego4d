from pathlib import Path
import json,math,collections,numpy as np
from tokenizers import Tokenizer
rt=Tokenizer.from_file(str(next(Path.home().glob('.cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Thinking/snapshots/*/tokenizer.json'))))
paths={p.name.split('.')[0]:p for p in (Path.home()/'data').glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
u=[];prefix=rt.encode('The camera wearer',add_special_tokens=False).ids;print(prefix)
tot=pre=0
for line in open('val.jsonl'):
 r=json.loads(line);n=min(64,len(np.load(paths[r['clip']])));j=r['chunk']-min(r['chunk']//64*64,max(0,len(np.load(paths[r['clip']]))-64))
 z=rt.encode(r['text'],add_special_tokens=False).ids
 tot+=len(z);pre+=(len(prefix)+1)*(z[:len(prefix)]==prefix)
 u.extend([math.log(n-1-(0<j<n-1))]*len(z))
print(len(u),np.mean(u),math.exp(np.mean(u)),pre/tot,math.exp(np.mean(u)-3.40373757))
