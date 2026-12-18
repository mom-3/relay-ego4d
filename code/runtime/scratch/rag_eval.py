from sampling import CAP,CONFIG,stream,draw
import torch.nn.functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed,Qwen3VLVisionAttention,apply_rotary_pos_emb_vision
def patch():
    def _fast_pe(self, hidden_states):
        w = self.proj.weight.view(self.proj.out_channels, -1)
        return F.linear(hidden_states.to(w.dtype), w, self.proj.bias)

    def _fast_va(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        n_seg = cu_seqlens.numel() - 1
        seg_len = seq_length // n_seg
        q = q.view(n_seg, seg_len, self.num_heads, -1).transpose(1, 2)
        k = k.view(n_seg, seg_len, self.num_heads, -1).transpose(1, 2)
        v = v.view(n_seg, seg_len, self.num_heads, -1).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        return self.proj(out.transpose(1, 2).reshape(seq_length, -1))

    Qwen3VLVisionPatchEmbed.forward = _fast_pe
    Qwen3VLVisionAttention.forward = _fast_va
patch()
import json,sys,os,torch,numpy as np,cv2
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from transformers import AutoModel,AutoProcessor,Qwen3VLForConditionalGeneration
from bench import now,reset,peak,metrics,save
from objective import correct
cv2.setNumThreads(0)
torch.set_num_threads(1)
torch.manual_seed(1234)
torch.set_grad_enabled(False)
BF=torch.bfloat16
arm=sys.argv[1];K=2
dest=Path(arm);dest.mkdir(exist_ok=True)
data=json.load(open('eval.json'))
pool=ThreadPoolExecutor(9)
@lru_cache(maxsize=3)
def packet(n):
 blob=(Path('banks')/str(n)).read_bytes()
 offset=0;chunks=[]
 for _ in range(min(512,data['total']-n*512)):
  sizes=np.frombuffer(blob,'<i4',8,offset);offset+=32
  chunk=[]
  for size in sizes.tolist():
   chunk.append(np.frombuffer(blob,np.uint8,size,offset));offset+=size
  chunks.append(chunk)
 assert offset==len(blob)
 return chunks
def frames(loc):
 a,n=loc
 views=[v for i in range(a,a+n) for v in packet(i//512)[i%512]]
 rgb=np.empty((len(views),256,448,3),np.uint8)
 def work(i):rgb[i]=cv2.imdecode(views[i],1)[:,:,::-1]
 list(pool.map(work,range(len(views))))
 return rgb
rid='./Qwen3-VL-2B-Thinking'
proc=AutoProcessor.from_pretrained(rid)
tok=proc.tokenizer
stop={tok.convert_tokens_to_ids(t) for t in ['<|im_end|>','<|endoftext|>']}
reader=Qwen3VLForConditionalGeneration.from_pretrained(rid,dtype=BF,attn_implementation='sdpa').cuda().eval()
if arm=='rag2':
 wid='./Qwen3-VL-Embedding-2B'
 ep=AutoProcessor.from_pretrained(wid,padding_side='right')
 emb=AutoModel.from_pretrained(wid,dtype=BF,attn_implementation='sdpa').cuda().eval()
def prompt(p,content,instruction=None):
 messages=[dict(role='user',content=content)]
 if instruction:messages.insert(0,dict(role='system',content=[dict(type='text',text=instruction)]))
 return p.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
def video_batch(processor,prompts,videos,indices,total):
 info=[dict(fps=8/6,total_num_frames=total,frames_indices=ids) for ids in indices]
 batch=processor(text=prompts,videos=videos,video_metadata=info,do_sample_frames=False,do_resize=False,padding=True,return_tensors='pt')
 assert batch['video_grid_thw'].tolist()==[[len(v)//2,16,28] for v in videos]
 batch.pop('video_metadata',None)
 return batch.to('cuda')
def embed(batch):
 h=emb(**batch,use_cache=False).last_hidden_state
 return torch.nn.functional.normalize(h[:,-1].float(),dim=-1)
def build_index(rgb):
 p=prompt(ep,[dict(type='video')],"Represent the user's input.")
 vec=[]
 for start in range(0,len(rgb),8*12):
  clips=list(rgb[start:start+96].reshape(-1,8,256,448,3))
  b=video_batch(ep,[p]*len(clips),clips,[list(range(8)) for x in clips],8)
  assert b['attention_mask'].all()
  vec.append(embed(b))
 return torch.cat(vec)
def request(row,rgb,bank,build,mem,limit=CAP):
 gen=stream(str(globals().get('uid','ego'))+'/'+str(row['id']))
 reset();start=now()
 q=row['question'];extra={}
 if arm=='rag2':
  t=prompt(ep,[dict(type='text',text=q)],'Retrieve video clips that answer the question.')
  z=embed(ep(text=[t],return_tensors='pt').to('cuda'))
  ranked=(bank@z[0]).argsort(descending=True).tolist()
  extra['retrieve_ms']=(now()-start)*1000
  extra['ranked']=ranked
  ids=[8*k+i for k in sorted(ranked[:K]) for i in range(8)]
  selected=rgb[ids]
 else:
  selected=rgb;ids=list(range(len(rgb)))
 t=prompt(proc,[dict(type='video'),dict(type='text',text=q)])
 batch=video_batch(proc,[t],[selected],[ids],len(rgb))
 n=batch['input_ids'].size(1)
 assert n+limit<=reader.config.text_config.max_position_embeddings
 assert batch['attention_mask'].all()
 batch.pop('attention_mask')
 cache=None;seq=[]
 for j in range(limit):
  out=reader.model(**batch,use_cache=True,cache=cache)
  cache=out.cache
  x=draw(reader.lm_head(out.last_hidden_state[:,-1]).float(),gen)
  v=x.item()
  if not j:first=now()
  seq.append(v)
  del out
  if v in stop:break
  batch={'input_ids':x}
 end=now()
 valid=seq[-1] in stop
 text=tok.decode(seq[:-1] if valid else seq,skip_special_tokens=False)
 answer=text.partition('</think>')[2].strip() if valid and text.count('</think>')==1 else ''
 if '<think>' in answer or '<|' in answer:answer=''
 return dict(**metrics(build,mem,start,first,end,len(seq),n),**extra,answer=answer,finished=valid,decoding=CONFIG,draw_seed=gen.initial_seed(),em=correct(text,row['reference']) if valid else 0)
rows=[x for x in data['rows'] if os.environ.get('SUBSET','all')=='all' or (x['split']=='original')==(os.environ['SUBSET']=='matched')]
rows.sort(key=lambda x:x['loc'])
for row in rows:row['question']=tok.decode(row['p'][3:row['p'].index(tok.convert_tokens_to_ids('<|im_end|>'))],skip_special_tokens=False).strip()
warm=frames((0,2))
for _ in range(2):request(rows[0],warm,build_index(warm) if arm=='rag2' else None,0,0,4)
alt=json.load(open('alt.json'));previous=None
for row in rows:
 loc=row['loc']
 for mode in ['context'] if arm=='context' else ['rag2','rag4','rag8','rag16']+(['ragplus64','ragplus256','ragplus512'] if row['split']=='original' else []):
  dest=Path(mode);dest.mkdir(exist_ok=True)
  if (dest/(str(row['id'])+'.json')).exists():continue
  if arm=='context':
   if previous!=loc:previous=loc;rgb=frames(loc)
   save(dest,row,**request(row,rgb,None,0,0));continue
  if previous!=loc:
   previous=loc;rgb=frames(loc);reset();t=now();bank=build_index(rgb);build=now()-t;mem=peak()
   if any(x['loc']==loc and x['split']=='original' for x in rows):
    noise=np.concatenate([frames(pair) for pair in alt[str(loc[0])]])[:4096]
    vec=[];costs={};j=0
    for k in [64,256,512]:
     t=now();vec.append(build_index(noise[8*j:8*k]));costs[k]=costs.get(j,0)+now()-t;j=k
    extended=np.concatenate([rgb,noise]);vectors=torch.cat([bank]+vec)
  if 'plus' in mode:
   K=2;k=int(mode[7:]);n=loc[1]+k
   result=request(row,extended[:8*n],vectors[:n],build+costs[k],mem)
  else:
   K=int(mode[3:]);result=request(row,rgb,bank,build,mem)
  save(dest,row,**result)
