from sampling import CAP,CONFIG,stream,draw
import torch,os,sys,json,numpy as np,cv2,math,time
from pathlib import Path
import torch.nn.functional as F
from transformers import AutoProcessor,AutoModel,Qwen3VLForConditionalGeneration
from bench import now,reset,peak,metrics
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed,Qwen3VLVisionAttention,apply_rotary_pos_emb_vision
torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
torch.set_num_threads(1)
cv2.setNumThreads(0)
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

torch.set_grad_enabled(False)
arms=['rag4', 'rag8', 'rag16', 'recent768']
arm=arms[0]
BF=torch.bfloat16
rid='./Qwen3-VL-2B-Thinking'
wid='./Qwen3-VL-Embedding-2B'
proc=AutoProcessor.from_pretrained(rid)
tok=proc.tokenizer
stop={tok.convert_tokens_to_ids(t) for t in ['<|im_end|>','<|endoftext|>']}
reader=Qwen3VLForConditionalGeneration.from_pretrained(rid,dtype=BF,attn_implementation='sdpa').cuda().eval()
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
 content=[];extra={};kwargs={}
 n=row['chunks']
 if arm.startswith('rag') and n:
  t=prompt(ep,[dict(type='text',text=row['query'])],'Retrieve video clips that answer the question.')
  z=embed(ep(text=[t],return_tensors='pt').to('cuda'))
  rank=(bank[:n]@z[0]).argsort(descending=True)[ :int(arm[3:])].tolist()
  extra.update(retrieve_ms=(now()-start)*1000,top=rank)
  ids=[8*k+i for k in sorted(rank) for i in range(8)]
 elif n:
  assert arm=='recent768' and proc.video_processor.max_frames==768
  ids=list(range(max(0,n*8-768),n*8))
  extra.update(frames=len(ids),window_start=ids[0],window_end_exclusive=ids[-1]+1)
 if n:
  content.append(dict(type='video'))
  kwargs.update(videos=[rgb[ids]],video_metadata=[dict(fps=8/6,total_num_frames=n*8,frames_indices=ids)],do_sample_frames=False)
 content.append(dict(type='text',text=row['question']))
 if row['images']:
  imgs=[]
  for label,path in zip('ABCDE',row['images']):
   content.extend([dict(type='text',text='\n'+label+'. '),dict(type='image')])
   imgs.append(cv2.resize(cv2.imread(path),(448,256),interpolation=cv2.INTER_AREA)[:,:,::-1].copy())
  kwargs.update(images=imgs)
 content.append(dict(type='text',text='\nAnswer with only the letter of the correct option (A, B, C, D, or E).'))
 t=prompt(proc,content)
 if not t.rstrip().endswith('<think>'):t+='<think>\n'
 batch=proc(text=[t],return_tensors='pt',do_resize=False,**kwargs).to('cuda')
 if 'videos' in kwargs:assert batch['video_grid_thw'].tolist()==[[len(ids)//2,16,28]]
 if 'images' in kwargs:assert batch['image_grid_thw'].tolist()==[[1,16,28]]*5
 batch.pop('video_metadata',None);batch.pop('attention_mask',None)
 length=batch['input_ids'].shape[1]
 assert length+limit<=reader.config.text_config.max_position_embeddings
 reader.model.rope_deltas=None
 with torch.autocast('cuda',dtype=BF):
  out=reader.model(**batch,use_cache=True)
  x=draw(reader.lm_head(out.last_hidden_state[:,-1]).float(),gen)
 first=now()
 delta=reader.model.rope_deltas
 return [x,gen,dict(id=row['id'],chunks=n,decoding=CONFIG,draw_seed=gen.initial_seed(),**extra),out.cache,length+(int(delta[0,0]) if delta is not None else 0),length,first-start,peak()]
import subprocess as sp,concurrent.futures as cf,traceback
from sampling import nucleus
data=json.load(open('questions.json'))
lm=reader.model.language_model
class Store:
 def update(self,k,v,i,**kw):
  a,b=self.kv[i]
  a.index_copy_(2,self.idx,k);b.index_copy_(2,self.idx,v)
  return a,b

from split_attn import split_decode
sdpa0=F.scaled_dot_product_attention
def faster(q,k,v,*a,**kw):
 mask=kw.get('attn_mask')
 if q.shape[1:]==(8,2,128) and k.shape[2]>16000 and mask is not None and mask.shape==(q.shape[0],1,1,k.shape[2]) and not kw.get('is_causal',False):
  assert not a and not kw.get('dropout_p',0.) and abs(kw.get('scale',128**-.5)-128**-.5)<1.e-6
  return split_decode(q.reshape(-1,16,1,128),k,v,mask).reshape_as(q)
 return sdpa0(q,k,v,*a,**kw)
F.scaled_dot_product_attention=faster
checked=set()
def runbatch(rows,rgb,bank,build,mem):
 t0=now()
 batch=[request(row,rgb,bank,build,mem) for row in rows]
 b=len(batch);maxlen=max(q[5] for q in batch)
 L=(maxlen+CAP+127)//128*128
 input_ids=torch.cat([q[0] for q in batch])
 pos=torch.tensor([q[4] for q in batch],device='cuda').view(1,b,1).expand(3,b,1).contiguous()
 mask=torch.full((b,1,1,L),torch.finfo(BF).min,dtype=BF,device='cuda')
 c=Store();c.kv=[]
 c.idx=torch.tensor([maxlen],device='cuda')
 for j,q in enumerate(batch):mask[j,:,:,maxlen-q[5]:maxlen]=0
 for i in range(len(lm.layers)):
  pair=[]
  for attr in ['keys','values']:
   a=torch.zeros((b,8,L,128),dtype=BF,device='cuda')
   for j,q in enumerate(batch):
    src=getattr(q[3].layers[i],attr)
    assert src.shape==(1,8,q[5],128)
    a[j,:,maxlen-q[5]:maxlen].copy_(src[0])
   pair.append(a)
  c.kv.append(pair)
 ref=None
 if arm not in checked:
  q=batch[0]
  reader.model.rope_deltas=torch.tensor([[q[4]-q[5]]],device='cuda')
  with torch.autocast('cuda',dtype=BF):
   test=reader.model(input_ids=q[0],cache=q[3],use_cache=True)
   ref=reader.lm_head(test.last_hidden_state[:,-1]).float()
   del test
 for q in batch:q[3]=None
 def step():
  with torch.autocast('cuda',dtype=BF):
   h=lm.embed_tokens(input_ids)
   pe=lm.rotary_emb(h,pos)
   for layer in lm.layers:
    h=layer(h,position_embeddings=pe,attention_mask=mask,cache=c,use_cache=True)
   return reader.lm_head(lm.norm(h)[:,-1]).float()
 mask[:,:,:,maxlen]=0
 graph=None
 try:
  st=torch.cuda.Stream()
  st.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(st):
   for _ in range(2):logits=step()
  torch.cuda.current_stream().wait_stream(st)
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):logits=step()
 except Exception as e:
  print('graph fallback',type(e).__name__,str(e)[:160],flush=True)
  graph=None
 seq=[[i] for i in input_ids.flatten().tolist()]
 active={j for j,s in enumerate(seq) if s[0] not in stop}
 dt=[0.]*b
 start=now()
 for n in range(1,CAP):
  if not active:break
  if graph is not None:graph.replay()
  else:logits=step()
  if n==1 and ref is not None:
   sim=F.cosine_similarity(logits[:1],ref).item()
   print('CHECK',arm,sim,ref.argmax().item(),logits[0].argmax().item(),flush=True)
   assert sim>.99
   checked.add(arm)
  ids,p=nucleus(logits)
  noise=torch.cat([torch.empty_like(p[j:j+1]).exponential_(generator=q[1]) for j,q in enumerate(batch)])
  x=ids.gather(-1,(p/noise).max(-1,keepdim=True).indices)
  input_ids.copy_(x)
  pos.add_(1);c.idx.add_(1);mask[:,:,:,maxlen+n]=0
  vals=x.flatten().tolist()
  for j in list(active):
   seq[j].append(vals[j])
   if vals[j] in stop or n==CAP-1:
    active.remove(j);dt[j]=time.perf_counter()-start
 elapsed=now()-t0
 for j,q in enumerate(batch):
  s=seq[j];valid=s[-1] in stop
  text=tok.decode(s[:-1] if valid else s,skip_special_tokens=False)
  ans=text.partition('</think>')[2].strip() if valid and text.count('</think>')==1 else ''
  if '<think>' in ans or '<|' in ans:ans=''
  q[2].update(answer=ans,finished=valid,decode_batch=b,batch_wall_seconds=elapsed,**metrics(build if q[2]['chunks'] else 0,mem if q[2]['chunks'] else 0,0,q[6],q[6]+dt[j],len(s),q[5]))
 print('BATCH',arm,b,round(elapsed,2),max(map(len,seq)),sum(s[-1] in stop for s in seq),round(peak(),2),bool(graph),flush=True)
 return [q[2] for q in batch]
def upload(path):
 for _ in range(4):
  if not sp.call(['gcloud','storage','cp',str(path),os.environ['SOURCE']+'/extended/out/'+path.name],stdout=sp.DEVNULL,stderr=sp.DEVNULL):return
 raise RuntimeError('upload failed')
pool=cf.ThreadPoolExecutor(3);jobs=[]
for path in Path('out').glob('*.jsonl'):jobs.append(pool.submit(upload,path))
print('READY',flush=True)
for line in sys.stdin:
 uid=line.strip();info=data[uid]
 rgb=np.memmap(uid+'.rgb',mode='c',dtype=np.uint8).reshape(-1,256,448,3)
 assert len(rgb)==math.ceil(info['duration']/6)*8
 if all((Path('out')/(uid+'_'+m+'.jsonl')).exists() for m in arms[:3]):bank=None;build=mem=0
 else:
  reset();tic=now();bank=build_index(rgb);build=now()-tic;mem=peak()
 print('INDEX',uid,round(build,2),flush=True)
 for arm in arms:
  if arm=='recent768':bank=None;build=mem=0
  path=Path('out')/(uid+'_'+arm+'.jsonl')
  if path.exists():continue
  rows=info['rows'];size={'rag4':40,'rag8':36,'rag16':26,'recent768':5}[arm]
  part=path.with_suffix('.partial')
  done=part.read_text().splitlines() if part.exists() else []
  assert [json.loads(l)['id'] for l in done]==list(range(len(done)))
  with part.open('a') as f:
   i=len(done)
   while i<len(rows):
    try:results=runbatch(rows[i:i+size],rgb,bank,build,mem)
    except torch.cuda.OutOfMemoryError:
     if size<2:raise
     size=max(1,size//2);print('OOM retry',size,flush=True);continue
    for r in results:print(json.dumps(r,allow_nan=False),file=f,flush=True)
    i+=len(results)
  path.with_suffix('.partial').replace(path)
  jobs.append(pool.submit(upload,path))
 del rgb
 print('DONE',uid,flush=True)
for job in jobs:job.result()
