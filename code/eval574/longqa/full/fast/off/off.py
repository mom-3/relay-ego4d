from sampling import CAP,CONFIG,stream,draw
import torch,os,sys,json,numpy as np,cv2,math,time
from pathlib import Path
import torch.nn.functional as F
from transformers import AutoProcessor,AutoModel,Qwen3VLForConditionalGeneration
from bench import now,reset,peak,metrics
import rl as m
cv2.setNumThreads(1)
torch.set_grad_enabled(False)
arm=sys.argv[1]
assert arm in ('rl','rag2')
BF=torch.bfloat16
rid='./Qwen3-VL-2B-Thinking'
wid='./Qwen3-VL-Embedding-2B'
proc=AutoProcessor.from_pretrained(rid)
tok=proc.tokenizer
stop={tok.convert_tokens_to_ids(t) for t in ['<|im_end|>','<|endoftext|>']}
reader=Qwen3VLForConditionalGeneration.from_pretrained(rid,dtype=BF,attn_implementation='sdpa').cuda().eval()
if arm=='rl':
 # Only the shape of the four-chunk template is used when initializing the Writer.
 m.writer.decode=lambda _:torch.zeros((32,256,448,3),dtype=torch.uint8)
 m.enc=m.Joint()
 m.reader=reader
 m.lm=reader.model.language_model.float()
 assert reader.lm_head.weight.data_ptr()==m.lm.embed_tokens.weight.data_ptr()
 m.layer=m.install(reader)
 m.mem=m.FrameMemory(0).cuda().eval()
 state=m.load('rlfinal.pt')
 assert state['step']==50 and state['reward']=='relay_text_v1'
 for key,mod in [('reader',m.lm),('mem',m.mem),('writer',m.enc.lm),('visual',m.enc.v)]:mod.load_state_dict(state[key],strict=True)
 del state
def prompt(p,content,instruction=None):
 messages=[dict(role='user',content=content)]
 if instruction:messages.insert(0,dict(role='system',content=[dict(type='text',text=instruction)]))
 return p.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
def request(row,rgb,bank,build,mem,limit=CAP):
 gen=stream(str(globals().get('uid','ego'))+'/'+str(row['id']))
 reset();start=now()
 content=[];extra={};kwargs={}
 n=row['chunks']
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
 reader.model.rope_deltas=None

 assert bank is None and m.layer.read is None and 'videos' not in kwargs
 with torch.autocast('cuda',dtype=BF):
  if not row['images']:
   h,cache=m.run(batch['input_ids'],None,True)
  else:
   out=reader.model(**batch,use_cache=True)
   h,cache=out.last_hidden_state,out.cache
  x=draw(reader.lm_head(h[:,-1]).float(),gen)
 first=now()
 delta=reader.model.rope_deltas
 return [x,gen,dict(id=row['id'],chunks=n,decoding=CONFIG,draw_seed=gen.initial_seed(),video=uid,memory_entries=0,option_images=len(row['images'])),cache,length+(int(delta[0,0]) if delta is not None else 0),length,first-start,peak()]
import subprocess as sp,concurrent.futures as cf,traceback
from sampling import nucleus
data=json.load(open('questions.json'))
lm=reader.model.language_model
class Store:
 def update(self,k,v,i,**kw):
  a,b=self.kv[i]
  a.index_copy_(2,self.idx,k);b.index_copy_(2,self.idx,v)
  return a,b

checked=set()
def runbatch(rows,rgb,bank,build,mem):
 t0=now()
 global uid
 batch=[]
 for uid,row in rows:batch.append(request(row,rgb,bank,build,mem))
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
   h=lm.embed_tokens(input_ids).bfloat16()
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

vids=['01236d91-23a2-49be-8f9f-d25cd3e126f6', '06638e64-21ea-4065-8d8e-919b0aaf4538', '115774b6-534d-444f-b7aa-d1b834eb0ee7', '11c5ba95-0abf-48e7-b738-57bc2428848f', '18a3840b-7463-43c4-9aa9-b1d8e486fa84', '23164be8-8b5e-492f-8417-a56f4f44d9db', '34f1149c-d8d5-467c-9e3c-3b59d6393f41', '41a86310-2cc1-48f9-b5b5-6b495a95fbac', '48d7d009-425f-4d1a-a6a9-a4742bd0d9fe', '50c1df1c-e016-472a-b0ac-d297b0c82e87', '597b1ca1-e2ea-4a0e-8be0-31b713151ba2', '62baa1d3-a742-4d3d-a978-537a7988e13e', '6baa673a-0cc6-4da2-a481-877de0d2faa5', '70d26335-39a0-440b-9e31-698c64a9e624', '71fbc5bf-7e2a-415d-86bc-3a948742e904', '7e512589-aa97-41e8-83d3-af2e83e4fd06', '819c8af7-851f-434f-ab32-318285bc54b1', '824e7896-904a-4ff5-b7ee-e21df21918c2', '92153977-6016-4863-be78-c4af25a56a0f', '9a7a189e-3494-40c0-84ee-5be47af574f7', 'a9463083-1f17-40e2-bb71-cf4f16c4a54d', 'ae5890c8-869f-4e4d-9dd6-85024c8e0055', 'dabe3ec5-21b9-462a-a30e-a442c6e6ee6c', 'db3f7933-dfa0-4678-9d4f-393b628ded45']
rows=[(u,r)for u in vids for r in data[u]['rows']]
assert len(rows)==511 and len(vids)==24
print('READY',len(rows),flush=True)
for start in range(0,len(rows),48):
 res=runbatch(rows[start:start+48],None,None,0,0)
 assert m.layer.read is None
 path=Path('off.jsonl')
 with path.open('a')as f:
  for x in res:print(json.dumps(x,allow_nan=False),file=f)
 for i in range(4):
  if sp.call(['gcloud','storage','cp',str(path),os.environ['B']+'/fast/off/off.jsonl'])==0:break
 else:raise RuntimeError('upload')
 print('DONE',start+len(res),flush=True)
