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
else:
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
def encode(rgb):
 if arm=='rag2':return build_index(rgb)
 return m.enc.bank(torch.from_numpy(rgb))
def request(row,rgb,bank,build,mem,limit=CAP):
 gen=stream(str(globals().get('uid','ego'))+'/'+str(row['id']))
 reset();start=now()
 content=[];extra={};kwargs={}
 n=row['chunks']
 if arm=='rag2' and n:
  t=prompt(ep,[dict(type='text',text=row['query'])],'Retrieve video clips that answer the question.')
  z=embed(ep(text=[t],return_tensors='pt').to('cuda'))
  rank=(bank[:n]@z[0]).argsort(descending=True)[:2].tolist()
  extra.update(retrieve_ms=(now()-start)*1000,top=rank)
  ids=[8*k+i for k in sorted(rank) for i in range(8)]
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
 reader.model.rope_deltas=None
 cache=None;seq=[]
 with torch.autocast('cuda',dtype=BF):
  if arm=='rl' and n:m.attach(bank[:n],1)
  for j in range(limit):
   if arm=='rl' and not row['images']:
    h,cache=m.run(batch['input_ids'],cache,True)
   else:
    out=reader.model(**batch,use_cache=True,cache=cache)
    h,cache=out.last_hidden_state,out.cache
    del out
   x=draw(reader.lm_head(h[:,-1]).float(),gen)
   val=x.item()
   if j==0:first=now()
   seq.append(val);del h
   if val in stop:break
   batch={'input_ids':x}
 end=now()
 if arm=='rl':m.layer.read=None
 valid=seq[-1] in stop
 text=tok.decode(seq[:-1] if valid else seq,skip_special_tokens=False)
 answer=text.partition('</think>')[2].strip() if valid and text.count('</think>')==1 else ''
 if '<think>' in answer or '<|' in answer:answer=''
 return dict(id=row['id'],chunks=n,answer=answer,finished=valid,decoding=CONFIG,draw_seed=gen.initial_seed(),**extra,**metrics(build if n else 0,mem if n else 0,start,first,end,len(seq),length))
data=json.load(open('questions.json'))
warm=np.zeros((32,256,448,3),np.uint8)
for image in [False,True]:
 r=next(r for v in data.values() for r in v['rows'] if bool(r['images'])==image)
 request(dict(r,chunks=4),warm,encode(warm),0,0,4)
print('READY',arm,flush=True)
for line in sys.stdin:
 uid=line.strip();info=data[uid]
 path=Path('out')/(uid+'_'+arm+'.jsonl')
 rgb=np.memmap(uid+'.rgb',mode='c',dtype=np.uint8).reshape(-1,256,448,3)
 assert len(rgb)==math.ceil(info['duration']/6)*8
 reset();tic=now();bank=encode(rgb);build=now()-tic;mem=peak()
 assert len(bank)==len(rgb)//8
 print('BANK',arm,uid,len(bank),build,mem,flush=True)
 with path.with_suffix('.partial').open('w') as f:
  for row in info['rows']:
   result=request(row,rgb,bank,build,mem)
   print(json.dumps(result,allow_nan=False),file=f,flush=True)
   print('ITEM',arm,uid,row['id'],result['length'],round(result['ttft_ms']),round(result['e2e_ms']),flush=True)
 path.with_suffix('.partial').replace(path)
 del bank,rgb
 print('DONE',uid,flush=True)
