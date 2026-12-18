import time
from video_memory.phase4_v2_gradcache_train import *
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
import fast,sys,mmap
size=sys.argv[1]
S=writer_slots(size)
rows=json.load(open('data.json'))
if '--smoke' in sys.argv:
 rows=[r for s in ('val','train') for r in [a for a in rows if a[3]==s][:3]]
assert len(rows)==183
tags=json.load(open('tags.json'))
clips=list(dict.fromkeys(r[0] for r in rows))
rank={c:i for i,c in enumerate(clips)}
wid='./Qwen3-VL-Embedding-2B'
rid='./Qwen3-VL-2B-Thinking'
wp=AutoProcessor.from_pretrained(wid)
rt=wp.tokenizer
pad=wp.tokenizer.convert_tokens_to_ids('<|video_pad|>')
prompt=wp.apply_chat_template([{"role":"user","content":[{"type":"video"},{"type":"text","text":"Represent this video clip for retrieval."}]}],tokenize=False,add_generation_prompt=True)
def emit(**kw):
 print(json.dumps(dict(size=size,**kw)),flush=True)
class Clips(Dataset):
 def __len__(self):return len(rows)
 def __getitem__(self,i):
  c,lo,qs,split=rows[i]
  while not Path('ready').exists() or int(Path('ready').read_text())<=rank[c]:time.sleep(1)
  p='chunks/'+c+'.'
  blob=Path(p+'jpegs.bin').read_bytes()
  idx=np.load(p+'idx.npy')[lo:lo+64]
  frames=[resize_chunk(np.stack([cv2.imdecode(np.frombuffer(blob,np.uint8,count=int(n),offset=int(o)),1)[:,:,::-1] for o,n in block]),size) for block in idx]
  mm=wp(text=[prompt]*len(idx),videos=frames,video_metadata=chunk_video_metadata(np.load(p+'bounds.npy')[lo:lo+64]),padding=True,return_tensors='pt',do_sample_frames=False,do_resize=False)
  assert ((mm.input_ids==pad).sum(1)==S*8).all()
  return dict(mm)
loader=iter(DataLoader(Clips(),batch_size=None,num_workers=5,pin_memory=True,prefetch_factor=1))
kw=dict(dtype=torch.bfloat16,attn_implementation='sdpa')
writer=AutoModel.from_pretrained(wid,**kw).cuda().requires_grad_(False).eval()
fast.enable_rope_cache(writer)
def format_prompt(task,content):
 return wp.apply_chat_template([dict(role='system',content=[dict(type='text',text=task)]),dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
def last(h,m):
 a=m['attention_mask'];t=a.size(1)-1-a.flip(1).argmax(1)
 return F.normalize(h[torch.arange(len(a),device='cuda'),t].float(),dim=-1)
@torch.no_grad()
def getqueries():
 prompts=[]
 for _,_,qs,_ in rows:
  for g,h,t in qs:
   z=rt.encode(t,add_special_tokens=False)
   for text in [t,rt.decode(z[:-1]),'Recent events: '+h+'\nCurrent event: '+t,h or ' ']:
    prompts.append(format_prompt('Retrieve video clips showing the described event.',[dict(type='text',text=text)]))
 q=[]
 for i in range(0,len(prompts),128):
  m=wp(text=prompts[i:i+128],padding=True,return_tensors='pt').to('cuda')
  q.append(last(writer(**m,use_cache=False).last_hidden_state,m))
 return torch.cat(q).view(-1,4,2048).split([len(r[2]) for r in rows])
@torch.no_grad()
def run():
 global prompt
 start=time.time()
 queries=getqueries()
 visual=[]
 emit(queries=len(queries))
 for mode in ['trainprompt','standard']:
  if mode=='standard':
   prompt=format_prompt("Represent the user's input.",[dict(type='video')])
   it=iter(DataLoader(Clips(),batch_size=None,num_workers=5,pin_memory=True,prefetch_factor=1))
  else:it=loader
  pooled={};scores={}
  for i,(c,lo,qs,split) in enumerate(rows):
   m={k:v.cuda(non_blocking=True) for k,v in next(it).items()}
   h=writer(**m,use_cache=False).last_hidden_state
   final=last(h,m)
   arr=h[m['input_ids']==pad].reshape(len(final),448,2048).float()
   if mode=='trainprompt':visual.append(arr.bfloat16())
   avg=F.normalize(arr.mean(1),dim=-1)
   region=F.normalize(arr.view(len(final),56,8,2048).mean(2),dim=-1)
   q=queries[i].flatten(0,1)
   local=(q@region.flatten(0,1).T).view(len(q),len(final),56)
   ss=torch.stack([q@final.T,q@avg.T,local.amax(-1),torch.logsumexp(50*local,-1)/50],dim=0).reshape(4,-1,4,len(final))
   assert ss.isfinite().all()
   scores[str(i)]=ss.cpu().numpy()
   pooled[str(i)]=final.cpu().half().numpy()
   if i%25==0:emit(mode=mode,i=i,seconds=time.time()-start)
  np.savez(mode+'.npz',**scores)
  np.savez(mode+'-pooled.npz',**pooled)
  emit(done=mode)
  if mode=='trainprompt':
   for wait in range(240):
    if Path('timego').exists():break
    time.sleep(1)
   if Path('timego').exists():
    try:exec(Path('timeprobe.py').read_text(),dict(globals(),visual=visual))
    except Exception:
     import traceback;traceback.print_exc()
 emit(finished=True)
run()
