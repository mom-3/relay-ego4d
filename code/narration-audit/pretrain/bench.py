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
wid='./Qwen3-VL-Embedding-2B'
rid='./Qwen3-VL-2B-Thinking'
wp=AutoProcessor.from_pretrained(wid)
rt=AutoProcessor.from_pretrained(rid).tokenizer
pad=wp.tokenizer.convert_tokens_to_ids('<|video_pad|>')
prompt=wp.apply_chat_template([{"role":"user","content":[{"type":"video"},{"type":"text","text":"Represent this video clip for retrieval."}]}],tokenize=False,add_generation_prompt=True)
def emit(**kw):
 print(json.dumps(dict(size=size,**kw)),flush=True)
class Clips(Dataset):
 def __len__(self):return len(rows)
 def __getitem__(self,i):
  c,qs=rows[i]
  p='chunks/'+c+'.'
  blob=Path(p+'jpegs.bin').read_bytes()
  idx=np.load(p+'idx.npy')[:64]
  frames=[resize_chunk(np.stack([cv2.imdecode(np.frombuffer(blob,np.uint8,count=int(n),offset=int(o)),1)[:,:,::-1] for o,n in block]),size) for block in idx]
  mm=wp(text=[prompt]*64,videos=frames,video_metadata=chunk_video_metadata(np.load(p+'bounds.npy')[:64]),padding=True,return_tensors='pt',do_sample_frames=False,do_resize=False)
  assert ((mm.input_ids==pad).sum(1)==S*8).all()
  ids=[];b=[];t=[];g=[];lens=[]
  for j,(gold,h,target) in enumerate(qs):
   text=rt.apply_chat_template([dict(role='user',content='Recent events: '+h+'\nWhat happened next?')],tokenize=False,add_generation_prompt=True)
   a=rt.encode(text,add_special_tokens=False);z=rt.encode(target,add_special_tokens=False)
   assert len(a) and len(z)
   ids.append(torch.tensor(a+z[:-1]))
   b.extend([j]*len(z));t.extend(range(len(a)-1,len(a)+len(z)-1));g.extend([gold]*len(z));lens.append(len(z))
  mask=nn.utils.rnn.pad_sequence([torch.ones_like(x) for x in ids],batch_first=True)
  return dict(mm),nn.utils.rnn.pad_sequence(ids,batch_first=True,padding_value=rt.pad_token_id),mask,torch.tensor(b),torch.tensor(t),torch.tensor(g),lens
loader=iter(DataLoader(Clips(),batch_size=None,num_workers=5,pin_memory=True,prefetch_factor=1))
kw=dict(dtype=torch.bfloat16,attn_implementation='sdpa')
writer=AutoModel.from_pretrained(wid,**kw).cuda().requires_grad_(False).eval()
fast.enable_rope_cache(writer)
reader=Qwen3VLForConditionalGeneration.from_pretrained(rid,**kw)
remove_reader_visual(reader)
reader.cuda().requires_grad_(False)
layers,tap=configure_training_reader(reader)
layers.stop_after=27
reader.eval()
bucket=[]
def hook(h):
 bucket.append(h)
 return h
tap._mem_after_attn_fn=hook
def now():
 torch.cuda.synchronize()
 return time.perf_counter()
def host(x):
 return torch.empty_like(x,device='cpu',pin_memory=True).copy_(x,non_blocking=True)
cache=[];times=[]
emit(gpu=torch.cuda.get_device_name(),torch=torch.__version__)
with torch.no_grad():
 for i in range(len(rows)):
  a=now()
  mm,ids,mask,b,t,g,lens=next(loader)
  m={k:v.cuda(non_blocking=True) for k,v in mm.items()}
  u=now()
  x=encode_writer_microbatch(writer,m,0,64,S*32,pad)
  x=x.view(64,S,8,2048).transpose(2,3).contiguous().view(64,S,-1)
  v=now()
  reader(input_ids=ids.cuda(),attention_mask=mask.cuda(),use_cache=False,skip_lm_head=True)
  y=bucket.pop()[b.cuda(),t.cuda()]
  w=now()
  cache.append((host(x),host(y),g,lens))
  z=now()
  times.append([u-a,v-u,w-v,z-w,z-a])
  if i%8==0:emit(clip=i,times=times[-1])
emit(extract_s=np.mean(times[4:],0).tolist(),peak_GB=torch.cuda.max_memory_allocated()/1e9,labels=len(rows)*32,tokens=sum(sum(q[-1]) for q in cache))
del reader,writer,layers,tap
import gc
gc.collect();torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
mem=VideoMemoryModule().cuda()
mem.v_proj.requires_grad_(False);mem.o_proj.requires_grad_(False)
params=[p for p in mem.parameters() if p.requires_grad]
emit(params=sum(p.numel() for p in params))
def step(d,reference=False):
 x,y,positive,ignore=(a.cuda(non_blocking=True) for a in d)
 opt.zero_grad(set_to_none=True)
 with torch.autocast('cuda',dtype=torch.bfloat16):
  if reference:
   keys,_=mem.project_chunks(x.view(-1,S,2048,8).transpose(2,3).reshape(-1,S*8,2048))
   idx=torch.arange(len(y),device='cuda')
   loss=mem.access_only(y[:,None],keys,positive,(idx,idx*0),ignore)
  else:
   conv=mem.embed_conv
   pool=F.linear(x.view(-1,16384),conv.weight.view(2048,-1),conv.bias)
   keys=rms_norm(mem.k_proj(pool),mem.mem_k_norm)
   logits=mem.score_slots(y,keys).float().masked_fill(ignore[:,None],-torch.inf)
   loss=-logits.log_softmax(-1).masked_fill(~positive[:,None],-torch.inf).logsumexp(-1).mean()
 (.1*loss).backward()
 norm=nn.utils.clip_grad_norm_(params,1.)
 if not reference:opt.step()
 return torch.stack((loss.detach(),norm))
def batch(q,K,C):
 x,y,g,lens=q
 n=sum(lens[:K]);g=g[:n]
 idx=torch.arange(64)
 if C<64:
  a=g.unique()
  idx=torch.cat((a,idx[~torch.isin(idx,a)][:C-len(a)])).sort().values
  x=x[idx].pin_memory()
 dist=(g[:,None]-idx.repeat_interleave(S)).abs()
 return x,y[:n],(dist==0).pin_memory(),(dist==1).pin_memory()
for K,C in [(16,64),(8,64),(32,64),(1,64),(16,32)]:
 torch.manual_seed(200)
 mem=VideoMemoryModule().cuda()
 mem.v_proj.requires_grad_(False);mem.o_proj.requires_grad_(False)
 params=[p for p in mem.parameters() if p.requires_grad]
 opt=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.95),weight_decay=.01,fused=True)
 pool=[batch(q,K,C) for q in cache]
 if K==16 and C==64:
  ref=step(pool[0],True)
  grads=torch.cat([p.grad.flatten() for p in params])
  result=step(pool[0])
  cosine=F.cosine_similarity(grads,torch.cat([p.grad.flatten() for p in params]),dim=0)
  emit(reference=ref.tolist(),gemm=result.tolist(),cosine=cosine.item())
  assert cosine>.99 and abs(ref[0]-result[0])<.01
 for mode in ['ram','gpu']:
  if mode=='gpu':pool=[tuple(z.cuda() for z in d) for d in pool]
  for d in pool:step(d)
  values=[];runs=[]
  for j in range(5):
   a=now()
   for d in pool:values.append(step(d))
   runs.append((now()-a)*1000/len(pool))
  vals=torch.stack(values)
  assert vals.isfinite().all() and (vals[:,1]>0).all()
  emit(K=K,C=C,mode=mode,ms=np.mean(runs),blocks=runs,loss=vals[:,0].mean().item(),tokens=np.mean([len(d[1]) for d in pool]))
emit(peak_train_GB=torch.cuda.max_memory_allocated()/1e9)
path='features-'+size+'.bin'
a=now()
with open(path,'wb',buffering=0) as f:
 for x,y,*_ in cache:
  for d in (x,y):f.write(memoryview(d.view(torch.uint8).numpy()))
 os.fdatasync(f.fileno())
b=now()
length=os.stat(path).st_size
buf=mmap.mmap(-1,4*1024*1024)
fd=os.open(path,os.O_RDONLY|os.O_DIRECT)
n=0
while n<length:
 r=os.readv(fd,[buf]);assert r;n+=r
os.close(fd)
c=now()
emit(bytes=n,write_MBps=n/1e6/(b-a),read_MBps=n/1e6/(c-b))
