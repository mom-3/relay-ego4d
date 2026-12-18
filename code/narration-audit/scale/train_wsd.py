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
assert rows[0][-1]=='val' and rows[-1][-1]=='train'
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
  c,lo,qs,split=rows[i]
  p='chunks/'+c+'.'
  blob=Path(p+'jpegs.bin').read_bytes()
  idx=np.load(p+'idx.npy')[lo:lo+64]
  frames=[resize_chunk(np.stack([cv2.imdecode(np.frombuffer(blob,np.uint8,count=int(n),offset=int(o)),1)[:,:,::-1] for o,n in block]),size) for block in idx]
  mm=wp(text=[prompt]*len(idx),videos=frames,video_metadata=chunk_video_metadata(np.load(p+'bounds.npy')[lo:lo+64]),padding=True,return_tensors='pt',do_sample_frames=False,do_resize=False)
  assert ((mm.input_ids==pad).sum(1)==S*8).all()
  ids=[];b=[];t=[];g=[];lens=[]
  for j,(gold,h,target) in enumerate(qs):
   text=rt.apply_chat_template([dict(role='user',content='Recent events: '+h+'\nWhat happened next?')],tokenize=False,add_generation_prompt=True)
   a=rt.encode(text,add_special_tokens=False);z=rt.encode(target,add_special_tokens=False)
   assert len(a) and len(z)
   assert z[:3]==rt.encode('The camera wearer',add_special_tokens=False)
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
import time
torch.manual_seed(372112)
mem=VideoMemoryModule().cuda()
mem.v_proj.requires_grad_(False);mem.o_proj.requires_grad_(False)
params=[p for p in mem.parameters() if p.requires_grad]
opt=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.95),weight_decay=.01,fused=True)
steps=sum(math.ceil(len(qs)/16) for c,lo,qs,split in rows if split=='train')
warm=max(1,round(.04*steps))
decay=max(1,round(.1*steps))
stable_end=steps-decay
def lr(i):
 if i<=warm:return 1e-4*i/warm
 if i<=stable_end:return 1e-4
 return 1e-4*0.1**((i-stable_end)/decay)
@torch.no_grad()
def features(item):
 mm,ids,mask,b,t,g,lens=item
 m={k:v.cuda(non_blocking=True) for k,v in mm.items()}
 C=len(m['input_ids'])
 x=encode_writer_microbatch(writer,m,0,C,S*32,pad)
 x=x.view(C,S,8,2048).transpose(2,3).contiguous().view(C,S,-1)
 ys=[]
 for j in range(0,len(ids),32):
  reader(input_ids=ids[j:j+32].cuda(),attention_mask=mask[j:j+32].cuda(),use_cache=False,skip_lm_head=True)
  keep=(b>=j)&(b<j+32)
  ys.append(bucket.pop()[(b[keep]-j).cuda(),t[keep].cuda()])
 y=torch.cat(ys)
 assert len(y)==sum(lens) and 0<=g.min()<=g.max()<C and C>=4
 return x,y,g.cuda(),lens
def score(x,y):
 conv=mem.embed_conv
 pool=F.linear(x.view(-1,16384),conv.weight.view(2048,-1),conv.bias)
 keys=rms_norm(mem.k_proj(pool),mem.mem_k_norm)
 return mem.score_slots(y,keys).float().view(len(y),4,len(x),S).logsumexp(-1)
def objective(s,g,reduction="mean"):
 distance=(torch.arange(s.shape[-1],device='cuda')-g[:,None]).abs()
 return F.cross_entropy(s.masked_fill(distance[:,None]==1,-torch.inf).flatten(0,1),g.repeat_interleave(4),reduction=reduction)
@torch.no_grad()
def validate():
 diag=torch.zeros(3,device="cuda",dtype=torch.float64)
 totals=torch.zeros(5,device='cuda',dtype=torch.float64)
 for x,y,g,lens in validation:
  with torch.autocast('cuda',dtype=torch.bfloat16):
   s=score(x,y)
   per=objective(s,g,"none").view(-1,4).mean(1)
   loss=per.mean()
   # The first four prediction states include only history and the generic prefix.
   pos=torch.arange(len(y),device=y.device)-torch.tensor(np.repeat(np.cumsum(lens)-lens,lens),device=y.device)
   early=pos<4
   diag+=torch.stack([(per*early).sum(),(per*~early).sum(),early.sum()])
   # All chunks compete at evaluation, including neighbors. Aggregate head probabilities.
   probs=s.softmax(-1).mean(1)
   rank=(probs>probs.gather(1,g[:,None])).sum(1)
   last=torch.tensor(np.cumsum(lens)-1,device='cuda')
   totals+=torch.stack([loss*len(y),(rank==0).sum(),(rank<5).sum(),(rank[last]==0).sum(),(rank[last]<5).sum()])
 n=sum(len(v[1]) for v in validation);k=sum(len(v[-1]) for v in validation)
 l,r1,r5,end1,end5=totals.tolist()
 assert math.isfinite(l)
 a,b,m=diag.tolist()
 emit(step=step,early_loss=a/m,later_loss=b/(n-m),val_labels=k,val_loss=l/n,token_R1=r1/n,token_R5=r5/n,last_R1=end1/k,last_R5=end5/k)
 return l/n
def save(tag):
 tag='wsd_'+tag
 path=Path(tag+'.pt')
 torch.save(dict(schedule='wsd_exp',mem=mem.state_dict(),memory_architecture="v2_shared_conv",writer_size=size,step=step,seen=seen,total_steps=steps,seed=372112,size=size,loss='access',layer=26),str(path)+'.tmp')
 os.replace(str(path)+'.tmp',path)
step=seen=0
validation=[];best=math.inf;recent=[];start=time.time()
emit(schedule="wsd_exp",warm=warm,stable_end=stable_end,decay=decay,total=steps,windows=len(rows),gpu=torch.cuda.get_device_name())
for i,(c,lo,qs,split) in enumerate(rows):
 x,y,g,lens=features(next(loader))
 if split=='val':
  assert step==0
  validation.append((x,y,g,lens))
  continue
 if step==0:
  best=validate()
 offset=0
 for j in range(0,len(lens),16):
  batch=lens[j:j+16];stop=offset+sum(batch)
  opt.param_groups[0]['lr']=lr(step+1)
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   loss=objective(score(x,y[offset:stop]),g[offset:stop])
  (.1*loss).backward()
  norm=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
  opt.step()
  seen+=len(batch);step+=1;offset=stop
  recent.append(loss.detach().item())
  if step%100==0 or step in (1,steps):
   emit(step=step,seen=seen,lr=lr(step),train_loss=float(np.mean(recent)),norm=norm.item(),seconds=time.time()-start)
   recent.clear()
  if step==stable_end:save('stable')
  if step%1000==0 or step==steps or step==stable_end:
   v=validate()
   if v<best:
    best=v;save('best')
   save('latest')
 assert offset==len(g)
assert step==steps and seen==sum(len(r[2]) for r in rows if r[3]=='train')
emit(finished=True,step=step,seen=seen,best_val_loss=best)
