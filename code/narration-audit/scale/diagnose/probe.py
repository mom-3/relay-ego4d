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
rt=AutoProcessor.from_pretrained(rid).tokenizer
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
import time
torch.manual_seed(372112)
mem=VideoMemoryModule().cuda()
mem.v_proj.requires_grad_(False);mem.o_proj.requires_grad_(False)
params=[p for p in mem.parameters() if p.requires_grad]
mem.eval().requires_grad_(False)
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
def project(x):
 conv=mem.embed_conv
 pool=F.linear(x.view(-1,16384),conv.weight.view(2048,-1),conv.bias)
 keys=rms_norm(mem.k_proj(pool),mem.mem_k_norm)
 return keys.reshape(len(x),S,-1)
def scores(k,y):
 return mem.score_slots(y,k.flatten(0,1)).float().view(len(y),4,len(k),S).logsumexp(-1)
def objective(s,g):
 distance=(torch.arange(s.shape[-1],device='cuda')-g[:,None]).abs()
 return F.cross_entropy(s.masked_fill(distance[:,None]==1,-torch.inf).flatten(0,1),g.repeat_interleave(4))
@torch.no_grad()
def extract():
 cache=[]
 start=time.time()
 for i,r in enumerate(rows):
  x,y,g,lens=features(next(loader))
  cache.append((x,y,g,lens))
  if i%20==0:emit(i=i,seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()/1e9)
 return cache
@torch.no_grad()
def alt(qs,mode):
 ids=[];bs=[];ts=[]
 for j,(gold,h,target) in enumerate(qs):
  if mode=='blank':h=''
  if mode=='wrong':h=qs[(j+1)%len(qs)][1]
  if mode=='wrong_target':target=qs[(j+1)%len(qs)][2]
  text=rt.apply_chat_template([dict(role='user',content='Recent events: '+h+'\nWhat happened next?')],tokenize=False,add_generation_prompt=True)
  a=rt.encode(text,add_special_tokens=False);z=rt.encode(target,add_special_tokens=False)
  assert z[:3]==rt.encode('The camera wearer',add_special_tokens=False)
  ids.append(torch.tensor(a+z))
  bs.extend([j]*(len(z)+1));ts.extend(range(len(a)-1,len(a)+len(z)))
 mask=nn.utils.rnn.pad_sequence([torch.ones_like(x) for x in ids],batch_first=True)
 ids=nn.utils.rnn.pad_sequence(ids,batch_first=True,padding_value=rt.pad_token_id)
 b=torch.tensor(bs);t=torch.tensor(ts);ys=[]
 for j in range(0,len(ids),32):
  reader(input_ids=ids[j:j+32].cuda(),attention_mask=mask[j:j+32].cuda(),use_cache=False,skip_lm_head=True)
  keep=(b>=j)&(b<j+32)
  ys.append(bucket.pop()[(b[keep]-j).cuda(),t[keep].cuda()])
 return torch.cat(ys)
def output(name,arrays):
 np.savez(name,**{str(i):a.cpu().numpy() for i,a in enumerate(arrays)})
@torch.no_grad()
def evaluate():
 emit(start=True)
 cache=extract()
 parents=[t[0][0] for t in tags]
 assert len(set(parents))==47
 for ck in ('init','partial','best'):
  if ck!='init':
   state=torch.load(ck+'.pt',weights_only=True,map_location='cpu')
   mem.load_state_dict(state['mem']);emit(step=state['step'])
  with torch.autocast('cuda',dtype=torch.bfloat16):
   keys=[project(x) for x,y,g,lens in cache]
   own=[scores(k,y) for k,(x,y,g,lens) in zip(keys,cache)]
   loss=sum(objective(s,g)*len(g) for s,(_,_,g,_) in zip(own,cache))/sum(len(g) for x,y,g,l in cache)
   emit(checkpoint=ck,loss=loss.item())
   output(ck,own)
   if ck!='best':continue
   output('gold',[c[2] for c in cache]);output('lengths',[torch.tensor(c[3]) for c in cache])
   # All non-gold indices are drawn from other parent videos. Preserve the original
   # gold logit per head and keep row-specific neighbor masks at evaluation.
   bank=torch.cat(keys)
   parent_ids=np.repeat(parents,[len(x) for x in keys])
   rng=np.random.default_rng(2026)
   for rep in range(3):
    cross=[]
    for i,(x,y,g,lens) in enumerate(cache):
     idx=rng.choice(np.flatnonzero(parent_ids!=parents[i]),size=len(x),replace=False)
     ss=scores(bank[torch.as_tensor(idx,device='cuda')],y)
     gg=g[:,None,None].expand(-1,4,1)
     ss.scatter_(2,gg,own[i].gather(2,gg))
     cross.append(ss)
    output('cross'+str(rep),cross)
   for mode in ['full','blank','wrong']:
    vals=[]
    for i,(c,lo,qs,_) in enumerate(rows):
     ys=alt(qs,mode)
     assert len(ys)==len(cache[i][1])+len(qs)
     vals.append(scores(keys[i],ys))
    output(mode,vals);emit(mode=mode)
   # Swap only the target, keeping true history. Evaluate after full caption.
   vals=[]
   for i,(c,lo,qs,_) in enumerate(rows):
    ys=alt(qs,'wrong_target')
    idx=np.cumsum(np.roll(cache[i][3],-1)+1)-1
    vals.append(scores(keys[i],ys[torch.as_tensor(idx,device='cuda')]))
   output('wrong_target',vals)
 emit(finished=True)
evaluate()
