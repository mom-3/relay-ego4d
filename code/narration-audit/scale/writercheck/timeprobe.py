rt=AutoProcessor.from_pretrained(rid).tokenizer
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
mem.load_state_dict(torch.load('best.pt',weights_only=True,map_location='cpu')['mem'])
def project(x):
 conv=mem.embed_conv
 pool=F.linear(x.view(-1,16384),conv.weight.view(2048,-1),conv.bias)
 keys=rms_norm(mem.k_proj(pool),mem.mem_k_norm)
 return keys.reshape(len(x),S,-1)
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
out={k:{} for k in ('full','last','blank')}
over=[]
with torch.autocast('cuda',dtype=torch.bfloat16):
 for i,(c,lo,qs,_) in enumerate(rows):
  keys=project(visual[i].view(-1,56,8,2048).transpose(2,3).contiguous().view(-1,56,16384))
  end=np.cumsum([len(rt.encode(t,add_special_tokens=False))+1 for _,_,t in qs])-1
  f=alt(qs,'full'); b=alt(qs,'blank')
  for name,y in [('full',f[end]),('last',f[end-1]),('blank',b[end])]:
   s=mem.score_slots(y,keys.flatten(0,1)).float().view(len(qs),4,len(keys),4,14)
   out[name][str(i)]=torch.stack([s.logsumexp(-1),s.amax(-1),(2*s).logsumexp(-1)],-1).cpu().numpy()
   if name=='last':
    idx=s.flatten(2).topk(64,-1).indices
    over.append(torch.stack([(idx[:,a,:,None]==idx[:,b,None,:]).any(-1).float().mean(-1) for a in range(4) for b in range(a)]).cpu().numpy())
  if i%40==0:emit(temporal=i)
for name,v in out.items():np.savez('time-'+name+'.npz',**v)
np.save('over.npy',np.concatenate(over,axis=1))
emit(temporal='done')
