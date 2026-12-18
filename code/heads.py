import torch,types,sys
from pathlib import Path
torch.Tensor.cuda=lambda self,*a,**kw:self
torch.nn.Module.cuda=lambda self,*a,**kw:self
m=types.ModuleType('model')
sys.modules['model']=m
exec(Path('model.py').read_text().replace("dev='cuda'","dev='cpu'"),m.__dict__)
for name in ('encoder','writer'):
 m=types.ModuleType(name);sys.modules[name]=m
 src=Path(name+'.py').read_text().replace("device='cuda'","device='cpu'").replace('pin_memory=True','pin_memory=False').replace(".to('cuda')",".to('cpu')")
 exec(src,m.__dict__)
import writer
from memory import *
import writer,encoder
torch.set_num_threads(7)
torch.set_grad_enabled(False)
data=json.load(open('plan.json'))
writer.start_io(data['total'])
locs=sorted(set(tuple(r['loc']) for r in data['val'] if r['loc'][1]>=64),key=lambda x:x[1])
print('banks',locs[:5])
kw=dict(dtype=torch.bfloat16,attn_implementation='sdpa')
wid='./Qwen3-VL-Embedding-2B';rid='./Qwen3-VL-2B-Thinking'
w=AutoModel.from_pretrained(wid,**kw).eval()
r=Qwen3VLForConditionalGeneration.from_pretrained(rid,**kw).eval()
layers,tap=configure_training_reader(r)
layers.stop_after=27
bucket=[]
def capture(h):
 bucket.append(h);return h
tap._mem_after_attn_fn=capture
mem=FrameMemory(1).eval()
rand=FrameMemory(0).eval()
def measure(m,q,k):
 with torch.autocast('cpu',dtype=torch.bfloat16):
    Q=rms_norm(m.q_proj(rms_norm(q,m.mem_layernorm)).view(-1,4,1024),m.mem_q_norm)
    K=rms_norm(m.k_proj(k),m.mem_k_norm)
    s=F.linear(Q/32,K).float()
 assert torch.isfinite(s).all()
 n,H,L=s.shape
 a,b=torch.triu_indices(4,4,1)
 def pair(x):return (x[:,a]==x[:,b]).float().mean().item()
 p=s.softmax(-1).reshape(n,H,-1,8).sum(-1)
 top,ix=s.topk(16,-1)
 sparse=torch.zeros_like(s).scatter_(-1,ix,top.softmax(-1))
 hit=p.argmax(-1)==torch.arange(n)[:,None]//8
 print(json.dumps(dict(n=n,per_head_hit=hit.float().mean(0).tolist(),ensemble_hit=(p.mean(1).argmax(-1)==torch.arange(n)//8).float().mean().item(),same_chunk=pair(p.argmax(-1)),same_frame=pair(ix[:,:,0]),top16_intersection=(ix[:,a,:,None]==ix[:,b,None,:]).any(-1).float().mean().item(),weight_overlap=torch.minimum(sparse[:,a],sparse[:,b]).sum(-1).mean().item(),all_same_frame=(ix[:,:,0]==ix[:,0:1,0]).all(1).float().mean().item())),flush=True)
for start,n in locs[:2]:
 rgb=writer.decode([(start,64)])
 wb,wm,_=encoder.template(AutoProcessor.from_pretrained(wid),rgb[:64].numpy(),8)
 rb,rm,_=encoder.template(AutoProcessor.from_pretrained(rid),rgb[:64].numpy(),1)
 qs=[];ks=[]
 for i,x in enumerate(rgb.split(64)):
    pix=encoder.pixels(x)
    wb['pixel_values']=pix
    h=w(**wb,use_cache=False).last_hidden_state
    ks.append(h.index_select(1,wm).view(64,112,2048).mean(1))
    rb['pixel_values']=pix
    r.model(**rb,use_cache=False)
    qs.append(bucket.pop().index_select(1,rm).mean(1))
    print('tile',i,time.time(),flush=True)
 q,k=map(torch.cat,(qs,ks))
 torch.save((q,k),f'heads-{start}.pt')
 for label,m in [('pretrained',mem),('scratch',rand)]:
    print(start,label,flush=True)
    measure(m,q,k)
