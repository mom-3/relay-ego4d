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
mem=FrameMemory(1).eval()
rand=FrameMemory(0).eval()
def measure(m,q,k):
 with torch.autocast('cpu',dtype=torch.bfloat16):
    Q=rms_norm(m.q_proj(rms_norm(q,m.mem_layernorm)).view(-1,4,1024),m.mem_q_norm)
    K=rms_norm(m.k_proj(k),m.mem_k_norm)
    s=F.linear(Q/32,K).float()
 assert torch.isfinite(s).all()
 n,H,L=s.shape
 s[torch.arange(n),:,torch.arange(n)]=-torch.inf
 a,b=torch.triu_indices(4,4,1)
 def pair(x):return (x[:,a]==x[:,b]).float().mean().item()
 p=s.softmax(-1).reshape(n,H,-1,8).sum(-1)
 top,ix=s.topk(16,-1)
 sparse=torch.zeros_like(s).scatter_(-1,ix,top.softmax(-1))
 hit=p.argmax(-1)==torch.arange(n)[:,None]//8

 ensemble=p.mean(1).argmax(-1)
 gold=torch.arange(n)//8
 avgQ=rms_norm(F.linear(rms_norm(q.float(),m.mem_layernorm),m.q_proj.weight.reshape(4,1024,2048).mean(0)),m.mem_q_norm)
 avgP=F.linear(avgQ/32,K.float()).softmax(-1).view(n,-1,8).sum(-1).argmax(-1)
 print('ensemble,individual,meanQ', (ensemble==gold).float().mean().item(),hit.float().mean(0).tolist(), (avgP==gold).float().mean().item())
 print('all 4 top-1 chunk same',(p.argmax(-1)==p.argmax(-1)[:,:1]).all(-1).float().mean().item())
 print('all 4 top-1 frame same',(ix[:,:,0]==ix[:,0:1,0]).all(-1).float().mean().item())
 print('mean cos Q',(F.normalize(Q.float(),dim=-1)[:,a]*F.normalize(Q.float(),dim=-1)[:,b]).sum(-1).mean(0).tolist())
 print('mean cos attention',(F.normalize(sparse,dim=-1)[:,a]*F.normalize(sparse,dim=-1)[:,b]).sum(-1).mean(0).tolist())
 both=hit[:,a]&hit[:,b]
 best=ix[:,:,0]
 print('joint correct count',both.sum().item(),'conditional same frame',(best[:,a]==best[:,b])[both].float().mean().item())
 print('pairwise chunk',(p[:,a].argmax(-1)==p[:,b].argmax(-1)).float().mean(0).tolist())
 print('pairwise overlap',torch.minimum(sparse[:,a],sparse[:,b]).sum(-1).mean(0).tolist())
 print('pairwise top1 frame',(best[:,a]==best[:,b]).float().mean(0).tolist())
 print('pairwise top16 count',(ix[:,a,:,None]==ix[:,b,None,:]).any(-1).float().sum(-1).mean(0).tolist())
 print('mean overlap',torch.minimum(sparse[:,a],sparse[:,b]).sum(-1).mean().item())
 print('mean distinct frames',torch.stack([torch.unique(j).numel()*torch.ones(1) for j in ix]).mean().item())
 print('fraction one head', (hit.sum(1)==1).float().mean().item(),'all hit',hit.all(1).float().mean().item())
 print('top1 same chunk within gold by oracle')
 pos=s.reshape(n,4,64,8)[torch.arange(n),:,torch.arange(n)//8,:]
 print(pair(pos.argmax(-1)))
for start,n in locs[:2]:
 if not Path(f'heads-{start}.pt').exists():continue
 q,k=torch.load(f'heads-{start}.pt',map_location='cpu',weights_only=True)
 print(start)
 measure(mem,q,k)
