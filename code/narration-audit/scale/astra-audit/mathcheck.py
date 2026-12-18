"""Validate production tensors/objective and inspect checkpoint movement. Pure CPU."""
import torch, ast, math,json
import numpy as np
from pathlib import Path
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(3)
S=Path(__file__).resolve().parents[1]
module=S.parent/'pretrain/video_memory/phase4_v2_gradcache_train.py'
def extract(file,names):
 tree=ast.parse(file.read_text())
 for node in tree.body:
  if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in names:
   code=ast.unparse(node).replace("device='cuda'","device='cpu'")
   exec(code,globals())
extract(module,{'VideoMemoryModule','rms_norm'})
extract(S/'train.py',{'score','objective'})
class Ck:
 def __init__(self,filename):
  raw=torch.load(S/filename,weights_only=True,map_location='cpu')
  self.state=raw['mem']
  print(filename,'step',raw['step'])
best=Ck('best.pt').state
partial=Ck('partial.pt').state
torch.manual_seed(372112)
mem=VideoMemoryModule()
init={k:w.clone() for k,w in mem.state_dict().items()}
assert torch.equal(init['v_proj.weight'],best['v_proj.weight'])
print('parameter movement vs initialized with production seed, train progress vs step 8k')
for key,w in best.items():
 p=partial[key]
 print(key,'norm, delta_init, delta_8k',np.round([w.norm().item(),(w-init[key]).norm().item(),(w-p).norm().item()],4))
def corr(x):
 a=x.flatten(1);a=F.normalize(a)
 return (a@a.T)[torch.triu(torch.ones(len(a),len(a)),diagonal=1).bool()].mean().item()
for name,st in [('init',init),('partial',partial),('best',best)]:
 q=st['q_proj.weight'].view(4,-1);c=st['embed_conv.weight'].movedim(2,0)
 print(name,'q_head_corr, spatial_kernel_offset_corr',corr(q),corr(c))
 if name!='init':
  print(name,'updates q/kernel corr',corr(q-init['q_proj.weight'].view(4,-1)),corr(c-init['embed_conv.weight'].movedim(2,0)))
mem.load_state_dict(best);mem.requires_grad_(False)
C,S,T=5,56,13
x=torch.randn(C,S*8,2048,requires_grad=True)
y=torch.randn(T,2048,requires_grad=True)
g=torch.arange(T)%C
xx=x.reshape(C,S,8,2048).transpose(2,3).contiguous().view(C,S,-1)
s=score(xx,y)
loss=objective(s,g)
A,B=torch.autograd.grad(loss,(x,y))
keys,values=mem.project_chunks(x)
slot_logits=mem.score_slots(y,keys)
gold=(g[:,None]==torch.arange(C)).repeat_interleave(S,1)
mask=((g[:,None]-torch.arange(C)).abs()==1).repeat_interleave(S,1)
real=mem.access_from_scores(slot_logits.unsqueeze(1),gold,(torch.arange(T),torch.zeros(T,dtype=torch.long)),mask)
a,b=torch.autograd.grad(real,(x,y))
print('vs production slot access: loss difference',abs(loss.item()-real.item()),'max abs score diff', (s-slot_logits.view(T,4,C,S).logsumexp(-1)).abs().max().item(),'relative gradient error X,Y',((a-A).norm()/a.norm()).item(),((b-B).norm()/b.norm()).item())
assert torch.allclose(loss,real) and torch.allclose(A,a,atol=1e-7) and torch.allclose(B,b,atol=1e-7)
