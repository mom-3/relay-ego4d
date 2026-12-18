import torch, torch.nn.functional as F
torch.manual_seed(12)
torch.set_num_threads(2)
s=open('train.py').read()
exec(s[s.index('def objective'):s.index('@torch.no_grad()\ndef validate')].replace("device='cuda'","device='cpu'"))
for C in (4,17,64):
 raw=torch.randn(83,4,C,56,requires_grad=True)
 g=torch.randint(C,(len(raw),))
 a=objective(raw.logsumexp(-1),g)
 dist=(torch.arange(C)-g[:,None]).abs()
 lp=raw.masked_fill((dist==1)[:,None,:,None],-torch.inf).flatten(2).log_softmax(-1)
 b=-torch.logsumexp(lp.view_as(raw).masked_fill((dist!=0)[:,None,:,None],-torch.inf).flatten(2),-1).mean()
 grads=[torch.autograd.grad(v,raw)[0] for v in (a,b)]
 print(C,a.item(),b.item(),(grads[0]-grads[1]).abs().max().item())
 torch.testing.assert_close(a,b);torch.testing.assert_close(*grads,atol=1e-8,rtol=1e-5)
