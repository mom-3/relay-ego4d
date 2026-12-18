from base import *
import sys, fast
B=64
dev='cuda'
ii=torch.arange(B,device=dev)
group=torch.arange(4,device=dev)
x,ys,j0=torch.load('all.pt',map_location=dev,weights_only=True)
target=F.normalize(x.float().reshape(B,4,112,2048),dim=-1)
flat=x.reshape(-1,8,2048).transpose(1,2).contiguous().view(-1,16384)
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.mem=VideoMemoryModule()
        nn.init.normal_(self.mem.o_proj.weight,std=.005)
        self.temporal=nn.Parameter(torch.randn(4,2048)*.02)
        self.frame=nn.Embedding(8,2048)
        nn.init.normal_(self.frame.weight,std=.02)
        self.head=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,2048),nn.GELU(),nn.Linear(2048,2048))
    def forward(self,j,mode):
        mem=self.mem
        conv=mem.embed_conv
        pool=F.linear(flat,conv.weight.flatten(1),conv.bias)
        k=rms_norm(mem.k_proj(pool),mem.mem_k_norm)
        v=mem.v_proj(pool)
        q=ys[ii,j]
        s=mem.score_slots(q,k)
        # exact dense log mass, all neighbors included
        scores=s.view(B,112,4,B,56)
        gold=scores.permute(0,3,1,2,4)[ii,ii]
        access=(s.float().logsumexp(-1)-gold.float().logsumexp(-1)).mean()
        if mode=='ref':
            vals,idx=s.topk(64,dim=-1,sorted=False)
            with torch.autocast('cuda',enabled=False):
                probs=vals.float().softmax(-1).to(s.dtype).float()
                values=v.float()
                mix=(values[idx]*probs.unsqueeze(-1)).sum(-2)
            r=mem.o_proj(mix.flatten(-2))
        elif mode=='gather':
            r=mem.read_scores(s,v)[0]
        else:
            vals,idx=s.topk(64,dim=-1,sorted=False)
            probs=vals.softmax(-1).to(s.dtype)
            att=torch.zeros_like(s).scatter_(-1,idx,probs)
            r=mem.o_proj((att@v).flatten(-2))
        h=r[:,None]+self.temporal.to(r.dtype)[None,:,None]+self.frame(j).to(r.dtype)[:,None,None]
        pred=self.head(h)
        per=1-(F.normalize(pred.float(),dim=-1)*target).sum(-1).mean(-1)
        rec=(per*(group!=j[:,None]//2)).sum()/(B*3)
        return rec+.1*access,rec.detach(),access.detach(),s.detach()
net=Model().cuda()
params=list(net.parameters())
opt=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.95),weight_decay=.01,fused=True,capturable=True)
def step(j,mode='scatter',update=True):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        loss,rec,acc,s=net(j,mode)
    loss.backward()
    if update:
        opt.step()
    return rec,acc,s
@torch.no_grad()
def report(tag,out):
    rec,acc,s=out
    p=s.float().softmax(-1).view(B,112,4,B,56).sum(-1).mean((1,2))
    rank=p.argsort(-1,descending=True)
    r1=(rank[:,0]==ii).sum().item()
    r5=(rank[:,:5]==ii[:,None]).sum().item()
    print(json.dumps(dict(step=tag,rec=rec.item(),access=acc.item(),R1=r1,R5=r5,gold_mass=p.diag().mean().item())))
def check():
    for name,p in net.named_parameters():
        n=p.grad.norm().item()
        print('grad',name,n)
        assert math.isfinite(n) and n>0
def bench(label,fn,n=20):
    for _ in range(4): fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events=[torch.cuda.Event(enable_timing=True) for _ in range(n+1)]
    events[0].record()
    for e in events[1:]:
        fn()
        e.record()
    torch.cuda.synchronize()
    times=[a.elapsed_time(b) for a,b in zip(events,events[1:])]
    print(label,'ms median,p90',np.percentile(times,[50,90]),'GB',torch.cuda.max_memory_allocated()/1e9)
if __name__!='__main__':
    pass
elif 'ref' in sys.argv:
    a=step(j0,'ref',False)
    grad=[p.grad.clone() for p in params]
    b=step(j0,'scatter',False)
    print('fp32 vs scatter',a[:2],b[:2])
    for (name,p),g in zip(net.named_parameters(),grad):
        print('ref',name,g.norm().item(),p.grad.norm().item(),F.cosine_similarity(g.flatten(),p.grad.flatten(),dim=0).item(),(p.grad-g).norm().item()/g.norm().item())
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        loss,rec,acc,s=net(j0,'scatter')
    loss.backward()
    check()
elif 'bench' in sys.argv:
    a=step(j0,'gather',False)
    grad=[p.grad.clone() for p in params]
    b=step(j0,'scatter',False)
    print('compare',a[:2],b[:2],max(((p.grad-g).norm()/g.norm()).item() for p,g in zip(params,grad)))
    for (name,p),g in zip(net.named_parameters(),grad):
        print('ab',name,g.norm().item(),p.grad.norm().item(),F.cosine_similarity(g.flatten(),p.grad.flatten(),dim=0).item())
    del grad,a,b
    bench('gather',lambda:step(j0,'gather'),10)
    bench('scatter',lambda:step(j0))
    with torch.cuda.stream(torch.cuda.Stream()):
        for _ in range(4):step(j0)
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result=step(j0)
    bench('graph',graph.replay,60)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(4):step(j0)
        torch.cuda.synchronize()
    fast.report(prof,'scatter')
else:
    torch.manual_seed(420)
    fixed='fixed' in sys.argv
    for t in range(401):
        j=j0 if fixed else torch.randint(8,(B,),device=dev)
        out=step(j,update=t<400)
        if t==0: check()
        if t in (0,1,5,10,20) or t%25==0:report(t,out)
    check()
    for f in range(8):report('frame'+str(f),step(torch.full_like(j0,f),update=False))
