from base import *
import sys, fast
B=64
dev='cuda'
ii=torch.arange(B,device=dev)
group=torch.arange(4,device=dev)
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.mem=VideoMemoryModule()
        nn.init.normal_(self.mem.o_proj.weight,std=.005)
        self.temporal=nn.Parameter(torch.randn(4,2048)*.02)
        self.frame=nn.Embedding(8,2048)
        nn.init.normal_(self.frame.weight,std=.02)
        self.head=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,2048),nn.GELU(),nn.Linear(2048,2048))
    def forward(self,bank,j):
        x,ys=bank
        flat=x.reshape(-1,8,2048).transpose(1,2).contiguous().view(-1,16384)
        target=F.normalize(x.float().reshape(B,4,112,2048),dim=-1)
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
        vals,idx=s.topk(64,dim=-1,sorted=False)
        probs=vals.softmax(-1).to(s.dtype)
        att=torch.zeros_like(s).scatter_(-1,idx,probs)
        r=mem.o_proj((att@v).flatten(-2))
        h=r[:,None]+self.temporal.to(r.dtype)[None,:,None]+self.frame(j).to(r.dtype)[:,None,None]
        pred=self.head(h)
        per=1-(F.normalize(pred.float(),dim=-1)*target).sum(-1).mean(-1)
        rec=(per*(group!=j[:,None]//2)).sum()/(B*3)
        return rec+.1*access,rec.detach(),access.detach(),s.detach()
