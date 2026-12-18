"""V3 frame keys, spatial values, and native differentiable top-16 read."""
from base import *
B=64
dev='cuda'
ii=torch.arange(B,device=dev)
frame_ids=torch.arange(8,device=dev)
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.k_proj=nn.Linear(2048,1024,bias=False)
        self.v_proj=nn.Linear(2048,256,bias=False)
        self.q_proj=nn.Linear(2048,4096,bias=False)
        self.mem_layernorm=nn.Parameter(torch.ones(2048))
        self.mem_q_norm=nn.Parameter(torch.ones(1024))
        self.mem_k_norm=nn.Parameter(torch.ones(1024))
        self.o_proj=nn.Linear(1024,2048,bias=False)
        nn.init.zeros_(self.o_proj.weight)
        self.temporal_emb=nn.Parameter(torch.randn(8,2048)*.02)
        self.head=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,2048),nn.GELU(),nn.Linear(2048,2048))
    def write(self,bank):
        z,k,_=bank[:3]
        keys=rms_norm(self.k_proj(k.reshape(-1,2048)),self.mem_k_norm)
        values=self.v_proj(z.reshape(-1,112,2048))
        target=bank[3] if len(bank)==4 else F.normalize(z.detach().float(),dim=-1)
        return keys,values,target
    def forward(self,bank,j,kv=None):
        k,v,target=self.write(bank) if kv is None else kv
        B=len(j)
        ii=torch.arange(B,device=dev)
        h=bank[2][ii,j]
        q=self.q_proj(rms_norm(h,self.mem_layernorm)).view(B,4,1024)
        q=rms_norm(q,self.mem_q_norm)
        s=F.linear(q/32,k)
        logits=s.float().view(B,4,B,8).logsumexp(-1)
        access=F.cross_entropy(logits.flatten(0,1),ii.repeat_interleave(4))
        top,idx=s.topk(16,dim=-1,sorted=False)
        a=torch.zeros_like(s).scatter_(-1,idx,top.float().softmax(-1).to(s.dtype))
        mixed=(a.reshape(B*4,B*8)@v.flatten(1)).view(B,4,112,256)
        out=self.o_proj(mixed.transpose(1,2).reshape(B,112,1024))
        pred=self.head(out[:,None]+self.temporal_emb.to(out.dtype)[None,:,None,:])
        cosine=1-(F.normalize(pred.float(),dim=-1)*target).sum(-1)
        keep=(frame_ids!=j[:,None])
        rec=(cosine.mean(-1)*keep).sum()/(B*7)
        return rec+.1*access,rec,access,s.detach()
