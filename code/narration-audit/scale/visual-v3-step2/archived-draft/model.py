"""V3: 8 independently encoded images, one contextual key and 112 values per frame."""
from base import *
B=64
dev='cuda'
ii=torch.arange(B,device=dev)
frames=torch.arange(8,device=dev)
D=2048
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln=nn.LayerNorm(D)
        self.qkv=nn.Linear(D,3*D,bias=False)
        self.out=nn.Linear(D,D,bias=False)
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,4096),nn.GELU(),nn.Linear(4096,D))
        phase=torch.outer(torch.arange(8).repeat_interleave(112).float(),10000.**(-torch.arange(64).float()/64))
        self.register_buffer('cos',phase.cos().bfloat16(),persistent=False)
        self.register_buffer('sin',phase.sin().bfloat16(),persistent=False)
    def rotate(self,x):
        a,b=x.chunk(2,-1)
        return torch.cat((a*self.cos-b*self.sin,b*self.cos+a*self.sin),-1)
    def forward(self,x):
        n=x.size(0)
        q,k,v=self.qkv(self.ln(x)).view(n,896,3,16,128).permute(2,0,3,1,4).unbind(0)
        y=F.scaled_dot_product_attention(self.rotate(q),self.rotate(k),v,is_causal=False)
        x=x+self.out(y.transpose(1,2).reshape(n,896,D))
        return x+self.ff(x)
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal=nn.Sequential(Block(),Block(),nn.LayerNorm(D))
        self.k_proj=nn.Linear(D,1024,bias=False)
        self.v_proj=nn.Linear(D,256,bias=False)
        self.q_proj=nn.Linear(D,4096,bias=False)
        self.q_input=nn.LayerNorm(D)
        self.q_gain=nn.Parameter(torch.ones(1024))
        self.k_gain=nn.Parameter(torch.ones(1024))
        self.o_proj=nn.Linear(4*256,D,bias=False)
        nn.init.normal_(self.o_proj.weight,std=.005)
        self.head=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,1024))
        self.output=nn.Sequential(nn.GELU(),nn.Linear(1024,D))
        self.target_pos=nn.Parameter(torch.randn(8,1024)*.02)
        self.query_pos=nn.Embedding(8,1024)
        nn.init.normal_(self.query_pos.weight,std=.02)
    def write(self,x):
        h=self.temporal(x.reshape(-1,896,D)).view(-1,112,D)
        k=rms_norm(self.k_proj(h.mean(1)),self.k_gain)
        return k,self.v_proj(h)
    def read(self,kv,y,j):
        k,v=kv
        q=rms_norm(self.q_proj(self.q_input(y[ii,j])).view(B,4,1024),self.q_gain)
        scores=F.linear(q/32,k)
        logits=scores.float().view(B,4,B,8).logsumexp(-1)
        access=F.cross_entropy(logits.flatten(0,1),ii.repeat_interleave(4))
        top,idx=scores.topk(16,dim=-1,sorted=False)
        a=torch.zeros_like(scores).scatter_(-1,idx,top.float().softmax(-1).to(scores.dtype))
        mix=(a.reshape(B*4,-1)@v.flatten(1)).view(B,4,112,256)
        out=self.o_proj(mix.transpose(1,2).reshape(B,112,1024))
        return out,access,scores
    def predict(self,out,j):
        h=self.head(out)
        pos=self.query_pos(j)[:,None]+self.target_pos[None]
        return self.output(h[:,None]+pos.to(h.dtype)[:,:,None,:])
    def forward(self,bank,j,kv=None):
        x,y=bank
        if kv is None:kv=self.write(x)
        out,acc,s=self.read(kv,y,j)
        pred=self.predict(out,j)
        target=F.normalize(x.detach().float(),dim=-1)
        per=1-(F.normalize(pred.float(),dim=-1)*target).sum(-1).mean(-1)
        rec=(per*(frames!=j[:,None])).sum()/(B*7)
        return rec,acc,s
