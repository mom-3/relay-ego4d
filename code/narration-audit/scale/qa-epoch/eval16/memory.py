from model import Model,rms_norm
from base import *

class FrameMemory(Model):
    def __init__(self,init):
        super().__init__()
        del self.temporal_emb,self.head
        if init:
            ck=torch.load('init.pt',weights_only=True,map_location='cpu')
            assert ck['architecture']=='v3_mean_qk' and ck['step']==125504 and ck['queries']==5483176
            params={k:v for k,v in ck['model'].items() if not k.startswith(('temporal_emb','head.'))}
            self.load_state_dict(params,strict=True)
    def project(self,z):
        return rms_norm(self.k_proj(z),self.mem_k_norm),self.v_proj(z)
    def forward(self,h,kv,valid):
        k,v=kv
        b,t,_=h.shape
        q=rms_norm(self.q_proj(rms_norm(h,self.mem_layernorm)).view(b,t,4,1024),self.mem_q_norm)
        s=torch.bmm(q.reshape(b,t*4,1024)/32,k.transpose(1,2)).view(b,t,4,-1)
        s=s.masked_fill(~valid[:,None,None,:],-torch.inf)
        top,idx=s.topk(16,dim=-1,sorted=False)
        prob=top.float().softmax(-1)
        a=torch.zeros_like(s).scatter_(-1,idx,prob.to(s.dtype))
        mixed=torch.bmm(a.flatten(1,2),v).view(b,t,1024)
        delta=self.o_proj(mixed)
        self.selected=(idx,prob)
        return delta,s

def install(reader):
    # Native Qwen3-VL text block, preserving the cache API and both residuals.
    layer=reader.model.language_model.layers[26]
    def forward(hidden_states,position_embeddings,attention_mask=None,position_ids=None,cache=None,use_cache=False,**kwargs):
        x,_=layer.self_attn(hidden_states=layer.input_layernorm(hidden_states),
            attention_mask=attention_mask,position_ids=position_ids,cache=cache,
            use_cache=use_cache,position_embeddings=position_embeddings,**kwargs)
        h=hidden_states+x
        if layer.read is not None:h=layer.read(h)
        return h+layer.mlp(layer.post_attention_layernorm(h))
    layer.read=None
    layer.forward=forward
    return layer

def masks(rows):
    n=max(r['loc'][2] for r in rows)
    mask=np.zeros((3,len(rows),n),dtype=np.bool_)
    for b,r in enumerate(rows):
        m=r['loc'][2]
        mask[0,b,:m]=True
        for g in r['gold_chunk_ids']:
            assert 0<=g<m
            mask[1,b,g]=True
            mask[2,b,max(0,g-1):min(g+2,m)]=True
    mask[2]&=~mask[1]
    return torch.from_numpy(mask).cuda(non_blocking=True)

def indices(rows):
    # Only states immediately before a target token are supervised.
    targets=[];row=[];pos=[];start=[]
    for i,r in enumerate(rows):
        start.append(len(targets))
        targets.extend(r['y'])
        row.extend([i]*len(r['y']))
        pos.extend(range(len(r['p'])-1,r['n']-1))
    return [torch.tensor(a,dtype=torch.long,pin_memory=True).cuda(non_blocking=True) for a in (row,pos,targets,start)]

def access(scores,b,t,gold,ignore,valid):
    # Sum probabilities of every annotated frame; ignore non-gold neighbors in loss only.
    raw=scores[b,t].float().unflatten(-1,(-1,8))
    # Avoid undefined backward of logsumexp on all-masked padding.
    logits=raw.masked_fill(~valid[b,None,:,None],0).logsumexp(-1).masked_fill(~valid[b,None,:],-torch.inf)
    pos=gold[b,None,:]
    neg_mask=ignore[b,None,:]
    loss=(logits.masked_fill(neg_mask,-torch.inf).logsumexp(-1)-
          logits.masked_fill(~pos,-torch.inf).logsumexp(-1))
    return loss.mean(-1),logits.detach()
