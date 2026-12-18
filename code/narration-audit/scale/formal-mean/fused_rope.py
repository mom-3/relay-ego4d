"""Frozen Qwen3-VL only. Respect separate FP32 vision and BF16 text math."""
import torch,triton
import triton.language as tl
import base
from transformers.models.qwen3_vl import modeling_qwen3_vl as vl
orig_v=base.apply_rotary_pos_emb_vision
orig_t=vl.apply_rotary_pos_emb
@triton.jit
def _rotate(X,C,S,Y,STRIDE:tl.constexpr,H:tl.constexpr,D:tl.constexpr,BF:tl.constexpr):
    row=tl.program_id(0)
    i=tl.arange(0,H*D//2)
    col=i//(D//2)*D+i%(D//2)
    f=row*D+i%(D//2)
    x=tl.load(X+row*STRIDE+col).to(tl.float32)
    y=tl.load(X+row*STRIDE+col+D//2).to(tl.float32)
    c0=tl.load(C+f).to(tl.float32)
    s0=tl.load(S+f).to(tl.float32)
    c1=tl.load(C+f+D//2).to(tl.float32)
    s1=tl.load(S+f+D//2).to(tl.float32)
    if BF:
        u=(x*c0).to(tl.bfloat16).to(tl.float32)-(y*s0).to(tl.bfloat16).to(tl.float32)
        v=(y*c1).to(tl.bfloat16).to(tl.float32)+(x*s1).to(tl.bfloat16).to(tl.float32)
    else:
        u=x*c0-y*s0
        v=y*c1+x*s1
    tl.store(Y+row*H*D+col,u)
    tl.store(Y+row*H*D+col+D//2,v)
def apply(x,c,s,bf):
    t,h,d=x.shape
    assert x.stride()[1:]==(d,1) and x.dtype==torch.bfloat16
    assert c.numel()==s.numel()==t*d and c.is_contiguous() and s.is_contiguous()
    out=torch.empty_like(x,memory_format=torch.contiguous_format)
    _rotate[(t,)](x,c,s,out,x.stride(0),h,d,bf,num_warps=4,enable_fp_fusion=False)
    return out
def vis(q,k,c,s):
    return apply(q,c,s,False),apply(k,c,s,False)
def txt(q,k,c,s,unsqueeze_dim=1):
    assert unsqueeze_dim==1 and c.dtype==s.dtype==torch.bfloat16
    def fn(x):
        b,h,t,d=x.shape
        return apply(x.transpose(1,2).view(b*t,h,d),c,s,True).view(b,t,h,d).transpose(1,2)
    return fn(q),fn(k)
def mode(n):
    base.apply_rotary_pos_emb_vision=vis if n else orig_v
    vl.apply_rotary_pos_emb=txt if n==2 else orig_t
