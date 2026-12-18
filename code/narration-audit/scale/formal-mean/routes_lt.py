import torch,traceback,time,lt_test as lt,silu
import torch.nn.functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionMLP as Vision
import triton,triton.language as tl
@triton.jit
def _cast(X,S,Y,N:tl.constexpr):
    i=tl.program_id(0)*4096+tl.arange(0,4096)
    x=tl.load(X+i,i<N,0.).to(tl.float32)
    tl.store(Y+i,x/tl.load(S),i<N)
def quant(x):
    assert x.is_contiguous()
    lo,hi=torch.aminmax(x)
    scale=torch.maximum(-lo,hi).float().clamp_min_(1e-8)/448
    y=torch.empty_like(x,dtype=torch.float8_e4m3fn)
    _cast[(triton.cdiv(x.numel(),4096),)](x,scale,y,x.numel())
    return y,scale
def fp8(self,x):
    if not hasattr(self,'cached_fp'):
        self.cached_fp=[quant(m.weight) for m in (self.gate_proj,self.up_proj,self.down_proj)]
    def mul(a,i):
        v,s=a;w,t=self.cached_fp[i]
        return torch._scaled_mm(v,w.t(),scale_a=s,scale_b=t,out_dtype=x.dtype,use_fast_accum=False)
    q=quant(x.flatten(0,1))
    return mul(quant(silu.multiply(mul(q,0),mul(q,1))),2).view_as(x)
orig=F.linear
sdpa=F.scaled_dot_product_attention
v0=Vision.forward
cache={}
def linear(x,w,b=None,gelu=False):
    m,k=x.numel()//x.size(-1),x.size(-1)
    n=w.shape[0]
    i={(59200,2048,2048):4,(59392,2048,2048):6,(59200,2048,1024):6,(59392,2048,1024):4,(229376,1024,1024):6,(59392,6144,2048):2,(59200,6144,2048):4,(59392,2048,6144):6}.get((m,k,n))
    if gelu:i=0
    if i is None or not x.is_contiguous() or not w.is_contiguous() or w.dtype!=torch.bfloat16:
        assert not gelu
        return orig(x,w,b)
    key=(m,k,n,b.data_ptr() if b is not None else None,gelu)
    if key not in cache:
        p=lt.P()
        count=lt.lib.init(lt.c.byref(p),m,k,n,key[3],gelu,lt.ws.numel())
        assert count>i
        cache[key]=p
    y=x.new_empty(*x.shape[:-1],n)
    assert not lt.lib.run(cache[key],i,x.data_ptr(),w.data_ptr(),y.data_ptr(),lt.ws.data_ptr(),lt.ws.numel(),torch.cuda.current_stream().cuda_stream)
    return y
def fused(self,x):
    return self.linear_fc2(linear(x,self.linear_fc1.weight,self.linear_fc1.bias,True))
def compare(f,rgb,base,assess,fa):
    def att(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,scale=None,enable_gqa=False):
        assert attn_mask is None and not dropout_p
        z=fa(*(y.transpose(1,2) for y in (q,k,v)),causal=is_causal,softmax_scale=scale)
        return (z[0] if isinstance(z,tuple) else z).transpose(1,2)
    def switch(name):
        F.linear=linear if name=='lt' else orig
        F.scaled_dot_product_attention=att if 'fa' in name else sdpa
        Vision.forward=fused if 'gelu' in name else v0
        silu.MLP.forward=fp8 if name=='fp8' else silu.forward
    def timed(name,j):
        switch(name)
        torch.cuda.synchronize();start=time.monotonic()
        y=f(rgb[j])
        torch.cuda.synchronize();dt=time.monotonic()-start
        switch('base')
        print('time',name,j,dt)
        return y
    valid=[]
    for name in ['lt','fa','gelu','fa_gelu','fp8']:
        try:
            for j in range(2):
                y=timed(name,j)
                print('check',name,j,[lt.error(a,b) for a,b in zip(base[j],y)],assess(y))
            valid.append(name)
        except Exception:
            traceback.print_exc();switch('base')
    for j in range(2):
        for name in ['base']+(valid if j==0 else valid[::-1])+['base']:timed(name,j)
    print('done')
