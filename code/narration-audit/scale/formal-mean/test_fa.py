import torch,statistics as st
from torch.nn import functional as F
torch.manual_seed(37)
torch.cuda.set_per_process_memory_fraction(.32)
torch.set_grad_enabled(False)
opts=dict(device='cuda',dtype=torch.bfloat16)
def bench(fs,reps):
    out=[[] for f in fs]
    for i in [*range(len(fs)),*reversed(range(len(fs)))]:
        f=fs[i]
        f()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):f()
        b.record();b.synchronize()
        out[i].append(a.elapsed_time(b)/reps)
    return [round(st.mean(t),4) for t in out]
def error(a,b):
    return [torch.equal(a,b),float((a-b).abs().max()),float((a.float()-b.float()).norm()/a.float().norm())]
if __name__=='__main__':
    from getfa import get
    fa=get().flash_attn_func
    for b,l,h,g,d in [(512,448,16,16,64),(64,925,16,8,128),(512,116,16,8,128)]:
        q,k,v=[torch.randn(b,l,nh,d,**opts) for nh in (h,g,g)]
        if h==g:
            v=torch.randn(b,l,3,h,d,**opts)[:,:,2]
        def base():return F.scaled_dot_product_attention(*(x.transpose(1,2) for x in (q,k,v)),is_causal=h!=g,enable_gqa=h!=g).transpose(1,2)
        def alt():
            z=fa(q,k,v,causal=h!=g)
            return z[0] if isinstance(z,tuple) else z
        print(l,error(base(),alt()),bench([base,alt],64))
