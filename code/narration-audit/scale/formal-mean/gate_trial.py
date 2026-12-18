import torch,time
import silu
from cg import pair
def run(enc,batches,bases,exclusive):
    x=torch.arange(65536,device='cuda').to(torch.int16).view(torch.bfloat16)
    y=torch.ones_like(x)
    a,b=torch.nn.functional.silu(x),silu.multiply(x,y)
    ok=((a==b)|(a.isnan()&b.isnan()))
    print('bf16 unit mismatches',(~ok).sum().item())
    if not ok.all():return
    f=pair(enc,True)
    def sync():
        torch.cuda.synchronize();return time.time()
    silu.activate(True)
    for x,base in zip(batches,bases):
        out=f(x.cuda())
        q=[torch.equal(a,b) for a,b in zip(base,out)]
        print('parity',q)
        if not all(q):return
    with exclusive():
        for flag in [False,True,True,False]:
            silu.activate(flag)
            times=[]
            for x in batches:
                start=sync()
                f(x.cuda(non_blocking=True))
                times.append(sync()-start)
            print('gate',flag,times)
    print('finished')
