from cached_model import *
import time,statistics
torch.cuda.set_per_process_memory_fraction(.12)
m=Model().cuda()
m.load_state_dict(torch.load('states/step045056.pt',weights_only=True,map_location='cpu')['model'])
def sync():
    torch.cuda.synchronize();return time.perf_counter()
for n in [40,64]:
    z=torch.randn(n,8,112,2048,dtype=torch.bfloat16,device=dev)
    bank=(z,z.mean(2),torch.randn(n,8,2048,dtype=torch.bfloat16,device=dev))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        c=(*bank,F.normalize(z.float(),dim=-1))
        idx=ii[:n]%8
        for b in [bank,c]:
            report=torch._dynamo.explain(m)(b,idx)
            print('dynamo n, cached, graphs, breaks',n,len(b)==4,report.graph_count,report.graph_break_count,report.break_reasons)
    def backward(b):
        m.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):loss=m(b,idx)[0]
        loss.backward()
        return [loss.detach()]+[p.grad for p in m.parameters()]
    a=backward(bank)
    b=backward(c)
    assert all(torch.equal(x,y) for x,y in zip(a,b))
    print('loss and grad exact',n)
    for flag in [0,1,1,0]:
        t=sync()
        for _ in range(4):
            b=(*bank,F.normalize(z.float(),dim=-1)) if flag else bank
            for j in range(8):backward(b)
        print('ms',n,flag,(sync()-t)*1000/32)
