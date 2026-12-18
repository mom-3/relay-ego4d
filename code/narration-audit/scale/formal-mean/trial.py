from stream import *
import exact_rms as norm
def sync():
    torch.cuda.synchronize()
    return time.time()
@torch.no_grad()
def run(enc,batch,exclusive):
    ds=[]
    for d in (128,2048):
        x=torch.randn(2**24//d,d,dtype=torch.bfloat16,device='cuda')
        w=torch.randn(d,dtype=torch.bfloat16,device='cuda')
        y=(x.float()*torch.rsqrt(x.float().pow(2).mean(-1,True)+1e-6)).bfloat16()*w
        z=norm.compute(x,w,1e-6)
        print('unit',d,(z!=y).sum().item(),(z-y).abs().max().item())
        if torch.equal(z,y):ds.append(d)
    if not ds:return
    alt=unpack(17)[512:1024]
    for sample in [batch,alt]:
        norm.setdims([])
        base=enc(sample)
        norm.setdims(ds)
        test=enc(sample)
        chk=[(torch.equal(a,b),(a-b).abs().max().item()) for a,b in zip(base,test)]
        print('match',ds,chk)
        if not all(c[0] for c in chk):return
    with exclusive():
        for m in [[],ds,ds,[]]:
            norm.setdims(m)
            start=sync()
            enc(batch)
            middle=sync()
            enc(alt)
            stop=sync()
            print('test',m,start,middle-start,stop-middle)
    print('done',ds)
