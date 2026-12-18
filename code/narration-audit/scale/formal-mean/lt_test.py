from test_fa import *
import ctypes as c
P=c.c_void_p
I=c.c_int
S=c.c_size_t
lib=c.CDLL('./tune_lt.so')
lib.init.argtypes=[c.POINTER(P),I,I,I,P,I,S]
lib.run.argtypes=[P,I,P,P,P,P,S,P]
ws=torch.empty(64<<20,device='cuda',dtype=torch.uint8)
def make(x,w,b,gelu):
    m,k=x.shape;n=w.size(0)
    p=P()
    count=lib.init(c.byref(p),m,k,n,b.data_ptr() if b is not None else None,gelu,ws.numel())
    y=x.new_empty(m,n)
    def run(i):
        rc=lib.run(p,i,x.data_ptr(),w.data_ptr(),y.data_ptr(),ws.data_ptr(),ws.numel(),torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        return y
    return count,run
def test(m,k,n,bias,gelu=False):
    x=torch.randn(m,k,**opts)
    w=torch.randn(n,k,**opts)/k**.5
    b=torch.randn(n,**opts)*.02 if bias else None
    def base():
        v=F.linear(x,w,b)
        return F.gelu(v,approximate='tanh') if gelu else v
    ref=base()
    count,run=make(x,w,b,gelu)
    cand=[]
    for i in range(count):
        try:y=run(i)
        except RuntimeError:continue
        eq=torch.equal(ref,y)
        if eq or gelu:cand.append((i,eq))
    print('shape',m,k,n,gelu,'valid',len(cand),'of',count)
    if not cand:return
    fns=[base]+[lambda i=i:run(i) for i,_ in cand]
    a=bench(fns,4)
    best=sorted(range(1,len(a)),key=a.__getitem__)[:3]
    b2=bench([base]+[fns[i] for i in best],24)
    result=[(cand[j-1][0],b2[i+1],error(ref,fns[j]())) for i,j in enumerate(best)]
    print('result',m,k,n,gelu,b2[0],result)
if __name__=='__main__':
    for m in (59200,59392):
        for k,n in [(2048,6144),(6144,2048),(2048,2048),(2048,1024)]:test(m,k,n,False)
    for k,n in [(1024,4096),(4096,1024),(1024,3072),(1024,1024)]:test(229376,k,n,True)
    test(229376,1024,4096,True,True)
