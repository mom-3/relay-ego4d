import torch,time,traceback
from cg import pair,capture
def check(ref,curr):
    x=[(torch.equal(a,b),(a-b).abs().max().item()) for a,b in zip(ref,curr)]
    print('parity',x)
    return all(s for s,_ in x)
def run(enc,batches,bases,exclusive):
    def sync():
        torch.cuda.synchronize();return time.time()
    chosen=None
    for trim in [True,False]:
        f=pair(enc,trim)
        print('try trim',trim)
        if all(check(y,f(x.cuda())) for x,y in zip(batches,bases)):
            chosen=f;break
    if chosen is None:return
    print('start capture',sync())
    replay=capture(chosen,batches[0])
    assert all(check(y,replay(x)) for x,y in zip(batches,bases))
    print('capture ok',sync(),torch.cuda.max_memory_allocated()/1e9)
    routes={'eager':enc,'fixed':lambda x:chosen(x.cuda(non_blocking=True)),'graph':replay}
    with exclusive():
        for name in ('eager','fixed','graph','graph','fixed','eager'):
            times=[]
            for x in batches:
                start=sync()
                out=routes[name](x)
                times.append(sync()-start)
            print('measure',name,times)
    print('finished')
