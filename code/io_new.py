import os,time,torch,tempfile,subprocess
from pathlib import Path
def test(d):
 with tempfile.TemporaryDirectory(dir=d) as path:
    tmp=Path(path)/'probe.pt.tmp';p=Path(path)/'probe.pt'
    p.touch();os.link(p,Path(path)/"durable.pt");os.rename(p,Path(path)/"last.pt")
    x=torch.zeros((256,1024,1024),dtype=torch.float32)
    t=time.time()
    torch.save(x,tmp);t1=time.time()
    os.replace(tmp,p);t2=time.time()
    with open(p,'rb') as f:os.fsync(f.fileno())
    print(d,'save',round(t1-t,3),'rename',round(t2-t1,3),'fsync',round(time.time()-t2,3),flush=True)
test('.')
