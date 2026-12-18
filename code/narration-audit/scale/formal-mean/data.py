from base import *
from concurrent.futures import ThreadPoolExecutor
workers=ThreadPoolExecutor(8)
def decode(i):
    p=Path(f'banks/{i:03d}.bin')
    until=time.monotonic()+360
    while True:
        if p.exists() and p.stat().st_size>=2048:
            lens=np.fromfile(p,dtype='<i4',count=512)
            if p.stat().st_size==2048+lens.sum():break
        if time.monotonic()>until: raise TimeoutError(i)
        time.sleep(.2)
    blob=np.fromfile(p,dtype=np.uint8,offset=2048)
    pieces=np.split(blob,lens.cumsum()[:-1])
    rgb=torch.empty((512,256,448,3),dtype=torch.uint8,pin_memory=True)
    dst=rgb.numpy()
    def unpack(k):
        dst[k]=cv2.imdecode(pieces[k],1)[:,:,::-1]
    list(workers.map(unpack,range(512)))
    return rgb.view(64,8,256,448,3)
