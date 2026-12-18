from extract import *
from concurrent.futures import ThreadPoolExecutor
import fit
from pipeline import pixels,cache_position
for model in (reader.model,writer):cache_position(model)
arrays=np.split(blob,np.cumsum(data['length'])[:-1])
buffers=[torch.empty(frames.shape,dtype=torch.uint8,pin_memory=True) for _ in range(2)]
def fill(buf):
    dest=buf.view(-1,256,448,3).numpy()
    def decode(i):
        dest[i]=cv2.imdecode(arrays[i],1)[:,:,::-1]
    list(workers.map(decode,range(len(arrays))))
    return buf
with ThreadPoolExecutor(8) as workers, ThreadPoolExecutor(1) as producer:
    pending=producer.submit(fill,buffers[0])
    times=[]
    for t in range(14):
        if t==2:print('start_pipeline',time.time())
        start=time.perf_counter()
        rgb=pending.result()
        if t!=13:pending=producer.submit(fill,buffers[(t+1)%2])
        j=torch.randint(8,(B,),device='cuda')
        m['pixel_values_videos'],im['pixel_values']=pixels(rgb.to('cuda',non_blocking=True),j)
        z=write(64)
        fit.flat=z.reshape(-1,8,2048).transpose(1,2).contiguous().view(-1,16384)
        fit.target=F.normalize(z.float().reshape(B,4,112,2048),dim=-1)
        fit.ys[ii,j]=read(im)
        with torch.enable_grad():
            out=fit.step(j)
        torch.cuda.synchronize()
        if t>=2: times.append((time.perf_counter()-start)*1000)
    print('end_pipeline',time.time())
    print('overlap_ms',times,np.mean(times),np.percentile(times,[50,90]),'GB',torch.cuda.max_memory_allocated()/1e9)
    fit.report(14,out)
