from encoder import *
from concurrent.futures import ThreadPoolExecutor
for model in (writer,reader.model):cache_position(model)
def build():
    rows=json.load(open('manifest.json'))
    assert len(set(r['parent'] for r in rows))==len(rows)==152
    assert [r['split'] for r in rows]==['val']*24+['train']*128
    banks=[]
    with ThreadPoolExecutor(1) as pool:
        pending=pool.submit(decode,0)
        start=time.time()
        print('cache_start',start)
        for i in range(len(rows)):
            rgb=pending.result().to('cuda',non_blocking=True)
            if i+1<len(rows):pending=pool.submit(decode,i+1)
            w,_=pixels(rgb,jj)
            if i==0:torch.testing.assert_close(w,m.pixel_values_videos,rtol=0,atol=1e-6)
            m['pixel_values_videos']=w
            z=write(64)
            raw=w.view(64,4,112,4,3,2,16,16)
            qs=[]
            for f in range(8):
                r=raw[:,f//2,:,:,:,f%2].unsqueeze(-3).expand(-1,-1,-1,-1,2,-1,-1).reshape(-1,1536)
                im['pixel_values']=r
                qs.append(read(im))
            y=torch.stack(qs,1)
            assert z.shape==(64,448,2048) and y.shape==(64,8,112,2048)
            if i==0:
                im['pixel_values']=pixels(rgb,jj)[1]
                torch.testing.assert_close(y[ii,jj],read(im))
            assert torch.isfinite(z).all() and torch.isfinite(y).all()
            banks.append((z,y))
            if i<3 or (i+1)%8==0:print('cache',i+1,round(time.time()-start,2),round(torch.cuda.max_memory_allocated()/1e9,2),time.time())
    return banks
if __name__=='__main__':
    banks=build()
    import train
    torch.set_grad_enabled(True)
    train.run(banks)
