# Run in separate process so cached feature throughput and full throughput are distinct.
from extract import *
import concurrent.futures
def decode():
    return np.stack([cv2.imdecode(a,1)[:,:,::-1] for a in np.split(blob,np.cumsum(data['length'])[:-1])]).reshape(B,8,256,448,3)
def pixels(rgb,j):
    # RGB [B,8,256,448,3] -> [B,4,8,14,2,2,3,2,16,16]
    w=rgb.reshape(B,4,2,8,2,16,14,2,16,3).permute(0,1,3,6,4,7,9,2,5,8)
    w=w.contiguous().float().mul_(1/255).sub_(.5).mul_(2)
    r=w[ii,j//2,:,:,:,:,:,j%2].unsqueeze(-3).expand(-1,-1,-1,-1,-1,-1,2,-1,-1)
    return w.view(-1,1536),r.reshape(-1,1536)
def cache_position(model):
    original=model.get_rope_index
    cache={}
    def get(*args,**kwargs):
        if not cache: cache['p']=original(*args,**kwargs)
        return cache['p']
    model.get_rope_index=get
if __name__=='__main__':
    rgb=torch.from_numpy(frames).pin_memory()
    w,r=pixels(rgb.cuda(),jj)
    for a,b in [(w,m.pixel_values_videos),(r,im.pixel_values)]:
        print('pack error',(a-b).abs().max().item())
        torch.testing.assert_close(a,b,rtol=0,atol=1e-6)
    def raw(j):
        m['pixel_values_videos'],im['pixel_values']=pixels(rgb.to('cuda',non_blocking=True),j)
        return write(64),read(im)
    # Position grids, mask and modality layout are constant for this single bank.
    baseline=raw(jj)
    for model in (reader.model,writer):cache_position(model)
    new=raw(jj)
    for a,b in zip(baseline,new): print('cached rope check',(a-b).abs().max().item())
    bench('GPU packing + H2D',lambda:pixels(rgb.to('cuda',non_blocking=True),jj))
    bench('cached positions writer64',lambda:write(64))
    bench('cached positions reader64',lambda:read(im))
    bench('frozen pipeline incl H2D',lambda:raw(torch.randint(8,(B,),device='cuda')),8)
    bench('decode JPEG single thread',decode,2)
    arrays=np.split(blob,np.cumsum(data['length'])[:-1])
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        bench('decode JPEG 8 threads',lambda:np.stack(list(pool.map(lambda a:cv2.imdecode(a,1)[:,:,::-1],arrays))),4)
    import fit
    def full_step():
        j=torch.randint(8,(B,),device='cuda')
        z,q=raw(j)
        fit.flat=z.reshape(-1,8,2048).transpose(1,2).contiguous().view(-1,16384)
        fit.target=F.normalize(z.float().reshape(B,4,112,2048),dim=-1)
        fit.ys[ii,j]=q
        with torch.enable_grad():
            return fit.step(j)
    print('start_full',time.time())
    bench('full step incl H2D, no decode',full_step,8)
    print('end_full',time.time())
