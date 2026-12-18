from encoder import template,pixels
from base import *
from concurrent.futures import ThreadPoolExecutor
import sys
arm=int(sys.argv[1])
N=json.load(open('qa.json'))['sizes'][arm]
bs=64
workers=ThreadPoolExecutor(10)
def decode(i):
    n=min(512,N-512*i)
    p=Path('src')/str(i)
    while not p.exists():time.sleep(.2)
    data=p.read_bytes()
    views=[]
    off=0
    for _ in range(n):
        lens=np.frombuffer(data,'<i4',8,off)
        off+=32
        for length in lens.tolist():
            views.append(np.frombuffer(data,np.uint8,length,off))
            off+=length
    assert off==len(data)
    rgb=torch.empty((n*8,256,448,3),dtype=torch.uint8,pin_memory=True)
    dst=rgb.numpy()
    def work(j):dst[j]=cv2.imdecode(views[j],1)[:,:,::-1]
    list(workers.map(work,range(len(views))))
    return rgb
@torch.no_grad()
def main():
    wid='./Qwen3-VL-Embedding-2B'
    pool=ThreadPoolExecutor(1)
    first=next(i for i in range(json.load(open("prefix.json"))[arm],1+(N-1)//512) if not Path(f'cache/{arm}-{i}.pt').exists())
    fut=pool.submit(decode,first)
    model=AutoModel.from_pretrained(wid,dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda().requires_grad_(False)
    assert model.language_model.layers[0].self_attn.is_causal
    proc=AutoProcessor.from_pretrained(wid)
    def reference(x):
        w['pixel_values']=x
        h=model(**w,use_cache=False).last_hidden_state
        return h.index_select(1,wm).view(bs,8,112,2048).mean(2)
    t0=time.time()
    for i in range(first,1+(N-1)//512):
        t=time.time()
        rgb=fut.result()
        wait=time.time()-t
        if (i+1)*512<N:fut=pool.submit(decode,i+1)
        if i==first:
            sample=rgb[:bs*8]
            w,wm,_=template(proc,sample.numpy(),8)
            torch.testing.assert_close(pixels(sample.cuda()),w.pixel_values,atol=1.e-6,rtol=0)
            pix=pixels(sample.cuda())
            original=reference(pix)
            import fixed,exact_rms,silu
            fixed.prepare(model,w)
            if Path('headers/usr/include/python3.12/Python.h').exists():
                os.environ['C_INCLUDE_PATH']=os.path.abspath('headers/usr/include/python3.12')+':'+os.path.abspath('headers/usr/include')
                import fused_rope
                fused_rope.mode(2)
            exact_rms.setdims([128,2048])
            silu.activate(True)
            def write(x):
                w['pixel_values']=x
                h=model(**w,use_cache=False).last_hidden_state
                return h.index_select(1,wm).view(bs,8,112,2048).mean(2)
            assert torch.equal(original,write(pix))
            print("Writer frozen, BF16 feature parity OK")
        out=[]
        for v in rgb.split(bs*8):
            x=v.cuda(non_blocking=True)
            n=len(x)//8
            if n<bs:x=torch.cat([x,x[:1].expand((bs-n)*8,-1,-1,-1)])
            out.append(write(pixels(x))[:n])
        z=torch.cat(out).cpu()
        assert z.shape==(len(rgb)//8,8,2048) and torch.isfinite(z).all()
        p=f'cache/{arm}-{i}.pt'
        torch.save(z,p+'.tmp');os.replace(p+'.tmp',p)
        print('cache',i,tuple(z.shape),round(time.time()-t,3),round(wait,3),round(time.time()-t0,3),round(torch.cuda.max_memory_allocated()/1e9,2),time.time())
    print('done',time.time())
main()
