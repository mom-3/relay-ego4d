"""Frozen, native causal Qwen3-VL. One eight-image Writer sequence per chunk."""
from base import *
from data import decode
from concurrent.futures import ThreadPoolExecutor
B=64
MB=512
def template(proc,images,count):
    n=len(images)//count
    content=[{'type':'image'} for _ in range(count)]+[{'type':'text','text':'Represent this image for retrieval.'}]
    prompt=proc.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
    batch=proc(text=[prompt]*n,images=list(images),padding=True,return_tensors='pt',do_resize=False).to('cuda')
    def positions(token,number):
        mask=batch.input_ids==proc.tokenizer.convert_tokens_to_ids(token)
        assert (mask.sum(1)==number).all()
        cols=mask.nonzero()[:,1].view(n,number)
        assert (cols==cols[:1]).all()
        return cols[0].contiguous()
    visual=positions('<|image_pad|>',112*count)
    end=positions('<|vision_end|>',count)
    assert (end==visual.view(count,112)[:,-1]+1).all()
    assert batch.image_grid_thw.eq(torch.tensor([1,16,28],device='cuda')).all()
    print('layout',n,count,tuple(batch.input_ids.shape),end.tolist())
    return batch,visual,end
def pixels(rgb):
    n=rgb.shape[0]
    x=rgb.reshape(n,8,2,16,14,2,16,3).permute(0,1,4,2,5,7,3,6)
    return x.unsqueeze(-3).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536).float().mul_(1/255).sub_(.5).mul_(2)
workers=ThreadPoolExecutor(9)
io=ThreadPoolExecutor(1)
plan=json.load(open('plan.json'))
total=plan['cfg']['chunks']+1536
def unpack(i):
    p=Path('banks')/str(i)
    while not p.exists():time.sleep(.25)
    data=p.read_bytes();off=0;views=[]
    for _ in range(min(512,total-512*i)):
        lens=np.frombuffer(data,'<i4',8,off);off+=32
        for n in lens.tolist():
            views.append(np.frombuffer(data,np.uint8,n,off));off+=n
    assert off==len(data)
    rgb=torch.empty((len(views),256,448,3),dtype=torch.uint8,pin_memory=True)
    dst=rgb.numpy()
    def work(j):dst[j]=cv2.imdecode(views[j],1)[:,:,::-1]
    list(workers.map(work,range(len(views))))
    return rgb
@torch.no_grad()
def build():
    wid='./Qwen3-VL-Embedding-2B'
    rid='./Qwen3-VL-2B-Thinking'
    first=unpack(0)[:512]
    w,wm,we=template(AutoProcessor.from_pretrained(wid),first.numpy(),8)
    r,rm,re=template(AutoProcessor.from_pretrained(rid),first[:MB].numpy(),1)
    pix=pixels(first.cuda())
    torch.testing.assert_close(pix,w.pixel_values,rtol=0,atol=1e-6)
    torch.testing.assert_close(pix[:MB*448],r.pixel_values,rtol=0,atol=1e-6)
    kw=dict(dtype=torch.bfloat16,attn_implementation='sdpa')
    writer=AutoModel.from_pretrained(wid,**kw).cuda().eval().requires_grad_(False)
    reader=Qwen3VLForConditionalGeneration.from_pretrained(rid,**kw).cuda().eval().requires_grad_(False)
    assert writer.language_model.layers[0].self_attn.is_causal
    layers,tap=configure_training_reader(reader)
    layers.stop_after=27
    def forbidden(*a):raise AssertionError('Reader truncation failed')
    for layer in [tap.mlp,layers[27],reader.lm_head]:layer.register_forward_pre_hook(forbidden)
    bucket=[]
    def capture(h):
        bucket.append(h)
        return h
    tap._mem_after_attn_fn=capture
    def write(x):
        w['pixel_values']=x
        h=writer(**w,use_cache=False).last_hidden_state
        z=h.index_select(1,wm).view(B,8,112,2048)
        return z,z.mean(2)
    def read(x):
        r['pixel_values']=x
        reader.model(**r,use_cache=False)
        assert len(bucket)==1
        return bucket.pop().index_select(1,rm).mean(1)
    import fixed
    fixed.prepare(writer,w)
    fixed.prepare(reader.model,r)
    z0,k0=write(pix)
    probe=pix.view(64,8,448,1536).clone()
    probe[0,7].zero_()
    probe[1,0].zero_()
    z1,k1=write(probe.view(-1,1536))
    for a,b in [(z0,z1),(k0,k1)]:
        assert torch.equal(a[0,:7],b[0,:7]) and torch.equal(a[2:],b[2:])
        assert (a[0,7]-b[0,7]).norm()>0 and (a[1,7]-b[1,7]).norm()>0
    print('causal and isolation OK',z0.shape,k0.shape)
    @torch.no_grad()
    def encode(rgb):
        n=len(rgb)//8
        x=rgb.cuda(non_blocking=True)
        if n<64:x=torch.cat([x,x[:1].expand((64-n)*8,-1,-1,-1)])
        x=pixels(x)
        z,k=write(x)
        q=torch.cat([read(v) for v in x.split(MB*448)]).view(64,8,2048)
        return z[:n],k[:n],q[:n]
    return encode
def stream(encode,offset=0,end=total):
    i=offset//512
    fut=io.submit(unpack,i)
    while i*512<end:
        t=time.time()
        rgb=fut.result()
        wait=time.time()-t
        if (i+1)*512<end:fut=io.submit(unpack,i+1)
        for j,v in enumerate(rgb.split(512)):
            pos=i*512+j*64
            if pos+64<=offset:continue
            z=encode(v)
            yield tuple(x[max(0,offset-pos):] for x in z)
        torch.cuda.synchronize()
        print('pack',i,'wall_s',round(time.time()-t,3),'wait_s',round(wait,3),'peak_GB',round(torch.cuda.max_memory_allocated()/1e9,2),time.time())
        i+=1
if __name__=='__main__':
    import sys,os
    os.environ['C_INCLUDE_PATH']=os.path.abspath('headers/usr/include/python3.12')+':'+os.path.abspath('headers/usr/include')
    import fused_rope
    fused_rope.mode(2)
    import exact_rms
    exact_rms.setdims([128,2048])
    encode=build()
    import silu
    silu.activate(True)
    from cg import pair
    fast=pair(encode,True)
    @torch.no_grad()
    def encode(rgb):
        n=len(rgb)//8
        x=rgb.cuda(non_blocking=True)
        if n<64:x=torch.cat([x,x[:1].expand((64-n)*8,-1,-1,-1)])
        return tuple(y[:n] for y in fast(x))
    val=list(stream(encode,0,1536))
    assert len(val)==24 and all(torch.isfinite(x).all() for bank in val for x in bank)
    while not Path('go').exists():time.sleep(1)
    if '--fixed' in sys.argv:
        import handoff_fixed as handoff
        handoff.verify(val,plan)
    import static_full as full
    full.run(val,encode,stream,plan)
