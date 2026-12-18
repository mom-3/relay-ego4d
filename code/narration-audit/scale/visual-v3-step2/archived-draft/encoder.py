from base import *
from data import decode
from concurrent.futures import ThreadPoolExecutor
B=64
MB=128
def templates(proc,images):
    prompt=proc.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':'Represent this image for retrieval.'}]}],tokenize=False,add_generation_prompt=True)
    batch=proc(text=[prompt]*MB,images=list(images),padding=True,return_tensors='pt',do_resize=False).to('cuda')
    mask=batch.input_ids==proc.tokenizer.convert_tokens_to_ids('<|image_pad|>')
    assert (mask.sum(1)==112).all() and batch.image_grid_thw.eq(torch.tensor([1,16,28],device='cuda')).all()
    return batch,mask
def pixels(rgb):
    # Each image is duplicated only within its own temporal patch.
    x=rgb.reshape(MB,8,2,16,14,2,16,3).permute(0,1,4,2,5,7,3,6)
    return x.unsqueeze(-3).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536).float().mul_(1/255).sub_(.5).mul_(2)
def cache_position(core):
    orig=core.get_rope_index
    cache=[]
    def pos(*a,**kw):
        if not cache:cache.append(orig(*a,**kw))
        return cache[0]
    core.get_rope_index=pos
@torch.no_grad()
def build():
    rows=json.load(open('manifest.json'))
    assert len(set(r['parent'] for r in rows))==len(rows)==152
    assert [r['split'] for r in rows]==['val']*24+['train']*128
    wid='./Qwen3-VL-Embedding-2B'
    rid='./Qwen3-VL-2B-Thinking'
    first=decode(0).view(512,256,448,3)
    w,wm=templates(AutoProcessor.from_pretrained(wid),first[:MB].numpy())
    r,rm=templates(AutoProcessor.from_pretrained(rid),first[:MB].numpy())
    pix=pixels(first[:MB].cuda())
    for batch in (w,r):torch.testing.assert_close(pix,batch.pixel_values,rtol=0,atol=1e-6)
    kw=dict(dtype=torch.bfloat16,attn_implementation='sdpa')
    writer=AutoModel.from_pretrained(wid,**kw).cuda().eval().requires_grad_(False)
    reader=Qwen3VLForConditionalGeneration.from_pretrained(rid,**kw).cuda().eval().requires_grad_(False)
    layers,tap=configure_training_reader(reader)
    layers.stop_after=27
    def forbidden(*a):raise AssertionError('Reader truncation failed')
    for layer in [tap.mlp,layers[27],reader.lm_head]:layer.register_forward_pre_hook(forbidden)
    bucket=[]
    def capture(h):
        bucket.append(h)
        return h
    tap._mem_after_attn_fn=capture
    for core in (writer,reader.model):cache_position(core)
    def encode(rgb):
        w['pixel_values']=r['pixel_values']=pixels(rgb)
        z=writer(**w,use_cache=False).last_hidden_state[wm].reshape(MB,112,2048)
        reader.model(**r,use_cache=False)
        assert len(bucket)==1
        q=bucket.pop()[rm].reshape(MB,112,2048).float().mean(1)
        return z,q
    z0,q0=encode(first[:MB].cuda())
    changed=first[:MB].cuda()
    changed[1].zero_()
    z1,q1=encode(changed)
    for old,new in [(z0,z1),(q0,q1)]:
        torch.testing.assert_close(old[0],new[0])
        assert (old[1]-new[1]).norm()>0
    print('independent images OK',z0.shape,q0.shape)
    banks=[]
    with ThreadPoolExecutor(1) as pool:
        start=time.time()
        print('cache_start',start)
        for i in range(152):
            rgb=(first if i==0 else pending.result()).view(512,256,448,3).to('cuda',non_blocking=True)
            if i<151:pending=pool.submit(decode,i+1)
            zs,qs=zip(*(encode(m) for m in rgb.split(MB)))
            z=torch.cat(zs).view(64,8,112,2048)
            q=torch.cat(qs).view(64,8,2048)
            assert torch.isfinite(z).all() and torch.isfinite(q).all()
            banks.append((z,q))
            if i<3 or (i+1)%8==0:print('cache',i+1,round(time.time()-start,2),round(torch.cuda.max_memory_allocated()/1e9,2),time.time())
    assert Path('transferred').exists()
    return banks
if __name__=='__main__':
    banks=build()
    torch.cuda.empty_cache()
    # Retain frozen features if a downstream diagnostic raises, to allow a corrected restart.
    import traceback,importlib
    while True:
        try:
            import train
            train.run(banks)
            break
        except Exception:
            traceback.print_exc()
            print('awaiting retry')
            while not Path('retry').exists():time.sleep(2)
            Path('retry').unlink()
            import sys,gc
            for k in ['train','model']:sys.modules.pop(k,None)
            gc.collect()
