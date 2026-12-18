"""Frozen, native causal Qwen3-VL. One eight-image Writer sequence per chunk."""
from base import *
from data import decode
from concurrent.futures import ThreadPoolExecutor
B=64
MB=128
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
@torch.no_grad()
def build():
    rows=json.load(open('manifest.json'))
    assert len(set(r['parent'] for r in rows))==len(rows)==152
    assert [r['split'] for r in rows]==['val']*24+['train']*128
    wid='./Qwen3-VL-Embedding-2B'
    rid='./Qwen3-VL-2B-Thinking'
    first=decode(0).view(512,256,448,3)
    w,wm,we=template(AutoProcessor.from_pretrained(wid),first.numpy(),8)
    r,_,re=template(AutoProcessor.from_pretrained(rid),first[:MB].numpy(),1)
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
        return h.index_select(1,wm).view(B,8,112,2048),h.index_select(1,we)
    def read(x):
        r['pixel_values']=x
        reader.model(**r,use_cache=False)
        assert len(bucket)==1
        return bucket.pop().index_select(1,re).squeeze(1)
    z0,k0=write(pix)
    probe=pix.view(64,8,448,1536).clone()
    probe[0,7].zero_()
    probe[1,0].zero_()
    z1,k1=write(probe.view(-1,1536))
    for a,b in [(z0,z1),(k0,k1)]:
        assert torch.equal(a[0,:7],b[0,:7]) and torch.equal(a[2:],b[2:])
        assert (a[0,7]-b[0,7]).norm()>0 and (a[1,7]-b[1,7]).norm()>0
    print('causal and isolation OK',z0.shape,k0.shape)
    banks=[]
    with ThreadPoolExecutor(1) as pool:
        start=time.time()
        print('cache_start',start)
        for i in range(152):
            if i>0:rgb=pending.result()
            if i<151:pending=pool.submit(decode,i+1)
            x=pix if not i else pixels(rgb.view(512,256,448,3).to('cuda',non_blocking=True))
            z,k=(z0,k0) if not i else write(x)
            q=torch.cat([read(v) for v in x.split(MB*448)]).view(64,8,2048)
            assert all(torch.isfinite(t).all() for t in (z,k,q))
            banks.append((z,k,q))
            if i<3 or (i+1)%8==0:print('cache',i+1,round(time.time()-start,2),round(torch.cuda.max_memory_allocated()/1e9,2),time.time())
    assert Path('transferred').exists()
    return banks
if __name__=='__main__':
    banks=build()
    torch.cuda.empty_cache()
    import train
    train.run(banks)
