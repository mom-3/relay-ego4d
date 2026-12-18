from base import *
import fast
torch.set_grad_enabled(False)
B=64
wid='./Qwen3-VL-Embedding-2B'
rid='./Qwen3-VL-2B-Thinking'
wp,rp=[AutoProcessor.from_pretrained(m) for m in (wid,rid)]
def prompt(p,kind):
    return p.apply_chat_template([{"role":"user","content":[{"type":kind},{"type":"text","text":"Represent this "+kind+" for retrieval."}]}],tokenize=False,add_generation_prompt=True)
data=np.load('bank.npz')
blob=np.fromfile('bank.bin',np.uint8)
frames=np.stack([cv2.imdecode(a,1)[:,:,::-1] for a in np.split(blob,np.cumsum(data['length'])[:-1])]).reshape(B,8,256,448,3)
def video():
    return wp(text=[prompt(wp,'video')]*B,videos=list(frames),video_metadata=chunk_video_metadata(data['bounds']),padding=True,return_tensors='pt',do_sample_frames=False,do_resize=False).to('cuda')
def image(j):
    return rp(text=[prompt(rp,'image')]*B,images=list(frames[np.arange(B),j]),padding=True,return_tensors='pt',do_resize=False).to('cuda')
j=np.random.default_rng(42).integers(8,size=B)
m=video()
im=image(j)
pad=wp.tokenizer.convert_tokens_to_ids('<|video_pad|>')
ip=rp.tokenizer.convert_tokens_to_ids('<|image_pad|>')
mask=im.input_ids==ip
assert mask.sum(1).eq(112).all() and (m.input_ids==pad).sum(1).eq(448).all()
assert im.image_grid_thw.eq(torch.tensor([1,16,28],device='cuda')).all()
assert m.video_grid_thw.eq(torch.tensor([4,16,28],device='cuda')).all()
a=im.pixel_values.reshape(B,112,4,3,2,16,16)
v=m.pixel_values_videos.reshape(B,4,112,4,3,2,16,16)
ii=torch.arange(B,device='cuda')
jj=torch.tensor(j,device='cuda')
ref=v[ii,jj//2,:,:,:,jj%2]
print('spatial check',a.shape,ref.shape,(a[:,:,:,:,0]-ref).abs().max().item())
torch.testing.assert_close(a[:,:,:,:,0],ref,rtol=0,atol=1e-5)
assert torch.equal(a[:,:,:,:,0],a[:,:,:,:,1])
kw=dict(dtype=torch.bfloat16,attn_implementation='sdpa')
writer=AutoModel.from_pretrained(wid,**kw).cuda().eval()
reader=Qwen3VLForConditionalGeneration.from_pretrained(rid,**kw).cuda().eval()
layers,tap=configure_training_reader(reader)
layers.stop_after=27
def forbidden(*args):
    raise AssertionError('unwanted layer')
for layer in [tap.mlp,layers[27],reader.lm_head]:
    layer.register_forward_pre_hook(forbidden)
bucket=[]
def capture(h):
    bucket.append(h)
    return h
tap._mem_after_attn_fn=capture
def read(im):
    reader.model(**im,use_cache=False)
    assert len(bucket)==1
    h=bucket.pop()
    return h[mask].reshape(B,112,2048)
def write(n):
    return torch.cat([encode_writer_microbatch(writer,m,i,n,1792,pad) for i in range(0,B,n)])
def bench(label,fn,n=4):
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts=[]
    for i in range(n):
        t=time.perf_counter()
        out=fn()
        torch.cuda.synchronize()
        ts.append(round((time.perf_counter()-t)*1000,2))
    print(label,ts,'median_ms',np.median(ts),'GB',round(torch.cuda.max_memory_allocated()/1e9,2))
    return out
if __name__=='__main__':
    y=bench('reader',lambda:read(im))
    print('L26 ok',y.shape)
    x=bench('writer16',lambda:write(16))
    print('Z',x.shape)
    torch.save((x,y,jj),'fixed.pt')
    for n in (32,64):
        bench('writer'+str(n),lambda:write(n))
    ys=torch.stack([read(image(i)) for i in range(8)],1)
    print('query cache check',F.cosine_similarity(ys[ii,jj].float(),y.float(),dim=-1).mean().item())
    torch.save((x,ys,jj),'all.tmp')
    os.rename('all.tmp','all.pt')
    bench('preprocess_writer',video,3)
    bench('preprocess_reader',lambda:image(j),3)
