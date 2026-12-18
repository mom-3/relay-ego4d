from base import *
import fast
torch.set_grad_enabled(False)
B=64
wid='./Qwen3-VL-Embedding-2B'
rid='./Qwen3-VL-2B-Thinking'
wp,rp=[AutoProcessor.from_pretrained(m) for m in (wid,rid)]
def prompt(p,kind):
    return p.apply_chat_template([{"role":"user","content":[{"type":kind},{"type":"text","text":"Represent this "+kind+" for retrieval."}]}],tokenize=False,add_generation_prompt=True)
from data import decode
frames=decode(0).numpy()
data={'bounds':np.arange(64)[:,None]*6+np.array([0,6])}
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
