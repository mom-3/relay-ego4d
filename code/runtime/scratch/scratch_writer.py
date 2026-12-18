from base import *
from torch.utils.checkpoint import checkpoint
from encoder import template,pixels
import fixed
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os,time
BF=torch.bfloat16
loader=ThreadPoolExecutor(1)
decode_threads=ThreadPoolExecutor(9)
tile=int(os.getenv("WRITER_TILE","12"))
assert tile>0 and tile<=64
def start_io(total):
    global total_chunks
    total_chunks=total
@lru_cache(maxsize=5)
def packet(i):
    path=Path('banks')/str(i)
    t=time.time()
    while not path.exists():
        time.sleep(.5)
        if time.time()-t>900:raise TimeoutError(i)
    blob=path.read_bytes();off=0
    out=[]
    for _ in range(min(512,total_chunks-512*i)):
        lens=np.frombuffer(blob,'<i4',8,off);off+=32
        frames=[]
        for n in lens.tolist():
            frames.append(np.frombuffer(blob,np.uint8,n,off));off+=n
        out.append(frames)
    assert off==len(blob)
    return out
def locs(rows):
    return list(dict.fromkeys(tuple(r['loc']) for r in rows))
def decode(keys):
    views=[v for a,n in keys for i in range(a,a+n) for v in packet(i//512)[i%512]]
    rgb=torch.empty((len(views),256,448,3),dtype=torch.uint8,pin_memory=True)
    dst=rgb.numpy()
    def work(i):dst[i]=cv2.imdecode(views[i],1)[:,:,::-1]
    list(decode_threads.map(work,range(len(views))))
    return rgb
def prefetch(rows):
    return loader.submit(decode,locs(rows))
def same(x,y,tag):
    if not torch.equal(x,y):raise ValueError((tag,(x-y).abs().max().item(),(x!=y).sum().item()))
class Encoder:
    @torch.no_grad()
    def __init__(self):
        wid='./Qwen3-VL-Embedding-2B'
        self.w=AutoModel.from_pretrained(wid,dtype=BF,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
        w=self.w
        self.lm=w.language_model
        assert self.lm.layers[0].self_attn.is_causal and self.lm.config.attention_dropout==0
        rgb=decode([(0,64)])
        batch,self.idx,_=template(AutoProcessor.from_pretrained(wid),rgb.numpy(),8)
        assert batch['attention_mask'].all()
        pix=pixels(rgb.cuda())
        torch.testing.assert_close(pix,batch.pixel_values,atol=1.e-6,rtol=0)
        batch['pixel_values']=pix
        ref=w(**batch,use_cache=False).last_hidden_state.index_select(1,self.idx).view(64,8,112,2048).mean(2)
        fixed.prepare(w,batch)
        if Path('headers/usr/include/python3.12/Python.h').exists():
            os.environ['C_INCLUDE_PATH']=os.path.abspath('headers/usr/include/python3.12')+':'+os.path.abspath('headers/usr/include')
            import fused_rope
            fused_rope.mode(1) # ViT only; no forward-only kernels on either LM.
        length=int(self.idx[-1])+1
        self.ids=batch['input_ids'][:,:length].contiguous()
        self.pos=batch['position_ids'][-3:,:,:length].contiguous()
        self.grid=batch['image_grid_thw']
        self.lm.float().requires_grad_(True)
        self.lm.eval() # no dropout, gradients enabled during replay
        self.params=list(self.lm.parameters())
        assert not any(p.requires_grad for p in w.visual.parameters())
        self.test_feats=self.vision(rgb)
        got=self.text(self.test_feats)
        print('BF16 native vs fixed',torch.equal(ref,got),float((ref-got).abs().max()),'params',sum(p.numel() for p in self.params))
        same(ref,got,'writer initial parity')
    @torch.no_grad()
    def vision(self,rgb):
        n=len(rgb)//8
        assert len(rgb)==8*n and 0<n<=64
        x=rgb.cuda(non_blocking=True)
        if n<64:x=torch.cat([x,x[:1].expand((64-n)*8,-1,-1,-1)])
        v=self.w.visual.forward(pixels(x).to(BF),grid_thw=self.grid)
        return tuple(u.view(64,896,2048)[:n] for u in [v.pooler_output,*v.deepstack_features])
    def text(self,features):
        n=len(features[0]);lm=self.lm
        h=lm.embed_tokens(self.ids[:n]).to(BF).index_copy(1,self.idx,features[0])
        rope=lm.rotary_emb(h,self.pos[:,:n])
        for i,layer in enumerate(lm.layers):
            def block(x,layer=layer):
                weights={k:p.to(BF) for k,p in layer.named_parameters()}
                return torch.func.functional_call(layer,weights,(x,),dict(position_embeddings=rope,attention_mask=None,use_cache=False))
            h=checkpoint(block,h,use_reentrant=False,preserve_rng_state=False) if torch.is_grad_enabled() else block(h)
            if i<len(features)-1:
                h=h.index_copy(1,self.idx,h.index_select(1,self.idx)+features[i+1])
        h=torch.func.functional_call(lm.norm,{'weight':lm.norm.weight.to(BF)},(h,))
        return h.index_select(1,self.idx).view(n,8,112,2048).mean(2)
    @torch.no_grad()
    def encode(self,rgb,train):
        self.saved=[]
        values=[]
        for part in rgb.split(64*8):
            feats=self.vision(part)
            # Training uses matching forward and replay shapes even for a short tail.
            for j in range(0,len(feats[0]),tile if train else 64):
                f=tuple(z[j:j+(tile if train else 64)] for z in feats)
                z=self.text(f)
                if train:self.saved.append((tuple(x.to("cpu",non_blocking=True) for x in f),z))
                values.append(z)
        return torch.cat(values).requires_grad_(train)
    def backward(self,z,check=False):
        assert z.grad is not None
        pos=0
        for f,old in self.saved:
            y=self.text(tuple(x.cuda(non_blocking=True) for x in f))
            if check:same(y.detach(),old,'replay')
            y.backward(z.grad[pos:pos+len(y)])
            pos+=len(y)
        assert pos==len(z)
        self.saved=[]
class Banks:
    def set(self,keys,z):
        self.z=z
        self.offset={}
        pos=0
        for key in keys:
            self.offset[key]=pos;pos+=key[1]
        assert pos==len(z)
    def get(self,rows):
        m=max(r['loc'][1] for r in rows)
        ix=np.zeros((len(rows),m),np.int64)
        for j,r in enumerate(rows):
            o,n=r['loc'];s=self.offset[o,n]
            ix[j,:n]=np.arange(s,s+n)
        return self.z[torch.from_numpy(ix).cuda(non_blocking=True)].flatten(1,2)
