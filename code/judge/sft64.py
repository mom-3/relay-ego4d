import writer
from memory import *
from objective import *
from transformers import AutoTokenizer
import sys,statistics
BF=torch.bfloat16
def log(event,**kwargs):
    line=json.dumps(dict(event=event,time=time.time(),**kwargs),allow_nan=False)
    print(line,flush=True)
    with open('rl.jsonl','a') as f:print(line,file=f)
def load(path):
    return torch.load(path,map_location='cpu',mmap=True,weights_only=True)
from async_state import save,drain
def sync():
    torch.cuda.synchronize()
    return time.time()
class Joint(writer.Encoder):
    @torch.no_grad()
    def __init__(self):
        wid='./Qwen3-VL-Embedding-2B'
        self.w=AutoModel.from_pretrained(wid,dtype=BF,attn_implementation='sdpa').cuda().eval()
        self.lm=self.w.language_model
        self.v=self.w.visual
        rgb=writer.decode([(0,4)])
        batch,self.idx,_=writer.template(AutoProcessor.from_pretrained(wid),rgb.numpy(),8)
        pos=self.w.get_rope_index(batch['input_ids'],image_grid_thw=batch['image_grid_thw'],
           attention_mask=batch.get('attention_mask'),mm_token_type_ids=batch['mm_token_type_ids'])[0]
        length=int(self.idx[-1])+1
        self.ids=batch['input_ids'][:,:length].contiguous()
        self.pos=pos[-3:,:,:length].contiguous()
        self.grid=batch['image_grid_thw']
        # No fixed.prepare, frozen feature cache, or inference-only kernels.
        self.w.float().requires_grad_(True)
        assert set(self.w.parameters())==set(self.v.parameters())|set(self.lm.parameters())
    def chunk(self,rgb):
        n=len(rgb)//8
        params={k:p.to(BF) for k,p in self.v.named_parameters()}
        v=torch.func.functional_call(self.v,params,(writer.pixels(rgb.cuda(non_blocking=True)).to(BF),),dict(grid_thw=self.grid[:n*8]))
        return self.text(tuple(x.view(n,896,2048) for x in [v.pooler_output,*v.deepstack_features]))
    @torch.no_grad()
    def bank(self,rgb):
        z=torch.cat([self.chunk(x) for x in rgb.split(32)])
        assert torch.isfinite(z).all()
        return z
    def back(self,rgb,z,check):
        assert z.grad is not None and z.grad.norm().item()>0
        active=[bool(v) for v in torch.stack([g.any() for g in z.grad.split(4)]).tolist()]
        for i,x in enumerate(rgb.split(32)):
            dz=z.grad[4*i:4*i+4]
            if not active[i]:continue
            y=self.chunk(x)
            if check:writer.same(y.detach(),z[4*i:4*i+len(y)].detach(),'RL replay')
            y.backward(dz)
def project(z,b):
    k,v=mem.project(z.reshape(1,-1,2048))
    return k.expand(b,-1,-1),v.expand(b,-1,-1)
def attach(z,b,forced=None):
    k,v=project(z,b)
    indices=[]
    def read(h):
        q=rms_norm(mem.q_proj(rms_norm(h,mem.mem_layernorm)).view(b,-1,4,1024),mem.mem_q_norm)
        s=torch.bmm(q.reshape(b,-1,1024)/32,k.transpose(1,2)).view(b,-1,4,k.size(1))
        if forced is None:
            top,idx=s.topk(16,dim=-1,sorted=False)
            indices.append(idx)
        else:
            idx=forced
            top=s.gather(-1,idx)
        a=torch.zeros_like(s).scatter_(-1,idx,top.float().softmax(-1).to(s.dtype))
        return h+mem.o_proj(torch.bmm(a.flatten(1,2),v).view(b,-1,1024))
    layer.read=read
    return indices
def run(x,cache=None,use_cache=False):
    out=lm(inputs_embeds=lm.embed_tokens(x).bfloat16(),cache=cache,use_cache=use_cache)
    return out.last_hidden_state,out.cache
@torch.no_grad()
def sample(row,z,greedy=False):
    b=1 if greedy else G
    x=torch.tensor([row['p']]*b,device='cuda')
    done=torch.zeros(b,dtype=torch.bool,device='cuda')
    ys=[];old=[];cache=None
    with torch.autocast('cuda',dtype=BF):
        idx=attach(z,b)
        for i in range(CAP):
            h,cache=run(x,cache,True)
            logits=reader.lm_head(h[:,-1]).float()/TEMP
            lp=logits.log_softmax(-1)
            x=lp.argmax(-1,keepdim=True) if greedy else (lp-torch.empty_like(lp).exponential_().log()).argmax(-1,keepdim=True)
            old.append(lp.gather(1,x))
            ys.append(x)
            done|=x[:,0].eq(eos)|x[:,0].eq(eot)
            if done.all().item():break
    layer.read=None
    tokens=torch.cat(ys,1).tolist()
    seq=[];hit=[];valid=[]
    for y in tokens:
        n=next((i for i,t in enumerate(y) if t in (eos,eot)),len(y))
        valid.append(n<len(y))
        seq.append(y[:n+1])
        text=tok.decode(y[:n],skip_special_tokens=False)
        hit.append(correct(text,row['answer']) if valid[-1] else 0)
    return seq,hit,valid,torch.cat(old,1),torch.cat(idx,1)
def backward(row,rgb,z,roll,check):
    seq,hit,valid,old,idx=roll
    ids=[i for i,ok in enumerate(valid) if ok]
    lens=list(map(len,seq));adv=advantage(hit,lens).cuda()
    start=len(row['p'])-1
    diff=[]
    z=z.detach().requires_grad_()
    for j in range(0,len(ids),4):
        batch=ids[j:j+4]
        width=max(lens[i] for i in batch)
        y=torch.tensor([seq[i]+[0]*(width-lens[i]) for i in batch],device='cuda')
        mask=torch.arange(width,device='cuda')[None,:]<torch.tensor([lens[i] for i in batch],device='cuda')[:,None]
        x=torch.cat([torch.tensor([row['p']]*len(batch),device='cuda'),y[:,:-1]],1)
        with torch.autocast('cuda',dtype=BF):
            attach(z,len(batch),idx[batch,:x.shape[1]])
            h,_=run(x)
            layer.read=None
            lp=-F.cross_entropy(reader.lm_head(h[:,start:][mask]).float()/TEMP,y[mask],reduction='none')
            diff.append((lp.detach()-old[batch,:width][mask]).abs())
            loss=objective(lp,adv[batch,None].expand_as(y)[mask],1)
        loss.backward()
    err=torch.cat(diff)
    assert err.isfinite().all() and err.mean().item()<.15,err.mean()
    enc.back(rgb,z,check)
    return len(err),err.mean().item()
def dev(step):
    hits=[];lens=[]
    for r in data['dev']:
        y,h,_,_,_=sample(r,enc.bank(writer.decode([r['loc']])),True)
        hits+=h;lens.append(len(y[0]))
    log('dev',step=step,greedy_em=statistics.mean(hits),length=statistics.mean(lens),hits=hits)
def main():
    global reader,lm,layer,enc,mem,eos,eot,tok,data
    torch.cuda.set_per_process_memory_fraction(.21)
    test()
    torch.manual_seed(443)
    assert json.loads(Path('metrics.jsonl').read_text().splitlines()[-1])['split']=='complete'
    data=json.load(open('rlpool.json'))
    poolhash=hashlib.sha256(Path('rlpool.json').read_bytes()).hexdigest()
    writer.start_io(json.load(open('plan.json'))['total'])
    enc=Joint()
    rid='./Qwen3-VL-2B-Thinking'
    tok=AutoTokenizer.from_pretrained(rid)
    eos=tok.convert_tokens_to_ids('<|im_end|>');eot=tok.convert_tokens_to_ids('<|endoftext|>')
    reader=Qwen3VLForConditionalGeneration.from_pretrained(rid,dtype=BF,attn_implementation='sdpa')
    remove_reader_visual(reader)
    reader.float().cuda().eval().requires_grad_(True)
    lm=reader.model.language_model
    assert reader.lm_head.weight.data_ptr()==lm.embed_tokens.weight.data_ptr()
    layer=install(reader)
    mem=FrameMemory(0).cuda().eval()
    mods={'reader':lm,'writer':enc.lm,'mem':mem,'visual':enc.v}
    rates=[5e-7,5e-7,5e-6,1e-7]
    groups=[list(m.parameters()) for m in mods.values()]
    params=sum(groups,[])
    assert len(set(params))==len(params) and all(p.requires_grad for p in params)
    opt=torch.optim.AdamW([dict(params=g,lr=r) for g,r in zip(groups,rates)],betas=(.9,.999),weight_decay=0.,fused=True)
    resume=False
    state=load('rlresume.pt' if resume else 'final.pt')
    assert state['manifest']==hashlib.sha256(Path('plan.json').read_bytes()).hexdigest()
    manifest=state['manifest']
    for k,m in mods.items():
        if resume or k!='visual':m.load_state_dict(state[k],strict=True)

    assert state['step']==2906
    del state
    prior=next(a for a in map(json.loads,open('rl.jsonl')) if a['event']=='dev' and a['step']==0)
    hits=[]
    with open('sft64.jsonl.tmp','x') as f:
        for r in data['dev']:
            seq,h,ok,_,_=sample(r,enc.bank(writer.decode([r['loc']])),True)
            ids=r['p']
            assert ids[:3]==[151644,872,198]
            question=tok.decode(ids[3:ids.index(eos)],skip_special_tokens=False).strip()
            text=tok.decode(seq[0][:-1] if ok[0] else seq[0],skip_special_tokens=False)
            answer=text.rpartition('</think>')[2].strip() if ok[0] and text.count('</think>')==1 else ''
            rec=dict(id=r['id'],question=question,reference=r['answer'],answer=answer,em=h[0],finished=ok[0])
            print(json.dumps(rec),file=f,flush=True)
            hits+=h
            print('processed',len(hits),'EM',sum(hits),flush=True)
    print('EM disagreements',sum(a!=b for a,b in zip(prior['hits'],hits)))
    os.replace('sft64.jsonl.tmp','sft64.jsonl')
if __name__=='__main__':main()
