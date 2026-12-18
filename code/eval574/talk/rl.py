trace=None
import writer
from client_judge import judge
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
            if trace is not None:
                mass=torch.zeros_like(s[:,-1],dtype=torch.float32).scatter_(-1,idx[:,-1],top[:,-1].float().softmax(-1)).mean(1)
                trace.append(mass.unflatten(-1,(-1,8)).sum(-1))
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
    seq=[];hit=[];valid=[];answers=[]
    for y in tokens:
        n=next((i for i,t in enumerate(y) if t in (eos,eot)),len(y))
        valid.append(n<len(y))
        seq.append(y[:n+1])
        text=tok.decode(y[:n],skip_special_tokens=False)
        hit.append(correct(text,row['answer']) if valid[-1] else 0)
        a=text.partition('</think>')[2].strip() if valid[-1] and text.count('</think>')==1 else ''
        answers.append(a if '<think>' not in a and '<|' not in a else '')
    scores=judge(row,tok,eos,answers,hit,greedy)
    return seq,scores,valid,torch.cat(old,1),torch.cat(idx,1),hit
def backward(row,rgb,z,roll,check):
    seq,hit,valid,old,idx,_=roll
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
    if step==0:
        b=json.load(open('baseline.json'))
        assert [r['id'] for r in data['dev']]==b['ids']
        return log('dev',step=0,greedy_judge=statistics.mean(b['hits']),greedy_em=statistics.mean(b['em']),length=b['length'],hits=b['hits'],source='cached_sft64')
    hits=[];lens=[];exact=[]
    for r in data['dev']:
        y,h,_,_,_,e=sample(r,enc.bank(writer.decode([r['loc']])),True)
        hits+=h;exact+=e;lens.append(len(y[0]))
    log('dev',step=step,greedy_judge=statistics.mean(hits),greedy_em=statistics.mean(exact),length=statistics.mean(lens),hits=hits)
def main():
    global reader,lm,layer,enc,mem,eos,eot,tok,data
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
    resume=Path('rlresume.pt').exists()
    state=load('rlresume.pt' if resume else 'final.pt')
    assert state['manifest']==hashlib.sha256(Path('plan.json').read_bytes()).hexdigest()
    manifest=state['manifest']
    for k,m in mods.items():
        if resume or k!='visual':m.load_state_dict(state[k],strict=True)
    if resume:
        assert state['reward']=='relay_text_v1' and state['poolhash']==poolhash
        step=state['step'];cursor=state['cursor']
        opt.load_state_dict(state['optimizer'])
        torch.cuda.set_rng_state(state['rng'])
    else:
        assert state['arch']=='joint16' and state['step']==2906
        step=cursor=0
    del state
    log('start',reward='relay_text_v1',step=step,cursor=cursor,rates=rates,params=[sum(p.numel() for p in g) for g in groups],poolhash=poolhash)
    if not resume:dev(0)
    def snapshot(final):
        d={k:mods[k].state_dict() for k in ('mem','reader','writer','visual')}
        d.update(reward='relay_text_v1',step=step,arch='joint16_dapo',manifest=manifest,poolhash=poolhash,cursor=cursor,rates=rates)
        if not final:d.update(optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state())
        save('rlfinal.pt' if final else 'rlresume.pt',**d)
    def ahead(i):
        if i<len(data['train']):
            return writer.loader.submit(writer.decode,[data['train'][i]['loc']])
    future=ahead(cursor) if step<STEPS else None
    while step<STEPS:
        t=sync()
        opt.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        nt=kept=0
        hits=[];exact=[];diff=[];lens=[];trunc=[]
        while kept<GROUPS:
            if cursor>=len(data['train']):raise RuntimeError('exhausted unseen questions')
            row=data['train'][cursor];cursor+=1
            rgb=future.result()
            future=ahead(cursor)
            z=enc.bank(rgb)
            roll=sample(row,z)
            seq,hit,valid,*_=roll
            hits.extend(hit);exact.extend(roll[-1]);lens.extend(map(len,seq));trunc.extend(not ok for ok in valid)
            mixed=len({h for h,ok in zip(hit,valid) if ok})==2
            log('group',step=step+1,cursor=cursor,id=row['id'],hit=hit,em=roll[-1],valid=valid,length=list(map(len,seq)),mixed=mixed)
            if mixed:
                n,err=backward(row,rgb,z,roll,step==0)
                nt+=n;diff.append(err);kept+=1
            del z,roll,rgb
        assert all(p.grad is not None for p in params)
        torch._foreach_mul_([p.grad for p in params],1/nt)
        norms=[torch.nn.utils.get_total_norm([p.grad for p in g],foreach=True).item() for g in groups]
        vn=[x.grad.norm().item() for x in [enc.v.patch_embed.proj.weight,enc.v.pos_embed.weight,enc.v.blocks[-1].attn.qkv.weight,next(enc.v.merger.parameters())]]
        assert min(norms+vn)>0
        total=torch.nn.utils.clip_grad_norm_(params,1.,foreach=True,error_if_nonfinite=True)
        step+=1
        factor=step/5 if step<=5 else (.1**((step-45)/5) if step>45 else 1.)
        for group,rate in zip(opt.param_groups,rates):group['lr']=rate*factor
        probes=[lm.layers[0].mlp.down_proj.weight,enc.lm.layers[0].mlp.down_proj.weight,mem.k_proj.weight,enc.v.patch_embed.proj.weight,enc.v.pos_embed.weight]
        prev=[p.detach().clone() for p in probes] if step==1 else []
        opt.step()
        if prev:
            change=[(p.detach()-q).norm().item() for p,q in zip(probes,prev)]
            assert min(change)>0
            log('weight_change',step=step,delta=change)
        log('update',step=step,cursor=cursor,seconds=sync()-t,used=kept,total_groups=len(hits)//G,nt=nt,
            judge_acc=statistics.mean(hits),em=statistics.mean(exact),length=statistics.mean(lens),trunc=statistics.mean(trunc),mean_abs_logp=statistics.mean(diff),
            peak_GB=torch.cuda.max_memory_allocated()/1e9,norm=total.item(),norms=norms,vision=vn,lr_factor=factor)
        if step==1 or step%10==0:snapshot(False)
    snapshot(True)
    dev(step)
    drain()
    log('complete',step=step)
if __name__=='__main__':main()
