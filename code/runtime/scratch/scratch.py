from memory import *
from transformers import AutoTokenizer
import sys,contextlib,collections,re
import scratch_writer as writer
import subprocess
arm=0
name='scratch16'
TOTAL,WARM,STABLE=2906,145,2615
RATES=(5e-6,5e-5,5e-6)
def factor(step):
    if step<=WARM:return step/WARM
    if step<=STABLE:return 1.
    return 0.1**((step-STABLE)/(TOTAL-STABLE))
assert factor(WARM)==factor(STABLE)==1 and factor(TOTAL)==.1
seed=42
torch.manual_seed(seed)
data=json.load(open('plan.json'))
manifest=hashlib.sha256(Path('plan.json').read_bytes()).hexdigest()
assert manifest=='a6cd82f1db3f3dbc5a0801894f4d0201d08207a36dd392b757da3bed0d5b3d10'
writer.start_io(data['total'])
print('recipe',TOTAL,WARM,STABLE,RATES,manifest,'replay tile',writer.tile)
def log(split,step,**kw):
    line=json.dumps(dict(split=split,step=step,arm=name,time=time.time(),**kw),allow_nan=False)
    print(line,flush=True)
    with open('metrics.jsonl','a') as f:print(line,file=f)
def sync():
    torch.cuda.synchronize()
    return time.time()
def save(step,final):
    d=dict(mem=mem.state_dict(),step=step,seed=seed,init=name,manifest=manifest,layer=26,topk=16,
        global_batch=16,wsd=(WARM,STABLE,TOTAL),rates=RATES,reader=lm.state_dict(),writer=enc.lm.state_dict(),
        arch='joint16',reader_id=READER_ID,writer_id=WRITER_ID,writer_tile=writer.tile)
    if not final:d['optimizer']=opt.state_dict()
    Path("details.jsonl").touch()
    root=os.environ['B']
    dest='final.pt' if final else 'resume.pt'
    path='/mnt/train/'+dest
    torch.save(d,path+'.tmp')
    os.replace(path+'.tmp',path)
    if final:
        with open('final.pt.sha256','w') as f:subprocess.run(['sha256sum',path],stdout=f,check=True)
    for attempt in range(3):
        if subprocess.run(['gcloud','storage','cp',path,'metrics.jsonl','details.jsonl']+(['final.pt.sha256'] if final else [])+[root+'/']).returncode==0:break
        time.sleep(15)
    else:raise RuntimeError('save failed')
    if final:os.symlink(path,'final.pt')
    else:os.unlink(path)
    print('saved',step,time.time())
banks=writer.Banks()
enc=writer.Encoder()
rid='./Qwen3-VL-2B-Thinking'
tokenizer=AutoTokenizer.from_pretrained(rid)
end_think=tokenizer.convert_tokens_to_ids('</think>')
for r in data['val']+[row for batch in data['steps'] for row in batch]:
    assert r['y'].count(end_think)==1
    r['ans_offset']=r['y'].index(end_think)+2
    assert r['ans_offset']<len(r['y'])-1
reader=Qwen3VLForConditionalGeneration.from_pretrained(rid,dtype=torch.bfloat16,attn_implementation='sdpa')
remove_reader_visual(reader)
reader=reader.float().cuda().train()
lm=reader.model.language_model
assert reader.lm_head.weight.data_ptr()==lm.embed_tokens.weight.data_ptr()
torch.manual_seed(seed)
mem=FrameMemory(arm).cuda()
torch.manual_seed(seed)
rp=list(reader.parameters());mp=list(mem.parameters());wp=enc.params
opt=torch.optim.AdamW([{'params':rp,'lr':RATES[0]},{'params':mp,'lr':RATES[1]},{'params':wp,'lr':RATES[2]}],betas=(.9,.95),weight_decay=.01,fused=True)
def hidden(tokens,**kwargs):
    return lm(inputs_embeds=lm.embed_tokens(tokens).bfloat16(),**kwargs)
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    probe=torch.tensor([data['val'][0]['p']],device='cuda')
    ref=hidden(probe,use_cache=False).last_hidden_state
    layer=install(reader)
    torch.testing.assert_close(ref,hidden(probe,use_cache=False).last_hidden_state,atol=0,rtol=0)
del ref
print('init',name,manifest,sum(p.numel() for p in rp),sum(p.numel() for p in mp),flush=True)
def batches(rows,budget=1800):
    start=0
    while start<len(rows):
        end=start+1
        while end<len(rows) and (end-start+1)*max(r['n'] for r in rows[start:end+1])<=budget and end-start<32:end+=1
        yield rows[start:end]
        start=end
def inputs(rows):
    n=max(r['n'] for r in rows)-1
    x=np.zeros((len(rows),n),dtype='int64')
    for j,r in enumerate(rows):x[j,:r['n']-1]=r['p']+r['y'][:-1]
    return torch.from_numpy(x).cuda(non_blocking=True)
def tile(rows,on=True,check=False):
    x=inputs(rows)
    b,t,y,start=indices(rows)
    valid,gold,ignore=masks(rows)
    aux={}
    if on:
        z=banks.get(rows)
        kv=mem.project(z)
        def read(h):
            delta,s=mem(h,kv,valid.repeat_interleave(8,-1))
            aux['scores']=s
            if not torch.is_grad_enabled():
                top,idx=s.topk(16,dim=-1,sorted=False)
                top=top[b,t].float().softmax(-1)
                hits=gold[b[:,None,None],idx[b,t]//8].float()
                aux['sparse']=torch.stack([hits.mean((1,2)),(hits*top).sum(-1).mean(-1)],1)
            if check:
                aux['ratio']=delta.detach().float().norm()/h.detach().float().norm()
            return h+delta
        layer.read=read
    else:layer.read=None
    # Right padding is invisible to all earlier real tokens under causal SDPA.
    out=hidden(x,use_cache=False).last_hidden_state
    layer.read=None
    loss=F.cross_entropy(reader.lm_head(out[b,t]).float(),y,reduction='none')
    if not on:return loss,b
    s=aux['scores']
    acc,logits=access(s,b,t,gold,ignore,valid)
    if check:
        with torch.no_grad():
            first=s[torch.arange(len(rows),device='cuda'),t[start]].float()
            ref=first.masked_fill(ignore.repeat_interleave(8,-1)[:,None],-torch.inf).softmax(-1)
            expected=-((ref*gold.repeat_interleave(8,-1)[:,None]).sum(-1)).log().mean(-1)
            torch.testing.assert_close(expected,acc[start],atol=3e-5,rtol=2e-5)
            assert torch.isfinite(aux['ratio'])
    return loss,acc,logits,b,start,gold,aux.get('ratio'),aux.get('sparse')
@torch.no_grad()
def evaluate(step,off=False):
    reader.eval();mem.eval()
    start_time=sync()
    details=[];sparse=[]
    rows=data['val']
    vectors=[]
    keys=writer.locs(rows)
    zs=[]
    for j in range(0,len(keys),6):
        zs.append(enc.encode(writer.decode(keys[j:j+6]),False))
    banks.set(keys,torch.cat(zs))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for sub in batches(rows):
            ce,ac,logits,b,start,gold,ratio,sp=tile(sub,check=True)
            sparse.append(sp)
            p=logits.softmax(-1).mean(1)
            idx=p.topk(5,dim=-1).indices
            hits=gold[b].gather(1,idx)
            r1=hits[:,0].float()
            mass=(p*gold[b]).sum(-1)
            agg=torch.stack([ce,ac,r1,mass,torch.ones_like(ce)],1)
            if off:
                off_ce,_=tile(sub,False)
                agg=torch.cat([agg,off_ce[:,None]],1)
            qa=torch.zeros((len(sub),agg.size(-1)),device='cuda').index_add_(0,b,agg)
            query=torch.stack([ac[start],r1[start],hits[start].any(1).float(),mass[start],ratio.expand(len(sub))],1)
            off0=torch.tensor([r['ans_offset'] for r in sub],device='cuda')
            pos=torch.arange(len(ce),device='cuda')-start[b]
            ans=(pos>=off0[b]) & (torch.arange(len(ce),device='cuda') < torch.tensor([len(r['y'])-1 for r in sub],device='cuda')[b]+start[b])
            think=pos<off0[b]-2
            part=torch.zeros((len(sub),4),device='cuda').index_add_(0,b,torch.stack([ce*think,think,ce*ans,ans],1))
            all5=(hits[start].sum(-1)==gold.sum(-1)).float()[:,None]
            vectors.append(torch.cat([query,qa,part,all5],1))
    mat=torch.cat(vectors).cpu().double().numpy()
    assert len(mat)==574 and np.isfinite(mat).all()
    fields=['prompt_access','prompt_R1','prompt_R5','prompt_mass','delta_ratio','ce_sum','access_sum','R1_sum','mass_sum','tokens']+(['off_ce_sum'] if off else [])
    fields+=['think_sum','think_tokens','answer_sum','answer_tokens','prompt_all5']
    with open('details.jsonl','a') as f:
        for r,v in zip(rows,mat):
            print(json.dumps(dict(index=r['index'],parent=r['index'],step=step,**dict(zip(fields,v.tolist())))),file=f)
    stats=dict(zip(fields[:5],mat[:,:5].mean(0).tolist()))
    stats.update(zip(['ce','access','R1','mass'],(mat[:,5:9].sum(0)/mat[:,9].sum()).tolist()))
    if off:stats['off_ce']=mat[:,10].sum()/mat[:,9].sum()
    multi=np.array([len(set(r['gold_chunk_ids']))>1 for r in rows])
    stats.update(think_ce=mat[:,-5].sum()/mat[:,-4].sum(),answer_ce=mat[:,-3].sum()/mat[:,-2].sum(),prompt_all5=mat[:,-1].mean(),multi_all5=mat[multi,-1].mean())
    stats['doc_access_acc'],stats['top16_mass']=torch.cat(sparse).mean(0).tolist()
    log('val',step,seconds=sync()-start_time,**stats)
    reader.train();mem.train();banks.z=None
def verify():
    torch.use_deterministic_algorithms(True)
    # Compare direct autograd and boundary-gradient replay on an actual QA and
    # two copies of the same small bank. Keep the gold chunk and its local frame ids.
    r=data['val'][0]
    start=r['loc'][0];g=r['gold_chunk_ids'][0]
    n=min(4,r['loc'][1]);j=min(max(0,g-1),r['loc'][1]-n)
    zrow=dict(r,loc=[start+j,n],gold_chunk_ids=[g-j])
    test=[zrow,zrow]
    rgb=writer.decode([(start+j,n)])
    f=tuple(x[:n] for x in enc.vision(rgb))
    def run(direct):
        opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(direct):z=enc.text(f)
        if not direct:z.requires_grad_()
        banks.set(writer.locs(test),z)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            ce,ac,*_=tile(test,check=True)
            loss=(ce+.1*ac).mean()
        loss.backward()
        if not direct:
            enc.saved=[(f,z.detach())]
            enc.backward(z,True)
        assert all(p.grad is None for p in enc.w.visual.parameters())
        assert all(p.grad is not None for p in wp+rp+mp)
        return loss.item()
    loss=run(True)
    refs=[p.grad.cpu() for p in wp+mp]
    loss2=run(False)
    assert loss==loss2
    worst=0.
    for p,r0 in zip(wp+mp,refs):
        u=r0.cuda()
        norm=u.norm().item()
        err=(p.grad-u).norm().item()/max(1e-12,norm)
        assert math.isfinite(err) and err<1.e-4,(p.shape,err)
        worst=max(worst,err)
    print('direct vs replay OK',loss,len(refs),'max_relative_grad_l2',worst)
    opt.zero_grad(set_to_none=True)
    banks.z=None
    del enc.test_feats
    torch.use_deterministic_algorithms(False)
def training(step,rows,rgb):
    n=sum(len(r['y']) for r in rows)
    fac=factor(step)
    for g,rate in zip(opt.param_groups,RATES):g['lr']=fac*rate
    opt.zero_grad(set_to_none=True)
    z=enc.encode(rgb,True)
    keys=writer.locs(rows)
    banks.set(keys,z)
    vectors=[]
    # Length grouping only changes microbatch padding, not the optimizer batch.
    for sub in batches(sorted(rows,key=lambda r:r['n'])):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            ce,acc,*_=tile(sub,check=step<=2)
            loss=(ce.sum()+.1*acc.sum())/n
        loss.backward()
        vectors.append(torch.stack([ce.detach().sum(),acc.detach().sum()]))
    banks.z=None
    enc.backward(z,check=step in (1,2,STABLE,TOTAL))
    rn,mn,wn=[torch.nn.utils.get_total_norm([p.grad for p in group if p.grad is not None],foreach=True) for group in [rp,mp,wp]]
    if step in [1,2,STABLE,TOTAL]:
        assert all(p.grad is not None for p in wp+mp+rp)
        assert all(p.grad is None for p in enc.w.visual.parameters())
        norms={f'{i}':enc.lm.layers[i].mlp.down_proj.weight.grad.norm().item() for i in [0,13,27]}
        assert min(norms.values())>0 and min(rn,mn,wn)>0
        log('grad',step,writer_layers=norms,writer=wn.item(),reader=rn.item(),mem=mn.item())
    total=torch.nn.utils.clip_grad_norm_(rp+mp+wp,1.,error_if_nonfinite=True,foreach=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    ce,ac=torch.stack(vectors).sum(0)/n
    return torch.stack([ce,ac,rn,mn,wn,total]).tolist(),n,len(z)
def train():
    start=0
    if Path('resume.pt').exists():
        ck=torch.load('resume.pt',weights_only=True,map_location='cpu',mmap=True)
        assert ck['init']==name and ck['manifest']==manifest and ck['rates']==RATES
        start=ck['step']
        lm.load_state_dict(ck['reader']);mem.load_state_dict(ck['mem']);enc.lm.load_state_dict(ck['writer'])
        opt.load_state_dict(ck['optimizer'])
        del ck
        Path('resume.pt').unlink()
        print('resume',start)
    if '--verify' in sys.argv or not start:verify()
    if '--verify' in sys.argv:return
    if start:del enc.test_feats
    if start:
        for fn in ('metrics.jsonl','details.jsonl'):
            p=Path(fn)
            if not p.exists():continue
            kept=[]
            for line in p.read_text().splitlines():
                try:r=json.loads(line)
                except ValueError:continue
                if r['step']<start or (r['step']==start and r.get('split') in ('train','grad')):kept.append(line)
            tmp=p.with_suffix('.restore')
            tmp.write_text(''.join(x+'\n' for x in kept))
            tmp.replace(p)
        if start in (100,STABLE,TOTAL) or start%500==0:evaluate(start)
        if start==TOTAL:
            save(TOTAL,True)
            log('complete',TOTAL)
            return
    fut=writer.prefetch(data['steps'][start])
    for step in range(start+1,TOTAL+1):
        t=sync()
        rgb=fut.result()
        if step<TOTAL:fut=writer.prefetch(data['steps'][step])
        wait=time.time()-t
        torch.cuda.reset_peak_memory_stats()
        vals,nt,nz=training(step,data['steps'][step-1],rgb)
        del rgb
        dt=sync()-t
        ce,acc,rn,mn,wn,gn=vals
        log('train',step,qa=len(data['steps'][step-1]),tokens=nt,chunks=nz,seconds=dt,wait=wait,peak_GB=torch.cuda.max_memory_allocated()/1e9,
            ce=ce,access=acc,grad_reader=rn,grad_mem=mn,grad_writer=wn,total_norm=gn,clip_scale=min(1.,1./(gn+1e-6)),lr_factor=factor(step))
        if step in (100,STABLE) or step%500==0:save(step,False)
        if step in (100,STABLE,TOTAL) or step%500==0:evaluate(step)
    save(TOTAL,True)
    log('complete',TOTAL)
if __name__=='__main__':train()
