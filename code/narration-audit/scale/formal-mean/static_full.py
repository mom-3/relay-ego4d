from cached_model import *
import hashlib
from checks import check
keys=['rec','access','R1','R5','mass','sparse_mass','sparse_R1','entropy','normalized_entropy','effective_slots','top1_weight','self_mass','self_top1','frame_R1','dense_entropy','beta']
keys += [f'{group}_{n}' for group in ('read_pos','top1_pos') for n in range(1,9)]
@torch.no_grad()
def metrics(rec,access,s,j,net,full=True):
    B=len(j)
    ii=torch.arange(B,device=dev)
    dense=s.float().softmax(-1)
    p=dense.view(B,4,B,8).sum(-1).mean(1)
    rank=p.argsort(-1,descending=True)
    values=[rec.detach(),access.detach(),(rank[:,0]==ii).float().mean(),(rank[:,:5]==ii[:,None]).any(1).float().mean(),p.diag().mean()]
    if full:
        vals,idx=s.topk(16,dim=-1,sorted=False)
        weights=vals.float().softmax(-1)
        sp=torch.zeros(B,B,device=dev).scatter_add_(1,(idx//8).reshape(B,-1),weights.reshape(B,-1))/4
        top=idx.gather(-1,vals.argmax(-1,keepdim=True)).squeeze(-1)
        gold=ii*8+j
        entropy=-torch.special.xlogy(weights,weights).sum(-1).mean()
        values.extend([sp.diag().mean(),(sp.argmax(-1)==ii).float().mean(),entropy,entropy/math.log(16),
            weights.square().sum(-1).reciprocal().mean(),weights.amax(-1).mean(),
            ((idx==gold[:,None,None])*weights).sum(-1).mean(),(top==gold[:,None]).float().mean(),
            (dense.mean(1).argmax(-1)==gold).float().mean(),-torch.special.xlogy(dense,dense).sum(-1).mean(),
            32*(net.mem_q_norm*net.mem_k_norm).mean()])
        values.extend((torch.zeros(8,device=dev).scatter_add_(0,(idx%8).flatten(),weights.flatten())/(B*4)).unbind())
        values.extend((F.one_hot(top%8,num_classes=8).float().mean((0,1))).unbind())
    return torch.stack(values)
def emit(**d):
    line=json.dumps(dict(at=time.time(),**d),allow_nan=False)
    print(line,flush=True)
    with open('metrics.jsonl','a') as f:print(line,file=f)
def aggregate(t):
    return dict(zip(keys,t.mean(0).tolist()))
@torch.no_grad()
def assess(net,step,banks,which,frames,split):
    net.eval()
    records=[]
    for i in which:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            kv=net.write(banks[i])
        for j in frames:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                _,r,a,s=net(banks[i],j,kv)
            records.append(metrics(r,a,s,j,net))
    matrix=torch.stack(records).cpu()
    if not torch.isfinite(matrix).all():raise RuntimeError('nonfinite eval')
    block=matrix.reshape(len(which),len(frames),-1)
    stats=aggregate(matrix)
    emit(split=split,step=step,queries=len(records)*B,**stats)
    with open('details.jsonl','a') as f:
        for i,vec in zip(which,block.tolist()):
            print(json.dumps(dict(split=split,step=step,bank=i,frames=vec,keys=keys)),file=f)
    net.train()
    return stats

def rate(c,t):
    if t<=c['warm']:return c['peak']*t/c['warm']
    if t<=c['stable_end']:return c['peak']
    if t==c['total']:return c['floor']
    return c['peak']*(c['floor']/c['peak'])**((t-c['stable_end'])/(c['total']-c['stable_end']))

def take(stream,ns):
    z=None
    for n in ns:
        while z is None or len(z[0])<n:
            extra=next(stream)
            z=extra if z is None else tuple(torch.cat([x,y]) for x,y in zip(z,extra))
        assert len(z[0])>=n
        yield tuple(x[:n] for x in z)
        z=tuple(x[n:] for x in z)

def run(val,encode,stream,plan):
    cfg=plan['cfg'];banks=plan['banks']
    assert len(banks)*8==cfg['total']
    manifest=hashlib.sha256(Path('plan.json').read_bytes()).hexdigest()
    assert rate(cfg,cfg['warm'])==rate(cfg,cfg['stable_end'])==1e-4
    assert rate(cfg,cfg['total'])==1e-5
    check(val[0])
    torch.manual_seed(cfg['seed'])
    net=Model().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['peak'],betas=(.9,.95),weight_decay=.01,fused=True)
    step=count=0
    best=math.inf
    files=sorted(Path('states').glob('step*.pt'))
    if files:
        d=torch.load(files[-1],map_location='cpu',weights_only=True)
        assert d['manifest_sha256']==manifest and d['scheduler']['config']==cfg
        net.load_state_dict(d['model']);opt.load_state_dict(d['optimizer'])
        step=d['step'];count=d['queries'];best=d['best']
        torch.set_rng_state(d['cpu_rng']);torch.cuda.set_rng_state(d['gpu_rng'])
        print('resume',step,count)
        del d
    frames=[torch.full_like(ii,f) for f in range(8)]
    def evaluate():
        nonlocal best
        stats=assess(net,step,val,range(24),frames,'val')
        score=stats['rec']+.1*stats['access']
        assert math.isfinite(score)
        improved=score<best
        if improved:best=score
        if step==0:return
        state=dict(model=net.state_dict(),optimizer=opt.state_dict(),scheduler=dict(config=cfg,step=step,lr=rate(cfg,step)),
           manifest_sha256=manifest,step=step,queries=count,best=best,seed=cfg['seed'],layer=26,metrics=stats,
           cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),architecture='v3_mean_qk')
        dst=Path(f'states/step{step:06d}.pt')
        torch.save(state,'states/new.tmp')
        os.replace('states/new.tmp',dst)
        if improved:
            os.link(dst,'states/best.tmp');os.replace('states/best.tmp','best.pt')
        print('saved',step,count,score,improved,time.time())
    if step==0:evaluate()
    skip=step//256*32
    if skip==0 and step>=64:skip=8
    widths=[b['n'] for b in banks]
    offset=1536+sum(widths[:skip])
    source=stream(encode,offset)
    pooled=take(source,widths[skip:])
    for first in [0,8]+list(range(32,len(banks),32)):
        if first<skip:continue
        stop=8 if first==0 else min(len(banks),((first//32)+1)*32)
        t=time.time()
        block=[next(pooled) for _ in range(stop-first)]
        block=[(*b,F.normalize(b[0].detach().float(),dim=-1)) for b in block]
        torch.cuda.synchronize()
        cache_s=time.time()-t;t=time.time()
        rng=np.random.default_rng([cfg['shuffle'],first])
        js=[torch.tensor(rng.random((len(z),8)).argsort(-1).T.copy(),device=dev) for z,k,q,_ in block]
        order=[(i,e) for e in range(8) for i in rng.permutation(len(block)).tolist()]
        records=[];weights=[]
        for pos,(i,e) in enumerate(order):
            target=first*8+pos+1
            if target<=step:continue
            assert target==step+1
            j=js[i][e]
            opt.param_groups[0]['lr']=rate(cfg,target)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,r,a,s=net(block[i],j)
            loss.backward()
            if target in [2,64,cfg['warm'],cfg['stable_end'],cfg['total']]:
                norms={k:p.grad.norm().item() for k,p in net.named_parameters()}
                assert all(math.isfinite(x) and x>0 for x in norms.values()),norms
                emit(step=target,split='grad',norms=norms)
            opt.step()
            step=target;count+=len(j)
            records.append(metrics(r,a,s,j,net,False))
            weights.append(len(j))
            if step in [cfg['warm'],cfg['stable_end']]:
                evaluate()
        torch.cuda.synchronize()
        if not records:continue
        values=torch.stack(records).cpu()
        assert torch.isfinite(values).all()
        avg=(values*torch.tensor(weights)[:,None]).sum(0)/sum(weights)
        emit(split='train',step=step,queries=count,lr=rate(cfg,step),cache_seconds=cache_s,train_seconds=time.time()-t,
             peak_GB=torch.cuda.max_memory_allocated()/1e9,**dict(zip(keys,avg.tolist())))
        del block
        if step in (64,256,cfg['total']) or step%2048==0:evaluate()
    assert step==cfg['total'] and count==8*cfg['chunks']
    emit(split='complete',step=step,queries=count,best=best)
