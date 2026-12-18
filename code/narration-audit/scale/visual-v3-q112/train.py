from model import *
import hashlib
from checks import check
keys=['rec','access','R1','R5','mass','sparse_mass','sparse_R1','entropy','normalized_entropy','effective_slots','top1_weight','self_mass','self_top1','frame_R1','dense_entropy','beta']
keys += [f'{group}_{n}' for group in ('read_pos','top1_pos') for n in range(1,9)]
sizes=(2,4,8,16,28,56)
perm=torch.randperm(112,generator=torch.Generator().manual_seed(372112)).to(dev)
keys+=['per_head_R1','token_R1','token_R5','token_access','aggregate_access','spatial_R1']+[f'group_{n}_R1' for n in sizes]
@torch.no_grad()
def metrics(rec,access,s,j,net,full=True):
    dense=s.float().softmax(-1)
    ch=dense.view(B,112,4,B,8).sum(-1)
    tok=ch.mean(2)
    p=tok.mean(1)
    rank=p.argsort(-1,descending=True)
    values=[rec.detach(),access.detach(),(rank[:,0]==ii).float().mean(),(rank[:,:5]==ii[:,None]).any(1).float().mean(),p.diag().mean()]
    if full:
        vals,idx=s.topk(16,dim=-1,sorted=False)
        weights=vals.float().softmax(-1)
        sp=torch.zeros(B,B,device=dev).scatter_add_(1,(idx//8).reshape(B,-1),weights.reshape(B,-1))/(112*4)
        top=idx.gather(-1,vals.argmax(-1,keepdim=True)).squeeze(-1)
        gold=ii*8+j
        entropy=-torch.special.xlogy(weights,weights).sum(-1).mean()
        values.extend([sp.diag().mean(),(sp.argmax(-1)==ii).float().mean(),entropy,entropy/math.log(16),
            weights.square().sum(-1).reciprocal().mean(),weights.amax(-1).mean(),
            ((idx==gold[:,None,None,None])*weights).sum(-1).mean(),(top==gold[:,None,None]).float().mean(),
            (dense.mean((1,2)).argmax(-1)==gold).float().mean(),-torch.special.xlogy(dense,dense).sum(-1).mean(),
            32*(net.mem_q_norm*net.mem_k_norm).mean()])
        values.extend((torch.zeros(8,device=dev).scatter_add_(0,(idx%8).flatten(),weights.flatten())/(B*112*4)).unbind())
        values.extend((F.one_hot(top%8,num_classes=8).float().mean((0,1,2))).unbind())
        values.extend([(ch.argmax(-1)==ii[:,None,None]).float().mean(),
            (tok.argmax(-1)==ii[:,None]).float().mean(),
            (tok.topk(5,dim=-1).indices==ii[:,None,None]).any(-1).float().mean(),
            -tok[ii,:,ii].clamp_min(1e-30).log().mean(),
            -p.diag().clamp_min(1e-30).log().mean(),
            (ch.mean(1).argmax(-1)==ii[:,None]).float().mean()])
        shuffled=tok[:,perm]
        for n in sizes:
            subset=shuffled.reshape(B,112//n,n,B).mean(2)
            values.append((subset.argmax(-1)==ii[:,None]).float().mean())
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
def run(banks):
    check(banks[24])
    torch.manual_seed(42)
    net=Model().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=1e-4,betas=(.9,.95),weight_decay=.01,fused=True)
    manifest=hashlib.sha256(Path('manifest.json').read_bytes()).hexdigest()
    rng=np.random.default_rng(372112)
    js=torch.tensor(rng.random((128,B,8)).argsort(-1),device=dev).permute(2,0,1).contiguous()
    frames=[torch.full_like(ii,f) for f in range(8)]
    best=math.inf
    step=0
    def save(tag,stats):
        tmp=tag+'.tmp'
        torch.save(dict(model=net.state_dict(),step=step,metrics=stats,manifest_sha256=manifest,seed=42,layer=26,architecture="v3_q112_frame_keys"),tmp)
        os.replace(tmp,tag+'.pt')
    assess(net,0,banks,range(24),frames,'val')
    for epoch in range(8):
        results=[]
        torch.cuda.synchronize()
        start=time.time()
        for i in rng.permutation(128).tolist():
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,r,a,s=net(banks[i+24],js[epoch,i])
            loss.backward()
            if step in (1,1023):
                grad={n:p.grad.norm().item() for n,p in net.named_parameters()}
                assert all(math.isfinite(x) and x>0 for x in grad.values())
                emit(step=step+1,split='grad',norms=grad)
            opt.step()
            step+=1
            results.append(metrics(r,a,s,js[epoch,i],net,False))
        stacked=torch.stack(results).cpu()
        assert torch.isfinite(stacked).all()
        emit(step=step,split='train_online',seconds=time.time()-start,peak_GB=torch.cuda.max_memory_allocated()/1e9,**aggregate(stacked))
        stats=assess(net,step,banks,range(24),frames,'val')
        score=stats['rec']+.1*stats['access']
        if score<best:
            best=score
            save('best',stats)
    save('last',stats)
    assess(net,step,banks,range(24,152),frames,'train_final')
    emit(step=step,split='complete',peak_GB=torch.cuda.max_memory_allocated()/1e9)
