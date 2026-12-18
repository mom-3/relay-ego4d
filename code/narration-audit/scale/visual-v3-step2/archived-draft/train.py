from model import *
import hashlib
keys=['rec','access','R1','R5','mass','sparse_mass','sparse_R1']
def metrics(rec,access,s,full=True):
    p=s.float().softmax(-1).view(B,112,4,B,56).sum(-1).mean((1,2))
    rank=p.argsort(-1,descending=True)
    values=[rec,access,(rank[:,0]==ii).float().mean(),(rank[:,:5]==ii[:,None]).any(1).float().mean(),p.diag().mean()]
    if full:
        vals,idx=s.topk(64,dim=-1,sorted=False)
        weights=vals.float().softmax(-1)
        sp=torch.zeros(B,B,device=dev).scatter_add_(1,(idx//56).reshape(B,-1),weights.reshape(B,-1))/(112*4)
        values.extend([sp.diag().mean(),(sp.argmax(-1)==ii).float().mean()])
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
        for j in frames:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                _,r,a,s=net(banks[i],j)
            records.append(metrics(r,a,s))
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
        torch.save(dict(model=net.state_dict(),step=step,metrics=stats,manifest_sha256=manifest,seed=42,layer=26),tmp)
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
            if step in (0,1023):
                grad={n:p.grad.norm().item() for n,p in net.named_parameters()}
                assert all(math.isfinite(x) and x>0 for x in grad.values())
                emit(step=step+1,split='grad',norms=grad)
            opt.step()
            step+=1
            results.append(metrics(r,a,s,False))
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
