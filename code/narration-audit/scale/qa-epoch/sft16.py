from memory import *
from transformers import AutoTokenizer
import sys,contextlib,collections,re
arm=int(sys.argv[1])
name=['scratch','pretrained_125504'][arm]
TOTAL,WARM,STABLE=2906,145,2615
RATES=(3.5e-6,3.5e-5)
def factor(step):
    if step<=WARM:return step/WARM
    if step<=STABLE:return 1.
    return 0.1**((step-STABLE)/(TOTAL-STABLE))
assert factor(WARM)==factor(STABLE)==1 and factor(TOTAL)==.1
seed=42
torch.manual_seed(seed)
data=json.load(open('qa.json'))
manifest=hashlib.sha256(Path('qa.json').read_bytes()).hexdigest()
assert manifest=='c6443b75b59fdfb5f930e39c305522fcd6a719ecaae682c5ecee6c771b24b2aa'
src_rows=[r for b in data['steps'] for r in b]
data['steps']=[src_rows[i:i+16] for i in range(0,len(src_rows),16)]
assert len(src_rows)==46485 and len(data['steps'][-1])==5
manifest=hashlib.sha256((manifest+'|bs16|'+str((TOTAL,WARM,STABLE,RATES))).encode()).hexdigest()
print('recipe',TOTAL,WARM,STABLE,RATES,len(src_rows),manifest)
assert len(data['val'])==574 and len(data['steps'])==TOTAL
assert len({r['index'] for step in data['steps'] for r in step})==46485
assert not {r['video_uid'] for step in data['steps'] for r in step}.intersection(r['video_uid'] for r in data['val'])
def log(split,step,**kw):
    line=json.dumps(dict(split=split,step=step,arm=name,time=time.time(),**kw),allow_nan=False)
    print(line,flush=True)
    with open('metrics.jsonl','a') as f:print(line,file=f)
def sync():
    torch.cuda.synchronize()
    return time.time()
def save(step,final):
    d=dict(mem=mem.state_dict(),step=step,seed=seed,init=name,manifest=manifest,layer=26,topk=16,
           global_batch=16,wsd=(WARM,STABLE,TOTAL),rates=RATES,reader=lm.state_dict(),arch='mean_qk_sft',reader_id=READER_ID)
    if not final:d['optimizer']=opt.state_dict()
    path='final.pt' if final else 'resume.pt'
    torch.save(d,path+'.tmp')
    os.replace(path+'.tmp',path)
    if step==STABLE:
        os.link(path,'predecay.tmp');os.replace('predecay.tmp','predecay.pt')
    print('saved',step,time.time())
class Banks:
    def __init__(self):
        self.z=None
        self.count=[0,0]
    def ensure(self,rows):
        for r in rows:
            a,start,n=r['loc']
            while self.count[a]<start+n:
                i=self.count[a]//512
                p=Path(f'cache/{a}-{i}.pt')
                while not p.exists():time.sleep(.4)
                z=torch.load(p,map_location='cpu',weights_only=True)
                assert z.shape==(min(512,len(self.z[a])-512*i),8,2048)
                self.z[a][512*i:512*(i+1)].copy_(z,non_blocking=True)
                self.count[a]+=len(z)
    def get(self,rows):
        slots=max(r['loc'][2] for r in rows)
        loc=np.array([r['loc'] for r in rows])
        # Gather both source shards using one flat index; pad positions point at frame 0.
        offsets=loc[:,1]+loc[:,0]*data['sizes'][0]
        idx=np.arange(slots)[None,:]+offsets[:,None]
        idx[np.arange(slots)[None,:]>=loc[:,2,None]]=0
        return self.full[torch.from_numpy(idx).cuda(non_blocking=True)].flatten(1,2)
    def allocate(self):
        self.full=torch.empty((sum(data['sizes']),8,2048),device='cuda',dtype=torch.bfloat16)
        self.z=self.full.split(data['sizes'])
        assert len(self.z)==2
banks=Banks()
banks.allocate()
rid='./Qwen3-VL-2B-Thinking'
tokenizer=AutoTokenizer.from_pretrained(rid)
end_think=tokenizer.convert_tokens_to_ids('</think>')
for r in data['val']+[row for batch in data['steps'] for row in batch]:
    assert r['y'].count(end_think)==1
    r['ans_offset']=r['y'].index(end_think)+2
    assert r['ans_offset']<len(r['y'])-1
    x,y,*_=prepare_reader_tokens(r,tokenizer)
    assert x.tolist()==r['p']+r['y'] and y.tolist()==[-100]*len(r['p'])+r['y']
reader=Qwen3VLForConditionalGeneration.from_pretrained(rid,dtype=torch.bfloat16,attn_implementation='sdpa')
remove_reader_visual(reader)
reader=reader.float().cuda().train()
lm=reader.model.language_model
assert reader.lm_head.weight.data_ptr()==lm.embed_tokens.weight.data_ptr()
torch.manual_seed(seed)
mem=FrameMemory(arm).cuda()
torch.manual_seed(seed)
rp=list(reader.parameters());mp=list(mem.parameters())
opt=torch.optim.AdamW([{'params':rp,'lr':RATES[0]},{'params':mp,'lr':RATES[1]}],betas=(.9,.95),weight_decay=.01,fused=True)
def hidden(tokens,**kwargs):
    return lm(inputs_embeds=lm.embed_tokens(tokens).bfloat16(),**kwargs)
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    probe=torch.tensor([data['val'][0]['p']],device='cuda')
    ref=hidden(probe,use_cache=False).last_hidden_state
    layer=install(reader)
    torch.testing.assert_close(ref,hidden(probe,use_cache=False).last_hidden_state,atol=0,rtol=0)
del ref
print('init',name,manifest,sum(p.numel() for p in rp),sum(p.numel() for p in mp),flush=True)
def batches(rows,budget=7200):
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
    return loss,acc,logits,b,start,gold,aux.get('ratio')
@torch.no_grad()
def evaluate(step,off=False):
    reader.eval();mem.eval()
    start_time=sync()
    details=[]
    rows=data['val']
    vectors=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for sub in batches(rows):
            ce,ac,logits,b,start,gold,ratio=tile(sub,check=True)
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
            print(json.dumps(dict(index=r['index'],parent=r['video_uid'],step=step,**dict(zip(fields,v.tolist())))),file=f)
    stats=dict(zip(fields[:5],mat[:,:5].mean(0).tolist()))
    stats.update(zip(['ce','access','R1','mass'],(mat[:,5:9].sum(0)/mat[:,9].sum()).tolist()))
    if off:stats['off_ce']=mat[:,10].sum()/mat[:,9].sum()
    multi=np.array([len(set(r['gold_chunk_ids']))>1 for r in rows])
    stats.update(think_ce=mat[:,-5].sum()/mat[:,-4].sum(),answer_ce=mat[:,-3].sum()/mat[:,-2].sum(),prompt_all5=mat[:,-1].mean(),multi_all5=mat[multi,-1].mean())
    log('val',step,seconds=sync()-start_time,**stats)
    reader.train();mem.train()
def training(step,rows):
    n=sum(len(r['y']) for r in rows)
    fac=factor(step)
    for g,rate in zip(opt.param_groups,RATES):g['lr']=fac*rate
    opt.zero_grad(set_to_none=True)
    vectors=[]
    for sub in batches(rows):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            ce,acc,*_=tile(sub,check=step<=2)
            loss=(ce.sum()+.1*acc.sum())/n
        loss.backward()
        vectors.append(torch.stack([ce.detach().sum(),acc.detach().sum()]))
    rn=torch.nn.utils.get_total_norm([p.grad for p in rp if p.grad is not None],foreach=True)
    mn=torch.nn.utils.get_total_norm([p.grad for p in mp if p.grad is not None],foreach=True)
    if step in (1,2,TOTAL):
        norms={k:p.grad.norm().item() for k,p in mem.named_parameters()}
        assert all(math.isfinite(x) and (x>0 or (not arm and step==1 and k=='v_proj.weight')) for k,x in norms.items()),norms
        assert rn>0 and all(p.grad is not None for p in rp)
        log('grad',step,norms=norms,reader=rn.item(),mem=mn.item())
    total=torch.nn.utils.clip_grad_norm_(rp+mp,1.,error_if_nonfinite=True,foreach=True)
    opt.step()
    ce,ac=torch.stack(vectors).sum(0)/n
    return torch.stack([ce,ac,rn,mn,total]),n,fac
def run():
    start=0
    if Path('resume.pt').exists():
        saved=torch.load('resume.pt',map_location='cpu',weights_only=True)
        assert saved['manifest']==manifest and saved['init']==name
        lm.load_state_dict(saved['reader']);mem.load_state_dict(saved['mem'])
        opt.load_state_dict(saved['optimizer'])
        start=saved['step'];del saved
    banks.ensure(data['val'])
    if not start:evaluate(0)
    k=start
    while k<TOTAL:
        end=min(TOTAL,(k//25+1)*25,STABLE if k<STABLE else TOTAL)
        block=data['steps'][k:end]
        banks.ensure(sum(block,[]))
        t0=sync();torch.cuda.reset_peak_memory_stats()
        records=[];nt=0;elapsed=[]
        for step,rows in enumerate(block,k+1):
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
            a.record()
            vec,n,fac=training(step,rows)
            b.record()
            elapsed.append((a,b))
            nt+=n;records.append(vec)
        dt=sync()-t0
        v=torch.stack(records).cpu().numpy()
        assert np.isfinite(v).all()
        durations=[a.elapsed_time(b) for a,b in elapsed]
        with open('clipping.jsonl','a') as fp:
            for j,(row,vals) in enumerate(zip(block,v),k+1):
                ce,ac,rn,mn,gn=map(float,vals)
                rec=dict(step=j,qa=len(row),tokens=sum(len(r['y']) for r in row),reader_norm=rn,memory_norm=mn,total_norm=gn,clip_scale=min(1.,1./(gn+1e-6)),ce=ce,access=ac,lr_factor=factor(j))
                print(json.dumps(rec,allow_nan=False),file=fp)
        log('train',step,seconds=dt,peak_GB=torch.cuda.max_memory_allocated()/1e9,qa_s=sum(map(len,block))/dt,tokens_s=nt/dt,ce=float(v[:,0].mean()),access=float(v[:,1].mean()),grad_reader=float(v[:,2].mean()),grad_mem=float(v[:,3].mean()),clipped=float((v[:,4]>1).mean()),lr_factor=fac,step_ms=np.percentile(durations,[50,95]).tolist())
        if step%100==0 or step==TOTAL:evaluate(step)
        if step%200==0 or step in (STABLE,TOTAL):save(step,step==TOTAL)
        k=step
    log('complete',TOTAL)
if __name__=='__main__':run()
