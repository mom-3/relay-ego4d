from memory import *
from transformers import Qwen3VLConfig
torch.set_grad_enabled(False)
rows=json.load(open('val.json'))
ck=torch.load('final.pt',map_location='cpu',weights_only=True,mmap=True)
assert ck['step']==2906 and ck['global_batch']==16 and ck['manifest']=='f5b8bfbb99f5e25b173775051694da3c6f10beff87c4dc339a8a55ba67b926e3'
print('checkpoint',ck['step'],ck['init'])
cfg=Qwen3VLConfig.from_pretrained('./config.json')
cfg._attn_implementation='sdpa'
cfg.text_config._attn_implementation='sdpa'
reader=Qwen3VLForConditionalGeneration(cfg)
remove_reader_visual(reader)
reader=reader.float().cuda().eval()
lm=reader.model.language_model
lm.load_state_dict(ck['reader'],strict=True)
mem=FrameMemory(False).cuda().eval()
mem.load_state_dict(ck['mem'],strict=True)
layer=install(reader)
cache=[torch.cat([torch.load(f'cache/{a}-{i}.pt',map_location='cpu',weights_only=True) for i in range(9)]).cuda() for a in range(2)]
def batches(rows):
    start=0
    while start<len(rows):
        end=start+1
        while end<len(rows) and (end-start+1)*max(r['n'] for r in rows[start:end+1])<=7200 and end-start<32:end+=1
        yield rows[start:end]
        start=end
def batch(rows):
    n=max(r['n'] for r in rows)-1
    x=np.zeros((len(rows),n),dtype='int64')
    for j,r in enumerate(rows):x[j,:r['n']-1]=r['p']+r['y'][:-1]
    x=torch.from_numpy(x).cuda()
    b,t,y,start=indices(rows)
    valid,gold,ignore=masks(rows)
    z=cache[0].new_zeros(len(rows),valid.size(1),8,2048)
    for i,r in enumerate(rows):
        a,o,k=r['loc']
        z[i,:k]=cache[a][o:o+k]
        z[i,k:]=cache[0][0]
    kv=mem.project(z.flatten(1,2))
    box={}
    def read(h):
        delta,s=mem(h,kv,valid.repeat_interleave(8,-1))
        box['s']=s
        return h+delta
    layer.read=read
    out=lm(inputs_embeds=lm.embed_tokens(x).bfloat16(),use_cache=False).last_hidden_state
    layer.read=None
    scores=box['s']
    acc,logits=access(scores,b,t,gold,ignore,valid)
    ids,prob=mem.selected
    ids=ids[b,t]//8
    prob=prob[b,t]
    assert valid[b[:,None,None],ids].all()
    hit=gold[b[:,None,None],ids]
    assert (prob.sum(-1)-1).abs().max()<1e-5
    dense=logits.softmax(-1).mean(1)
    mass=(dense*gold[b]).sum(1)
    r1=gold[b].gather(1,dense.argmax(-1,keepdim=True)).flatten()
    hist=torch.zeros_like(dense).scatter_add_(1,ids.flatten(1),prob.flatten(1)/4)
    counts=torch.zeros_like(dense).scatter_add_(1,ids.flatten(1),torch.ones_like(prob.flatten(1)))
    allgold=((counts>0)|~gold[b]).all(-1)
    sparse=(prob*hit).sum(-1).mean(-1)
    assert torch.allclose(sparse,(hist*gold[b]).sum(-1),atol=1e-6)
    vec=torch.stack([hit.float().mean((1,2)),sparse,hit.any(-1).float().mean(-1),hit.flatten(1).any(-1).float(),allgold.float(),mass,r1.float(),acc,gold[b].float().sum(-1)/valid[b].sum(-1),gold[b].gather(1,hist.argmax(-1,keepdim=True)).flatten().float()],1).cpu().double()
    assert torch.isfinite(vec).all()
    for r,u in zip(rows,vec.split([len(r['y']) for r in rows])):
        e=r['y'].index(151668)
        for label,sl in [('prompt',u[:1]),('targets',u),('think',u[:e]),('answer',u[e+2:-1])]:
            assert len(sl)>0
            yield [r['index'],len(r['gold_chunk_ids']),label,len(sl),*sl.mean(0).tolist()]
with torch.autocast('cuda',dtype=torch.bfloat16),open('slots.jsonl','w') as f:
    for sub in batches(rows):
        for record in batch(sub):print(json.dumps(record),file=f)
print('complete',len(rows))
