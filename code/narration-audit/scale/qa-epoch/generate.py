from sft import *
@torch.inference_mode()
def generate(rows,limit=896):
    n=len(rows)
    max_len=max(len(r['p']) for r in rows)
    x=torch.zeros((n,max_len),dtype=torch.long)
    mask=torch.zeros_like(x)
    for j,r in enumerate(rows):
        x[j,-len(r['p']):]=torch.tensor(r['p'])
        mask[j,-len(r['p']):]=1
    x=x.repeat(3,1).cuda()
    mask=mask.repeat(3,1).cuda()
    pos=(mask.cumsum(-1)-1).clamp_min(0)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        other=[wrong[r["index"]] for r in rows]
        valid=masks(rows+other)[0].repeat_interleave(8,-1)
        kv=mem.project(banks.get(rows+other))
        def read(h):
            delta=mem(torch.cat([h[:n],h[2*n:]],0),kv,valid)[0]
            return torch.cat([h[:n]+delta[:n],h[n:2*n],h[2*n:]+delta[n:]],0)
        layer.read=read
        cache=None;tokens=[]
        done=torch.zeros((3*n,),device='cuda',dtype=torch.bool)
        for t in range(limit):
            out=hidden(x,attention_mask=mask,position_ids=pos,cache=cache,use_cache=True)
            cache=out.cache
            if t<2:assert cache.get_seq_length()==max_len+t
            x=reader.lm_head(out.last_hidden_state[:,-1]).argmax(-1,keepdim=True)
            tokens.append(x)
            done|=(x[:,0]==151645)|(x[:,0]==151643)
            if t%8==7 and done.all():break
            mask=F.pad(mask,(0,1),value=1)
            pos=pos[:,-1:]+1
        layer.read=None
    texts=tokenizer.batch_decode(torch.cat(tokens,dim=1).tolist(),skip_special_tokens=False)
    return [(r['index'],mode,t.split('<|im_end|>')[0].split('<|endoftext|>')[0],'<|im_end|>' in t or '<|endoftext|>' in t) for r,mode,t in zip(rows*3,['on']*n+['off']*n+['wrong']*n,texts)]
if __name__=='__main__':
    saved=torch.load('final.pt',map_location='cpu',weights_only=True)
    assert saved['manifest']==manifest and saved['init']==name and saved['step']==TOTAL
    for state in (saved['reader'],saved['mem']):
        assert all(torch.isfinite(v).all() for v in state.values())
    lm.load_state_dict(saved['reader']);mem.load_state_dict(saved['mem']);del saved
    reader.eval();mem.eval()
    rows=sorted(data['val'],key=lambda r:len(r['p']))
    wrong={r['index']:min((v for v in rows if v['video_uid']!=r['video_uid']),key=lambda v:(abs(v['loc'][2]-r['loc'][2]),(v['index']*1337+r['index']*7331)%100003)) for r in rows}
    json.dump({k:v['index'] for k,v in wrong.items()},open('wrong.json','w'))
    banks.ensure(rows)
    t=sync()
    with open('generated.jsonl.tmp','w') as f:
        for i in range(0,len(rows),48):
            for idx,mode,txt,ended in generate(rows[i:i+48]):
                print(json.dumps(dict(index=idx,mode=mode,text=txt,ended=ended)),file=f)
            f.flush()
            print(i,sync()-t)
    os.replace('generated.jsonl.tmp','generated.jsonl')
    print('generation complete',time.time())
