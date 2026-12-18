from val_cache import build
from model import Model,ii,B
import torch,hashlib,numpy as np,time,json
from pathlib import Path
@torch.no_grad()
def main():
    model=Model().cuda().requires_grad_(False).eval()
    ckpt=torch.load('best.pt',map_location='cpu',weights_only=True)
    assert ckpt['step']==1024 and ckpt['manifest_sha256']==hashlib.sha256(Path('manifest.json').read_bytes()).hexdigest()
    model.load_state_dict(ckpt['model'],strict=True)
    beta=(32*(model.mem.mem_q_norm*model.mem.mem_k_norm).mean()).item()
    banks=build()
    stats=[]
    for i,bank in enumerate(banks):
        for f in range(8):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                _,rec,acc,s=model(bank,torch.full_like(ii,f))
            top,idx=s.topk(64,dim=-1,sorted=False)
            for ratio in [.75,1.,34.9980278/beta,1.25,1.5,2.,3.,4.]:
                z=s.float()*ratio
                t=top.float()*ratio
                p=z.softmax(-1)
                q=t.softmax(-1)
                ch=p.view(B,112,4,B,56).sum(-1)
                g=ch.permute(0,3,1,2)[ii,ii]
                avg=ch.mean((1,2))
                raw=-g.clamp_min(1e-35).log().mean((1,2))
                if ratio==1.:torch.testing.assert_close(raw.mean(),acc,atol=2e-6,rtol=1e-6)
                def H(prob):return -torch.special.xlogy(prob,prob).sum(-1)
                def mean(y):return y.mean((1,2))
                sub=dict(std=mean(z.std(-1,correction=0)),span=mean(t.max(-1).values-t.min(-1).values),dense_H=mean(H(p)),top64_H=mean(H(q)),chunk_H=mean(H(ch)),image_H=H(avg),effective=mean(1/q.square().sum(-1)),top1=mean(q.max(-1).values),retained=mean(p.gather(-1,idx).sum(-1)),sparse_gold=mean((q*(idx//56==ii[:,None,None,None])).sum(-1)),mass=avg.diag(),access=raw,agg=-avg.diag().log(),R1=(avg.argsort(-1,descending=True)[:,0]==ii).float())
                stats.append(torch.stack(list(sub.values()),-1).cpu())
        print('scored',i+1,flush=True)
    np.savez('video.npz',arr=torch.stack(stats).numpy().reshape(24,8,8,64,-1),keys=list(sub),scale=[.75,1.,34.9980278/beta,1.25,1.5,2.,3.,4.],beta=beta)
    print('complete')
if __name__=='__main__':main()
