from val_cache import build
from model import Model,ii,B
import torch,hashlib,numpy as np,time
from pathlib import Path
@torch.no_grad()
def main():
    model=Model().cuda().requires_grad_(False).eval()
    ckpt=torch.load('best.pt',map_location='cpu',weights_only=True)
    assert ckpt['step']==1024 and ckpt['manifest_sha256']==hashlib.sha256(Path('manifest.json').read_bytes()).hexdigest()
    model.load_state_dict(ckpt['model'],strict=True)
    banks=build()
    gold=[]; chunk=[]; stats=[]
    for i,bank in enumerate(banks):
        for f in range(8):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                _,rec,acc,s=model(bank,torch.full_like(ii,f))
            p=s.float().softmax(-1).view(B,112,4,B,56).sum(-1)
            g=p.permute(0,3,1,2)[ii,ii]
            assert (g>0).all()
            torch.testing.assert_close(-g.log().mean(),acc,atol=2e-6,rtol=1e-6)
            gold.append(g.cpu())
            chunk.append(p.mean((1,2)).cpu())
            row={}
            for name,t in [('raw',p),('tokens',p.mean(1,keepdim=True)),('heads',p.mean(2,keepdim=True)),('both',p.mean((1,2),keepdim=True))]:
                rank=t.argsort(-1,descending=True)
                row[name+'_R1']=(rank[:,:,:,0]==ii[:,None,None]).float().mean((1,2))
                row[name+'_R5']=(rank[:,:,:,:5]==ii[:,None,None,None]).any(-1).float().mean((1,2))
            row['access']=acc.expand(B)
            row['rec']=rec.expand(B)
            stats.append(torch.stack(list(row.values()),dim=1).cpu())
        print('scored',i+1,flush=True)
    np.savez('scores.npz',gold=torch.stack(gold).numpy().reshape(24,8,B,112,4),chunk=torch.stack(chunk).numpy().reshape(24,8,B,B),stats=torch.stack(stats).numpy().reshape(24,8,B,-1),keys=list(row))
    print('complete')
if __name__=='__main__':main()
