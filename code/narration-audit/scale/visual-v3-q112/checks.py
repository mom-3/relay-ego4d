from model import *
def check(bank):
    torch.manual_seed(42)
    m=Model().cuda()
    j=ii%8
    with torch.autocast('cuda',dtype=torch.bfloat16):
        loss,r,a,s=m(bank,j)
    assert s.shape==(64,112,4,512)
    assert int((frame_ids!=j[:,None]).sum()*112)==50176
    expected=-s.float().softmax(-1).view(64,112,4,64,8).sum(-1)[ii,:,:,ii].log().mean()
    torch.testing.assert_close(a,expected)
    loss.backward()
    assert m.o_proj.weight.grad.norm()>0 and m.q_proj.weight.grad.norm()>0
    assert m.v_proj.weight.grad.norm()==0
    torch.optim.AdamW(m.parameters(),lr=1e-4,betas=(.9,.95),weight_decay=.01,fused=True).step()
    m.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        kv=m.write(bank)
        _,r,_,_=m(bank,j,kv)
        with torch.no_grad():
            z=kv[-1].clone()
            z[ii,j]=1000
            _,alt,_,_=m(bank,j,(kv[0],kv[1],z))
            torch.testing.assert_close(r.detach(),alt)
    r.backward()
    norms={k:p.grad.norm().item() for k,p in m.named_parameters()}
    assert all(math.isfinite(x) and x>0 for x in norms.values()),norms
    print('smoke OK: query mask, gold mass, rec-only grad after first update',norms)
