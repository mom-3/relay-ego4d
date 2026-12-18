from train import *
bank=tuple(torch.randn(shape,device=dev,dtype=torch.bfloat16) for shape in [(64,8,112,2048),(64,8,2048),(64,8,112,2048)])
check(bank)
net=Model().cuda()
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    loss,r,a,s=net(bank,ii%8)
vec=metrics(r,a,s,ii%8,net)
assert len(vec)==len(keys) and torch.isfinite(vec).all()
print(dict(zip(keys,vec.tolist())))
