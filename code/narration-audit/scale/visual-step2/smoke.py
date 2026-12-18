from train import *
torch.set_grad_enabled(False)
bank=(torch.randn(64,448,2048,dtype=torch.bfloat16,device=dev),torch.randn(64,8,112,2048,dtype=torch.bfloat16,device=dev))
torch.set_grad_enabled(True)
net=Model().cuda()
with torch.autocast('cuda',dtype=torch.bfloat16):
    loss,r,a,s=net(bank,ii%8)
loss.backward()
print('smoke',metrics(r,a,s).tolist(),all(torch.isfinite(p.grad).all() for p in net.parameters()))
