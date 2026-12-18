import torch,math
torch.set_num_threads(3)
d=torch.load('resume.pt',map_location='cpu',mmap=True,weights_only=True)
opt=d['optimizer'];t=d['step']
print(t)
for group in opt['param_groups']:
 b1,b2=group['betas'];lr=group['lr'];eps=group['eps']
 print('group',len(group['params']),b1,b2,lr,eps,group['weight_decay'])
 for j,idx in enumerate(group['params']):
    s=opt['state'][idx]
    if len(group['params'])>10 and j not in (0,2,50,150,230,len(group['params'])-1):continue
    m=s['exp_avg'].flatten()[::13]
    v=s['exp_avg_sq'].flatten()[::13]
    denom=(v/(1-b2**t)).sqrt()
    u=m/(1-b1**t)/(denom+eps)*lr
    print(idx,tuple(s['exp_avg'].shape),int(s['step']), 'adaptive_update_rms',float(u.square().mean().sqrt()),'below_eps',float((denom<eps).float().mean()))
