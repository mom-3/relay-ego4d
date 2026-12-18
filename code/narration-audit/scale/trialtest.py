import torch.nn.functional as F
import torch,math,numpy as np
torch.set_num_threads(2)
steps=8803
s=open('train_wsd.py').read()
exec(s[s.index('warm=max'):s.index('@torch.no_grad()')])
assert warm==352 and stable_end==7923 and lr(352)==lr(7923)==1e-4 and lr(steps)==1e-5
assert all(lr(i)<lr(i-1) for i in range(7924,8804))
print(warm,stable_end,decay,lr(steps))
exec(s[s.index('def objective'):s.index('def save(')].replace("'cuda'","'cpu'").replace('"cuda"','"cpu"'))
def score(x,y):return x
def emit(**k):print(k);assert abs((k['early_loss']*12+k['later_loss']*10)/22-k['val_loss'])<1e-5
step=0;validation=[(torch.randn(22,4,64),torch.randn(22,4),torch.randint(64,(22,)),[6,9,7])]
validate()
