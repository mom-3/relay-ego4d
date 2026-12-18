import torch,re
G=8
CAP=384
GROUPS=4
STEPS=50
TEMP=1.
def normalize(x):
    return ' '.join(w for w in re.findall(r"\w+",x.casefold()) if w not in ('the','a','an'))
def correct(text,gold):
    if text.count('</think>')!=1 or '<think>' in text or '<|' in text:return 0
    final=text.partition('</think>')[2].strip()
    return int(bool(normalize(final)) and normalize(final)==normalize(gold))
def advantage(hit,length):
    r=torch.tensor(hit,dtype=torch.float32)-.2*((torch.tensor(length)-288)/96).clamp(0,1)
    return (r-r.mean())/(r.std(correction=1)+1e-4)
def objective(logp,adv,n,old=None):
    ratio=(logp-(logp.detach() if old is None else old)).exp()
    return -torch.minimum(ratio*adv,ratio.clamp(.8,1.28)*adv).sum()/n
def test():
    assert correct('x</think> The red bowl.','a red bowl') and not correct('red bowl','red bowl')
    assert not correct('x</think>red or green','red')
    a=advantage([0,1],[120,120]);assert abs(a[1].item()-.70699)<1e-4
    x=torch.ones(2,requires_grad=True)
    objective(x,a,7).backward()
    torch.testing.assert_close(x.grad,-a/7)
    x=torch.tensor([-.5,.5],requires_grad=True)
    objective(x,a,2,torch.zeros_like(x)).backward()
    assert x.grad.abs().sum()==0
    print('objective tests passed')
if __name__=='__main__':test()
