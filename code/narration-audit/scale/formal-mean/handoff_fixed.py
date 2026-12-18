import torch, time, os, json, hashlib, signal,subprocess
from pathlib import Path
@torch.no_grad()
def verify(val,plan):
    import static_full as full
    torch.manual_seed(42)
    net=full.Model().cuda().eval()
    def evaluate(path):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        step=ck['step']
        assert ck['manifest_sha256']==hashlib.sha256(Path('plan.json').read_bytes()).hexdigest()
        assert step%256==0 and ck['queries']==8*sum(b['n'] for b in plan['banks'][:step//8])
        assert len(ck['optimizer']['state'])==len(ck['model']) and ck['scheduler']['step']==step
        net.load_state_dict(ck['model'],strict=True)
        results=[]
        for bank in val:
            with torch.autocast('cuda',dtype=torch.bfloat16):kv=net.write(bank)
            for j in range(8):
                frame=torch.full_like(full.ii,j)
                with torch.autocast('cuda',dtype=torch.bfloat16):_,r,a,s=net(bank,frame,kv)
                results.append(full.metrics(r,a,s,frame,net))
        stats=full.aggregate(torch.stack(results).cpu())
        delta={k:abs(stats[k]-ck['metrics'][k]) for k in stats}
        print('VAL parity',step,max(delta.values()),{k:delta[k] for k in ['rec','access','R1','R5','mass']},flush=True)
        assert all(delta[k]==0 for k in ['rec','access','R1','R5','mass'])
        assert max(delta.values())<1.e-5
    evaluate(Path('states/step045056.pt'))
    print('ready for checkpoint',flush=True)
    until=time.time()+650
    while time.time()<until:
        latest=sorted(Path('states').glob('step*.pt'))[-1]
        if latest.name=='step045056.pt': time.sleep(.5);continue
        assert latest.name=='step047104.pt'
        evaluate(latest)
        pid=int(subprocess.check_output(['pgrep','-f','^python -u stream.py$']))
        assert pid==50674
        assert json.loads(Path('metrics.jsonl').read_text().splitlines()[-1])['step']==47104
        os.kill(pid,signal.SIGTERM)
        for _ in range(300):
            if not Path('/proc/%d'%pid).exists():break
            time.sleep(.1)
        assert not Path('/proc/%d'%pid).exists()
        print('handoff',time.time(),flush=True)
        return
    raise TimeoutError
