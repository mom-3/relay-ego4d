from pathlib import Path
s=Path('../../archive/restart.py').read_text().replace('import writer','import scratch_writer as writer\nimport subprocess').replace('arm=1','arm=0').replace("name='joint16'","name='scratch16'").replace('budget=4400','budget=1800')
s=s[:s.index("    path='final.pt'")]+"""    root=os.environ['B']
    dest='final.pt' if final else 'resume.pt'
    path='/mnt/train/'+dest
    torch.save(d,path+'.tmp')
    os.replace(path+'.tmp',path)
    if final:
        with open('final.pt.sha256','w') as f:subprocess.run(['sha256sum',path],stdout=f,check=True)
    for attempt in range(3):
        if subprocess.run(['gcloud','storage','cp',path,'metrics.jsonl','details.jsonl']+(['final.pt.sha256'] if final else [])+[root+'/']).returncode==0:break
        time.sleep(15)
    else:raise RuntimeError('save failed')
    if final:os.symlink(path,'final.pt')
    else:os.unlink(path)
"""+s[s.index("    print('saved'"):]
s=s.replace('assert ck[\'manifest\']==manifest','assert ck[\'init\']==name and ck[\'manifest\']==manifest').replace("        del ck\n","        del ck\n        Path('resume.pt').unlink()\n")
s=s.replace('if step in (5,50,STABLE,TOTAL) or step%100==0:save(step,False)','if step in (100,STABLE) or step%500==0:save(step,False)')
s=s.replace("    opt.step()","    opt.step()\n    opt.zero_grad(set_to_none=True)")
s=s.replace("    if '--verify' in sys.argv or not start:verify()", "    if '--verify' in sys.argv or not start:verify()")
Path('scratch.py').write_text(s)
s=Path('../../archive/writer.py').read_text().replace('from base import *','from base import *\nfrom torch.utils.checkpoint import checkpoint')
s=s.replace('            weights={k:p.to(BF) for k,p in layer.named_parameters()}\n            h=torch.func.functional_call(layer,weights,(h,),dict(position_embeddings=rope,attention_mask=None,use_cache=False))','''            def block(x,layer=layer):
                weights={k:p.to(BF) for k,p in layer.named_parameters()}
                return torch.func.functional_call(layer,weights,(x,),dict(position_embeddings=rope,attention_mask=None,use_cache=False))
            h=checkpoint(block,h,use_reentrant=False,preserve_rng_state=False) if torch.is_grad_enabled() else block(h)''')
s=s.replace('if train:self.saved.append((f,z))','if train:self.saved.append((tuple(x.to("cpu",non_blocking=True) for x in f),z))').replace('            y=self.text(f)','            y=self.text(tuple(x.cuda(non_blocking=True) for x in f))')
Path('scratch_writer.py').write_text(s)
