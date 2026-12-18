import concurrent.futures,pathlib,json,subprocess,os
d=json.load(open('model.json'))
def pre(r):
 p=pathlib.Path('Qwen4')/r['rfilename']
 if not p.is_symlink() or p.exists() or r['size']<3800000000:return
 dest=p.resolve()
 tmp=dest.with_suffix('.partial')
 subprocess.run(['curl','--retry','2','-fsSL',f"https://huggingface.co/{d['id']}/resolve/{d['sha']}/{p.name}",'-o',str(tmp)],check=True)
 assert tmp.stat().st_size==r['size']
 if dest.exists():tmp.unlink()
 else:tmp.rename(dest)
 print(p,flush=True)
with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(pre,sorted(d['siblings'],key=lambda r:-r['size'])))
