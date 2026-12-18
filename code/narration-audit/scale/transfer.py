import json,sys,time,subprocess,os
from pathlib import Path
clips=json.load(open('clips.json'))
paths={c:Path('payload').resolve() for c in clips}
ready=Path('sent')
pos=int(ready.read_text()) if ready.exists() else 0
start=time.time()
while pos<len(clips):
 end=min(pos+32,len(clips));args=['tar','-cf','-']
 while int(Path('packed').read_text() or 0)<end:time.sleep(2)
 for c in clips[pos:end]:
  args.extend(['-C',str(paths[c]),c+'.idx.npy',c+'.jpegs.bin'])
 for attempt in range(8):
  with subprocess.Popen(args,stdout=subprocess.PIPE) as p:
   r=subprocess.run(['./remote',f'tar xf - -C chunks && echo {end} > ready.tmp && mv ready.tmp ready'],stdin=p.stdout)
   p.stdout.close()
   if p.wait()==0 and r.returncode==0:break
  time.sleep(10)
 else:raise SystemExit(1)
 pos=end;ready.write_text(str(pos));print(time.ctime(),pos,len(clips),round(time.time()-start),flush=True)
