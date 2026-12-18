import os,time,fcntl
from pathlib import Path
lock=open('sync.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
while True:
    p=Path('resume.pt')
    if p.exists() and (not Path('durable.pt').exists() or not p.samefile('durable.pt')):
        Path('durable.tmp').unlink(missing_ok=True)
        os.link(p,'durable.tmp')
        t=time.time()
        with open('durable.tmp','rb') as f:os.fsync(f.fileno())
        os.replace('durable.tmp','durable.pt')
        fd=os.open('.',os.O_DIRECTORY)
        os.fsync(fd);os.close(fd)
        print('durable',time.time(),time.time()-t,flush=True)
    if Path('final.pt').exists():break
    time.sleep(5)
