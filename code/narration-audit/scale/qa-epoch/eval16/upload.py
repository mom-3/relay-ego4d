from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,subprocess,time
f=Path('../1/final.pt')
n=f.stat().st_size
def push(i):
    lo=n*i//8;hi=n*(i+1)//8
    for _ in range(3):
        with f.open('rb') as fp:
            fp.seek(lo)
            p=subprocess.Popen(['./remote',f"dd of=final.pt oflag=seek_bytes seek={lo} bs=4M conv=notrunc status=none"],stdin=subprocess.PIPE)
            try:
                while fp.tell()<hi:
                    p.stdin.write(fp.read(min(4<<20,hi-fp.tell())))
                p.stdin.close()
                if p.wait()==0:print('done',i,time.time());return
            except BrokenPipeError:p.wait()
    raise RuntimeError(i)
subprocess.run(['./remote',f'truncate -s {n} final.pt'],check=True)
with ThreadPoolExecutor(8) as ex:list(ex.map(push,range(8)))
subprocess.run(['./remote','sha256sum -c final.sha256 && touch verified'],check=True)
