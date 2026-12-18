import os,sys,subprocess as sp,time,json,math,numpy as np,cv2,concurrent.futures as cf,threading
from pathlib import Path
cv2.setNumThreads(1)
bucket=os.environ['B']
data=json.load(open('questions.json'))
out=Path('out');out.mkdir(exist_ok=True)
def cp(src,dst):
 for i in range(4):
  if sp.run(['gcloud','storage','cp',str(src),str(dst)],timeout=1200).returncode==0:return
  time.sleep(2**i)
 raise RuntimeError('transfer')
def prepare(uid):
 tic=time.monotonic()
 src=Path(uid+'.mp4');dst=Path(uid+'.rgb')
 if dst.exists() and dst.stat().st_size==math.ceil(data[uid]['duration']/6)*8*256*448*3:
  print('REUSED',uid,flush=True);return dst
 cp(os.environ['SOURCE']+'/videos/'+src.name,src)
 cap=cv2.VideoCapture(str(src),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,8])
 fps=cap.get(cv2.CAP_PROP_FPS);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
 dur=data[uid]['duration']
 assert cap.isOpened() and abs(n/fps-dur)<2,(uid,n,fps,dur)
 count=math.ceil(dur/6)*8
 targets=np.minimum(np.arange(count)*.75*fps,n-1).astype(int)
 last=-1
 with dst.open('wb') as f:
  for k in targets:
   if last!=k:
    for _ in range(last,k):assert cap.grab(),(uid,k)
    ok,im=cap.retrieve();assert ok
    frame=cv2.resize(im,(448,256),interpolation=cv2.INTER_AREA)[:,:,::-1].tobytes()
    last=k
   f.write(frame)
 cap.release()
 assert dst.stat().st_size==count*256*448*3
 src.unlink()
 print('DECODED',uid,count,round(time.monotonic()-tic),flush=True)
 return dst
uids=[u for u in os.environ['UIDS'].split() if not (out/(u+'_recent768.jsonl')).exists()]
pool=cf.ThreadPoolExecutor(2)
work={u:pool.submit(prepare,u) for u in uids[:2]}
proc=sp.Popen([sys.executable,'-u','engine3.py'],stdin=sp.PIPE,stdout=sp.PIPE,text=True,bufsize=1)
def until(s):
 for line in proc.stdout:
  print(line.strip(),flush=True)
  if line.strip()==s:return
 raise RuntimeError(proc.wait())
until('READY')
for i,u in enumerate(uids):
 path=work[u].result()
 if i+2<len(uids):work[uids[i+2]]=pool.submit(prepare,uids[i+2])
 print(u,file=proc.stdin,flush=True)
 until('DONE '+u)
 path.unlink()
proc.stdin.close()
assert proc.wait()==0
