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
class Runner:
 def __init__(self,arm):
  self.arm=arm
  self.p=sp.Popen([sys.executable,'-u','evaluate_hour.py',arm],stdin=sp.PIPE,stdout=sp.PIPE,text=True,bufsize=1)
 def wait_for(self,line):
  for s in self.p.stdout:
   print(s.strip(),flush=True)
   if s.strip()==line:return
  raise RuntimeError((self.arm,line,self.p.wait()))
 def process(self,uid,arm):
  path=out/(uid+'_'+arm+'.jsonl')
  if path.exists():return
  print(uid,arm,file=self.p.stdin,flush=True);self.wait_for('DONE '+uid)
  records=list(map(json.loads,path.read_text().splitlines()))
  assert [x['id'] for x in records]==list(range(len(data[uid]['rows'])))
  assert all(x['e2e_ms']>=x['ttft_ms']>0 for x in records)
  cp(path,bucket+'/out/'+path.name)
if __name__=='__main__':
 arms=['rag4', 'rag8', 'rag16', 'recent768']
 ids=[i for i in data if not all((out/(i+'_'+a+'.jsonl')).exists() for a in arms)]
 if ids:
  with cf.ThreadPoolExecutor(2) as pool:
   work={i:pool.submit(prepare,i) for i in ids[:2]}
   jobs=[Runner('extra')]
   try:
    for job in jobs:job.wait_for('READY '+job.arm)
    for idx,uid in enumerate(ids):
     rgb=work.pop(uid).result()
     if idx+2<len(ids):work[ids[idx+2]]=pool.submit(prepare,ids[idx+2])
     for arm in arms:jobs[0].process(uid,arm)
     rgb.unlink()
     print('PAIR',idx+1,len(ids),uid,flush=True)
   finally:
    for job in jobs:
     job.p.stdin.close()
     if job.p.poll() is None:job.p.terminate()
assert len(list(out.glob('*.jsonl')))==200
