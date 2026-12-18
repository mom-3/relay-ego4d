import numpy as np,cv2,math,sys,json
from pathlib import Path
cv2.setNumThreads(1)
uid=sys.argv[1];src=sys.argv[2];out=Path(uid+'.rgb')
c=cv2.VideoCapture(src,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
dur=json.load(open('dev.json'))[uid]['video_metadata']['duration_in_seconds']
fps=c.get(cv2.CAP_PROP_FPS);n=int(c.get(cv2.CAP_PROP_FRAME_COUNT))
assert c.isOpened() and abs(n/fps-dur)<2
count=math.ceil(dur/6)*8
idx=np.minimum(np.arange(count)*.75*fps,n-1).astype(int)
last=-1
with out.with_suffix('.partial').open('wb') as f:
 for j,k in enumerate(idx):
  if last!=k:
   for _ in range(last,k):assert c.grab()
   ok,im=c.retrieve();assert ok
   frame=cv2.resize(im,(448,256),interpolation=cv2.INTER_AREA)[:,:,::-1].tobytes()
   last=k
  f.write(frame)
  if j%480==0:print(j,count,flush=True)
assert f.tell() if not f.closed else out.with_suffix('.partial').stat().st_size==count*256*448*3
out.with_suffix('.partial').replace(out)
print('done',out,count)
