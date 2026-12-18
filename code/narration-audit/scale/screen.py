import cv2,numpy as np,csv,collections,time,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
D=Path(sys.argv[1]);out=Path(sys.argv[2])
dirs={p.name.split('.')[0]:p.parent for p in D.glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
def scan(pair):
 c,ids=pair
 idx=np.load(dirs[c]/(c+'.idx.npy'));rows=[]
 with open(dirs[c]/(c+'.jpegs.bin'),'rb') as f:
  for j in sorted(ids):
   frames=[];blanks=0;sharp=[];low=0
   for off,n in idx[j]:
    f.seek(int(off));buf=f.read(int(n))
    if not buf.startswith(b'\xff\xd8') or not buf.endswith(b'\xff\xd9'):break
    x=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_GRAYSCALE)
    if x is None or x.shape!=(256,448):break
    mu,sd=cv2.meanStdDev(x);mu=mu.item();sd=sd.item()
    blanks+=int(sd<4 or mu<6 or mu>249);low+=int(sd<15 or mu<25 or mu>230)
    sharp.append(cv2.meanStdDev(cv2.Laplacian(x,cv2.CV_16S))[1].item()**2)
    frames.append(cv2.resize(x,(112,64),interpolation=cv2.INTER_AREA))
   if len(frames)!=8:
    rows.append([c,j,'reject','decode_or_shape',len(frames),'','','']);continue
   diff=[cv2.mean(cv2.absdiff(x,y))[0] for x,y in zip(frames,frames[1:])]
   motion=max(diff);blur=sorted(sharp)[3]
   skip='blank' if blanks>=6 else 'frozen' if motion<0.35 else ''
   flags=[n for n,b in [('blank_frames',blanks>0),('low_contrast',low>=4),('soft',blur<35),('low_motion',motion<2)] if b]
   rows.append([c,j,'reject' if skip else 'review' if flags else 'pass',skip or '+'.join(flags),8,blanks,round(blur,3),round(motion,3)])
 return rows
jobs=collections.defaultdict(set)
for r in csv.DictReader(open(out/'cached.tsv'),delimiter='\t'):jobs[r['clip']].add(int(r['chunk']))
old=list(csv.DictReader(open("../cpu/work/quality.csv")))
for r in old: jobs[r["clip"]].discard(int(r["chunk"]))
jobs={c:v for c,v in jobs.items() if v}
print(len(jobs),sum(map(len,jobs.values())),flush=True)
t=time.time();counts=collections.Counter()
with open(out/'quality.csv','w') as f,ThreadPoolExecutor(max_workers=6) as pool:
 w=csv.writer(f);w.writerow(['clip','chunk','quality','flags','decoded','blank','sharpness','motion'])
 for r in old:w.writerow(list(r.values()))
 for i,rows in enumerate(pool.map(scan,sorted(jobs.items()))):
  counts.update(r[2] for r in rows);w.writerows(rows)
  if i%300==0:print(i,counts,round(time.time()-t,1),flush=True);f.flush()
print('done',counts,round(time.time()-t,1))
