exec(open('collect.py').read().split("with open('events.tsv'")[0])
from PIL import Image, ImageDraw,ImageFont
by=collections.defaultdict(list)
for v,p,t,x in csv.reader(open('events.tsv'),delimiter='\t'):
 by[v].append((float(t),p,x))
rng=random.Random(423117)
picked=[]
for v in rng.sample(sorted(by),len(by)):
 options=[]
 for c in sorted(group[v]):
  b=np.load(dirs[c]/(c+'.bounds.npy'))
  off=m[c]['video_start_sec']
  for t,p,x in by[v]:
   y=t-off
   if 0<=y<min(b[-1,1],m[c]['video_end_sec']-off):
    j=int(np.searchsorted(b[:,0],y,side='right')-1)
    options.append((c,j,p,t,y-b[j,0],x))
 if not options:continue
 c,j,p,t,s,x=rng.choice(options)
 picked.append((len(picked)+1,v,c,j,p,t,s,x))
 if len(picked)==32:break
with open('sample.csv','w') as f:
 w=csv.writer(f);w.writerow(['id','video','clip','chunk','pass','parent_time','offset_in_chunk','text']);w.writerows(picked)
font=ImageFont.truetype('DejaVuSans.ttf',18)
for ix,v,c,j,p,t,s,x in picked:
 if ix%4==1:
  im=Image.new('RGB',(1280,4*405),'#111111');draw=ImageDraw.Draw(im)
 y=((ix-1)%4)*405
 draw.text((5,y+4),f'{ix:02}   +{s:.2f}s    {x[:115]}',font=font,fill='white')
 idx=np.load(dirs[c]/(c+'.idx.npy'))
 with open(dirs[c]/(c+'.jpegs.bin'),'rb') as f:
  for k,(start,n) in enumerate(idx[j]):
   f.seek(int(start));frame=Image.open(io.BytesIO(f.read(int(n)))).resize((318,181))
   im.paste(frame,((k%4)*320,y+32+(k//4)*183))
 if ix%4==0:im.save(f'sheet{ix//4}.jpg',quality=91)
