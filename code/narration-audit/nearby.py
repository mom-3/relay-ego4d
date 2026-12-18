exec(open('collect.py').read().split("with open('events.tsv'")[0])
from PIL import Image,ImageDraw
ids=[6,8,13,24,26,27,30,31,32]
im=Image.new('RGB',(1024,154*len(ids)));dr=ImageDraw.Draw(im)
for r in csv.DictReader(open('sample.csv')):
 i=int(r['id'])
 if i not in ids:continue
 c=r['clip'];idx=np.load(dirs[c]/(c+'.idx.npy'))
 post=float(r['offset_in_chunk'])>3
 j=int(r['chunk'])+(1 if post else -1)
 y=ids.index(i)*154
 dr.text((0,y),f"{i} {'after' if post else 'before'}")
 if 0<=j<len(idx):
  with open(dirs[c]/(c+'.jpegs.bin'),'rb') as f:
   for k,(start,n) in enumerate(idx[j,:4] if post else idx[j,-4:]):
    f.seek(int(start));im.paste(Image.open(io.BytesIO(f.read(int(n)))).resize((255,138)),(256*k,y+16))
im.save('nearby.jpg',quality=90)
