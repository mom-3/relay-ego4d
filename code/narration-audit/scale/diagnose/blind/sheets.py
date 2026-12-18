import numpy as np,io,json
from pathlib import Path
from PIL import Image
paths={p.name.split('.')[0]:p.parent for p in (Path.home()/'data').glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
for x in json.load(open('blind/key.json')):
 c=x['clip'];p=paths[c];idx=np.load(p/(c+'.idx.npy'))
 seq=[x['gold'],x['pred']][::1 if x['a_gold'] else -1]
 w,h=196,112
 sheet=Image.new('RGB',(4*w,4*h+10),'#ee8033')
 with (p/(c+'.jpegs.bin')).open('rb') as f:
  for k,j in enumerate(seq):
   for i,(a,b) in enumerate(idx[j]):
    f.seek(int(a));frame=Image.open(io.BytesIO(f.read(int(b))))
    sheet.paste(frame.resize((w,h)),(i%4*w,k*(2*h+10)+i//4*h))
 sheet.save('blind/%s.jpg'%x['n'],quality=92)
