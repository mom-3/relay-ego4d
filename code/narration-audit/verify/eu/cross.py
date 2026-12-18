from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import csv,random
r=list(csv.DictReader(open('pilot-verdicts.csv')))
random.Random(420).shuffle(r)
def sheet(items,tag):
 for j in range(0,len(items),4):
  img=Image.new('RGB',(1024,4*324),'black')
  draw=ImageDraw.Draw(img)
  for i,x in enumerate(items[j:j+4]):
   draw.text((5,i*324+2),x['id']+' '+x['text'][:106],font=ImageFont.truetype('DejaVuSans.ttf',16),fill='white')
   for m,p in enumerate(sorted((Path('../frames')/x['frames']).glob('*.jpg'))):
    img.paste(Image.open(p).resize((254,144)),(m%4*256,i*324+27+146*(m//4)))
  img.save(f'{tag}{j//4}.jpg',quality=90)
sheet([x for x in r if x['kind']=='different_parent' and x['accepted']=='True'][:12],'cross')
sheet([x for x in r if x['kind']=='original' and x['accepted']=='True'][:8],'accepted')
sheet([x for x in r if x['kind']=='original' and x['accepted']=='False'][:4],'rejected')
