import csv,re,ijson,statistics,collections,pathlib
rows=collections.defaultdict(list)
for r in csv.DictReader(open('cpu/work/pilot.tsv'),delimiter='\t'):rows[r['parent']].append(r)
stop=set('the and from table his her its into onto then this that for their left right hand hands with some other off out down back over she him one another using around under next both through side near places holds picks puts moves takes drops opens closes'.split())
def words(s):return set(w for w in re.findall('[a-z]+',s.lower()) if len(w)>2 and w not in stop)
stats=collections.Counter();examples=[];lens=[]
with open(pathlib.Path.home()/'data/ego4d_meta/v2/annotations/narration.json','rb') as f:
 for v,d in ijson.kvitems(f,'',use_float=True):
  if v not in rows:continue
  for r in rows[v]:
   t=float(r['center_s']);a=d[r['pass']].get('summaries',[]) or []
   ss=[s for s in a if s['start_sec']<=t<s['end_sec']]
   if not ss:continue
   stats['covered']+=1;stats['overlap']+=len(ss)>1
   s=ss[0];lens.append(s['end_sec']-s['start_sec']);z=s['summary_text'];x=r['text']
   if words(x)&words(z):stats['shared']+=1
   if len(words(x))>=2 and words(x)<=words(z):
    stats['all']+=1
    if len(examples)<5 and len(z)<175:examples.append((x,z))
print(stats,statistics.median(lens));print(*examples,sep='\n')
