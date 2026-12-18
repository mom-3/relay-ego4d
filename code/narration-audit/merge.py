import csv,collections
def read(x):return list(csv.DictReader(open(x+'.csv')))
r={x['id']:x for x in read('review')+read('additional')}
a=read('sample')
assert len(r)==len(a)==len(set(x['video'] for x in a))==32
print(collections.Counter(x['rating'] for x in r.values()))
with open('/mnt/data/ego4d-narration-audit.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(a[0])+['rating','reason','adjacent_check'])
 w.writeheader()
 for x in a:w.writerow({**x,**r[x['id']],'adjacent_check':{'31':'Door opens in next chunk after card presentation.','24':'Next chunk includes more drawer movement.','13':'Shoes visible in basin next chunk.','30':'Following chunk shows corridor.'}.get(x['id'],'')})
