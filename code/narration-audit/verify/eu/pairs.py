import csv,collections
a=list(csv.DictReader(open('pilot-verdicts.csv')))
o={r['source_index']:r for r in a if r['kind']=='original'}
b=[]
for r in a:
 if r['kind']=='original' or r['source_index'] not in o:continue
 s=o[r['source_index']]
 b.append(dict(original_id=s['id'],control_id=r['id'],claim=s['text'],control_kind=r['kind'],original_accept=s['accepted'],control_accept=r['accepted'],chunk_gap=abs(int(s['source_chunk'])-int(r['frames'].split('_')[-1])) if r['kind']=='same_clip' else ''))
with open('paired.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(b[0]));w.writeheader();w.writerows(b)
for k in ['different_parent','same_clip']:
 g=[r for r in b if r['control_kind']==k]
 print(k,len(g),collections.Counter((r['original_accept'],r['control_accept']) for r in g))
 for c in [(4,9),(10,19),(20,999)] if k=='same_clip' else []:
  d=[r for r in g if c[0]<=r['chunk_gap']<=c[1]]
  print(c,sum(r['control_accept']=='True' for r in d),len(d))
