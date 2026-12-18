import json
a={r['id']:r for r in map(json.loads,open('../judge/report.jsonl'))}
v={n:k for k,n in json.load(open('vocab.json')).items()}
base=list(range(33,127))+list(range(161,173))+list(range(174,256))
dec={chr(b):b for b in base}
dec.update({chr(i+256):b for i,b in enumerate(b for b in range(256) if b not in base)})
def decode(ids):return bytes(dec[c] for t in ids for c in v[t]).decode().strip()
out={}
for x in json.load(open('eval.json'))['rows']:
 p=x['p']
 q=decode(p[3:p.index(151645)])
 ref=decode(x['target'])
 assert ref and q
 out[x['id']]=(q,ref)
print('nonempty',len(out),'same as prior',sum((r['question'],r['reference'])==out[i] for i,r in a.items()))
print('max length',max(len(q) for q,r in out.values()),max(len(r) for q,r in out.values()))
