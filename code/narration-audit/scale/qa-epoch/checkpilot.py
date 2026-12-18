from pathlib import Path
import hashlib,json
q=json.load(open('qa.json'))
print(q['sizes'],max(r['loc'][2] for b in q['steps'] for r in b))
counts=[]
for a in range(2):
 root=Path('../qa500')
 i=0
 for l in (root/f'ex{a}.log').read_text().splitlines():
    if not l.startswith(str(i)+' '):continue
    assert hashlib.sha256((root/f'features/{a}-{i}.pt').read_bytes()).hexdigest()==l.split()[1]
    i+=1
 print(a,i)
 counts.append(i)
json.dump(counts,open('prefix.json','w'))
