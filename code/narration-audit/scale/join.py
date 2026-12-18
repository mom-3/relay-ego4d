import os,json,hashlib,sys
from pathlib import Path
assert Path('complete').exists()
assert hashlib.sha256(Path('manifest.json').read_bytes()).hexdigest()=='a0bd217c2fd487f65b1077d0a18690832878a8bc32a01271abbf9d598d9733ba'
rows=json.load(open('manifest.json'))
def load(path):
 data={}
 for r in map(json.loads,open(path)):
  i=r['id'];assert i not in data and 1<=i<=len(rows) and i==rows[i-1]['id']
  assert all(type(r[k])==bool for k in ('grounded','specific','accurate'))
  data[i]=r
 return data
a=load('verdicts.jsonl')
b=load('auxiliary.jsonl')
for i in a.keys() & b.keys():assert a[i]==b[i]
with open('verdicts.jsonl','a') as f:
 for i in sorted(b.keys()-a.keys()):print(json.dumps(b[i]),file=f)
 f.flush();os.fsync(f.fileno())
out=load('verdicts.jsonl')
assert set(out)==set(a)|set(b)
passed=sum(rows[i-1]['split']=='train' and r['grounded'] and r['specific'] and r['accurate'] for i,r in out.items())
print('merged',len(out),'train_pass',passed)
if passed>=100000 or len(out)==len(rows):Path('verified').touch()
else:Path('fill').touch()
