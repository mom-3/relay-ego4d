import json,tarfile,hashlib,ast
from pathlib import Path as P
refs={r['index']:r for r in json.load(open('../references.json'))}
rows=json.load(open('../eval.json'))['rows'];alt=json.load(open('alt.json'))
assert len(rows)==574 and sum(r['split']=='original' for r in rows)==64
locs={tuple(r['loc']):refs[r['id']]['video_uid']for r in rows}
for r in rows:
 start,n=r['loc'];neg=alt[str(start)]
 assert all(locs[tuple(p)]!=refs[r['id']]['video_uid'] for p in neg)
 assert sum(p[1] for p in neg)>=max(512,n)
 assert max(r['gold_chunk_ids'])<n
for job in ['mem','scratch','rag']:
 with tarfile.open(job+'.tar') as t:
  files=t.getnames()
  assert not any('evalkey' in x or x.startswith('/') or '..' in x for x in files)
  for f in files:
   if f.endswith('.py'):ast.parse(t.extractfile(f).read())
  if job=='scratch':
   assert len(t.extractfile('checks').readlines())==1357
   assert b'arm=0\n' in t.extractfile('scratch.py').read()
   assert b'Path("details.jsonl").touch()' in t.extractfile('scratch.py').read()
print('verified manifests and negatives for',len(locs),'banks')
with open('../../archive/plan.json','rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='a6cd82f1db3f3dbc5a0801894f4d0201d08207a36dd392b757da3bed0d5b3d10'
print('verified training order')
