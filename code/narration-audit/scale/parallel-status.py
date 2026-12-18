import json,collections
from pathlib import Path
rows=json.load(open('manifest.json'));verdicts={};stats=collections.Counter()
for p in [Path('.'),Path('w2'),Path('w3')]:
 f=p/'verdicts.jsonl'
 if not f.exists():continue
 n=0
 for line in f.read_bytes().splitlines(keepends=True):
  if not line.endswith(b'\n'):break
  d=json.loads(line);i=d['id'];n+=1
  if i in verdicts:assert verdicts[i]==d;continue
  verdicts[i]=d
  r=rows[i-1];k=r['split']
  stats[k,'checked']+=1
  if all(d[f] for f in ('grounded','specific','accurate')):stats[k,'accepted']+=1
 print(p,n,'synced', 'removed' if (p/'removed').exists() else '')
print('Unique results including pilot', len(verdicts),'of',len(rows))
for k,n in sorted(stats.items()):print(*k,n)
