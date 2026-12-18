import json,tarfile
from pathlib import Path
ids={x['id'] for x in json.load(open('eval.json'))['rows'] if x['split']=='original'}
assert len(ids)==64
for arm in ('sft','rl','pre'):
 d=Path('timed_'+arm)
 d.mkdir(exist_ok=True)
 with tarfile.open(str(d)+'.tar') as f:
  assert set(f.getnames())=={f'{d}/{i}.json' for i in ids}
  for i in ids:
   path=d/f'{i}.json'
   b=f.extractfile(str(path)).read()
   x=json.loads(b)
   assert x['id']==i and x['e2e_ms']>=x['ttft_ms']>0 and x['peak_GB']>0
   path.write_bytes(b)
