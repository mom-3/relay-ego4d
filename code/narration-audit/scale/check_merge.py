import os,tempfile,subprocess,json,pathlib
from pathlib import Path
base=Path.cwd()
with tempfile.TemporaryDirectory(dir='.') as d:
 d=Path(d)
 (d/'manifest.json').symlink_to(base/'manifest.json')
 (d/'complete').touch()
 seed=Path('seed.jsonl').read_text()
 (d/'verdicts.jsonl').write_text(seed)
 idx=[json.load(open(p+'/ids.json'))[0] for p in ('w2','w3')]
 (d/'auxiliary.jsonl').write_text(''.join(json.dumps(dict(id=i,grounded=True,specific=True,accurate=True))+'\n' for i in idx))
 for _ in range(2):
  subprocess.run(['python3',str(base/'join.py')],cwd=d,check=True)
 assert (d/'fill').exists() and not (d/'verified').exists()
 assert len((d/'verdicts.jsonl').read_text().splitlines())==1002
