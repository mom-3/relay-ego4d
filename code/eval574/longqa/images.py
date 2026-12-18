from access import *
from concurrent.futures import ThreadPoolExecutor
import hashlib
q=[x for v in json.load(open('dev.json')).values() for x in v['benchmark_dataset'] if x['task'].endswith('_image')]
items=set(z.strip()[3:].strip() for x in q for z in x['mcq_test'].strip().splitlines())
info={x['rfilename'].removeprefix('v1.0_release/'):x for x in json.loads(fetch('api/datasets/HourVideo/HourVideo?blobs=true'))['siblings']}
assert len(q)==20 and all(s.startswith('navigation_images/') and '..' not in s and s in info for s in items)
def download(s):
 path=Path(s);path.parent.mkdir(exist_ok=True,parents=True)
 if path.exists() and path.stat().st_size==info[s]['size']:return
 req=u.Request('https://huggingface.co/datasets/HourVideo/HourVideo/resolve/main/v1.0_release/'+s)
 req.add_unredirected_header('Authorization','Bearer '+token)
 for _ in range(4):
  try:
   with u.urlopen(req,timeout=45) as r:b=r.read()
   assert len(b)==info[s]['size'] and b.startswith(b'\x89PNG')
   if 'lfs' in info[s]:assert hashlib.sha256(b).hexdigest()==info[s]['lfs']['sha256']
   path.write_bytes(b);return
  except OSError:pass
 raise RuntimeError('missing image')
with ThreadPoolExecutor(5) as p:list(p.map(download,sorted(items)))
print('verified',len(items))
