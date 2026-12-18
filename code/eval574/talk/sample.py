from cloud import *
import tarfile,io,math
url='https://example.invalid/replace-with-private-bundle'
b=u.urlopen(u.Request(url,headers={'Authorization':'Bearer '+token}),timeout=100).read()
with tarfile.open(fileobj=io.BytesIO(b)) as t:
 rows={m.name:json.load(t.extractfile(m)) for m in t if m.name.endswith('.json')}
traces=[r for x,r in rows.items() if x.startswith('trace/')]
assert traces
for r in traces:
 assert len(r['tokens'])==r['length']==len(r['trace'])
 assert all(len(m)==r['loc'][1] and abs(sum(m)-1)<1e-5 for m in r['trace'])
print('trace samples',len(traces),'steps',sum(x['length'] for x in traces))
P=Path
P('sample.tar').write_bytes(b)
