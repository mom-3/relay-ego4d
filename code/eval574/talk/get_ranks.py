from cloud import *
import tarfile,io
src='https://example.invalid/replace-with-private-bundle'
b=u.urlopen(u.Request(src,headers={'Authorization':'Bearer '+token}),timeout=120).read()
with tarfile.open(fileobj=io.BytesIO(b)) as t:
 items=[json.load(t.extractfile(m)) for m in t if m.name.endswith('.json')]
 assert len(items)==574
 Path('ranks2.tmp').write_text(json.dumps({x['id']:x['ranked'] for x in items}));Path('ranks2.tmp').rename('rag2-ranks.json')
