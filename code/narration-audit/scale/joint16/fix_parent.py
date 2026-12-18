from pathlib import Path
import json
ids={r['index']:r['video_uid'] for r in json.load(open('../qa-epoch/qa.json'))['val']}
assert len(ids)==574 and len(set(ids.values()))==45
rows=list(map(json.loads,open('details.jsonl')))
for r in rows:r['parent']=ids[r['index']]
Path('details.fixed').write_text(''.join(json.dumps(r)+'\n' for r in rows))
Path('details.fixed').replace('details.jsonl')
