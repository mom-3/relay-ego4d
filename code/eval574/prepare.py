import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
a=root.parent/'archive'
plan=json.load(open(a/'plan.json'))
rl=json.load(open(a/'rlpool.json'))
def chunks(rows):
 return {i for r in rows for i in range(r['loc'][0],sum(r['loc']))}
v=plan['val']
assert len({r['index'] for r in v})==len(v)==574
seen=chunks(rl['dev'])
assert not chunks(v)&(chunks(rl['train'])|chunks([r for s in plan['steps'] for r in s]))
old={r['id']:r for r in rl['dev']}
for r in v:
 r['id']=r.pop('index')
 r['split']='original' if r['id'] in old else 'same_bank' if seen & chunks([r]) else 'new_bank'
 if r['id'] in old:assert all(r[k]==old[r['id']][k] for k in ['loc','p'])
 assert r['p'][:3]==[151644,872,198] and r['y'].count(151668)==1 and r['y'][-1]==151645
 r['target']=r.pop('y')
 r['target']=r['target'][r['target'].index(151668)+1:-1]
for s in ('original','same_bank','new_bank'):
 rows=[r for r in v if r['split']==s];print(s,len(rows),len(set(tuple(r['loc']) for r in rows)))
json.dump(dict(total=plan['total'],rows=sorted(v,key=lambda x:x['loc'])),open(root/'eval.json','w'))
parts=sorted({i//512 for i in chunks(v)})
(root/'parts').write_text(''.join('banks/'+str(p)+'\n' for p in parts))
print('bank bytes',sum((a/'banks'/str(p)).stat().st_size for p in parts))
ref={x['index']:x for x in json.load(open(root/'references.json'))}
assert len(ref)==len(v)
for r in v:
 x=ref[r['id']]
 assert r['p']==x['p'] and r['gold_chunk_ids']==x['gold_chunk_ids']
 if r['id'] in old:assert old[r['id']]['answer']==x['answer']
 r['reference']=x['answer']
 del r['target']
print('verified original references',len(v),'videos',len(set(r['video_uid'] for r in ref.values())))
json.dump(dict(total=plan['total'],rows=sorted(v,key=lambda x:x['loc'])),open(root/'eval.json','w'))
