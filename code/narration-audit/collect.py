import json,ijson,glob,collections,os,random,numpy as np,io,csv,math,re
from pathlib import Path
D=Path.home()/'data'
a=D/'ego4d_meta/v2/annotations'
meta=json.load(open(D/'ego4d_meta/ego4d.json'))
m={x['clip_uid']:x for x in meta['clips']}
u={}
q=set()
for line in open(glob.glob('../*cleaned.jsonl')[0]):
 r=json.loads(line);c=r['clip_uid'];u[c]=r['video_uid']
 q.update((c,i) for i in r['gold_chunk_ids'])
dirs={p.name.split('.')[0]:p.parent for p in D.glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
group=collections.defaultdict(list)
for c,v in u.items():
 assert m[c]['video_uid']==v
 group[v].append(c)
print(len(group),len(u),len(u.keys()&dirs.keys()),flush=True)
with open('events.tsv','w') as f,open(a/'narration.json','rb') as raw:
 w=csv.writer(f,delimiter='\t')
 for v,rec in ijson.kvitems(raw,'',use_float=True):
  if v not in group:continue
  for p,d in rec.items():
   if not p.startswith('narration_pass') or not d:continue
   for n in d['narrations']:
    w.writerow([v,p,n['timestamp_sec'],n['narration_text'].strip()])
