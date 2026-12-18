import json,collections
from pathlib import Path
root=Path.home()/'video-datagen/data/ego4d_splits'
mapping={}
for f in ['wave1','wave1b']:
 d=json.load(open(root/(f+'_manifest.json')))
 for k,v in d.items():
  if k.endswith('_clips'):
   for x in v:mapping[x['clip_uid']]=x['video_uid']
pre={mapping[c] for c,n,_ in json.load(open('pre_clips.json'))}
sft=set(json.load(open('sft_videos.json')))
ids={x['id'] for x in map(json.loads,open('../../archive/rl.jsonl')) if x['event']=='group'}
pool=json.load(open('../../archive/rlpool.json'))['train']
by_loc={};pos=0
for c,n,_ in json.load(open('joint_clips.json')):
 by_loc[(pos,n)]=mapping[c];pos+=n
rl={by_loc[tuple(r['loc'])] for r in pool if r['id'] in ids}
assert len(rl)==len(ids)
exposure={i:[label for label,v in [('pre',pre),('sft',sft),('rl_rollout',rl)] if i in v] for i in sorted(pre|sft|rl)}
json.dump(exposure,open('exposure.json','w'))
print(len(pre),len(sft),len(rl),len(exposure))
if Path('dev.json').exists():
 import re
 vids=set(json.load(open("dev.json")))
 assert len(vids)==50
 json.dump({v:exposure.get(v,[]) for v in sorted(vids)},open('dev_exposure.json','w'))
 print('dev unseen',len(vids-exposure.keys()),'pre',len(vids&pre),'sft',len(vids&sft),'rl',len(vids&rl))
