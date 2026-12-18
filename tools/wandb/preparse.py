import json
from pathlib import Path
def build(add):
 src=Path('../../results/training/pretrain.jsonl')
 d=list(map(json.loads,src.open()))
 assert d[-1]['step']==125504 and d[-1]['queries']==5483176
 for r in d:
  sp=r['split'];step=r['step']
  if sp=='grad':
   for k,v in r['norms'].items():add(step,'grad/'+k,v)
  if sp in ['train','val']:
   for k,v in r.items():
    if k not in ('at','step','split'):add(step,sp+'/'+k,v)
   add(step,sp+'/loss',r['rec']+.1*r['access'])
 cfg=dict(total_queries=5483176,optimizer_steps=125504,training_windows=492,access_weight=.1,peak_lr=1e-4,frames_per_clip=8,clip_seconds=6,query_key_pooling='mean',top_k_frames=16,train_metrics='query-weighted window means at original step',queries_field='cumulative on train')
 return src,cfg,'Relay Ego4D · Visual pretraining · Mean QK'
