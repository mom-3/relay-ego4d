import json,math,sys,time
from pathlib import Path
import wandb
entity='YOUR_WANDB_ENTITY'
project='video-memory-phase4'
rows=[json.loads(line) for line in Path('results/metrics.jsonl').read_text().splitlines()]
series={}
for r in rows:
    prefix={'val':'val','train_online':'train','train_final':'train_final'}.get(r['split'])
    if not prefix:continue
    step=r['step']
    log=series.setdefault(step,dict(step=step,epoch=step//128))
    for k,n in [('rec','reconstruction_loss'),('access','doc_access_loss'),('R1','R1'),('R5','R5'),('mass','gold_mass'),('sparse_mass','sparse_gold_mass'),('sparse_R1','sparse_R1')]:
        if k in r:log[prefix+'/'+n]=r[k]
    log[prefix+'/total_loss']=r['rec']+.1*r['access']
    log[prefix+'/access']=r['access']
    if prefix=='train':log['speed/cached_queries_per_second']=8192/r['seconds']
assert sorted(series)==list(range(0,1025,128))
assert sum('train/doc_access_loss' in x for x in series.values())==8
assert sum('val/doc_access_loss' in x for x in series.values())==9
cfg=dict(steps=1024,epochs=8,train_videos=128,val_videos=24,train_chunks=8192,val_queries=12288,chunks_per_bank=64,frames_per_chunk=8,query_frames=1,slots_per_chunk=56,size='448x256',layer=26,heads=4,top_k=64,writer_frozen=True,reader_frozen=True,seed=42,sampling_seed=372112,optimizer='AdamW',lr=1e-4,betas=[.9,.95],weight_decay=.01,loss='reconstruction + 0.1 * doc_access_loss',gpu='1x H200',source='2026-12-13 historical metrics')
notes="""Ego4D Relay Step 2. The x-axis counts optimizer steps. Train points average the preceding 128 updates. Val uses the same 12,288 single-frame queries at initialization and after each epoch. train_final evaluates all 65,536 training queries with the final weights. Access and doc_access_loss both report raw full-bank NLL before the 0.1 multiplier. R1 and R5 rank chunks by mean dense probability across positions and heads. Sparse R1 uses top-64 read weights. Recall values are fractions. Runtime in W&B measures this import."""
ref=Path('wandb-step2-id.txt')
if '--upload' in sys.argv:
    assert not ref.exists()
    with wandb.init(entity=entity,project=project,name='relay-visual-step2-128train-24val-h200',job_type='pretrain',tags=['relay','ego4d','visual','step2','backfill'],config=cfg,notes=notes,save_code=False,settings=wandb.Settings(disable_git=True,x_disable_stats=True)) as run:
        ref.write_text(run.id)
        print(run.url,flush=True)
        for step,log in series.items():run.log(log,step=step)
        run.summary['overview']=wandb.Image('results/curves.png')
        run.summary['best_step']=min(series,key=lambda t:series[t]['val/total_loss'])
        run.summary['optimizer_seconds']=sum(r['seconds'] for r in rows if r['split']=='train_online')
for attempt in range(5):
    r=wandb.Api(timeout=30).run(f'{entity}/{project}/{ref.read_text().strip()}')
    actual=r.history(samples=2000,pandas=False)
    if len(actual)==9 and r.state=='finished':break
    time.sleep(3)
print(r.url,r.state,len(actual),flush=True)
assert r.state=='finished' and len(actual)==9
assert set(x['_step'] for x in actual)==set(series)
for x in actual:
    for k,v in series[x['_step']].items():
        assert math.isclose(x[k],v,rel_tol=1e-6,abs_tol=1e-9),(x['_step'],k,v,x.get(k))
print('verified',sum(map(len,series.values())),'scalars',r.summary.get('overview',{}).get('_type'))
