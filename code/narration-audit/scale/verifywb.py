import wandb,math,csv
api=wandb.Api(timeout=40)
r=api.run('YOUR_WANDB_ENTITY/video-memory-phase4/zay4xuo3')
print(r.state,r.lastHistoryStep,r.url,flush=True)
ref={int(d.pop('step')):d for d in csv.DictReader(open('/mnt/data/relay-narration-curves.csv'))}
counts={}
for k in ref[0]:
 data=r.history(keys=[k],samples=10000,pandas=False)
 expected={i:float(d[k]) for i,d in ref.items() if d[k]}
 assert len(data)==len(expected) and all(math.isclose(expected[x["_step"]],x[k],rel_tol=1e-6) for x in data),k
 counts[k]=len(data)
print(counts)
assert counts['train/lr']==8803 and counts['val/access']==10 and counts['train/access']==90
