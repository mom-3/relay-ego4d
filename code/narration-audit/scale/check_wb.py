import wandb
api=wandb.Api(timeout=20)
print(api.default_entity)
print([p.name for p in api.projects() if any(t in p.name.lower() for t in ('relay','video','ego4d','memory'))][:40])
