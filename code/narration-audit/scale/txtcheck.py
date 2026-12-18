import wandb
a=wandb.Api()
r=a.run(a.default_entity+'/memory-layers/1_7B_hardneg_think_1layer_topk64_bs8_0425b')
print(r.url,list(r.config))
for k,v in r.config.items():
 if k in ('data','trainer','model','losses','training','dataset','optimizer') and isinstance(v,dict): print(k,[(x,str(y)[:180]) for x,y in v.items() if any(z in x for z in ('data','train','batch','memory','step','stage','doc','loss','neg','mask','temperature'))][:12])
print([(k,round(v,5)) for k,v in r.summary.items() if 'access' in k and isinstance(v,float)][:12])
h=r.history(keys=['train/doc_access_loss'],samples=20000,pandas=False)
print(len(h),[h[i] for i in (0,len(h)//4,len(h)//2,-1)])
