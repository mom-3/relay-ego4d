from lookup import *
import json
out={}
for b in bucket.list_blobs(prefix='hard_neg_eval/'+run+'/step10000/'):
 if '_DONE' in b.name:continue
 obj=json.loads(b.download_as_bytes())
 metrics=obj.get('metrics',obj.get('stats',{}))
 m={k:v for k,v in metrics.items() if isinstance(v,(float,int)) and any(x in k for x in ['num_samples','entropy','norm','effective','slot','weight_mass','access','logit','top1','nll','count','bank'])}
 print(b.name.split('/')[-1],list(obj)[:10],str(m)[:750],flush=True)
 out[b.name.split('/')[-1]]=m
json.dump(out,open('text_eval.json','w'))
