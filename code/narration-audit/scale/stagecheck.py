exec(open('txtcheck.py').read().split('print(r.url')[0])
print(r.config['trainer']['training_stages'])
print([k for k in r.summary.keys() if 'doc_access_loss' in k])
for key in ('train/doc_access_loss','eval/nll_combined_hard_neg_sft4b/doc_access_loss','train/doc_access_acc'):
 h=r.history(keys=[key],samples=10000,pandas=False)
 for a,b in [(0,500),(4000,5000),(8000,9000),(199000,200000)]:
  z=[x[key] for x in h if a<x['_step']<=b]
  if z:print(key,a,b,len(z),round(sum(z)/len(z),4))
