exec(open('request.py').read().split('q=api')[0])
ls=api(url+'?pageSize=200')
for i in ls.get('quotaPreferences',[]):
 if i.get('quotaId')!='GPUS-ALL-REGIONS-per-project':continue
 print(i['name'],i.get('reconciling'),i.get('quotaConfig'),flush=True)
 if i.get('reconciling') and int(i['quotaConfig']['preferredValue'])>=1:continue
 q=api('cloudquotas.googleapis.com/v1/'+i['name']+'?updateMask=quotaConfig.preferredValue,justification,contactEmail',dict(service='compute.googleapis.com',quotaId='GPUS-ALL-REGIONS-per-project',quotaConfig={'preferredValue':'1'},justification='One Spot H100 for academic long video question answering experiments in us-central1. This project now has active education billing and a regional Spot H100 quota.',contactEmail='$CLOUDSDK_CORE_ACCOUNT'),'PATCH')
 print({k:q.get(k) for k in ['name','message','code','reconciling','quotaConfig']})
