import urllib.request as u,json,subprocess as s,sys,concurrent.futures as f,os
from pathlib import Path
token=s.check_output(['gcloud','auth','print-access-token']).decode().strip()
def api(url,body=None,method=None):
 try:
  return json.load(u.urlopen(u.Request('https://'+url,headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'},data=None if body==None else json.dumps(body).encode(),method=method),timeout=70))
 except u.HTTPError as e:
  try:return json.load(e).get('error',{})
  except ValueError:return {'code':e.code}
def parallel(fn,x):
 with f.ThreadPoolExecutor(8) as pool:return list(pool.map(fn,x))
def check(p):
 b=api('cloudbilling.googleapis.com/v1/projects/'+p+'/billingInfo')
 q=json.loads(Path(p+'-quota.json').read_text()) if Path(p+'-quota.json').exists() else api(f'serviceusage.googleapis.com/v1beta1/projects/{p}/services/compute.googleapis.com/consumerQuotaMetrics?view=FULL&pageSize=500')
 Path(p+'-quota.json').write_text(json.dumps(q))
 h={x['metric'].split('/')[-1]:[(v.get('dimensions',{}).get('region'),v['effectiveLimit']) for l in x['consumerQuotaLimits'] for v in l['quotaBuckets'] if int(v.get('effectiveLimit',0))>0] for x in q.get('metrics',[]) if 'h100' in x['metric'].lower() or 'gpus_all_regions' in x['metric']}
 print(p,b.get('billingAccountName',b.get('code')),b.get('billingEnabled'),{k:v for k,v in h.items() if v and len(v)<10},q.get('code'),flush=True)
if __name__=='__main__':
 ps=api('cloudresourcemanager.googleapis.com/v1/projects?pageSize=100')
 Path('ps.json').write_text(json.dumps(ps))
 parallel(check,[r['projectId'] for r in ps['projects'] if r['lifecycleState']=='ACTIVE'])
