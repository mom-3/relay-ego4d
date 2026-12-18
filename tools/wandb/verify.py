from auth import *
from pathlib import Path
import sys,csv,math
a=wandb.Api(timeout=25)
for stage in sys.argv[1:]:
 runid=Path(stage+'.log').read_text().splitlines()[0].split()[-3]
 run=a.run(entity+'/'+project+'/'+runid)
 rows={int(r['step']):r for r in csv.DictReader(open('../../results/Relay-'+stage+'.csv'))}
 remote={r['_step']:r for r in run.history(samples=max(rows)+100,pandas=False)}
 print(run.state,run.url,len(remote),min(remote),max(remote),flush=True)
 assert remote.keys()==rows.keys()
 for n,r in rows.items():
  for k,x in r.items():
   if k!='step' and x!='':assert math.isclose(remote[n][k],float(x),rel_tol=1e-6,abs_tol=1e-10),(n,k)
 print('all numeric values verified')
