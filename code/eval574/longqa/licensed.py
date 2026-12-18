import os,subprocess,sys,re
from pathlib import Path
key=os.environ['LAB22_API_KEY']
assert key
args=['env/bin/lab22',*sys.argv[1:]]
with subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as p:
 for line in p.stdout:
  s=line.replace(key,'[redacted]')
  if re.search('https?://|api.key|bearer |signature=',s,re.I):continue
  print(s.strip()[:220],flush=True)
sys.exit(p.returncode)
