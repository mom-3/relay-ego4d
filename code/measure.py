import time,json,os
from pathlib import Path
def tail(f):
 with open(f,'rb') as a:
    a.seek(max(0,os.stat(f).st_size-4096));return a.read().decode(errors='ignore').splitlines()[-1]
def stat(p):
 try:
    a=os.stat(p);return [a.st_ino,a.st_size]
 except FileNotFoundError:return [0,0]
t=time.time()
while time.time()-t<1000:
 r=json.loads(tail('metrics.jsonl'))
 if r['step']>=1499:
    mem={x.split(':')[0]:int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith(('Dirty:', 'Writeback:','MemAvailable:'))}
    print(json.dumps(dict(t=time.time(),step=r['step'],split=r['split'],gpu=tail('gpu.csv'),last=tail('train.log')[:90],pending=stat('resume.pt.tmp'),published=stat('resume.pt'),durable=stat('durable.pt'),**mem)),flush=True)
    if (r['step']>1500 or r['split']=='val') and stat('resume.pt')==stat('durable.pt'):break
 time.sleep(2)
