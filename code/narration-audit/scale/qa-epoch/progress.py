from pathlib import Path
import json,time,sys
def status():
    for a in range(2):
        w=Path(str(a),'watch.log')
        last=w.read_text().splitlines()
        if any('Traceback' in x for x in last):print(last[-12:]);return -1
        lines=[json.loads(s) for s in last if s.startswith('{"split"') and s.endswith('}')]
        if not lines:return 0
        r=lines[-1]
        m=Path(f'ex{a}.log')
        if time.time()-m.stat().st_mtime>100 and len(m.read_text().splitlines())<240:return -1
        if a==0:k=r['step']
        else:k=min(k,r['step'])
    return k
start=time.time()
while len(sys.argv)>1 and status() in range(int(sys.argv[1])) and time.time()-start<600:time.sleep(5)
for a in range(2):
    last=Path(str(a),'watch.log').read_text().splitlines()
    print(a,Path(f'ex{a}.log').read_text().splitlines()[-1][:5],last[-2][:52],last[-1][:400])
