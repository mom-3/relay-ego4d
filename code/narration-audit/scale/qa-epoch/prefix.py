from pathlib import Path
import subprocess as sp,hashlib,json,sys,time
a=sys.argv[1]
sink="""import sys,hashlib,os
for line in sys.stdin.buffer:
    name,n,d=line.decode().split()
    b=sys.stdin.buffer.read(int(n))
    assert hashlib.sha256(b).hexdigest()==d
    p="cache/"+name
    open(p+".tmp","wb").write(b)
    os.replace(p+".tmp",p)
"""
counts=json.load(open('prefix.json'))
done=set(sp.check_output(['./remote','ls cache'],cwd=a).decode().split())
with sp.Popen(['./remote',"python3 -uc '"+sink+"'"],cwd=a,stdin=sp.PIPE) as q:
    for i in range(max(counts)):
        for b,n in enumerate(counts):
            name=f'{b}-{i}.pt'
            if i>=n or name in done:continue
            buf=(Path('../qa500/features')/name).read_bytes()
            q.stdin.write(f"{name} {len(buf)} {hashlib.sha256(buf).hexdigest()}\n".encode()+buf)
        if i%10==0:print(i,time.time())
    q.stdin.close()
    assert q.wait()==0
print('done')
