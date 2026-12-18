from collections import defaultdict
import statistics as s
d=defaultdict(list)
for line in open('results/dual.log'):
    if line.startswith('timing '):
        _,mode,stream,_,t0,t1,seconds=line.split()
        d[mode+stream].append(tuple(map(float,[t0,t1,seconds])))
obs=[]
for line in open('results/dmon.log'):
    try:
        fields=line.split()
        obs.append([int(fields[0])+.5,*map(float,fields[3:8])])
    except:pass
for key,rows in d.items():
    ts=[r[2] for r in rows];samples=[r[1:] for r in obs if any(a<=r[0]<b for a,b,_ in rows)]
    print(key,'mean/median',round(s.mean(ts),4),round(s.median(ts),4),'chunks/s',round(64/s.mean(ts),3),'counters',len(samples),[round(s.mean(c),3) for c in zip(*samples)])
