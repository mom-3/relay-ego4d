from pathlib import Path as P
import json,random,hashlib,shutil,tarfile,subprocess
r=P('..');a=P('../../archive')
rows=json.load(open('../eval.json'))['rows']
refs={x['index']:x for x in json.load(open('../references.json'))}
banks={tuple(x['loc']):refs[x['id']]['video_uid'] for x in rows}
assert all(banks[tuple(x['loc'])]==refs[x['id']]['video_uid'] for x in rows)
plan={}
for loc,uid in banks.items():
 pool=[k for k,v in banks.items() if v!=uid]
 random.Random(loc[0]+443).shuffle(pool)
 alt=[];total=0
 for k in pool:
  alt.append(k);total+=k[1]
  if total>=512:break
 assert total>=512
 plan[str(loc[0])]=alt
P('alt.json').write_text(json.dumps(plan))
def make(name,s):
 P(name).write_text(s);compile(s,name,'exec')
s=(r/'timed.py').read_text().replace("arm=sys.argv[1]","arm='sft' if sys.argv[1]=='scratch' else 'rl'").replace("dest=Path('timed_'+arm);dest.mkdir(exist_ok=True)","mode=sys.argv[1]").replace("  m.attach(z,1)","  m.trace=[] if mode=='trace' else None\n  if mode!='off':m.attach(z,1)").replace(' return dict(**metrics',' extra={}\n if m.trace is not None:\n  extra=dict(trace=torch.cat(m.trace).cpu().tolist(),tokens=seq)\n  m.trace=None\n return dict(**extra,**metrics')
s=s[:s.index('rows=[r for')]+"""rows=data['rows']
for row in rows:
 p=row['p'];row['question']=m.tok.decode(p[3:p.index(m.eos)],skip_special_tokens=False).strip()
alt=json.load(open('alt.json'))
for _ in range(2):request(rows[0],m.enc.bank(m.writer.decode([(0,4)])),0,0,4)
prev=None
for row in rows:
 loc=row['loc'];n=loc[1]
 modes=['scratch'] if arm=='sft' else ['off','shuffled','trace']+(['plus64','plus256','plus512'] if row['split']=='original' else [])
 for mode in modes:
  dest=Path(mode);dest.mkdir(exist_ok=True)
  if (dest/(str(row['id'])+'.json')).exists():continue
  if mode=='off':
   save(dest,row,**request(row,None,0,0));continue
  if prev!=loc:
   prev=loc;rgb=m.writer.decode([loc]);reset();tic=now();z=m.enc.bank(rgb);build=now()-tic;mem=peak()
   del rgb
   if arm=='rl':
    count=512 if any(t['loc']==loc and t['split']=='original' for t in rows) else n
    pieces=[];costs={};cursor=0
    for k in [64,256,512] if count==512 else [count]:
     keys=[];left=k-cursor;skip=cursor
     for start,size in alt[str(loc[0])]:
      if skip>=size:skip-=size;continue
      take=min(left,size-skip);keys.append((start+skip,take));left-=take;skip=0
      if not left:break
     assert not left
     rgb=m.writer.decode(keys);tic=now();pieces.append(m.enc.bank(rgb));del rgb
     costs[k]=costs.get(cursor,0)+now()-tic;cursor=k
    noise=torch.cat(pieces);del pieces
  if mode=='shuffled':result=request(row,noise[:n],0,0)
  elif mode.startswith('plus'):
   k=int(mode[4:]);result=request(row,torch.cat((z,noise[:k])),build+costs[k],mem)
  else:result=request(row,z,build,mem)
  save(dest,row,**result)
"""
make('memory_eval.py',s)
s=(a/'rl.py').read_text().replace('            indices.append(idx)','''            if trace is not None:
                mass=torch.zeros_like(s[:,-1],dtype=torch.float32).scatter_(-1,idx[:,-1],top[:,-1].float().softmax(-1)).mean(1)
                trace.append(mass.unflatten(-1,(-1,8)).sum(-1))
            indices.append(idx)''')
make('rl.py','trace=None\n'+s)
s=(r/'baselines/baseline.py').read_text().replace("arm=sys.argv[1];assert arm in ['rag2','context']","arm='rag2';K=2").replace("ranked[:2]","ranked[:K]")
s=s[:s.index('previous=None')]+"""alt=json.load(open('alt.json'));previous=None
for row in rows:
 loc=row['loc']
 for mode in ['rag4','rag8','rag16']+(['ragplus64','ragplus256','ragplus512'] if row['split']=='original' else []):
  dest=Path(mode);dest.mkdir(exist_ok=True)
  if (dest/(str(row['id'])+'.json')).exists():continue
  if previous!=loc:
   previous=loc;rgb=frames(loc);reset();t=now();bank=build_index(rgb);build=now()-t;mem=peak()
   if any(x['loc']==loc and x['split']=='original' for x in rows):
    noise=np.concatenate([frames(pair) for pair in alt[str(loc[0])]])[:4096]
    vec=[];costs={};j=0
    for k in [64,256,512]:
     t=now();vec.append(build_index(noise[8*j:8*k]));costs[k]=costs.get(j,0)+now()-t;j=k
    extended=np.concatenate([rgb,noise]);vectors=torch.cat([bank]+vec)
  if 'plus' in mode:
   K=2;k=int(mode[7:]);n=loc[1]+k
   result=request(row,extended[:8*n],vectors[:n],build+costs[k],mem)
  else:
   K=int(mode[3:]);result=request(row,rgb,bank,build,mem)
  save(dest,row,**result)
"""
make('rag_eval.py',s)
for job in ['mem','rag','scratch']:
 if job=='scratch' and not P('scratch.py').exists():continue
 checks=(r/'baselines/checks').read_text()
 if job=='mem':checks+=(a/'rlfinal.pt.sha256').read_text()
 if job=='scratch':checks=''.join(h+'  banks/'+n+'\n' for h,n in (l.split() for l in (a/'banks.sha256').read_text().splitlines()))
 P('checks').write_text(checks)
 with tarfile.open(job+'.tar','w') as t:
  for p in [P('checks'),P('alt.json'),r/'bench.py',r/'eval.json',a/'objective.py',P('rag_eval.py'),P('memory_eval.py'),P('rl.py')]+[a/k for k in 'writer.py base.py encoder.py data.py fixed.py memory.py model.py client_judge.py async_state.py video_memory'.split()]+([P('scratch.py'),P('scratch_writer.py')] if job=='scratch' else []):
   t.add(p,arcname=p.name)
