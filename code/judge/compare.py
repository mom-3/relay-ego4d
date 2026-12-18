import csv,json,pathlib,collections,math
from pathlib import Path
rows=list(map(json.loads,open('report.jsonl')))
prior=next(x for x in map(json.loads,open('../archive/rl.jsonl')) if x['event']=='dev' and x['step']==0)
heldout=json.load(open('../archive/rlpool.json'))['dev']
assert len(rows)==64 and [r['id'] for r in rows]==[r['id'] for r in heldout]
assert [r['reference'] for r in rows]==[r['answer'] for r in heldout]
assert len({r['id'] for r in rows})==64
print('EM disagreements',sum(r['em']!=x for r,x in zip(rows,prior['hits'])))
print('models',collections.Counter(r['model'] for r in rows))
print('EM, judge',collections.Counter((r['em'],r['score']) for r in rows))
print('unfinished',sum(not r['finished'] for r in rows))
for hop in ['all','single','multi']:
 subset=[r for r,h in zip(rows,heldout) if hop=='all' or h['hop']==hop]
 n=len(subset);em=sum(r['em'] for r in subset);yes=sum(r['score'] for r in subset)
 print(hop,n,em,yes,round(yes/n*100,2))
for r in rows:
 if r['score']!=r['em']:print(r['id'],r['reference'],'=>',r['answer'][:190])
detail={r['index']:r for r in map(json.loads,open('../archive/details.jsonl')) if r['step']==2906}
for r in rows:
 for k in ('prompt_R1','prompt_R5','prompt_mass'):
    r[k]=detail[r['id']][k]
for k in ('prompt_R1','prompt_R5'):
 for flag in (1,0):
    u=[r for r in rows if r[k]==flag]
    print(k,flag,len(u),sum(x['em'] for x in u),sum(x['score'] for x in u))
fields=['id','hop','question','reference','answer','finished','em','score','model','prompt_R1','prompt_R5','prompt_mass']
with open('sft64-judged.csv','w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
 for r,h in zip(rows,heldout):
    out=dict(r,hop=h['hop'])
    for k in ('question','answer','reference'):
        if out[k].lstrip().startswith(('=','+','-','@')):out[k]="'"+out[k]
    w.writerow(out)
print('reported cost',sum(x.get('cost') or 0 for x in map(json.loads,open('charges.jsonl'))))
