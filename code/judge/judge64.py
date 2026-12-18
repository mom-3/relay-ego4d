from pathlib import Path
import os,re,json,http.client,shlex,time,fcntl,hashlib,concurrent.futures,threading,sys
from rag20_judge_prompt import JUDGE_SYSTEM_PROMPT,JUDGE_USER_TEMPLATE,JUDGEMENT_PATTERN,_parse_score
os.umask(0o077)
lock=open('judge.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
token=os.environ["OPENROUTER_API_KEY"]
assert token.startswith('sk-or-')
models=['openai/gpt-oss-safeguard-20b','anthropic/claude-sonnet-5']
guard=threading.Lock()
history=Path('charges.jsonl')
def records(p):return [json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []
def log(x):
 with history.open('a') as f:print(json.dumps(x),file=f,flush=True);os.fsync(f.fileno())
def reserve(i):
 with guard:
    used=sum(1 for x in records(history) if x['event']=='request')
    if used>=95:raise RuntimeError('budget cap')
    log(dict(event='request',attempt=used+1,id=i))
    return used+1
def score(r):
 key=str(r['id'])
 dst=Path('scores')/(key+'.json')
 text=r['answer'].strip()
 assert all('<think>' not in v and '</think>' not in v and '<|' not in v for v in [text,r['question'],r['reference']])
 q=JUDGE_USER_TEMPLATE.format(question=r['question'],ground_truth=r['reference'],answer=text)
 signature=hashlib.sha256((JUDGE_SYSTEM_PROMPT+q).encode()).hexdigest()
 if dst.exists():
    st=json.loads(dst.read_text())
    assert st['hash']==signature
    return st
 if not text:
    st=dict(model='empty',score=0,hash=signature,id=r['id'])
 else:
    assert len((JUDGE_SYSTEM_PROMPT+q).encode())<3800
    for n in range(3):
        sel=models if n==0 else models[1:]
        p=dict(model=sel[0],messages=[dict(role='system',content=JUDGE_SYSTEM_PROMPT),dict(role='user',content=q)],temperature=0.,top_p=.95,max_tokens=512,reasoning=dict(effort='low'),provider=dict(sort='latency',max_price=dict(prompt=2,completion=10)))
        if len(sel)>1:p['models']=sel
        ix=reserve(r['id'])
        c=http.client.HTTPSConnection('openrouter.ai',timeout=55)
        try:
            c.request('POST','/api/v1/chat/completions',body=json.dumps(p).encode(),headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
            resp=c.getresponse();b=json.loads(resp.read())
            usage=b.get('usage') or {}
            with guard:log(dict(event='response',attempt=ix,status=resp.status,cost=usage.get('cost'),model=b.get('model')))
            if resp.status in (401,402,403):raise RuntimeError('access denied '+str(resp.status))
            if resp.status!=200 or not b.get('choices'):
                print('judge HTTP',resp.status,'attempt',ix,flush=True)
                if resp.status==400:print('format',str(b.get('error',{}).get('message'))[:140])
                time.sleep(2);continue
            s=b['choices'][0]['message'].get('content') or ''
            tags=JUDGEMENT_PATTERN.findall(s)
            if not tags or tags[-1].strip().lower() not in ('match','not match'):continue
            st=dict(id=r['id'],hash=signature,model=b['model'],score=int(_parse_score(s)),verdict=tags[-1].strip().lower(),cost=usage.get('cost'))
            break
        except (OSError,http.client.HTTPException,ValueError) as e:print('request error',type(e).__name__,flush=True)
        finally:c.close()
    else:raise RuntimeError('unresolved '+key)
 tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(st));tmp.replace(dst)
 return st
if __name__=='__main__':
 from collections import Counter
 Path('scores').mkdir(exist_ok=True)
 rows=records(Path('sft64.jsonl'))
 assert len(rows)<=64 and len(set(x['id'] for x in rows))==len(rows)
 assert [r['id'] for r in rows]==[r['id'] for r in json.load(open('../archive/rlpool.json'))['dev']][:len(rows)]
 if 'first' in sys.argv:rows=[r for r in rows if r['answer']][:1]
 with concurrent.futures.ThreadPoolExecutor(5) as pool:
    results=list(pool.map(score,rows))
 print('responses',len(results),'models',Counter(r['model'] for r in results),'EM vs judge',Counter((r['em'],s['score']) for r,s in zip(rows,results)))
 print('reported cost',sum(x.get('cost') or 0 for x in records(history)))
 if len(rows)==64:
    with open('report.jsonl','w') as f:
        for r,s in zip(rows,results):print(json.dumps({**r,**s},ensure_ascii=False),file=f)
