from pathlib import Path
import os,re,json,http.client,shlex,time,fcntl,hashlib,concurrent.futures,threading,socketserver,collections
from rag20_judge_prompt import JUDGE_SYSTEM_PROMPT,JUDGE_USER_TEMPLATE,JUDGEMENT_PATTERN,_parse_score
os.umask(0o077)
lock=open('broker.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
token=os.environ["OPENROUTER_API_KEY"]
assert token.startswith('sk-or-')
models=['openai/gpt-oss-safeguard-20b','anthropic/claude-sonnet-5']
guard=threading.Lock()
db=Path('verdicts.jsonl')
charges=Path('usage.jsonl')
pool=json.load(open('../archive/rlpool.json'))
refs={k:{r['id']:r['answer'] for r in v} for k,v in pool.items()}
def records(p):return list(map(json.loads,p.open())) if p.exists() else []
def append(p,d):
 with p.open('a') as f:print(json.dumps(d),file=f,flush=True);os.fsync(f.fileno())
def sig(q,a):return hashlib.sha256((JUDGE_SYSTEM_PROMPT+JUDGE_USER_TEMPLATE.format(question=q,ground_truth=a[0],answer=a[1])).encode()).hexdigest()
cache={x['hash']:x for x in records(db)}
for x in records(Path('../judge/report.jsonl')):
 assert x['hash']==sig(x['question'],(x['reference'],x['answer'].strip()))
 cache[x['hash']]={k:x[k] for k in ('hash','score','model')}
usage=records(charges);cost=sum(x['cost'] for x in usage)
attempts=len(usage)
def use_sampled_sonnet():
 global models,db,cache
 models=['anthropic/claude-sonnet-5']
 db=Path('sampled-sonnet5-default-v1.jsonl')
 cache={x['hash']:x for x in records(db) if x['model']==models[0]}
def verdict(question,reference,text):
 global cost,attempts
 key=sig(question,(reference,text))
 if key in cache:return cache[key]
 if not text:return dict(hash=key,model='empty',score=0)
 q=JUDGE_USER_TEMPLATE.format(question=question,ground_truth=reference,answer=text)
 if len(q.encode())>4800:raise ValueError('unexpected output size')
 for n in range(5):
    with guard:
        if cost>=7.8 or attempts>=40000:raise RuntimeError('cost guard')
        attempts+=1
    sel=models if len(models)==1 or n%2==0 else models[1:]
    p=dict(model=sel[0],messages=[dict(role='system',content=JUDGE_SYSTEM_PROMPT),dict(role='user',content=q)],temperature=0.,top_p=.95,max_tokens=512,reasoning=dict(effort='low'),provider=dict(sort='latency',max_price=dict(prompt=2,completion=10)))
    if models==['anthropic/claude-sonnet-5']:
        p.pop('temperature')
        p.pop('top_p')
    if len(sel)>1:p['models']=sel
    c=http.client.HTTPSConnection('openrouter.ai',timeout=30)
    try:
        c.request('POST','/api/v1/chat/completions',body=json.dumps(p).encode(),headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
        resp=c.getresponse();b=json.loads(resp.read())
        model=b.get('model','');amount=(b.get('usage') or {}).get('cost')
        if amount is None:amount=.02 if resp.status==200 else 0.
        with guard:
            cost+=float(amount);append(charges,dict(time=time.time(),status=resp.status,cost=amount,model=model))
        if resp.status in (401,402,403):raise RuntimeError('access error')
        if resp.status==200 and b.get('choices') and model in models:
            s=b['choices'][0]['message'].get('content') or ''
            tags=JUDGEMENT_PATTERN.findall(s)
            if tags and tags[-1].strip().lower() in ('match','not match'):
                result=dict(model=model,hash=key,score=int(_parse_score(s)))
                with guard:append(db,result);cache[key]=result
                return result
    except (OSError,http.client.HTTPException,ValueError,KeyError):pass
    finally:c.close()
    time.sleep(min(2**n,8))
 raise RuntimeError('unresolved')
workers=concurrent.futures.ThreadPoolExecutor(8)
def process(req):
 q=req['q'];answers=req['answers'];split=req['split'];idx=req['id']
 gold=refs[split][idx]
 assert q and len(q)<800 and len(answers)==(8 if split=='train' else 1)
 assert all(not re.search(r'</?think>|<\|',v) for v in [q,gold]+answers)
 jobs={s:workers.submit(verdict,q,gold,s) for s in set(answers)}
 out=[jobs[s].result() for s in answers]
 res=dict(scores=[s['score'] for s in out],models=[s['model'] for s in out],hashes=[s['hash'] for s in out])
 print(time.ctime(),split,idx,'hits',sum(res['scores']),'calls',attempts,'cost',round(cost,5),flush=True)
 return res
class Handler(socketserver.StreamRequestHandler):
 def handle(self):
    try:result=process(json.loads(self.rfile.readline(65536)))
    except Exception as e:
        print('unresolved',type(e).__name__,flush=True);result=dict(error='unresolved')
    self.wfile.write(json.dumps(result).encode()+b'\n')
if __name__=='__main__':
 sock=Path('broker.sock')
 if sock.is_socket():sock.unlink()
 with socketserver.UnixStreamServer(str(sock),Handler) as server:
    print('ready',len(cache),flush=True);server.serve_forever()
