from pathlib import Path as P
import json,sys,os,tarfile,hashlib
root=P.cwd();job,phase=sys.argv[1:]
out=root/job/('matched.jsonl' if phase=='matched' else 'judged.jsonl')
archive=(root if job!='scratch' else root.parent)/job/(phase+'.tar')
ref={r['id']:r for r in json.load(open('../../eval.json'))['rows']}
methods={'main':'rl sft pre','rag':'context rag2 rag4 rag8 rag16 ragplus64 ragplus256 ragplus512','mem':'off shuffled trace plus64 plus256 plus512','scratch':'scratch'}[job].split()
expect={f'{m}/{i}.json' for m in methods for i,x in ref.items() if (phase=='results' and 'plus' not in m) or x['split']=='original'}
cfg=dict(do_sample=True,temperature=.6,top_k=20,top_p=.95,repetition_penalty=1.,presence_penalty=0.,seed=1234,max_new_tokens=1024)
def rows():
 with tarfile.open(archive) as t:
  assert {x.name for x in t if x.name.endswith('.json')}==expect
  for path in sorted(expect):
   r=json.load(t.extractfile(path))
   i=r['id'];v=ref[i];assert P(path).stem==str(i) and r['reference']==v['reference'] and r['loc']==v['loc'] and r['split']==v['split']
   assert r['decoding']==cfg and 0<r['length']<=1024 and (r['finished'] or r['length']==1024)
   assert r['draw_seed']==int.from_bytes(hashlib.sha256(f'1234/ego/{i}'.encode()).digest()[:8],'little')&((1<<63)-1)
   assert r['e2e_ms']>=r['ttft_ms']>0 and abs(r['ttft_ms']+r['decode_ms']-r['e2e_ms'])<1e-4
   assert not any(a in r[k] for a in ('<think>','</think>','<|') for k in ('question','reference','answer'))
   for k in ['trace','tokens','ranked']:r.pop(k,None)
   yield dict(**r,method=path.split('/')[0])
records=list(rows())
os.chdir('../../../judged');sys.path.insert(0,os.getcwd())
import broker
broker.use_sampled_sonnet()
primary='anthropic/claude-sonnet-5'
def judge(r):
 v=broker.verdict(r['question'],r['reference'],r['answer'])
 assert v['model']==(primary if r['answer'] else 'empty')
 return v
with out.with_suffix('.tmp').open('w') as f:
 for j in range(0,len(records),16):
  batch=records[j:j+16]
  for r,v in zip(batch,broker.workers.map(judge,batch)):
   print(json.dumps(dict(**r,score=v['score'],judge=v['model'])),file=f,flush=True)
out.with_suffix('.tmp').replace(out)
