import numpy as np,json,collections
from pathlib import Path
from tokenizers import Tokenizer
tok=Tokenizer.from_file(str(next(Path.home().glob('.cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Thinking/snapshots/*/tokenizer.json'))))
e=tok.token_to_id('</think>')
q=json.load(open('qa.json'));batches=q['steps'];tr=[r for b in batches for r in b]
for rows in (tr,q['val']):
 print(len(rows))
 counts=np.array([[len(r['y']),r['y'].index(e),len(r['y'])-r['y'].index(e)-3,r['loc'][2],len(r['gold_chunk_ids'])] for r in rows])
 print('total',counts.sum(0),'mean',counts.mean(0),'quant',np.percentile(counts,[0,10,50,90,100],axis=0))
 print('ans in think',sum(r['reader_answer'].strip().lower() in r['reader_think'].lower() for r in rows))
 print('gold in think',sum(r['answer'].strip().lower() in r['reader_think'].lower() for r in rows))
 print('unique questions',len(set((r['clip_uid'],r['question']) for r in rows)))
 print('multi',sum(counts[:,4]>1))
print('tok per batch',np.percentile([sum(len(r['y']) for r in b) for b in batches],[0,10,50,90,100]))
print('clip per batch',np.mean([len(set(r['clip_uid'] for r in b)) for b in batches]))
print('micro split',sum(max(r['n'] for r in b)*len(b)>7200 for b in batches))
print('clips with train/val overlap',len({r['clip_uid'] for r in tr}&{r['clip_uid'] for r in q['val']}))
print('question overlap',sum(r['question'] in {v['question'] for v in tr} for r in []) )
print('multi cross',sum(max(r['gold_chunk_ids'])-min(r['gold_chunk_ids'])>1 for r in tr))
print('QA with 1st token weight percent',100*np.mean([len(b)/sum(len(r['y']) for r in b) for b in batches]))
