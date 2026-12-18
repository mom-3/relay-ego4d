import json,collections
from tokenizers import Tokenizer
from pathlib import Path
tok=Tokenizer.from_file(str(next(Path.home().glob('.cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Thinking/snapshots/*/tokenizer.json'))))
e=tok.token_to_id('</think>')
q=json.load(open('qa.json'))
rows=q['val']+sum(q['steps'],[])
print(len(rows),collections.Counter(r['y'][r['y'].index(e)+1] for r in rows).most_common(8))
print('short',sum(r['y'].index(e)+2>=len(r['y'])-1 for r in rows))
print('peak',max(x['loc'][2] for x in q['val']),min(x['loc'][2] for x in q['val']))
print([max((r['loc'][1]+r['loc'][2]+511)//512 for batch in q['steps'][:k] for r in batch) for k in [25,100,200,225,250,1453]])
