from transformers import AutoTokenizer
import json
t=AutoTokenizer.from_pretrained('./Qwen3-VL-2B-Thinking')
for r in json.load(open('eval.json'))['rows']:
 p=r['p'];q=t.decode(p[3:p.index(151645)],skip_special_tokens=False).strip()
 s=t.apply_chat_template([dict(role='user',content=q)],tokenize=False,add_generation_prompt=True)
 if not s.rstrip().endswith('<think>'):s+='<think>\n'
 assert t.encode(s,add_special_tokens=False)==p,r['id']
print('prompt check passed')
