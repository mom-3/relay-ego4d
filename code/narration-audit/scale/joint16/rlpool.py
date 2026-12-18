import json,random,collections,re
from pathlib import Path
from tokenizers import Tokenizer
import jinja2
p=next((Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Thinking/snapshots').glob('*'))
tok=Tokenizer.from_file(str(p/'tokenizer.json'))
temp=jinja2.Template(json.load(open(p/'chat_template.json'))['chat_template'])
def prompt(r):
    x=temp.render(messages=[dict(role='user',content=r['question'])],add_generation_prompt=True)
    return tok.encode(x if x.rstrip().endswith('<think>') else x+'<think>\n',add_special_tokens=False).ids
def norm(x):return ' '.join(re.findall(r"\w+",x.casefold()))
q=json.load(open('../qa-epoch/qa.json'))
held=set(json.load(open('../heldout.json')))
assert set(r['video_uid'] for r in q['val'])<=held
loc={};off=0
for c,n,_ in json.load(open('sources.json')):
 loc[c]=[off,n];off+=n
for r in q['val']:assert prompt(r)==r['p']
def entry(i,r):
 return dict(id=i,loc=loc[r['clip_uid']],p=prompt(r),answer=r['answer'],hop=r['hop_type'])
used={norm(r['question']) for r in map(json.loads,open('../../../stage2_2b_cot_wave1_1b_passed_cleaned.jsonl'))}
labels=collections.defaultdict(set);pool={}
for i,r in enumerate(map(json.loads,open('../../../stage2_2b_cot_wave1_1b.jsonl'))):
 c=r['clip_uid'];k=norm(r['question']);a=norm(r['answer']);g=r['gold_chunk_ids']
 labels[c,k].add((a,tuple(sorted(g))))
 if r['passed'] or r['video_uid'] in held or c not in loc or k in used or not k or not a:continue
 if not g or min(g)<0 or max(g)>=loc[c][1] or (len(g)>1 and max(g)-min(g)<=1):continue
 if len(g)!=len(r['spans']) or not all(abs(6*x-y[0])<.01 and 0<y[1]-y[0]<=6.01 for x,y in zip(g,r['spans'])):continue
 if re.search(r'[<>]',r['question']+r['answer']) or len(a.split())>5 or a in ('a','the','an','unknown','unclear','not sure','n a'):continue
 pool[c,k]=(i,r)
rng=random.Random(443)
items=list(pool.items());rng.shuffle(items)
seen=set();parents=set();train=[]
for key,(i,r) in items:
 if len(labels[key])!=1 or key[1] in seen or r['video_uid'] in parents:continue
 seen.add(key[1]);parents.add(r['video_uid']);train.append(entry(i,r))
assert not parents & held and len(train)>=2000
val=list(q['val']);rng.shuffle(val)
dev=[entry(r['index'],r) for r in val[:64]]
print(len(train),collections.Counter(r['hop'] for r in train),len(dev),max(len(r['p']) for r in train))
print([r['answer'] for r in train[:20]])
json.dump(dict(train=train,dev=dev),open('rlpool.json','w'))
