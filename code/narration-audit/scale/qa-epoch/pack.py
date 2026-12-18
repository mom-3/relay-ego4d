import json,random,numpy as np,collections
from pathlib import Path
from tokenizers import Tokenizer
import jinja2
p=next((Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Thinking/snapshots').glob('*'))
tok=Tokenizer.from_file(str(p/'tokenizer.json'))
temp=jinja2.Template(json.load(open(p/'chat_template.json'))['chat_template'])
h=set(json.load(open('../heldout.json')))
assert not h.intersection(r['parent'] for r in json.load(open('../visual-v3-mean/manifest.json')) if r['split']=='train')
rng=random.Random(42)
groups=collections.defaultdict(list)
val=[]
for i,r in enumerate(map(json.loads,open('../../../stage2_2b_cot_wave1_1b_passed_cleaned.jsonl'))):
    assert r['passed']
    r['index']=i
    if r['video_uid'] in h:val.append(r)
    else:groups[r['clip_uid']].append(r)
clips=list(groups)
rng.shuffle(clips)
rows=val+[r for c in clips for r in groups[c]][:46485]
assert len(val)==574
def prompt(r):
    x=temp.render(messages=[dict(role='user',content=r['question'])],add_generation_prompt=True)
    return x if x.rstrip().endswith('<think>') else x+'<think>\n'
for part,strings in [('p',[prompt(r) for r in rows]),('y',[r['reader_think'].strip()+'\n</think>\n\n'+r['reader_answer'].strip()+'<|im_end|>' for r in rows])]:
    for r,x in zip(rows,tok.encode_batch(strings,add_special_tokens=False)):r[part]=x.ids
for r in rows:r['n']=len(r['p'])+len(r['y'])
print(np.percentile([r['n'] for r in rows],[0,50,95,100]))
assert max(r['n'] for r in rows)<=4096
paths={p.name.split('.')[0]:p.parent for p in (Path.home()/'data').glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
shards=[[],[]]; sizes=[0,0]; seen={}
for r in rows:
    c=r['clip_uid']
    if c not in seen:
        root=paths[c]
        idx=np.load(root/(c+'.idx.npy'))
        n=len(idx)
        assert idx.shape==(n,8,2)
        assert (idx[:,:,1]>0).all()
        assert np.allclose(np.load(root/(c+'.bounds.npy'))[:,0],np.arange(n)*6)
        a=int(sizes[0]>sizes[1])
        seen[c]=[a,sizes[a],n]
        sizes[a]+=n
        shards[a].append([c,n,str(root)])
    r['loc']=seen[c]
    assert 0<=min(r['gold_chunk_ids'])<=max(r['gold_chunk_ids'])<seen[c][2]
order=[]
for i in range(0,46485,800):
    bucket=sorted(rows[len(val)+i:len(val)+i+800],key=lambda r:r['n'])
    steps=[bucket[x:x+32] for x in range(0,len(bucket),32)]
    rng.shuffle(steps)
    order.extend(steps)
print('sizes',sizes,len(seen),'padding',sum(max(r['n'] for r in b)*32 for b in order)/sum(r['n'] for b in order for r in b))
for a in range(2):json.dump(shards[a],open('shard%d.json'%a,'w'))
assert len(order)==1453 and sum(map(len,order))==46485
assert len({r["index"] for batch in order for r in batch})==46485
assert not h.intersection(b["parent"] for b in json.load(open("../formal-mean/plan.json"))["banks"])
for a in range(2):
    pilot=json.load(open(f"../qa500/shard{a}.json"))
    assert shards[a][:len(pilot)]==pilot
json.dump(dict(val=sorted(val,key=lambda r:r['n']),steps=order,sizes=sizes),open('qa.json','w'))
