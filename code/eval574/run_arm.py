import json,sys,os
from pathlib import Path
import rl as m
import torch
arm=sys.argv[1]
filename,step={'pre':('init.pt',125504),'sft':('final.pt',2906),'rl':('rlfinal.pt',50)}[arm]
data=json.load(open('eval.json'))
m.writer.start_io(data['total'])
m.enc=m.Joint()
rid='./Qwen3-VL-2B-Thinking'
m.tok=m.AutoTokenizer.from_pretrained(rid)
m.eos=m.tok.convert_tokens_to_ids('<|im_end|>')
m.eot=m.tok.convert_tokens_to_ids('<|endoftext|>')
m.reader=m.Qwen3VLForConditionalGeneration.from_pretrained(rid,dtype=m.BF,attn_implementation='sdpa')
m.remove_reader_visual(m.reader)
m.reader.float().cuda().eval()
m.lm=m.reader.model.language_model
m.layer=m.install(m.reader)
if arm=='pre':
 m.mem=m.FrameMemory(1).cuda().eval()
 print('loaded pretraining 125504 with base Reader and Writer',flush=True)
else:
 m.mem=m.FrameMemory(0).cuda().eval()
 state=m.load(filename)
 assert state['step']==step
 if arm=='rl':assert state['reward']=='relay_text_v1'
 for key,mod in [('reader',m.lm),('mem',m.mem),('writer',m.enc.lm),('visual',m.enc.v)]:
  if key!='visual' or arm=='rl':mod.load_state_dict(state[key],strict=True)
 del state
dest=Path(arm);dest.mkdir(exist_ok=True)
def record(row,tok,eos,answers,em,greedy):
 assert greedy and len(answers)==1
 row['answer_out']=answers[0];row['em']=em[0]
 return em
m.judge=record
prev=None
for row in data['rows']:
 out=dest/(str(row['id'])+'.json')
 if out.exists():continue
 loc=row['loc']
 if loc!=prev:
  z=m.enc.bank(m.writer.decode([loc]));prev=loc
 p=row['p']
 row['answer']=row['reference']
 row['question']=m.tok.decode(p[3:p.index(m.eos)],skip_special_tokens=False).strip()
 seq,_,valid,*_=m.sample(row,z,True)
 rec=dict(id=row['id'],question=row['question'],reference=row['answer'],answer=row['answer_out'],em=row['em'],finished=valid[0],length=len(seq[0]),split=row['split'],loc=loc)
 tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(rec));tmp.replace(out)
 print(arm,row['id'],rec['length'],flush=True)
if arm=='pre':
 os.execv(sys.executable,[sys.executable,'timing_queue.py'])
