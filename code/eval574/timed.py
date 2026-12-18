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
from bench import reset,now,peak,metrics,save
from objective import correct,CAP
from pathlib import Path
dest=Path('timed_'+arm);dest.mkdir(exist_ok=True)
@torch.no_grad()
def request(row,z,build,mem,limit=CAP):
 reset();start=now()
 prompt=m.tok.apply_chat_template([dict(role='user',content=row['question'])],tokenize=False,add_generation_prompt=True)
 if not prompt.rstrip().endswith('<think>'):prompt+='<think>\n'
 ids=m.tok.encode(prompt,add_special_tokens=False)
 assert ids==row['p'],(ids,row['p'])
 x=torch.tensor([ids],device='cuda')
 cache=None;seq=[]
 with torch.autocast('cuda',dtype=m.BF):
  m.attach(z,1)
  for j in range(limit):
   h,cache=m.run(x,cache,True)
   x=m.reader.lm_head(h[:,-1]).float().log_softmax(-1).argmax(-1,keepdim=True)
   v=x.item()
   if not j:first=now()
   seq.append(v)
   if v in (m.eos,m.eot):break
 end=now()
 m.layer.read=None
 valid=seq[-1] in (m.eos,m.eot)
 text=m.tok.decode(seq[:-1] if valid else seq,skip_special_tokens=False)
 answer=text.partition('</think>')[2].strip() if valid and text.count('</think>')==1 else ''
 if '<think>' in answer or '<|' in answer:answer=''
 return dict(**metrics(build,mem,start,first,end,len(seq),len(ids)),answer=answer,finished=valid,em=correct(text,row['reference']) if valid else 0)
rows=[r for r in data['rows'] if r['split']=='original']
assert len(rows)==64
for row in rows:
 p=row['p'];row['question']=m.tok.decode(p[3:p.index(m.eos)],skip_special_tokens=False).strip()
for _ in range(2):request(rows[0],m.enc.bank(m.writer.decode([(0,4)])),0,0,4)
prev=None;z=None
for row in rows:
 if (dest/(str(row['id'])+'.json')).exists():continue
 if row['loc']!=prev:
  prev=row['loc'];rgb=m.writer.decode([prev])
  z=None;reset();start=now()
  z=m.enc.bank(rgb);build=now()-start;mem=peak()
 save(dest,row,**request(row,z,build,mem))
