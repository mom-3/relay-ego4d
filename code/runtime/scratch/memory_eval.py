from sampling import CAP,CONFIG,stream,draw
import json,sys,os
from pathlib import Path
import rl as m
import torch
arm={'scratch':'sft','mem':'rl'}.get(sys.argv[1],sys.argv[1])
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
from objective import correct
from pathlib import Path
mode=sys.argv[1]
@torch.no_grad()
def request(row,z,build,mem,limit=CAP):
 gen=stream(str(globals().get('uid','ego'))+'/'+str(row['id']))
 reset();start=now()
 prompt=m.tok.apply_chat_template([dict(role='user',content=row['question'])],tokenize=False,add_generation_prompt=True)
 if not prompt.rstrip().endswith('<think>'):prompt+='<think>\n'
 ids=m.tok.encode(prompt,add_special_tokens=False)
 assert ids==row['p'],(ids,row['p'])
 x=torch.tensor([ids],device='cuda')
 cache=None;seq=[]
 with torch.autocast('cuda',dtype=m.BF):
  m.trace=[] if mode=='trace' else None
  if mode!='off':m.attach(z,1)
  for j in range(limit):
   h,cache=m.run(x,cache,True)
   x=draw(m.reader.lm_head(h[:,-1]).float(),gen)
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
 extra={}
 if m.trace is not None:
  extra=dict(trace=torch.cat(m.trace).cpu().tolist(),tokens=seq)
  m.trace=None
 return dict(**extra,**metrics(build,mem,start,first,end,len(seq),len(ids)),answer=answer,finished=valid,decoding=CONFIG,draw_seed=gen.initial_seed(),em=correct(text,row['reference']) if valid else 0)
rows=[x for x in data['rows'] if os.environ.get('SUBSET','all')=='all' or (x['split']=='original')==(os.environ['SUBSET']=='matched')]
rows.sort(key=lambda x:x['loc'])
for row in rows:
 p=row['p'];row['question']=m.tok.decode(p[3:p.index(m.eos)],skip_special_tokens=False).strip()
alt=json.load(open('alt.json'))
for _ in range(2):request(rows[0],m.enc.bank(m.writer.decode([(0,4)])),0,0,4)
prev=None
for row in rows:
 loc=row['loc'];n=loc[1]
 modes=[sys.argv[1]] if sys.argv[1]!='mem' else ['off','shuffled','trace']+(['plus64','plus256','plus512'] if row['split']=='original' else [])
 for mode in modes:
  dest=Path(mode);dest.mkdir(exist_ok=True)
  if (dest/(str(row['id'])+'.json')).exists():continue
  if mode=='off':
   save(dest,row,**request(row,None,0,0));continue
  if prev!=loc:
   prev=loc;rgb=m.writer.decode([loc]);reset();tic=now();z=m.enc.bank(rgb);build=now()-tic;mem=peak()
   del rgb
   if sys.argv[1]=='mem':
    count=512 if any(t['loc']==loc and t['split']=='original' for t in rows) else n
    pieces=[];costs={};cursor=0
    for k in [64,256,512] if count==512 else [count]:
     keys=[];left=k-cursor;skip=cursor
     for start,size in alt[str(loc[0])]:
      if skip>=size:skip-=size;continue
      take=min(left,size-skip);keys.append((start+skip,take));left-=take;skip=0
      if not left:break
     assert not left
     rgb=m.writer.decode(keys);tic=now();pieces.append(m.enc.bank(rgb));del rgb
     costs[k]=costs.get(cursor,0)+now()-tic;cursor=k
    noise=torch.cat(pieces);del pieces
  if mode=='shuffled':result=request(row,noise[:n],0,0)
  elif mode.startswith('plus'):
   k=int(mode[4:]);result=request(row,torch.cat((z,noise[:k])),build+costs[k],mem)
  else:result=request(row,z,build,mem)
  save(dest,row,**result)
