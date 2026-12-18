from transformers import AutoProcessor
import torch,json,cv2,numpy as np
proc=AutoProcessor.from_pretrained('./Qwen3-VL-2B-Thinking')
def prompt(p,content):
 return p.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
s=open('evaluate_hour.py').read()
a=s[s.index(' content.append(dict(type=\'text\',text=row'):s.index(' reader.model.rope_deltas=')]
for image in (False,True):
 for with_video in (False,True):
  row=next(r for v in json.load(open('questions.json')).values() for r in v['rows'] if bool(r['images'])==image)
  content=[];kwargs={}
  if with_video:
   ids=list(range(8))+list(range(112,120));n=600
   content.append(dict(type='video'))
   kwargs.update(videos=[np.zeros((16,256,448,3),np.uint8)],video_metadata=[dict(fps=8/6,total_num_frames=n*8,frames_indices=ids)],do_sample_frames=False)
  exec('if True:\n'+a.replace(".to('cuda')",""))
  print(image,with_video,length,list(batch),flush=True)
