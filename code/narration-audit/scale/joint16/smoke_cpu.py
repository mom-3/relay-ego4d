import torch,types,sys
from pathlib import Path
torch.Tensor.cuda=lambda self,*a,**kw:self
torch.nn.Module.cuda=lambda self,*a,**kw:self
m=types.ModuleType('model')
sys.modules['model']=m
exec(Path('model.py').read_text().replace("dev='cuda'","dev='cpu'"),m.__dict__)
import writer
orig=torch.empty
def empty(*a,**kw):
 kw.pop("pin_memory",None);return orig(*a,**kw)
torch.empty=empty
from transformers.feature_extraction_utils import BatchFeature
BatchFeature.to=lambda self,*a,**kw:self
orig_tensor=torch.tensor
def tensor(*a,**kw):
 if kw.get('device')=='cuda':kw['device']='cpu'
 return orig_tensor(*a,**kw)
torch.tensor=tensor
real=writer.template
def template(proc,images,count):
    # Native processor, cuda transfer is redirected for this test.
    return real(proc,images,count)
writer.template=template
exec(Path('rl.py').read_text().split('def main(')[0].replace("device='cuda'","device='cpu'").replace("autocast('cuda'","autocast('cpu'"))
writer.start_io(694287)
enc=Joint()
print('native init',flush=True)
rgb=writer.decode([(0,2)])
z=enc.bank(rgb)
print('z',z.shape,z.norm(),flush=True)
rid='./Qwen3-VL-2B-Thinking'
tok=AutoTokenizer.from_pretrained(rid)
eos=tok.convert_tokens_to_ids('<|im_end|>');eot=tok.convert_tokens_to_ids('<|endoftext|>')
reader=Qwen3VLForConditionalGeneration.from_pretrained(rid,dtype=BF,attn_implementation='sdpa')
remove_reader_visual(reader)
reader.float().eval()
lm=reader.model.language_model
mem=FrameMemory(1)
layer=install(reader)
G=2;CAP=3
row={'p':[151644,1234,456,151645],'answer':'yes'}
roll=sample(row,z)
print('sample',roll[0],flush=True)
print(backward(row,rgb,z,(roll[0],[1,0],[True,True],*roll[3:]),True),flush=True)
for mod in [enc.v,enc.lm,reader,mem]:
 assert all(p.grad is not None for p in mod.parameters())
 print('norm',torch.nn.utils.get_total_norm([p.grad for p in mod.parameters()]),flush=True)
print('pos',enc.v.pos_embed.weight.grad.norm())
