import torch,types,sys
from pathlib import Path
torch.Tensor.cuda=lambda self,*a,**kw:self
torch.nn.Module.cuda=lambda self,*a,**kw:self
m=types.ModuleType('model')
sys.modules['model']=m
exec(Path('model.py').read_text().replace("dev='cuda'","dev='cpu'"),m.__dict__)
for name in ('encoder','writer'):
 m=types.ModuleType(name);sys.modules[name]=m
 src=Path(name+'.py').read_text().replace("device='cuda'","device='cpu'").replace('pin_memory=True','pin_memory=False').replace(".to('cuda')",".to('cpu')")
 exec(src,m.__dict__)
import writer
exec(Path('rl.py').read_text().split('def main(')[0].replace("device='cuda'","device='cpu'").replace("autocast('cuda'","autocast('cpu'"))
torch.set_num_threads(5)
def monitor(n):
 def hook(mod,inputs,out):
    t=out[0] if isinstance(out,tuple) else out
    if isinstance(t,torch.Tensor):print(n,t.dtype,t.detach().abs().max(),flush=True)
 return hook
writer.start_io(694287)
enc=Joint()
print('native init',flush=True)
rgb=writer.decode([(0,2)])
print('params',enc.v.patch_embed.proj.weight.norm(),enc.v.pos_embed.weight.norm(),enc.lm.embed_tokens.weight.norm())
for n,m in [('patch',enc.v.patch_embed),('pos',enc.v.pos_embed),('blk0',enc.v.blocks[0]),('blk23',enc.v.blocks[-1]),('merger',enc.v.merger),('embed',enc.lm.embed_tokens),('lm0',enc.lm.layers[0]),('lm27',enc.lm.layers[-1])]:m.register_forward_hook(monitor(n))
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
