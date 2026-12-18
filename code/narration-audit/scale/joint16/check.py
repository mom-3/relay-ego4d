import torch,safetensors,os,sys
s=sys.argv[1]
d=torch.load(s+'.pt',weights_only=True,map_location='cpu',mmap=True)
assert d['arch']=='joint16' and d['manifest']=='a6cd82f1db3f3dbc5a0801894f4d0201d08207a36dd392b757da3bed0d5b3d10'
print(d['step'],d['rates'],[len(d[k]) for k in ('reader','writer','mem')],len(d.get('optimizer',{}).get('state',{})))
for k,m in [('writer','Embedding-2B'),('reader','2B-Thinking')]:
 with safetensors.safe_open('Qwen3-VL-'+m+'/model.safetensors',framework='pt') as f:
    for i in (0,13,27):
        key=f'layers.{i}.mlp.down_proj.weight'
        a=d[k][key][:16]
        b=f.get_slice(next(n for n in f.keys() if n.endswith('.'+key)))[:16].float()
        print(k,i,(a!=b).sum().item(),(a-b).norm().item())
        assert a.dtype==torch.float32 and (a-b).norm()>0
if s=='predecay':
 assert d['step']==2615
 del d['optimizer']
 torch.save(d,'preweights.tmp')
 os.replace('preweights.tmp','preweights.pt')
if s=='final':assert d['step']==2906
