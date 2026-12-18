import json,collections
from pathlib import Path
folder=Path('results')
def load(n):return json.loads((folder/f'current_{n}.json').read_text())
total=sum(v for _,v in load('kern'))
bins=collections.Counter()
for name,v in load('shapes'):
    if '_flash' in name:
        kind='ViT FlashAttention' if '448, 16' in name else ('Writer FlashAttention' if '925, 16' in name else 'Reader FlashAttention')
    elif 'addmm' in name:
        kind='ViT MLP' if '229376' in name and '4096' in name else 'ViT other projections'
    else:
        kind='LM MLP' if '6144' in name else 'LM attention projections'
    bins[kind]+=v
bins['other']=total-sum(bins.values())
for k,v in bins.items():print(k,round(100*v/total,2))
for key in ['MLP','FlashAttention','GEMM']:
    p=sum(v for k,v in bins.items() if key in k or key=='GEMM' and ('MLP' in k or 'projections' in k))/total
    print(key,'fraction',round(p,4),'10% faster hypothetical overall gain',round(1/(1-.926*p/11)-1,4))
