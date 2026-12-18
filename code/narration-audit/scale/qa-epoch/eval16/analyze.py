import csv,json,statistics as st
from pathlib import Path
data=[json.loads(l) for l in open('slots.jsonl')]
orig={r['index']:r for r in map(json.loads,open('../1/details.jsonl')) if r['step']==2906}
assert len(data)==2296 and len(orig)==574
cols=['doc_access_acc','top16_gold_mass','per_head_hit','any_head_hit','all_gold_any_head','dense_gold_mass','dense_R1','access','uniform_mass','sparse_R1']
out=[]
for mode in ('prompt','targets','think','answer'):
 a=[r for r in data if r[2]==mode]
 assert len(a)==574 and {r[0] for r in a}==orig.keys()
 for group in ('all','single','multi'):
    sub=[r for r in a if group=='all' or (r[1]==1)==(group=='single')]
    n=sum(r[3] for r in sub)
    res=dict(mode=mode,group=group,qa=len(sub),tokens=n)
    res.update({k:sum(r[i]*r[3] for r in sub)/n for i,k in enumerate(cols,4)})
    assert res['doc_access_acc']<=res['per_head_hit']<=res['any_head_hit']
    out.append(res)
    print(mode,group,n,*[round(res[k],6) for k in cols])
 if mode in ('prompt','targets'):
    for i,k in [(9,'mass'),(10,'R1'),(11,'access')]:
        ref=[orig[r[0]]['prompt_'+k] if mode=='prompt' else orig[r[0]][k+'_sum']/r[3] for r in a]
        print('delta',mode,k,st.mean(abs(r[i]-v) for r,v in zip(a,ref)),max(abs(r[i]-v) for r,v in zip(a,ref)))
with open('/mnt/data/ego4d-final-retrieval.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
