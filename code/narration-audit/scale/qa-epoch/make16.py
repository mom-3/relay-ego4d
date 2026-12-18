from pathlib import Path
s=Path('bs32/sft.py').read_text()
s=s.replace('TOTAL,WARM,STABLE=1453,73,1308','TOTAL,WARM,STABLE=2906,145,2615\nRATES=(3.5e-6,3.5e-5)').replace('factor(73)==factor(1308)','factor(WARM)==factor(STABLE)').replace('[5e-6,5e-5]','RATES').replace("'lr':5e-6","'lr':RATES[0]").replace("'lr':5e-5","'lr':RATES[1]")
s=s.replace("assert len(data['val'])", """assert manifest=='c6443b75b59fdfb5f930e39c305522fcd6a719ecaae682c5ecee6c771b24b2aa'
src_rows=[r for b in data['steps'] for r in b]
data['steps']=[src_rows[i:i+16] for i in range(0,len(src_rows),16)]
assert len(src_rows)==46485 and len(data['steps'][-1])==5
manifest=hashlib.sha256((manifest+'|bs16|'+str((TOTAL,WARM,STABLE,RATES))).encode()).hexdigest()
print('recipe',TOTAL,WARM,STABLE,RATES,len(src_rows),manifest)
assert len(data['val'])""")
s=s.replace("reader=lm.state_dict(),arch=", "global_batch=16,wsd=(WARM,STABLE,TOTAL),rates=RATES,reader=lm.state_dict(),arch=")
s=s.replace("        log('train',step,", """        with open('clipping.jsonl','a') as fp:
            for j,(row,vals) in enumerate(zip(block,v),k+1):
                ce,ac,rn,mn,gn=map(float,vals)
                rec=dict(step=j,qa=len(row),tokens=sum(len(r['y']) for r in row),reader_norm=rn,memory_norm=mn,total_norm=gn,clip_scale=min(1.,1./(gn+1e-6)),ce=ce,access=ac,lr_factor=factor(j))
                print(json.dumps(rec,allow_nan=False),file=fp)
        log('train',step,""")
s=s.replace('if not start:evaluate(0,True)','if not start:evaluate(0)').replace('evaluate(step,step==TOTAL)','evaluate(step)')
Path('sft16.py').write_text(s)
w=Path('bs32/watch_main.py').read_text().replace('1453','2906').replace("'details.jsonl','metrics.jsonl'","'clipping.jsonl','details.jsonl','metrics.jsonl'").replace('sft.py 1','sft16.py 1')
Path('watch16.py').write_text(w)
