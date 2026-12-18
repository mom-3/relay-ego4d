from pathlib import Path
s=Path('../qa-epoch/sft16.py').read_text()
s=s[:s.index('arm=int')] + """import writer
arm=1
name='joint16'
""" + s[s.index('TOTAL,WARM'):]
s=s.replace('RATES=(3.5e-6,3.5e-5)','RATES=(5e-6,5e-5,5e-6)')
s=s[:s.index('data=json')] + """data=json.load(open('plan.json'))
manifest=hashlib.sha256(Path('plan.json').read_bytes()).hexdigest()
assert manifest=='a6cd82f1db3f3dbc5a0801894f4d0201d08207a36dd392b757da3bed0d5b3d10'
writer.start_io(data['total'])
print('recipe',TOTAL,WARM,STABLE,RATES,manifest,'replay tile',writer.tile)
""" + s[s.index('def log('):]
s=s[:s.index('def save(')]+"""def save(step,final):
    d=dict(mem=mem.state_dict(),step=step,seed=seed,init=name,manifest=manifest,layer=26,topk=16,
        global_batch=16,wsd=(WARM,STABLE,TOTAL),rates=RATES,reader=lm.state_dict(),writer=enc.lm.state_dict(),
        arch='joint16',reader_id=READER_ID,writer_id=WRITER_ID,writer_tile=writer.tile)
    if not final:d['optimizer']=opt.state_dict()
    path='final.pt' if final else 'resume.pt'
    torch.save(d,path+'.tmp')
    os.replace(path+'.tmp',path)
    if step==STABLE:
        os.link(path,'predecay.tmp');os.replace('predecay.tmp','predecay.pt')
    print('saved',step,time.time())
banks=writer.Banks()
enc=writer.Encoder()
""" + s[s.index("rid='./Qwen"):]
s=s[:s.index("    x,y,*_=")]+s[s.index('reader=Qwen'):]
s=s.replace("mp=list(mem.parameters())","mp=list(mem.parameters());wp=enc.params").replace("'lr':RATES[1]}]","'lr':RATES[1]},{'params':wp,'lr':RATES[2]}]")
s=s.replace('budget=7200','budget=4400').replace("r['video_uid']","r['index']")
s=s.replace('    vectors=[]\n    with torch.autocast','''    vectors=[]
    keys=writer.locs(rows)
    zs=[]
    for j in range(0,len(keys),6):
        zs.append(enc.encode(writer.decode(keys[j:j+6]),False))
    banks.set(keys,torch.cat(zs))
    with torch.autocast''')
s=s.replace('    reader.train();mem.train()','    reader.train();mem.train();banks.z=None')
s=s.replace('            aux[\'scores\']=s',"""            aux['scores']=s
            if not torch.is_grad_enabled():
                top,idx=s.topk(16,dim=-1,sorted=False)
                top=top[b,t].float().softmax(-1)
                hits=gold[b[:,None,None],idx[b,t]//8].float()
                aux['sparse']=torch.stack([hits.mean((1,2)),(hits*top).sum(-1).mean(-1)],1)""")
s=s.replace("return loss,acc,logits,b,start,gold,aux.get('ratio')","return loss,acc,logits,b,start,gold,aux.get('ratio'),aux.get('sparse')").replace("    details=[]","    details=[];sparse=[]").replace("gold,ratio=tile(sub,check=True)","gold,ratio,sp=tile(sub,check=True)\n            sparse.append(sp)")
s=s.replace("    log('val',step","    stats['doc_access_acc'],stats['top16_mass']=torch.cat(sparse).mean(0).tolist()\n    log('val',step")
s=s[:s.index('def training(')]
Path('joint.py').write_text(s+Path('engine.txt').read_text())
