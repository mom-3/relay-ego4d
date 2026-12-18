from pathlib import Path
def src(name):return Path('../qa500',name).read_text()
Path('memory.py').write_text(src('memory.py').replace("ck['step']==1024","ck['step']==125504 and ck['queries']==5483176"))
s=src('sft.py').replace("name=['scratch','mean_qk'][arm]","name=['scratch','pretrained_125504'][arm]\nTOTAL,WARM,STABLE=1453,73,1308\ndef factor(step):\n    if step<=WARM:return step/WARM\n    if step<=STABLE:return 1.\n    return 0.1**((step-STABLE)/(TOTAL-STABLE))\nassert factor(73)==factor(1308)==1 and factor(TOTAL)==.1")
s=s.replace('==500','==TOTAL').replace('==16000','==46485').replace("    fac=step/25 if step<=25 else (1+math.cos(math.pi*(step-26)/475))*.5","    fac=factor(step)").replace('1,2,500','1,2,TOTAL')
s=s.replace("    os.replace(path+'.tmp',path)","""    os.replace(path+'.tmp',path)
    if step==STABLE:
        os.link(path,'predecay.tmp');os.replace('predecay.tmp','predecay.pt')
    print('saved',step,time.time())""")
s=s.replace("    for k in range(start,500,25):\n        block=data['steps'][k:k+25]","""    k=start
    while k<TOTAL:
        end=min(TOTAL,(k//25+1)*25,STABLE if k<STABLE else TOTAL)
        block=data['steps'][k:end]""").replace('qa_s=800/dt','qa_s=sum(map(len,block))/dt').replace('if step%50==0:evaluate','if step%100==0 or step==TOTAL:evaluate').replace("        if step%100==0:save(step,step==TOTAL)\n    log('complete',500)","""        if step%200==0 or step in (STABLE,TOTAL):save(step,step==TOTAL)
        k=step
    log('complete',TOTAL)""")
s=s.replace('for r in data[\'val\']+sum(data[\'steps\'],[]):',"""end_think=tokenizer.convert_tokens_to_ids('</think>')
for r in data['val']+[row for batch in data['steps'] for row in batch]:
    assert r['y'].count(end_think)==1
    r['ans_offset']=r['y'].index(end_think)+2
    assert r['ans_offset']<len(r['y'])-1""")
s=s.replace('            vectors.append(torch.cat([query,qa],1))',"""            off0=torch.tensor([r['ans_offset'] for r in sub],device='cuda')
            pos=torch.arange(len(ce),device='cuda')-start[b]
            ans=(pos>=off0[b]) & (torch.arange(len(ce),device='cuda') < torch.tensor([len(r['y'])-1 for r in sub],device='cuda')[b]+start[b])
            think=pos<off0[b]-2
            part=torch.zeros((len(sub),4),device='cuda').index_add_(0,b,torch.stack([ce*think,think,ce*ans,ans],1))
            all5=(hits[start].sum(-1)==gold.sum(-1)).float()[:,None]
            vectors.append(torch.cat([query,qa,part,all5],1))""")
s=s.replace("    with open('details.jsonl'","    fields+=['think_sum','think_tokens','answer_sum','answer_tokens','prompt_all5']\n    with open('details.jsonl'")
s=s.replace("    log('val',step", """    multi=np.array([len(set(r['gold_chunk_ids']))>1 for r in rows])
    stats.update(think_ce=mat[:,-5].sum()/mat[:,-4].sum(),answer_ce=mat[:,-3].sum()/mat[:,-2].sum(),prompt_all5=mat[:,-1].mean(),multi_all5=mat[multi,-1].mean())
    log('val',step""")
s=s.replace("    if step==0","    if step==0")
Path('sft.py').write_text(s)
