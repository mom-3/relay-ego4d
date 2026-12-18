from pathlib import Path
import numpy as np,collections,csv,json,re,datetime
out=Path('results');out.mkdir(exist_ok=True)
qa=json.loads(Path('qa.json').read_text())
v={r['index']:r for r in qa['val']}
parents=sorted({r['video_uid'] for r in v.values()})
pid=np.array([parents.index(r['video_uid']) for r in v.values()])
n=len(parents)
assert n==45
rng=np.random.default_rng(372112)
picks=rng.integers(n,size=(10000,n))
def save(name,rows):
    with (out/name).open('w') as f:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def records(a,stem):
    return [json.loads(l) for l in Path(str(a),stem+'.jsonl').read_text().splitlines()]
def norm(s):
    words=re.sub('[^a-z0-9]+',' ',s.lower()).split()
    return [x for x in words if x not in ['a','an','the']]
def score(d,r):
    pred=norm(d['text'].split('</think>')[-1]) if '</think>' in d['text'] else []
    ref=norm(r)
    n=sum((collections.Counter(pred)&collections.Counter(ref)).values())
    return float(pred==ref and bool(ref)), 2*n/max(len(pred)+len(ref),1)
def per_parent(arr):
    return np.bincount(pid,weights=arr,minlength=n)
def effect(tag,step,left,right,den=None):
    if den is None:den=np.ones(len(v))
    den=per_parent(den)
    a,b=per_parent(left),per_parent(right)
    d=(b-a)[picks].sum(1)/den[picks].sum(1)
    l,h=np.quantile(d,[.025,.975])
    return dict(metric=tag,step=step,base=a.sum()/den.sum(),other=b.sum()/den.sum(),delta=(b-a).sum()/den.sum(),lo=l,hi=h)
vals=[];tr=[];pair=[];perf=[];gen=[];answers={};detail={};summary=[]
for a in [0,1]:
    metrics=records(a,'metrics')
    who=metrics[0]['arm']
    val=[r for r in metrics if r['split']=='val']
    train=[r for r in metrics if r['split']=='train']
    assert len(train)==20 and len(val)==11 and metrics[-1]['split']=='complete'
    vals.extend(val);tr.extend(train)
    data=records(a,'details')
    for row in val:
        step=row['step']
        det={r['index']:r for r in data if r['step']==step}
        assert set(det)==set(v)
        vec={k:np.array([det[i][k] for i in v]) for k in next(iter(det.values())) if k!='parent'}
        for k in ['ce','access','R1','mass']:
            np.testing.assert_allclose(vec[k+'_sum'].sum()/vec['tokens'].sum(),row[k])
        for k in ['prompt_R1','prompt_R5','prompt_access','prompt_mass']:np.testing.assert_allclose(vec[k].mean(),row[k])
        detail[a,step]=vec
    cache=[l.split() for l in Path(str(a),'cache.log').read_text().splitlines() if l.startswith('cache ')]
    assert len(cache)==(qa['sizes'][a]+511)//512
    e=float(cache[-1][-1]);s=e-float(cache[-1][-3])
    gpu=[]
    for line in Path(str(a),'gpu.csv').read_text().splitlines()[1:]:
        stamp,*r=line.split(', ')
        t=datetime.datetime.strptime(stamp,'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc).timestamp()
        if s<t<metrics[-1]['time']:
            gpu.append([float(x.split()[0]) for x in r])
    gpu=np.array(gpu)
    dur=sum(r['seconds'] for r in train)
    perf.append(dict(arm=who,cache_chunks=qa['sizes'][a],cache_wall_s=e-s,cache_wait_s=sum(float(l[-4]) for l in cache),cache_chunks_s=qa['sizes'][a]/(e-s),train_wall_s=dur,qa_s=16000/dur,target_tokens_s=sum(len(r['y']) for b in qa['steps'] for r in b)/dur,train_peak_GB=max(r['peak_GB'] for r in train),gpu_peak_GiB=gpu[:,2].max()/1024,util=gpu[:,0].mean(),watts=gpu[:,3].mean(),clip_rate=np.mean([r['clipped'] for r in train]),train_last_block_qa_s=train[-1]['qa_s']))
    data=records(a,'generated')
    for mode in ['on','off']:
        pred={r['index']:r for r in data if r['mode']==mode}
        assert set(pred)==set(v)
        vals2={}
        for gold in ('answer','reader_answer'):
            scores=np.array([score(pred[i],v[i][gold]) for i in v])
            vals2[gold+'_em'],vals2[gold+'_f1']=scores.T
        vals2['ended']=np.array([int(pred[i]['ended']) for i in v])
        vals2['parsed']=np.array([int('</think>' in pred[i]['text']) for i in v])
        gen.append(dict(arm=who,mode=mode,**{k:x.mean() for k,x in vals2.items()}))
        answers[a,mode]=vals2
    for key in ['answer_em','answer_f1','reader_answer_f1']:
        pair.append(effect(who+'_on_minus_off_'+key,500,answers[a,'off'][key],answers[a,'on'][key]))
    x=detail[a,500]
    pair.append(effect(who+'_ce_on_minus_off',500,x['off_ce_sum'],x['ce_sum'],x['tokens']))
for step in range(0,501,50):
    a,b=detail[0,step],detail[1,step]
    np.testing.assert_array_equal(a['tokens'],b['tokens'])
    for k in ['prompt_access','prompt_R1','prompt_R5','prompt_mass']:
        pair.append(effect(k,step,a[k],b[k]))
    for k in ['ce','access','R1']:
        pair.append(effect(k,step,a[k+'_sum'],b[k+'_sum'],a['tokens']))
for k in ['answer_em','answer_f1','reader_answer_f1']:
    pair.append(effect(k,500,answers[0,'on'][k],answers[1,'on'][k]))
    pair.append(effect(k+'_off',500,answers[0,'off'][k],answers[1,'off'][k]))
for k in ['prompt_R1','prompt_R5']:
    curves=[np.stack([detail[a,step][k] for step in range(0,501,50)]) for a in [0,1]]
    pair.append(effect('area_mean_'+k,500,*(np.trapezoid(c,axis=0)/10 for c in curves)))
save('validation.csv',vals);save('training.csv',tr);save('paired.csv',pair);save('profile.csv',perf);save('generation.csv',gen)
for row in gen+perf+[r for r in pair if r['step']==500]:print(row['metric'] if 'metric' in row else row.get('arm'),*[round(x,5) if isinstance(x,float) else x for x in list(row.values())[1:]])
