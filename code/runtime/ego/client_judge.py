import socket,time,json
def request(req):
    for i in range(12):
        try:
            with socket.socket(socket.AF_UNIX) as s:
                s.settimeout(210)
                s.connect('/home/bench/.relay_judge/broker.sock')
                s.sendall(json.dumps(req,ensure_ascii=False).encode()+b'\n')
                with s.makefile('rb') as f:r=json.loads(f.readline(16384))
            if 'error' in r:
                if i>=2:raise RuntimeError('unresolved verdict')
            elif len(r['scores'])==len(req['answers']) and all(x in (0,1) for x in r['scores']):return r
        except (OSError,ValueError):pass
        print('judge retry',i,flush=True)
        time.sleep(5)
    raise RuntimeError('judge unavailable')
def judge(row,tok,eos,answers,em,greedy):
    q=tok.decode(row['p'][3:row['p'].index(eos)],skip_special_tokens=False).strip()
    req=dict(split='dev' if greedy else 'train',id=row['id'],q=q,answers=answers)
    res=request(req)
    with open('judgments.jsonl','a') as f:print(json.dumps(dict(**req,**res,em=em)),file=f)
    return res['scores']
