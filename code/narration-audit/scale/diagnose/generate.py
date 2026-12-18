s=open('../train.py').read()
s=s[:s.index('def validate():')].replace("assert rows[0][-1]=='val' and rows[-1][-1]=='train'","""assert len(rows)==183
tags=json.load(open('tags.json'))
clips=list(dict.fromkeys(r[0] for r in rows))
rank={c:i for i,c in enumerate(clips)}""").replace("  p='chunks/'+c+'.'","""  while not Path('ready').exists() or int(Path('ready').read_text())<=rank[c]:time.sleep(1)
  p='chunks/'+c+'.'""").replace("opt=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.95),weight_decay=.01,fused=True)","mem.eval().requires_grad_(False)")
s=s[:s.index('steps=sum')] + s[s.index('@torch.no_grad()\ndef features'):]
s=s.replace('def score(x,y):','def project(x):').replace(' return mem.score_slots(y,keys)', ' return keys.reshape(len(x),S,-1)\ndef scores(k,y):\n return mem.score_slots(y,k.flatten(0,1))').replace('4,len(x),S','4,len(k),S')
open('probe.py','w').write(s)
