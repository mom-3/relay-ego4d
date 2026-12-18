from audit_off import *
from tokenizers import Tokenizer
t=Tokenizer.from_file(str(P.home()/'relay-talk-design/access/tokenizer.json'))
a=P('../../../archive')
d=json.load(open(a/'plan.json'));rl=json.load(open(a/'rlpool.json'))['train']
qs=collections.defaultdict(list)
def text(x):return t.decode(x['p'][3:x['p'].index(151645)]).strip()
def norm(v):return ' '.join(re.findall(r'[a-z0-9]+',v.lower()))
def words(v):return set(norm(v).split())
train=[r for s in d['steps'] for r in s]
def chunks(rows):return {h for x in rows for h in range(x['loc'][0],sum(x['loc']))}
for typ,rs in [('SFT',train),('RL',rl)]:
 print(typ,len(rs),'overlap bank chunks',len(chunks(o.values())&chunks(rs)),flush=True)
 exact=collections.defaultdict(list)
 for x in rs:
  q=text(x);y=x.get('answer') if 'answer'in x else t.decode(x['y'][x['y'].index(151668)+1:]).strip()
  exact[norm(q)].append(y)
  qs[q].append(y)
 dup=[x for x in o.values() if norm(x['question']) in exact]
 print('dups',len(dup),sum(x['score'] for x in dup),flush=True)
 for x in dup[:10]:print(x['question'],x['reference'],x['answer'],exact[norm(x['question'])][:3])
assert all(text(x)==o[x['id']]['question'] for x in json.load(open('../../eval.json'))['rows'] if x['id'] in o)
keys=list(qs);sets=[words(x) for x in keys];idx=collections.defaultdict(list)
for j,w in enumerate(sets):
 for token in w:idx[token].append(j)
res={}
for i,x in o.items():
 w=words(x['question']);nw=len(w);c=collections.Counter(j for k in w if len(idx[k])<4500 for j in idx[k])
 if not c:continue
 s,j=max((len(w&sets[j])/len(w|sets[j]),j) for j in c)
 res[i]=[s,keys[j],qs[keys[j]][0]]
for score in [0.8,0.65]:
 hits=[i for i in res if res[i][0]>=score]
 print('lexical',score,len(hits),sum(o[i]['score'] for i in hits))
for i in sorted(res,key=lambda i:-res[i][0]):
 if o[i]['score'] and (res[i][0]>=.74 or re.search('kitchen.*tile|tile.*kitchen|palm trees|dewalt',o[i]['question']+' '+o[i]['answer'],re.I)):print(i,round(res[i][0],2),o[i]['question'],o[i]['answer'],'||',res[i][1:])
json.dump(res,open('audit_sim.json','w'))
