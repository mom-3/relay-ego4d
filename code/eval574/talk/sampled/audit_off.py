import json,re,collections,statistics as st,tarfile,hashlib,sys
from pathlib import Path as P
groups=collections.defaultdict(dict)
for f in ['mem/judged','main/early-rl','main/early-sft','context/early-context']:
 for r in map(json.loads,open(f+'.jsonl')):
  if r['split']!='original':groups[r['method']][r['id']]=r
o=groups['off']
assert len(o)==510
def cat(q):
 q=re.split(r'[;?]|,\s+(?=(?:did|was|were|is|are|does|do|can|has|have|had)\b)',q.lower().strip('? .'))[-1].strip()
 return 'binary' if re.match('^(?:did|was|were|is|are|does|do|can|has|have|had|could|would|will)\\b',q) else 'color' if re.search('what colo[u]?r|which colo[u]?r',q) else 'other'
def breakdown(g):
 for c in sorted(set(g(x) for x in o.values())):
  ids=[i for i,x in o.items() if g(x)==c]
  print(c,len(ids),*[sum(groups[m][k]['score'] for k in ids) for m in ['off','shuffled','rl','sft','context']],sum(o[k]['em'] for k in ids))
if __name__=='__main__':
 breakdown(lambda x:cat(x['question']));breakdown(lambda x:x['split'])
 print('build',set(x['build_ms'] for x in o.values()),'both',sum(x['em'] for x in o.values()))
 for i,x in o.items():
  if x['score'] and not x['em']:print(i,x['question'],'|',x['reference'],'|',x['answer'][:175])
