import json
def results(f):
 rows=[json.loads(l) for l in open(f+'/verdicts.jsonl')][24:]
 assert len(rows)==96
 return {r['id']:tuple(r[k] for k in ['grounded','specific','accurate']) for r in rows}
c,g,h=map(results,['cpuplace','gpuplace','repeat'])
assert c.keys()==g.keys()==h.keys()
for n,r in [('cpu',c),('gpu',h)]:
 print(n,'matching flags',sum(r[i]==g[i] for i in g),'matching pass/fail',sum(all(r[i])==all(g[i]) for i in g))
