from pathlib import Path as P
def edit(s,b,a):
 assert s.count(b)==1,(b,s.count(b));return s.replace(b,a)
def convert(s,is_hour=False):
 s=s.replace('from objective import CAP,correct','from objective import correct').replace('from objective import correct,CAP','from objective import correct').replace('from objective import CAP\n','')
 s='from sampling import CAP,CONFIG,stream,draw\n'+s
 s=edit(s,' reset();start=now()',""" gen=stream(str(globals().get('uid','ego'))+'/'+str(row['id']))
 reset();start=now()""")
 for arg in ['m.reader.lm_head(h[:,-1]).float().log_softmax(-1)','reader.lm_head(out.last_hidden_state[:,-1]).float()','reader.lm_head(h[:,-1]).float()']:
  s=s.replace(arg+'.argmax(-1,keepdim=True)','draw('+arg+',gen)')
 s=edit(s,'finished=valid','finished=valid,decoding=CONFIG,draw_seed=gen.initial_seed()')
 assert 'argmax' not in s and 'draw(' in s
 return s
m=convert(P('../memory_eval.py').read_text())
m=edit(m,"arm='sft' if sys.argv[1]=='scratch' else 'rl'","arm={'scratch':'sft','mem':'rl'}.get(sys.argv[1],sys.argv[1])")
m=edit(m,"modes=['scratch'] if arm=='sft' else", "modes=[sys.argv[1]] if sys.argv[1]!='mem' else")
m=edit(m,"   if arm=='rl':","   if sys.argv[1]=='mem':")
m=edit(m,"if mode=='trace' else None","if mode=='trace' else None")
m=m.replace("eos=m.tok","eos=m.tok")
r=convert(P('../rag_eval.py').read_text())
r=edit(r,"arm='rag2';K=2","arm=sys.argv[1];K=2")
r=edit(r,"for mode in ['rag4','rag8','rag16']+", "for mode in ['context'] if arm=='context' else ['rag2','rag4','rag8','rag16']+")
r=edit(r,'  if previous!=loc:',"""  if arm=='context':
   if previous!=loc:previous=loc;rgb=frames(loc)
   save(dest,row,**request(row,rgb,None,0,0));continue
  if previous!=loc:""")
for name,s in [('mem_eval.py',m),('rag_eval.py',r)]:
 compile(s,name,'exec');P(name).write_text(s)
hour=P('../../longqa/full')
for name in ['evaluate_hour.py','report_full.py','pack.sh']:
 p=hour/name
 if not (hour/(name+'.greedy384')).exists():(hour/(name+'.greedy384')).write_bytes(p.read_bytes())
s=convert((hour/'evaluate_hour.py.greedy384').read_text(),True)
compile(s,'evaluate_hour.py','exec')
(hour/'evaluate_hour.py').write_text(s)
(hour/'sampling.py').write_bytes(P('sampling.py').read_bytes())
s=(hour/'report_full.py.greedy384').read_text().replace("and 0<rec['length']<=384","and 0<rec['length']<="+P('sampling.py').read_text().split('CAP=')[1].splitlines()[0])
s=s.replace("    gold=truth", "    assert rec['decoding']['do_sample'] is True and rec['decoding']['temperature']==0.6\n    gold=truth")
(hour/'report_full.py').write_text(s)
(hour/'pack.sh').write_text((hour/'pack.sh.greedy384').read_text().replace('tar cf bundle.tar questions.json','tar cf bundle.tar sampling.py questions.json'))
