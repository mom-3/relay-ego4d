import json,re,statistics as st
q=json.load(open('qa.json'))
v={r['index']:r for r in q['val']}
def copy(r):
 return re.search(r'(?<!\w)'+re.escape(r['reader_answer'].strip())+r'(?!\w)',r['reader_think'],flags=re.I) is not None
ds=[json.loads(l) for l in open('1/tmp-audit') if l.startswith('{"index"')]
for step in sorted(set(r['step'] for r in ds)):
 for flag in (True,False):
    a=[r for r in ds if r['step']==step and copy(v[r['index']])==flag]
    print(step,flag,len(a),sum(r['answer_sum'] for r in a)/sum(r['answer_tokens'] for r in a),st.mean(r['prompt_R1'] for r in a))
a=[r for r in ds if r['step']==300 and len(v[r['index']]['gold_chunk_ids'])>1]
print('multi',len(a),st.mean(r['prompt_R5'] for r in a),st.mean(r['prompt_all5'] for r in a))
print('ratio distinct:',len(set(r['delta_ratio'] for r in ds if r['step']==300)))
print('wt',*[st.mean(sum((len(r['y'])-r['y'].index(151668)-3 if f else r['y'].index(151668)) for r in b)/sum(len(r['y']) for r in b) for b in q['steps']) for f in [True,False]])
