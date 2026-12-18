from pathlib import Path as P
s=P("score_sampled.py").read_text()
s=s.replace("job,phase=sys.argv[1:]","job,phase='main','results'").replace("ref={r['id']", """archive=root/'main/early-sft.tar'
out=root/'main/early-sft.jsonl'
ref={r['id']""").replace("expect={f'","methods=['sft']\nexpect={f'").replace('  for path in sorted(expect):','  for path in sorted(expect):').replace('  batch=records[j:j+16]',"  print(j,len(records),flush=True)\n  batch=records[j:j+16]")
exec(compile(s,'early_sft','exec'))
