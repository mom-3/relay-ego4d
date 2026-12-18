from pathlib import Path as P
s=P("score_sampled.py").read_text()
s=s.replace("job,phase=sys.argv[1:]","job,phase='main','results'").replace("ref={r['id']", """archive=root/'context/early-context.tar'
out=root/'context/early-context.jsonl'
ref={r['id']""").replace("expect={f'","methods=['context']\nexpect={f'").replace('  for path in sorted(expect):','  for path in sorted(expect):').replace('  batch=records[j:j+16]',"  print(j,len(records),flush=True)\n  batch=records[j:j+16]")
exec(compile(s,'early_context','exec'))
