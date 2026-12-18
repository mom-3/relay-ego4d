import os,signal,time,json,subprocess
from pathlib import Path
p=int(Path('verifypid').read_text())
def cmd(i):return Path(f'/proc/{i}/cmdline').read_bytes().replace(b'\0',b' ').strip()
assert cmd(p)==b'bash verify.sh'
child=int(subprocess.check_output(['pgrep','-P',str(p)]))
assert cmd(child)==b'env/bin/python -u client.py 999999 12'
ok=set(json.load(open('ids.json')))
assert all(x['id'] in ok or 'pilot' in x for x in map(json.loads,open('verdicts.jsonl')))
assert not Path('verified').exists()
os.kill(p,signal.SIGTERM)
time.sleep(.4)
assert not Path(f'/proc/{p}').exists() or not cmd(p)
os.kill(child,signal.SIGTERM)
time.sleep(.6)
assert not Path(f'/proc/{child}').exists() or not cmd(child)
lines=Path('verdicts.jsonl').read_bytes()
assert lines.endswith(b'\n')
a=[json.loads(x) for x in lines.splitlines()]
assert len(a)==len({x['id'] for x in a}) and all(x['id'] in ok or 'pilot' in x for x in a)
print('preserved',len(a))
