"""Hide ext4 replace writeback. Only rotate the old, already fsynced name.
No changes to trainer, serialization or precision. sync_save.py retains durable.pt.
"""
import fcntl,os,time,json
from pathlib import Path
def emit(*args):print(time.time(),*args,flush=True)
old=Path('resume.pt')
new=Path('resume.pt.tmp')
stable=Path('durable.pt')
spare=Path('previous.pt')
def poll():
    # Crash during serialization: restore the published alias from the last durable checkpoint.
    if not old.exists() and stable.is_file() and not new.exists():
        try:os.link(stable,old);emit('restored durable alias')
        except FileExistsError:pass
    if old.exists() and stable.exists() and old.samefile(stable):
        if spare.exists():
            # In case of partial or interrupted writes, keep any independent previous generation.
            if not spare.samefile(stable) and old.stat().st_size==spare.stat().st_size:
                emit('new durable',old.stat().st_ino)
                spare.unlink()
            elif spare.samefile(stable):spare.unlink()
        if new.exists() and not spare.exists() and new.stat().st_size<2**32:
            # early only, while the new file is many GB away from being complete
            step=json.loads(Path('metrics.jsonl').read_text().splitlines()[-1])['step']
            if old.stat().st_size>40_000_000_000 and old.samefile(stable) and new.exists() and new.stat().st_size<2**32:
                old.rename(spare)
                if not spare.samefile(stable):
                    if not old.exists():os.link(spare,old)
                    raise RuntimeError('checkpoint changed generation')
                emit('rotated',step,stable.stat().st_ino)
if __name__=='__main__':
    lock=open('rotate.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    emit('ready')
    while not Path('final.pt').exists():
        try:poll()
        except FileNotFoundError:pass
        time.sleep(.25)
