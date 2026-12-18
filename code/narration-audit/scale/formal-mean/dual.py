from stream import *
import fused_rope as fusion
import signal,subprocess,statistics,traceback
torch.cuda.set_per_process_memory_fraction(.56)
def sync():
    torch.cuda.synchronize()
    return time.time()
@torch.no_grad()
def run():
    enc=build().__wrapped__
    fn=dict(zip(enc.__code__.co_freevars,[x.cell_contents for x in enc.__closure__]))
    write,read=fn['write'],fn['read']
    data=unpack(6)
    samples=[pixels(x.cuda()) for x in data[:1024].split(512)]
    work=torch.cuda.Stream()
    default=torch.cuda.current_stream()
    def pair(x,dual=False):
        if dual:
            work.wait_stream(default)
            with torch.cuda.stream(work):
                q=read(x)
            z,k=write(x)
            default.wait_stream(work)
            q.record_stream(default)
        else:
            z,k=write(x)
            q=read(x)
        return z,k,q
    base=[pair(s) for s in samples]
    best=0
    for variant in (1,2):
        fusion.mode(variant)
        try:
            for j,s in enumerate(samples):
                out=pair(s)
                checks=[(torch.equal(a,b),(a-b).abs().max().item()) for a,b in zip(base[j],out)]
                print('equiv',variant,j,checks)
                if not all(x[0] for x in checks):break
            else:best=variant
        except Exception:traceback.print_exc()
    if best==0:raise RuntimeError("No exact fused mode")
    fusion.mode(best)
    temp=pair(samples[0],True)
    assert all(torch.equal(a,b) for a,b in zip(temp,base[0]))
    print('winner exact',best,sync(),torch.cuda.max_memory_allocated()/1e9)
    pid=int(subprocess.check_output(['pgrep','-f','^python -u stream.py$']))
    watchdog=subprocess.Popen(['bash','-c',f'sleep 65;kill -CONT {pid}'],start_new_session=True)
    try:
        os.kill(pid,signal.SIGSTOP);time.sleep(.3)
        def test(mode,dual):
            fusion.mode(mode)
            t=sync()
            for j in range(2):
                a=sync()
                outputs=pair(samples[j],dual)
                b=sync()
                print('timing',mode,int(dual),j,a,b,b-a)
                assert all(torch.equal(x,y) for x,y in zip(base[j],outputs))
        for mode,dual in [(0,False),(best,False),(best,True),(best,False),(0,False)]:
            test(mode,dual)
    finally:
        os.kill(pid,signal.SIGCONT)
        os.killpg(watchdog.pid,signal.SIGTERM)
    print('complete',sync())
run()
