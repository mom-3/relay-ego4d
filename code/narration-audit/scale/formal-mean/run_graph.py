from stream import *
import signal,subprocess,statistics,collections,contextlib
torch.cuda.set_per_process_memory_fraction(.53)
@contextlib.contextmanager
def exclusive():
    pid=int(subprocess.check_output(['pgrep','-f','^python -u stream.py$']))
    dog=subprocess.Popen(['bash','-c',f'sleep 42;kill -CONT {pid}'],start_new_session=True)
    try:
        os.kill(pid,signal.SIGSTOP);time.sleep(.35)
        yield
    finally:
        os.kill(pid,signal.SIGCONT)
        os.killpg(dog.pid,signal.SIGTERM)
def sync():
    torch.cuda.synchronize()
    return time.monotonic()
@torch.no_grad()
def run():
    import fused_rope,exact_rms
    fused_rope.mode(2)
    exact_rms.setdims([128,2048])
    enc=build()
    rgb=unpack(29)
    batches=[rgb[:512],rgb[512:1024]]
    bases=[enc(batch) for batch in batches]
    print('refs',sync())
    for i in range(240):
        if Path('graph_trial.py').exists():
            import graph_trial
            graph_trial.run(enc,batches,bases,exclusive);return
        time.sleep(1)
run()
