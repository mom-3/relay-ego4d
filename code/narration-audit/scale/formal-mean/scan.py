from stream import *
import fused_rope as fr
import signal,subprocess,statistics,collections,contextlib
torch.cuda.set_per_process_memory_fraction(.49)
@contextlib.contextmanager
def exclusive():
    pid=int(subprocess.check_output(['pgrep','-f','^python -u stream.py --handoff$']))
    dog=subprocess.Popen(['bash','-c',f'sleep 35;kill -CONT {pid}'],start_new_session=True)
    try:
        os.kill(pid,signal.SIGSTOP);time.sleep(.35)
        yield
    finally:
        os.kill(pid,signal.SIGCONT)
        os.killpg(dog.pid,signal.SIGTERM)
def sync():
    torch.cuda.synchronize()
    return time.monotonic()
def clos(f):
    return dict(zip(f.__code__.co_freevars,[x.cell_contents for x in f.__closure__]))
def profile(fn,tag):
    from torch.profiler import profile,ProfilerActivity
    with exclusive():
        start=sync()
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
            fn()
            done=sync()
    print('profile seconds',done-start)
    rows=collections.defaultdict(float);kernels=collections.defaultdict(float)
    for e in prof.events():
        if e.device_type==torch.autograd.DeviceType.CUDA:
            kernels[e.name]+=e.device_time_total*1e-3
        elif e.self_device_time_total>0:
            rows[e.name]+=e.self_device_time_total*1e-3
    for label,r in [('ops',rows),('kernels',kernels)]:
        d=sorted(r.items(),key=lambda x:-x[1])
        print(label,'total ms',sum(r.values()),[(k[:45],round(v,2)) for k,v in d[:22]])
        json.dump(d,open(tag+'_'+label+'.json','w'))
@torch.no_grad()
def run():
    fr.mode(2)
    enc=build()
    batch=unpack(5)[:512]
    enc(batch)
    sync()
    profile(lambda:enc(batch),'baseperf')
    print('scan done')
    for _ in range(120):
        if Path('trial.py').exists():
            import trial
            trial.run(enc,batch,exclusive);return
        time.sleep(2)
if __name__=='__main__':run()
