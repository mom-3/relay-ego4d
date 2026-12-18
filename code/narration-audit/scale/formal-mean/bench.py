from stream_orig import *
import fixed,signal,subprocess,statistics
# Bench copies never write training state. Bound GPU allocator independently.
torch.cuda.set_per_process_memory_fraction(.51)
def sync():
    torch.cuda.synchronize()
    return time.monotonic()
@torch.no_grad()
def run():
    enc=build().__wrapped__
    fn=dict(zip(enc.__code__.co_freevars,[x.cell_contents for x in enc.__closure__]))
    write,read=fn['write'],fn['read']
    def closure(f):return dict(zip(f.__code__.co_freevars,[x.cell_contents for x in f.__closure__]))
    wf,rf=closure(write),closure(read)
    w,r=wf['w'],rf['r']
    writer,reader=wf['writer'],rf['reader'].model
    vw,vr=writer.visual.forward,reader.visual.forward
    sample=unpack(4)[:1024]
    pix=pixels(sample.cuda())
    p=pix[:512*448]
    rraw={k:t for k,t in r.items() if k!='pixel_values'}
    def q(x,mb):
        return torch.cat([read(y) for y in x.split(mb*448)])
    def ref(x):return (*write(x),q(x,128))
    base=ref(p)
    print('base ready',sync(),[(k,tuple(t.shape)) for k,t in rraw.items()])
    def change(mb):
        r.clear()
        for k,t in rraw.items():r[k]=t.repeat(mb//128,1)
        reader.visual.forward=vr
        fixed.prepare(reader,r)
    fixed.prepare(writer,w)
    for m in [128,256,512]:
        change(m)
        outs=(*write(p),q(p,m))
        print('compare',m,[(torch.equal(a,b),(a-b).abs().max().item()) for a,b in zip(base,outs)],torch.cuda.max_memory_allocated()/1e9)
    def raw():
        r.clear();r.update(rraw);w.pop('position_ids',None)
        writer.visual.forward=vw;reader.visual.forward=vr
    raw()
    pid=int(subprocess.check_output(['pgrep','-f','^python -u stream.py$']))
    # Independent fail-safe for a short exclusive measurement on this single GPU.
    watchdog=subprocess.Popen(['bash','-c',f'sleep 46;kill -CONT {pid}'],start_new_session=True)
    try:
        os.kill(pid,signal.SIGSTOP)
        time.sleep(.35)
        def test(label,mb,n=2):
            if mb:
                fixed.prepare(writer,w);change(mb)
            else:raw()
            records=[]
            for _ in range(n):
                t=sync()
                z=write(p)
                mid=sync()
                h=q(p,mb or 128)
                stop=sync()
                records.append([mid-t,stop-mid,stop-t])
            print('timing',label,np.round(records,4).tolist(),sync())
        test('baseline',0)
        for m in [128,256,512]:test(m,m)
        test('baseline',0)
    finally:
        os.kill(pid,signal.SIGCONT)
        os.killpg(watchdog.pid,signal.SIGTERM)
    print('finished',sync())
run()
