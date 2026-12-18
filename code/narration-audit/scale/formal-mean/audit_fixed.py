from stream import *
import os,collections
os.environ['C_INCLUDE_PATH']=os.path.abspath('headers/usr/include/python3.12')+':'+os.path.abspath('headers/usr/include')
import exact_rms,fused_rope,silu,cg
torch.cuda.set_per_process_memory_fraction(.39)
@torch.no_grad()
def audit():
    fused_rope.mode(2)
    exact_rms.setdims([128,2048])
    enc=build()
    silu.activate(True)
    f=cg.pair(enc,True)
    d=cg.clos(f)
    w=d['w']['writer'].visual
    r=d['r']['reader'].model.visual
    ws,rs=w.state_dict(),r.state_dict()
    assert ws.keys()==rs.keys()
    neq=[k for k in ws if not torch.equal(ws[k],rs[k])]
    print('different vision tensors',len(neq),len(ws),neq[:3])
    rgb=unpack(29)[:512].cuda()
    f(rgb)
    torch.cuda.synchronize()
    from torch.profiler import profile,ProfilerActivity as A
    with profile(activities=[A.CPU,A.CUDA],record_shapes=True) as prof:
        f(rgb)
        torch.cuda.synchronize()
    ops=collections.Counter();kern=collections.Counter();shapes=collections.Counter()
    for e in prof.events():
        if e.device_type==torch.autograd.DeviceType.CUDA:
            kern[e.name]+=e.self_device_time_total/1000
        if e.name.startswith('aten::'):
            ops[e.name]+=e.self_device_time_total/1000
            if e.name in ('aten::mm','aten::addmm','aten::_flash_attention_forward'):
                shapes[e.name+' '+str(e.input_shapes)[:110]]+=e.self_device_time_total/1000
    for name,x in [('ops',ops),('kern',kern),('shapes',shapes)]:
        print(name,sum(x.values()),x.most_common(5))
        json.dump(x.most_common(),open('current_'+name+'.json','w'))
audit()
