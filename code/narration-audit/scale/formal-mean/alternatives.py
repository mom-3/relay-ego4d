from stream import *
import os,collections
os.environ['C_INCLUDE_PATH']=os.path.abspath('headers/usr/include/python3.12')+':'+os.path.abspath('headers/usr/include')
import exact_rms,fused_rope,silu,cg,lt_test,static_full as full
from getfa import get
torch.cuda.set_per_process_memory_fraction(.49)
@torch.no_grad()
def main():
    fused_rope.mode(2)
    exact_rms.setdims([128,2048])
    enc=build()
    silu.activate(True)
    f=cg.pair(enc,True)
    net=full.Model().cuda().eval()
    net.load_state_dict(torch.load('states/step051200.pt',map_location='cpu',weights_only=True)['model'])
    def assess(bank):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            kv=net.write(bank)
            out=[]
            for j in range(8):
                frame=torch.full_like(full.ii,j)
                _,r,a,s=net(bank,frame,kv)
                out.append(full.metrics(r,a,s,frame,net,False))
        return torch.stack(out).mean(0).tolist()
    rgb=unpack(0)[:1024].cuda().chunk(2)
    base=[f(x) for x in rgb]
    print('ref',[assess(y) for y in base])
    for _ in range(180):
        if Path('routes_lt.py').exists():break
        time.sleep(1)
    import routes_lt
    routes_lt.compare(f,rgb,base,assess,get().flash_attn_func)
main()
