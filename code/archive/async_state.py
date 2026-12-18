"""One immutable CPU snapshot at a time; publish only after fsync."""
import os,time,torch
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from torch.utils._pytree import tree_map_only
pool=ThreadPoolExecutor(1,thread_name_prefix='checkpoint')
pending=None

def publish(path,state):
    t=time.monotonic()
    tmp=path+'.tmp'
    torch.save(state,tmp)
    with open(tmp,'rb') as f:os.fsync(f.fileno())
    os.replace(tmp,path)
    parent=os.open(str(Path(path).parent),os.O_DIRECTORY)
    try:os.fsync(parent)
    finally:os.close(parent)
    print('published',path,state.get('step'),time.monotonic()-t,flush=True)

def drain():
    global pending
    if pending is not None:
        pending.result()
        pending=None

@torch.no_grad()
def save(path,**state):
    global pending
    start=time.monotonic()
    drain()
    ready=time.monotonic()
    def clone(x):
        return x.detach().to('cpu',copy=True,non_blocking=x.is_cuda)
    frozen=tree_map_only(torch.Tensor,clone,state)
    if torch.cuda.is_initialized():torch.cuda.synchronize()
    # No worker ever reads the live params, gradients or mutable optimizer state.
    pending=pool.submit(publish,path,frozen)
    print('snapshot',path,state.get('step'),'wait',ready-start,'copy',time.monotonic()-ready,flush=True)
