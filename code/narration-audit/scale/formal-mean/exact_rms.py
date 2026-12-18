from ctypes import CDLL,c_void_p,c_int,c_float
from pathlib import Path
import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm as Norm
orig=Norm.forward
lib=CDLL(str(Path(__file__).resolve().with_name('norm.so')))
lib.apply.argtypes=[c_void_p]*3+[c_int,c_int,c_float,c_void_p]
lib.apply.restype=c_int
def compute(x,w,eps):
    d=x.shape[-1]
    assert x.dtype==w.dtype==torch.bfloat16 and x.is_contiguous() and w.is_contiguous() and w.numel()==d
    assert x.is_cuda and x.device==w.device and not torch.is_grad_enabled()
    assert x.data_ptr()%8==w.data_ptr()%8==0 and d in (128,2048)
    out=torch.empty_like(x)
    rc=lib.apply(x.data_ptr(),w.data_ptr(),out.data_ptr(),x.numel()//d,d,eps,torch.cuda.current_stream().cuda_stream)
    assert rc==0,rc
    return out
def setdims(ds):
    def forward(self,hidden_states):
        if hidden_states.shape[-1] in ds:return compute(hidden_states,self.weight,self.variance_epsilon)
        return orig(self,hidden_states)
    Norm.forward=forward if ds else orig
