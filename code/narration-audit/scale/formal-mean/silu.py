from ctypes import CDLL,c_void_p,c_int
from pathlib import Path
import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextMLP as MLP
original=MLP.forward
lib=CDLL(str(Path(__file__).resolve().with_name('silu_kernel.so')))
lib.swiglu.argtypes=[c_void_p]*3+[c_int,c_void_p]
lib.swiglu.restype=c_int
def multiply(x,y):
    assert x.shape==y.shape and x.is_contiguous() and y.is_contiguous()
    assert x.dtype==y.dtype==torch.bfloat16 and x.device==y.device and x.is_cuda and not torch.is_grad_enabled()
    assert x.numel()%8==0 and x.data_ptr()%16==y.data_ptr()%16==0 and x.numel()<2**31
    out=torch.empty_like(x)
    rc=lib.swiglu(x.data_ptr(),y.data_ptr(),out.data_ptr(),x.numel()//8,torch.cuda.current_stream().cuda_stream)
    if rc: raise RuntimeError(rc)
    return out
def forward(self,x):
    return self.down_proj(multiply(self.gate_proj(x),self.up_proj(x)))
def activate(flag):
    MLP.forward=forward if flag else original
