"""QwenLM/Qwen3-VL, Evaluation / Generation Hyperparameters / Thinking models."""
import torch,hashlib
CAP=1024
CONFIG=dict(do_sample=True,temperature=0.6,top_k=20,top_p=0.95,repetition_penalty=1.0,presence_penalty=0.0,seed=1234,max_new_tokens=CAP)
def stream(key,device='cuda'):
    # Identical streams for paired questions, stable across retries and workers.
    seed=int.from_bytes(hashlib.sha256(f"1234/{key}".encode()).digest()[:8],'little') & ((1<<63)-1)
    return torch.Generator(device=device).manual_seed(seed)
def nucleus(logits):
    values,ids=logits.float().topk(20,dim=-1,sorted=True)
    probs=(values/0.6).softmax(-1)
    keep=(probs.cumsum(-1)-probs)<0.95
    probs=probs.masked_fill(~keep,0)
    return ids,probs/probs.sum(-1,keepdim=True)
def draw(logits,generator):
    ids,p=nucleus(logits)
    # Exponential race samples the categorical distribution without a CPU sync.
    winner=(p/torch.empty_like(p).exponential_(generator=generator)).max(-1,keepdim=True).indices
    return ids.gather(-1,winner)
