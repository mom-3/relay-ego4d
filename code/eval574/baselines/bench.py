import time,torch,json,os
from pathlib import Path
def now():
 torch.cuda.synchronize()
 return time.perf_counter()
def reset():
 torch.cuda.synchronize()
 torch.cuda.reset_peak_memory_stats()
def peak():return torch.cuda.max_memory_allocated()/1e9
def metrics(build,build_peak,start,first,end,length,prompt):
 assert end>=first>start and length>0
 return dict(build_ms=1000*build,ttft_ms=(first-start)*1000,decode_ms=(end-first)*1000,e2e_ms=(end-start)*1000,
             cold_ttft_est_ms=(build+first-start)*1000,cold_e2e_est_ms=(build+end-start)*1000,
             decode_tps=(length-1)/(end-first) if length>1 else 0,peak_GB=peak(),cold_peak_GB=max(build_peak,peak()),
             prompt_tokens=prompt,length=length)
def save(dest,row,**fields):
 rec=dict(id=row['id'],loc=row['loc'],split=row['split'],question=row['question'],reference=row['reference'],**fields)
 path=dest/(str(row['id'])+'.json')
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rec,allow_nan=False));tmp.replace(path)
 print(dest,row['id'],rec['length'],round(rec['ttft_ms']),round(rec['e2e_ms']),flush=True)
