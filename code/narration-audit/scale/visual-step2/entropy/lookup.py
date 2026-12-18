from google.cloud import storage
from google.auth.compute_engine import Credentials
bucket=storage.Client(project="memorylayers",credentials=Credentials()).bucket('memory-layers-training')
run='abl10k_b098_ozero_floor0_seed43_v6e4_4B_L34L35_cos_approx_fused-2026-11-10-06-00-43'
if __name__=='__main__':
 for prefix in ['hard_neg_eval/'+run+'/step10000/',run+'/qwen3_mem_embed/10000/']:
    try:
        it=bucket.list_blobs(prefix=prefix,delimiter='/',max_results=30,timeout=15)
        for b in it: print(b.name[len(prefix):],b.size)
        print([p[len(prefix):] for p in it.prefixes][:8])
    except Exception as e: print(type(e).__name__)
