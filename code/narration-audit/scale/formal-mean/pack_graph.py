from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from perf_fixed import segment,p,t
import json
a,b,c=segment(43264,44288),segment(47360,48384),segment(32768,38400)
verify=[l for l in (p/'train.log').read_text().splitlines() if l.startswith(('VAL parity 45056','VAL parity 47104','resume 47104'))]
assert len(verify)==3
s=Path('graph_notes.md').read_text()+'\n|版本|区间（左开右闭）|chunks|秒|chunks/s|峰值 GB|\n|---|---|---:|---:|---:|---:|\n'
for name,d in zip(['原版 BF16','上一版 RMSNorm','固定索引、裁剪、融合和目标缓存'],[c,a,b]):
    s+=f"|{name}|{d['start']}–{d['end']}|{d['chunks']}|{d['sec']:.2f}|{d['chunks_s']:.2f}|{d['peak']:.2f}|\n"
s+=f"\n较上一版提高 {b['chunks_s']/a['chunks_s']-1:.1%}，较原版提高 {b['chunks_s']/c['chunks_s']-1:.1%}。编码与缓存占当前用时的 {b['encoding_fraction']:.1%}。\n\n切换校验记录如下，每个 checkpoint 各复算 12,288 条查询。\n\n"+'\n'.join('    '+l for l in verify)+'\n'
Path('/mnt/data/ego4d-graph.md').write_text(s)
print(s[-650:])
with ZipFile('/mnt/data/ego4d-graph.zip','w',ZIP_DEFLATED) as z:
    z.writestr('README.md',s)
    for f in 'stream.py static_full.py cached_model.py cg.py graph_trial.py gate_trial.py probe_mem.py silu.py silu.cu build_silu.sh perf_fixed.py fixed.py exact_rms.py norm.cu build_norm.sh fused_rope.py stream_rms.py full.py model.py'.split():z.write(f)
    for log in ['graph.log','gate2.log','probe_mem.log']:
        z.writestr('results/'+log,''.join(l for l in (p/log).read_text().splitlines(True) if l.startswith(('measure ','gate ','parity ','dynamo ','ms ','bf16 ','loss and grad ','capture ok ','try trim '))))
    z.writestr('results/live.jsonl',''.join(json.dumps({k:r[k] for k in ('split','step','queries','cache_seconds','train_seconds','peak_GB')})+'\n' for r in t if r['step']>=32768))
from measure_graph import rows
import statistics
vals=[statistics.mean(x) for x in zip(*rows)]
s+=f"\n## GPU 采样\n\n切换后 DCGM 约每 250 ms 采样，共 {len(rows)} 条。GR 引擎活跃 {vals[0]:.1%}，SM 活跃 {vals[1]:.1%}，SM 占用 {vals[2]:.1%}，Tensor 管线活跃 {vals[3]:.1%}，DRAM 活跃 {vals[4]:.1%}。这些时间比例无法直接换算成峰值 FLOPS 利用率。\n"
Path('/mnt/data/ego4d-graph.md').write_text(s)
with ZipFile('/mnt/data/ego4d-graph.zip','a',ZIP_DEFLATED) as z:
    z.write('measure_graph.py')
    z.write('results/dmon_fixed.log')
    z.writestr('dcgm.md',s.split('## GPU 采样')[-1])
