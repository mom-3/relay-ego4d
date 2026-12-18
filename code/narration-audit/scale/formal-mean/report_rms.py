import json,zipfile,statistics as st
from pathlib import Path
d=json.load(open('results/perf.json'))
a,b,c,x=d['original'],d['cached'],d['rope'],d['rms']
metrics=[json.loads(l) for l in Path('results/live.jsonl').read_text().splitlines()]
start=float(next(l.split()[1] for l in Path('results/verify.log').read_text().splitlines() if l.startswith('post_start')))
obs=[]
for line in open('results/dmon_post.log'):
    f=line.split()
    if start+1<=int(f[0])<metrics[-1]['at']:
        obs.append([float(k) for k in f[3:8]])
print('post',len(obs),[round(st.mean(s)*100,2) for s in zip(*obs)])
report="""# Ego4D · H200 CUDA RMSNorm

|配置|观测区间（左开右闭）|处理 chunks|训练吞吐 chunks/s|
|---|---:|---:|---:|
"""
for name,r in zip(['原始 BF16','固定位置缓存，Reader batch 512','再加 Triton RoPE','再加 CUDA RMSNorm'],[a,b,c,x]):
 report+=f"|{name}|{r['start']}–{r['end']}|{r['chunks']:.0f}|{r['chunks_s']:.2f}|\n"
report+=f"""
新配置对比上一版吞吐提高 {x['chunks_s']/c['chunks_s']-1:.1%}，对比最初版本提高 {x['chunks_s']/a['chunks_s']-1:.1%}。统计包含解码等待、特征编码、前向、反向和更新，不含验证、保存和性能测试的暂停时间。实际训练的统计区间使用不同的样本，短区间会受分组边界影响。

## 计时与正确性

单卡独占计时，每次处理 64 个 chunk。两批真实样本按基线、新版、新版、基线交替测量，每种配置共四次。原版中位数 1.698 秒，新版 1.430 秒，编码吞吐提高约 18.7%。首个基线计时含切换开销，见 scan.log。torch.profiler 在优化前记录到总计约 1,676 毫秒的 CUDA kernel 时间。GEMM 相关 mm 和 addmm 占约 870 毫秒，FlashAttention 约 178 毫秒。不要把 profiler 自身的 Command Buffer Full 时间加进 kernel 总时长。

仅替换冻结 Qwen3-VL 文本模型的 RMSNorm。每个 warp 对一行做 FP32 平方和、均值和 rsqrt，再按原路径舍入到 BF16 后乘权重。按维度 128 与 2048 分别匹配当前 PyTorch CUDA 的累加顺序。该实现面向 H200 和当前 PyTorch 版本，使用前需要重新验证设备、输入布局与归约顺序。没有反向传播实现。build_norm.sh 仅在当前 CUDA 环境编译 norm.so。

随机输入两种维度分别测试 16,777,216 个元素，差异计数均为 0。两批实际视频的 Q、K 与空间输出逐元素相等。第 40,960、43,008 步各复算 12,288 条验证查询，rec、access、R@1、R@5 和 mass 差异均为 0。所有记录验证指标的最大绝对差异为 2.24e-8。自动交接时仍检查了旧步号，保护检查中止了切换。随后核实第 43,008 步 checkpoint 并从该步直接恢复。未修改目标、数据顺序、学习率或训练参数。
"""
Path('/mnt/data/ego4d-rms.md').write_text(report)
with zipfile.ZipFile('/mnt/data/ego4d-rms.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in ['norm.cu','exact_rms.py','build_norm.sh','stream.py','stream_rope.py','fixed.py','fused_rope.py','trial.py','scan.py','perf_rms.py','results/baseperf_ops.json','results/baseperf_kernels.json','results/scan.log','results/live.jsonl','results/perf.json','results/dmon_post.log','results/verify.log']:z.write(f)
 z.writestr('README.md',report)
