import json,zipfile
from pathlib import Path
d=json.load(open('results/perf.json'))
a,b,c=d['original'],d['cached'],d['fused']
report=f"""# Ego4D · H200 编码优化
## 实测训练吞吐

|配置|观测区间（左开右闭）|处理 chunks|chunks/s|
|---|---:|---:|---:|
"""
for name,r in zip(['原始 BF16','固定位置缓存，Reader batch 512','再加 Triton RoPE，单 stream'],[a,b,c]):
 report+=f"|{name}|{r['start']}–{r['end']}|{r['chunks']:.0f}|{r['chunks_s']:.2f}|\n"
report+=f"""
各区间按实际 chunk 数除以编码与训练耗时之和，排除了专门跑基准、切换和验证的时间。三个区间使用不同训练样本。新配置相对原始配置提高 {c['chunks_s']/a['chunks_s']-1:.1%}，相对缓存配置提高 {c['chunks_s']/b['chunks_s']-1:.1%}。短区间受分组边界影响。

## 独占 GPU 的小批量对照

固定 64 个 chunk 的输入形状。以下是编码时间中位数，包含 Writer 和 Reader，排除 JPEG 解码、H2D 和训练。临时暂停正式训练计时，随后恢复。第一次尝试缺少 Python 开发头文件，双 stream 基线仍完成，第二次补齐头文件后完成融合对照。未调高功耗或时钟。

|固定位置缓存基础上|单 stream|双 stream|
|---|---:|---:|
|原 RoPE|2.160 s|2.160 s|
|融合 RoPE|1.686 s|1.686 s|

双 stream 未带来可辨别收益。Triton 直接从 Q/K 张量读取并完成旋转、乘加与回写，减少临时张量。视觉分支保留 FP32 乘加，文本分支保留 BF16 乘积舍入，禁用 FMA 合并。只用于冻结的 Qwen3-VL 编码路径。没有改变训练用 attention、重建目标、frame bank、优化器或 WSD。内核适用于当前模型的固定 shape 与 stride，未实现反向传播。

两批 64 个 chunk 的空间特征、K、Q 逐元素相等。两个 checkpoint 在 12,288 个验证查询上复算的 rec、access、R@1、R@5、mass 差异为 0。所有记录指标的最大绝对差异为 1.49e-8。第 40,960 步恢复后查询计数为 1,784,136。
"""
Path('/mnt/data/ego4d-h200.md').write_text(report)
with zipfile.ZipFile('/mnt/data/ego4d-h200.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in ['fused_rope.py','fixed.py','dual.py','stream.py','stream_cached.py','summarize_dual.py','perf_fused.py','counters.py','results/dual.log','results/dmon.log','results/dmon_live.log','results/live.jsonl','results/perf.json']:z.write(f)
 z.writestr('README.md',report)
