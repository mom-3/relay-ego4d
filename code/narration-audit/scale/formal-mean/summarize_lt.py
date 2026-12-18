from pathlib import Path
from statistics import mean
from collections import defaultdict
import ast
lines=Path('results/alt.log').read_text().splitlines()
times=defaultdict(list)
metrics=defaultdict(list)
diff=defaultdict(list)
for line in lines:
    if line.startswith('ref '):
        metrics['base']=ast.literal_eval(line[4:])
    if line.startswith('time '):
        _,label,j,t=line.split()
        times[label].append(float(t))
    if line.startswith('check '):
        _,label,j,r=line.split(' ',3)
        d,m=r.split(']] [')
        diff[label].append([v[-1] for v in ast.literal_eval(d+']]')])
        metrics[label].append(ast.literal_eval('['+m))
assert 'done' in lines
s='''# H200 冻结编码器候选方案

第 51,200 步参数，验证集前两个 bank，共 128 个 chunk 和 1,024 条查询。每个候选方案用自己的 Writer 输出作为重建目标，所以 rec 跨行仅用于检查，不能直接代表同一个目标上的精度。误差为两个批次各自相对 L2 的均值。FP8 仅覆盖文本 MLP，采用按张量动态缩放，缓存量化权重。

训练与实验同卡并发，正式进程保持 BF16。预热与检查结束后，按正序、逆序各测一批，基线在每轮首尾各测一次。耗时仅计 GPU 上的 RGB 到 Z、K、Q，包含资源竞争，不可直接和独占卡延迟对比。相对速度仅供筛选。

|路径|平均秒/批|相对速度|Z 偏差|K 偏差|Q 偏差|rec|access|R@1|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for name in ['base','lt','fa','gelu','fa_gelu','fp8']:
    ts=times[name] if name=='base' else times[name][2:]
    assert len(ts)==(4 if name=='base' else 2)
    err=[mean(x) for x in zip(*diff[name])] or [0]*3
    rec,access,r1,*_=map(mean,zip(*metrics[name]))
    s+=f'|{name}|{mean(ts):.4f}|{mean(times["base"])/mean(ts)-1:+.1%}|{err[0]:.2%}|{err[1]:.2%}|{err[2]:.2%}|{rec:.5f}|{access:.5f}|{r1:.2%}|\n'
    print(name,ts)
print(s)
Path('lt_report.md').write_text(s)
