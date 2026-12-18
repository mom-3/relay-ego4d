import csv,json
from pathlib import Path
p=Path('results')
def rows(name):return list(csv.DictReader((p/name).open()))
def get(name):return [r for r in rows('three_runs.csv') if r['run']==name][-1]
a=get('V3 single')
c=get('Slots')
metrics=[json.loads(l) for l in (p/'metrics.jsonl').read_text().splitlines()]
val=[r for r in metrics if r['split']=='val']
b=val[-1]
best=min(val[1:],key=lambda r:r['rec']+.1*r['access'])
s=json.load((p/'summary.json').open())
def pct(n):return f'{float(n):.2%}'
def delta(name):
    d=next(d for d in rows('effects.csv') if d['comparison']==name)
    t,l,h=[float(d[k])*100 for k in ['delta_R1','lo','hi']]
    return f'{t:+.2f} 个百分点（95% 区间 {l:+.2f} 至 {h:+.2f}，24 个视频中 {d["videos_improved"]} 个提高）'
lines=['|指标|V3 单 Q|V3 Q112|旧 slots|','|---|---:|---:|---:|']
for k,title in [('R1','整图 chunk R@1'),('R5','整图 chunk R@5'),('sparse_R1','稀疏读取 R@1'),('mass','正确 chunk 概率'),('sparse_mass','稀疏读取中正确 chunk 权重'),('access','Access NLL'),('rec','重建 loss')]:
    lines.append('|'+title+'|'+'|'.join(f'{float(r[k]):.4f}' if k in ('access','rec') else pct(r[k]) for r in [a,b,c])+'|')
table='\n'.join(lines)
groups=' · '.join(r['positions']+' Q '+pct(r['R1']) for r in rows('aggregation.csv'))
Path('REPORT.md').write_text(f"""# Ego4D Step 2 · V3 Q112

同样训练 1,024 步，验证集整图 chunk R@1 相对 V3 单 Q 变化 {delta('vs_single')}。相对旧 slots 变化 {delta('vs_slots')}。

{table}

## 位置聚合

在同一个 Q112 checkpoint 上，先平均 4 个 head 的 chunk 概率，再从单位置扩展到全图，R@1 变化 {delta('vs_token')}。

{groups}

中间各点仅在评估时按固定随机排列将 112 个位置划为等长、不重叠的组，计算组内平均概率的 R@1。各组使用同一张图，未打乱时间或 bank。单个 head 单位置 R@1 为 {b['per_head_R1']:.2%}，按位置平均 head 后为 {b['token_R1']:.2%}。对应的 access NLL 分别为 {b['access']:.3f} 和 {b['token_access']:.3f}，整图平均概率后的 NLL 为 {b['aggregate_access']:.3f}。

R@1 用每个位置和 head 的 512 帧 softmax 概率，按每 8 帧求和后平均，取分数最高的一个 chunk。任意位置命中不保证整图命中。训练 access 在每个位置、每个 head 分别取正确 chunk 概率的负对数后平均。分数分布及竞争 chunk 的变化都能改变排名。精确匹配 query 自身帧的整图 R@1 为 {b['frame_R1']:.2%}。

## 控制变量与限制

Reader 冻结在第 26 层 attention 后，单图 vision_end 换成 112 个图像 token。Writer 保留原生 causal mask，每个 6 秒 chunk 按顺序输入 8 张图。K 为每帧 vision_end 投影，形状 [512,1024]。V 为 [512,112,256]。每个位置每个 head 独立 top-16 和 softmax，再按位置平均帧权重，保留 V 全部空间位置。各位置可能选中不同帧，合并后可能超过 16 帧。未增加可训练参数。query 帧留在 bank，重建排除自身，只计其余 7 帧。目标为重建 loss + 0.1 × access。

128 个训练视频，8 轮共 65,536 个图像查询。每轮用固定的 24 个验证视频评估 12,288 张图。训练集最终 R@1 为 {metrics[-2]['R1']:.2%}。验证总 loss 最优在第 {best['step']} 步。表格固定用最后一步。区间由视频配对重采样 10,000 次得到，只反映视频抽样差异。单次随机种子，无独立测试集。跨版本比较同时涉及 query 表征和监督次数。旧 slots 另有不同的 K/V、top-k 和重建目标，重建 loss 不宜直接横比。检索指标无法验证动作细节是否恢复。

## 运行

单张 H200，缓存冻结特征 {s['cache']['seconds']:.1f} 秒，纯训练 {s['train']['seconds']:.1f} 秒，{s['train']['chunks_per_second']:.0f} 图/秒，训练采样平均 GPU 利用率 {s['train']['avg_gpu_percent']:.1f}%，峰值 PyTorch 分配 {metrics[-1]['peak_GB']:.1f} GB。权重只含训练模块。复现实验需要原始 banks 和两个冻结的 Qwen 模型，跨版本分析还需要相邻的两个基线结果目录。
""")
