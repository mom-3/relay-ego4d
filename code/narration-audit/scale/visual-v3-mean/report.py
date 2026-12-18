from pathlib import Path
import csv,json
p=Path('results')
def read(name):return list(csv.DictReader((p/name).open()))
metrics=[json.loads(l) for l in (p/'metrics.jsonl').read_text().splitlines()]
s=json.load((p/'summary.json').open())
val=[r for r in metrics if r['split']=='val']
best=min(val[1:],key=lambda r:r['rec']+.1*r['access'])
b=val[-1]
records={r['run']:r for r in read('comparison.csv') if int(r['step'])==1024}
lines=['|指标|Mean QK|vision_end QK|Q112|旧 slots|','|---|---:|---:|---:|---:|']
for k,title in [('R1','整图 chunk R@1'),('R5','整图 chunk R@5'),('sparse_R1','稀疏读取 R@1'),('mass','正确 chunk 概率'),('sparse_mass','稀疏读取中正确 chunk 权重'),('access','Access NLL'),('rec','重建 loss')]:
    lines.append('|'+title+'|'+'|'.join(f'{float(r[k]):.4f}' if k in ('access','rec') else f'{float(r[k]):.2%}' for r in records.values())+'|')
table='\n'.join(lines)
d=read('effects.csv')[0]
t,l,h=[float(d[k])*100 for k in ['delta_R1','lo','hi']]
Path('REPORT.md').write_text(f"""# Ego4D Step 2 · Mean pooling

同样 1,024 步，Q 和 K 同时从 vision_end 换为 mean pooling 后，验证集 chunk R@1 变化 {t:+.2f} 个百分点。按视频配对 bootstrap 10,000 次，95% 区间为 {l:+.2f} 至 {h:+.2f}，24 个视频中 {d['videos_improved']} 个提高。区间只反映视频抽样差异。

{table}

## 实际读取

在 top-16 帧的归一化权重中，自身帧从 2.33% 升至 15.39%，同一 chunk 的其他 7 帧合计从 7.07% 升至 16.04%。后者增加 8.97 个百分点，按视频配对 bootstrap 的 95% 区间为 +7.94 至 +9.96 个百分点。该统计保留了自身帧参与竞争，无法推断移除自身帧后的 R@1，也无法证明模型能恢复动作细节。对比旧 slots，Mean QK 的 R@1 高 3.56 个百分点，95% 区间为 +0.74 至 +6.23 个百分点。

## 对照方法

单 Q 两组仅改变投影前取特征的方式。Reader 取单帧第 26 层 attention 后 112 个视觉 token 的均值。Writer 以原生 causal mask 编码 8 张连续图片，对每帧最后一层 112 个视觉 token 单独求均值。保留每帧 112 个 V，K 为 [512,1024]，V 为 [512,112,256]。每个 head 单独 top-16 帧。query 自身留在 bank，cosine 重建只算另外 7 帧。没有新层。初始参数种子、输入和优化器一致。

对每个 query 和 head，在全部 512 帧上 softmax，累加同一 chunk 的 8 帧概率，取正确 chunk 的负对数再平均得到 access loss。总 loss 为重建 loss + 0.1 × access。整图 R@1 对每个 chunk 的概率先跨 head 和位置平均，再看最高分 chunk 是否正确。稀疏 R@1 则用 top-k 后归一化的概率。

Q112 使用单帧 112 个视觉 query 和每帧一个 vision_end key。各位置独立检索后平均权重。旧 slots 的 key、value、top-k 和重建目标均不同，重建 loss 不宜直接横比。Mean QK 同时改变 Q 和 K，无法单独判断两侧各自贡献。精确匹配自身帧的 R@1 为 {b['frame_R1']:.2%}，训练只要求命中所在 chunk。

128 个训练视频，每个视频一个 bank，8 轮共 65,536 个图像查询。每轮验证固定 24 个视频的 12,288 张图。训练集最终 R@1 为 {metrics[-2]['R1']:.2%}，验证总 loss 最低在第 {best['step']} 步。表格固定最后一步。单次随机种子，无独立测试集。

单张 H200，冻结特征缓存 {s['cache']['seconds']:.1f} 秒，纯训练 {s['train']['seconds']:.1f} 秒，{s['train']['chunks_per_second']:.0f} 图/秒，训练平均 GPU 利用率 {s['train']['avg_gpu_percent']:.1f}%，峰值 PyTorch 分配 {metrics[-1]['peak_GB']:.1f} GB。权重只含训练模块。复现需原始 banks、两个冻结的 Qwen 模型和环境，跨版本比较另需对应基线目录。
""")
