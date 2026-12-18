# Ego4D V3 · Step 2 对照实验

**结论**　同一划分、相同 1,024 步下，V3 的 chunk R@1 在所有 24 个验证视频上都低于旧版。训练集 R@1 同样低。现有结果不足以支持用 V3 替换旧版，暂不建议扩大训练。

## 同一验证集上的结果

|指标|旧 Step 2|V3|
|---|---:|---:|
|整图 chunk R@1|42.66%|13.39%|
|整图 chunk R@5|79.90%|41.59%|
|实际稀疏读取的 chunk R@1|43.34%|13.18%|
|Dense 正确 chunk 概率|7.92%|6.54%|
|稀疏读取中正确 chunk 权重|9.63%|9.40%|
|Access NLL|3.135|3.263|
|重建 cosine loss|0.532|0.529|
|读取熵 / ln(K)|90.79%|96.93%|
|最终训练集 chunk R@1|44.39%|13.13%|

固定验证集 12,288 次查询。R@1 从随机初始化 1.51% 上升至 13.39%，均匀基线 1.56%。V3 相对旧版 R@1 下降 29.27 个百分点。按视频配对 bootstrap 10,000 次，95% 区间为下降 26.51 至 32.15 个百分点。区间只反映这 24 个视频的抽样差异。第 8 轮验证总 loss 最低，也是 R@1 最高的一轮。未评估独立测试集。

两版都先在 bank 内 softmax，再按 chunk 求和，并平均该图的所有 query 位置和 heads。旧版每图有 112×4 组分数，V3 只有 1×4 组。Access NLL 在每个位置和 head 上分别计算。旧版用 56 个压缩 slots 对应一个 chunk，V3 有 8 个 frame keys。重建 target、读取单元、top-k、O 初始化和 query 帧号输入也有变化。重建 loss 不宜直接比较，不能把 R@1 差距单独归因于 vision_end、frame key 或 pooling。

## 帧位检查

- 最终第 8 帧分到 12.02% 的稀疏权重，接近均匀的 12.5%。第 2 帧最高，20.26%。第 5 轮第 8 帧曾达到 32.28%，偏好随训练波动。这里统计全部候选中相同局部帧位的总权重。
- 将 query 自己的准确帧作为唯一正确项时，512 个候选的整图 frame R@1 为 3.65%，随机为 0.195%。自身帧平均获得 2.33% 稀疏权重，约占正确 chunk 权重的 24.76%。自身帧留在 bank 中，损失只要求找回正确 chunk。
- 第 8 帧作 query 的 chunk R@1 为 10.35%，第 2 帧为 15.36%。详见 by_query.csv。read_pos.csv 的行是 query 帧位，列是被读帧位。
- 旧版 top-64 与 V3 top-16 的正确权重接近，但排名差距很大。V3 的平均有效读取帧数为 13.72 / 16，读取分布较平。仅凭权重和排名无法证明模型是否恢复了动作细节。
- 若继续排因，建议先固定 V3 的全部其他设置，只把 Q/K 的 vision_end 换成空间均值，保持计算预算和取样不变。这次没有额外运行该实验。

## 实现与验证

- 复用旧 manifest 和 152 个 bank，传输后逐个校验 SHA-256。128 个训练、24 个验证 parent，每个 bank 64 个 6 秒 chunk，每段 8 张 448×256 图。每段单独打乱 8 个 query 帧位，每轮用一个，共 8 轮，每轮重排 bank。
- 冻结 Qwen3-VL-Embedding-2B，8 张图在单一 causal 序列里。K 取每个 vision_end 的最后一层，V 和重建目标取对应的 112 个 visual hidden states。Reader 为冻结的 Qwen3-VL-2B-Thinking，单图 vision_end 取 index 26 attention 后的输出。沿用等长视觉段的 SDPA 计算优化，不改语言主干 mask。实际替换末帧时，前七帧输出逐元素相等。替换首帧会改变末帧，其他序列保持一致。
- K 为 512×1024，V 为 512×112×256。四个 heads，RMSNorm，缩放 1/32。Top-16 权重直接乘对应 V，合并 heads 后映射到 112×2048，加入 8 个目标时间 embedding，再过共享 LayerNorm、Linear、GELU、Linear，隐藏宽度 2048。无 query residual、query 帧号 embedding、额外 Transformer、额外 RoPE 或压缩 Conv。
- 采用 text baseline 的零初始化 O。独立检查一次更新后，单独反传重建损失，所有可训练参数梯度有限非零。修改已排除的目标帧不会改变 loss。直接求和的正确 chunk 概率与训练的 logsumexp 计算一致。正式训练重新初始化。
- 每步 50,176 个目标位置，cosine reconstruction + 0.1 × dense access。AdamW 1e-4，betas (0.9,0.95)，weight decay 0.01，BF16 autocast。模型 seed 42，采样 seed 372112。可训练参数 21,524,480。best.pt 保存可训练模块、step、验证指标和 manifest 哈希，不含冻结模型和优化器。
- H200 SXM，Nebius eu-west1 Spot，启动时 GPU 报价 $1.685/h。特征缓存 383.52 秒，优化步合计 14.08 秒，缓存开始至最终评估 411 秒，不含实例准备和传输。PyTorch 峰值分配 61.24 GB。

## 文件

results/curve.csv、paired.csv、by_query.csv、comparison.png、metrics.jsonl 和 details.jsonl 分别提供逐轮指标、配对差值、分帧指标、曲线、汇总和明细。代码依赖用户本地已有数据与模型。运行入口为 bash run.sh encoder.py。compare.py 读取相邻 visual-step2 的旧版结果。未打包原视频、特征或云端配置。
