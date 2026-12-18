# Ego4D 视觉记忆预训练 · Step 2

2026-12-13 在一张 H200 SXM 上做了小规模多视频训练。单帧检索能力迁移到了未参与梯度更新的视频。这个实验没有评估语言查询、QA、动作预测或真实机器人任务。

## 验证结果

| 阶段 | Reconstruction | Access NLL | R@1 | R@5 |
|---|---:|---:|---:|---:|
| 初始化 | 1.0018 | 4.1834 | 1.48% | 7.67% |
| 第 1 轮 | 0.5810 | 3.7283 | 21.01% | 56.84% |
| 第 4 轮 | 0.5441 | 3.3373 | 35.42% | 74.54% |
| 第 8 轮 | 0.5317 | 3.1354 | 42.66% | 79.90% |
| 最终权重重测训练集 | 0.5251 | 3.1548 | 44.39% | 79.78% |

- 验证集正确定位 5,242 / 12,288 个 query，随机 R@1 为 1.56%。每个验证视频的 R@1 在 29.69% 到 70.70% 之间。按原始视频为单位有放回重采样 10,000 次，均值的 95% bootstrap 区间约为 39.22% 至 46.41%。只涵盖这批视频的抽样差异，未计训练随机性或选模偏差。
- 按 112 个视觉位置和 4 个 head 的 dense 概率汇总 chunk 排名。实际 top-64 读取权重单独汇总后，R@1 为 43.34%。正确 chunk 的平均概率质量分别只有 7.92% 和 9.63%。排名提高与精确恢复动作细节是两件事。
- 验证集第 1 到 8 帧的 R@1 依次为 41.34%、43.42%、51.37%、45.90%、50.26%、42.97%、39.84%、26.17%。所有 24 个验证视频和 128 个训练视频的末帧 R@1 都低于各自前七帧均值。下一步优先检查 Writer 的时序合并、因果上下文以及末帧的可匹配性。目前无法确定原因。
- 没有进行 memory on/off。重建 loss 降低本身不能证明模型使用了特定的动作变化。验证集用于逐轮评估和选模，没有额外独立测试集。

## 训练协议

沿用既有 train / val 的 parent 划分，只用索引选择视频，无 narration 或 QA loss。从满足长度条件的原始视频中抽取 128 个训练、24 个验证。每个选一个 clip 的前 64 个连续 6 秒 chunk。每个 bank 对应单个视频。共 8,192 个训练 chunk 和 1,536 个验证 chunk。原始 metadata 与索引一致，152 个 parent 唯一，上传的所有 bank 均通过 SHA-256 校验。结果只覆盖这批较长视频的起始窗口。

每段 8 帧、448×256。冻结 Qwen3-VL-Embedding-2B 和 Qwen3-VL-2B-Thinking，Reader 取 index 26 attention 后的 hidden states。缓存所有 8 个 query 以及完整的 Writer 输出，训练中实时更新 Conv、Q/K/V/O、norm 和预测头。每段独立随机排列 8 个 query 帧位，每轮取一个，各轮打乱训练 bank 顺序，单步读一个 bank。query 不跨样本互看，没有 query residual。目标排除 query 所在的 temporal group，剩余 336 个位置。Writer 的 contextualized target 仍存在跨帧信息混合。

随机初始化，AdamW，lr 1e-4，betas (0.9, 0.95)，weight decay 0.01，BF16 autocast。优化 cosine reconstruction + 0.1 × dense access NLL。相邻 chunk 同样参与竞争。初末检验所有可训练参数梯度非零且有限。每轮验证全量 12,288 个 query。按验证总 loss 选出第 1,024 步，best 和 last 的 62,953,472 个参数逐张量相同且有限。保存的是可训练模块，不含冻结模型或 optimizer state。

## 性能

Nebius eu-north2，启动时 H200 Spot 报价 $1.694/h。计时从开始缓存到训练集终评结束共 319.65 秒，排除实例准备、模型和数据传输、权重回传。

- 缓存 Writer 视频特征及所有帧位的 Reader 特征共 274.61 秒，35.43 个完整 chunk/s，平均 GPU busy 97.04%。每段一次 Writer 加八次单帧 query，与 Step 1 每段只计算一帧的吞吐口径不同。
- 1,024 个优化步合计 17.00 秒，平均 16.60 ms/步，约 3,856 个已缓存 query/s，平均 GPU busy 89.65%。其余约 28 秒用于评估、初始化和保存等。
- PyTorch 峰值分配 70.26 GB，当前缓存方式随视频数线性增长。放大规模需按批次缓存或转移到主存。GPU busy 取自 nvidia-smi 的 500 ms 采样。

## 文件

results/curve.csv 为逐轮结果，results/details.jsonl 为逐视频逐帧指标，results/summary.json 为统计区间和计时。results/curves.png 为曲线图。权重单独提供，torch.load 后读取 model 字段供 model.Model 使用，memory 参数以 mem. 开头。

复现需要现有 Ego4D 授权数据与目录结构。pack.py 从相邻目录的 train.jsonl、val.jsonl 提取索引。setup.sh 记录依赖。准备好本地模型目录后，在干净目录下执行 bash run.sh cache.py 即可训练。analyze.py 和 plot.py 使用 results 下的日志。压缩包不含原始视频、视频特征或访问凭据。
