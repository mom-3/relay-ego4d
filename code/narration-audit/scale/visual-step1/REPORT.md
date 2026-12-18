# Ego4D Stage 1 单 bank 检查 · 2026-12-13

## 结论

64 个连续 6 秒 chunk，每段 8 帧，每个 step 每段随机选 1 帧。完整 bank 为 3584 个 slots。400 次更新后遍历训练 bank 的 512 个单帧 query，R@1 为 508/512，R@5 为 512/512。所有 trainable 参数在首尾检查点都有有限非零梯度。没有测跨视频泛化、Memory-On/Off 或 QA。没有保存模型权重。

|更新次数|Reconstruction|Access NLL|R@1|
|---|---:|---:|---:|
|0|1.0033|4.1766|1/64|
|50|0.5593|3.4020|32/64|
|100|0.5338|2.2418|58/64|
|400|0.4454|0.9581|63/64|
|更新后 8 个帧位汇总|0.4452|0.9245|508/512|

前四行各自随机抽 64 个 query。最后一行固定权重遍历全部。R@1 按每个 head 和视觉位置的 dense slot softmax 先求 chunk 概率，再跨 4 heads 和 112 个位置取均值排名。Access NLL 是各位置各 head 的负对数 gold mass 的均值。最终平均 gold mass 为 50.42%。R@1 高不能说明每个位置都找准。前 10 步 reconstruction 从 1.003 降至 0.571 时 R@1 仅 4/64，说明重建 loss 单独判断检索并不可靠。

## 核对

- 单帧重复成 2 帧。64 个 query 的 112 个空间位置逐 patch 比较，和视频对应帧最大误差 0。Writer 输出 [64,448,2048]，Reader 输出 [64,112,2048]。Reader 保留视觉编码，截断至 index 26 的 attention 之后。断言排除该层 MLP、下一层和 LM head。
- Writer 与 Reader 冻结。先缓存所有 8 种 query 特征，逐步重采样，训练时 Conv 和 K/V 每步重算。Reader 单帧和 Writer 视频分别编码，各 query 独立。共享 MLP 只用 O 投影后的 read 和可学习的时间组、帧内位置 embedding。排除同组 2 帧，预测另外 336 个 contextualized tokens。Writer 视频特征存在跨帧混合。
- AdamW 1e-4，BF16，cosine reconstruction + 0.1 × dense access。相邻 chunk 参与竞争。实际读取每 head top-64。初始权重新建。没有训练 backbone。
- 仅测试单个训练视频，结果可能包括记忆训练样本。无 query residual 仍允许 query 通过 attention 权重传递信息。

## 单张 H200 SXM

Nebius eu-north2 Spot，启动时 GPU 报价 $1.694/h。以下是独占运行的实测值。

|测试|每个 bank|
|---|---:|
|CPU 默认处理器 Writer / Reader 输入，已解码|1545 / 191 ms|
|GPU 排列、归一化及 H2D，已解码|5.73 ms|
|冻结 Writer / Reader，固定布局复用位置编码|605.45 / 144.95 ms|
|训练，已缓存特征，gather / scatter+GEMM|34.11 / 14.76 ms|
|训练，已缓存特征，CUDA Graph|14.62 ms|
|整步含 H2D，不含 JPEG 解码|773.45 ms|
|8 线程预取解码与 GPU 重叠，整步平均 / P90|776.19 / 779.50 ms|

最后一项在 2 步预热后测 12 步，用内存中的 JPEG 重复解码。82.45 chunks/s，38 次 nvidia-smi 采样平均 GPU busy 98.87%，689 W，PyTorch 峰值分配 17.84 GB。未计远端存储、首次加载模型与跨 bank 布局切换。GPU busy 不是峰值 FLOPS 比例。固定位置缓存只适用于相同布局。GPU 像素准备对原处理器最大误差 1.2e-7。

读取优化保留 top-64，将稀疏概率填入零矩阵后做 GEMM，降低显式 gather 和反向累加成本。冷启动对照中，BF16 gather 与 GEMM 的 V 梯度范数分别为 0.366 和 0.727。单独将选中 value 的加权求和及累加改为 FP32 作为参照，GEMM 的 V 梯度相对误差 0.049%，Conv 0.108%。没有修改既有生产训练路径。CUDA Graph 增益小，主要耗时在冻结 Writer。

## 文件

- pack.py 使用本机已授权训练集。未附视频、特征或权重。
- 在 GPU 工作目录准备 bank.bin、bank.npz、两个本地 Qwen 模型及 env 后，按顺序运行下列命令。setup.sh 记录测试环境。单 bank 专用，不能直接用于多 bank 训练。

```bash
bash run.sh extract.py
bash run.sh fit.py
bash run.sh fit.py ref
bash run.sh fit.py bench
bash run.sh pipeline.py
bash run.sh overlap.py
python3 summarize.py
```

summarize.py 读取随附的 results 历史日志。重新测量时需另存同名日志与 GPU 采样。scatter.json.gz 是缓存特征训练的 profiler trace。
