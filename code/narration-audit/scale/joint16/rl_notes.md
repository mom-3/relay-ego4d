# Ego4D 联合 DAPO 试验

SFT 2906 步、8 次验证和最终权重检查通过后，在同一台 H200 上从 final.pt 启动。目标 50 次更新，结束后复测同一组 64 道 held-out QA 的 greedy EM。它是工程试验，无法单独识别解冻 ViT 的效果。

## 数据与奖励

从未通过旧模型筛选的样本中挑选 3,352 道短答案问题，每个源视频至多一道。排除 SFT 问题、验证视频、冲突标签和异常时间段。旧模型的回答与推理均不进入训练，使用原题的参考答案。部分视频已经在 SFT 中出现。问题来自较难的子集，参考答案未经人工复核。

标准化最终回答后精确匹配，忽略大小写、标点和英语冠词。必须有一次思考结束标记和完整输出。不给思考内容、检索命中或 gold 时间段奖励。EM 可能漏掉同义表达。每次记录筛选前命中率和截断率。开发集在首尾用贪心解码，保留逐题命中记录。

## 更新

沿用项目 text DAPO 单次更新目标。G=8，温度 1，全分布采样。每次动态收集 4 组完成样本中有对有错的题，训练一次后丢弃 rollout。最多使用一次每道训练题，耗尽即停止。384 token 上限，最后 96 token 线性扣分，最大 0.2。截断项进入组内统计，排除在梯度和分母之外。组内样本标准差加 1e-4，跨组按全部有效完成 token 数归一化。clip low/high 0.2/0.28，KL 和 entropy 系数为 0。单次 on-policy 更新使用 detach 的当前 log-prob 作基准，ratio 为 1，不依赖 clip 稳定训练。另测真实采样和回放 log-prob 的偏差。

Reader LM、Writer LM、Memory、Writer ViT 的峰值学习率依次为 5e-7、5e-7、5e-6、1e-7。5 步 warmup，稳定至第 45 步，再指数衰减至 1/10。AdamW β 为 0.9、0.999，零权重衰减，全局梯度范数阈值 1。没有额外 SFT 或 access loss。

## 计算和归档

同一题的 8 条 rollout 共享当前参数编码的完整 bank。回放选中帧索引，重算可导 QK 权重。对有梯度的 chunk 从像素重算 ViT 和 Writer LM，跳过梯度严格为零的块。每步检查 4 个模块及 ViT patch、位置、末层和 merger 梯度。首步检查权重变化。生产环境 GPU 检查须等 SFT 完成。

SFT final.pt 保留原文件。preweights.delta 和 rlfinal.delta 是以它为基准的无损压缩文件，恢复时需要 NumPy 和额外磁盘空间。校验使用原文件的 SHA-256。优化器仅在训练 VM 上保留。运行失败或校验失败不删盘。Spot 停机不会自动新建实例。

```bash
python delta.py restore final.pt preweights.delta preweights.pt
python delta.py restore final.pt rlfinal.delta rlfinal.pt
```
