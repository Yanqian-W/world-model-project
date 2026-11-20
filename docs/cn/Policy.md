# Policy 算法调研

本文档汇总从算法层面改进策略的调研。实验结果不放在这里，见 [Experiment.md](Experiment.md)。

## 1. 现有策略

`DFPolicy`（[policy.py](../../assignment/training/training/policy.py)）：

- 输入：当前一帧的 192 维 latent，没有历史帧，也没有过去的动作。
- 输出：16 个动作块（80 步，8 s）。
- 训练：Diffusion Forcing，每个动作块独立采样噪声等级，rectified flow。
- 采样：每 0.5 s 从纯噪声重新生成，所有动作块共用同一个噪声等级，10 步 Euler 积分；只执行第一块。
- 数据：teacher 的加噪示范中 σ ≤ 0.04 的部分，标签是实际执行的动作。

## 2. 改进方向

| 方向 | 做法 | 与本项目的关系 | 代价 | 来源 |
|---|---|---|---|---|
| 过去的动作作为干净 token | 把最近几个已执行的动作块放进序列，噪声等级设为 0 | 动作是关节目标的增量，过去动作的累加就是手的当前姿态，正是单帧图像缺的信息；这是 Diffusion Forcing 的本来用法 | 一次重训，约 4 小时，现有数据够用 | [6]、[3] |
| 历史引导 | 训练时随机丢掉历史，采样时对有无历史的两个预测做引导 | 让策略更强地依从历史 | 可与上一项合并 | [1] |
| 历史帧 | 直接加长上下文常常无效；加一个"预测过去动作"的辅助任务，测试时用它检查候选是否与刚执行的动作一致 | 加历史帧照这个做法更稳；我们本来就采 16 条候选，可以直接用来排序 | 可与上两项合并 | [5]、[7]、[8] |
| 训练与采样的噪声安排一致 | 采样改用金字塔式安排（代码里的 `lag`），或训练时混入所有动作块共用噪声等级的样本 | 现在训练时噪声等级独立，采样时共用，两者不一致 | 采样侧不用训练 | [1] |
| 跨重规划的一致性 | 在候选里偏向与上一轮计划连贯的那条；或把已确定的动作作为前缀，补全后面的动作 | 候选排序里加一项即可。实验 B 排除的是"开环执行更久"，不是这个 | 不用训练 | [4]、[2]、[3] |
| 按数据质量做条件 | 策略多一个"好坏"输入，训练时用全部数据，测试时要求"好" | 可以把没用上的高噪声示范和 DAgger 数据放进同一个模型 | 一次重训 | [9] |
| 用仿真器做强化学习微调 | 只学怎么选初始噪声而不动策略；或直接用策略梯度微调 | 仿真器里有带奖励的任务环境；[11] 针对 rectified flow，与我们的策略同类 | 工作量最大 | [10]、[11] |

一个提醒：Much Ado About Noising（ICLR 2026）[12] 在 28 个模仿学习基准上发现，生成式策略的优势主要来自带监督的迭代计算和适度的随机性，而不是对多模态分布的建模。所以改生成算法的收益，可能不如补观测和补数据。

与数据采集有关的一篇：[13] 把人工干预规范成"先回到熟悉的状态，再做纠正"两段，并报告策略表现随恢复动作的数量线性提高。

## 3. 建议的顺序

1. 不用训练的两项：噪声安排、跨重规划的一致性。
2. 把"过去的动作"和"历史帧"合成一次重训。
3. 按数据质量做条件、强化学习微调，放在 DAgger 之后。

## 4. 参考文献

1. Song et al., History-Guided Video Diffusion（DFoT），ICML 2025. https://arxiv.org/abs/2502.06764
2. Black et al., Real-Time Execution of Action Chunking Flow Policies（RTC），NeurIPS 2025. https://arxiv.org/abs/2506.07339
3. Black et al., Training-Time Action Conditioning for Efficient Real-Time Chunking，2025. https://arxiv.org/abs/2512.05964
4. Liu et al., Bidirectional Decoding: Improving Action Chunking via Closed-Loop Resampling（BID），2024. https://arxiv.org/abs/2408.17355
5. Torne et al., Learning Long-Context Diffusion Policies via Past-Token Prediction，CoRL 2025. https://arxiv.org/abs/2505.09561
6. Causal Diffusion Policy，2025. https://arxiv.org/pdf/2506.14769
7. Trace-Focused Diffusion Policy，2026. https://www.arxiv.org/abs/2602.07388
8. Training and Evaluating Diffusion Policies with Long Context Lengths，2026. https://arxiv.org/abs/2606.16447
9. Physical Intelligence, π*0.6: a VLA That Learns From Experience（RECAP），2025. https://arxiv.org/abs/2511.14759
10. Wagenmaker et al., Steering Your Diffusion Policy with Latent Space Reinforcement Learning（DSRL），CoRL 2025. https://arxiv.org/abs/2506.15799
11. Zhang et al., ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning，NeurIPS 2025. https://arxiv.org/abs/2505.22094
12. Pan et al., Much Ado About Noising: Dispelling the Myths of Generative Robotic Control，ICLR 2026. https://arxiv.org/abs/2512.01809
13. Hu et al., RaC: Robot Learning for Long-Horizon Tasks by Scaling Recovery and Correction，2025. https://arxiv.org/abs/2509.07953

说明：[6]、[7]、[8] 只看了摘要，没有读全文。
