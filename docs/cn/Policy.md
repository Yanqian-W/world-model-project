# Policy 算法调研

本文档汇总从算法层面改进策略的调研。实验结果不放在这里，见 [Experiment.md](Experiment.md)。

## 1. 现有策略

`DFPolicy`（[policy.py](../../assignment/training/training/policy.py)）：

- 输入：当前一帧的 192 维 latent，没有历史帧，也没有过去的动作。
- 输出：16 个动作块（80 步，8 s）。
- 训练：Diffusion Forcing [25]，每个动作块独立采样噪声等级，rectified flow。
- 采样：每 0.5 s 从纯噪声重新生成，所有动作块共用同一个噪声等级，10 步 Euler 积分；只执行第一块。
- 数据：teacher 的加噪示范中 σ ≤ 0.04 的部分，标签是实际执行的动作。

## 2. 改进方向

| 方向 | 做法 | 与本项目的关系 | 代价 | 来源 |
|---|---|---|---|---|
| 过去的动作作为干净 token | 把最近几个已执行的动作块放进序列，噪声等级设为 0 | 动作是关节目标的增量，过去动作的累加就是手的当前姿态，正是单帧图像缺的信息；这是 Diffusion Forcing 的本来用法 | 一次重训，约 4 小时，现有数据够用 | [5]、[3] |
| 训练与采样的噪声安排一致 | 采样改用金字塔式安排（代码里的 `lag`），或训练时混入所有动作块共用噪声等级的样本 | 现在训练时噪声等级独立，采样时共用，两者不一致 | 采样侧不用训练 | [1] |
| 跨重规划的一致性 | 在候选里偏向与上一轮计划连贯的那条；或把已确定的动作作为前缀，补全后面的动作 | 候选排序里加一项即可。实验 2 排除的是"开环执行更久"，不是这个 | 不用训练 | [4]、[2]、[3] |
| 按数据质量做条件 | 策略多一个"好坏"输入，训练时用全部数据，测试时要求"好" | 可以把没用上的高噪声示范和 DAgger 数据放进同一个模型 | 一次重训 | [6] |
| 用仿真器做强化学习微调 | 只学怎么选初始噪声而不动策略；或直接用策略梯度微调 | 仿真器里有带奖励的任务环境；[8] 针对 rectified flow，与我们的策略同类 | 工作量最大 | [7]、[8]、[24] |
| 在冻结的策略上加残差强化学习 | 模仿学习得到的策略冻结，另训一个小的残差策略，每个控制步修正它的动作；残差读仿真器状态时，再蒸馏回图像策略 | 修正的是每一步的小偏差，对应抓取前的对位和合拢；残差读特权状态时，蒸馏仍要求学生看得到同样的信息 | 要写强化学习的训练循环，采样量大 | [11]、[12]、[13]、[14] |
| 用残差策略产生纠正数据再蒸馏 | 残差策略在基础策略失败的状态上接管，收集恢复数据，再用监督学习蒸馏回基础策略 | 与 DAgger 一样针对策略自己到达的状态，但纠正动作来自强化学习，不依赖已有的专家 | 同上 | [15]、[10]、[16] |
| 让 teacher 适应学生 | 训练 teacher 时，惩罚学生模仿不了的行为 | teacher 读特权状态、学生读图像，属于同一类问题 | 要重训 teacher | [17]、[18]、[19] |
| 用世界模型在推理时筛选或优化动作 | 对策略采样的候选，用世界模型预测后排序，或对单条候选做梯度优化 | baseline planner 属于"排序"这一类 | 不用训练策略 | [20]、[21]、[22] |
| 在世界模型里微调策略 | 不与环境交互，只在学到的世界模型里用强化学习更新扩散策略 | 前提是 latent 里有任务需要的信息 | 一次微调 | [23] |
| 力或触觉条件的策略 | 把力、力矩或触觉信号作为策略输入，在动作块之内高频闭环修正 | 仿真器能给出每个手部部位对每个箱子的法向力；位置控制下，proprio 里"指令目标减实际位置"反映手指的出力 | 一次重训，或加一个高频修正层 | [26]、[27]、[28]、[29] |
| 运行时失败检测 | 从策略的输入和输出提取分数，预测这次执行会不会失败 | 可以作为 planner 的风险项，或触发放下重抓 | 训练一个小的评分器 | [30]、[31] |

一个提醒：Much Ado About Noising（ICLR 2026）[9] 在 28 个模仿学习基准上发现，生成式策略的优势主要来自带监督的迭代计算和适度的随机性，而不是对多模态分布的建模。所以改生成算法的收益，可能不如补观测和补数据。

与数据采集有关的一篇：[10] 把人工干预规范成"先回到熟悉的状态，再做纠正"两段，并报告策略表现随恢复动作的数量线性提高。

## 3. 建议的顺序

1. 不用训练的两项：噪声安排、跨重规划的一致性。
2. "过去的动作"一项要一次重训。
3. 按数据质量做条件、强化学习微调，放在 DAgger 之后。

## 4. 参考文献

1. Song et al., History-Guided Video Diffusion（DFoT），ICML 2025. https://arxiv.org/abs/2502.06764
2. Black et al., Real-Time Execution of Action Chunking Flow Policies（RTC），NeurIPS 2025. https://arxiv.org/abs/2506.07339
3. Black et al., Training-Time Action Conditioning for Efficient Real-Time Chunking，2025. https://arxiv.org/abs/2512.05964
4. Liu et al., Bidirectional Decoding: Improving Action Chunking via Closed-Loop Resampling（BID），2024. https://arxiv.org/abs/2408.17355
5. Causal Diffusion Policy，2025. https://arxiv.org/pdf/2506.14769
6. Physical Intelligence, π*0.6: a VLA That Learns From Experience（RECAP），2025. https://arxiv.org/abs/2511.14759
7. Wagenmaker et al., Steering Your Diffusion Policy with Latent Space Reinforcement Learning（DSRL），CoRL 2025. https://arxiv.org/abs/2506.15799
8. Zhang et al., ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning，NeurIPS 2025. https://arxiv.org/abs/2505.22094
9. Pan et al., Much Ado About Noising: Dispelling the Myths of Generative Robotic Control，ICLR 2026. https://arxiv.org/abs/2512.01809
10. Hu et al., RaC: Robot Learning for Long-Horizon Tasks by Scaling Recovery and Correction，2025. https://arxiv.org/abs/2509.07953
11. Ankile et al., From Imitation to Refinement – Residual RL for Precise Assembly（ResiP），2024. https://arxiv.org/abs/2407.16677
12. Yuan et al., Policy Decorator: Model-Agnostic Online Refinement for Large Policy Model，ICLR 2025. https://arxiv.org/abs/2412.13630
13. Ankile et al., Residual Off-Policy RL for Finetuning Behavior Cloning Policies（ResFiT），2025. https://arxiv.org/abs/2509.19301
14. Huang et al., Efficient Residual Learning with Mixture-of-Experts for Universal Dexterous Grasping（ResDex），ICLR 2025. https://arxiv.org/abs/2410.02475
15. Xiao et al., Self-Improving Vision-Language-Action Models with Data Generation via Residual RL（PLD），ICLR 2026. https://arxiv.org/abs/2511.00091
16. Xu et al., Compliant Residual DAgger: Improving Real-World Contact-Rich Manipulation with Human Corrections，NeurIPS 2025. https://arxiv.org/abs/2506.16685
17. Messikommer et al., Student-Informed Teacher Training，ICLR 2025. https://arxiv.org/abs/2412.09149
18. Singh et al., DextrAH-RGB: Visuomotor Policies to Grasp Anything with Dexterous Hands，2024. https://arxiv.org/abs/2412.01791
19. Lin et al., Sim-to-Real Reinforcement Learning for Vision-Based Dexterous Manipulation on Humanoids，CoRL 2025. https://arxiv.org/abs/2502.20396
20. Qi et al., Strengthening Generative Robot Policies through Predictive World Modeling（GPC；后续版本改名为 Inference-Time Enhancement of Generative Robot Policies via Predictive World Modeling），2025. https://arxiv.org/abs/2502.00622
21. Wang et al., Latent Policy Steering with Embodiment-Agnostic Pretrained World Models，2025. https://arxiv.org/abs/2507.13340
22. Nakamoto et al., Steering Your Generalists: Improving Robotic Foundation Models via Value Guidance（V-GPS），CoRL 2024. https://arxiv.org/abs/2410.13816
23. Chandra et al., DiWA: Diffusion Policy Adaptation with World Models，CoRL 2025. https://arxiv.org/abs/2508.03645
24. Ren et al., Diffusion Policy Policy Optimization（DPPO），ICLR 2025. https://arxiv.org/abs/2409.00588
25. Chen et al., Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion，NeurIPS 2024. https://arxiv.org/abs/2407.01392
26. He et al., FoAR: Force-Aware Reactive Policy for Contact-Rich Robotic Manipulation，2024. https://arxiv.org/abs/2411.15753
27. Xue et al., Reactive Diffusion Policy: Slow-Fast Visual-Tactile Policy Learning for Contact-Rich Manipulation，RSS 2025. https://arxiv.org/abs/2503.02881
28. ForceVLA: Enhancing VLA Models with a Force-aware MoE for Contact-rich Manipulation，NeurIPS 2025. https://arxiv.org/abs/2505.22159
29. Huang et al., 3D-ViTac: Learning Fine-Grained Manipulation with Visuo-Tactile Sensing，CoRL 2024. https://arxiv.org/abs/2410.24091
30. Xu et al., Can We Detect Failures Without Failure Data? Uncertainty-Aware Runtime Failure Detection for Imitation Learning Policies（FAIL-Detect），RSS 2025. https://arxiv.org/abs/2503.08558
31. FIPER: Failure Prediction at Runtime for Generative Robot Policies，NeurIPS 2025. https://arxiv.org/abs/2510.09459

说明：[5] 只看了摘要，没有读全文。[11] 读了正文，附录没有读完。[12]–[31] 只核对了题目、作者、出处和摘要，引用其中的具体做法或数字之前要读原文。
