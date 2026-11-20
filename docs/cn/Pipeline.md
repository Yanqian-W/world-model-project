# 训练流程与模块总览

按训练阶段汇总每个模块的输入、输出、数据来源和训练目标。命令见 [assignment/training/README.md](../../assignment/training/README.md)。

## 符号

| 符号 | 含义 |
|---|---|
| $s_t$ | 仿真器特权状态（物体位姿、接触力、质量、摩擦等），只有脚本和 teacher 可见 |
| $I_t$ | 一帧图像：front、side 两个 128×128 视图横向拼接成 `(128, 256, 3)`，每 5 个控制步（0.5 s）一帧 |
| $a$ | 单步动作，25 维（腕部 XYZ 3 维 + 手指 22 维的目标增量），范围 $[-1, 1]$，10 Hz |
| $A_t$ | 动作块：$I_t$ 与 $I_{t+1}$ 之间的 5 步动作，125 维，按训练集统计量标准化 |
| $z_t$ | $I_t$ 的 latent，192 维 |
| $g_m$ | 第 $m$ 个子目标图像的 latent |

下标 $t$ 以帧为单位（1 帧 = 1 个动作块 = 5 个控制步）。

## 信息流

```
规则脚本 (s) ──加噪 rollout──▶ Teacher (s) ──加噪 rollout──▶ 2 万条示范 (I, 执行动作)
                                                               │
                         ┌─────────────────────────────────────┤
                         ▼                                     ▼
              Stage 2 世界模型（全部噪声等级）        Stage 3 学生策略（σ ≤ 0.04，输入为冻结编码器的 z）
                         │                                     │
                         └──▶ Stage 4：学生 rollout + 仿真器分支 ──▶ 只微调 predictor
规则脚本（同一场景）──▶ 子目标图像 ──▶ Stage 5 planner（策略和世界模型都冻结）
```

## 总览

| 阶段 | 模块 | 输入 | 输出 | 训练数据 | 训练目标 |
|---|---|---|---|---|---|
| 0 | 规则脚本 `ScriptedStackPolicy` | $s_t$ | $a$ | 无（手写） | 无 |
| 0 | Teacher `ChunkMLP` | 190 维特权特征 | 10 步动作，执行前 5 步 | 脚本的加噪 rollout | 对脚本干净动作的 MSE |
| 1 | 数据采集 | Teacher + 动作噪声 | 2 万条 $(I_t, A_t)$ | — | — |
| 2 | 世界模型 `StackJEPA` | $z_{t-2:t}$、$A_{t-2:t}$ | $\hat z_{t+1}$ | 全部 2 万条 | 下一帧 latent 预测 + 逆动力学 |
| 3 | 学生策略 `DFPolicy` | $z_t$（单帧） | $A_{t:t+15}$（8 s） | σ ≤ 0.04 的示范 | Diffusion Forcing（rectified flow） |
| 4 | 世界模型 predictor 微调 | 同 Stage 2 | 16 步 rollout $\hat z_{t+1:t+16}$ | 学生策略的候选动作在仿真器中的真实结果 | 16 步开环 rollout MSE |
| 5 | Planner `GoalPlanningAgent` | $I_t$、子目标图像 | 5 步动作 | 无（测试时） | 无 |

## Stage 0：规则脚本与 Teacher

不在 README 的五个阶段内，Teacher 权重 `bc/step-050000.pt` 直接下载。

- **规则脚本**（[scripted.py](../../assignment/training/data/scripted.py)）：读仿真器真值的手写控制器，失败后可重试。用途有两个：给 Teacher 提供示范；在验证场景上生成子目标图像（Stage 5）。
- **Teacher**（[teacher.py](../../assignment/training/data/teacher.py)，训练脚本 [train_stack_bc.py](../../scripts/train_stack_bc.py)）：MLP，输入 190 维特权特征（本体 75 维、手与目标区相对位置、每个物体相对手和目标区的位姿、速度、接触力、尺寸、质量、摩擦等）。
- **目标**：DART 式行为克隆。轨迹是加噪后执行的轨迹，标签是脚本在该状态下的**干净动作** $a^\ast$，所以偏离状态上也有纠正标签：

$$\mathcal{L}_{\text{BC}} = \frac{1}{10}\sum_{k=0}^{9} \big\|\pi_T(s_t)_k - a^\ast_{t+k}\big\|_2^2$$

## Stage 1：示范数据

[collect.py](../../assignment/training/data/collect.py)、[cache.py](../../assignment/training/data/cache.py)

- **来源**：Teacher 在 2 万个场景上闭环运行，每 5 步重新规划；放满 4 个或到 1795 步停止。
- **噪声**：每条 episode 固定一个 σ（10% 为 0，其余在 0.005–0.2 对数均匀采样），每步给 Teacher 动作加高斯噪声。
- **记录**：每 5 步一帧图像；每步同时存 `actions`（加噪后实际执行的动作）和 `policy_actions`（Teacher 的干净动作）。
- **缓存**：`frames.u8`（图像）和 `actions.f32`（**执行动作**组成的动作块）。干净动作只在原始 episode 文件里，缓存中没有。
- **划分**：按场景 seed 哈希分为 train / val / test = 80 / 10 / 10。

## Stage 2：世界模型预训练

[jepa.py](../../assignment/training/training/jepa.py)、[train_jepa.py](../../assignment/training/training/train_jepa.py)，输出 `pretrain.pt`

| 子模块 | 输入 → 输出 |
|---|---|
| 编码器（ViT-Tiny，patch 8）+ projector | $I_t \to z_t$ |
| 动作编码器 | $A_t \to$ 192 维条件向量 |
| Predictor（6 层因果 Transformer，动作经 AdaLN 注入） | 最近 3 帧 $z$ 及对应动作块 $\to \hat z_{t+1}$ |
| 逆动力学头（MLP，只在训练时用） | $(z_t, z_{t+1}) \to \hat A_t$ |

- **数据**：全部 2 万条示范（所有噪声等级）的原始图像和执行动作，随机取连续 4 帧的窗口。
- **目标**（teacher forcing，$\lambda = 1$）：

$$\mathcal{L}_{\text{WM}} = \big\|\hat z_{t+1} - z_{t+1}\big\|_2^2 + \lambda\,\big\|\text{InvDyn}(z_t, z_{t+1}) - A_t\big\|_2^2$$

- 目标 $z_{t+1}$ 不做 stop-gradient，由逆动力学项防止编码器坍缩。所以 latent 被明确要求保留的只有"能还原动作"的信息。

## Stage 3：学生策略

[encode.py](../../assignment/training/data/encode.py)、[policy.py](../../assignment/training/training/policy.py)、[train_policy.py](../../assignment/training/training/train_policy.py)，输出 `policy.pt`

- **输入**：冻结编码器给出的当前一帧 $z_t$（`context = 1`，标准化）。没有历史帧、本体感觉和子目标。
- **输出**：16 个动作块 $A_{t:t+15}$（80 步，8 s）。
- **数据**：train 划分中 σ ≤ 0.04 的 episode（约 324 万个起点）。标签是**执行动作**（含噪声），不是 Teacher 的干净动作，这也是要过滤高噪声 episode 的原因。
- **目标**：Diffusion Forcing，每个动作块独立采样噪声等级 $t_i \sim U(0,1)$：

$$x_i = (1 - t_i)\,A_i + t_i\,\epsilon_i, \qquad \mathcal{L}_{\text{DF}} = \sum_i \big\|v_\theta(z, x, t)_i - (\epsilon_i - A_i)\big\|_2^2$$

- **采样**：从纯噪声出发做 10 步 Euler 积分，所有动作块共用同一噪声等级。

## Stage 4：世界模型 predictor 的 on-policy 微调

[collect_onpolicy.py](../../assignment/training/data/collect_onpolicy.py)、[finetune_onpolicy.py](../../assignment/training/training/finetune_onpolicy.py)，输出 `model.pt`

- **动机**：Stage 2 只在 Teacher 的动作上学了单步预测，而 planner 需要对学生策略的动作做 16 步预测。
- **数据**：学生策略闭环运行（单采样，执行第一个动作块）。在 25% 的重规划时刻保存仿真器状态，采样 16 条候选，每条都从同一状态在仿真器里真实执行 80 步，并把得到的 16 帧编码成 latent。每个样本包含 3 帧上下文 latent、其间的 2 个动作块、16 条候选动作和各自的 16 帧真实 latent。
- **可训练部分**：predictor、其输出投影和动作编码器。编码器和 projector 冻结，所以策略输入、子目标 latent 都不变。
- **目标**：16 步自回归开环 rollout，梯度穿过全部 16 步：

$$\mathcal{L}_{\text{FT}} = \frac{1}{16}\sum_{h=1}^{16} \big\|\hat z_{t+h} - z_{t+h}\big\|_2^2$$

- **选模型**：在验证集上看"世界模型选出的候选"与"仿真器中真正离子目标最近的候选"是否一致（agree 从 70.2% 升到 77.6%），按 regret 保存最优。

## Stage 5：子目标、规划与评估

[goals.py](../../assignment/training/planning/goals.py)、[agent.py](../../assignment/training/planning/agent.py)、[evaluate.py](../../assignment/training/planning/evaluate.py)

**子目标图像**：规则脚本在同一场景上运行，每 80 个控制步存一帧，直到第一次放满 4 个（那一帧是最后一个子目标）。每个场景 18–22 帧。子目标是参考轨迹的**时间切片**，不是语义阶段；间隔 80 步正好等于策略一条候选的长度。

**Planner 每 5 步做一次**（策略和世界模型都冻结）：

1. 编码当前帧得到 $z$，推进子目标下标 $m$（$g_{-1}$ 为初始帧，$\tau = 0.25$）：
   $$\|z - g_m\|_2^2 < \tau\,\|g_m - g_{m-1}\|_2^2 \;\Rightarrow\; m \leftarrow m + 1$$
2. 策略从 $z$ 采样 16 条候选（策略本身看不到子目标）。
3. 世界模型从最近 ≤3 帧真实 latent 出发，把每条候选 rollout 16 步，选终点离当前子目标最近的一条，只执行它的第一个动作块：
   $$n^\star = \arg\min_n \big\|\hat z^{(n)}_{t+16} - g_m\big\|_2^2$$

**推进规则的性质**（直接来自代码）：

- 只比较单帧 latent 的 L2 距离，没有任何语义判断（是否抓住、是否放稳）。
- 阈值是相对的：$g_m$ 与 $g_{m-1}$ 越接近，绝对阈值越严。
- 下标只进不退，且必须逐个通过；最后一个子目标不再推进。
- 子目标只影响"选哪条候选"，不影响策略生成什么候选。

**评估**：300 个验证场景 × 3 个采样 seed（0、2、3），每条 1795 步。主指标 `max_placed` 是 episode 内目标区连通堆叠数的峰值。

## 跨阶段要点

- 编码器在 Stage 2 之后一直冻结，策略输入、世界模型预测和子目标距离共用同一个 192 维 latent 空间。
- 特权状态只在三处使用：规则脚本、Teacher、Stage 4 中用仿真器执行候选。学生策略和 planner 在测试时只有图像。
- 噪声数据的用法不同：世界模型用全部噪声等级（需要见过失败），学生策略只用 σ ≤ 0.04（避免学到抖动）。
- 世界模型只有 predictor 见过学生策略自己的动作分布；学生策略从未在自己造成的状态上训练过。
