# CIS 6280 Final Project：Policy 改进方向调研

**目标：在不重新训练 World Model 的前提下，将四方块堆叠成功率提高到 50% 以上，重点解决灵巧手抓取失败、抓取后掉落，以及学生策略无法超过 Teacher 的问题。**

我结合你提供的 `Pipeline.md`、`Policy.md`、公开仓库实现和相关论文，认为应该重新调整改进方向的优先级。

## 一、核心判断

**我最推荐的路线不是直接做 Diffusion Forcing 算法创新，也不是马上做 latent-space RL，而是：**

1. **诊断失败 + 修正 policy observation**

   特别是补充 proprioception、抓取相对几何信息，确认模型能否感知手指状态与物体接触状态。

2. **零训练成本的 Action Consistency + Grasp-aware Planning**

   降低每 0.5 秒重新采样造成的动作不连续，并让 planner 不再仅凭未来 latent 与目标的距离选择动作。

3. **Recovery-focused DAgger + Clean Action Supervision**

   使用学生自己造成的失败状态重新采集训练样本，优先解决抓取及掉落后的恢复能力。

4. **Grasp-specific RL / Reward-guided Policy Improvement**

   如果上述方法仍无法达到目标，再通过交互反馈优化抓取可靠性，而不是从零训练完整的长时序 RL policy。

这里最重要的判断是：**你目前看到的掉落，不一定是生成动作的质量不够好，也可能是 policy 缺少必要的状态信息，或者 planner 选择了不安全的候选轨迹。** 如果不先区分这三类问题，直接做 RL 很可能投入大量计算，却无法解决根因。

## 二、现有 Pipeline 中，最值得怀疑的四个设计

先总结我从现有实现确认的关键事实：

| 组成 | 当前配置 | 可能存在的问题 |
|---|---|---|
| Observation | 单帧 192-D $z_t$ | 没有显式 proprioception、接触或手物相对位姿 |
| Action | 25-D 增量，10 Hz | 手指动作依赖当前关节状态，单帧视觉可能存在状态歧义 |
| DFPolicy | 每次生成 16 个动作块，8 秒 | 每 0.5 秒从新噪声重新生成，并只执行第一块 |
| Planner | 16 个候选，按 8 秒后 latent L2 距离选优 | 没有显式评估抓取稳定性、掉落风险或中间状态 |

另外，World Model 的 encoder 在预训练后冻结，world-model predictor 才经过针对学生动作分布的 on-policy finetuning。当前 policy 没有直接接受这些 on-policy 数据训练。

### 1. Observation 不足，可能比 memory length 更严重

目前 policy 输入只有：

$$
z_t=E(I_t)\in\mathbb R^{192}
$$

但真实控制指令是：

$$
a_t=(\Delta x,\Delta y,\Delta z,\Delta q_{1:22})
$$

这里 $\Delta q$ 是手指关节目标的增量。

假设当前两张相机图像非常相似，但实际上：

- 状态 A：手指已经包住方块，正在施加有效抓取力。
- 状态 B：手指尚未形成稳定接触，方块处于即将滑落的状态。

它们可能需要截然不同的动作。如果 encoder 不能从图像中可靠地区分 A 和 B，policy 就不可能始终做出正确反应。

而且你们的环境实际上已经有公开的 75-D proprioception：25 个关节位置、25 个关节速度、25 个 actuator targets。它不包含特权物体状态，原则上可以直接供学生策略使用。

**因此，我会优先测试增加 proprioception，而不是把 visual context 从 1 帧扩展到几十帧。**

### 2. World Model 的 latent 未必适合评估 grasp stability

现有 World Model 通过下一帧 latent prediction 和 inverse dynamics 训练：

$$
\mathcal L_{\mathrm{WM}}
=
\|\hat z_{t+1}-z_{t+1}\|^2
+
\|\hat A_t-A_t\|^2
$$

这并没有显式要求 latent 保留：

- 手与物体的接触状态。
- 方块是否已稳定离开桌面。
- 方块和手之间是否产生相对滑动。
- 抓取能否持续维持。

这些信息可能被 latent 隐式编码，但需要实验验证。

而 planner 最终使用的是：

$$
J(A)=\|\hat z_{t+16}(A)-g_m\|^2
$$

它只评价 8 秒后的预测状态与某一参考子目标的距离。

因此，即使 world model 预测完全准确，**最终状态接近目标，也不等于中间动作安全、抓取稳定或最终堆叠成功。**

这意味着有些失败可以通过改 planner 的 candidate scoring 缓解，完全不需要修改 world model。

### 3. Teacher 与学生之间存在训练目标不一致

这是我认为优先级很高、而且相对容易修正的问题。

现有训练链条是：

- Teacher 通过 DART 式训练，学习对有噪声的状态输出干净的纠正动作。
- 数据收集时，Teacher 动作再次加入不同强度的 action noise。
- 学生实际用来训练的是执行过的 noisy actions，而不是 Teacher 输出的 clean actions。
- 为减少噪声影响，学生训练只使用 $\sigma\leq0.04$ 的数据。

这导致学生并没有充分继承 Teacher 原本学到的纠错能力。

你的原始数据实际上同时保存了 `actions` 和 `policy_actions`，但现有训练 cache 只包含前者。直接使用 clean actions 作为额外监督，是一项非常值得做的低成本 ablation。

不过需要注意：**已经执行的动作和没有实际执行的 Teacher 干净动作，对应的未来状态并不完全一致。** 如果使用干净动作替换完整 action chunk，需要重新检查标签语义，尤其是长达 8 秒的动作监督，不能把它们直接当成同一条干净轨迹。

### 4. 可能存在没有必要的动作重规划抖动

在 `DFPolicy.sample()` 中，默认 `lag=0`，意味着所有未来 action tokens 在采样时共享 diffusion time；并且每次规划都从独立的高斯噪声开始。

如果两个相邻 observation 的变化很小，生成的两个动作序列却可能差异较大。

对抓取而言，尤其需要注意手指维度：相邻两次规划可能分别要求收紧和放松。虽然每一步的关节增量有限，但重复的方向反转仍可能破坏接触。

这目前是**值得测试的机制假设**，而不是已经确认的掉落原因。你需要用现有 rollout 数据测量动作块边界的关节增量变化，才能判断它有多大影响。

---

## 三、先做 Failure Diagnosis：确认掉落到底发生在哪个阶段

我建议在任何重训前，先做一次结构化分析。因为不同失败模式对应的算法改进完全不同。

### 1. 将每次抓取拆成五个阶段

**Approach → Grasp → Lift → Transport → Release**

各阶段应分别统计成功率、失败原因与动作特征，而不仅仅记录 episode 最终堆叠数量。

| 失败类型 | 需要检查什么 | 可能的干预 |
|---|---|---|
| 抓取前位置偏差 | 手与方块的相对位置、手指是否提前闭合 | Object-centric conditioning |
| 已接触但抓不牢 | 接触数量、法向力、手指闭合程度 | Proprioception、Grasp RL |
| 刚 lift 就掉落 | 手物相对速度、接触丢失、抬升速度 | Grasp stability、动作平滑 |
| 搬运过程中滑落 | 关节目标变化、加速度、抓取力 | Action consistency、风险感知规划 |
| 放置时碰倒方块 | 放置轨迹、已有堆叠、释放时机 | Planner cost、goal representation |

环境已经包含 object-hand contacts、normal force、object velocity、object pose 等 privileged signals，可以在**训练、诊断或计算 reward** 时使用，不需要将它们作为测试时 policy 的输入。

进一步建议同时测量两种量：

$$
\text{Grasp success rate}
=
\frac{\text{成功抬起并稳定保持的次数}}{\text{实际抓取尝试次数}}
$$

$$
\text{Drop rate}
=
\frac{\text{搬运过程中意外掉落次数}}{\text{成功抬起的次数}}
$$

可以再按 object size、density、friction 分组。模拟器中的方块有不同的尺寸和摩擦属性，例如材料摩擦系数为 0.28、0.45、0.90，这可能对抓取失败有直接影响。

### 2. 一个能快速定位 Policy 与 Planner 瓶颈的实验

你们现在每次采样 16 条 action sequences，planner 通过 World Model 选一条执行。

我建议在少量代表性失败状态上做 **Oracle Candidate Selection**：

1. 从相同的真实仿真器状态出发，采样 16 条候选。
2. 分别在 MuJoCo 中执行，记录实际抓取、掉落、堆叠结果。
3. 比较 World Model 选出的候选，与真实仿真器里表现最好的候选。

这里的 oracle 仅用于实验分析，不能用作正式 evaluation policy。

结果会非常有解释力：

| 观察结果 | 更可能的瓶颈 | 下一步 |
|---|---|---|
| 16 条候选几乎都失败 | Policy 的候选质量、观测或训练数据 | 改 Policy |
| 16 条中有成功候选，但 Planner 经常选错 | Planner objective 或 World Model ranking | 改 Candidate Scoring |
| 选中候选开环成功，反复重规划后失败 | Replanning consistency / closed-loop mismatch | 改执行机制 |
| Teacher 在同类状态也经常失败 | Teacher / grasp strategy 本身不足 | RL、改进示范与抓取策略 |

这个实验比直接比较不同 diffusion noise schedule 更有价值，因为它能判断你到底需要改 action generation，还是改 action selection。

你们现有 Stage 4 就已经使用仿真器分支执行候选，因此实验框架可以复用。现有记录中 World Model 候选排序 agreement 从 70.2% 提高到 77.6%，也说明 candidate ranking 本身还有值得检查的空间。不过这个 agreement 衡量的是终点 latent distance，并不是抓取成功率。

---
## 四、方向 A：无需重新训练 Policy 的改进

这是我建议最先完成的实验组。

### A1. Action Consistency：减少跨重规划的动作不连续

参考：

- [Bidirectional Decoding (BID), ICLR 2025](https://arxiv.org/abs/2408.17355)
- [Real-Time Chunking (RTC), NeurIPS 2025](https://arxiv.org/abs/2506.07339)
- [Training-Time Action Conditioning for Efficient Real-Time Chunking](https://arxiv.org/abs/2512.05964)

这些方法有一个共同思想：**新生成的动作不能完全独立于之前已经决定或执行的动作。**

其中 BID 更贴近你们的情况，因为它通过候选选择来平衡 backward coherence 和 forward planning，不需要先训练一个全新的生成模型。RTC 则主要针对模型推理延迟和异步执行带来的 chunk boundary discontinuity。

对于当前项目，建议先做一个简单的 **Consistency-aware Reranking**：

$$
J(A)=J_{\mathrm{goal}}(A)+\lambda_cJ_{\mathrm{cont}}(A)
$$

其中：

$$
J_{\mathrm{goal}}(A)
=
\|\hat z_{t+16}(A)-g_m\|^2
$$

$$
J_{\mathrm{cont}}(A)
=
\left\|
a_{t:t+4}^{\mathrm{candidate}}
-
a_{t-5:t-1}^{\mathrm{executed}}
\right\|_W^2
$$

这里第二项只是一个简单的相邻动作块比较示例。实际可以对齐块边界处的相邻控制指令，并分别约束手腕和手指维度。

**更推荐按接触阶段调整权重：**

- Approach 阶段使用较小 consistency penalty，允许重新定位。
- Grasp 和 Transport 阶段提高 finger continuity penalty。
- 发现抓取即将失败时减小 penalty，允许 recovery action。

这比给全部 25 个 action dimensions 使用固定平滑系数更合理。

**成本：** 不需要训练，主要修改 `agent.py` 的 candidate scoring。

**风险：** 过强的 consistency penalty 会阻止必要的抓取调整。因此应在测量原始动作抖动后再确定权重。

### A2. 已生成 Action Chunk 的重用与 Inpainting

现有 policy 有一个很有意思的特点：

训练时每个未来 action token 的 noise level 都独立采样，网络也使用 causal attention。

这使得测试以下策略具有一定合理性：

- 重用上次生成的尚未执行部分，作为本轮新 action sequence 的先验。
- 对将要执行的 future prefix 保持不变，重新生成其余部分。
- 对重叠的 future action tokens 添加 noise，再进行 denoising。

这与 RTC 的思想相似，但**不能直接认为现有 policy 已经完整支持 RTC**。

尤其要区分：

- 把上一轮计划里尚未执行、但已确定的未来动作作为 clean prefix。
- 把过去已经执行的动作直接放到原有 future token 位置。

第二种会改变 token 的时间语义，不能不经训练就直接采用。

另外，原有 Transformer 使用 causal attention，因此 clean prefix 可以影响后续 tokens，但反过来的约束能力有限。

**我建议先尝试 candidate-level consistency，之后再做 denoising-time inpainting。** 前者修改范围小，也更容易通过 ablation 明确收益。

### A3. 改 Diffusion Forcing 的 Noise Schedule

你们当前训练和推理存在一个值得测试的差异：

- 训练：每个 action token 独立采样 noise level。
- 推理：16 个 action tokens 在每次 Euler iteration 中使用共同的 noise level。

这两者并不是算法错误。Diffusion Forcing 的设计本来就允许训练时学习多种 noise configurations、推理时选择不同的 sampling schedules。

但可以通过现有 `sample()` 中的 `lag` 参数进行 ablation：

| 实验 | 设置 | 目的 |
|---|---|---|
| Baseline | `lag=0`, 10 steps | 原始 full-sequence sampling |
| Pyramid-1 | `lag=1`, 10 steps | 测试时间错开的去噪过程 |
| Pyramid-2 | `lag=2`, 10 steps | 检查更强的 causal generation 是否有效 |
| More NFE | `lag=0`, 20 steps | 区分 schedule 收益和额外计算收益 |

需要注意，代码中 `lag=1` 的总循环长度从 10 增加到 25，`lag=2` 增加到 40。**因此不能把这些实验直接当作相同计算成本的比较。**

另外，建议按三个指标评估：

1. 第一块动作对 Teacher label 的误差。
2. Action chunk boundary 的动作变化。
3. Closed-loop grasp / drop / tower success。

只看 diffusion loss 或动作 MSE 并不足以判断 grasp reliability。

### A4. 你的 Magic Lab Benchmark 对本项目的启发

你提供的 [Toward Real-Time VLAs: Stage-Aware Two-Step Flow Denoising and System-Level Evaluation](https://embodied.magiclab.top/works/inference/zh/index.html#top) 很值得参考，但要正确理解它的适用范围。

它对双臂衣物折叠任务比较了不同 action execution strategies：

| 方法 | 任务成功率 |
|---|---:|
| Legato | 96.7% |
| VLASH | 93.3% |
| Temporal Smoothing | 76.7% |
| Training-time RTC | 63.3% |
| Inference-time RTC | 60.0% |

这些数字来自同一报告的特定双臂折叠设置，不代表这些方法在你们的五指抓取任务上具有相同排序。

最重要的结论不是哪一种 execution strategy 总是最好，而是：

**推理耗时、动作连续性与最终任务成功率应该一起评估。**

你们在 MuJoCo 中推理不一定受到真实机器人控制频率的硬性限制，所以 RTC 的异步延迟优化未必是主要收益来源。相比之下，减少手指动作抖动更直接地对应当前瓶颈。

---

## 五、方向 B：Object-centric Representation + Hand-Object State

这是我认为**最可能从根本上改善抓取可靠性**的方向之一，而且可以在 World Model encoder 完全冻结的情况下实现。

### B1. 首先增加 Proprioception，而不是直接增加完整 3D Object Pose

当前 DFPolicy 只看到 192-D 图像 latent。

最简单的改进是：

$$
o_t=[z_t,\;q_t,\;\dot q_t,\;q_t^{\mathrm{target}}]
$$

其中后三项正好对应现有环境的 75-D proprioception。

通过一个小型 MLP 将其编码成条件向量，再融合到 DFPolicy 的 observation conditioning 中即可：

$$
h_t=f_\phi(z_t,\operatorname{MLP}(p_t))
$$

这里不需要修改 `StackJEPA`，只需重新训练或微调 policy。

这项改进能直接解决三个问题：

- 当前手指是否已经闭合。
- 关节目标与真实关节位置是否存在跟踪误差。
- 手指或手腕是否正在快速运动。

它无法直接提供接触力，但能够改善 policy 对自身机械状态的感知。

**一个重要限制：** 原项目的学生策略明确采用视觉输入。如果课程评估要求严格 RGB-only，那么加入真实 proprioception 就改变了 observation interface，必须先确认是否允许。严格视觉设置下，可以退而求其次，将已执行动作和已知 actuator targets 作为辅助条件，但累加增量只能恢复指令目标，不能准确恢复实际关节位置或速度。

### B2. Object-centric features：比单纯提升视觉编码器更直接

参考两篇比较相关的新论文：

**[DexHOT: Learning Hand-Object Configuration Transfer (2026)](https://arxiv.org/abs/2611.05119)**

**Hypothesis：** 仅用 object pose 作为目标不能保证 grasp feasibility，应该显式建模 hand articulation 与 object relative pose 的联合配置。

作者在仿真和真实灵巧手上验证了 hand-object configuration transfer 的有效性。它支持你想引入手物相对姿态的方向，但实现整个框架对当前项目而言过于复杂。

**[MoDex: A Diffusion Policy for Sequential Multi-Object Dexterous Grasping (2026)](https://arxiv.org/abs/2606.05407)**

**Hypothesis：** 显式提供参与抓取的手指配置与物体几何信息，可以使 diffusion policy 更有效地学习多指抓取。

作者使用 point cloud、proprioception 和 opposition space conditioning，并通过 BC + RL fine-tuning 提高抓取成功率。

对你们最有参考价值的是输入设计和后续 RL 的结合方式，而不是多物体同时握持的任务设置。

我建议在你们的项目中优先测试以下相对特征：

$$
r_t^i =
\left[
p_{\mathrm{object}}^i-p_{\mathrm{hand}},
\quad
p_{\mathrm{object}}^i-p_{\mathrm{fingertip},j},
\quad
R_{\mathrm{hand}}^\top R_{\mathrm{object}}^i
\right]
$$

这里最重要的是 **hand-to-object translation 和 fingertip-to-object distance**。因为环境中的 wrist orientation 固定，初期不一定需要完整的 6-DoF pose representation。

但不能在测试时直接读取 MuJoCo 的真实 object pose，否则与视觉策略的设定不一致。

可行的实验方式是：

1. 利用模拟器中的 object pose 和相机标定，生成视觉 keypoint / pose labels。
2. 在冻结的视觉 encoder 上训练一个轻量级 object-centric prediction head；如果 latent 丢失几何细节，再从 RGB 训练独立的轻量检测器。
3. 将预测的相对位置、object size、hand configuration 输入 DFPolicy。
4. 比较 `z-only`、`z + proprio`、`z + proprio + relative pose`。

这里要特别注意，128×128 的单视图 RGB 很难准确恢复接触几何。两路相机可以辅助估计空间关系，但遮挡与像素精度仍是限制。

**我不建议直接投入完整的 object-centric world model。先证明一组额外的几何特征能改善抓取，再决定是否值得升级感知模块。**

### B3. Grasp-aware Candidate Scoring：比全量 RL 更轻量的学习方案

这是一个我非常推荐的中间路线：**冻结 World Model 与 DFPolicy，另外训练一个轻量级候选评分器。**

你们已有的 World Model 只能输出 latent trajectory，不提供 grasp success probability。

因此可以新建：

$$
Q_\phi(z_t,p_t,A_{t:t+15})
\longrightarrow
P(\mathrm{stable\ grasp})
$$

或者同时预测：

$$
Q_\phi \rightarrow
\left[
P(\mathrm{lift\ success}),
P(\mathrm{drop}),
P(\mathrm{stable\ placement})
\right]
$$

训练标签来自 MuJoCo 中真实执行候选动作后的物体与接触状态。

这与现有 Stage 4 的 simulator branching 很契合，而且只需训练一个较小的监督模型。若 Stage 4 文件没有保存完整接触标签，可复用分支采集逻辑重新收集。

测试时无需访问 privileged states，只用当前视觉 latent、允许的 proprioception 和候选 action sequence。

将新评分项加入 planner：

$$
J(A)=
\underbrace{\|\hat z_{t+16}-g_m\|^2}_{\text{Goal progress}}
+
\lambda_c J_{\mathrm{cont}}(A)
+
\lambda_r \underbrace{P_\phi(\mathrm{drop}\mid z_t,A)}_{\text{Grasp risk}}
$$

这是一个很自然的 **Risk-aware Latent MPC**。

与直接将动作输出送进 RL 相比，它有几个优势：

- 可以保持原有 policy 和 world model 不变。
- 将 success / failure 作为明确监督信号。
- 可以直接检查学到的风险预测是否准确。
- 不需要反向传播穿过 diffusion sampling process。

不过，如果标签只有完整 8 秒后的成功或失败，它可能很难区分具体是哪个动作造成掉落。因此我建议使用 grasp、lift、transport 的阶段性标签，必要时预测分阶段的 risk。

相关研究中，[Pushing Dexterity and Safety for In-Hand Object Pose Reaching (2026)](https://arxiv.org/abs/2610.37652) 采用冻结基础操作策略、另外学习 residual safety filter 的思路，在真实灵巧手测试中显著减少了掉落。虽然任务和观测接口与你们不同，但很能支持“先做抓取安全层，而不是完全重训主策略”这条路线。

---

## 六、方向 C：Recovery-focused DAgger，解决 Policy 的 Distribution Shift

你已经决定考虑 DAgger，我同意。但应把它设计成针对 **grasp failures** 的训练方案，而不是普通的全任务 DAgger。

### C1. DAgger 是否一定不能超过 Teacher？

你说 DAgger 最多只能达到 Teacher 的表现，这个直觉基本合理，但要加上限定条件。

DAgger 的目标是模仿 Teacher 在学生访问的状态下给出的动作：

$$
\mathcal L_{\mathrm{DAgger}}
=
\mathbb E_{s\sim d_{\pi_\theta}}
\left[
\|\pi_\theta(o(s))-\pi_T(s)\|^2
\right]
$$

它减少的是学生 rollout 与 Teacher demonstration 之间的 state distribution shift。

因此，**如果 Teacher 在某个抓取状态下给出的动作本身就不好，纯 DAgger 不会自动发现更好的动作。**

但 Teacher 不是一个严格的数学性能上界。学生有时可能通过更好的时序平滑、规划、随机搜索或者学习偏差超过 Teacher，只是纯行为模仿没有提供稳定优化 Teacher 表现的机制。

而且你们 Teacher 读取了 privileged state，学生只读视觉，因此不能默认学生能够完整复制 Teacher 的所有判断。

### C2. 当前 DAgger 最合理的实现

建议不要均匀采集整条长 episode，而是重点采集以下状态：

- 手指即将抓到物体，但接触尚未形成。
- 第一次 lift 后物体发生滑动。
- 抓取失败后的重新定位。
- 方块搬运中开始失稳。
- 放置后需要重新整理抓取或修正位置。

对这些状态查询 Teacher，获得 clean action labels。

如果要监督未来 16 个动作块，应该从学生当前状态出发，让 Teacher 继续在模拟器中闭环执行，而不是简单重复当前状态下的一次 action prediction。

可以使用混合训练目标：

$$
\mathcal L =
\mathcal L_{\mathrm{DF}}^{\mathrm{demo}}
+
\lambda_D\mathcal L_{\mathrm{DF}}^{\mathrm{DAgger}}
$$

其中第二项可以对短期 action tokens 加更高的权重，避免从单个纠正动作推断不可靠的长时序目标。

同时我会增加一个独立的 clean-action ablation，确认学生是在学习 Teacher 的控制行为，而不是低噪声执行轨迹中的残余扰动。

### C3. 为什么不一定要保留所有失败状态？

因为并不是所有失败状态都可以通过原来的 Teacher 恢复。

例如，方块已经从手中掉落，Teacher 可能仍试图按原来的抓取计划继续运行。这样采集到的数据反而会强化错误行为。

更合理的是：

- **Recoverable state：** 使用 Teacher label 进行 DAgger。
- **Unrecoverable state：** 调用规则控制器重新定位、重新选择物体，或训练独立 recovery policy。
- **Teacher 本身也失败的状态：** 不强行模仿，优先收集更高质量的 scripted correction 或放入后续 RL 数据。

这里的核心是 action quality，而不是尽可能扩大训练数据。

---
## 七、方向 D：RL 能不能超过 Teacher？应该怎么做？

这是我认为最值得进一步投入研究的方向，但前提是先确定 RL 的环境和优化变量。

### D1. 一个重要区别：在 Latent State 上做 RL，不等于必须用 World Model 做环境

你提到“只能在 world model 生成的 latent 空间去做 RL”，这里需要区分两种情况。

**方案 1：Policy 观察 latent，但通过 MuJoCo 交互训练。**

$$
\begin{aligned}
z_t &= E(I_t)\\
A_t &\sim \pi_\theta(\cdot\mid z_t)\\
s_{t+1} &= f_{\mathrm{sim}}(s_t,A_t)\\
r_t &= R_{\mathrm{sim}}(s_t,A_t,s_{t+1})
\end{aligned}
$$

这里的 policy 仍然只观察 $z_t$，但 reward 和 state transition 来自真实的 MuJoCo simulator。

**这不需要重训 World Model。**

事实上，公开仓库的 `assignment/training/data/task.py` 已经实现了 `StackTaskEnv`，包括：

- MuJoCo interaction 与任务奖励。
- Reach、grasp、lift、carry 的 reward shaping。
- 掉落惩罚。
- 从历史 demonstration 中间状态恢复的 curriculum starts。

不过，现有 RL wrapper 的 `observe()` 默认返回 privileged features，而不是视觉 latent。要保持学生策略的公平性，需要另写 RGB → frozen encoder → $z_t$ 的 observation wrapper，不能把特权状态直接传给 policy。

**方案 2：World Model 直接作为 RL Environment。**

$$
\begin{aligned}
\hat z_{t+1}&=f_{\mathrm{WM}}(z_t,A_t)\\
\hat r_t&=R_\psi(\hat z_t,A_t)
\end{aligned}
$$

这才是真正的 model-based latent RL。

问题是目前 World Model 只预测 latent，没有专门的 reward predictor。因此还需要设计或训练 $R_\psi$，而且要面对 learned dynamics 的误差积累。

特别是在抓取任务中，即使视觉状态预测误差很小，也可能错误预测接触、滑动和掉落。

**因此，只要允许使用原有 MuJoCo 环境进行 policy training，我会明显优先选择方案 1。** 它的状态表示仍然可以是 192-D latent，并不违反“不修改 World Model”的约束。

如果项目确实禁止额外仿真交互，才需要考虑更保守的 model-based RL。

### D2. DSRL：冻结 Diffusion Policy，只学习怎样选择 Noise

论文：

[Steering Your Diffusion Policy with Latent Space Reinforcement Learning (DSRL), CoRL 2025](https://arxiv.org/abs/2506.15799)

**Problem：** Diffusion Policy 用 BC 训练后性能不足，但直接对整个生成模型做 RL 计算昂贵、训练困难。

**Hypothesis：** 不需要更新 diffusion backbone，只要学习如何选择输入 diffusion sampling 的初始噪声，就可以把生成行为向高奖励区域移动。

**Method：**

原始 policy：

$$
A = F_\theta(z,\epsilon),
\quad \epsilon\sim\mathcal N(0,I)
$$

改为：

$$
A=F_\theta(z,\epsilon),
\quad \epsilon\sim\pi_\phi(\epsilon\mid z)
$$

冻结 $F_\theta$，只用 RL 优化较小的噪声策略 $\pi_\phi$。

**Validation：** 作者在仿真、真实机器人任务和通用预训练策略适配中验证了这种方法，展示了不修改基础 Diffusion Policy 权重也能实现在线性能提升。

**在你们项目中的适用性：高，但有明显的工程挑战。**

你们的 diffusion sampling 输入包含 16 个 125-D action blocks：

$$
\epsilon\in\mathbb R^{16\times125}
$$

直接在 2000 维噪声空间做探索可能比较困难，尤其在奖励稀疏、每次都需要执行抓取操作时。

因此我建议考虑缩小探索空间，例如只对前几个 action blocks 的生成噪声进行调制，或学习一个低秩噪声修正：

$$
\epsilon=\epsilon_0+U\delta_\phi(z_t)
$$

其中 $U$ 是固定或可学习的低维投影矩阵。这是针对你们项目提出的简化方案，并非 DSRL 原论文的完整实现。

另外必须区分两种 latent：

- DSRL 的 latent space 指的是 policy 的生成噪声空间。
- 你们 World Model 的 latent space 指的是视觉状态表示 $z_t$。

两者不是一回事。

### D3. ReinFlow：直接通过 RL 更新 Rectified Flow Policy

论文：

[ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning, NeurIPS 2025](https://arxiv.org/abs/2505.22094)

**Problem：** Rectified Flow 的采样轨迹通常是确定性的，难以直接进行需要动作概率密度的 policy-gradient optimization。

**Hypothesis：** 在 flow sampling 过程中引入可学习的随机性，可以构造可计算 likelihood 的随机过程，从而用在线 RL 优化原始 flow policy。

**Method：** 将随机性加入 flow sampling 的中间步骤，使得每一步具有可计算的 transition probability，然后利用 RL objective 更新策略。

**Validation：** 在 locomotion 和 manipulation benchmarks 中，作者报告了相比 BC policy 的明显提升，并验证少量 denoising steps 下也能进行 RL fine-tuning。

对于你们的 `DFPolicy`，ReinFlow 在模型类型上比很多传统 diffusion RL 方法更契合，因为你们使用 rectified flow matching。

但我认为它存在两个问题：

1. 整个 policy 参数量较大，在线 RL 的梯度、采样和数据需求比较高。
2. 任务长达约 180 秒、包含四次抓取与堆叠，直接以完整 episode success 为奖励会产生困难的 credit assignment。

**因此，我会把 ReinFlow 放在 DSRL、风险评分器和局部 grasp RL 之后。**

### D4. 更推荐：只针对 Grasp / Lift 阶段做 RL

我认为这比直接对完整四方块堆叠任务进行 RL 更适合你们的时间和计算预算。

具体思路：

**Step 1. 利用现有 demonstration / simulator states 构建局部任务。**

从数据里提取：

- Pre-grasp 状态。
- 手指初次接触方块的状态。
- 方块已经离开桌面的状态。
- 搬运过程中出现滑动的状态。

这些都可以作为 curriculum initial states。

**Step 2. 设计局部 reward。**

例如：

$$
R =
w_1R_{\mathrm{lift}}
+w_2R_{\mathrm{stable}}
-w_3R_{\mathrm{drop}}
-w_4R_{\mathrm{slip}}
-w_5R_{\mathrm{action}}
$$

具体对应：

- `lift`：方块被抬离桌面达到一定高度。
- `stable`：在一段时间内持续保持抓取。
- `drop`：物体在预期放置前脱离手部或落地。
- `slip`：抓取后物体相对手的位移或速度过大。
- `action`：限制剧烈手指或手腕动作。

建议保留已有 potential-based shaping 的结构，同时增加对稳定抓取与防掉落的明确评价。不要单纯奖励接触力变大，否则可能鼓励过度夹紧。

**Step 3. 选择较小的训练目标。**

从低成本到高成本：

| 方法 | 训练什么 | 是否改变原始 Policy |
|---|---|---|
| Candidate preference / Q-learning | 候选成功率评分器 | 否 |
| DSRL-style Steering | 初始噪声选择策略 | 否 |
| Residual RL | 对原始动作的小幅修正 | 基础模型冻结 |
| ReinFlow | Flow Policy 本身 | 是 |

其中 Residual RL 也很值得考虑：

$$
a_t=
\operatorname{clip}\left(
a_t^{\mathrm{BC}}+\alpha\Delta a_t^{\mathrm{RL}},
-1,1
\right)
$$

对于最初的实验，我建议只允许 residual 调整部分手指动作或手腕抬升速度，而不是一次性学习完整的 25-D correction。

在训练时可以用 privileged simulator signals 构造 reward，但 residual actor 测试时仍然只接收允许的 observation。

**Step 4. 加入 BC Regularization，避免策略退化。**

例如：

$$
\mathcal L_{\mathrm{RL+BC}}
=
\mathcal L_{\mathrm{RL}}
+
\lambda_{\mathrm{BC}}
\mathbb E\|\Delta a_t^{\mathrm{RL}}\|^2
$$

对于 residual policy，这种惩罚能够限制修正幅度；若直接更新 Flow Policy，则更适合采用针对行为策略的 KL、动作偏离或者 denoising regularization。

这里不能预先保证效果超过 Teacher，但与纯 DAgger 不同，RL 确实通过环境反馈提供了发现更优行为的信号。

### D5. 如果只能在 World Model 中做 RL，该怎么降低风险？

我建议避免直接优化：

$$
R=-\|\hat z_{t+16}-g_m\|^2
$$

因为它只是 goal proximity，不是 manipulation success。

更合理的是：

1. 用已有模拟器 rollout 数据训练一个 grasp / placement reward predictor。
2. 冻结 World Model，只在其预测 latent 上计算奖励。
3. 将 RL 产生的动作限制在原始 Policy 的高概率区域附近。
4. 优先使用短 horizon，避免利用长序列预测误差。
5. 用真实 MuJoCo rollout 验证最优候选，而不是只报告 learned-model reward。

这仍然面临 model exploitation：RL 可能发现一些让预测器给出高分、实际执行却失败的动作。

而你们当前的 world model 并没有针对接触稳定性进行专门训练，因此 model-only RL 的可信度需要格外谨慎。

---

## 八、把 50% 成功率转化成具体实验目标

四方块堆叠的成功率很容易受单次抓取成功率影响。

如果暂时忽略恢复机制，并假设四次抓取独立、成功率均为 $p$，那么：

$$
P(\mathrm{stack\ 4})\approx p^4
$$

要达到：

$$
p^4>0.5
\quad\Rightarrow\quad
p>0.84
$$

也就是说，即使每次抓取达到 80% 成功率，四次全部成功的概率在这个简化模型下也只有约 41%。

实际任务并不满足独立性假设，还有 placement、tower collapse 和 recovery，因此这个计算只是说明：**长时序成功率对单次抓取可靠性很敏感。**

这也是为什么我会将目标拆解成 grasp、lift、carry、place 的 conditional success rate，而不是只优化最终的 4-stack 指标。

此外，你们现有 `max_placed` 是 episode 内峰值。它可以衡量是否曾经堆起四个方块，但不一定代表最终仍保持稳定。建议同时报告 `max_placed=4`、最终稳定四层、掉落次数以及完成时间。

## 九、最终建议：实验优先级与决策路径

以下排序综合考虑实现难度、额外训练成本、与抓取问题的直接相关性。收益是研究判断，并非预测的成功率。

| 优先级 | 实验 | 额外训练成本 | 判断依据 |
|---|---|---|---|
| P0 | Failure diagnosis + 16-candidate oracle | 无 | 定位 Policy / Planner 瓶颈 |
| P0 | BID-style candidate consistency | 无 | 验证是否因动作不连续掉落 |
| P0 | Noise schedule / NFE ablation | 无 | 检查采样策略对动作质量的影响 |
| P1 | Clean-action supervision | 低到中 | 消除残余 action-noise 监督问题 |
| P1 | Proprioception + policy | 一次 policy 训练 | 补充手指和手腕状态 |
| P1 | Grasp-aware risk scoring | 轻量模型训练 | 直接优化候选稳定性 |
| P2 | Object-centric relative features | 感知 head + policy | 改善空间对齐与抓取精度 |
| P2 | Recovery-focused DAgger | 数据采集 + policy 微调 | 修复 on-policy distribution shift |
| P2 | Grasp-specific DSRL / Residual RL | 局部 RL 训练 | 尝试超过 Teacher |
| P3 | Full ReinFlow fine-tuning | 高 | 更大范围改进生成策略 |

### 我建议的具体决策顺序

**Experiment 0：Failure Analysis + Oracle Planning**

判断是否存在可成功的候选、为什么当前策略会失败。

- **Oracle 候选好，Planner 选不好：** 优先改 scoring、action consistency、grasp risk。
- **Oracle 候选也经常失败：** 优先改 observation、clean labels、on-policy data。

↓

**重新评估抓取可靠性与四层堆叠成功率**

记录每阶段成功率，并与 Scripted、Teacher、原始 Policy、原始 Planner 比较。

↓

**仍然低于 50%：Focused RL**

用 grasp-specific curriculum、reward 和冻结策略的 residual / noise steering 寻求超越 Teacher。

### 对你列出的 8 个研究判断，我的最终意见

对于 **Diffusion Forcing / History-Guided Video Diffusion**，你的判断基本正确。我不会优先照搬视频生成中的 history guidance；它们的长时序建模优势与当前接触丰富的 manipulation failure 不是同一个问题。

对于 **RTC、BID、action consistency**，我同意优先研究，而且建议先做候选重排序，不必一开始实现完整 RTC。对于你提供的 Magic Lab benchmark，应重点借鉴其评估方法，而不是直接迁移方法排名。

对于 **memory**，我同意不用研究 long-term memory。但我不赞成完全去掉 history：手指关节目标、最近的动作和短期接触变化，是控制所需的局部状态估计，与用于长时序任务推理的 memory 不同。

对于 **DAgger + RL**，我倾向于先修正监督信号、补充必要观测，再做针对失败状态的 DAgger，最后开展局部 RL。但如果 Teacher 在抓取阶段本身很弱，不必等到全任务 DAgger 完成后才开始 Grasp RL，可以并行建立局部 RL baseline。

对于 **object-centric information**，我认为很值得投入，特别是 hand-object relative geometry 和稳定接触状态。但最初应从简单的 proprioception 与目标方块位置开始，不需要构建完整对象级世界模型。

对于 **Diffusion Forcing 算法本身**，我会保留噪声调度、前缀条件和跨 chunk 一致性作为 ablation，而不是目前的主研究方向。近期 [Much Ado About Noising (ICLR 2026)](https://arxiv.org/abs/2512.01809) 也为此提供了一个提醒：生成式控制策略的优势并不完全依赖于复杂的噪声建模，迭代计算及监督设计同样重要。

## 十、最值得进一步看的五篇论文

按照与你们项目的直接相关性，而不是发表时间排序：

| 论文 | 最值得借鉴的内容 |
|---|---|
| [Pushing Dexterity and Safety for In-Hand Object Pose Reaching](https://arxiv.org/abs/2610.37652) | 用独立安全层降低灵巧手掉落 |
| [DSRL](https://arxiv.org/abs/2506.15799) | 冻结生成策略，通过噪声空间 RL 优化 |
| [MoDex](https://arxiv.org/abs/2606.05407) | 结合 object-centric grasp representation、BC 和 RL |
| [Bidirectional Decoding](https://arxiv.org/abs/2408.17355) | 不重训模型的动作一致性和候选筛选 |
| [ReinFlow](https://arxiv.org/abs/2505.22094) | 直接对 Rectified Flow Policy 进行在线 RL |

**最终结论：** 我认为这个项目最有希望的改进不是“更复杂的 Diffusion Forcing”，而是让 policy 获得更充分的手部与物体状态，让 planner 能够识别危险抓取，再通过少量针对性数据或 RL 学到超过 Teacher 的抓取行为。

在没有当前基线四层成功率、分阶段失败统计和候选 oracle 结果之前，还不能可信地预测哪种方案能达到 50%。但这些诊断实验能够以相对低的成本，把后续需要投入的训练工作缩小到真正的瓶颈上。
