# 交接说明（2026-12-08 起，2026-12-13 更新）

写给下一次接手的 agent。结论和考虑方向以 [Experiment.md](Experiment.md) 为准，约定和命令以 [AGENTS.md](../../AGENTS.md) 为准。旧的文档在 [archive/](archive/)，后缀 `_20261208`；它们只作背景，不作为计划。

## 1. 现在在哪里

**范围（用户 2026-12-08 定）。** 读完整 proprio 的策略和在它们上做的实验作废；在 baseline 上只用脚本示范微调的结果不当对照；数据重新选。只做有理由能提高最终成功率的实验（用户 2026-12-09 定）。

**对照和已有的系统**（官方评估，100 个场景，采样 seed 0，采样噪声 0；没有用户授权不重跑对照）：

| 系统 | 平均峰值 | 权重 | 官方评估 | 带事件记录的评估 |
|---|---|---|---|---|
| baseline（对照） | 1.52 | `checkpoints/policy/df-smwm-c1-sigma04/policy.pt` | `outputs/eval/gcp/n100/baseline-noise0/` | — |
| T1：按格子顺序的示范微调（Experiment 5.2 节） | 1.91 | `outputs/train/ft-slot-10k/policy.pt` | `outputs/eval/gcp/n100/ft-slot-10k-noise0/` | `outputs/diagnosis/gcp/ft-slot-10k/` |
| T1 + C：手停住时执行 8 块（6.3 节） | 2.43 | 同 T1，`--configs` 见 AGENTS 第 6 节 | `outputs/eval/gcp/n100/ft-slot-10k-stuck200-noise0/` | `outputs/diagnosis/gcp/ft-slot-10k-stuck200/`、带 proprio 的 `ft-slot-10k-stuck200-proprio/` |
| B + C：剪掉等待训练，加 C（6.4 节） | 2.60 | `outputs/train/ft-slot-nosettle-10k/policy.pt` | `outputs/eval/gcp/n100/ft-slot-nosettle-10k-stuck200-noise0/` | `outputs/diagnosis/gcp/ft-slot-nosettle-10k-stuck200/` |
| T1 + 对位偏差（Experiment 9.5 节，`--kind align`） | 2.05；加 C 2.37 | `outputs/train/align-vit128-10k/policy.pt` | `outputs/eval/gcp/n100/align-vit128-10k-noise0/`、`…-stuck200-noise0/` | `outputs/diagnosis/gcp/align-vit128-10k-align/`、用真值的 `…-align_truth/` |
| + 学生状态的腕部水平方向标签（10.1 节，`--kind align`） | 2.39；加 C 2.60 | `outputs/train/student-align-10k/policy.pt` | `outputs/eval/gcp/n100/student-align-10k-noise0/`、`…-stuck200-noise0/` | `outputs/diagnosis/gcp/student-align-10k-align/`、`…-align_truth/` |
| `best.pt` + 抓取纠正、放置纠正（方案 3.8，`--kind servo`，估计值） | 2.13 | 同 `best.pt` | `outputs/eval/gcp/n100/servo-a1-noise0/` | 用真值的 `outputs/diagnosis/gcp/servo-a0-truth/` |
| 只做放置纠正（`"grasp_correct": false`） | 2.45 | 同上 | `…/servo-place-noise0/` | — |
| 抓取、放置纠正 + 手指复位（`"open_fingers": true`） | 2.63；加 C **3.04**（现在最好的系统） | 同上 | `…/servo-a1-open-noise0/`、`…/servo-a1-open-stuck200-noise0/` | `outputs/diagnosis/gcp/servo-a1-open/`；用真值的 `servo-a0-open/`，加松手锁定的 `servo-a0-open-hold/` |

`best.pt`：`outputs/train/best.pt`，复制自 `student-align-10k/policy.pt`，官方评估加 `--kind align`。新方法与它同场景配对（AGENTS 第 6 节）。T3（加变化量，1.93，不显著）和 T2（从头训练，1.45）不保留；子目标生成器（`goal_model.py`，`outputs/train/goal-model*/`）的离线验证见 7.2 节。

**已完成的方案**（计划和结果以 Experiment 第 3 章和第 5–10 章为准）：3.1（T1）、3.2（C 有效）、3.3/3.5（子目标输入无效）、3.4（自己成功的片段，第一轮无效）、3.6（对位偏差估计器 `outputs/train/estimator-vit128/`，只用示范训练无显著提高）、3.7 第一轮（`best.pt`）、3.8（测试时纠正，驱动和中间结果在 `outputs/servo/`）。

**方案 3.9 的结果**（2026-12-13，驱动和日志在 `outputs/selftrain/`、`outputs/wmselect/`，`outputs/selftrain/status.log` 记每一步；Experiment 第 12 章）：最好的系统仍是 A1 + 手指复位 + C（3.04）；它的最终评估（300 个场景 × 3 个采样 seed）平均峰值 2.94、平均终值 2.01，在 `outputs/eval/gcp/n300/servo-a1-open-stuck200-noise0/`（Experiment 12.7 节）。
- 2026-12-13 晚的检验（驱动和日志在 `outputs/selfcheck/`）：关掉纠正 3.09（`…/n100/servo-nocorrect-open-stuck200-noise0/`），纠正本身没有贡献；新估计器在它自己闭环的帧上把偏差读成接近 0（闭环记录 `dataset/self-rollouts-self-collected/r1e-check`，回放帧 `dataset/student-frames-self-collected/r1e-check`）；等对准 2.65、先稳住 2.78，都不采用（诊断 `outputs/diagnosis/gcp/servo-nocorrect-settle10/`）。Experiment 12.8–12.10 节。
- 方案 3.10（2026-12-13 晚至 12-14 凌晨，驱动和日志在 `outputs/reapproach/`、`outputs/primitive/`，Experiment 第 13 章）：最好系统仍是关掉纠正的版本（3.09）。"立着的箱子"估计器在 `outputs/train/upright-vit128/`，32 块读出头在 `outputs/train/wm-readout-h32/`；重新接近的四次官方评估在 `outputs/eval/gcp/n100/reapproach-*`（带记录），32 个场景筛选在 `outputs/eval/gcp/n32/`；停住状态的开发记录在 `outputs/diagnosis/gcp/reapproach-stall*`；候选检验的结果在 `outputs/primitive/*-branch*.json`；三条视频在 `outputs/eval/gcp/videos/reapproach-first-lock/`。
- 2026-12-14 凌晨（Experiment 13.6–13.10 节；驱动在 `outputs/reapproach/`、`outputs/primitive/`，`outputs/selftrain/status.log` 记每一步）：最好系统仍是关掉纠正的版本（3.09）。最好系统带记录重跑在 `outputs/eval/gcp/n100/best-nocorrect-record/`（只作失败统计）；"放低了再松手"、"先抓立着的"的 100 个场景评估在 `outputs/eval/gcp/n100/lower-release-v3-*`、`upright-entry-*`，都无显著差别；32 个场景的筛选在 `outputs/eval/gcp/n32/`（安全检查 `safety-A`、`safetyloss-*`、`safetyhold-*`、`freeze`，高处对准 `prealign`，塔边禁区 `tower-zone`、`tower-zone-b`）；"塔损失"读出头在 `outputs/train/wm-readout-h32-loss/`；离线核对的结果在 `outputs/primitive/gate-audit-*.json`。
- 现在的认识：每条规则都压下了针对的那类失败，但替策略做动作的规则会打乱它的节奏；只限制动作的规则不拖后腿，份额太小。
- 自我训练第一轮（闭环记录 `dataset/self-rollouts-self-collected/r1-servo-stuck/`，渲染帧 `dataset/student-frames-self-collected/r1-servo-stuck-*`）：新估计器 `outputs/train/estimator-r1/` 闭环显著变差（2.15），蒸馏的策略 `outputs/train/self-servo-r1/` 配旧估计器 2.81，都不采用，没做第二轮。
- 世界模型挑候选（`--kind wmselect`，读出头 `outputs/train/wm-readout-h8/`、`wm-readout-h16/`）：四种设置 2.82–3.10，都不显著；仿真器分支检验（`outputs/diagnosis/gcp/wmbranch-v3/`）显示排序有效、瓶颈在候选。
- 评估结果在 `outputs/eval/gcp/n100/` 下的 `servo-r1-*`、`wmselect-*`。

**方案 3.7 第二到五轮**（2026-12-13，都从 `finetune_student.py` 训练，每次执行 1 块的官方评估，与 `best.pt` 配对）：学生状态同时计入腕部高度，都没有超过 `best.pt`。

| 轮 | 做法（Experiment 3.7 节） | 平均峰值 | 权重 | 官方评估 | 带事件记录的评估 | 驱动 |
|---|---|---|---|---|---|---|
| 二 | 从 T1 加对位偏差出发，只有升高的状态学高度（10.3 节） | 2.16 | `outputs/train/rise-5k/` | `outputs/eval/gcp/n100/rise-5k-noise0/` | — | `outputs/rise/` |
| 三 | 从 `best.pt` 出发，升和降都学，50% 学生状态（10.5 节） | 1.82 | `outputs/train/student-height-5k/` | `…/student-height-5k-noise0/` | `outputs/diagnosis/gcp/student-height-5k-align/` | `outputs/height/` |
| 四 | 被压着的状态用 `best.pt` 的动作（10.6 节） | 1.28 | `outputs/train/student-hg-5k/` | `…/student-hg-5k-noise0/` | `outputs/diagnosis/gcp/student-hg-5k-align/` | `outputs/hg/` |
| 五 | 只有升高和接着下降学脚本的标签，其余用 `best.pt` 的动作，闭环帧检查（10.8 节） | 第 3000 步 1.46 | `outputs/train/student-r5-5k/`（第一次启动在第 1000 步停止的在 `student-r5-5k-stopped1000/`） | `…/student-r5-step3000-noise0/` | — | `outputs/r5/`（`status.log`、每次检查的 `gate-*.json`、审计 `audit/`） |

`best.pt` 的失败方式见 Experiment 10.1.3.2 节（停手 43 条、时间用完 37 条；没抬起来的抓取 86% 没对准；塔高之后掉落增加，在塔上方松手时偏离塔顶）。

**现在的状态（2026-12-13 03:40 纽约时间）**：没有正在跑的训练或评估，GPU 空闲。下一步由用户定；每次训练的配置和出发点要先与用户核对，驱动里不按自动规则串联训练（用户 2026-12-13 定）。开发阶段只做每次执行 1 块的官方评估；加 C 的评估、带事件记录的评估和消融留到最后（用户 2026-12-13 定）。12 月 14 日交结果。

**用户不在时**：由 agent 推进，时刻监控任务；发现 bug 或结果不符合预期，先停下分析，决定修正后重跑还是跳过，决定和理由写进文档。新代码要等用户说开始才写。

## 2. 可以用的代码

| 位置 | 内容 |
|---|---|
| [command_memory.py](../../assignment/training/data/command_memory.py) | 合规的记忆：从 0 开始累加自己执行的动作，得到指令目标的变化量；`command_change` 在已有数据上回放 |
| [command_agent.py](../../assignment/training/planning/command_agent.py)、`evaluate.py --kind command` | 带变化量输入的无规划 agent，只读图像 |
| `scripts/test/diagnose_failures.py`、`attempt_outcomes.py`、`failure_modes.py`、`tower_departures.py`、`stage_analysis.py`、`failure_kinds.py`、`grasp_geometry.py`、`chunk_sizes.py` | 带事件记录的评估（另存箱子真值和 proprio），以及每次抓取的结果、失败模式、塔里的箱子怎么离开和稳定峰值、每级的失败、失败种类、没抬起来的原因、预测动作块的大小。Experiment 5.5、6.2、6.3 节的数字由 `stage_analysis.py`、`failure_kinds.py`、`chunk_sizes.py` 算出。`tower_departures.py` 不把回到塔里且最大位移不超过 10 mm 的算作离塔（用户 2026-12-10 定） |
| `scripts/test/memory_probe.py` | 记忆的探针（Experiment 2.3） |
| `collect_rollouts.py`、`self_segments.py`、`finetune_self.py`、`outcomes.py` | 方案 3.4：闭环记录、按放置片段筛选、用片段再训练；抓取结果和稳定塔的判定 |
| `scripted.py` 的 `resume_script` | 从任意状态启动脚本；`order_rule`、`full_grip` 同示范，`commit_radius` 接着下降去抓，`lower_radius` 接着下放（Experiment 9.1 节） |
| `state_variables.py` | 方案 3.6 的候选变量（对位偏差、放置的水平偏差和高度差）、离手最近的箱子、手在图像中的位置 |
| `scripts/test/variable_labels.py`、`variable_probe.py` | 方案 3.6 第 1 步：在闭环记录上用脚本打标签（`--check` 核对标签），探针 |
| `scripts/test/render_student_frames.py` | 方案 3.6 第 2 步：回放闭环记录，渲染 128 px 和 384 px 的帧和变量 |
| `scripts/test/generate_variable_frames.py` | 在仿真器里生成带已知变量的图像；现在不用，只在某些偏差档样本太少时补数据 |
| `goal_model.py --self` | 生成器加上闭环记录里按格子顺序的里程碑 |
| `count_model.py`、`finetune_goal.py`、[subgoal_agent.py](../../assignment/training/planning/subgoal_agent.py)、`evaluate.py --kind subgoal` | 子目标作为策略的条件：计数网络、带子目标输入的微调（`--mode k` 或 `all`，训练帧用交叉拟合的折模型）、测试时从第一帧生成子目标的 agent（带事件记录的评估用 `--variant subgoal`，另存每次决策估计的计数） |
| `estimator.py` | 从图像估计候选变量，四个来源 `cnn128`、`vit128`（世界模型编码器的副本一起训练）、`cnn384`、`crop`；报告误差（按偏差分档、抓取和松手前）和每次决策的用时；`--full` 拟合噪声模型 |
| `finetune_align.py`、[align_agent.py](../../assignment/training/planning/align_agent.py)、`evaluate.py --kind align` | 对位偏差作为策略的输入：只用示范的微调；测试时每次决策用估计器读当前帧的 agent（带事件记录的评估用 `--variant align`，另存每次决策的估计值和真值） |
| `finetune_student.py` | 方案 3.7：示范混入学生状态上脚本的标签；各轮的规则由参数打开（`--rise-rules`、`--student-height`、`--drop-tower-contact`、`--drop-rise-touch`、`--keep-init-pressed`、`--keep-init-near`、`--keep-init-others`、`--high-xy-only`、`--descend-weight`、`--student-fraction`），每次验证另记按学生状态种类的误差 `eval_student_kinds` |
| `scripts/test/closed_loop_gate.py` | 第五轮的闭环帧检查：在 `best.pt` 带事件记录的评估的帧上，按手的阶段、腕部高度和真实对位偏差分组，算一个权重预测的腕部高度变化，与 3.7 节的要求比较（`--final` 另查训练结束时的两项） |
| `scripts/test/policy_divergence.py` | 在一次带事件记录的评估的帧上，比较几个策略预测的高度、横移和手指变化（Experiment 10.7 节） |
| `scripts/test/target_audit.py` | 训练前审计：在闭环帧上找 latent 最近的训练用学生状态和示范帧，得到一个配置会教给策略的目标（`--rules` 是 `StudentLabelData` 规则的 JSON，10.7 节） |
| `scripts/test/align_error_by_group.py`、`scripts/test/rise_leak.py` | 按上面的分组看估计的对位偏差与真值的误差；训练时学生状态的对位偏差输入和碰箱帧的 latent 近邻（10.8.3.1 节） |

## 3. 已有的数据

| 位置 | 内容 | 现在能不能用 |
|---|---|---|
| `dataset/script-demos-slot-self-collected/` | 脚本示范，按格子顺序抓、统一抓法，场景号 640000–643713，训练划分 3000 条、验证划分 300 条；执行噪声同下一行；训练划分在驱动 580.178.04 下录制，验证划分在 580.196.07 下录制，首帧 latent 相差约 0.5% | 能用，3.1 节方案的数据 |
| `dataset/script-demos-self-collected/` | 脚本示范，3000 + 300 条，执行时加 σ 0.01–0.05 的噪声，标签是干净动作，存了 proprio 和执行的动作 | 能用，但脚本的抓取顺序依赖质量，用不用要重新决定 |
| `outputs/diagnosis/pod/bl-rollouts/baseline/` | baseline 策略在 100 个训练场景上的完整闭环记录：事件、箱子真值、抓取几何。在 Runpod 上录的 | 能用，任务 b 用它 |
| `dataset/student-rollouts-self-collected/`、`dataset/student-starts-self-collected/` | 读 proprio 的学生的闭环记录，以及由它派生的数据 | 不用 |

DAgger 数据（`dataset/dagger-self-collected/`）和读 proprio 的学生的抓取帧（`dataset/grasp-frames-self-collected/`）2026-12-13 经用户同意删除，旧脚本 docstring 里的这些路径只是当时的示例。
| `dataset/alignment-frames-self-collected/` | 仿真器里生成的带对位偏差真值的图像，2000 个场景 | 能用 |
| `dataset/self-rollouts-self-collected/{t1-stuck,b-stuck}/` | T1 + C、B + C 在训练场景 650000 起各 1000 条闭环记录：每帧 latent、执行的动作、箱子真值、proprio，以及筛选出的片段 `segments.json` | 能用，方案 3.4、3.6 |
| `dataset/variable-labels-self-collected/` | 闭环记录上脚本给的标签和候选变量；`check-lower-*` 是标签核对 | 能用 |
| `dataset/student-frames-self-collected/` | 回放闭环记录渲染的 128 px 和 384 px 帧 | 能用 |

## 4. 工作方式（用户定的）

- 动手之前先和用户确认计划和实现细节，用户说开始才写代码；新的分析口径、抽样方式先问。
- 有风险的环节提前验证；生成数据先做几百条就检查，没有问题再加量。
- 汇报要回答"按现在的证据，能还是不能"，把测到的和推断的分开说。
- 方法要有自己的创新点，不照搬其他组 12 月 1 日的做法。
- 改文档时直接重构，不在失效的内容上加注；计划被修订时改写计划本身，不打补丁。
