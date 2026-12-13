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

T3（加变化量，1.93，不显著）和 T2（从头训练，1.45）不保留；子目标生成器（`goal_model.py`，`outputs/train/goal-model*/`）的离线验证见 7.2 节。

**正在做：方案 3.4 和 3.6**（计划以 Experiment 3.4–3.6 节为准）。排程见驱动 `outputs/train/self-r1/run.sh`（自我训练和官方评估）、`outputs/pipeline-20261212/run.sh`（打标签、带事件记录的评估、生成器、计数网络、探针、回放渲染）和 `outputs/pipeline-20261212/night2.sh`（带子目标的两种策略训练和评估、四个估计器），各自的 `status.log` 记每一步的起止，同一时间不争抢资源（Experiment 3.6 节"顺序和资源"）：

1. 方案 3.4 第一轮已完成，没有成功（Experiment 8.2 节）：`outputs/train/self-r1/`，每次执行 1 块 1.85（T1 1.91，不显著），加 C 2.00（T1 + C 2.43，显著更低）。原因是片段里的放置比脚本偏得多，筛选没有要求放得准。不保留；下一轮怎么改（例如按松手位置筛选）等用户定。因此方案 3.6 的策略训练只用脚本示范（agent 决定，写在 3.6 节）。
2. 方案 3.6 第 1 步：在闭环记录上用脚本打标签（`dataset/variable-labels-self-collected/`）；训练子目标生成器（只用示范 `outputs/train/goal-demo*/`、示范加闭环记录 `outputs/train/goal-self*/`，各有完整模型和两个交叉拟合的折模型，取在闭环记录验证场景上更准的）和计数网络（`outputs/train/count-model/`）；跑探针（`outputs/diagnosis/gcp/variable-probe/report.json`），子目标有两种给法（计数网络选第几个、四个一起给），探针比较。
3. 方案 3.6 第 2 步：回放渲染学生自己的帧（`dataset/student-frames-self-collected/`），之后训练估计器（`estimator.py`，四个来源一个接一个）。子目标排得靠前时，先训练带子目标的策略（`finetune_goal.py`）。

**最新进展（2026-12-13）。** 估计器选世界模型编码器的副本（`outputs/train/estimator-vit128/`，9.4 节）。带对位偏差的策略只用示范训练时无显著提高（9.5 节）；再混入学生状态上脚本的腕部水平方向标签（方案 3.7，`finetune_student.py`），每次执行 1 块 2.39，比出发点和 T1 显著提高，与 T1 + C 无显著差别，加 C 2.60 与 B + C 相同；提高来自放好后不再停手，对位没有改善（10.1 节）。用户 2026-12-13 定把它记为最好系统：`outputs/train/best.pt`（复制自 `outputs/train/student-align-10k/policy.pt`）。下一步做不带对位偏差的对照（从 T1 出发，同样的学生状态训练）。示范逐帧的候选变量在 `dataset/demo-variables-self-collected/slot-{train,val}/`；驱动在 `outputs/align/run.sh`、`outputs/student/run.sh`、`run2.sh`。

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

## 3. 已有的数据

| 位置 | 内容 | 现在能不能用 |
|---|---|---|
| `dataset/script-demos-slot-self-collected/` | 脚本示范，按格子顺序抓、统一抓法，场景号 640000–643713，训练划分 3000 条、验证划分 300 条；执行噪声同下一行；训练划分在驱动 580.178.04 下录制，验证划分在 580.196.07 下录制，首帧 latent 相差约 0.5% | 能用，3.1 节方案的数据 |
| `dataset/script-demos-self-collected/` | 脚本示范，3000 + 300 条，执行时加 σ 0.01–0.05 的噪声，标签是干净动作，存了 proprio 和执行的动作 | 能用，但脚本的抓取顺序依赖质量，用不用要重新决定 |
| `outputs/diagnosis/pod/bl-rollouts/baseline/` | baseline 策略在 100 个训练场景上的完整闭环记录：事件、箱子真值、抓取几何。在 Runpod 上录的 | 能用，任务 b 用它 |
| `dataset/dagger-self-collected/` | DAgger 数据 | DAgger 暂不考虑 |
| `dataset/student-rollouts-self-collected/`、`dataset/student-starts-self-collected/`、`dataset/dagger-self-collected/round2-expert/`、`dataset/grasp-frames-self-collected/` | 读 proprio 的学生的闭环记录，以及由它派生的数据 | 不用 |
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
