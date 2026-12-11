# 交接说明（2026-12-08 起，2026-12-11 更新）

写给下一次接手的 agent。结论和考虑方向以 [Experiment.md](Experiment.md) 为准，约定和命令以 [AGENTS.md](../../AGENTS.md) 为准。旧的文档在 [archive/](archive/)，后缀 `_20261208`；它们只作背景，不作为计划。

## 1. 现在在哪里

- 2026-12-08 重新开始，用户定的范围：
  - 评估时读完整 proprio 的策略和在它们上做的实验作废；
  - 在 baseline 上只用脚本示范微调的结果作废，不再拿它当对照；
  - DAgger 暂不考虑；
  - 数据重新选。
- 新方法只和 GCP 上跑过的 baseline 配对比较：100 个场景、采样 seed 0、无规划；现在的对照是采样噪声 0 的结果（1.52，`outputs/eval/gcp/n100/baseline-noise0/`）。没有用户授权不重跑对照，换驱动、换机器也不重跑；最后整理报告时再请示（用户 2026-12-10 定）。
- 已完成 Experiment 实验 1（baseline 的数据、按箱子看失败、采样噪声）和 5.1 节（固定顺序和抓法后的脚本）。用户已定：评估都用采样噪声 0（`"noise": 0`），新示范的专家用按格子顺序（`--order-rule slot`）加统一抓法（`--full-grip`）。
- 方案在 Experiment 3.1 节，用户 2026-12-09 批准：T1、T2、T3 三组一个接一个做，有效的改动保留，无效的记进 Experiment 2.4 节并去掉。用到的代码：
  - `collect_script.py --order-rule slot --full-grip`；
  - `finetune_policy.py` 的 `--min-placed 4`（只用放满的 episode）、`--scratch`（从头训练，配置和归一化沿用 `--init`，EMA 按 `train_policy.py` 预热）、`--command`（25 维指令目标变化量输入，评估用 `--kind command`）。
- 示范已采完（2026-12-10）：`dataset/script-demos-slot-self-collected/`，训练划分 3000 条、验证划分 300 条，放满 4 个的比例分别是 94.3%、94.7%；回放 6 条，位姿、放置数与记录一致。
- 方案 3.1 的三组都已完成（2026-12-10，Experiment 5.2–5.4 节），都与对照配对，100 个场景、采样噪声 0：
  - T1：从 baseline 微调，1.52 → 1.91，显著，保留。权重 `outputs/train/ft-slot-10k/policy.pt`，评估 `outputs/eval/gcp/n100/ft-slot-10k-noise0/`。
  - T2：从头训练，1.45，比 T1 显著更低，去掉。`outputs/train/scratch-slot-50k/`，评估 `outputs/eval/gcp/n100/scratch-slot-50k-noise0/`。
  - T3：从 T1 继续训练，加指令目标变化量，1.93，与 T1 差别不显著；按规则本应选它，用户决定不保留（变化量只靠示范学不会，等用学生自己状态的数据时再加），**之后从 T1 出发**。权重 `outputs/train/t3-command-10k/policy.pt`（评估要 `--kind command`），评估 `outputs/eval/gcp/n100/t3-command-10k-noise0/`。
- T1、T3 的失败分析（Experiment 5.5 节）：带事件记录和箱子真值的评估在 `outputs/diagnosis/gcp/t3-command-10k/`（`--variant command`）和 `outputs/diagnosis/gcp/ft-slot-10k/`，离塔分类在各自的 `tower_departures.json`。A（一次执行 2、4、8 块）都没有提高（Experiment 6.1 节）。结论是第 2 个往塔上放时水平偏了而掉落，放稳 2 个后有一半 episode 停手；放好的箱子很少被碰掉；官方峰值里有短暂计数。
- 方案 3.2（不让学生停在示范的等待里）用户 2026-12-10 批准：先做 A（T3 一次执行 2、4、8 块，只评估，输出 `outputs/eval/gcp/n100/t3-command-10k-execute<k>-noise0/`，驱动在 `outputs/eval/gcp/n100/t3-execute/`），再做 B（训练时剪掉示范的 settle 阶段，从 T1 继续训练 1 万步）。A 没有提高；做 B 之前先在 T3 执行 8 块上跑带事件记录的评估（`outputs/diagnosis/gcp/t3-command-10k-execute8/`），看停手是否减少，再由用户决定做不做 B。执行 8 块时放好后的停手几乎消失，但抓取变差（Experiment 6.1 节）。B（`outputs/train/ft-slot-nosettle-10k/`，评估 `outputs/eval/gcp/n100/ft-slot-nosettle-10k-noise0/`）1.91 → 1.65，显著更低，去掉（Experiment 6.2 节）。C（T1 只在手停住时一次执行 8 块，`LatentPolicyAgent` 的新参数 `stuck_window`、`stuck_radius`、`stuck_execute`，经官方 `evaluate.py --configs` 传入 `{"generate":16,"execute":1,"noise":0,"stuck_window":200,"stuck_radius":0.01,"stuck_execute":8}`；评估 `outputs/eval/gcp/n100/ft-slot-10k-stuck200-noise0/`，带事件记录 `outputs/diagnosis/gcp/ft-slot-10k-stuck200/`）1.91 → 2.43，显著，保留（Experiment 6.3 节）。**现在最好的系统是 T1 + C**；训练新模块仍从 T1 出发。这部分 agent 代码还没有提交。
- 方案 3.3（子目标作为策略的输入，再用自己的成功再训练）用户 2026-12-11 认可：先做子目标输入，再做用自己的成功再训练。测试时策略能否读子目标图像，用户在向 TA 确认，确认前不动手。做方案前的离线探针 `scripts/test/goal_probe.py`（Experiment 7.1 节），结果 `outputs/diagnosis/gcp/goal-probe/goal_probe.json`；用到的不加噪声的脚本运行在 `dataset/script-clean-slot-self-collected/`（`demo-val`：新示范验证划分的 300 个场景；`eval-val`：评估的 100 个场景）。之后的每个新模块都从当前最好的模型继续训练，与它配对，平均峰值高的成为新的最好模型（用户 2026-12-10 定）。
- 用户 2026-12-09 定：只做有理由能提高最终成功率的实验，不再做优先级低的对照；只是在几种设计里选一种的实验（例如选抓取顺序），先报告，由用户决定做不做。
- 每一步做完向用户汇报，批准后再做下一步。训练开始前先告诉用户预计耗时。

## 2. 可以用的代码

| 位置 | 内容 |
|---|---|
| [command_memory.py](../../assignment/training/data/command_memory.py) | 合规的记忆：从 0 开始累加自己执行的动作，得到指令目标的变化量；`command_change` 在已有数据上回放 |
| [command_agent.py](../../assignment/training/planning/command_agent.py)、`evaluate.py --kind command` | 带变化量输入的无规划 agent，只读图像 |
| `scripts/test/diagnose_failures.py`、`attempt_outcomes.py`、`failure_modes.py`、`tower_departures.py`、`attempt_geometry.py` | 带事件记录的评估（另存箱子真值），以及每次抓取的结果、失败模式、塔里的箱子怎么离开和稳定峰值、抓取时手的几何。前四个 2026-12-10 在 GCP 上跑过（T3）。`tower_departures.py` 不把回到塔里且最大位移不超过 10 mm 的算作离塔（用户 2026-12-10 定） |
| `scripts/test/memory_probe.py` | 记忆的探针（Experiment 2.3） |

## 3. 已有的数据

| 位置 | 内容 | 现在能不能用 |
|---|---|---|
| `dataset/script-demos-slot-self-collected/` | 脚本示范，按格子顺序抓、统一抓法，场景号 640000–643713，训练划分 3000 条、验证划分 300 条；执行噪声同下一行；训练划分在驱动 580.178.04 下录制，验证划分在 580.196.07 下录制，首帧 latent 相差约 0.5% | 能用，3.1 节方案的数据 |
| `dataset/script-demos-self-collected/` | 脚本示范，3000 + 300 条，执行时加 σ 0.01–0.05 的噪声，标签是干净动作，存了 proprio 和执行的动作 | 能用，但脚本的抓取顺序依赖质量，用不用要重新决定 |
| `outputs/diagnosis/pod/bl-rollouts/baseline/` | baseline 策略在 100 个训练场景上的完整闭环记录：事件、箱子真值、抓取几何。在 Runpod 上录的 | 能用，任务 b 用它 |
| `dataset/dagger-self-collected/` | DAgger 数据 | DAgger 暂不考虑 |
| `dataset/student-rollouts-self-collected/`、`dataset/student-starts-self-collected/`、`dataset/dagger-self-collected/round2-expert/`、`dataset/grasp-frames-self-collected/` | 读 proprio 的学生的闭环记录，以及由它派生的数据 | 不用 |
| `dataset/alignment-frames-self-collected/` | 仿真器里生成的带对位偏差真值的图像，2000 个场景 | 能用 |

## 4. 工作方式（用户定的）

- 动手之前先和用户确认计划和实现细节；新的分析口径、抽样方式先问。
- 有风险的环节提前验证；生成数据先做几百条就检查，没有问题再加量。
- 汇报要回答"按现在的证据，能还是不能"，把测到的和推断的分开说。
- 方法要有自己的创新点，不照搬其他组 12 月 1 日的做法。
- 改文档时直接重构，不在失效的内容上加注。
