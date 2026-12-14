# 交接说明（2026-12-14）

写给下一次接手的 agent。结论以 [Experiment.md](Experiment.md) 为准，约定和命令以 [AGENTS.md](../../AGENTS.md) 为准。整理之前的交接说明在 [archive/Handoff_20261214.md](archive/Handoff_20261214.md)。

## 1. 现在的状态

- **不再做新的训练**（用户 2026-12-14 定）。最佳系统是 `best.pt` + 估计器 + 手指复位 + 手停住时执行 8 块，不开纠正；配置见 AGENTS 第 5 节。
- **代码已冻结。** 提交的版本是 `ec6c521`；整理前的全部代码在 tag `experiments-full`。权重在 Hugging Face 的 `yqwang12/cis628-world-model-project`（公开）：`best.pt`、估计器、实验 A 的读出头。
- **报告的实验都已跑完**（2026-12-14，全部用 `ec6c521`；结果写在 Experiment.md 4.7 节和 6.16 节，目录见 AGENTS 第 6 节）：
  - 最终评估：2.86，终值 1.91；
  - compute ratio：0.29（官方 planner 在同一块 L4 上 143.6 s）；
  - 三个消融都显著更低；
  - 世界模型排序的两种做法都没有显著提高。
- **冻结之后新加、还没提交的文件**：
  - `assignment/training/planning/slot_goals.py`：录按示范顺序的子目标；
  - `results/`：报告引用的 JSON 和索引；
  - 更新过的 Experiment.md、AGENTS.md、README.md 和本文件。

  由用户提交；它们不改变提交版本里任何已有的代码。

## 2. 还要做的事

1. **留出场景（12 月 15–17 日）。** 导师会给出 `evaluate.py` 的命令。用 `ec6c521` 的代码，把命令里的策略和 agent 换成我们的（`outputs/train/best.pt --kind servo`，`--configs` 同最终评估），跑 seed 0、2、3，交 JSON。跑之前先和用户核对命令。
2. **报告。** 报告写明每个数字背后的命令（`results/README.md` 有命令格式）和 AI 使用说明。

## 3. 工作方式（用户定的）

- 动手之前先和用户确认计划和实现细节，用户说开始才写代码或跑任务；新的分析口径、抽样方式先问。
- 汇报要回答"按现在的证据，能还是不能"，把测到的和推断的分开说。
- 改文档时直接重构，不在失效的内容上加注。
