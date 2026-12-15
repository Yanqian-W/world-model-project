# AGENTS.md

本文件写给在本仓库里工作的 agent，场景是在 Google Cloud 的 VM 上训练、评估和整理代码。开始任何任务前先读完本文件。2026-12-14 整理代码之前的版本在 [docs/cn/archive/AGENTS_20261214.md](docs/cn/archive/AGENTS_20261214.md)，那时的全部代码在 git tag `experiments-full`。

## 1. 项目与文档

模拟的 22 关节灵巧手只用两路相机图像，把四个箱子叠到目标区。官方 baseline：冻结的 latent 世界模型、Diffusion Forcing 动作块策略，加一个按视觉子目标挑候选的 planner。

最佳系统由四部分组成：
- 用改过的规则脚本录的示范微调官方学生；
- 从图像估计的对位偏差作为策略输入；
- 学生自己状态上的脚本标签；
- 测试时两条规则：手停住时执行 8 块、手指复位。

| 文档 | 内容 |
|---|---|
| [README.md](README.md) | 项目介绍（英文，面向同行和招聘者）：结果、问题、权重下载和评估命令 |
| [assignment/README.md](assignment/README.md) | 课程作业概览 |
| [assignment/training/README.md](assignment/training/README.md)、[assignment/planning/README.md](assignment/planning/README.md) | 课程官方的训练阶段、planner 接口和基准表 |
| [docs/cn/Pipeline.md](docs/cn/Pipeline.md) | 用户自己记录的课程官方各阶段：输入、输出、数据和 loss。不归档 |
| [docs/cn/System.md](docs/cn/System.md) | 最佳系统每一步的输入、输出、数据和 loss |
| [docs/cn/Experiment.md](docs/cn/Experiment.md) | 实验记录：任务与评估、baseline 为什么失败、最佳系统的演进（每步一节）、抓取和放置纠正及其真值上界、剩下的失败、没有效果的尝试、主要认识。**选择任务前先读它** |
| [docs/cn/Handoff.md](docs/cn/Handoff.md) | 交接：现在的状态、还要做的事。**接着做之前先读它** |
| [docs/cn/archive/](docs/cn/archive/) | 旧文档，文件名带日期后缀。`_20261214` 是整理前的完整实验记录、交接说明和本文件；`_20261208` 是 2026-12-08 重新开始之前的文档（含策略调研和参考文献 `Policy_20261208.md`） |

| 目录 | 内容 |
|---|---|
| `assignment/training/data/` | 课程原有的采集、缓存、teacher、事件标注（`signals.py`）、任务环境（`task.py`），以及：<br>脚本示范（`collect_script.py`，`scripted.py` 的 `order_rule`、`full_grip`；`resume_script` 从任意状态启动脚本，带 `commit_radius` 接着下降、`lower_radius` 接着下放）<br>示范逐帧的真值变量（`demo_variables.py`，定义在 `state_variables.py`）<br>闭环记录（`collect_rollouts.py`）<br>学生状态上的脚本标签（`variable_labels.py`）<br>回放闭环记录渲染估计器的帧（`render_student_frames.py`）<br>自己动作的记忆（`command_memory.py`，从 0 累加，测试时合规）<br>抓取结果和稳定塔的判定（`outcomes.py`）<br>DAgger 的核心代码，用户要求保留：`collect_dagger.py`（学生闭环运行，脚本接管并打标签；`--proprio` 学生读 proprio，只作诊断）、`relabel_dagger.py`、`label_teacher.py` |
| `assignment/training/training/` | 课程原有的世界模型（`jepa.py`）、策略（`policy.py`，`proprio_dim` 默认 0 即发布的策略）、训练脚本，以及：<br>`finetune_policy.py`：从已有权重微调，`--min-placed 4` 只用放满的 episode，`--drop-phase settle` 剪掉示范的等待（剪掉等待训练的策略，只用于采集），`--proprio`、`--command` 加输入（DAgger 用到它的 `command_inputs`、`use_command`）<br>`estimator.py`：估计器，世界模型编码器的副本加 MLP，只读 128 px<br>`finetune_align.py`：对位偏差作为策略输入<br>`finetune_student.py`：示范混入学生状态的腕部水平标签，`best.pt` 由它训练；`--no-align` 是不带对位偏差的对照<br>`wm_readout.py`：想象 latent 上的读出头，世界模型挑候选用<br>`finetune_dagger.py`：DAgger 微调，每个 batch 按比例混合示范和 DAgger 数据 |
| `assignment/training/planning/` | 官方评估 `evaluate.py`，`--kind` 可选：<br>`df`：单采样<br>`goal`：官方 planner<br>`command`：读变化量的策略<br>`align`：读对位偏差的策略（`align_agent.py`）<br>`servo`：最佳系统的 agent，`servo_agent.py`，`open_fingers` 是手指复位；`grasp_correct`、`place_correct` 是抓取和放置纠正（Experiment 第 5 章），默认关闭，最佳系统不开<br>`wmselect`：在 servo 上用世界模型挑候选，`wm_select_agent.py`<br>手停住时执行 8 块在 `agent.py` 的 `LatentPolicyAgent`（`stuck_window`、`stuck_radius`、`stuck_execute`）。`slot_goals.py` 按示范的顺序（格子顺序、统一抓法）录子目标，格式同 `goals.py`，给官方 planner 用在我们的策略上。`proprio_agent.py` 只给 DAgger 采集用。<br>`--record` 另存每条 episode 的真值、proprio、执行的动作、每步的放置数、agent 的 `end()` 数组和事件，放在 `<out-dir>/record/<报告名>/episodes/`，不改变 episode 和报告 |
| `scripts/analysis/` | 读 `--record` 记录的分析工具（运行时 `PYTHONPATH=.:scripts/analysis`）：<br>`attempt_outcomes.py`：每次抓取的结果<br>`failure_modes.py`：没放满的 episode 怎么结束<br>`failure_kinds.py`：所有失败按种类<br>`stage_analysis.py`：每级的抓取、停手、离塔<br>`tower_departures.py`：塔里的箱子怎么离开、稳定峰值<br>`grasp_geometry.py`：没抬起来的原因<br>`render_record.py`：把记录回放成视频<br>`render_states.py`：按记录的关节和箱子位姿逐帧渲染（不重算物理），同一场景的几次运行并排，`results/videos/` 由它渲染<br>`paired_eval.py`：两次官方评估的同场景配对差和标准误<br>`attempt_by_box.py`：读 DAgger 采集的格式，每次抓取按箱子分组 |
| `scripts/` | 课程原有的入口脚本；`replay_demos.py`、`replay_dagger.py`（回放核对示范和 DAgger 数据）、`watch_train.py`（等训练到某一步或出错时退出）；`gcp/env.sh` |
| `results/` | 报告引用的官方评估 JSON（`evaluate.py` 写出的原文件），索引和命令格式见 `results/README.md`；`results/videos/` 是 7 个代表性视频和说明（`README.md` 英文、`README_CN.md` 中文；用户会放到个人主页）。视频的素材由 `outputs/videos-src/run.sh` 在选定场景上带记录评估得到，渲染命令在 `outputs/videos-src/render.sh` |
| `cube_pick/` | MuJoCo 仿真器 |
| `tests/` | 单元测试：`python -m unittest discover -s tests`（先 source 环境脚本）。有 1 个报错与代码无关：`test_recording_v2.CollectorCLI` 把子进程的 `PYTHONPATH` 换成临时目录，而 `.venv` 里没有安装本仓库 |

## 2. 协作约定

- **用中文回复用户**，包括简短的进度通知。仓库里的文档也用中文，README 用英文；代码、命令、标识符保持原样。
- **跟用户说时间一律用纽约时间**（用户 2026-12-12 定）。机器和日志用的是 UTC，要换算：冬令时（EST）是 UTC−5，夏令时（EDT）是 UTC−4。不确定时用 `TZ=America/New_York date` 核对。
- **新的分析口径先和用户确认**。不要自行发明分类、阈值或标签；优先使用仓库已有的信号，例如 `signals.events`。
- **不破坏基线复现**。新的 planner 或策略做成新类、新参数或新脚本，保证官方命令仍能复现基线结果。
- **不同的训练流程用各自的入口文件**（用户 2026-11-22 定）；要复用的类和函数从已有文件导入。
- **汇报和文档里不用自己起的叫法**（用户 2026-11-26 定）。直接说做了什么；用户已经在用的词可以用。
- **方法要有新意、讲得成故事**（用户 2026-11-26 定）。手写规则只作对照和上界；其他组的做法可以作对照，不照搬；提方案时说明与最接近的近期工作有什么不同，引用核对过的 2024 年以后的文献。
- **测试时 agent 只读两路相机图像**（课程 TA 的答复）。不能调用 `env.proprio()` 或读任何仿真器状态；proprio 和特权状态只用于训练。自己执行过的动作可以作为记忆，但要从 0 开始累加，因为腕部指令目标的绝对值泄露了第一个箱子的位置。
- **评分要求允许改什么**：可以改 `evaluate.py` 构造 agent 的方式（agent 的类、参数、读哪些文件），不能改场景、seed、episode 长度（1795 步）、目标箱子数（4）和指标（`max_placed`）。可以提高相机分辨率，但处理更大图像的时间计入 agent 的用时；最佳系统只用 128 px。
- **代码冻结和留出场景**（导师 2026-12 通知，用户转述）：
  - 最终代码在 2026-12-14 提交（commit hash），只评这个版本。
  - 12 月 15 日导师公布 100 个留出场景的 `evaluate.py` 命令、它们的 `goals.npz` 和 baseline planner 在其上的分数；12 月 17 日前用冻结的代码在这些场景上跑 seed 0、2、3，交 JSON。
  - 性能分和前三名的加分按留出场景算：Δ = 留出场景上的平均峰值 − baseline planner 在留出场景上的分数；agent 用时不超过同一块 GPU 上 baseline planner 的 3 倍。
  - 300 个验证场景只用于开发，结果写在报告的 Official results 里。
  - 留出场景不是代码里的 test 划分。
  - 最终系统不能依赖为评估场景渲染的子目标。
- **评估一律用官方脚本 `evaluate.py`**（用户 2026-12-08 定）。要做失败分析时加 `--record`，开发用的检验也默认带记录（用户 2026-12-13 定）。开发阶段用 `--scenes 100 --sample-seeds 0`；最终评估用 `--scenes 300 --sample-seeds 0 2 3`。新方法与已有的对照同场景配对。
- **没有用户授权，永远不重跑对照**（用户 2026-12-10 定）。换驱动、换机器之后，新方法照样与已有的对照结果配对。
- **探针、估计器这类离线拟合默认只用 1 个随机种子**（用户 2026-12-08 定）。
- **结论要注明样本量，以及是否成对比较**。15–30 条 episode 的结果只能说明现象存在。
- **任何训练、评估、检验都先汇报配置和预计耗时，等用户批准再跑**；驱动脚本一次只排已批准的一项，不按规则自动串联。不确定或有代价的操作（下载大数据、长时间占 GPU、删除文件、安装软件）先问用户。
- **代码保持简洁，错误优先暴露**。不写防御性代码和 fallback：不用 `try/except` 吞掉异常，不用 `x or 默认值` 掩盖本应存在的输入，不自动退回 CPU。输入不对时显式 `raise`。可以保留的分支只有两种：断点续跑时跳过已完成的项；语义上本来就可能为空的情况（要在 docstring 里写明）。
- **文档的写法**（用户 2026-11-23、12-10、12-12 定）：
  - 按现在的理解写，不按时间写。
  - 结果表列出 ≥1、≥2、≥3、4、平均峰值和平均终值，比例写百分数或具体数字。
  - 不留占位符，没出来的结果就不写。
  - 文档里不出现机器差异、逐条 episode 的结果、命令和输出目录；这些放在本文件或驱动脚本里。
  - 实验记录的结构见 Experiment.md 开头。整体重来时，旧文档加日期后缀移到 `docs/cn/archive/`。

## 3. 运行环境（Google Cloud VM）

| 项目 | 情况 |
|---|---|
| 仓库 | `/data/cis628/world-model`，在持久盘 `/data` 上，换 VM 后保留 |
| GPU | 1 × NVIDIA L4，23 GB，驱动 580.196.07（只装了计算部分），CUDA 13.0，支持 bf16。NVIDIA 驱动包和内核元包都用 `apt-mark hold` 锁住，自动更新不会升级它们 |
| CPU、内存 | 16 核，62 GB |
| Python | `.venv` 的解释器是用 uv 装在 `~/.local/share/uv/python/` 的 CPython 3.12.3；包与锁定版本一致。`.venv/bin/activate` 里是旧机器的路径，不要用它。换 VM 后用户目录不保留，要重新装这个解释器 |
| 渲染 | 驱动没有 EGL 部分。同版本驱动的 EGL 部分从 Ubuntu 的 .deb 解出，放在 `/data/cis628/nvidia-gl-580.196.07/`，每帧约 5 ms；它必须与内核模块的版本完全一致，换 VM 或驱动后先核对，再改 `scripts/gcp/env.sh` |
| 耗时 | 策略微调每秒 4.5 步（1 万步 42 分钟，显存约 7.7 GB）；100 个场景的官方评估，8 个进程，约 13–15 分钟；最佳系统 300 个场景 × 3 个 seed 约 2 小时。都受 GPU 限制，一次只跑一个 GPU 任务 |

**每次开新 shell 后先运行**（设置 `MUJOCO_GL=egl`、指向上面的 EGL、把 `.venv/bin` 加进 PATH；驱动版本不符时报错）：

```bash
cd /data/cis628/world-model
source scripts/gcp/env.sh
```

## 4. 数据与权重

官方（Hugging Face 公开下载，见 [assignment/training/README.md](assignment/training/README.md)）：

```
checkpoints/jepa/smwm-c3/model.pt                 世界模型（最佳系统用它的编码器）
checkpoints/policy/df-smwm-c1-sigma04/policy.pt   官方学生策略（示范微调策略的出发点）
dataset/goals/scripted-val300-every80/goals.npz   300 个验证场景的子目标（只给官方 planner）
dataset/goals/slot-val100-every80/goals.npz       自己录的：前 100 个验证场景按示范顺序的子目标（slot_goals.py）
dataset/derived/                                  官方示范的缓存和 latent
```

最佳系统的权重（`outputs/` 不进 git）。`best.pt` 和估计器另传到 Hugging Face 的公开仓库 `yqwang12/cis628-world-model-project`，仓库里的路径与本地相同；下载时要点名这两个文件（命令见 README），因为那个仓库里也有一个 `README.md`，整库下载到仓库根目录会覆盖本项目的 README：

```
outputs/train/best.pt                             策略，复制自 outputs/train/student-align-10k/policy.pt；info 里记着估计器路径
outputs/train/estimator-vit128/estimator.pt       估计器（另有 val_predictions.npz、full_predictions.npz：训练对位偏差输入时抽误差用）
outputs/train/ft-slot-10k/policy.pt               示范微调策略
outputs/train/ft-slot-nosettle-10k/policy.pt      剪掉等待训练的策略，只用于采集闭环记录
outputs/train/align-vit128-10k/policy.pt          对位偏差策略（最终策略的出发点）
outputs/train/wm-readout-h8/heads.pt              世界模型挑候选的读出头（报告的实验 A）
```

主线的数据（`dataset/` 下，目录名带 `-self-collected`）：

| 目录 | 内容 |
|---|---|
| `script-demos-slot-self-collected/{train,val}` | 脚本示范，场景号 640000 起，3000 + 300 条 |
| `demo-variables-self-collected/slot-{train,val}` | 示范逐帧的真值变量 |
| `self-rollouts-self-collected/{t1-stuck,b-stuck}` | 示范微调策略、剪掉等待训练的策略各加手停住时执行 8 块的闭环记录，场景号 650000 起，各 1000 条 |
| `variable-labels-self-collected/{t1-stuck,b-stuck}` | 学生状态上的脚本标签 |
| `student-frames-self-collected/{t1-stuck,b-stuck}-{train,val,full}` | 估计器的帧（旧的渲染里另有 384 px 的帧，现在的代码不再用） |

其余的 `dataset/` 目录和 `outputs/` 下的权重属于没有效果的尝试，对应的代码在 tag `experiments-full`。已用过的场景号：600000–643713、650000–651236、660000 起、670000 起、680000 起、685000 起、690000 起、699000（整理代码时的检验）；新的采集换一段没用过的。

## 5. 常用命令

都在仓库根目录执行，并已 `source scripts/gcp/env.sh`。务必传 `--out-dir`，否则输出会写到 `checkpoints/` 下。

**最佳系统的官方评估**（开发阶段 100 个场景；最终评估把 `--scenes 300 --sample-seeds 0 2 3`）：

```bash
python -m assignment.training.planning.evaluate outputs/train/best.pt --kind servo \
  --world-model checkpoints/jepa/smwm-c3/model.pt --scenes 100 --sample-seeds 0 --gpus 0 --workers 8 \
  --configs '{"generate":16,"execute":1,"noise":0,"open_fingers":true,"stuck_window":200,"stuck_radius":0.01,"stuck_execute":8}' \
  --out-dir outputs/eval/gcp/n100/<名字>
```

- 消融：去掉手停住时执行 8 块，删掉三个 `stuck_*`；去掉手指复位，把 `open_fingers` 设为 false；换策略，把 `outputs/train/best.pt` 换成其他带对位偏差输入的权重。
- 抓取和放置纠正（Experiment 第 5 章）：`--configs` 再加 `"grasp_correct":true,"place_correct":true`。
- 世界模型挑候选（报告的实验 A）：`--kind wmselect`，`--configs` 再加 `"heads":"outputs/train/wm-readout-h8/heads.pt","candidates":16,"select_noise":1.0`。
- 官方 planner：`--kind goal --goals dataset/goals/scripted-val300-every80/goals.npz --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}'`，策略用 `checkpoints/policy/df-smwm-c1-sigma04/policy.pt`。用在示范微调策略上时，子目标换成 `python -m assignment.training.planning.slot_goals --out dataset/goals/slot-val100-every80 --scenes 100 --every 80` 录的。
- 报告用到的评估和它们的驱动：`outputs/final/run.sh`、`run2.sh`（每项一行记在 `outputs/final/status.log`）；报告引用的 JSON 拷在仓库的 `results/` 里，索引见 `results/README.md`。
- 失败分析：评估加 `--record`，再在 `<out-dir>/record/<报告名>` 上运行 `PYTHONPATH=.:scripts/analysis python scripts/analysis/<工具>.py`。
- 配对比较：`python scripts/analysis/paired_eval.py <对照目录> <新目录>`。

**从头复现最佳系统**（[docs/cn/System.md](docs/cn/System.md) 的第 1–7 步）：

```bash
D=dataset/script-demos-slot-self-collected; V=dataset/demo-variables-self-collected
R=dataset/self-rollouts-self-collected; L=dataset/variable-labels-self-collected; T=dataset/student-frames-self-collected
CFG='{"generate":16,"execute":1,"noise":0,"stuck_window":200,"stuck_radius":0.01,"stuck_execute":8}'
# 1 脚本示范和真值变量
python -m assignment.training.data.collect_script --out $D/train --split train --start-seed 640000 --scenes 3000 --workers 8 --order-rule slot --full-grip
python -m assignment.training.data.collect_script --out $D/val --split val --start-seed 640000 --scenes 300 --workers 8 --order-rule slot --full-grip
python -m assignment.training.data.demo_variables --data $D/train --out $V/slot-train --min-placed 4 --workers 12
python -m assignment.training.data.demo_variables --data $D/val --out $V/slot-val --min-placed 4 --workers 12
# 2 示范微调策略，以及只用于采集的剪掉等待训练的策略
python -m assignment.training.training.finetune_policy --init checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --out outputs/train/ft-slot-10k --data $D/train --val-data $D/val --min-placed 4 --steps 10000
python -m assignment.training.training.finetune_policy --init outputs/train/ft-slot-10k/policy.pt --drop-phase settle \
  --out outputs/train/ft-slot-nosettle-10k --data $D/train --val-data $D/val --min-placed 4 --steps 10000
# 3 闭环记录
python -m assignment.training.data.collect_rollouts --policy outputs/train/ft-slot-10k/policy.pt --config "$CFG" \
  --start-seed 650000 --scenes 1000 --workers 8 --out $R/t1-stuck
python -m assignment.training.data.collect_rollouts --policy outputs/train/ft-slot-nosettle-10k/policy.pt --config "$CFG" \
  --start-seed 650000 --scenes 1000 --workers 8 --out $R/b-stuck
for n in t1-stuck b-stuck; do
  # 4 学生状态的标签
  python -m assignment.training.data.variable_labels --rollouts $R/$n --out $L/$n --every 18 --commit-radius 0.03 --lower-radius 0.03 --workers 12
  # 5 估计器的帧：训练（场景号除以 5 余 1–4）、验证（余 0）、逐帧渲染的验证 episode
  for m in 1 2 3 4; do python -m assignment.training.data.render_student_frames --rollouts $R/$n --out $T/$n-train --seed-mod 5 $m --every 18 --dense 3 --workers 12; done
  python -m assignment.training.data.render_student_frames --rollouts $R/$n --out $T/$n-val --seed-mod 5 0 --every 18 --dense 3 --workers 12
  python -m assignment.training.data.render_student_frames --rollouts $R/$n --out $T/$n-full --seed-mod 5 0 --episodes 25 --every 1 --workers 12
done
python -m assignment.training.training.estimator --out outputs/train/estimator-vit128 \
  --train $T/t1-stuck-train $T/b-stuck-train --val $T/t1-stuck-val $T/b-stuck-val --full $T/t1-stuck-full $T/b-stuck-full \
  --rollouts $R/t1-stuck $R/b-stuck
# 6 对位偏差策略
python -m assignment.training.training.finetune_align --init outputs/train/ft-slot-10k/policy.pt --out outputs/train/align-vit128-10k \
  --data $D/train --val-data $D/val --min-placed 4 --variables $V/slot-train --val-variables $V/slot-val \
  --estimator outputs/train/estimator-vit128/estimator.pt
# 7 最终策略
python -m assignment.training.training.finetune_student --init outputs/train/align-vit128-10k/policy.pt \
  --out outputs/train/student-align-10k --data $D/train --val-data $D/val --min-placed 4 \
  --variables $V/slot-train --val-variables $V/slot-val --student t1-stuck b-stuck
cp outputs/train/student-align-10k/policy.pt outputs/train/best.pt
```

- 微调每 2500 步用 EMA 权重在验证集和训练集的固定 batch 上各算一次 loss 和动作 MSE，记在 `train-log.jsonl` 的 `eval`、`eval_train` 里。
- 驱动脚本的写法：先 source 环境脚本，顺序执行，每一项结束往 `status.log` 写一行。

## 6. 评估协议与现在的结果

- **对比用相同的场景和 seed 成对进行** GCP 上同一设置连跑两次，逐条结果不同（首次放置的控制步会差几步），配对差的标准误已经包含这部分变化。换了 GPU、精度或 torch 版本，逐条结果会变；导师发布的逐条日志也不能配对。
- **主指标**是 `max_placed`，即 episode 内目标区连通堆叠数的峰值，不去抖。同时报告 ≥1 到 4 的比例和平均终值。100 个场景时，配对差的标准误约 0.11–0.14；300 个场景 × 3 个 seed 时约 0.05。
- **对照**（100 个场景，采样 seed 0）：
  - 官方学生 `outputs/eval/gcp/n100/baseline/`，1.24；
  - 采样噪声 0 `…/baseline-noise0/`，1.52；
  - 官方 planner `…/final-baseline-planner/`，1.44，每条 episode 的 agent 用时 143.6 s（compute ratio 的分母）。
- **最佳系统**（用户 2026-12-13 定）：最终策略（`best.pt`）+ 估计器 + 手指复位 + 手停住时执行 8 块，配置见第 5 节。
  - 最终评估（300 个场景 × 3 个 seed，代码 `ec6c521`）：平均峰值 2.86、终值 1.91，agent 用时 42.2 s，在 `outputs/eval/gcp/n300/final-best/`（带记录）。
  - 100 个场景 3.09，在 `outputs/eval/gcp/n100/servo-nocorrect-open-stuck200-noise0/`。这是代码整理前的运行，配置里另有 `"grasp_correct":false,"place_correct":false`；现在这两个开关默认就是关的，行为相同。新方法与它配对。
  - 带记录的重跑 2.96，在 `…/best-nocorrect-record/`，只作失败统计。
- **最佳系统 + 抓取和放置纠正**（Experiment 第 5 章）：
  - 100 个场景 3.04，在 `…/servo-a1-open-stuck200-noise0/`；300 个场景 × 3 个 seed 2.94，在 `outputs/eval/gcp/n300/servo-a1-open-stuck200-noise0/`。这两次运行时纠正默认开着，所以 JSON 的配置里没有这两个开关；用现在的代码重跑要显式传 true。
  - 纠正读真值的上界（最终策略 + 手指复位 + 纠正，不加手停住时执行 8 块，带记录，只作诊断）在 `outputs/diagnosis/gcp/servo-a0-open/`，读估计值的对照在 `…/servo-a1-open/`；这是整理前诊断脚本的格式，代码在 tag `experiments-full`。
  - 手压在高箱子顶上的回放视频（同一场景两次对照，按记录摆放关节和箱子位姿）在 `outputs/diagnosis/gcp/pressed-video/`。
- **消融**（100 个场景，与 3.09 配对，都在 `outputs/eval/gcp/n100/`）：

  | 去掉 | 平均峰值 | 目录 |
  |---|---|---|
  | 手停住时执行 8 块 | 2.71 | `final-no-stall-rule` |
  | 手指复位 | 2.60 | `student-align-10k-stuck200-noise0` |
  | 学生状态的标签 | 2.70 | `final-nostudent` |

- **实验 A**（100 个场景）：

  | 运行 | 平均峰值 | 目录 |
  |---|---|---|
  | 最佳系统 + 读出头打分 | 2.97 | `final-wmselect16` |
  | 示范微调策略 + 官方 planner，按示范顺序的子目标 | 1.95 | `final-demo-tuned-planner-slotgoals` |
  | 示范微调策略无规划，噪声 1 | 1.70 | `final-demo-tuned-noise1` |

- **演进阶梯上各步的官方评估**（都在 `outputs/eval/gcp/n100/`）：

  | 步 | 目录 |
  |---|---|
  | 示范微调策略 | `ft-slot-10k-noise0` |
  | 示范微调策略 + 手停住时执行 8 块 | `ft-slot-10k-stuck200-noise0` |
  | 对位偏差 | `align-vit128-10k-noise0`、`…-stuck200-noise0` |
  | 最终策略 | `student-align-10k-noise0`、`…-stuck200-noise0` |
  | 不带对位偏差的对照 | `student-noalign-10k-noise0` |
  | 纠正加手指复位、不加手停住时执行 8 块 | `servo-a1-open-noise0` |
  | 开发时的世界模型挑候选 | `wmselect-*` |

- **整理后的代码与整理前等价**（2026-12-14 核对）：同样的帧送给新旧 agent，2 条 episode 718 次决策（servo）和 1 条 352 次决策（wmselect）的动作逐位相同；`finetune_student.py` 统计出的学生状态数与 `best.pt` 记录的相同。
- **加回抓取和放置纠正后再核对**（2026-12-14 晚）：不开纠正时，上面同样的 3 条记录（tag 的代码录的）送给新 agent，servo 和 wmselect 的动作仍逐位相同；开纠正时，用 tag 的代码重录 3 条 episode，1077 次决策（抓取纠正生效 94 次、放置纠正 78 次）的动作也逐位相同。
- **官方峰值不去抖**：掉落的箱子碰到塔 1 个控制步也计入。稳定峰值由 `tower_departures.py` 从带记录的评估算出，只作分析。

## 7. 长时间任务

- 用 `nohup ... > 日志 2>&1 < /dev/null &` 在后台运行，日志放在对应的 `outputs/` 目录里。
- 停止进程时**按 PID 停止**，不要用 `pkill -f <字符串>`：执行命令的 shell 命令行里如果也含有这个字符串，会把 shell 自己一起杀掉。
- 判断进程是否卡住，先看输出文件的修改时间和进程状态，不要只看日志里的 `done`。
- 训练要定期保存 checkpoint（现有训练脚本已经会保存）。

## 8. Git

- 远程 `origin` 是 `https://github.com/Yanqian-W/world-model-project`，分支是 `main`。tag `experiments-full`（commit 8fd4ed7）是整理代码之前的全部代码。
- **提交（commit）和推送（push）都由用户来做，agent 不运行 `git commit`、`git push`** 改动留在工作区，做完后告诉用户改了哪些文件；用户要求时可以替他拟 commit message（英文，与现有风格一致）。
- 交给用户提交之前，跑相关的测试，或做一次最小规模的运行验证。
- 不应进入提交的内容：`outputs/`、`dataset/`、`checkpoints/`、`.venv/`（都已被忽略），以及任何 token、密钥或凭据。

## 9. 已知问题

- 实际放置数（`info['placed']`）不包含正被手接触的箱子，所以手扶着塔时计数会暂时下降。
- 构造一次脚本控制器（`ScriptedStackPolicy`）会读两个标定文件；不要在循环里反复构造，否则进程大部分时间在等读盘。
- 脚本示范采集时 worker 偶尔会卡住（主线程占满一个核、不再写文件），原因没有查明；停掉后用同一条命令续跑，已有的 episode 会跳过。
- `estimator.py` 用 one-cycle 学习率，`--steps` 太小（如 20）时会除零；检验时至少用 100 步。
