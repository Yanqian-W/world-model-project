# AGENTS.md

本文件写给在本仓库里工作的 agent，主要场景是在 Runpod Pod 上编写训练代码、训练、评估和提交代码。开始任何任务前先读完本文件。

## 1. 项目与文档

模拟的 22 关节灵巧手只用两路相机图像，把四个箱子叠到目标区。基线方案是：冻结的 latent 世界模型和 Diffusion Forcing 动作块策略，加一个按视觉子目标挑选候选动作的 planner。

| 文档 | 内容 |
|---|---|
| [README.md](README.md)、[assignment/README.md](assignment/README.md) | 项目和课程作业概览 |
| [assignment/training/README.md](assignment/training/README.md) | 五个训练阶段的官方命令和 Hugging Face 产物 |
| [assignment/planning/README.md](assignment/planning/README.md) | planner 接口（`reset`、`step`）和官方基准表 |
| [docs/cn/Pipeline.md](docs/cn/Pipeline.md) | 各阶段模块的输入、输出、数据来源和 loss |
| [docs/cn/Analysis.md](docs/cn/Analysis.md) | 背景：三层策略、官方结果、baseline planner 的子目标规则和失败方式、评估协议。不写实验结论 |
| [docs/cn/Experiment.md](docs/cn/Experiment.md) | 实验记录。**第 2 节是当前结论、实验目录和下一步，选择任务前先读它**；之后每个实验一章（目的、配置、结果、结论） |
| [docs/cn/Policy.md](docs/cn/Policy.md) | 策略算法层面的调研：改进方向、与本项目的关系、参考文献。实验结果不放这里 |
| [docs/cn/Handoff.md](docs/cn/Handoff.md) | 2026-11-21 的交接记录，已被之后的实验取代：其中的章节号、实验字母和 F 编号指向 `docs/cn/archive/` 里的旧文档。现状以 Experiment 第 2 节为准 |

| 目录 | 内容 |
|---|---|
| `assignment/training/data/` | 数据采集、缓存、teacher（`teacher.py`）、事件标注（`signals.py`）、任务环境（`task.py`）、脚本示范采集（`collect_script.py`，标签是脚本的干净动作，同时记录 proprio）、DAgger 采集（`collect_dagger.py`：学生闭环运行，脚本接管并在它到达的状态上打标签；学生带 proprio 输入时加 `--proprio`）、对已采的 DAgger 数据重打标签（`relabel_dagger.py` 用改过的脚本专家，`label_teacher.py` 用 teacher）；`scripted.py` 的 `resume_script` 从任意状态启动脚本，DAgger 采集和脚本接管的诊断都用它；`relative_pose.py` 定义"手与箱子的相对位姿"输入（每个箱子 6 维，共 24 维，读仿真器真值，只作诊断） |
| `assignment/training/training/` | 世界模型（`jepa.py`）、策略（`policy.py`，`proprio_dim` 默认为 0，即发布的策略）、训练和微调脚本；`finetune_policy.py` 从已有权重微调策略，可用脚本示范或原始缓存，可加 proprio 输入；`finetune_dagger.py` 是 DAgger 微调的独立入口，每个 batch 按固定比例混合脚本示范和 DAgger 数据；策略的输入跟随 `--init`，出发点带 proprio（如 `ft-script-proprio`）时训练也带；`--proprio` 给只看图像的出发点新增 proprio 输入（初始化为 0，训练开始时与出发点相同） |
| `assignment/training/planning/` | planner（`agent.py`）、带重新定位和整段打分开关的 planner（`relocalize.py`，开关全关时与 baseline 相同）、官方评估（`evaluate.py`）、子目标生成（`goals.py`）、带 proprio 输入的无规划 agent（`proprio_agent.py`，只能用诊断脚本评估） |
| `cube_pick/` | MuJoCo 仿真器 |
| `scripts/test/` | 诊断工具：`diagnose_failures.py`（带事件记录和视频的评估）、`replay_subgoals.py`（离线复算子目标规则）、`compare_runs.py`（多次运行的同场景配对比较）、`attempt_outcomes.py`（每次抓取尝试的结果：放好、抬起后掉落、没抬起来；`--by-script-order` 按是否抓脚本计划的下一个箱子分组）、`demo_offline_error.py`（策略在脚本示范上的离线预测误差，按脚本阶段分组，Experiment 实验 5）、`demo_coverage.py`（评估运行的每一帧离脚本示范有多远，以及抓取结果和它的关系，Experiment 实验 5）、`diagnosis_agents.py` 和 `sim_branch.py`（掉落后切换见 Experiment 实验 1，teacher 接管和脚本接管见实验 3；仿真器打分实验尚未运行过） |
| `scripts/` | 课程原有的入口脚本，以及以后会反复用的工具：`replay_demos.py`（回放自采的脚本示范，核对与记录是否一致，并录带标注的视频）、`replay_dagger.py`（同样回放 DAgger 数据，另外核对标签并录下标签执行出来的片段）。为某个实验或诊断写的脚本放 `scripts/test/` |
| `scripts/runpod/` | Pod 的开机初始化和环境安装脚本 |
| `tests/` | 单元测试：`python -m unittest discover -s tests -v` |

## 2. 协作约定

- **用中文回复用户**，包括简短的进度通知。仓库里的文档也用中文；代码、命令、标识符保持原样。
- **新的分析口径先和用户确认**。不要自行发明分类、阈值或标签，然后写进脚本、输出或视频。优先使用仓库已有的信号，例如 `signals.events`。
- **不破坏基线复现**。新的 planner 或策略做成新类、新参数或新脚本，保证官方命令仍能复现基线结果。
- **不同的训练流程用各自的入口文件**（用户 2026-11-22 定）。DAgger 微调是 `finetune_dagger.py`，标准微调 `finetune_policy.py` 不为它改动；要复用的类和函数从已有文件导入。
- **代码保持简洁，错误优先暴露**。不写防御性代码和 fallback：不用 `try/except` 吞掉异常或换成默认结果；不用 `x or 默认值` 这类写法掩盖本应存在的输入；不自动退回 CPU 或别的配置；不对不会越界的下标做截断。出了问题就让它直接报错，再去修根因。输入不对时显式 `raise`（例如目录里没有 episode）是应该的。可以保留的分支只有两种：断点续跑时跳过已完成的项；语义上本来就可能为空或不发生的情况（例如没有触发接管的 episode），这种要在 docstring 里写明。
- **结论要注明样本量，以及是否成对比较**。15–30 条 episode 的结果只能说明现象存在，不能当作比例的精确估计。
- 不确定、或有代价的操作（下载上百 GB 数据、长时间占用 GPU、删除文件）先问用户。

## 3. Runpod 环境

| 项目 | 情况 |
|---|---|
| 仓库 | `/workspace/world-model-project`，在 network volume 上，停机后保留 |
| 容器盘 | `/` 下其余部分（apt 包、`~/.bashrc`、`~/.cache`），**停机后清空** |
| GPU | 会更换，开机后用 `nvidia-smi` 确认。2026-11-22 是 1 × RTX 4090，24 GB；做脚本接管（Experiment 实验 3）那段时间用过 1 × H200，144 GB。都原生支持 bf16 |
| CPU | 配额看 `/sys/fs/cgroup/cpu.max`（第一个数除以第二个数）；2026-11-22 的 4090 Pod 是 cgroup v1，没有这个文件，要看 `/sys/fs/cgroup/cpu/cpu.cfs_quota_us` 除以 `cpu.cfs_period_us`：H200 上约 **20 个 vCPU**，4090 上约 10 个。`nproc` 和 `os.cpu_count()` 显示的是宿主机核数，不能用来设进程数 |
| 内存 | 上限看 `/sys/fs/cgroup/memory.max`（cgroup v1 是 `/sys/fs/cgroup/memory/memory.limit_in_bytes`）：H200 上约 234 GB，4090 上约 43 GB |
| 网络 | PyPI 很慢（约 1–2 MB/s），装包用 `uv`；Hugging Face 很快 |
| 环境 | `.venv`：Python 3.12、torch 2.14.0+cu130、mujoco 3.13.0、numpy 2.5.3，与锁定版本一致 |

**每次开机后先运行：**

```bash
cd /workspace/world-model-project
bash scripts/runpod/pod_init.sh    # 补装 libegl1，并在 ~/.bashrc 里设置 MUJOCO_GL=egl、激活 .venv
source ~/.bashrc
```

- 在部署时设置的环境变量，SSH 会话和新 shell 里看不到。所有仿真和渲染命令都要确保有 `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl`。
- `.venv` 损坏或要换新 volume 时，用 `bash scripts/runpod/install_env.sh` 重建。它和 `scripts/setup.sh` 步骤相同，只是用 uv 下载。

## 4. 数据与权重

已下载：

```
checkpoints/jepa/smwm-c3/model.pt                 世界模型（Stage 4 微调后，planner 用这个）
checkpoints/policy/df-smwm-c1-sigma04/policy.pt   学生策略
checkpoints/bc/step-050000.pt                     teacher
dataset/goals/scripted-val300-every80/goals.npz   300 个验证场景的子目标
dataset/derived/jepa-cache-4cube-20k/             原始示范的索引和动作块（6.2 GB，与下一项一起）
dataset/derived/latents-smwm-c3/                  原始示范每一帧的 latent
```

自己采集的数据也放在 `dataset/` 下，目录名带后缀 `-self-collected`，与从 Hugging Face 下载的数据区分：

```
dataset/script-demos-self-collected/train/episodes/<seed>.npz   脚本示范，训练划分（3000 条，2026-11-21 采完，1.2 GB）
dataset/script-demos-self-collected/val/episodes/<seed>.npz     脚本示范，验证划分（300 条，2026-11-21 采完）
dataset/dagger-self-collected/round1/{train,val}/episodes/<seed>.npz   DAgger 第 1 轮（300 个训练场景 + 30 个留出场景，2026-11-22）
dataset/dagger-self-collected/round1-*/                            同一批 episode 换了标签的版本，见第 5 节
dataset/dagger-self-collected/round1-baseline{,-teacher,-teacher-only}/   同样的场景，改由 baseline 策略采集（2026-11-23，不存分支标签用的状态）；后两个是 teacher 打标签和只留 teacher 标签的版本
dataset/dagger-self-collected/pilot/                               2026-11-22 的小规模试跑（24 + 8 个场景），冒烟测试用
```

采集可以断点续跑，已有的 episode 会跳过。DAgger 各轮用的场景：第 1 轮从 `--start-seed 610000` 数起（训练划分和验证划分各自数）；脚本示范用的是 600000–603804。新的一轮换一段没用过的。

按需下载（都在 Hugging Face 上，公开，不需要 token）：

```bash
# 策略训练（Stage 3）和 predictor 微调（Stage 4）用的派生数据，约 13 GB
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset --include "derived/*" "onpolicy-smwm-c3/*"
# Stage 4 微调的起点
hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/pretrain.pt --local-dir checkpoints
# teacher（读特权状态的 MLP，做 DAgger 时用）
hf download YongYong/cis6280-stack-world-models-v2 bc/step-050000.pt --local-dir checkpoints
```

原始 episode 约 190 GB，只有"用 teacher 的干净动作作标签、不限制噪声等级"的重训，或者要取原始数据的 proprio 时才需要。它超过当前 volume 的 94 GB，要先请用户扩容。

`dataset/`、`checkpoints/`、`outputs/` 都被 `.gitignore` 排除。训练和评估的输出统一放在 `outputs/` 下。

## 5. 常用命令

以下都在仓库根目录执行，并已激活 `.venv`、设置好 `MUJOCO_GL=egl`。

**官方评估**（务必传 `--out-dir`，否则会写到 `checkpoints/` 下）：

```bash
# 有子目标的 baseline planner
python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --kind goal \
  --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 30 --target-count 4 --horizon 1795 --sample-seeds 0 \
  --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' \
  --gpus 0 --workers 8 --out-dir outputs/eval/<名字>

# 无规划（单采样）：去掉 --kind 和 --goals，configs 改为 '{"generate":16,"execute":1}'
```

完整基准用 `--scenes 300 --sample-seeds 0 2 3`。

**诊断**（记录事件、验证后的最终计数、逐帧 latent 和带标注的视频）：

```bash
python scripts/test/diagnose_failures.py --scenes 15 --workers 8 --out outputs/diagnosis/pod/<名字>
python scripts/test/diagnose_failures.py --config '{"generate":16,"execute":1}' --scenes 15 --workers 8 --out outputs/diagnosis/pod/<名字>
python scripts/test/replay_subgoals.py --run outputs/diagnosis/pod/<名字>
```

**训练**（官方命令见 [assignment/training/README.md](assignment/training/README.md)，输出放在 `outputs/train/`）：

```bash
# Stage 3 策略
python -m assignment.training.training.train_policy \
  --cache dataset/derived/jepa-cache-4cube-20k --latents dataset/derived/latents-smwm-c3 \
  --out outputs/train/<名字> --context 1 --max-sigma 0.04 --steps 200000

# Stage 4 predictor 微调
python -m assignment.training.training.finetune_onpolicy \
  --data dataset/onpolicy-smwm-c3 --init checkpoints/jepa/smwm-c3/pretrain.pt \
  --goals dataset/goals/scripted-val300-every80/goals.npz --out outputs/train/<名字>
```

策略训练会把全部 latent 和动作放进显存，训练集和验证集各一份，估计共约 9 GB。在 4090 上的训练耗时还没有实测过。

**用脚本示范微调策略**（Experiment 实验 4；4090 上进程数用 8）。三组按 `ft-script`、`ft-script-proprio`、`ft-original` 的顺序做，每组训练完马上评估；**`ft-script` 评估后如果没有明显提升，后两组就不跑了**。

```bash
demos=dataset/script-demos-self-collected
init=checkpoints/policy/df-smwm-c1-sigma04/policy.pt
d=outputs/diagnosis/<机器>/n100      # <机器>：4090 上用 pod，H200 上用 h200

# 1. 采集：验证划分 300 条、训练划分 3000 条，可断点续跑
python -m assignment.training.data.collect_script --out $demos/val --split val --scenes 300 --workers 8
python -m assignment.training.data.collect_script --out $demos/train --split train --scenes 3000 --workers 8

# 2. ft-script：脚本标签，只用图像 latent。默认 3 万步、学习率 1e-4
python -m assignment.training.training.finetune_policy --init $init --out outputs/train/ft-script \
  --data $demos/train --val-data $demos/val
python scripts/test/diagnose_failures.py --policy outputs/train/ft-script/policy.pt \
  --config '{"generate":16,"execute":1}' --scenes 100 --workers 8 --out $d/ft-script
#    与发布策略的无规划结果比较，决定是否继续（见下面的说明）
python scripts/test/compare_runs.py --baseline $d/nogoal --runs $d/ft-script
python scripts/test/attempt_outcomes.py --runs $d/nogoal $d/ft-script

# 3. ft-script-proprio：脚本标签，加 proprio 输入。评估要加 --variant proprio
python -m assignment.training.training.finetune_policy --init $init --out outputs/train/ft-script-proprio \
  --data $demos/train --val-data $demos/val --proprio
python scripts/test/diagnose_failures.py --policy outputs/train/ft-script-proprio/policy.pt --variant proprio \
  --config '{"generate":16,"execute":1}' --scenes 100 --workers 8 --out $d/ft-script-proprio

# 4. ft-original：对照，用原数据微调同样步数，排除"多训练了一会儿"的影响
python -m assignment.training.training.finetune_policy --init $init --out outputs/train/ft-original \
  --cache dataset/derived/jepa-cache-4cube-20k --latents dataset/derived/latents-smwm-c3 --max-sigma 0.04
python scripts/test/diagnose_failures.py --policy outputs/train/ft-original/policy.pt \
  --config '{"generate":16,"execute":1}' --scenes 100 --workers 8 --out $d/ft-original

# 5. 三组都做完后：以 ft-original 为对照做同场景配对，再统计每次抓取尝试的结果
python scripts/test/compare_runs.py --baseline $d/ft-original --runs $d/ft-script $d/ft-script-proprio
python scripts/test/attempt_outcomes.py --runs $d/ft-original $d/ft-script $d/ft-script-proprio
```

- **是否继续的判断**：`ft-script` 与发布策略的无规划结果比较，看平均峰值、放满 4 个的比例和每次抓取放好的比例。4090 上发布策略的结果在 `outputs/diagnosis/pod/n100/nogoal/`（平均峰值 1.13，放满 4 个 1%，每次抓取放好 34%）。先按第 6 节重跑 2–3 个场景：逐条一致就用上面的 `compare_runs.py` 配对，按 Experiment 第 1 节的标准判断是否显著；不一致就按汇总值比较并注明。没有明显提升就停下来向用户汇报，不跑后两组。
- 同一台机器上评估的各组互相之间是同场景配对。
- 长任务按第 7 节放到后台，日志放在 `outputs/train/<名字>/` 下。
- 微调每 2500 步用 EMA 权重在验证集的固定 batch 上算一次 loss 和动作 MSE，记在 `outputs/train/<名字>/train-log.jsonl` 的 `eval` 里（第 0 步是微调前的值）；同样的量在训练集的固定 batch 上也算一次，记在 `eval_train` 里，两者口径相同。每行的 `loss` 是在线权重在随机 batch 上的值，不要拿它和 `eval` 比。每 1 万步存一个权重 `step-0X0000.pt`，最后是 `policy.pt`。`eval_train.val_loss` 还在降而 `eval.val_loss` 回升，说明脚本示范不够，需要加大 `--scenes` 继续采。
- 耗时：4090 上实测，采集时 8 个进程每条约 10 s，3300 条约 75 分钟（不含卡住的时间，见第 9 节），每个进程占约 2–3 GB 显存，所以采集时不能同时训练；微调 16.2 步/秒，3 万步约 31 分钟，显存约 7.4 GB；100 个场景的无规划评估约 7.5 分钟。H200 上实测微调约 17–21 步/秒，仿真每步约 10 ms（4090 那台约 3.5 ms），所以 H200 上采集和评估反而更慢。
- 已按完整规模跑过的：采集（3300 条），`ft-script` 和 `ft-script-proprio` 的微调与评估（Experiment 实验 4，都没有明显提升）。用原数据的对照 `ft-original` 只做过小规模试跑（微调 200–300 步）。

**DAgger**（Experiment 第 4.2 节第 4 步和实验 G）。第 1 轮已做（2026-11-22），学生只看图像时，**在学生状态上加专家标签的做法都使策略变差**（实验 G）；2026-11-23 给学生加上 proprio 输入后，同一批 teacher 标签显著提高（实验 H：从 `ft-script-proprio` 的 1.29 到 2.00）。**后续的学生都带 proprio**；第 2 轮还没做。继续之前先读 Experiment 实验 G、H 和 Analysis 6.12–6.15。下面的命令是只看图像的写法，学生不用 planner，出发点是 `ft-script`；带 proprio 时出发点换成 `outputs/train/ft-script-proprio/policy.pt`，采集加 `--proprio`，评估加 `--variant proprio`，微调命令不变。

```bash
demos=dataset/script-demos-self-collected
data=dataset/dagger-self-collected/round1
init=outputs/train/ft-script/policy.pt
d=outputs/diagnosis/pod/n100

# 1. 采集：当前策略闭环运行。300 个训练场景；另采 30 个验证划分的场景，只用来算 loss
python -m assignment.training.data.collect_dagger --policy $init --out $data/train --split train --start-seed 610000 --scenes 300 --workers 8
python -m assignment.training.data.collect_dagger --policy $init --out $data/val --split val --start-seed 610000 --scenes 30 --workers 8

# 2. 换一种标签（都不用重跑学生，输出格式与采集的相同）
python -m assignment.training.data.label_teacher --data $data/train --out ${data}-teacher/train          # teacher 逐帧打标签
python -m assignment.training.data.relabel_dagger --data $data/train --out ${data}-commit/train --commit-radius 0.05 --settle 31   # 改过的脚本专家
python scripts/test/filter_dagger_labels.py --data $data/train --out ${data}-no-rise/train [--keep branch|takeover|teacher]

# 3. 回放核对：记录和标签是否与仿真器一致，标签把手带到哪里，并录视频
python scripts/replay_dagger.py --data ${data}-commit/val --episodes 20 --compare $data/val --near 0.05 --videos 6 \
  --out outputs/replay/dagger-round1-commit/val

# 4. 微调：DAgger 数据占每个 batch 的一半，另一半是原始脚本示范（用户 2026-11-22 定）
python -m assignment.training.training.finetune_dagger --init $init --out outputs/train/<名字> --data $demos/train --val-data $demos/val \
  --dagger ${data}-teacher/train --dagger-fraction 0.5 --dagger-val ${data}-teacher/val --steps 5000 --save-every 2500

# 5. 评估：无规划，100 个验证场景，与出发点同场景配对
python scripts/test/diagnose_failures.py --policy outputs/train/<名字>/policy.pt --config '{"generate":16,"execute":1}' \
  --scenes 100 --workers 8 --out $d/<名字>-s005000
python scripts/test/compare_runs.py --baseline $d/ft-script --runs $d/<名字>-s005000
python scripts/test/attempt_outcomes.py --runs $d/ft-script $d/<名字>-s005000
```

- **采集**得到两类带标签的帧。接管段：已放置数的峰值连续 `--stall`（默认 500）步没有提高时，控制权真的交给脚本；脚本确认多放好一个箱子、满 `--takeover`（默认 500）步、或自己停下后交还学生；这一段里脚本执行的动作就是标签。分支标签：学生控制的帧里随机取 `--label-fraction`（默认 0.5），存下仿真器状态，episode 结束后从每个状态恢复，让新启动的脚本接着做 16 个动作块。阈值的依据：脚本放一个箱子平均 370 步，90% 分位 447 步。`--stall 100000 --label-fraction 0` 就是带完整记录（动作、proprio、每一步的仿真器记录、事件）的纯学生闭环运行。
- **抓取尝试中的帧不打脚本的标签**（用户 2026-11-22 定）。抓取尝试按 `signals.events`：从 `grasp_attempt` 到箱子离开手。teacher 只看状态，`label_teacher.py` 对学生控制的每一帧都打，只标第一个动作块。
- **新启动的脚本不能直接给学生的状态打标签**（Experiment 实验 6）：它先抬到安全高度、再去计划里的下一个箱子，手在低处的帧全被标成"往上"，手在别的箱子上方的帧被带走。`--commit-radius`（`scripted.resume_script`）让它在手低于复位高度、且在某个箱子抓取位置附近时接着下降；手不低于复位高度却在另一个箱子附近的帧不打标签。只在手低于复位高度时这样做，是因为每条 episode 复位时手都在 0 号箱子正上方，而它通常不是计划的第一个，示范开局都是抬起离开。`--settle 31` 去掉抓取结束后 31 步内的分支帧。这套规则的标签只在留出的 30 条上重打并通过了回放核对，**没有训练过**。
- **存下的状态可以重打标签**：每条 episode 存了每个分支点的仿真器状态（`snap_*`）、每一步的仿真器记录（`truth_*`）和执行的动作。回放是逐位精确的；恢复状态时必须把最近 31 步的仿真器记录一起恢复，脚本靠它判断哪些箱子已经放好（`tests/test_dagger.py`）。
- **第 1 轮的结果**（100 个场景，与 `ft-script` 的 1.30 同场景配对，都是 5 千步）：新启动的脚本 + 接管段 0.09（1 万、2 万步相同）；去掉与示范相反的标签 0.83；只用接管段 1.27；只用分支标签 0.77；teacher + 接管段 0.37；只用 teacher 0.40；学生自己的动作当标签（流程自检，`scripts/test/label_self.py`）1.38。评估结果在 `outputs/diagnosis/pod/n100/dagger-r1-*`，权重和驱动脚本在 `outputs/train/dagger-r1*/`。
- **从 baseline 出发的 2×2**（Experiment 实验 7，2026-11-23，汇报用的版本）：采集策略和四组的出发点都是 baseline 策略，数据是 `round1-baseline-teacher-only`。只用示范 5 千步，只看图像 1.31、加 proprio 1.29；加 teacher 标签 1 万步，只看图像 0.50、加 proprio 1.87（放满 4 个 10%）。权重在 `outputs/train/bl-{demos,demos-proprio,dagger,dagger-proprio}{,-10k}/`，目前最好的无规划策略是 `outputs/train/bl-dagger-proprio-10k/policy.pt`（评估加 `--variant proprio`，100 个场景在 `outputs/diagnosis/pod/n100/bl-dagger-proprio-10k-s010000/`）。驱动脚本和日志在 `outputs/train/bl-2x2/`，闭环记录在 `outputs/diagnosis/pod/bl-rollouts/`。命令是微调加 `--init checkpoints/policy/df-smwm-c1-sigma04/policy.pt --proprio --steps 10000`。
- **学生加 proprio 的预实验**（实验 7 的"预实验"一节，2026-11-23；与 `ft-script-proprio` 的 1.29 同场景配对，5 千步，数据就是上面的 `round1-teacher-only` 和 `round1-teacher`）：只用 teacher 标签 2.00（放满 4 个 11%；1 万步的一组 2.18、16%，与 5 千步差别不显著，权重在 `outputs/train/dagger-r1-teacher-only-proprio-10k/`），teacher 标签加接管段 1.69。权重 `outputs/train/dagger-r1-teacher-only-proprio/policy.pt`、`outputs/train/dagger-r1-teacher-proprio/policy.pt`，评估在 `outputs/diagnosis/pod/n100/dagger-r1-teacher*-proprio-s005000/`。合拢程度的对比（`attempt_geometry.py`）用的 30 个训练场景的纯学生闭环记录在 `outputs/diagnosis/pod/dagger-r1-rollouts/`，命令是采集加 `--stall 100000 --label-fraction 0 --scenes 30`。
- **诊断工具**：`scripts/test/attempt_geometry.py`（每次抓取开始合拢时腕部离抓取位置多远、手指合拢到什么程度）；`scripts/test/commit_radius_check.py`（在存下的学生状态上真的运行"接着下降"的专家，按距离看能否放好）；`scripts/test/teacher_label_probe.py`（从 latent 预测 teacher 标签的探针，可加前几帧）；`scripts/test/latent_state_probe.py`（从单帧 latent 预测腕部位置、手到箱子的偏移、是否持箱、已放置数，Analysis F25）；`scripts/test/relative_pose_probe.py`（同 `teacher_label_probe.py`，输入换成 latent 加相对位姿、proprio 或 teacher 的特权特征；要回放全部 episode，330 条约 7 分钟，结果缓存在输出文件旁，之后每组拟合不到半分钟）；`scripts/test/proprio_probe.py`（在示范的状态和学生的状态上各做一遍：从 latent 读手指的关节位置和指令目标，以及从 latent、proprio 预测专家的动作，线性和 MLP 两种探针）。这几个探针都在 Experiment 实验 5；三个带 `--width` 的脚本用 `--width 0` 得到线性探针，`--cache` 复用另一次运行缓存的输入。`scripts/test/failure_modes.py`（失败模式：逐级的条件成功率、没放满的 episode 怎么结束、没抬起来的抓取是没对准还是合拢不到位、掉落发生在搬运途中还是放置时；后两项要用不接管的闭环记录）。
- 微调日志每 2500 步有四组评估，口径相同：`eval`、`eval_train` 是脚本示范的验证集和训练集；`eval_dagger` 是留出场景上的 DAgger 帧，`eval_dagger_train` 是训练用的。`eval_dagger` 回升而 `eval_dagger_train` 还在降，说明在记样本：第 1 轮里 5 千到 7.5 千步之后就是这样，所以之后都用 5 千步。
- 耗时（4090 实测，8 个进程）：采集每条约 45 s，300 + 30 个场景约 32 分钟；微调 16 步/秒，5 千步约 6 分钟；`label_teacher` 300 条约 7 分钟；`relabel_dagger` 30 条约 3 分钟；`replay_dagger` 20 条（带对比）约 9 分钟。
- 数据：`dataset/dagger-self-collected/` 下，`round1`（原始）、`round1-no-rise*`（去掉相反的标签及其拆分）、`round1-teacher`、`round1-teacher-only`、`round1-self`、`round1-commit`（留出 30 条完整，训练划分只做了 24/300，可续跑）、`pilot`。

## 6. 评估协议与已知情况

- **对比必须在同一环境里成对运行**，baseline 和新方法用相同的场景和 seed。同一个 Pod 上结果逐条可复现；但换了 GPU、精度或 torch 版本，逐条结果会变（与本机 GTX 1650 的结果相比，15 条里有 10 条不同）。本机的诊断结果（`outputs/diagnosis/goal-c16/`）不能和云端逐条比较。导师发布的逐条日志也不能：前 30 个场景里峰值相同的只有 7 条。
- **baseline 不用每次重跑**。30 个场景 × seed 0 的 baseline（带事件记录）在 `outputs/diagnosis/pod/n30/goal-e1/`，与官方评估器在 4090 Pod 上的结果逐条一致，新实验直接和它配对，用 `scripts/test/compare_runs.py --baseline outputs/diagnosis/pod/n30/goal-e1 --runs <新运行>`。100 个场景的 baseline 在 `outputs/diagnosis/pod/n100/goal-e1/`（前 30 条与 n30 相同）。无规划（单采样）策略的 100 个场景在 `outputs/diagnosis/pod/n100/nogoal/`（平均峰值 1.13），评估重训的策略时用它配对；脚本示范微调后的策略（实验 F）在 `outputs/train/ft-script/policy.pt` 和 `outputs/train/ft-script-proprio/policy.pt`，它们的 100 个场景在 `outputs/diagnosis/pod/n100/ft-script/`（平均峰值 1.30）和 `outputs/diagnosis/pod/n100/ft-script-proprio/`（1.29，评估要加 `--variant proprio`）。扩大到 100 或 300 个场景时，在同一个输出目录上加大 `--scenes`，已完成的 episode 会跳过。
- **换 GPU 后，已经写进 Experiment.md 的结果不用重跑**（用户 2026-11-21 定）。换卡后逐条结果会变，但汇总值相差不大：无规划策略 100 个场景的平均峰值，4090 上是 1.13，H200 上是 1.17。新实验直接与文档里已有的汇总值比较；这种比较不是同场景配对，写结论时要注明。Pod 重启后先重跑 2–3 个场景看放置时刻是否与已有结果一致：一致就继续逐条配对，不一致就按汇总值比较。`outputs/diagnosis/pod/` 下是 4090 的结果，H200 的结果在 `outputs/diagnosis/h200/`（无规划的 100 个场景在 `outputs/diagnosis/h200/n100/nogoal/`）。
- **分级评估**（详见 Analysis 第 5 节）：

  | 阶段 | 规模 | 耗时 | 配对差的标准误 |
  |---|---|---|---|
  | 筛选 | 30 场景 × seed 0 | 约 5 分钟 | 约 0.26 |
  | 确认 | 100 场景 × seed 0 | 约 17 分钟 | 约 0.15 |
  | 最终 | 300 场景 × seed 0、2、3 | 约 2.5 小时 | 约 0.05 |

- **资源占用**：baseline planner 的评估是 GPU 密集的，8 个进程时 GPU 利用率约 93%，显存约 8 GB，再加进程也快不了多少。需要在仿真器里大量分支的实验（如仿真器打分）是 CPU 密集的，受约 10 个 vCPU 的限制。
- **主指标**是 `max_placed`，即 episode 内目标区连通堆叠数的峰值。同时报告 ≥1 到 4 的比例；诊断脚本还会给出验证后的最终计数。
- 新的对比实验写进 `docs/cn/Experiment.md`，作为新的一章，分目的、配置、结果、结论四小节：检验的假设直接用文字写出来，不用 F、H 这类代号；配置只写相对对照改了什么；结果只放支撑结论的汇总表；结论只说差别是否显著（标准见 Experiment 第 1 节），不写配对差、标准误、p 值。同时更新第 2 节：在"实验目录"里加一行并链接到新的一章，改写"当前结论"和"下一步"。
- 结果表的写法（用户 2026-11-23 定）：主结果表列出 ≥1、≥2、≥3、4、平均峰值和**平均终值**；比例一律写百分数或具体数字，不写"八成""一半""大多"；结果部分内容多时再分小节（如"失败模式""预实验"），用四级标题编号。文档里不留占位符，没出来的结果就不写那一行。
- **文档按现在的理解写，不按时间写**（用户 2026-11-23 定）。后面的实验修正或推翻了前面的结论时，直接改前面那一章和第 2 节，不保留过时的说法，也不写"当时认为""某日决定"。文档里不出现机器之间的差异、逐场景和单条 episode 的结果、命令、输出目录和核对过程；这些放在本文件或驱动脚本里。`docs/cn/Analysis.md` 只放背景，不写实验结论。

## 7. 长时间任务

- 用 `nohup ... > 日志 2>&1 < /dev/null &` 在后台运行，日志放在对应的 `outputs/` 目录里。SSH 断开不会影响任务。
- 停止进程时**按 PID 停止**，不要用 `pkill -f <字符串>`：如果执行命令的 shell 命令行里也含有这个字符串，会把 shell 自己一起杀掉。
- 训练要定期保存 checkpoint（现有训练脚本已经会保存），以便中断后能继续。
- Pod 按时间计费。任务结束、Pod 空闲时告诉用户。

## 8. Git

- 远程 `origin` 是 `https://github.com/Yanqian-W/world-model-project`（私有），分支是 `main`。
- **提交（commit）和推送（push）都由用户来做，agent 不运行 `git commit`、`git push`。** 改动留在工作区，做完后告诉用户改了哪些文件；用户要求时可以替他拟 commit message。
- 交给用户提交之前，跑相关的测试，或做一次最小规模的运行验证。
- 不应进入提交的内容：`outputs/`、`dataset/`、`checkpoints/`、`.venv/`（都已被忽略），以及任何 token、密钥或凭据。
- 拟 commit message 时用英文，写清楚改了什么，与现有提交风格一致。

## 9. 已知问题

- `scripts/test/replay_subgoals.py` 用 fp32 编码子目标，而 Pod 上的 planner 用 bf16，所以复算的下标和运行记录有极少数帧不一致（一致率 ≥ 99.7%）。需要完全一致时，给脚本加精度选项，让它和运行时一致。
- `diagnose_failures.py --precision fp32` 只用于不支持 bf16 的 GPU，在 4090 上保持默认。
- 实际放置数（`info['placed']`）不包含正被手接触的箱子，所以手扶着塔时计数会暂时下降。
- 脚本示范采集时 worker 偶尔会卡住：2026-11-21 在 4090 上采约 2500 条时出现两次（场景 601126、600189）。卡住的 worker 主线程占满一个核、不再写文件；同一场景在新进程里 15–30 s 就采完，所以问题不在场景，而在 worker 跑过很多条之后的进程状态，原因没有查明。`pool.map` 按顺序返回，所以卡住后日志里的 `done` 不再前进，文件数却照常增加。找卡住的 worker：比较各 worker 一分钟内 `/proc/<pid>/io` 里 `wchar` 的增量，为 0 的就是。容器没有 `SYS_PTRACE`，py-spy 附加不上；要看调用栈，启动采集时设 `PYTHONFAULTHANDLER=1`，卡住后 `kill -ABRT <pid>`，调用栈会打进采集日志。停掉后用同一条命令续跑。
- 同一 Pod 上的逐条复现不是绝对的：场景 100804 在两次运行里都在分叉点之前出现了 float16 最低位级别的差异并走向不同轨迹；其余约 400 条同前缀比较都逐帧相同。配对比较的统计结论不受影响。2026-11-22 开机后用 `ft-script` 无规划复跑前 12 个场景，11 条与已有结果逐条一致；场景 100057 不一致，当天连跑两次彼此也不同（峰值都是 0）。
- 构造一次脚本控制器（`ScriptedStackPolicy`）会从网络盘读两个标定文件。每帧构造多个时，进程大部分时间在等读盘，看起来像卡住（进程状态是 D，CPU 占用很低）。`resume_script` 每次调用只构造一个；新代码不要在循环里反复构造。
- 判断进程是否卡住，先看输出文件的修改时间和进程状态，不要只看日志里的 `done`：2026-11-22 有一次把只是变慢的重打标签当成卡死中止了。
