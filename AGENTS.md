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
| [docs/cn/Analysis.md](docs/cn/Analysis.md) | 官方结果、诊断结果、问题分析（F1–F14、H1–H4），以及**改进方向和建议顺序（第 7 节）**。选择任务前先读第 6、7 节 |
| [docs/cn/Experiment.md](docs/cn/Experiment.md) | 对比实验记录：验证配置、baseline，以及每个实验相对 baseline 的配置变化、性能变化和结论 |
| [docs/cn/Policy.md](docs/cn/Policy.md) | 策略算法层面的调研：改进方向、与本项目的关系、参考文献。实验结果不放这里 |
| [docs/cn/Handoff.md](docs/cn/Handoff.md) | 2026-11-21 的交接：背景、进度、开工前要问用户的事、建议的下一步（以脚本为专家的 DAgger）和两个算法改进点。接手时先读它 |

| 目录 | 内容 |
|---|---|
| `assignment/training/data/` | 数据采集、缓存、teacher（`teacher.py`）、事件标注（`signals.py`）、任务环境（`task.py`）、脚本示范采集（`collect_script.py`，标签是脚本的干净动作，同时记录 proprio） |
| `assignment/training/training/` | 世界模型（`jepa.py`）、策略（`policy.py`，`proprio_dim` 默认为 0，即发布的策略）、训练和微调脚本；`finetune_policy.py` 从已有权重微调策略，可用脚本示范或原始缓存，可加 proprio 输入 |
| `assignment/training/planning/` | planner（`agent.py`）、带重新定位和整段打分开关的 planner（`relocalize.py`，开关全关时与 baseline 相同）、官方评估（`evaluate.py`）、子目标生成（`goals.py`）、带 proprio 输入的无规划 agent（`proprio_agent.py`，只能用诊断脚本评估） |
| `cube_pick/` | MuJoCo 仿真器 |
| `scripts/test/` | 诊断工具：`diagnose_failures.py`（带事件记录和视频的评估）、`replay_subgoals.py`（离线复算子目标规则）、`compare_runs.py`（多次运行的同场景配对比较）、`attempt_outcomes.py`（每次抓取尝试的结果：放好、抬起后掉落、没抬起来；`--by-script-order` 按是否抓脚本计划的下一个箱子分组）、`demo_offline_error.py`（策略在脚本示范上的离线预测误差，按脚本阶段分组，Analysis F17）、`demo_coverage.py`（评估运行的每一帧离脚本示范有多远，以及抓取结果和它的关系，Analysis F18）、`diagnosis_agents.py` 和 `sim_branch.py`（切换实验已运行，见 Experiment 第 5 节；teacher 接管和脚本接管见第 8、9 节；仿真器打分实验尚未运行过） |
| `scripts/` | 课程原有的入口脚本，以及以后会反复用的工具：`replay_demos.py`（回放自采的脚本示范，核对与记录是否一致，并录带标注的视频）。为某个实验或诊断写的脚本放 `scripts/test/` |
| `scripts/runpod/` | Pod 的开机初始化和环境安装脚本 |
| `tests/` | 单元测试：`python -m unittest discover -s tests -v` |

## 2. 协作约定

- **用中文回复用户**，包括简短的进度通知。仓库里的文档也用中文；代码、命令、标识符保持原样。
- **新的分析口径先和用户确认**。不要自行发明分类、阈值或标签，然后写进脚本、输出或视频。优先使用仓库已有的信号，例如 `signals.events`。
- **不破坏基线复现**。新的 planner 或策略做成新类、新参数或新脚本，保证官方命令仍能复现基线结果。
- **代码保持简洁，错误优先暴露**。不写防御性代码和 fallback：不用 `try/except` 吞掉异常或换成默认结果；不用 `x or 默认值` 这类写法掩盖本应存在的输入；不自动退回 CPU 或别的配置；不对不会越界的下标做截断。出了问题就让它直接报错，再去修根因。输入不对时显式 `raise`（例如目录里没有 episode）是应该的。可以保留的分支只有两种：断点续跑时跳过已完成的项；语义上本来就可能为空或不发生的情况（例如没有触发接管的 episode），这种要在 docstring 里写明。
- **结论要注明样本量，以及是否成对比较**。15–30 条 episode 的结果只能说明现象存在，不能当作比例的精确估计。
- 不确定、或有代价的操作（下载上百 GB 数据、长时间占用 GPU、删除文件）先问用户。

## 3. Runpod 环境

| 项目 | 情况 |
|---|---|
| 仓库 | `/workspace/world-model-project`，在 network volume 上，停机后保留 |
| 容器盘 | `/` 下其余部分（apt 包、`~/.bashrc`、`~/.cache`），**停机后清空** |
| GPU | 会更换，开机后用 `nvidia-smi` 确认。2026-11-21 起是 1 × H200，144 GB；此前是 1 × RTX 4090，24 GB。都原生支持 bf16 |
| CPU | 配额看 `/sys/fs/cgroup/cpu.max`（第一个数除以第二个数）：H200 上约 **20 个 vCPU**，4090 上约 10 个。`nproc` 和 `os.cpu_count()` 显示的是宿主机核数，不能用来设进程数 |
| 内存 | 上限看 `/sys/fs/cgroup/memory.max`：H200 上约 234 GB，4090 上约 43 GB |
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
```

采集可以断点续跑，已有的 episode 会跳过。

按需下载（都在 Hugging Face 上，公开，不需要 token）：

```bash
# 策略训练（Stage 3）和 predictor 微调（Stage 4）用的派生数据，约 13 GB
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset --include "derived/*" "onpolicy-smwm-c3/*"
# Stage 4 微调的起点
hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/pretrain.pt --local-dir checkpoints
# teacher（读特权状态的 MLP，做 DAgger 时用）
hf download YongYong/cis6280-stack-world-models-v2 bc/step-050000.pt --local-dir checkpoints
```

原始 episode 约 190 GB，只有 Analysis 7.2 的"干净标签加全部噪声等级"才需要。它超过当前 volume 的 94 GB，要先请用户扩容。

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

**用脚本示范微调策略**（Experiment 第 4.2 节第 3 步；4090 上进程数用 8）。三组按 `ft-script`、`ft-script-proprio`、`ft-original` 的顺序做，每组训练完马上评估；**`ft-script` 评估后如果没有明显提升，后两组就不跑了**。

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
- 已按完整规模跑过的：采集（3300 条），`ft-script` 和 `ft-script-proprio` 的微调与评估（Experiment 实验 F，都没有明显提升）。用原数据的对照 `ft-original` 只做过小规模试跑（微调 200–300 步）。

## 6. 评估协议与已知情况

- **对比必须在同一环境里成对运行**，baseline 和新方法用相同的场景和 seed。同一个 Pod 上结果逐条可复现；但换了 GPU、精度或 torch 版本，逐条结果会变（与本机 GTX 1650 的结果相比，15 条里有 10 条不同）。本机的诊断结果（`outputs/diagnosis/goal-c16/`）不能和云端逐条比较。导师发布的逐条日志也不能：前 30 个场景里峰值相同的只有 7 条。
- **baseline 不用每次重跑**。30 个场景 × seed 0 的 baseline（带事件记录）在 `outputs/diagnosis/pod/n30/goal-e1/`，与官方评估器在 4090 Pod 上的结果逐条一致，新实验直接和它配对，用 `scripts/test/compare_runs.py --baseline outputs/diagnosis/pod/n30/goal-e1 --runs <新运行>`。100 个场景的 baseline 在 `outputs/diagnosis/pod/n100/goal-e1/`（前 30 条与 n30 相同）。无规划（单采样）策略的 100 个场景在 `outputs/diagnosis/pod/n100/nogoal/`（平均峰值 1.13），评估重训的策略时用它配对；脚本示范微调后的策略（实验 F）在 `outputs/train/ft-script/policy.pt` 和 `outputs/train/ft-script-proprio/policy.pt`，它们的 100 个场景在 `outputs/diagnosis/pod/n100/ft-script/`（平均峰值 1.30）和 `outputs/diagnosis/pod/n100/ft-script-proprio/`（1.29，评估要加 `--variant proprio`）。扩大到 100 或 300 个场景时，在同一个输出目录上加大 `--scenes`，已完成的 episode 会跳过。
- **换 GPU 后，已经写进 Experiment.md 的结果不用重跑**（用户 2026-11-21 定）。换卡后逐条结果会变，但汇总值相差不大：无规划策略 100 个场景的平均峰值，4090 上是 1.13，H200 上是 1.17。新实验直接与文档里已有的汇总值比较；这种比较不是同场景配对，写结论时要注明。Pod 重启后先重跑 2–3 个场景看放置时刻是否与已有结果一致：一致就继续逐条配对，不一致就按汇总值比较。`outputs/diagnosis/pod/` 下是 4090 的结果，H200 的结果在 `outputs/diagnosis/h200/`（无规划的 100 个场景在 `outputs/diagnosis/h200/n100/nogoal/`）。
- **分级评估**（详见 Analysis 7.4）：

  | 阶段 | 规模 | 耗时 | 配对差的标准误 |
  |---|---|---|---|
  | 筛选 | 30 场景 × seed 0 | 约 5 分钟 | 约 0.26 |
  | 确认 | 100 场景 × seed 0 | 约 17 分钟 | 约 0.15 |
  | 最终 | 300 场景 × seed 0、2、3 | 约 2.5 小时 | 约 0.05 |

- **资源占用**：baseline planner 的评估是 GPU 密集的，8 个进程时 GPU 利用率约 93%，显存约 8 GB，再加进程也快不了多少。需要在仿真器里大量分支的实验（如仿真器打分）是 CPU 密集的，受约 10 个 vCPU 的限制。
- **主指标**是 `max_placed`，即 episode 内目标区连通堆叠数的峰值。同时报告 ≥1 到 4 的比例；诊断脚本还会给出验证后的最终计数。
- 新的对比实验写进 `docs/cn/Experiment.md`，每个实验只写三件事：相对 baseline 改了哪些配置（与 baseline 相同的项不列）、性能变化（汇总表）、结论。不放命令、校验过程和逐场景表；验证配置与第 1 节不同时才单独说明。结论里直接写出被检验的假设，不要只写 H4、F7 这类代号。结果部分只放汇总表，不写逐条发现；"结论与局限"里数值最多一条，不写具体 episode 的数值，也不写配对差、标准误、p 值这类统计量，只说差别是否显著（标准见 Experiment 第 1 节）。每做完一个实验，在第 4 节"实验思路追踪"里加一句话结论（每个实验组一句），并更新其中的"下一步实验方向"。`docs/cn/Analysis.md` 里只写结论和它对推断（F、H 编号）的影响。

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
- 同一 Pod 上的逐条复现不是绝对的：场景 100804 在两次运行里都在分叉点之前出现了 float16 最低位级别的差异并走向不同轨迹；其余约 400 条同前缀比较都逐帧相同。配对比较的统计结论不受影响。
