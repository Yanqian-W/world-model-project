# AGENTS.md

本文件写给在本仓库里工作的 agent，场景是在云端机器上编写训练代码、训练、评估和提交代码：2026-12-08 起是 Google Cloud 的 VM，之前是 Runpod Pod（第 3 节）。开始任何任务前先读完本文件。

## 1. 项目与文档

模拟的 22 关节灵巧手只用两路相机图像，把四个箱子叠到目标区。基线方案是：冻结的 latent 世界模型和 Diffusion Forcing 动作块策略，加一个按视觉子目标挑选候选动作的 planner。

| 文档 | 内容 |
|---|---|
| [README.md](README.md)、[assignment/README.md](assignment/README.md) | 项目和课程作业概览 |
| [assignment/training/README.md](assignment/training/README.md) | 五个训练阶段的官方命令和 Hugging Face 产物 |
| [assignment/planning/README.md](assignment/planning/README.md) | planner 接口（`reset`、`step`）和官方基准表 |
| [docs/cn/Pipeline.md](docs/cn/Pipeline.md) | 各阶段模块的输入、输出、数据来源和 loss |
| [docs/cn/Experiment.md](docs/cn/Experiment.md) | 实验记录（2026-12-08 重新开始）：任务与评估、旧实验里仍然成立的数据和结论、没有效果的尝试、下一步的考虑方向，之后每个新实验一章。**选择任务前先读它** |
| [docs/cn/Handoff.md](docs/cn/Handoff.md) | 交接说明：现在在做什么、可以用的代码、已有的数据哪些还能用。**接着做之前先读它** |
| [docs/cn/archive/](docs/cn/archive/) | 旧文档，文件名带日期后缀。`_20261208` 是重新开始之前的全部文档（实验记录、背景分析、策略调研及参考文献、交接说明、本文件），只作背景 |

| 目录 | 内容 |
|---|---|
| `assignment/training/data/` | 数据采集、缓存、teacher（`teacher.py`）、事件标注（`signals.py`）、任务环境（`task.py`）、脚本示范采集（`collect_script.py`，标签是脚本的干净动作，同时记录 proprio）、DAgger 采集（`collect_dagger.py`：学生闭环运行，脚本接管并在它到达的状态上打标签；学生带 proprio 输入时加 `--proprio`）、对已采的 DAgger 数据重打标签（`relabel_dagger.py` 用改过的脚本专家，`label_teacher.py` 用 teacher）；`scripted.py` 的 `resume_script` 从任意状态启动脚本，DAgger 采集和脚本接管的诊断都用它；`relative_pose.py` 定义"手与箱子的相对位姿"输入（每个箱子 6 维，共 24 维，读仿真器真值，只作诊断）；残差专家：`student_starts.py`（"手正下降去抓某个箱子"的条件 `pregrasp_box`，以及回放学生的闭环记录、把满足条件的状态存成开局状态）、`residual_expert.py`（专家是冻结的 teacher 加残差；`GraspEnv` 从学生的状态开局，第一阶段到抬稳为止；`PlaceEnv` 是第二阶段，到箱子放进塔里为止；残差网络 `Residual` 和它的存取；`ResidualExpert` 在任意状态上给出训练好的专家的下一个动作块）、`label_expert.py`（用残差专家给学生的闭环记录打标签：抓取阶段的帧用专家，其余用 teacher；同时存每帧的相对位姿）；`command_memory.py`（agent 对自己指令的记忆：从固定起点按环境的规则累加自己执行的动作，得到指令目标从开局以来的变化量，测试时合规） |
| `assignment/training/training/` | 世界模型（`jepa.py`）、策略（`policy.py`，`proprio_dim` 默认为 0，即发布的策略）、训练和微调脚本；`finetune_policy.py` 从已有权重微调策略，可用脚本示范或原始缓存，可加 proprio 输入，`--command` 加 25 维的指令目标变化量输入，`--min-placed 4` 只用放满的 episode，`--scratch` 从头训练（只沿用 `--init` 的配置和归一化）；`--drop-phase settle` 训练时把脚本这些阶段的帧从示范里剪掉、前后接上（变化量在完整序列上算好再剪）；出发点已带变化量输入时，`--command` 沿用它的归一化；指令目标变化量的函数 `command_inputs`、`use_command` 在这个文件里，`finetune_dagger.py` 从这里导入；`finetune_dagger.py` 是 DAgger 微调的独立入口，每个 batch 按固定比例混合脚本示范和 DAgger 数据；策略的输入跟随 `--init`，出发点带 proprio（如 `ft-script-proprio`）时训练也带；`--proprio` 给只看图像的出发点新增 proprio 输入（初始化为 0，训练开始时与出发点相同）；`--command` 改为新增 25 维的指令目标变化量（`command_memory.py`，接法同 proprio，测试时合规）；`train_residual.py` 用 PPO 训练残差专家的残差，每个 episode 从学生到达的状态开局（`--stage lift` 或 `place`） |
| `assignment/training/planning/` | planner（`agent.py`）、带重新定位和整段打分开关的 planner（`relocalize.py`，开关全关时与 baseline 相同）、官方评估（`evaluate.py`）、子目标生成（`goals.py`）、带 proprio 输入的无规划 agent（`proprio_agent.py`，评估时读 `env.proprio()`，只作诊断，只能用诊断脚本评估）、带指令目标变化量的无规划 agent（`command_agent.py`，只读图像，由自己返回的动作累加记忆；官方评估用 `--kind command`） |
| `cube_pick/` | MuJoCo 仿真器 |
| `scripts/test/` | 诊断工具：`diagnose_failures.py`（带事件记录和视频的评估，另存每个控制步的箱子真值 `truth_*`；`--variant align_oracle` 是把手对准的上界，存档的实验记录 [Experiment_20261208](docs/cn/archive/Experiment_20261208.md) 实验 8）、`replay_subgoals.py`（离线复算子目标规则）、`compare_runs.py`（多次运行的同场景配对比较）、`tower_departures.py`（已在塔里的箱子怎么离开的：被抓走、被手碰倒、被手里的箱子撞倒、没有接触；以及只算稳定在塔里的箱子时的峰值，读 `diagnose_failures.py` 存的真值，要 `PYTHONPATH=.:scripts/test`；回到塔里且最大位移不超过 10 mm 的不算离塔，那只是手接触）、`attempt_outcomes.py`（每次抓取尝试的结果：放好、抬起后掉落、没抬起来；`--by-script-order` 按是否抓脚本计划的下一个箱子分组；`--by-alignment` 把对准上界的运行按抓取开始时手是否已对准分组）、`demo_offline_error.py`（策略在脚本示范上的离线预测误差，按脚本阶段分组，存档实验记录的实验 5）、`demo_coverage.py`（评估运行的每一帧离脚本示范有多远，以及抓取结果和它的关系，存档实验记录的实验 5）、`evaluate_expert.py`（残差专家从留出的学生状态出发的成功率：按塔高、按开局偏差、按开局时手的高度，以及残差的腕部步长；存档实验记录的实验 9；`--stage place` 评估第二阶段，即做到放好）、`expert_label_probe.py`（只用学生的输入能否预测残差专家的标签，存档实验记录的实验 10）、`command_memory_check.py`（累加的指令目标变化量与真值的差，存档实验记录的实验 11）、`memory_probe.py`（哪种合规的记忆能帮助预测专家的动作：变化量、历史帧、第一帧，存档实验记录的实验 11；要 `PYTHONPATH=.:scripts/test`）、`render_grasp_frames.py`（回放学生的闭环记录，渲染抓取阶段的图像）、`generate_alignment_frames.py`（不运行策略，在仿真器里生成带对位偏差真值的图像）、`alignment_estimator.py`（从图像估计对位偏差，存档实验记录的实验 10）、`diagnosis_agents.py` 和 `sim_branch.py`（掉落后切换见 存档实验记录的实验 1，teacher 接管和脚本接管见实验 3；仿真器打分实验尚未运行过） |
| `scripts/` | 课程原有的入口脚本，以及以后会反复用的工具：`replay_demos.py`（回放自采的脚本示范，核对与记录是否一致，并录带标注的视频）、`replay_dagger.py`（同样回放 DAgger 数据，另外核对标签并录下标签执行出来的片段）。为某个实验或诊断写的脚本放 `scripts/test/` |
| `scripts/runpod/` | Pod 的开机初始化和环境安装脚本 |
| `scripts/gcp/` | Google Cloud VM 的环境脚本（`env.sh`，见 3.1 节） |
| `tests/` | 单元测试：`python -m unittest discover -s tests -v`（先设好 `MUJOCO_GL=egl`，否则有 1 个测试报错） |

## 2. 协作约定

- **用中文回复用户**，包括简短的进度通知。仓库里的文档也用中文；代码、命令、标识符保持原样。
- **新的分析口径先和用户确认**。不要自行发明分类、阈值或标签，然后写进脚本、输出或视频。优先使用仓库已有的信号，例如 `signals.events`。
- **不破坏基线复现**。新的 planner 或策略做成新类、新参数或新脚本，保证官方命令仍能复现基线结果。
- **不同的训练流程用各自的入口文件**（用户 2026-11-22 定）。DAgger 微调是 `finetune_dagger.py`，标准微调 `finetune_policy.py` 不为它改动；要复用的类和函数从已有文件导入。
- **汇报和文档里不用自己起的叫法**（用户 2026-11-26 定）。直接说做了什么，例如"把腕部水平方向的动作换成用真值算出的动作"，不要另起"补丁"这类名字；用户已经在用的词可以用。
- **方法要有新意、讲得成故事**（用户 2026-11-26 定）。这是要写成报告的课程项目：改脚本这类手写规则只作对照和上界，不当作方法本身；其他组 12 月 1 日展示的做法可以作对照，不照搬（用户 2026-12-08 定）；提方案时说明与最接近的近期工作有什么不同，引用核对过的 2024 年以后的文献（在 `docs/cn/archive/Policy_20261208.md`）。
- **测试时 agent 只读两路相机图像**（课程 TA 的答复，2026-12）。评估的 agent 不能调用 `env.proprio()` 或读任何仿真器状态；proprio 和特权状态只用于训练。自己执行过的动作可以作为记忆，但要从 0 开始累加（指令目标从开局以来的变化量），因为腕部指令目标的绝对值泄露了第一个箱子的位置。读真值的运行只作诊断或上界。详见 [Experiment.md](docs/cn/Experiment.md) 1.2 节。
- **代码保持简洁，错误优先暴露**。不写防御性代码和 fallback：不用 `try/except` 吞掉异常或换成默认结果；不用 `x or 默认值` 这类写法掩盖本应存在的输入；不自动退回 CPU 或别的配置；不对不会越界的下标做截断。出了问题就让它直接报错，再去修根因。输入不对时显式 `raise`（例如目录里没有 episode）是应该的。可以保留的分支只有两种：断点续跑时跳过已完成的项；语义上本来就可能为空或不发生的情况（例如没有触发接管的 episode），这种要在 docstring 里写明。
- **评估一律用官方脚本 `assignment.training.planning.evaluate`**（用户 2026-12-08 定）。开发阶段只用采样 seed 0，场景数与之前的评估一致（`--scenes 100 --sample-seeds 0`）；方法定下来之后，最终评估才跑全部 seed（`--scenes 300 --sample-seeds 0 2 3`）。新方法与已有的对照结果同场景配对。官方脚本不记录每次抓取的事件，要做抓取层面的分析时先问用户。
- **没有用户授权，永远不重跑对照**（用户 2026-12-10 定）。时间宝贵，之后还可能换机器，现在重跑的对照到时也白跑。换驱动、换机器之后，新方法照样与已有的对照结果配对；到最后整理报告时，再请示用户要不要重跑对照。
- **探针、估计器这类离线拟合默认只用 1 个随机种子**（用户 2026-12-08 定）。
- **结论要注明样本量，以及是否成对比较**。15–30 条 episode 的结果只能说明现象存在，不能当作比例的精确估计。
- 不确定、或有代价的操作（下载上百 GB 数据、长时间占用 GPU、删除文件、安装系统软件）先问用户。训练开始前先告诉用户预计耗时（用户 2026-12-08 要求）。

## 3. 运行环境

### 3.1 Google Cloud VM（2026-12-08 起）

| 项目 | 情况 |
|---|---|
| 仓库 | `/data/cis628/world-model`，在持久盘 `/data` 上，换 VM 后保留 |
| GPU | 1 × NVIDIA L4，23 GB，驱动 580.196.07（只装了计算部分），CUDA 13.0，支持 bf16。2026-12-10 之前是 580.178.04：那天 Ubuntu 的自动更新只升级了用户态库，与已加载的内核模块不一致，新进程用不了 CUDA 和 EGL；没有重启，卸载旧模块后加载了新模块（`rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia`，再 `modprobe nvidia nvidia_uvm`，要求没有进程在用 GPU）。之后 NVIDIA 驱动包和内核元包（`linux-gcp`、`linux-image-gcp`、`linux-headers-gcp`）都用 `apt-mark hold` 锁住了，自动更新不再升级它们 |
| CPU、内存 | 16 核，62 GB |
| Python | `.venv` 的解释器是用 uv 装在 `~/.local/share/uv/python/` 的 CPython 3.12.3（`.venv/bin/python` 链接到它，`pyvenv.cfg` 的 `home` 也指向它）；包与锁定版本一致。`.venv/bin/activate` 里还是 Runpod 的路径，不要用它。换 VM 后用户目录不保留，要重新装这个解释器 |
| 渲染 | 驱动没有 EGL 部分，MuJoCo 会退回到 Mesa 的软件渲染：每帧约 0.34 s，画面与录制数据也不同（第一帧 latent 的相对差 3–5%）。同版本驱动的 EGL 部分（`libnvidia-gl-580-server` 580.196.07，从 Ubuntu 的 .deb 用 `dpkg-deb -x` 解出）放在 `/data/cis628/nvidia-gl-580.196.07/`，用它时每帧约 5 ms；第一帧 latent 与 Runpod 上录制的相对差约 0.6%，与 580.178.04 下录制的约 0.5%。它必须与内核模块的版本完全一致，换 VM 或驱动后先核对，再改 `scripts/gcp/env.sh` 里的版本和路径 |
| 耗时 | 2026-12-08 实测：策略微调每秒 4.5 步，1 万步 42 分钟，显存约 7.7 GB；100 个场景的无规划评估（官方脚本，8 个进程）约 12 分钟，GPU 利用率 100%、CPU 约一半。两者都受 GPU 限制，同时跑只会各自变慢（探针占着 GPU 时微调降到每秒 2 步），一次只跑一个 GPU 任务。Runpod 上的数字（第 5 节）只能作参考 |

**每次开新 shell 后先运行**（设置 `MUJOCO_GL=egl`、指向上面的 EGL、把 `.venv/bin` 加进 PATH；驱动版本不符时报错）：

```bash
cd /data/cis628/world-model
source scripts/gcp/env.sh
```

仓库里的驱动脚本大多写的是 Runpod 的路径 `/workspace/world-model-project`，在这台机器上运行前要改成上面的路径，并 source 这个脚本。

### 3.2 Runpod（2026-11-20 至 11-27）

| 项目 | 情况 |
|---|---|
| 仓库 | `/workspace/world-model-project`，在 network volume 上，停机后保留 |
| 容器盘 | `/` 下其余部分（apt 包、`~/.bashrc`、`~/.cache`），**停机后清空** |
| GPU | 会更换，开机后用 `nvidia-smi` 确认。2026-11-22 是 1 × RTX 4090，24 GB；做脚本接管（存档实验记录的实验 3）那段时间用过 1 × H200，144 GB。都原生支持 bf16 |
| CPU | 配额看 `/sys/fs/cgroup/cpu.max`（第一个数除以第二个数）；2026-11-22 的 4090 Pod 是 cgroup v1，没有这个文件，要看 `/sys/fs/cgroup/cpu/cpu.cfs_quota_us` 除以 `cpu.cfs_period_us`：H200 上约 **20 个 vCPU**，4090 上约 10 个。`nproc` 和 `os.cpu_count()` 显示的是宿主机核数，不能用来设进程数 |
| 内存 | 上限看 `/sys/fs/cgroup/memory.max`（cgroup v1 是 `/sys/fs/cgroup/memory/memory.limit_in_bytes`）：H200 上约 234 GB，4090 上约 43 GB |
| 网络 | PyPI 很慢（约 1–2 MB/s），装包用 `uv`；Hugging Face 很快 |
| 环境 | `.venv`：Python 3.12、torch 2.14.0+cu130、mujoco 3.13.0、numpy 2.5.3，与锁定版本一致 |

**Runpod 每次开机后先运行：**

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
checkpoints/policy/df-smwm-c1-sigma04/policy.pt   学生策略（baseline）
checkpoints/bc/step-050000.pt                     teacher
dataset/goals/scripted-val300-every80/goals.npz   300 个验证场景的子目标
dataset/derived/jepa-cache-4cube-20k/             官方示范的索引和动作块（6.2 GB，与下一项一起）
dataset/derived/latents-smwm-c3/                  官方示范每一帧的 latent
```

自己采集的数据放在 `dataset/` 下，目录名带后缀 `-self-collected`。2026-12-08 重新开始后，哪些还能用见 [docs/cn/Handoff.md](docs/cn/Handoff.md) 第 3 节。已用过的场景号：脚本示范 600000–603804，DAgger 从 610000 数起，生成的对位偏差图像从 630000 数起；新的采集换一段没用过的。采集可以断点续跑，已有的 episode 会跳过。

按需下载（Hugging Face，公开，不需要 token）：

```bash
# 策略训练（Stage 3）和 predictor 微调（Stage 4）用的派生数据，约 13 GB
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset --include "derived/*" "onpolicy-smwm-c3/*"
# Stage 4 微调的起点
hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/pretrain.pt --local-dir checkpoints
```

官方原始 episode 约 190 GB（含 teacher 的干净动作和 proprio），下载前先问用户。

`dataset/`、`checkpoints/`、`outputs/` 都被 `.gitignore` 排除。训练和评估的输出统一放在 `outputs/` 下。

## 5. 常用命令

以下都在仓库根目录执行，并已 `source scripts/gcp/env.sh`。2026-12-08 之前的实验用过的命令（DAgger、残差专家、对位估计器等）在 [docs/cn/archive/AGENTS_20261208.md](docs/cn/archive/AGENTS_20261208.md) 第 5 节。

**官方评估**（务必传 `--out-dir`，否则会写到 `checkpoints/` 下）：

```bash
# 无规划（单采样），开发阶段的标准评估
python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --scenes 100 --sample-seeds 0 \
  --configs '{"generate":16,"execute":1}' --gpus 0 --workers 8 --out-dir outputs/eval/gcp/n100/<名字>

# 有子目标的 baseline planner：加 --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz，
# configs 改为 '{"candidates":16,"generate":16,"execute":1,"tau":0.25}'
# 带指令目标变化量输入的策略：加 --kind command
```

最终评估用 `--scenes 300 --sample-seeds 0 2 3`。驱动脚本的写法参照 `outputs/train/bl-dagger-command-10k/run_step1.sh`：先 source 环境脚本，顺序执行，每一项结束往 `status.log` 写一行。

**带事件记录的评估和失败分析**（循环和 seed 与官方脚本相同，另存每次抓取的事件、箱子真值、逐帧 latent 和视频）：

```bash
PYTHONPATH=.:scripts/test python scripts/test/diagnose_failures.py --policy <权重> --config '{"generate":16,"execute":1,"noise":0}' --scenes 100 --workers 8 --out outputs/diagnosis/gcp/<名字>   # 带变化量的策略加 --variant command；100 个场景 8 个进程约 15 分钟
python scripts/test/attempt_outcomes.py --runs <目录> ...     # 每次抓取：放好、抬起后掉落、没抬起来
python scripts/test/failure_modes.py --runs 名字=<目录> ...    # 逐级成功率、没放满的 episode 怎么结束
PYTHONPATH=.:scripts/test python scripts/test/tower_departures.py --runs 名字=<目录> --out <json>   # 塔里的箱子怎么离开、稳定峰值
python scripts/test/compare_runs.py --baseline <目录> --runs <目录> ...   # 同场景配对
PYTHONPATH=.:scripts/test python scripts/test/attempt_by_box.py --rollouts <闭环记录> --out <json>   # 每次抓取按箱子的高度、宽度、颜色、抓取顺序、塔高分组
```

- 脚本控制器 `ScriptedStackPolicy` 的新参数（默认值保持原来的行为）：`order_rule='slot'` 按格子编号抓，`'height_slot'` 矮的先抓、高度相同按格子；`full_grip=True` 所有箱子都按 60 mm 箱子的程度合拢。只跑仿真、比较各种设置下脚本的成功率：`PYTHONPATH=. python scripts/test/script_order_check.py --seeds-from outputs/eval/gcp/n100/baseline --variants 名字='<JSON 参数>' ... --out <json>`（100 个场景每组约 8 分钟，6 个进程）。
- 采样噪声的另一个参数：`"episode_noise": true` 每条 episode 只抽一次起始噪声并一直沿用（只支持无规划的 agent；在 baseline 上显著变差）。
- 采样噪声：`--configs` 里加 `"noise": 0`（`DFPolicy.sample` 的起始噪声乘以这个数，默认 1 是官方设置）。baseline 在噪声为 0 时的结果在 `outputs/eval/gcp/n100/baseline-noise0/`。

**训练**（官方命令见 [assignment/training/README.md](assignment/training/README.md)，输出放在 `outputs/train/`）：

```bash
# Stage 3 策略，从头训练
python -m assignment.training.training.train_policy \
  --cache dataset/derived/jepa-cache-4cube-20k --latents dataset/derived/latents-smwm-c3 \
  --out outputs/train/<名字> --context 1 --max-sigma 0.04 --steps 200000
# 从已有权重微调（脚本示范或官方缓存）
python -m assignment.training.training.finetune_policy --init <权重> --out outputs/train/<名字> --data <示范>/train --val-data <示范>/val
# 从头训练（学习率和预热同官方的 train_policy），只用放满的 episode，加指令目标变化量输入
python -m assignment.training.training.finetune_policy --init checkpoints/policy/df-smwm-c1-sigma04/policy.pt --scratch \
  --lr 3e-4 --warmup 2000 --steps 50000 --min-placed 4 --command --out outputs/train/<名字> --data <示范>/train --val-data <示范>/val
# 剪掉示范里放好后的等待，继续训练（方案 3.2 的 B）；出发点带变化量输入时还要加 --command
python -m assignment.training.training.finetune_policy --init outputs/train/ft-slot-10k/policy.pt --drop-phase settle \
  --min-placed 4 --steps 10000 --out outputs/train/<名字> --data <示范>/train --val-data <示范>/val
# 采集脚本示范（按格子顺序、统一抓法）
python -m assignment.training.data.collect_script --out <目录>/train --split train --scenes 3000 --workers 8 --order-rule slot --full-grip
```

- 微调每 2500 步用 EMA 权重在验证集和训练集的固定 batch 上各算一次 loss 和动作 MSE，记在 `train-log.jsonl` 的 `eval`、`eval_train` 里（第 0 步是微调前的值）。每行的 `loss` 是在线权重在随机 batch 上的值，不要拿它和 `eval` 比。
- L4 上的耗时见 3.1 节。

## 6. 评估协议与已知情况

- **对比用相同的场景和 seed 成对进行**。换了 GPU、精度或 torch 版本，逐条结果会变，汇总值相差不大：baseline 策略无规划 100 个场景，Runpod 的 4090 上 1.13，GCP 的 L4 上 1.24。导师发布的逐条日志也不能配对。对照要不要在新环境下重跑，由用户决定（第 2 节）。
- **GCP 上单条 episode 的结果不能复现**（2026-12-08 实测）：同一设置、同样的场景和 seed 连跑两次，首次放置的控制步会差几步，峰值也会变，与进程数无关。同场景配对仍然成立，配对差的标准误已经包含这部分变化。
- **GCP 上的 baseline**（2026-12-08，官方脚本，100 个场景，采样 seed 0，无规划，驱动 580.178.04）：平均峰值 1.24，结果在 `outputs/eval/gcp/n100/baseline/`；采样噪声 0 时 1.52，在 `outputs/eval/gcp/n100/baseline-noise0/`，是现在的对照。新方法直接与它们配对，不重跑。
- **当前的出发点**（用户 2026-12-10 定）：T1，`outputs/train/ft-slot-10k/policy.pt`（只看图像），官方评估在 `outputs/eval/gcp/n100/ft-slot-10k-noise0/`，带事件记录的评估在 `outputs/diagnosis/gcp/ft-slot-10k/`。新模块从它继续训练，与它配对。T3（`outputs/train/t3-command-10k/`，带指令目标变化量，评估加 `--kind command`）平均峰值高 0.02、不显著，暂不保留，等用学生自己状态的数据训练时再加变化量。现在最好的系统是 T1 加只在手停住时一次执行 8 块（Experiment 6.3 节，平均峰值 2.43）：官方评估的 `--configs` 用 `'{"generate":16,"execute":1,"noise":0,"stuck_window":200,"stuck_radius":0.01,"stuck_execute":8}'`，结果在 `outputs/eval/gcp/n100/ft-slot-10k-stuck200-noise0/`；新方法与它配对。
- **官方峰值不去抖**：掉落的箱子碰到塔 1 个控制步也计入 `max_placed`。T3 上，只算连续 5 步稳定在塔里的箱子，平均峰值从 1.92 降到 1.66（Experiment 5.5 节）。主指标仍用官方峰值；稳定峰值由 `tower_departures.py` 从带真值的诊断记录算出，只作分析。
- **分级评估**：

  | 阶段 | 规模 | 配对差的标准误 |
  |---|---|---|
  | 确认 | 100 场景 × seed 0 | 约 0.13–0.15 |
  | 最终 | 300 场景 × seed 0、2、3 | 约 0.05 |

- **主指标**是 `max_placed`，即 episode 内目标区连通堆叠数的峰值。同时报告 ≥1 到 4 的比例和平均终值。
- `docs/cn/Experiment.md` 的组织（用户 2026-12-10 定）：第 3 章"方向与方案"跟踪方向的状态，每个经用户批准的方案是 3.x 小节，方案原文不随结果改写，只在末尾的"进展"里加一行并链接到结果；下一步方案先报告给用户，批准后才写成新的 3.x。每个方案的实验是一章，其下每个实验一节。新的实验写成对应方案那一章里的一节，分目的、配置、结果、结论四小节：检验的假设直接用文字写出来，不用代号；配置只写相对对照改了什么；结果只放支撑结论的汇总表；结论只说差别是否显著（标准见 Experiment 1.3 节），不写配对差、标准误、p 值。同时更新第 2 节、第 3 章的方向表和对应方案的"进展"。
- 结果表的写法（用户 2026-11-23 定）：主结果表列出 ≥1、≥2、≥3、4、平均峰值和**平均终值**；比例一律写百分数或具体数字，不写"八成""一半""大多"；结果部分内容多时再分小节，用四级标题编号。文档里不留占位符，没出来的结果就不写那一行。
- **文档按现在的理解写，不按时间写**（用户 2026-11-23 定）。后面的实验修正或推翻了前面的结论时，直接改前面那一章和第 2 节，不保留过时的说法。文档里不出现机器之间的差异、逐场景和单条 episode 的结果、命令、输出目录和核对过程；这些放在本文件或驱动脚本里。整体重来时，旧文档加日期后缀移到 `docs/cn/archive/`（如 `Experiment_20261208.md`），新文档只收仍然成立的内容（用户 2026-12-08 定）。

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
