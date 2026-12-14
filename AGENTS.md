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
| `assignment/training/data/` | 数据采集、缓存、teacher（`teacher.py`）、事件标注（`signals.py`）、任务环境（`task.py`）、脚本示范采集（`collect_script.py`，标签是脚本的干净动作，同时记录 proprio）、DAgger 采集（`collect_dagger.py`：学生闭环运行，脚本接管并在它到达的状态上打标签；学生带 proprio 输入时加 `--proprio`）、对已采的 DAgger 数据重打标签（`relabel_dagger.py` 用改过的脚本专家，`label_teacher.py` 用 teacher）；`scripted.py` 的 `resume_script` 从任意状态启动脚本，DAgger 采集和脚本接管的诊断都用它；`relative_pose.py` 定义"手与箱子的相对位姿"输入（每个箱子 6 维，共 24 维，读仿真器真值，只作诊断）；残差专家：`student_starts.py`（"手正下降去抓某个箱子"的条件 `pregrasp_box`，以及回放学生的闭环记录、把满足条件的状态存成开局状态）、`residual_expert.py`（专家是冻结的 teacher 加残差；`GraspEnv` 从学生的状态开局，第一阶段到抬稳为止；`PlaceEnv` 是第二阶段，到箱子放进塔里为止；残差网络 `Residual` 和它的存取；`ResidualExpert` 在任意状态上给出训练好的专家的下一个动作块）、`label_expert.py`（用残差专家给学生的闭环记录打标签：抓取阶段的帧用专家，其余用 teacher；同时存每帧的相对位姿）；`command_memory.py`（agent 对自己指令的记忆：从固定起点按环境的规则累加自己执行的动作，得到指令目标从开局以来的变化量，测试时合规）；用自己成功的片段再训练（Experiment 3.4）：`collect_rollouts.py`（按官方评估的循环和 agent 在训练场景上跑闭环，存每帧 latent、每个控制步执行的动作、手停住时的触发、proprio 和箱子真值）、`self_segments.py`（按放置片段筛选：一次抓好、抬起前合拢到位、剪掉停手部分后不超过每级的时长上限、塔里箱子不永久离开，写 `segments.json`）、`outcomes.py`（抓取尝试的结果、塔里稳定的箱子、离塔，分析脚本和筛选共用）；方案 3.6：`demo_variables.py`（在仿真器里回放脚本示范，逐帧算出候选变量，定义与估计器相同，回放时核对箱子位姿），`state_variables.py`（候选变量：对位偏差、往塔上放的水平偏差和高度差；离手最近的箱子；手在图像中的位置），`scripted.resume_script` 的 `order_rule`、`full_grip`、`lower_radius`（接着下放） |
| `assignment/training/training/` | 世界模型（`jepa.py`）、策略（`policy.py`，`proprio_dim` 默认为 0，即发布的策略）、训练和微调脚本；`finetune_policy.py` 从已有权重微调策略，可用脚本示范或原始缓存，可加 proprio 输入，`--command` 加 25 维的指令目标变化量输入，`--min-placed 4` 只用放满的 episode，`--scratch` 从头训练（只沿用 `--init` 的配置和归一化）；`--drop-phase settle` 训练时把脚本这些阶段的帧从示范里剪掉、前后接上（变化量在完整序列上算好再剪）；出发点已带变化量输入时，`--command` 沿用它的归一化；指令目标变化量的函数 `command_inputs`、`use_command` 在这个文件里，`finetune_dagger.py` 从这里导入；`finetune_self.py` 是用自己成功的片段再训练的独立入口（示范和片段按固定比例混合，塔里已有 2、3 个时的片段加权；出发点带对位偏差输入时加 `--variables`、`--val-variables`，片段帧的输入用闭环时记录的估计值，手停住时一次执行的几块用做决定那一帧的估计值，方案 3.9）；`wm_readout.py` 训练世界模型想象的 latent 上的读出头（`--loss` 另训"想象的块数内稳定塔少一个箱子或多一个倒着的箱子"，输入当前和想象的 latent，Experiment 13.7 节）（"箱子在手里"、官方计数，`--horizon` 块之后），同时报告在真实未来 latent 和当前 latent 上的同样读出作对照（方案 3.9）；`upright_estimator.py` 是"立着的箱子"估计器（方案 3.10：从 `estimator-vit128` 的编码器出发，输出到最近的立着的箱子的偏差和桌上还有没有立着的箱子，标签从闭环记录的真值算，与估计器原有的目标逐帧核对）；`goal_model.py` 是从第一帧生成子目标的小网络（Experiment 3.5、7.2，`--folds`、`--holdout` 做交叉拟合，`--self` 加闭环记录里按格子顺序的里程碑；`scene_goals`、`subgoal_features` 给出策略的子目标输入）；`count_model.py` 从当前帧的 latent 估计塔里的箱子数（官方计数），测试时用它选第几个子目标；`finetune_goal.py` 是带子目标输入的微调入口（数据同 `finetune_self.py`；`--mode k` 只给当前计数的子目标，`--mode all` 给全部四个；训练帧的子目标来自没见过该场景的折模型 `--goal-folds`，计数用真值；测试时用的生成器和计数网络的路径存在权重的 info 里）；`finetune_align.py` 是带对位偏差输入的微调入口（方案 3.6 第 3 步：示范的真值来自 `demo_variables.py`，每个 batch 从估计器在学生验证帧上的实际误差里按档抽误差；测试时用的估计器路径存在权重的 info 里）；`finetune_student.py` 在示范之外混入学生自己状态上的脚本标签（方案 3.7：只计腕部水平方向，去掉合拢、松手时被压着的状态；出发点可以是只看图像的策略或 `finetune_align.py` 的策略；`--rise-rules` 第二轮的升高规则，`--student-height` 学生状态也计入腕部高度，`--drop-tower-contact` 去掉对应松手、后撤的状态，`--descend-weight` 手在低处接着下降的状态的抽样权重，`--drop-rise-touch` 去掉手在低处先升高而手还碰着箱子的状态，`--keep-init-pressed`、`--keep-init-near`、`--keep-init-others` 把被压着的、手在高处离箱子 3 cm 以内的、除升高和接着下降以外的学生状态的标签换成出发点自己的第一个动作块（全部动作计入 loss，出发点要带对位偏差输入），`--high-xy-only` 手在高处先升高的状态不计高度，`--student-fraction` 学生状态在每个 batch 里的比例，出发点带对位偏差输入时 `--estimator` 换掉它的估计器（训练噪声从新估计器的误差里抽，测试时也用它）；每次验证另记按种类的误差 `eval_student_kinds`，Experiment 10.3–10.8 节）；`estimator.py` 从图像估计方案 3.6 的候选变量（`--source cnn128`、`vit128`：世界模型编码器的副本一起训练、`cnn384`、`crop`：手定位后在 384 px 上裁剪），在学生自己的帧上训练，报告误差和每次决策的用时，`--full` 在逐帧渲染的验证 episode 上拟合噪声模型（每条 episode 的固定偏移、相邻决策的相关、随偏差大小变化的幅度）；`--init` 从已有估计器继续训练，`--new-train` 加新闭环的帧，每个 batch 按 `--new-fraction` 从中抽；`finetune_dagger.py` 是 DAgger 微调的独立入口，每个 batch 按固定比例混合脚本示范和 DAgger 数据；策略的输入跟随 `--init`，出发点带 proprio（如 `ft-script-proprio`）时训练也带；`--proprio` 给只看图像的出发点新增 proprio 输入（初始化为 0，训练开始时与出发点相同）；`--command` 改为新增 25 维的指令目标变化量（`command_memory.py`，接法同 proprio，测试时合规）；`train_residual.py` 用 PPO 训练残差专家的残差，每个 episode 从学生到达的状态开局（`--stage lift` 或 `place`） |
| `assignment/training/planning/` | planner（`agent.py`）、带重新定位和整段打分开关的 planner（`relocalize.py`，开关全关时与 baseline 相同）、官方评估（`evaluate.py`）、子目标生成（`goals.py`）、带 proprio 输入的无规划 agent（`proprio_agent.py`，评估时读 `env.proprio()`，只作诊断，只能用诊断脚本评估）、带指令目标变化量的无规划 agent（`command_agent.py`，只读图像，由自己返回的动作累加记忆；官方评估用 `--kind command`）、带子目标的无规划 agent（`subgoal_agent.py`，第一帧生成子目标，官方评估用 `--kind subgoal`，带事件记录的评估用 `--variant subgoal`）、带对位偏差的无规划 agent（`align_agent.py`，每次决策用估计器读当前帧，官方评估用 `--kind align`；带事件记录的评估用 `--variant align`，另记每次决策的真值，`--variant align_truth` 给策略真值作上界、另记估计值；配置里 `"estimator"` 换用别的估计器）、测试时用估计的偏差纠正手腕水平动作的 agent（`servo_agent.py`，方案 3.8：抓取纠正 `grasp_correct`、放置纠正 `place_correct`、手指复位 `open_fingers`，另有默认关闭的 `finish_close`、`release_hold`、`grasp_wait`（纠正时等对准再下降、合拢）、`place_settle`（箱子到塔顶后锁住一段时间，Experiment 12.10 节），以及方案 3.10 的规则（都默认关闭，Experiment 第 13 章）：`reapproach`、`reapproach_fallen`（停住后重新接近：升高、横移到目标、下降后交还策略）、`upright_estimator`（目标改为最近的立着的箱子）、`reapproach_count`（按计数网络读出的塔高决定横移前升多高）、`upright_first`（先抓立着的）、`skip_fallen`、`skip_high_z`（不抓倒着的，只信手高时的读数）、`reapproach_lock`（交还后锁住横移）、`place_shift`、`place_wait`、`place_lower`（放置时挪动、等待、慢放）；`upright_first_entry`（只在开始往下抓的那一刻判断是否对着倒着的箱子）、`prealign`（开始往下抓前在高处按估计对准）、`close_before_lift`、`release_settle`、`delay_release`、`lower_release`（策略要张手而估计箱子离塔顶超过阈值时，不张手、继续下降）、`tower_zone`、`zone_wait`（空手在上次松手处附近不许往下走；卡住时重新接近）；`end()` 另存每次决策的新估计器读数 `servo_upright` 和指令变化 `servo_command`，供 `scripts/test/rule_audit.py` 离线核对；世界模型的安全检查在 `safety_agent.py`（`SafetyAgent` 按预测箱子数否决，`--kind safety`；`LossSafetyAgent` 用"塔损失"读出头，只在靠近塔时检查，可换候选、停一块或 `freeze` 冻住，`--kind safety_loss`；`ReleaseTimingAgent` 比较马上松手和推迟松手，`--kind release_timing`；Experiment 13.7、13.9 节）；官方评估用 `--kind servo`，带事件记录的评估用 `--variant servo`，`--variant servo_truth` 纠正用真值作上界）、世界模型挑候选的 agent（`wm_select_agent.py`，方案 3.9：在 servo agent 上，抓取和往塔上放的阶段采样多条候选，世界模型想象后用 `wm_readout.py` 的读出头打分；官方评估用 `--kind wmselect`，带事件记录的评估用 `--variant wmselect`；`correct_imagined` 想象时用纠正后的水平动作，`grasp_heads` 抓取阶段另用一个读出头文件（如 16 块的），`grasp_score` 抓取打分 `held`、`count` 或两者相加 `both`，`offsets` 在纠正生效时以纠正目标的水平偏移为候选；`--variant wmbranch` 另把候选在仿真器里真实执行一遍、记录真实结果，Experiment 12.4 节）。`evaluate.py` 的结果文件名里，路径类的配置值只取最后两段，超过 150 个字符的配置标签换成配置的哈希（报告里仍存完整配置）；`--record`（默认关闭，用户 2026-12-13 同意）另存每条 episode 的真值、proprio、每一步执行的动作、每步的放置数、agent 的 `end()` 数组和事件，放在 `<out-dir>/record/<报告名>/episodes/`，格式同 `diagnose_failures.py`，可直接用 `failure_kinds.py`、`tower_departures.py` 等分析；它不改变 episode 和报告 |
| `cube_pick/` | MuJoCo 仿真器 |
| `scripts/test/` | 诊断工具：`diagnose_failures.py`（带事件记录和视频的评估，另存每个控制步的箱子真值 `truth_*` 和 proprio `proprio`，两者只供离线分析，agent 读不到；2026-12-12 之前的运行没有 `proprio`；`--variant align_oracle` 是把手对准的上界，存档的实验记录 [Experiment_20261208](docs/cn/archive/Experiment_20261208.md) 实验 8）、`replay_subgoals.py`（离线复算子目标规则）、`compare_runs.py`（多次运行的同场景配对比较）、`tower_departures.py`（已在塔里的箱子怎么离开的：被抓走、被手碰倒、被手里的箱子撞倒、没有接触；以及只算稳定在塔里的箱子时的峰值，读 `diagnose_failures.py` 存的真值，要 `PYTHONPATH=.:scripts/test`；回到塔里且最大位移不超过 10 mm 的不算离塔，那只是手接触）、`attempt_outcomes.py`（每次抓取尝试的结果：放好、抬起后掉落、没抬起来；`--by-script-order` 按是否抓脚本计划的下一个箱子分组；`--by-alignment` 把对准上界的运行按抓取开始时手是否已对准分组）、`demo_offline_error.py`（策略在脚本示范上的离线预测误差，按脚本阶段分组，存档实验记录的实验 5）、`demo_coverage.py`（评估运行的每一帧离脚本示范有多远，以及抓取结果和它的关系，存档实验记录的实验 5）、`evaluate_expert.py`（残差专家从留出的学生状态出发的成功率：按塔高、按开局偏差、按开局时手的高度，以及残差的腕部步长；存档实验记录的实验 9；`--stage place` 评估第二阶段，即做到放好）、`expert_label_probe.py`（只用学生的输入能否预测残差专家的标签，存档实验记录的实验 10）、`command_memory_check.py`（累加的指令目标变化量与真值的差，存档实验记录的实验 11）、`memory_probe.py`（哪种合规的记忆能帮助预测专家的动作：变化量、历史帧、第一帧，存档实验记录的实验 11；要 `PYTHONPATH=.:scripts/test`）、`render_grasp_frames.py`（回放学生的闭环记录，渲染抓取阶段的图像）、`generate_alignment_frames.py`（不运行策略，在仿真器里生成带对位偏差真值的图像）、`alignment_estimator.py`（从图像估计对位偏差，存档实验记录的实验 10）、`stage_analysis.py`（每级抓取结果、是否抓格子顺序的下一个、各级的到达和停手、掉落位置、离塔、短暂计数、手停住时执行 8 块的触发，Experiment 5.5、6.2、6.3 节）、`failure_kinds.py`（所有失败按种类分、松手时与塔顶的水平距离，Experiment 6.3 节）、`grasp_geometry.py`（每次抓取开始时腕部相对脚本抓取位姿的偏差和最大合拢程度，没抬起来的按没对准、合拢不到位分；读 `diagnose_failures.py` 存的 `proprio`）、`chunk_sizes.py`（停手帧、抓取前后的帧和示范各阶段上预测的每块动作大小，停手帧最近邻的示范阶段，要 GPU）、`paired_eval.py`（两次官方评估的同场景配对差和标准误）、`goal_order_check.py`（子目标文件所用脚本的抓取顺序与格子顺序是否一致）、`variable_labels.py`（方案 3.6：在闭环记录上用脚本打标签，`--check` 核对标签，另按腕部水平、高度、手指分组，按学生状态的种类和运行中的脚本的阶段交叉分组，Experiment 10.4 节）、`variable_probe.py`（哪个候选变量帮助预测脚本的动作）、`render_student_frames.py`（回放闭环记录，渲染 128 px 和 384 px 的帧和变量）、`generate_variable_frames.py`（在仿真器里生成带已知变量的图像，只在样本不够时用）、`closed_loop_gate.py`（在 `best.pt` 带事件记录的评估的帧上，按手的阶段、腕部高度和真实对位偏差分组，检查一个权重预测的腕部高度是否满足方案 3.7 第五轮的要求，不满足时退出码为 1，Experiment 10.8 节）、`policy_divergence.py`（同样的帧上比较几个策略预测的高度、横移和手指变化，10.7 节）、`target_audit.py`（训练前审计：闭环帧在 latent 上最近的训练用学生状态和示范帧给出的目标，`--rules` 是 `StudentLabelData` 规则的 JSON，10.7 节）、`reapproach_dev.py`（方案 3.10：从闭环记录里停住、压住不放、往塔上放掉落、塔被碰掉（`knock`）、悬空张手后掉落（`air`）、刚放好一个（`next`）等状态接着跑 agent，`--kind` 选 servo 或安全检查的 agent，按记录恢复手的上次松手位置，`--record` 存成诊断格式，`--oracle` 用真值目标作上界）、`rule_audit.py`（在 `evaluate.py --record` 的记录上离线核对重新接近和不抓倒着的触发时机与误判）、`render_record.py`（把带动作的记录回放成标注规则的视频）、`gate_audit.py`（在带记录的评估上离线核对世界模型能否在塔损失之前报警：按记录的动作回放、编码、想象，`--loss-thresholds` 用"塔损失"读出头，`--near-tower` 只统计靠近塔的检查）、`primitive_branch.py`（抓取、放置原语的候选在仿真器里真实执行，并与世界模型的打分比较，`--horizon 32` 在想象里接上策略）、`estimator_closed_loop.py`（几个估计器读同样的回放渲染帧，按手是否靠近箱子和真实偏差分档比较，Experiment 12.8 节）、`align_error_by_group.py`、`rise_leak.py`（按同样的分组看估计的对位偏差的误差；训练时学生状态的对位偏差输入和碰箱帧的 latent 近邻，10.8 节）、`diagnosis_agents.py` 和 `sim_branch.py`（掉落后切换见 存档实验记录的实验 1，teacher 接管和脚本接管见实验 3；仿真器打分实验尚未运行过） |
| `scripts/` | 课程原有的入口脚本，以及以后会反复用的工具：`replay_demos.py`（回放自采的脚本示范，核对与记录是否一致，并录带标注的视频）、`replay_dagger.py`（同样回放 DAgger 数据，另外核对标签并录下标签执行出来的片段）、`watch_train.py`（等训练到某一步的验证、loss 非有限、日志停止增长或驱动进程结束时退出）。为某个实验或诊断写的脚本放 `scripts/test/` |
| `scripts/runpod/` | Pod 的开机初始化和环境安装脚本 |
| `scripts/gcp/` | Google Cloud VM 的环境脚本（`env.sh`，见 3.1 节） |
| `tests/` | 单元测试：`python -m unittest discover -s tests -v`（先设好 `MUJOCO_GL=egl`，否则有 1 个测试报错。GCP 上设好之后仍有 1 个报错：`test_recording_v2.CollectorCLI` 把子进程的 `PYTHONPATH` 换成临时目录，而 `.venv` 里没有安装本仓库，子进程 import 不到 `cube_pick`；与代码无关） |

## 2. 协作约定

- **用中文回复用户**，包括简短的进度通知。仓库里的文档也用中文；代码、命令、标识符保持原样。
- **跟用户说时间一律用纽约时间**（用户 2026-12-12 定），包括进度、预计完成时间和日志里的时刻。机器和日志用的是 UTC，要换算：冬令时（EST）是 UTC−5，夏令时（EDT，3 月第二个周日到 11 月第一个周日）是 UTC−4。不确定时用 `TZ=America/New_York date` 核对。
- **新的分析口径先和用户确认**。不要自行发明分类、阈值或标签，然后写进脚本、输出或视频。优先使用仓库已有的信号，例如 `signals.events`。
- **不破坏基线复现**。新的 planner 或策略做成新类、新参数或新脚本，保证官方命令仍能复现基线结果。
- **不同的训练流程用各自的入口文件**（用户 2026-11-22 定）。DAgger 微调是 `finetune_dagger.py`，标准微调 `finetune_policy.py` 不为它改动；要复用的类和函数从已有文件导入。
- **汇报和文档里不用自己起的叫法**（用户 2026-11-26 定）。直接说做了什么，例如"把腕部水平方向的动作换成用真值算出的动作"，不要另起"补丁"这类名字；用户已经在用的词可以用。
- **方法要有新意、讲得成故事**（用户 2026-11-26 定）。这是要写成报告的课程项目：改脚本这类手写规则只作对照和上界，不当作方法本身；其他组 12 月 1 日展示的做法可以作对照，不照搬（用户 2026-12-08 定）；提方案时说明与最接近的近期工作有什么不同，引用核对过的 2024 年以后的文献（在 `docs/cn/archive/Policy_20261208.md`）。
- **测试时 agent 只读两路相机图像**（课程 TA 的答复，2026-12）。评估的 agent 不能调用 `env.proprio()` 或读任何仿真器状态；proprio 和特权状态只用于训练。自己执行过的动作可以作为记忆，但要从 0 开始累加（指令目标从开局以来的变化量），因为腕部指令目标的绝对值泄露了第一个箱子的位置。读真值的运行只作诊断或上界。详见 [Experiment.md](docs/cn/Experiment.md) 1.2 节。
- **最后可能还有留出的测试集**（导师的说法，用户 2026-12-12 转述）：不一定能为它预先在仿真器里渲染子目标，所以最终系统不能依赖为评估场景渲染的子目标文件（包括官方的 `goals.npz`），只能用测试时从图像得到的信息，例如从第一帧生成子目标；渲染的子目标只作对照和上界。
- **评分要求允许改什么**（课程的评分要求，用户 2026-12-12 转述）："You may change how evaluate.py builds your agent. Do not change the scenes, seeds, horizon, target count or metric." 也就是可以改 `evaluate.py` 构造 agent 的方式（agent 的类、参数、读哪些文件，例如自己生成的子目标），但不能改场景、seed、episode 长度（1795 步）、目标箱子数（4）和指标（`max_placed`）。评估时可以提高相机分辨率（课程 TA 的答复，2026-12-12；官方脚本的 `--resolution`，默认 128）：报告里要写明分辨率，处理更大图像多花的时间计入 agent 的用时（官方脚本每条 episode 记录的 `agent_s`）。不改官方评估的流程：384 px 的渲染与现有的 128 px 渲染并列（都在环境一侧），估计器处理它的时间在 `agent.step` 里，自然计入用时；世界模型和策略都是在 128 px 上训练的，提高分辨率时它们的输入仍要是 128 px。
- **代码保持简洁，错误优先暴露**。不写防御性代码和 fallback：不用 `try/except` 吞掉异常或换成默认结果；不用 `x or 默认值` 这类写法掩盖本应存在的输入；不自动退回 CPU 或别的配置；不对不会越界的下标做截断。出了问题就让它直接报错，再去修根因。输入不对时显式 `raise`（例如目录里没有 episode）是应该的。可以保留的分支只有两种：断点续跑时跳过已完成的项；语义上本来就可能为空或不发生的情况（例如没有触发接管的 episode），这种要在 docstring 里写明。
- **评估一律用官方脚本 `assignment.training.planning.evaluate`**（用户 2026-12-08 定）。要做失败分析时加 `--record`，不再另跑一次带事件记录的诊断；开发用的检验也默认带记录（用户 2026-12-13 定）。开发阶段只用采样 seed 0，场景数与之前的评估一致（`--scenes 100 --sample-seeds 0`）；方法定下来之后，最终评估才跑全部 seed（`--scenes 300 --sample-seeds 0 2 3`）。新方法与已有的对照结果同场景配对。官方脚本不记录每次抓取的事件，要做抓取层面的分析时先问用户。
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
checkpoints/torch-hub/                            DINOv2 ViT-B/14（torch.hub，用时设 TORCH_HOME=checkpoints/torch-hub；方案 3.6 的估计来源之一）
```

自己采集的数据放在 `dataset/` 下，目录名带后缀 `-self-collected`。2026-12-08 重新开始后，哪些还能用见 [docs/cn/Handoff.md](docs/cn/Handoff.md) 第 3 节。已用过的场景号：脚本示范 600000–603804，DAgger 从 610000 数起，生成的对位偏差图像从 630000 数起，按格子顺序的脚本示范 640000–643713，自己的闭环记录（`dataset/self-rollouts-self-collected/`）650000–651236，生成带已知变量的图像预留 660000 起，检验脚本（`close_pose_check.py`、`lateral_grasp_check.py`）用 670000 起，方案 3.9 的闭环记录 680000 起（第一轮 `r1-servo-stuck`），新估计器的闭环检验 685000 起（`r1e-check`），方案 3.10 的调参用 690000 起；新的采集换一段没用过的。采集可以断点续跑，已有的 episode 会跳过。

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
# 带指令目标变化量输入的策略：加 --kind command；带子目标输入的策略（finetune_goal.py）：加 --kind subgoal
```

最终评估用 `--scenes 300 --sample-seeds 0 2 3`。驱动脚本的写法参照 `outputs/train/bl-dagger-command-10k/run_step1.sh`：先 source 环境脚本，顺序执行，每一项结束往 `status.log` 写一行。

**带事件记录的评估和失败分析**（循环和 seed 与官方脚本相同，另存每次抓取的事件、箱子真值、逐帧 latent 和视频）：

```bash
PYTHONPATH=.:scripts/test python scripts/test/diagnose_failures.py --policy <权重> --config '{"generate":16,"execute":1,"noise":0}' --scenes 100 --workers 8 --out outputs/diagnosis/gcp/<名字>   # 带变化量的策略加 --variant command，带子目标的加 --variant subgoal；100 个场景 8 个进程约 15 分钟
python scripts/test/attempt_outcomes.py --runs <目录> ...     # 每次抓取：放好、抬起后掉落、没抬起来
python scripts/test/failure_modes.py --runs 名字=<目录> ...    # 逐级成功率、没放满的 episode 怎么结束
PYTHONPATH=.:scripts/test python scripts/test/tower_departures.py --runs 名字=<目录> --out <json>   # 塔里的箱子怎么离开、稳定峰值
python scripts/test/compare_runs.py --baseline <目录> --runs <目录> ...   # 同场景配对
PYTHONPATH=.:scripts/test python scripts/test/stage_analysis.py <目录>        # 每级抓取、停手、离塔、短暂计数、手停住时的触发
PYTHONPATH=.:scripts/test python scripts/test/failure_kinds.py <目录> ...    # 所有失败按种类分、松手时与塔顶的水平距离
PYTHONPATH=.:scripts/test python scripts/test/grasp_geometry.py --full-grip --runs 名字=<目录>   # 没抬起来的原因（要有 proprio 的运行）
python scripts/test/paired_eval.py <对照评估目录> <评估目录>                    # 官方评估的同场景配对差和标准误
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
- **最好的系统 `best.pt`**（用户 2026-12-13 定）：`outputs/train/best.pt`，复制自 `outputs/train/student-align-10k/policy.pt`（T1 加对位偏差输入，再混入学生状态上脚本的腕部水平方向标签，Experiment 10.1 节）。它带对位偏差输入，官方评估要加 `--kind align`（每次决策用权重 info 里的估计器 `outputs/train/estimator-vit128/estimator.pt` 读当前帧）；带事件记录的评估用 `--variant align`。每次执行 1 块 2.39，结果在 `outputs/eval/gcp/n100/student-align-10k-noise0/`；加 C 2.60，在 `outputs/eval/gcp/n100/student-align-10k-stuck200-noise0/`。新方法与它配对。
- **现在最好的系统**（2026-12-13，方案 3.8）：`best.pt` 加测试时纠正和手指复位，再加 C。官方评估 `--kind servo`，`--configs '{"generate":16,"execute":1,"noise":0,"open_fingers":true,"stuck_window":200,"stuck_radius":0.01,"stuck_execute":8}'`，平均峰值 3.04，结果在 `outputs/eval/gcp/n100/servo-a1-open-stuck200-noise0/`；不加 C 2.63，在 `…/servo-a1-open-noise0/`。方案 3.9 的新系统都没有超过它（Experiment 第 12 章），新方法仍与它配对。最终评估（300 个场景 × 采样 seed 0、2、3，2026-12-13）平均峰值 2.94，结果在 `outputs/eval/gcp/n300/servo-a1-open-stuck200-noise0/`，驱动 `outputs/servo/run_final.sh`；官方学生的最终评估不能配对，直接比较。同样设置关掉两种纠正（`"grasp_correct":false,"place_correct":false`）3.09，与 3.04 无显著差别，在 `outputs/eval/gcp/n100/servo-nocorrect-open-stuck200-noise0/`，是方案 3.10 的出发点。用户 2026-12-13 定：最好的系统改用这个关掉纠正的版本（`best.pt` + 手指复位 + C，`--kind servo`，configs 加 `"grasp_correct":false,"place_correct":false`），暂不跑它的最终评估；新方法与它配对。
- **官方峰值不去抖**：掉落的箱子碰到塔 1 个控制步也计入 `max_placed`。T3 上，只算连续 5 步稳定在塔里的箱子，平均峰值从 1.92 降到 1.66（Experiment 5.5 节）。主指标仍用官方峰值；稳定峰值由 `tower_departures.py` 从带真值的诊断记录算出，只作分析。
- **分级评估**：

  | 阶段 | 规模 | 配对差的标准误 |
  |---|---|---|
  | 确认 | 100 场景 × seed 0 | 约 0.13–0.15 |
  | 最终 | 300 场景 × seed 0、2、3 | 约 0.05 |

- **主指标**是 `max_placed`，即 episode 内目标区连通堆叠数的峰值。同时报告 ≥1 到 4 的比例和平均终值。
- `docs/cn/Experiment.md` 的组织（用户 2026-12-10 定）：第 3 章"方向与方案"跟踪方向的状态，每个经用户批准的方案是 3.x 小节。方案正文始终是当前的完整计划：用户修订计划（改做法、参数、顺序、取舍规则）时，直接改写正文中对应的条目，不在旧计划后面打补丁，也不把修订写进"进展"（用户 2026-12-12 定）；正文不随结果改写，"进展"只记批准日期和结果，每条一行并链接到结果；下一步方案先报告给用户，批准后才写成新的 3.x。每个方案的实验是一章，其下每个实验一节。新的实验写成对应方案那一章里的一节，分目的、配置、结果、结论四小节：检验的假设直接用文字写出来，不用代号；配置只写相对对照改了什么；结果只放支撑结论的汇总表；结论只说差别是否显著（标准见 Experiment 1.3 节），不写配对差、标准误、p 值。同时更新第 2 节、第 3 章的方向表和对应方案的"进展"。
- **每个配置的失败诊断写在它的 100 个场景评估结果后面**（用户 2026-12-12 定）：结果小节里先放官方评估的汇总表，接着是这个配置的带事件记录的诊断（每级抓取、失败种类、没抬起来的原因等），用四级标题分开，不另起一章。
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
