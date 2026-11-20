# Baseline 分析

## 1. 三层策略

| 层 | 形式 | 输入 | 来源 |
|---|---|---|---|
| 规则脚本 `ScriptedStackPolicy` | 手写控制器，失败后重试 | 仿真器真值 | [scripted.py](../assignment/training/data/scripted.py)；子目标图像由它生成 |
| Teacher `ChunkMLP` | 4 层 MLP，对脚本做行为克隆（DART 式加噪） | 190 维特权特征（位姿、接触力、质量、摩擦） | [teacher.py](../assignment/training/data/teacher.py)；录制了 2 万条示范 |
| 学生 `DFPolicy` | Diffusion Forcing，输出 16 个动作块（8 s） | 单帧图像的 192 维 latent | [policy.py](../assignment/training/training/policy.py)；模仿 teacher |

Baseline planner（`GoalPlanningAgent`）：每 0.5 s 让学生采样 16 条候选，用世界模型想象，选终点 latent 离当前子目标最近的一条，执行第一块。

## 2. 评估方式

- **协议**：300 个验证场景 × 3 个 seed（0、2、3），每个 episode 1795 步；比较方法时用相同的场景和 seed 做配对。
- **指标**：`max_placed`，即 episode 内目标区连通堆叠数的峰值（瞬时值，不要求保持）。
- **噪声**：同场景同 seed 下"有规划 − 无规划"的配对差，均值 +0.14，标准差 1.25。100 个 episode 的 95% 置信区间约 ±0.25，900 个约 ±0.08。
- **数据来源**：Hugging Face `YongYong/cis6280-stack-world-models-v2` 的 `eval/planning-val300/`（学生）和 `bc/step-050000.pt.eval-val-t4.json`（teacher）。

## 3. 官方结果

### 学生策略（300 场景 × 3 seed）

| 方法 | ≥1 | ≥2 | ≥3 | 4 | 平均峰值 | 平均终值 |
|---|---|---|---|---|---|---|
| 无规划（单采样） | 81.4% | 35.7% | 8.6% | 1.1% | 1.27 | 1.02 |
| 有规划（16 候选） | 85.2% | 41.4% | 11.8% | 2.4% | 1.41 | 1.16 |

终值是第 1795 步的计数。约 20% 的 episode 终值低于峰值，但计数不含正被手接触的箱子，所以不一定是倒塌。

### Teacher（200 场景，无噪声，仅作上限参考）

| ≥1 | ≥2 | ≥3 | 4 | 平均峰值 |
|---|---|---|---|---|
| 99.0% | 96.0% | 70.0% | 50.5% | 3.16 |

### 逐级条件成功率（已有 k 个时放成第 k+1 个的比例）

| | 第 1 个 | 第 2 个 | 第 3 个 | 第 4 个 |
|---|---|---|---|---|
| Teacher | 99% | 97% | 73% | 72% |
| 学生，无规划 | 81% | 44% | 24% | 13% |
| 学生，有规划 | 85% | 49% | 28% | 20% |

### 时间

有规划时四次放置的中位时刻为第 316 / 760 / 1160 / 1576 步，每次约 400 步，1795 步刚够放 4 个。

## 4. 本地环境（Windows，GTX 1650）

```powershell
# Python 3.12 虚拟环境（uv 会下载独立的 Python，不影响系统）
pip install uv
uv venv --python 3.12 --seed .venv

# 驱动 526.56 只支持到 CUDA 11.8，所以 torch 用 2.7.1+cu118，其余按锁定文件
.venv\Scripts\python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
findstr /v "^torch==" requirements-worldmodel-lock.txt > "$env:TEMP\req.txt"
.venv\Scripts\python -m pip install -r "$env:TEMP\req.txt"
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\python scripts/fetch_assets.py

# 权重和子目标图像
$env:HF_HUB_DISABLE_XET = "1"
.venv\Scripts\hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/model.pt policy/df-smwm-c1-sigma04/policy.pt --local-dir checkpoints
.venv\Scripts\hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --include "goals/scripted-val300-every80/*" --local-dir dataset
```

与官方环境的差异：torch 版本（2.7.1 对 2.14.0）、渲染后端（Windows 默认 GL 对 Linux EGL，初始帧平均像素差 0.4/255）、精度（fp32 对 bf16）。mujoco 和 numpy 与锁定版本一致。

## 5. 失败诊断

```powershell
# 前 15 个验证场景（-Scenes N 可改条数），baseline planner，seed 0；后台运行，可中断后重跑，已完成的 episode 会跳过
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\test\run_diagnosis.ps1           # 启动
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\test\run_diagnosis.ps1 -Status   # 进度
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\test\run_diagnosis.ps1 -Stop     # 停止

# 只汇总已完成的 episode
.venv\Scripts\python scripts/test/diagnose_failures.py --summarize-only --out outputs/diagnosis/goal-c16
```

[scripts/test/diagnose_failures.py](../scripts/test/diagnose_failures.py) 沿用官方评估的循环和 seed，另外记录每步的仿真器真值，用 [signals.py](../assignment/training/data/signals.py) 的 `events` 标注事件，并在 1795 步后执行仿真器自带的撤手和 3 秒静置检查，得到验证后的最终堆叠数。

速度：GTX 1650 上每次重规划约 0.3–0.4 s，瓶颈是策略采样的 GPU 计算，多进程无法加速；fp16 在这张卡上比 fp32 慢约 3 倍。

### 结果（15 个场景，seed 0，baseline planner）

输出在 `outputs/diagnosis/goal-c16/`（`summary.json`、每条 episode 的 `episodes/<seed>.json|npz`、`videos/`）。

| ≥1 | ≥2 | ≥3 | 4 | 平均峰值 | 平均终值 | 验证后平均 |
|---|---|---|---|---|---|---|
| 80% | 40% | 13% | 0% | 1.33 | 1.13 | 1.20 |

每条 episode 的平均事件数：抓取尝试 2.93，抬起 1.67，抓取失败 1.07，掉落 0.40，放置 1.33，倒塌 0.07，落地 0.13，重抓 0.07。

## 6. 问题分析

### 6.1 起点：视频观察

逐条看完 15 条视频后的观察：主要错误集中在**抓取**和**子阶段判断**，另有一两条倒塌。子阶段判断有两种表现：

- (a) 子阶段已经做完，却没有判定通过，之后策略不再推进。
- (b) 子阶段没有完成，却判定通过，之后观察和子目标不一致。

本节先说明子阶段是怎么判定的（6.2），再用保存的数据复算判定过程（6.3），把上面两种表现对应到具体机制和证据（6.4）。

### 6.2 子阶段判定规则

规则只有一个条件（[agent.py](../assignment/training/planning/agent.py) 的 `goal_index`）：当前帧 latent $z$ 到当前子目标 $g_m$ 的距离，小于 $g_m$ 与上一个子目标距离的 $\tau = 0.25$ 倍，下标就加一。

$$\|z - g_m\|_2^2 < \tau\,\|g_m - g_{m-1}\|_2^2 \;\Rightarrow\; m \leftarrow m + 1$$

与直觉不同的四点：

1. **子目标不是语义阶段。** 它是规则脚本在同一场景跑出的参考轨迹，每 80 步截一帧，每个场景 18–22 帧（[goals.py](../assignment/training/planning/goals.py)）。很多帧是"箱子还在手里搬运"这样的瞬态。
2. **判定只看单帧 latent 的 L2 距离。** 没有"是否抓住、是否放稳"的判断。阈值是相对的：相邻两个子目标越像，绝对阈值越严。
3. **下标只进不退，且必须逐个通过。** 错过一个，后面的全部轮不到；箱子掉落或塔倒塌后也不会回退。
4. **策略看不到子目标。** 子目标只决定 16 条候选里执行哪一条，不改变策略生成什么候选。

### 6.3 离线复算

```powershell
.venv\Scripts\python scripts/test/replay_subgoals.py --run outputs/diagnosis/goal-c16
```

[scripts/test/replay_subgoals.py](../scripts/test/replay_subgoals.py) 不做仿真：它把子目标图像重新编码，在每条 episode 保存的逐帧 latent 上重放 6.2 的规则。重放得到的下标与运行时记录的下标逐帧一致（15 条均为 100%），所以下面的量就是 planner 运行时实际用到的量。完整结果在 `outputs/diagnosis/goal-c16/subgoal_replay.json`。

| 量 | 定义 |
|---|---|
| `d/gap` | $\|z_t - g_m\|_2^2 \,/\, \|g_m - g_{m-1}\|_2^2$，小于 0.25 时通过 |
| 子目标画面中的已放置数 | 参考轨迹在该子目标所在时刻已放置的箱子数（`goals.npz` 的 `steps` 与 `sub_steps`） |
| 实际已放置数 | 环境的 `info['placed']` |
| 抓取尝试 | [signals.py](../assignment/training/data/signals.py) 的 `grasp_attempt` 事件 |

子目标编号从 1 开始，与视频左上角的 `subgoal k/N` 一致。

| 场景 | 峰值 | 放置时刻（步） | 抓取尝试次数 | 最后一次抓取尝试（步） | 结束时的子目标 | 在该子目标上的步数 | 期间最小 `d/gap` | 该子目标画面中的已放置数 / 结束时实际 | 更靠后且曾达标的子目标数 |
|---|---|---|---|---|---|---|---|---|---|
| 100035 | 3 | 251, 659, 1357 | 6 | 1789 | 12 / 18 | 555 | 0.40 | 2 / 2 | 3 |
| 100038 | 2 | 307, 901 | 3 | 1330 | 12 / 19 | 460 | 0.63 | 2 / 2 | 4 |
| 100057 | 1 | 324 | 5 | 1361 | 3 / 18 | 680 | 0.48 | 0 / 1 | 9 |
| 100060 | 2 | 409, 752 | 6 | 1276 | 8 / 19 | 1185 | 0.41 | 1 / 2 | 5 |
| 100069 | 1 | 279 | 3 | 956 | 12 / 19 | 520 | 0.42 | 2 / 1 | 3 |
| 100072 | 1 | 387 | 1 | 75 | 7 / 19 | 225 | 0.27 | 1 / 1 | 6 |
| 100078 | 0 | — | 1 | 79 | 3 / 19 | 1665 | 0.80 | 0 / 0 | 3 |
| 100085 | 1 | 290 | 2 | 726 | 7 / 19 | 1070 | 0.27 | 1 / 1 | 4 |
| 100087 | 3 | 330, 817, 1301 | 5 | 1702 | 14 / 19 | 40 | 0.45 | 3 / 1 | 3 |
| 100098 | 2 | 308, 1346 | 3 | 1514 | 13 / 19 | 210 | 1.33 | 3 / 2 | 3 |
| 100102 | 0 | — | 2 | 1683 | 2 / 19 | 100 | 1.48 | 0 / 0 | 5 |
| 100137 | 2 | 250, 539 | 2 | 400 | 8 / 18 | 1300 | 0.32 | 2 / 2 | 6 |
| 100145 | 1 | 337 | 3 | 1553 | 7 / 19 | 500 | 0.27 | 1 / 1 | 6 |
| 100152 | 0 | — | 1 | 73 | 2 / 22 | 1320 | 0.27 | 0 / 0 | 7 |
| 100164 | 1 | 331 | 1 | 77 | 3 / 19 | 1615 | 0.64 | 0 / 1 | 7 |

"更靠后且曾达标"指：编号大于结束时子目标、且在整条 episode 的某一帧上 `d/gap` < 0.25 的子目标个数。它只说明这些画面出现过，不代表按顺序也能逐个通过。

### 6.4 发现

样本只有 15 条，下面的数字说明现象存在，不能当作比例的精确估计。

**F1　子目标序列全部中途停住。** 15 条中没有一条到达最后一个子目标，结束时停在第 2–14 个（共 18–22 个）。在最后停留的子目标上，中位 555 步、平均 763 步、范围 40–1665 步（总长 1795 步，参考轨迹每个子目标只占 80 步）。全程共 98 次推进，没有一次跳过子目标。对应规则第 3 点。

**F2　卡住的同时，后面的子目标匹配得上。** 每条 episode 都有 3–9 个更靠后的子目标曾经达标，但因为必须逐个通过而没有被激活。例如 100164 卡在 subgoal 3，而 subgoal 4–8 的最小 `d/gap` 依次为 0.22、0.04、0.02、0.01、0.08。对应规则第 3 点。

**F3　做完却不推进，卡在瞬态子目标上。** 对应表现 (a) 和规则第 1、2 点。
- 100164：第 180 步推进到 subgoal 3。它取自参考轨迹第 240 步，而参考轨迹第 282 步才放下第一个箱子，所以画面里箱子还在手上。它的 gap 是 16（该场景最小，全部子目标的中位数是 50），绝对阈值只有 4。此后 `d/gap` 最小只到 0.64；第 331 步放好第一个箱子后，画面更不可能再像它。
- 100057：第 324 步已放好第一个箱子，下标仍在 subgoal 1，第 540 步才通过。
- 结束时停留的子目标，gap 中位数是 38，低于全部子目标的 50。

**F4　掉落或倒塌之后，下标仍按参考序列推进。** 对应表现 (b) 和规则第 2、3 点。98 次推进中，被判通过的子目标画面里的已放置数与当时实际已放置数相比：89 次相等，7 次更多，2 次更少。
- 7 次"更多"中有 5 次是真实的不一致，集中在两条 episode。100069 的第二个箱子在第 741 步掉落，实际只有 1 个，下标却在第 770–1275 步连续通过了 subgoal 8–11（画面里都是 2 个）。100087 在第 1304 步倒塌后，第 1755 步通过了 subgoal 13（画面里 2 个，当时实际 0 个）。
- 另外 2 次（100060 第 405 步、100072 第 370 步）发生在实际放置被计入之前的 4 步和 17 步，属于时间边界，不算不一致。
- 2 次"更少"都在 100057（见 F3）。
- 结束时，子目标画面里的已放置数比实际多的有 3 条（100069、100087、100098），比实际少的有 3 条（100057、100060、100164），相等的 9 条。

**F5　长时间没有抓取尝试。** 这是事件记录里的现象，原因未定（见 6.5）。
- 放好之后不再尝试：100072、100137、100164 在最后一次放置之后的 1408、1256、1464 步内没有抓取尝试。
- 一次失败之后不再尝试：100078 在第 164 步掉落后、100152 在第 83 步抓取失败后，直到结束都没有新的抓取尝试。
- 两次尝试之间间隔很长：100098 第 308 步放好后到第 1121 步才再次尝试；100145 是第 337 步到第 1286 步；100102 是第 117 步到第 1683 步。

### 6.5 尚未验证的推断

| 推断 | 依据 | 验证实验（未运行） |
|---|---|---|
| H1　过期的子目标在主动拖住策略。planner 选的是"8 秒后最像当前子目标"的候选，子目标过期后会偏向让画面停在过去的候选。 | F3 与 F5 同时出现在 100164、100072、100137。但也可能是策略自己停手。 | 同 seed 重跑这三个场景，到最后一次放置为止沿用 baseline 的选择，之后改为始终执行第 1 条候选（不看子目标），看是否恢复抓取。再用无子目标的 `LatentPolicyAgent` 重跑全部 15 个场景作对照。 |
| H2　latent 距离主要由手的位姿决定，对箱子状态不敏感。画面里手占的像素远多于箱子，而世界模型的防坍缩项（逆动力学）只要求 latent 保留能还原动作的信息。 | F4 中 100069 的 4 次通过。 | 在 latent 上训练探针预测已放置数和是否持有箱子。 |
| H3　世界模型的预测误差不是主要瓶颈。 | 无直接依据，需要排除。 | 用仿真器代替世界模型给 16 条候选打分（子目标规则和距离不变），与 baseline 配对比较，并记录每条候选的真实结果。 |

H1 和 H3 的实验代码已写好但没有运行过：`scripts/test/diagnose_failures.py --variant switch|sim`，实现在 [scripts/test/diagnosis_agents.py](../scripts/test/diagnosis_agents.py) 和 [scripts/test/sim_branch.py](../scripts/test/sim_branch.py)。H3 的实验只能排除世界模型这一个因素；它保留了子目标规则，不能单独回答"策略给出的候选里有没有好的"。
