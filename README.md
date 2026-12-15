# Vision-Only Dexterous Box Stacking with a Latent World Model

A simulated five-finger hand with 22 joints has to stack four boxes in a goal zone, seeing only two 128 px camera views. Starting from a course baseline (a latent world model, a diffusion-forcing policy and a subgoal planner), this project retrains the policy on clean scripted demonstrations and on states it reaches itself, adds an image-based estimate of the hand's offset from the box, and fixes two failure modes that appear only in closed loop. The mean stack height rises from 1.41 to 2.86 boxes.

<p align="center">
  <img src="docs/env_demo.gif" width="480" alt="Four-box stacking in VariedBoxEnv (front and side views)" />
</p>

## Results

| Agent | ≥1 | ≥2 | ≥3 | 4 | Mean boxes |
|---|---|---|---|---|---|
| Baseline policy, no planning | 81.4% | 35.7% | 8.6% | 1.1% | 1.27 |
| Baseline planner (16 candidates ranked by the world model against subgoal images) | 85.2% | 41.4% | 11.8% | 2.4% | 1.41 |
| **This project** | **99.8%** | **92.6%** | **62.4%** | **31.4%** | **2.86** |
| This project + grasp and place correction (the wrist is moved to cancel the estimated offset) | 98.9% | 93.0% | 64.2% | 38.3% | 2.94 |

- **Metric.** ≥k is the share of episodes whose stack reaches at least k boxes at some point; Mean boxes is the average peak stack height.
- **Scenes.** All rows: 300 validation scenes × policy seeds 0, 2 and 3; the baselines are the course's numbers. The reports are in [`results/`](results/).
- **Compute.** The agent takes 42 s per episode (8 parallel episodes on one NVIDIA L4); the baseline planner takes 144 s under the same conditions, so the ratio is 0.29.

## The Problem

- **Task.** Grasp four boxes (two 55 mm and two 85 mm tall, 50–60 mm wide, three materials) and stack them within 1795 control steps. The arm is a 3-DoF wrist stage; each action moves the targets of the wrist and the 22 finger joints.
- **Inputs at test time.** Only the front and side camera images. The agent may remember the actions it has taken, counted from zero, but it reads no proprioception and no simulator state, and it may not depend on subgoal images rendered for the evaluation scenes.
- **Why the baseline fails.**
  - The policy imitates noisy rollouts of a privileged teacher; only 38% of them stack all four boxes, and the teacher's choices depend on box widths that are invisible at 128 px.
  - In closed loop the policy leaves the demonstrated states, and most grasps fail because the hand is misaligned horizontally, an offset the world model's latent does not encode.
  - Two problems build up over an episode: the policy stalls in the demonstrations' pause after each placement, and the finger targets drift at joint limits until the hand closes above the box.
- **Details.** Each step of the system, with its data and loss: [`docs/cn/System.md`](docs/cn/System.md). All experiments, including what did not help: [`docs/cn/Experiment.md`](docs/cn/Experiment.md). Both are in Chinese.

## Quick Start

```bash
bash scripts/setup.sh                      # Python environment and hand meshes
source .venv/bin/activate
export MUJOCO_GL=egl                       # headless GPU rendering

# The course's world model, and this project's policy and estimator
hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/model.pt --local-dir checkpoints
hf download yqwang12/cis628-world-model-project \
  outputs/train/best.pt outputs/train/estimator-vit128/estimator.pt --local-dir .

# Official evaluation: 300 validation scenes x policy seeds 0, 2, 3
python -m assignment.training.planning.evaluate outputs/train/best.pt --kind servo \
  --world-model checkpoints/jepa/smwm-c3/model.pt --scenes 300 --sample-seeds 0 2 3 --gpus 0 --workers 8 \
  --configs '{"generate":16,"execute":1,"noise":0,"open_fingers":true,"stuck_window":200,"stuck_radius":0.01,"stuck_execute":8}' \
  --out-dir outputs/eval/best
```

- **Output.** The evaluation writes one JSON report per seed, with every episode's peak stack (`max_placed`) and agent time (`agent_s`).
- **Failure analysis.** `--record` also saves every episode for the analysis tools in [`scripts/analysis/`](scripts/analysis/).
- **Training.** The commands that train the system from scratch are in [`AGENTS.md`](AGENTS.md), section 5.

## Acknowledgments

This is a course project for CIS 6280.

- **From the course.** The MuJoCo simulator with the Sharpa Wave hand, the world model, the baseline policy, the planner and the scripted controller come from the course's World Model Gym: see [`assignment/README.md`](assignment/README.md), [`docs/SIMULATOR.md`](docs/SIMULATOR.md) and [`THIRD_PARTY.md`](THIRD_PARTY.md).
- **Code of earlier attempts.** The code of the attempts that did not help is at the git tag `experiments-full`.
