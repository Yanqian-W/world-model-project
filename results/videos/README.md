# Videos

Seven short videos of recorded episodes. They follow the project's story: the course baseline against the final system, a full episode of the final system, the two test-time rules that made the biggest difference, what correcting the wrist with the true hand-to-box offset would buy, and the failures that remain. The write-up behind each video is in [`docs/cn/Experiment.md`](../../docs/cn/Experiment.md) (in Chinese); the section is given with each video. A Chinese version of this page is [README_CN.md](README_CN.md).

## How to read them

- **The task.** A 22-joint hand on a 3-DoF wrist stage has 1795 control steps (0.1 s each) to stack four boxes on the green goal zone. The agent sees only the front and side camera images at 128 px and remembers its own actions; the videos are rendered larger for viewing.
- **Layout.** Each row is one episode. Its three panels are the front camera, the side camera and a close-up that follows the palm from the side. Compared runs share the same scene, one row each, so they can be followed step by step.
- **Header.** The run, the control step, the official placed count at that step and the peak so far. "stall rule: executing 8 blocks" marks the rule that executes eight blocks at once when the hand has stalled. Video 5 adds the commanded wrist height, how far the hand is held above that command (a hand resting on a box) and the finger closure (0 open, 1 closed).
- **Names.** The final system is the final policy (the policy after all training stages) together with the offset estimator, the stall rule and the finger reset. The demonstration-tuned policy is the course's policy fine-tuned on the scripted demonstrations, the first training stage.
- **Speed.** Unless noted, one frame every 5 control steps at 15 frames per second: 7.5 times real time.
- **Episode end.** An episode stops early once all four boxes have stayed stacked for 10 control steps; that row then keeps its last frame, marked "(episode ended)".
- **Rendering.** The frames are drawn from the recorded state at each control step (the hand's 25 joints and the four boxes' poses), not by re-running physics, so what is shown is exactly what happened in the episode. Scene numbers are validation scenes; policy seed 0.

## The videos

### 1. Course baseline vs. this project

[`01-baseline-vs-best.mp4`](01-baseline-vs-best.mp4) · 1.4 MB · 24 s · 960×1098 px (3 rows of three 320 px panels) · scene 100947 · Experiment.md chapter 1

| Row | Agent | Result |
|---|---|---|
| 1 | Baseline policy, no planning (the course's released policy, sampling noise 1) | 1 box |
| 2 | Baseline planner: 16 candidates ranked by the world model against subgoal images | 2 boxes |
| 3 | This project: fine-tuned policy, image-based offset estimate, two test-time rules | 4 boxes, stacked at step 1442 |

The first two rows were rerun for this video (runs on a GPU are not bit-reproducible; in the 100-scene evaluation both stacked one box here). The third row comes from the final evaluation.

### 2. A full episode of the final system

[`02-best-system-four-boxes.mp4`](02-best-system-four-boxes.mp4) · 560 KB · 24 s · 1152×430 px (three 384 px panels) · scene 100069 · Experiment.md chapter 4

The boxes are taken in a fixed order (by their starting cell on the table) with the same grasp for all sizes. After the second box (step 543) the hand waits above the tower, as the scripted demonstrations do; at step 685 the stall rule executes 8 blocks and the hand moves on. All four boxes are stacked at step 1513.

### 3. The stall rule

[`03-stall-rule.mp4`](03-stall-rule.mp4) · 910 KB · 24 s · 960×732 px (2 rows of three 320 px panels) · scene 100549 · Experiment.md section 4.3

The demonstration-tuned policy executes the first block of each prediction. After a placement it predicts almost no motion, reproducing the 30-step pause of the demonstrations, and executing one block at a time it can stay there for hundreds of steps.

| Row | Agent | Result |
|---|---|---|
| 1 | Demonstration-tuned policy | waits 650 steps after its first box and stops for good after its second: 2 boxes |
| 2 | The same + stall rule: when the commanded wrist has moved less than 10 mm in 200 steps, execute 8 blocks | the rule gets the hand moving again (next grasp 204 steps after the first box): 3 boxes |

### 4. The finger reset

[`04-finger-reset.mp4`](04-finger-reset.mp4) · 1.0 MB · 24 s · 960×732 px (2 rows of three 320 px panels) · scene 100221 · Experiment.md section 4.6

The finger targets are accumulated from the policy's own actions, and some joints sit at their limits, so after a few grasps the fingers no longer open fully: the hand arrives with curled fingers and cannot close around the box.

| Row | Agent | Result |
|---|---|---|
| 1 | Final policy + stall rule, no finger reset | after the first box, one lifted box is lost and four more grasps fail to lift: 1 box |
| 2 | The same + finger reset: the finger targets return to the open hand each time a descent on a box starts (the final system) | 4 boxes |

### 5. Correcting the wrist from the true offset: a hand resting on a tall box

[`05-correction-truth-vs-estimate.mp4`](05-correction-truth-vs-estimate.mp4) · 720 KB · 24 s · 960×732 px (2 rows of three 320 px panels) · scene 100480 · Experiment.md chapter 5

Both rows use the final policy with the finger reset and a test-time correction that replaces the wrist's horizontal actions with a move cancelling the hand-to-box offset, without the stall rule.

| Row | The correction reads | Result |
|---|---|---|
| 1 | the simulator's true offset (a diagnostic upper bound; not allowed at test time) | 0 boxes |
| 2 | the image-based estimate | 4 boxes |

With the true offset the hand lands exactly on the grasp position of the 85 mm box, but the policy does not close: it keeps commanding the wrist down to its lower limit, and the hand rests on the box top, held 66 mm above its command, until the end. The estimate leaves the hand about 12 mm off, and there the policy closes and lifts. Over 100 scenes this failure cancels out what the true offset gains in grasping.

### 6. What the true offset can buy

[`06-truth-correction.mp4`](06-truth-correction.mp4) · 900 KB · 24 s · 960×732 px (2 rows of three 320 px panels) · scene 100221 · Experiment.md chapter 5

Both rows use the final policy with the finger reset and without the stall rule.

| Row | Agent | Result |
|---|---|---|
| 1 | No correction | the second grasp takes from step 434 to step 1062: 2 boxes |
| 2 | Correction reading the simulator's true offset (diagnostic upper bound) | aligned grasps: 4 boxes, stacked at step 1559 |

With the true offset, grasps succeed more often (75% of grasps end with the box placed, against 64% with the estimate). A more accurate estimator would move the deployable system towards this row, once the hand-on-a-tall-box failure of video 5 is dealt with.

### 7. Failures that remain

[`07-remaining-failures.mp4`](07-remaining-failures.mp4) · 340 KB · 17 s · 1152×430 px (three 384 px panels) · Experiment.md chapter 6

Three clips of the final system from the final evaluation, one frame every 2 control steps (every 3 in the last clip):

1. **The empty hand knocks the tower over** (scene 101836, steps 1560–1700). Reaching for a box beside a three-box tower, the hand hits the tower. Towers knocked by the empty hand are the most common way placed boxes are lost.
2. **A box is let go too high** (scene 100035, steps 1100–1290). The policy opens the hand while the tilted box is still above the tower top, and the box falls off.
3. **The hand rests on a tall box** (scene 100246, steps 380–640). The hand lands on top of an 85 mm box and stays there with open fingers for about 200 steps; this is the failure that the correction in video 5 makes worse.

## How they were made

- **Episodes.** The final system's rows (videos 1, 2 and 7) come from the records of the final evaluation (`evaluate.py --record`, 300 validation scenes × seeds 0, 2, 3). The other rows are single-scene recorded evaluations with the same script (`--start-seed <scene> --scenes 1 --sample-seeds 0 --record`) and the configurations of the corresponding runs in [`../README.md`](../README.md); the rows reading the true offset come from the pre-cleanup diagnosis script (git tag `experiments-full`).
- **Rendering.** [`scripts/analysis/render_states.py`](../../scripts/analysis/render_states.py) draws each frame from the recorded joint angles and box poses; video 7 joins three clips with ffmpeg.
