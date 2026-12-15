# Evaluation Reports

The JSON files that `assignment/training/planning/evaluate.py` wrote for the reported runs, unchanged. Each file records the policy, the agent kind and configuration, the scenes, the policy seed, the code commit (`code`) and every episode's result, including its peak stack (`max_placed`) and agent time (`agent_s`). The command behind a file is:

```bash
python -m assignment.training.planning.evaluate <policy> --kind <kind> --world-model checkpoints/jepa/smwm-c3/model.pt \
  --scenes <scenes> --sample-seeds <seed> --configs '<config>' [--goals <goals>]
```

Runs named `final-*` are at commit `ec6c521`, the cleaned-up code. The submitted code is the last commit of 2026-12-14: after `ec6c521` it adds only documentation, these reports, `slot_goals.py` and the grasp and place corrections, which are off by default; with them off the agent's actions were checked to be bit-identical to those of `ec6c521` on the same frames. The other runs are at earlier commits of the same repository, as their `code` field says. At those commits `grasp_correct` and `place_correct` were on by default: a configuration that does not name them (`n300/servo-a1-open-stuck200-noise0`) ran with both corrections on, and to rerun it with the submitted code both must be given as true.

Videos of representative episodes, with their own description, are in [`videos/`](videos/).

| Directory | Run |
|---|---|
| `n300/final-best` | The submitted system, 300 validation scenes × seeds 0, 2, 3 |
| `n300/servo-a1-open-stuck200-noise0` | The submitted system plus the grasp and place corrections (Experiment.md, chapter 5) |
| `n100/final-baseline-planner` | The course's baseline planner on the same GPU (agent time for the compute ratio) |
| `n100/servo-nocorrect-open-stuck200-noise0` | The submitted system, first 100 validation scenes, seed 0 |
| `n100/final-no-stall-rule`, `n100/final-nostudent`, `n100/student-align-10k-stuck200-noise0` | Ablations: without the stall rule (executing 8 blocks when the hand has stalled), without the student-state labels, without the finger reset |
| `n100/final-wmselect16` | The submitted system with world-model ranking of 16 candidates (readout heads) |
| `n100/final-demo-tuned-planner-slotgoals`, `n100/final-demo-tuned-noise1` | The course's planner on the policy fine-tuned on the scripted demonstrations, with subgoals in the demonstrations' order, and the same policy without planning at the same sampling noise |
| `n100/baseline`, `n100/baseline-noise0`, `n100/ft-slot-10k-*`, `n100/align-vit128-10k-*`, `n100/student-*` | The steps from the released policy to the submitted system |
