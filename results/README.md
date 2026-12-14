# Evaluation Reports

The JSON files that `assignment/training/planning/evaluate.py` wrote for the reported runs, unchanged. Each file records the policy, the agent kind and configuration, the scenes, the policy seed, the code commit (`code`) and every episode's result, including its peak stack (`max_placed`) and agent time (`agent_s`). The command behind a file is:

```bash
python -m assignment.training.planning.evaluate <policy> --kind <kind> --world-model checkpoints/jepa/smwm-c3/model.pt \
  --scenes <scenes> --sample-seeds <seed> --configs '<config>' [--goals <goals>]
```

Runs at commit `ec6c521` (the submitted code) are named `final-*`. The others ran at earlier commits of the same repository, as their `code` field says; `grasp_correct` and `place_correct` in older configurations are switches that `ec6c521` no longer has (with both false the agent is the same).

| Directory | Run |
|---|---|
| `n300/final-best` | The submitted system, 300 validation scenes × seeds 0, 2, 3 |
| `n300/servo-a1-open-stuck200-noise0` | The same with the grasp and place corrections switched on |
| `n100/final-baseline-planner` | The course's baseline planner on the same GPU (agent time for the compute ratio) |
| `n100/servo-nocorrect-open-stuck200-noise0` | The submitted system, first 100 validation scenes, seed 0 |
| `n100/final-noC`, `n100/final-nostudent`, `n100/student-align-10k-stuck200-noise0` | Ablations: without executing 8 blocks when stuck, without the student-state labels, without the finger reset |
| `n100/final-wmselect16` | The submitted system with world-model ranking of 16 candidates (readout heads) |
| `n100/final-t1-planner-slotgoals`, `n100/final-t1-noise1` | The course's planner on the first fine-tuned policy (T1) with subgoals in the demonstrations' order, and T1 without planning at the same sampling noise |
| `n100/baseline`, `n100/baseline-noise0`, `n100/ft-slot-10k-*`, `n100/align-vit128-10k-*`, `n100/student-*` | The steps from the released policy to the submitted system |
