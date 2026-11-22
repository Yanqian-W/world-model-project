"""Unit tests for the DAgger collector: grasp-attempt spans and expert labels from a restored simulator state."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assignment.training.data.collect_dagger import EXPERT, attempt_spans, expert_blocks, restore, snapshot
from assignment.training.data.scripted import ScriptedStackPolicy
from assignment.training.data.task import StackTaskEnv, TaskConfig


class AttemptSpans(unittest.TestCase):
    def test_spans_and_who_started_them(self):
        found = [dict(step=10, event='grasp_attempt', object=0), dict(step=20, event='lift', object=0),
                 dict(step=60, event='placement', object=0),
                 dict(step=70, event='grasp_attempt', object=1), dict(step=80, event='grasp_failure', object=1),
                 # box 2 is grasped again before its release has settled: the first attempt has no end event
                 dict(step=90, event='grasp_attempt', object=2), dict(step=95, event='lift', object=2),
                 dict(step=120, event='grasp_attempt', object=2)]
        source = np.zeros(150, np.int8)
        source[65:85] = EXPERT
        self.assertEqual(attempt_spans(found, source), [(10, 60, True), (70, 80, False), (90, 151, True)])


class RestoredExpert(unittest.TestCase):
    def test_branch_from_saved_state_matches_live_expert(self):
        seed, steps = 600000, 420
        env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
        env.reset(('init', seed))
        sim = env.env
        policy = ScriptedStackPolicy(sim, 'nominal', seed, recovery=True)
        rows = [sim.history[-1]]
        for _ in range(steps):
            env.step(policy.action(sim, sim.elapsed_steps)[0])
            rows.append(sim.history[-1])
        self.assertEqual(sim.score()['object_count'], 1)        # the expert has to see the box that is already placed
        snap = snapshot(sim)
        live, live_mask = expert_blocks(sim, seed, 16)          # continues in the simulator the episode ran in
        restore(sim, snap['state'], snap['targets'], steps, rows)
        self.assertEqual(sim.score()['object_count'], 1)
        branch, branch_mask = expert_blocks(sim, seed, 16)
        env.close()
        self.assertTrue(live_mask.all())
        np.testing.assert_array_equal(branch_mask, live_mask)
        np.testing.assert_array_equal(branch, live)


if __name__ == '__main__':
    unittest.main()
