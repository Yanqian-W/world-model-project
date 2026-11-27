"""Unit tests for the residual expert: start states extracted from a rollout, the episodes started at them, and the
labels the trained expert gives to the frames of a rollout."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assignment.training.data.cache import STRIDE
from assignment.training.data.label_expert import EXPERT, label
from assignment.training.data.label_teacher import TEACHER
from assignment.training.data.residual_expert import OBS_DIM, GraspEnv, PlaceEnv, Residual, save_residual
from assignment.training.data.scripted import ScriptedStackPolicy
from assignment.training.data.signals import shaping_levels
from assignment.training.data.student_starts import RADIUS, extract
from assignment.training.data.task import FEATURES, StackTaskEnv, TaskConfig
from assignment.training.data.teacher import BCPolicy, ChunkMLP, save_bc

SEED, STEPS = 600000, 200


class GraspLevel(unittest.TestCase):
    def test_grasp_parts_sets_when_the_grasp_level_is_full(self):
        force = np.zeros((2, 6))
        force[0, :3] = 1.                                   # thumb and two more parts press box 0
        row = dict(object_hand_normal_force=force, object_pose=np.zeros((2, 7)), object_ground_contacts=np.zeros(2, int),
                   object_bounds=np.zeros((2, 2, 3)), object_hand_contacts=np.array([3, 0]), object_table_contacts=np.ones(2, int),
                   object_contacts=np.zeros((2, 2), int))
        members = np.zeros(2, bool)
        self.assertEqual(shaping_levels(row, np.zeros(3), (0., 0.), .1, members)[1], 1.)
        self.assertAlmostEqual(shaping_levels(row, np.zeros(3), (0., 0.), .1, members, grasp_parts=5)[1], .6)


class StartStates(unittest.TestCase):
    """A rollout of the scripted controller stands in for the student's: its hand comes down on a box too."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        env = StackTaskEnv(TaskConfig(target_count=4, horizon=STEPS, terminate_on_ground=False), SEED)
        env.reset(('init', SEED))
        sim = env.env
        policy = ScriptedStackPolicy(sim, 'nominal', SEED, recovery=True)
        rows, executed = [sim.history[-1]], []
        for _ in range(STEPS):
            executed.append(policy.action(sim, sim.elapsed_steps)[0])
            env.step(executed[-1])
            rows.append(sim.history[-1])
        env.close()
        cls.executed = np.asarray(executed, np.float32)
        cls.truth = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        (root/'rollouts'/'episodes').mkdir(parents=True)
        (root/'starts'/'episodes').mkdir(parents=True)
        np.savez(root/'rollouts'/'episodes'/f'{SEED}.npz', executed=cls.executed, source=np.zeros(STEPS, np.int8),
                 sample_labels=np.zeros((0, 16, STRIDE*25), np.float32),
                 meta=np.array(json.dumps(dict(scene_seed=SEED, policy='scripted', control_steps=STEPS))),
                 **{f'truth_{k}': v for k, v in cls.truth.items()})
        cls.summary = extract((str(root/'rollouts'/'episodes'/f'{SEED}.npz'), str(root/'starts'/'episodes'/f'{SEED}.npz'), RADIUS))
        teacher = ChunkMLP(obs_dim=FEATURES, chunk=10, width=32, depth=1)
        save_bc(root/'teacher.pt', teacher, {})
        cls.teacher = str(root/'teacher.pt')
        cls.env = GraspEnv(root/'starts', cls.teacher, 0, horizon=30)
        torch.manual_seed(0)
        cls.net = Residual()
        torch.nn.init.normal_(cls.net.actor[-1].weight, std=.3)       # a residual that does something
        save_residual(root/'residual.pt', cls.net, dict(scale=(2/3, .2)))
        label((str(root/'rollouts'/'episodes'/f'{SEED}.npz'), str(root/'labelled.npz'), cls.teacher, str(root/'residual.pt')))
        with np.load(root/'labelled.npz') as d:
            cls.labelled = {k: d[k] for k in ('sample_frame', 'sample_kind', 'sample_labels', 'sample_mask', 'relative_pose',
                                              'expert_frame', 'expert_obs', 'expert_teacher')}
        with np.load(root/'starts'/'episodes'/f'{SEED}.npz') as d:
            cls.steps, cls.placed, cls.distance = d['step'], d['placed'], d['distance']

    @classmethod
    def tearDownClass(cls):
        cls.env.close()
        cls.tmp.cleanup()

    def test_states_are_found_at_block_boundaries_while_the_hand_comes_down(self):
        self.assertGreater(self.summary['states'], 0)
        self.assertTrue((self.steps % STRIDE == 0).all())
        self.assertTrue((self.steps >= 30).all())
        self.assertTrue((self.placed == 0).all())             # nothing is placed in the first 200 steps

    def test_a_restored_state_continues_like_the_rollout(self):
        obs = self.env.reset((0, 0))
        self.assertEqual(obs.shape, (OBS_DIM,))
        sim, step = self.env.env.env, int(self.steps[0])
        self.assertEqual(sim.elapsed_steps, step)
        for k, v in self.truth.items():
            np.testing.assert_array_equal(sim.history[-1][k], v[step])
        for t in range(step, step+10):                       # the rollout's own actions give the rollout's rows
            self.env.env.step(self.executed[t])
            for k, v in self.truth.items():
                np.testing.assert_array_equal(sim.history[-1][k], v[t+1])

    def test_a_zero_residual_executes_the_teacher(self):
        self.env.reset((0, 0))
        sim = self.env.env.env
        teacher = BCPolicy(sim, dict(checkpoint=self.teacher, execute=STRIDE))
        for _ in range(2*STRIDE):                            # across a block boundary: a new chunk from the new state
            expected = teacher.action(sim, sim.elapsed_steps)[0]
            np.testing.assert_array_equal(self.env.base, expected)
            targets = sim.targets.copy()
            _, reward, terminated, truncated, _ = self.env.step(np.zeros(25, np.float32))
            np.testing.assert_allclose(sim.targets, np.clip(targets+expected*sim.action_scale, sim.low, sim.high))
            self.assertTrue(np.isfinite(reward))
            self.assertFalse(terminated or truncated)

    def test_the_alignment_term_is_the_change_of_the_capped_alignment_error(self):
        self.env.reset((0, 0))
        self.assertAlmostEqual(self.env.offset, float(self.distance[0]), places=6)   # as measured when the state was saved
        level, weight = self.env._level(), self.env.align_weight
        self.assertAlmostEqual(level, -self.env.offset, places=6)
        action = np.zeros(25, np.float32)
        action[0] = 1.                                       # on top of the teacher: the wrist target 10 mm further in x
        _, with_term, _, _, info = self.env.step(action)
        after = self.env._level()
        self.assertNotAlmostEqual(after, level, places=4)
        self.assertEqual(info['offset'], self.env.offset)
        self.env.align_weight = 0.
        self.env.reset((0, 0))
        _, without, _, _, _ = self.env.step(action)
        self.env.align_weight = weight
        self.assertAlmostEqual(with_term-without, weight*(self.env.gamma*after-level), places=6)

    def test_an_expert_label_is_what_the_expert_executes_from_that_state(self):
        d, frame = self.labelled, int(self.steps[0])//STRIDE
        k = d['expert_frame'].tolist().index(frame)             # the hand is coming down on a box at the saved state
        self.assertEqual(d['sample_kind'][frame], EXPERT)
        obs = self.env.reset((0, 0))
        np.testing.assert_array_equal(obs, d['expert_obs'][k])
        executed, teacher = [], []
        for _ in range(STRIDE):
            with torch.no_grad():
                residual = self.net.actor(torch.from_numpy(obs)[None])[0].numpy()
            teacher.append(self.env.base)
            executed.append(np.clip(self.env.base+self.env.scale*np.clip(residual, -1, 1), -1, 1))
            obs = self.env.step(residual)[0]
        np.testing.assert_array_equal(d['sample_labels'][frame, 0], np.concatenate(executed))
        np.testing.assert_array_equal(d['expert_teacher'][k], np.concatenate(teacher))
        self.assertFalse(np.array_equal(d['sample_labels'][frame, 0], d['expert_teacher'][k]))

    def test_every_frame_has_one_labelled_block_and_the_other_frames_have_the_teacher_label(self):
        d = self.labelled
        self.assertEqual(len(d['sample_frame']), STEPS//STRIDE)
        self.assertEqual(d['relative_pose'].shape, (STEPS//STRIDE, 24))
        self.assertTrue(d['sample_mask'][:, 0].all() and not d['sample_mask'][:, 1:].any())
        self.assertEqual(sorted(set(d['sample_kind'].tolist())), [TEACHER, EXPERT])
        self.assertEqual(d['sample_kind'][0], TEACHER)          # at the reset pose the hand is not coming down yet
        env = StackTaskEnv(TaskConfig(target_count=4, horizon=STEPS, terminate_on_ground=False), SEED)
        env.reset(('init', SEED))
        teacher = BCPolicy(env.env, dict(checkpoint=self.teacher, execute=STRIDE))
        first = np.concatenate([teacher.action(env.env, 0)[0] for _ in range(STRIDE)])
        env.close()
        np.testing.assert_array_equal(d['sample_labels'][0, 0], first)

    def test_the_second_stage_is_the_first_until_a_box_is_lifted(self):
        place = PlaceEnv(self.env.starts[0][0].parents[1], self.teacher, 0, horizon=30, shaping=(2., 1., 5., 0.))
        np.testing.assert_array_equal(place.reset((0, 0)), self.env.reset((0, 0)))
        for _ in range(2*STRIDE):
            a, b = place.step(np.zeros(25, np.float32)), self.env.step(np.zeros(25, np.float32))
            self.assertFalse(b[4]['lifted'])
            np.testing.assert_array_equal(a[0], b[0])
            self.assertEqual(a[1:4], b[1:4])
            self.assertFalse(a[4]['lift'])
        place.close()

    def test_the_second_stage_drops_the_alignment_term_after_a_stable_lift_and_ends_once_the_hand_is_off(self):
        place = PlaceEnv(self.env.starts[0][0].parents[1], self.teacher, 0, horizon=30)
        place.reset((0, 0))
        self.assertLess(place._level(), 0)
        place.lift = True
        self.assertEqual(place._level(), 0)
        place.rest = place.hold-1                            # one more step with the box counted as placed ends the episode
        row, info = place.env.env.history[-1], dict(placed=1)
        self.assertEqual(place._done(row, info), row['object_hand_contacts'].sum() == 0)
        place.close()

    def test_a_sampled_start_is_one_of_the_saved_states(self):
        self.env.reset()
        self.assertIn(self.env.env.env.elapsed_steps, self.steps.tolist())

    def test_an_episode_is_truncated_at_its_horizon(self):
        self.env.reset((0, 0))
        steps = [self.env.step(np.zeros(25, np.float32)) for _ in range(30)]
        done = [s[2:4] for s in steps]
        self.assertEqual(steps[-1][4]['placed'], 0)
        self.assertEqual(done[-1], (False, True))
        self.assertTrue(all(d == (False, False) for d in done[:-1]))


if __name__ == '__main__':
    unittest.main()
