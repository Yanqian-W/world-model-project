"""Execute candidate action chunks in the simulator from a saved state.

Used by SimSelectionAgent (diagnosis_agents.py): a pool of worker processes each holds a copy of
the scene; snapshot() captures the state of the episode's simulator, and branch() restores it in a
worker, executes one candidate chunk and returns the frame it ends on. The episode's own simulator
is never touched. This module does not import torch, so the workers stay small.
"""
import numpy as np

_env = {}


def snapshot(sim):
    """Physics state, actuator targets and step counter (same fields as collect_onpolicy.save)."""
    import mujoco
    from assignment.training.data.task import STATE_SPEC
    state = np.empty(mujoco.mj_stateSize(sim.model, STATE_SPEC), np.float64)
    mujoco.mj_getState(sim.model, sim.data, state, STATE_SPEC)
    return dict(state=state, targets=sim.targets.copy(), elapsed=sim.elapsed_steps)


def init(seed, horizon):
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=horizon, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    env.env.resolution = 128
    # A candidate started near the end of the episode must not trigger the time-limit stop.
    env.env.max_steps = 10**9
    _env['env'] = env


def branch(job):
    """job = (snapshot, actions (steps, 25)). Returns the tiled frame after the last action and, for
    every control step, the simulator signals that evaluate.py reports for an episode:
      count    largest hands-free connected structure in the goal zone (signals.tower)
      lifted   a box outside the structure is held off the table (signals.row_lifted)
      touched  at least two hand parts press on a box (signals.row_hand_parts)
      ground   number of boxes touching the ground
    """
    import mujoco
    from assignment.training.data.signals import row_hand_parts, row_lifted, structure, tower
    from assignment.training.data.task import STATE_SPEC
    snap, actions = job
    env = _env['env']
    sim = env.env
    mujoco.mj_setState(sim.model, sim.data, snap['state'], STATE_SPEC)
    mujoco.mj_forward(sim.model, sim.data)
    sim.targets = snap['targets'].copy()
    sim.data.ctrl[:] = sim.targets
    sim.elapsed_steps = snap['elapsed']
    sim.status, sim.stop_reason, sim.finalization_steps = 'running', None, 0
    sim.data.warning.number[:] = 0
    sim.history.clear()
    sim.history.append(sim.privileged())
    n = len(actions)
    out = dict(ok=True, frame=np.zeros((128, 256, 3), np.uint8), count=np.zeros(n, np.int8),
               lifted=np.zeros(n, bool), touched=np.zeros(n, bool), ground=np.zeros(n, np.int8))
    out['count_start'] = int(tower(sim.history[-1], env.goal, env.half)[0].sum())
    try:
        for t, action in enumerate(actions):
            sim.step(action)
            row = sim.history[-1]
            members = structure(row, env.goal, env.half)[0]
            out['count'][t] = tower(row, env.goal, env.half)[0].sum()
            out['lifted'][t] = (row_lifted(row) & ~members).any()
            out['touched'][t] = (row_hand_parts(row)[0] >= 2).any()
            out['ground'][t] = (row['object_ground_contacts'] > 0).sum()
        out['frame'] = np.concatenate(list(sim.render()), axis=1)
    except RuntimeError:
        out['ok'] = False
    return out
