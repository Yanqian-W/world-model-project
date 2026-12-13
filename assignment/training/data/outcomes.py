"""Outcomes of a recorded episode from its labelled events and simulator rows, shared by the analysis scripts
(scripts/test: attempt_outcomes.py, tower_departures.py) and the selection of self-generated training segments
(self_segments.py).

`result` is an episode summary with events (signals.events), steps (the agent's control steps), goal_xy and
goal_half_width; `truth` holds the simulator's object_* rows of every control step (row 0 is the reset).

attempts       (step, box, outcome) of every grasp attempt: placed, dropped, not_lifted or none
stable_members debounced membership of the goal-zone structure at every row, as signals.events debounces it
departures     boxes that left the stable structure, labelled grabbed, hand knocked, carried knocked or no contact;
               a box that comes back without its centre moving more than MOVE_M was only touched and is not counted
"""
import numpy as np

from assignment.training.data.signals import (DEBOUNCE_STEPS, FALL_M, SETTLE_STEPS, hand_parts, instant_structure,
                                              lifted)


def attempts(episode, start=0):
    """(step, box, outcome) of every grasp attempt at step >= start; outcome is 'placed', 'dropped',
    'not_lifted' or 'none'."""
    events = [e for e in episode['events'] if e['step'] <= episode['steps']]
    out = []
    for i, e in enumerate(events):
        if e['event'] != 'grasp_attempt' or e['step'] < start:
            continue
        nxt = next((x for x in events[i+1:] if x['object'] == e['object']
                    and x['event'] in ('lift', 'regrasp', 'grasp_failure', 'grasp_attempt')), None)
        if nxt is None:
            outcome = 'none'
        elif nxt['event'] in ('lift', 'regrasp'):
            end = next((x for x in events[events.index(nxt)+1:] if x['object'] == e['object']
                        and x['event'] in ('placement', 'drop')), None)
            outcome = 'none' if end is None else 'placed' if end['event'] == 'placement' else 'dropped'
        else:
            outcome = 'not_lifted'
        out.append((e['step'], e['object'], outcome))
    return out


LABELS = ('grabbed', 'hand knocked', 'carried knocked', 'no contact')
MOVE_M = .010


def stable_members(result, truth):
    """(T, k) debounced structure membership, as signals.events debounces it."""
    n = len(truth['object_bounds'])
    goal, half = tuple(result['goal_xy']), result['goal_half_width']
    member = np.stack([instant_structure(truth, t, goal, half)[0] for t in range(n)])
    stable = np.zeros_like(member)
    state, change = member[0].copy(), np.zeros(member.shape[1], int)
    for t in range(n):
        change = np.where(member[t] != state, change+1, 0)
        flip = change >= DEBOUNCE_STEPS
        state = np.where(flip, member[t], state)
        change[flip] = 0
        stable[t] = state
    return stable


def departures(result, truth, stable):
    n, k = stable.shape
    hand = truth['object_hand_contacts'] > 0
    touching = truth['object_contacts'] > 0
    out = []
    for i in range(k):
        for t in np.flatnonzero(stable[:-1, i] & ~stable[1:, i])+1:
            left = t-DEBOUNCE_STEPS+1
            tower = stable[left-1].copy()
            tower[i] = True
            back = np.flatnonzero(stable[t:, i])
            end = t+back[0] if len(back) else n
            centre = truth['object_pose'][left-1:end, i, :3]
            move = float(np.linalg.norm(centre-centre[0], axis=1).max())
            if len(back) and move <= MOVE_M:
                continue
            bottom = truth['object_bounds'][left:end, i, 0, 2]
            fallen = np.flatnonzero(bottom < bottom[0]-FALL_M)
            stop = left+fallen[0] if len(fallen) else end
            grabbed = any(hand_parts(truth, s)[0][i] >= 2 and lifted(truth, s)[i] for s in range(left, stop))
            w0, w1 = max(0, left-SETTLE_STEPS), min(n, left+DEBOUNCE_STEPS)
            knocked = hand[w0:w1][:, tower].any()
            carried = hand[w0:w1] & ~tower
            hit = (carried[:, :, None] & touching[w0:w1][:, :, :k] & tower[None, None, :]).any()
            label = 'grabbed' if grabbed else 'hand knocked' if knocked else 'carried knocked' if hit else 'no contact'
            out.append(dict(object=i, step=int(left), label=label, came_back=bool(len(back)), move_m=move,
                            withdrawal=bool(left > result['steps']), tower_size=int(tower.sum())))
    return out
