"""
Car world with allocentric (world-frame) actions: a mechanism control for the room aliasing.

Images, state (x, y, k) and rendering are exactly those of env_car.py (heading drawn as
body colour and nose). Only the action semantics change:
  action = (dx, dy), a world-frame displacement in [-MAXD, MAXD]^2 (as in the dot world),
  and the heading turns to face the direction of motion (nearest of the 16 headings)
  whenever the commanded move is at least 1 px; otherwise it is unchanged.
The move itself is executed as in env.py (stops at the last free point on the segment).
So, compared with env_car.py, the car is no longer driven along its own heading, and its
heading is no longer an independently controlled variable.
"""
import numpy as np

import env as _dot
import env_car as _car

S, R, MAXD, NH = _car.S, _car.R, _car.MAXD, _car.NH
WALL_X0, WALL_X1, DOOR_Y0, DOOR_Y1 = _car.WALL_X0, _car.WALL_X1, _car.DOOR_Y0, _car.DOOR_Y1
BG, RED, NOSE = _car.BG, _car.RED, _car.NOSE
ACTION_IS_DISPLACEMENT = True
ALL_FREE = _car.ALL_FREE
free, room, render, heading_vec = _car.free, _car.room, _car.render, _car.heading_vec
pos_dist, state_err, random_heading_state = _car.pos_dist, _car.state_err, _car.random_heading_state
ROADMAP_NODES = _car.ROADMAP_NODES


def heading_of(a):
    """Nearest of the NH headings to the direction of a (N, 2); -1 where |a| < 1 px."""
    a = np.asarray(a, np.float64)
    k = np.rint(np.arctan2(a[:, 1], a[:, 0]) / (2 * np.pi / NH)).astype(int) % NH
    return np.where(np.linalg.norm(a, axis=1) >= 1.0, k, -1)


def step(p, a, nsub=16):
    p = np.asarray(p)
    a = np.clip(np.asarray(a, np.float64), -MAXD, MAXD)
    pos = _dot.step(p[:, :2], a, nsub)
    k_new = heading_of(a)
    k = np.where(k_new >= 0, k_new, p[:, 2].astype(int))
    return np.c_[pos, k]


def sample_actions(n, rng):
    return rng.uniform(-MAXD, MAXD, size=(n, 2))


def sample_transitions(n, rng):
    p = ALL_FREE[rng.integers(0, len(ALL_FREE), n)]
    a = sample_actions(n, rng)
    q = step(p, a)
    return p, a.astype(np.float32), q


def blocked_fraction(P, A, Q):
    want = np.linalg.norm(A, axis=1)
    got = np.linalg.norm(Q[:, :2] - P[:, :2], axis=1)
    return float((got < want - 1.0).mean())


def near_pair(rng):
    """A one-step reachable (unblocked) pair with a real move."""
    while True:
        p = ALL_FREE[rng.integers(len(ALL_FREE))]
        a = sample_actions(1, rng)
        if np.linalg.norm(a[0]) < 2:
            continue
        q = step(p[None], a)[0]
        if pos_dist(p, q) >= np.linalg.norm(a[0]) - 1.0:
            return p, q
