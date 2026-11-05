"""
Two-room world with a car-like agent (non-linear action effects).

Same canvas, wall and doorway as env.py, but the agent has a heading
(16 directions, drawn as a dark-blue nose and, by default, a body colour). An action is (turn, drive):
  turn  in {-4..4} heading steps (up to +-90 deg), encoded as a0 = turn * MAXD / 4
  drive in [-MAXD, MAXD] pixels along the new heading (negative = reverse)
So the same action moves the agent in different directions depending on its
heading, and the agent cannot slide sideways. State = (x, y, k) integers.
"""
import os

import numpy as np

import env as _dot

S, R, MAXD = _dot.S, _dot.R, _dot.MAXD
NH = 16
WALL_X0, WALL_X1, DOOR_Y0, DOOR_Y1 = _dot.WALL_X0, _dot.WALL_X1, _dot.DOOR_Y0, _dot.DOOR_Y1
BG = _dot.BG
RED = _dot.RED
NOSE = np.array([0.1, 0.2, 0.8], np.float32)
ACTION_IS_DISPLACEMENT = False
_ys, _xs = np.mgrid[0:S, 0:S]


def free(p):
    return _dot.free(np.asarray(p)[..., :2])


def room(p):
    return _dot.room(np.asarray(p)[..., :2])


_POS = _dot.ALL_FREE
ALL_FREE = np.array([(x, y, k) for (x, y) in _POS for k in range(NH)])


def heading_vec(k):
    th = 2 * np.pi * np.asarray(k) / NH
    return np.stack([np.cos(th), np.sin(th)], -1)


def step(p, a, nsub=16):
    p = np.asarray(p)
    a = np.asarray(a, np.float64)
    turn = np.clip(np.rint(a[:, 0] / MAXD * 4), -4, 4).astype(int)
    k = (p[:, 2].astype(int) + turn) % NH
    d = np.clip(a[:, 1], -MAXD, MAXD)
    disp = d[:, None] * heading_vec(k)
    pos = _dot.step(p[:, :2], disp, nsub)
    return np.c_[pos, k]


COLOR_HEADING = os.environ.get("CAR_COLOR", "1") == "1"  # 0 = nose only (inverse fails to learn)


def body_color(k):
    """Heading shown as body colour (a smooth colour wheel), so it survives down-sampling."""
    v = heading_vec(k)
    return np.stack([0.5 + 0.5 * v[..., 0], 0.5 + 0.5 * v[..., 1], np.full(v.shape[:-1], 0.15)], -1).astype(np.float32)


def render(pos):
    pos = np.asarray(pos)
    img = _dot.render(pos[:, :2])
    v = heading_vec(pos[:, 2])
    if COLOR_HEADING:
        m = ((_xs[None] - pos[:, 0, None, None]) ** 2 + (_ys[None] - pos[:, 1, None, None]) ** 2) <= R ** 2
        col = body_color(pos[:, 2])
        for c in range(3):
            ch = img[:, c]
            ch[m] = np.broadcast_to(col[:, c, None, None], m.shape)[m]
    for r in (3, 4, 5):
        q = np.rint(pos[:, :2] + r * v).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < S) & (q[:, 1] >= 0) & (q[:, 1] < S)
        n = np.where(ok)[0]
        for c in range(3):
            img[n, c, q[ok, 1], q[ok, 0]] = NOSE[c]
    return img


FORWARD_ONLY = os.environ.get("CAR_FORWARD_ONLY", "0") == "1"


def sample_actions(n, rng):
    turn = rng.integers(-4, 5, n)
    d = rng.uniform(0.0 if FORWARD_ONLY else -MAXD, MAXD, n)
    return np.c_[turn * MAXD / 4.0, d]


def sample_transitions(n, rng):
    p = ALL_FREE[rng.integers(0, len(ALL_FREE), n)]
    a = sample_actions(n, rng)
    q = step(p, a)
    return p, a.astype(np.float32), q


def blocked_fraction(P, A, Q):
    want = np.abs(A[:, 1])
    got = np.linalg.norm(Q[:, :2] - P[:, :2], axis=1)
    return float((got < want - 1.0).mean())


def pos_dist(p, q):
    return np.linalg.norm(np.asarray(p)[..., :2] - np.asarray(q)[..., :2], axis=-1)


def state_err(p, q):
    """Position error, or a large value if the heading is wrong."""
    return pos_dist(p, q) + 100.0 * (np.asarray(p)[..., 2] != np.asarray(q)[..., 2])


def near_pair(rng):
    """A one-step reachable (unblocked) pair with a real move."""
    while True:
        p = ALL_FREE[rng.integers(len(ALL_FREE))]
        a = sample_actions(1, rng)
        if abs(a[0, 1]) < 2:
            continue
        q = step(p[None], a)[0]
        if pos_dist(p, q) >= abs(a[0, 1]) - 1.0:
            return p, q


def random_heading_state(xy, rng):
    return np.r_[xy, rng.integers(NH)]
ROADMAP_NODES = 2000
