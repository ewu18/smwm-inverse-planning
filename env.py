"""
Two-room dot world in the style of the official SMWM toy code
(64x64 white canvas, red dot of radius 2, integer positions and displacements).

New here: a vertical wall with a door near the top. A move is executed along
the straight segment and stops at the last free position (the agent is
blocked by the wall and by the canvas border).
"""
import numpy as np

S = 64            # canvas size (official default)
R = 2             # dot radius (official default)
MAXD = 8          # max displacement per step (|dx|, |dy| <= MAXD)
WALL_X0, WALL_X1 = 31, 32          # wall columns (2 px thick)
DOOR_Y0, DOOR_Y1 = 8, 19           # door rows (open part of the wall)
RED = np.array([1.0, 0.0, 0.0], np.float32)
WALL_RGB = np.array([0.35, 0.35, 0.35], np.float32)

_ys, _xs = np.mgrid[0:S, 0:S]


def _background():
    img = np.ones((3, S, S), np.float32)
    wall = (_xs >= WALL_X0) & (_xs <= WALL_X1) & ~((_ys >= DOOR_Y0) & (_ys <= DOOR_Y1))
    img[:, wall] = WALL_RGB[:, None]
    return img


BG = _background()


def free(p):
    """p: (..., 2) int array of (x, y) dot centers -> bool array."""
    x, y = p[..., 0], p[..., 1]
    inside = (x >= R) & (x <= S - 1 - R) & (y >= R) & (y <= S - 1 - R)
    hits_wall_cols = (x + R >= WALL_X0) & (x - R <= WALL_X1)
    in_door = (y - R >= DOOR_Y0) & (y + R <= DOOR_Y1)
    return inside & ~(hits_wall_cols & ~in_door)


def room(p):
    """-1 left room, +1 right room, 0 inside the doorway columns."""
    x = p[..., 0]
    return np.where(x + R < WALL_X0, -1, np.where(x - R > WALL_X1, 1, 0))


ALL_FREE = np.array([(x, y) for y in range(S) for x in range(S) if free(np.array([x, y]))])


def step(p, a, nsub=16):
    """Move from p by action a (both (N, 2)); stop at the last free point on the segment."""
    p = np.asarray(p, np.float64)
    a = np.asarray(a, np.float64)
    out = np.rint(p).astype(int)
    alive = np.ones(len(p), bool)
    for k in range(1, nsub + 1):
        q = np.rint(p + a * (k / nsub)).astype(int)
        ok = free(q) & alive
        out[ok] = q[ok]
        alive &= ok
    return out


def render(pos):
    """pos: (N, 2) int -> (N, 3, S, S) float32 in [0, 1] (official convention)."""
    pos = np.asarray(pos)
    n = len(pos)
    img = np.repeat(BG[None], n, axis=0)
    m = ((_xs[None] - pos[:, 0, None, None]) ** 2 + (_ys[None] - pos[:, 1, None, None]) ** 2) <= R ** 2
    for c in range(3):
        ch = img[:, c]
        ch[m] = RED[c]
    return img


def sample_transitions(n, rng):
    p = ALL_FREE[rng.integers(0, len(ALL_FREE), n)]
    a = rng.integers(-MAXD, MAXD + 1, size=(n, 2))
    q = step(p, a)
    return p, a.astype(np.float32), q
