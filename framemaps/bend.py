"""Maps fitted to matched blocks: one matrix, and the fine map for what no single matrix can follow.

    fine(p) = M p + D(p) + H(angle of p around the long axis, height of p)

D is a smooth bend, a regularised thin-plate spline D(p) = [1 u] A + sum_i w_i * -|u - c_i|, u = (p - centre) / scale.
That is the `deformation` of the Vesuvius project's transform files (transform_schema.json from version 1.2.0 on; the
model is the villa authors', this code is written anew).

H is a helix. A helical scan that was reconstructed with a slightly wrong pitch puts each place too high or too low by
an amount that depends only on where it lies on the screw line: it grows along one turn and then jumps back. H is a
table of the shift along that turn. It is only used where the blocks ask for it.

How stiff the bend is gets chosen by leaving out whole layers of the *fitted* blocks in turn. The layers held out for
the report take no part in any choice made here. Points are (z, y, x) as everywhere in this package."""

from __future__ import annotations

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

STIFF = tuple(10.0**p for p in np.arange(-4, 3.01, 0.5))
NODES = 24  # of the helix table, over one turn


class Helix:
    """The place on the screw line: angle around the axis minus height over pitch, from the jump on, 0 to 1."""

    def __init__(self, axis_yx, pitch, jump, table=None):
        self.axis_yx, self.pitch, self.jump = np.asarray(axis_yx, float), float(pitch), float(jump)
        self.table = None if table is None else np.asarray(table, float)

    def phase(self, p):
        p = np.asarray(p, float)
        angle = np.arctan2(p[..., 1] - self.axis_yx[0], p[..., 2] - self.axis_yx[1]) / (2 * np.pi)
        return np.mod(angle - p[..., 0] / self.pitch - self.jump, 1.0)

    def columns(self, p):
        """One column per node of the table; the first and the last node are the two sides of the jump."""
        at = self.phase(p) * (NODES - 1)
        low = np.minimum(at.astype(int), NODES - 2)
        out = np.zeros((len(p), NODES))
        rows = np.arange(len(p))
        out[rows, low], out[rows, low + 1] = 1 - (at - low), at - low
        return out

    def __call__(self, p):
        shape = np.shape(p)
        return (self.columns(np.reshape(p, (-1, 3))) @ self.table).reshape(shape)


class Spline:
    """A smooth vector field through scattered values, fitted together with a helix if one is given."""

    def __init__(self, points, values, stiff, centre, scale, helix=None):
        points = np.asarray(points, float)
        self.points, self.stiff, self.centre, self.scale = points, float(stiff), np.asarray(centre, float), float(scale)
        u = (points - self.centre) / self.scale
        n = len(u)
        side = np.hstack([np.ones((n, 1)), u])
        if helix is not None:
            # A table that is constant, or goes up evenly with height, cannot be told from the matrix: hold it down
            # by asking for a mean of zero, and let a small weight keep empty nodes near their neighbours.
            side = np.hstack([side, helix.columns(points)[:, 1:]])
        k = side.shape[1]
        system = np.zeros((n + k, n + k))
        system[:n, :n] = -cdist(u, u) + self.stiff * np.eye(n)
        system[:n, n:], system[n:, :n] = side, side.T
        if helix is not None:
            system[n + 4:, n + 4:] -= 1e-6 * np.eye(k - 4)
        right = np.zeros((n + k, 3))
        right[:n] = values
        solved = lu_solve(lu_factor(system), right)
        self.weights, self.affine = solved[:n], solved[n:n + 4]
        self.table = None
        if helix is not None:
            table = np.vstack([np.zeros(3), solved[n + 4:]])
            self.affine[0] += table.mean(0)
            self.table = table - table.mean(0)

    def __call__(self, points):
        points = np.asarray(points, float)
        shape = points.shape
        points = points.reshape(-1, 3)
        out = np.empty_like(points)
        ends = (self.points - self.centre) / self.scale
        for k in range(0, len(points), 20000):
            u = (points[k:k + 20000] - self.centre) / self.scale
            out[k:k + 20000] = np.hstack([np.ones((len(u), 1)), u]) @ self.affine - cdist(u, ends) @ self.weights
        return out.reshape(shape)


class FineMap:
    def __init__(self, matrix, bend, helix=None):
        self.matrix, self.bend, self.helix = np.asarray(matrix, float), bend, helix

    def there(self, p):
        p = np.asarray(p, float)
        out = p @ self.matrix[:, :3].T + self.matrix[:, 3] + self.bend(p)
        return out if self.helix is None else out + self.helix(p)

    def back(self, q, rounds=6):
        """The way back, by correcting a first guess with the way there until nothing is left."""
        linear = np.linalg.inv(self.matrix[:, :3]).T
        p = (np.asarray(q, float) - self.matrix[:, 3]) @ linear
        for _ in range(rounds):
            p = p - (self.there(p) - q) @ linear
        return p

    def record(self, old, new):
        """As plain numbers for a file, in (x, y, z) order like the matrices of the catalogue."""
        def turn(a):
            return np.round(np.asarray(a, float)[..., ::-1], 9).tolist()

        b, h = self.bend, self.helix
        affine = b.affine[[0, 3, 2, 1]]
        return {"form": "framemaps-fine/1", "from_volume_id": old, "to_volume_id": new,
                "matrix": np.hstack([self.matrix[::-1, :3][:, ::-1], self.matrix[::-1, 3:]]).tolist(),
                "helix": None if h is None else {"axis_xy": h.axis_yx[::-1].tolist(), "pitch": h.pitch, "jump": h.jump,
                                                 "table": turn(h.table)},
                "deformation": {"model": "thin-plate-spline", "kernel": "-r", "centre": turn(b.centre), "scale": b.scale,
                                "regularisation": b.stiff, "control_points": turn(b.points), "weights": turn(b.weights),
                                "affine": turn(affine)}}

    @classmethod
    def read(cls, data):
        def turn(a):
            return np.asarray(a, float)[..., ::-1]

        m, d, h = np.asarray(data["matrix"], float), data["deformation"], data["helix"]
        bend = Spline.__new__(Spline)
        bend.points, bend.weights = turn(d["control_points"]), turn(d["weights"])
        bend.affine = turn(d["affine"])[[0, 3, 2, 1]]
        bend.centre, bend.scale, bend.stiff = turn(d["centre"]), float(d["scale"]), float(d["regularisation"])
        helix = None if h is None else Helix(turn(h["axis_xy"]), h["pitch"], h["jump"], turn(h["table"]))
        return cls(np.hstack([m[::-1, :3][:, ::-1], m[::-1, 3:]]), bend, helix)


def least_absolute(p, q, rounds=80):
    """The affine map with the smallest sum of distances: every block counts, none can pull much."""
    centre = p.mean(0)
    side = np.hstack([p - centre, np.ones((len(p), 1))])
    weight = np.ones(len(p))
    for _ in range(rounds):
        root = np.sqrt(weight)[:, None]
        m = np.linalg.lstsq(side * root, q * root, rcond=None)[0]
        weight = 1 / np.maximum(np.linalg.norm(side @ m - q, axis=1), 0.02)
    m = m.T
    m[:, 3] -= m[:, :3] @ centre
    return m


def lone_wolves(p, off, limit=1.5, neighbours=8):
    """Blocks whose leftover differs from the middle of their neighbours' by more than `limit` voxels and by more
    than five times what the neighbours differ among themselves: a match on the wrong feature, not a bend."""
    k = min(neighbours + 1, len(p))
    _, near = cKDTree(p).query(p, k=k)
    middle = np.median(off[near[:, 1:]], axis=1)
    spread = np.median(np.linalg.norm(off[near[:, 1:]] - middle[:, None], axis=2), axis=1)
    return np.linalg.norm(off - middle, axis=1) > np.maximum(limit, 5 * spread)


def find_helix(p, off, axis_yx, pitches=(250, 5000), least_share=0.25, least_size=0.12):
    """A screw pattern in the leftover height, or None. Tries every pitch, both ways round."""
    angle = np.arctan2(p[:, 1] - axis_yx[0], p[:, 2] - axis_yx[1])
    height = p[:, 0]
    v = off[:, 0] - off[:, 0].mean()
    total = float((v**2).sum())
    fine = 0.25 / np.ptp(height)
    rates = np.arange(1 / pitches[1], 1 / pitches[0], fine)
    rates = np.concatenate([-rates[::-1], rates])
    turned = v * np.exp(-1j * angle)
    waves = [np.exp(2j * np.pi * rates[k:k + 256, None] * height[None]) @ turned for k in range(0, len(rates), 256)]
    size = np.abs(np.concatenate(waves)) * 2 / len(v)
    rate = rates[np.argmax(size)]
    if size.max() ** 2 / 2 * len(v) < least_share * total or size.max() < least_size:
        return None
    best = (np.inf, None)
    for pitch in 1 / (rate + np.linspace(-1.5, 1.5, 61) * fine):
        for jump in np.arange(0, 1, 1 / 36):
            helix = Helix(axis_yx, pitch, jump)
            c = helix.columns(p)
            table = np.linalg.solve(c.T @ c + 0.5 * np.eye(NODES), c.T @ v)
            left = float(np.abs(v - c @ table).sum())
            if left < best[0]:
                best = (left, helix)
    return best[1]


def fit_fine(p, q, layer, matrix, axis_yx, folds=5):
    """The fine map from points p to q; `layer` says which layer of the scroll each belongs to."""
    p, q, layer = np.asarray(p, float), np.asarray(q, float), np.asarray(layer)
    off = q - (p @ matrix[:, :3].T + matrix[:, 3])
    keep = ~lone_wolves(p, off, limit=3.0)
    p, off, layer = p[keep], off[keep], layer[keep]
    centre = p.mean(0)
    scale = float(np.linalg.norm(p - centre, axis=1).max())
    helix = find_helix(p, off - Spline(p, off, 1.0, centre, scale)(p), axis_yx)
    part = {name: n % folds for n, name in enumerate(np.unique(layer))}
    fold = np.array([part[v] for v in layer])

    def score(stiff, helix):
        errors = np.empty(len(p))
        for f in range(folds):
            out = fold == f
            bend = Spline(p[~out], off[~out], stiff, centre, scale, helix)
            guess = bend(p[out])
            if helix is not None:
                guess = guess + Helix(helix.axis_yx, helix.pitch, helix.jump, bend.table)(p[out])
            errors[out] = np.linalg.norm(guess - off[out], axis=1)
        return float(np.mean(np.minimum(errors, 5)))

    def choose(helix):
        scores = [score(s, helix) for s in STIFF]
        best = min(scores)
        return max(s for s, v in zip(STIFF, scores) if v <= 1.01 * best), best  # the stiffest as good as the best

    stiff, left = choose(helix)
    if helix is not None:
        plain_stiff, plain_left = choose(None)
        if plain_left <= 1.02 * left:
            helix, stiff, left = None, plain_stiff, plain_left
    bend = Spline(p, off, stiff, centre, scale, helix)
    if helix is not None:
        helix = Helix(helix.axis_yx, helix.pitch, helix.jump, bend.table)
    facts = {"stiffness": stiff, "left_out_layers_mean": round(left, 4), "blocks": len(p),
             "helix": None if helix is None else {"pitch_voxels": round(helix.pitch, 2),
                                                  "height_error_from": round(float(helix.table[:, 0].min()), 3),
                                                  "height_error_to": round(float(helix.table[:, 0].max()), 3)}}
    return FineMap(matrix, bend, helix), facts
