"""Maps fitted to matched blocks: one matrix, and the fine map for what no single matrix can follow.

    fine(p) = M p + D(p) + the terms the blocks ask for

D is a smooth bend, a regularised thin-plate spline D(p) = [1 u] A + sum_i w_i * -|u - c_i|, u = (p - centre) / scale.
That is the `deformation` of the Vesuvius project's transform files (transform_schema.json from version 1.2.0 on; the
model is the villa authors', this code is written anew). The terms describe how a reconstruction goes wrong:

* Helix: a helical scan reconstructed with a slightly wrong pitch puts each place too high or too low by an amount that
  depends on where it lies on the screw line: it grows along one turn, then jumps back. In the first and the last turn
  the reconstruction uses one fixed set of views, so there the screw stands still and the slices are not stretched.
* Step: at one height the volume lacks slices, or has some twice.
* Rings: a shift that depends on the distance from the rotation axis (a tilted or shifted detector).

Which terms are used, and how stiff the bend is, gets decided by leaving out whole layers of the *fitted* blocks in
turn. The layers held out for the report take no part in any choice made here. Points are (z, y, x)."""

from __future__ import annotations

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

STIFF = tuple(10.0**p for p in np.arange(-2.5, 3.01, 0.5))


def hats(at, count):
    """Weights for reading a table of `count` nodes at places 0 to 1, linear in between."""
    at = np.clip(at, 0, 1) * (count - 1)
    low = np.minimum(at.astype(int), count - 2)
    out = np.zeros((len(at), count))
    rows = np.arange(len(at))
    out[rows, low], out[rows, low + 1] = 1 - (at - low), at - low
    return out


def bending(count):
    """The penalty for a table that is not straight between its nodes, and a trifle for not being zero, because a
    table that is the same everywhere cannot be told from the matrix."""
    d = np.diff(np.eye(count), 2, axis=0)
    return d.T @ d + 1e-3 * np.eye(count)


class Helix:
    kind, nodes = "helix", 24

    def __init__(self, axis_yx, pitch, jump, low=-1e9, high=1e9):
        self.axis_yx, self.pitch, self.jump, self.low, self.high = \
            np.asarray(axis_yx, float), float(pitch), float(jump), float(low), float(high)

    def phase(self, p):
        """The place on the screw line, 0 to 1 from one side of the jump to the other."""
        angle = np.arctan2(p[:, 1] - self.axis_yx[0], p[:, 2] - self.axis_yx[1]) / (2 * np.pi)
        return np.mod(angle - np.clip(p[:, 0], self.low, self.high) / self.pitch - self.jump, 1.0)

    def columns(self, p):
        ends = [np.minimum(p[:, 0] - self.low, 0) / 1000, np.maximum(p[:, 0] - self.high, 0) / 1000]
        return np.column_stack([hats(self.phase(p), self.nodes)] + ends)

    def penalty(self):
        out = np.zeros((self.nodes + 2,) * 2)
        out[:self.nodes, :self.nodes] = bending(self.nodes)
        out[self.nodes:, self.nodes:] = 1e-3 * np.eye(2)
        return out

    def numbers(self):
        return {"axis_yx": self.axis_yx.tolist(), "pitch": self.pitch, "jump": self.jump, "low": self.low,
                "high": self.high}


class Step:
    kind = "step"

    def __init__(self, height):
        self.height = float(height)

    def columns(self, p):
        return (p[:, :1] > self.height).astype(float)

    def penalty(self):
        return 1e-3 * np.eye(1)

    def numbers(self):
        return {"height": self.height}


class Rings:
    kind, nodes = "rings", 12

    def __init__(self, axis_yx, radius):
        self.axis_yx, self.radius = np.asarray(axis_yx, float), float(radius)

    def columns(self, p):
        y, x = p[:, 1] - self.axis_yx[0], p[:, 2] - self.axis_yx[1]
        r = np.hypot(y, x)
        table = hats(r / self.radius, self.nodes)
        # Once as it is (height), once along each direction from the axis (outwards, and to one side).
        return np.column_stack([table, table * (y / np.maximum(r, 1))[:, None], table * (x / np.maximum(r, 1))[:, None]])

    def penalty(self):
        one = bending(self.nodes)
        out = np.zeros((3 * self.nodes,) * 2)
        for k in range(3):
            out[k * self.nodes:(k + 1) * self.nodes, k * self.nodes:(k + 1) * self.nodes] = one
        return out

    def numbers(self):
        return {"axis_yx": self.axis_yx.tolist(), "radius": self.radius}


KINDS = {t.kind: t for t in (Helix, Step, Rings)}


class Bend:
    """The spline and the terms, fitted together to the shifts `off` that the matrix leaves at points `p`."""

    def __init__(self, p, off, stiff, terms=(), centre=None, scale=None, rounds=3):
        self.points = np.asarray(p, float)
        self.centre = self.points.mean(0) if centre is None else np.asarray(centre, float)
        self.scale = float(np.linalg.norm(self.points - self.centre, axis=1).max()) if scale is None else float(scale)
        self.stiff, self.terms = float(stiff), list(terms)
        u, n = self._unit(self.points), len(self.points)
        side = self._side(self.points)
        k = side.shape[1]
        system = np.zeros((n + k, n + k))
        near = -cdist(u, u)
        system[:n, n:], system[n:, :n] = side, side.T
        # The tables are held together by a penalty of a few percent of what the blocks say about them.
        at, know = 4, n / (self.stiff + 0.3)
        for term in self.terms:
            size = term.penalty().shape[0]
            system[n + at:n + at + size, n + at:n + at + size] = -0.02 * know / size * term.penalty()
            at += size
        system[n + 1:n + 4, n + 1:n + 4] -= 1e-9 * np.eye(3)
        right = np.zeros((n + k, 3))
        right[:n] = off
        weight = np.ones(n)
        for _ in range(rounds):  # blocks far from what the rest says count less and less
            system[:n, :n] = near + np.diag(self.stiff / weight)
            solved = lu_solve(lu_factor(system), right)
            left = np.linalg.norm(self.stiff / weight[:, None] * solved[:n], axis=1)
            weight = 1 / np.maximum(1, left / max(3 * np.median(left), 0.05))
        self.weights, self.side = solved[:n], solved[n:]

    def _unit(self, p):
        return (p - self.centre) / self.scale

    def _side(self, p):
        return np.column_stack([np.ones(len(p)), self._unit(p)] + [t.columns(p) for t in self.terms])

    def __call__(self, p):
        p = np.asarray(p, float)
        flat = p.reshape(-1, 3)
        out, ends = np.empty_like(flat), self._unit(self.points)
        for k in range(0, len(flat), 20000):
            part = flat[k:k + 20000]
            out[k:k + 20000] = self._side(part) @ self.side - cdist(self._unit(part), ends) @ self.weights
        return out.reshape(p.shape)

    def table(self, kind):
        """The fitted numbers of a term."""
        at = 4
        for term in self.terms:
            size = term.penalty().shape[0]
            if term.kind == kind:
                return self.side[at:at + size]
            at += size
        return None


class FineMap:
    def __init__(self, matrix, bend):
        self.matrix, self.bend = np.asarray(matrix, float), bend

    def there(self, p):
        p = np.asarray(p, float)
        return p @ self.matrix[:, :3].T + self.matrix[:, 3] + self.bend(p)

    def back(self, q, rounds=6):
        """The way back, by correcting a first guess with the way there until nothing is left. Next to a jump of the
        helix or a step no place, or two, may lead to q; there the result is off by up to the size of the jump."""
        linear = np.linalg.inv(self.matrix[:, :3]).T
        p = (np.asarray(q, float) - self.matrix[:, 3]) @ linear
        for _ in range(rounds):
            p = p - (self.there(p) - q) @ linear
        return p

    def record(self, old, new):
        """As plain numbers for a file. The matrix is in (x, y, z) order as in the catalogue; the rest is in
        (z, y, x) order as in this package, and says so."""
        b = self.bend
        return {"form": "framemaps-fine/1", "from_volume_id": old, "to_volume_id": new,
                "matrix_xyz": np.hstack([self.matrix[::-1, :3][:, ::-1], self.matrix[::-1, 3:]]).tolist(),
                "bend_zyx": {"centre": b.centre.tolist(), "scale": b.scale, "stiffness": b.stiff,
                             "points": np.round(b.points, 2).tolist(), "weights": np.round(b.weights, 7).tolist(),
                             "side": np.round(b.side, 7).tolist(),
                             "terms": [{"kind": t.kind} | t.numbers() for t in b.terms]}}

    @classmethod
    def read(cls, data):
        m, d = np.asarray(data["matrix_xyz"], float), data["bend_zyx"]
        bend = Bend.__new__(Bend)
        bend.points, bend.weights, bend.side = (np.asarray(d[k], float) for k in ("points", "weights", "side"))
        bend.centre, bend.scale, bend.stiff = np.asarray(d["centre"], float), float(d["scale"]), float(d["stiffness"])
        bend.terms = [KINDS[t["kind"]](**{k: v for k, v in t.items() if k != "kind"}) for t in d["terms"]]
        return cls(np.hstack([m[::-1, :3][:, ::-1], m[::-1, 3:]]), bend)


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


def lone_wolves(p, off, limit=3.0, neighbours=8):
    """Blocks whose leftover differs from the middle of their neighbours' by more than `limit` voxels and by more
    than five times what the neighbours differ among themselves: a match on the wrong feature, not a bend."""
    k = min(neighbours + 1, len(p))
    _, near = cKDTree(p).query(p, k=k)
    middle = np.median(off[near[:, 1:]], axis=1)
    spread = np.median(np.linalg.norm(off[near[:, 1:]] - middle[:, None], axis=2), axis=1)
    return np.linalg.norm(off - middle, axis=1) > np.maximum(limit, 5 * spread)


def background(p, axis_yx):
    z, y, x = p[:, 0] / 1e4, (p[:, 1] - axis_yx[0]) / 3e3, (p[:, 2] - axis_yx[1]) / 3e3
    return np.column_stack([np.ones(len(p)), z, z**2, z**3, y, x, y * y + x * x])


def left_over(columns, v, penalty=None, cap=None):
    """Mean distance that a least-squares fit of these columns leaves, large ones capped."""
    a = columns.T @ columns
    a = a + 1e-6 * np.trace(a) / len(a) * np.eye(len(a)) + (0 if penalty is None else penalty)
    left = np.abs(v - columns @ np.linalg.solve(a, columns.T @ v))
    return float(np.mean(left if cap is None else np.minimum(left, cap)))


def find_helix(p, height_off, axis_yx, pitches=(250, 5000), least_share=0.25, least_size=0.12):
    """A screw pattern in the leftover height, or None. Tries every pitch, both ways round."""
    slow = background(p, axis_yx)
    v = height_off - slow @ np.linalg.lstsq(slow, height_off, rcond=None)[0]
    angle, z = np.arctan2(p[:, 1] - axis_yx[0], p[:, 2] - axis_yx[1]), p[:, 0]
    fine = 0.25 / np.ptp(z)
    rates = np.arange(1 / pitches[1], 1 / pitches[0], fine)
    rates = np.concatenate([-rates[::-1], rates])
    turned = v * np.exp(-1j * angle)
    waves = [np.exp(2j * np.pi * rates[k:k + 256, None] * z[None]) @ turned for k in range(0, len(rates), 256)]
    size = np.abs(np.concatenate(waves)) * 2 / len(v)
    rate = rates[np.argmax(size)]
    if size.max() ** 2 / 2 * len(v) < least_share * float((v**2).sum()) or size.max() < least_size:
        return None
    # The middle turns first, with a table held straight, so that the jump cannot hide between two nodes.
    turn = abs(1 / rate)
    inner = (z > z.min() + 1.7 * turn) & (z < z.max() - 1.7 * turn)
    inner = inner if inner.sum() > 0.4 * len(z) else np.ones(len(z), bool)
    straight = 0.3 * inner.sum() / Helix.nodes * bending(Helix.nodes)
    hold = np.zeros((Helix.nodes + 6,) * 2)
    hold[:Helix.nodes, :Helix.nodes] = straight
    cap = 1.5

    def misfit(helix, use, ends=False):
        c = helix.columns(p[use])
        c = c if ends else c[:, :Helix.nodes]
        extra = np.zeros((c.shape[1] + 6,) * 2)
        extra[:Helix.nodes, :Helix.nodes] = straight
        return left_over(np.column_stack([c, slow[use][:, 1:]]), height_off[use], extra, cap)

    tries = [(misfit(h, inner), h) for pitch in 1 / (rate + np.linspace(-1.5, 1.5, 25) * fine)
             for h in (Helix(axis_yx, pitch, j) for j in np.arange(0, 1, 1 / 36))]
    _, best = min(tries, key=lambda t: t[0])
    tries = [(misfit(h, inner), h) for pitch in 1 / (1 / best.pitch + np.linspace(-0.15, 0.15, 13) * fine)
             for h in (Helix(axis_yx, pitch, j) for j in best.jump + np.arange(-6, 7) / 216)]
    _, best = min(tries, key=lambda t: t[0])
    everywhere = np.ones(len(z), bool)
    plain = misfit(best, everywhere)
    tries = [(misfit(h, everywhere, True), h) for h in
             (Helix(axis_yx, best.pitch, best.jump, low, high)
              for low in z.min() + np.arange(0, 2.01, 0.1) * turn for high in z.max() - np.arange(0, 2.01, 0.1) * turn)]
    score, ended = min(tries, key=lambda t: t[0])
    return ended if score < 0.98 * plain else best


def find_step(p, off, axis_yx, others=(), least=0.3):
    """The height where the leftover jumps by at least `least` voxels at once, or None."""
    slow = np.column_stack([background(p, axis_yx)] + [t.columns(p) for t in others])
    z = p[:, 0]
    margin, stride = min(500, 0.1 * np.ptp(z)), min(50, np.ptp(z) / 60)

    def score(h):
        return left_over(np.column_stack([slow, z > h]), off, cap=1.5)

    rough = min(np.arange(z.min() + margin, z.max() - margin, stride), key=score)
    height = min(rough + np.arange(-10, 11) * stride / 8, key=score)
    jump = np.linalg.lstsq(np.column_stack([slow, z > height]), off, rcond=None)[0][-1]
    gain = score(height) < 0.97 * left_over(slow, off, cap=1.5)
    return Step(height) if gain and np.linalg.norm(jump) >= least else None


def fit_fine(p, q, layer, matrix, axis_yx, look=None, folds=5):
    """The fine map from points p to q; `layer` says which layer of the scroll each belongs to. `look`, if given, is
    asked for the exact slice of a step that the blocks place only roughly: height -> (height, clearness) or None."""
    p, q, layer = np.asarray(p, float), np.asarray(q, float), np.asarray(layer)
    off = q - (p @ matrix[:, :3].T + matrix[:, 3])
    keep = ~lone_wolves(p, off)
    p, off, layer = p[keep], off[keep], layer[keep]
    centre, axis_yx = p.mean(0), np.asarray(axis_yx, float)
    scale = float(np.linalg.norm(p - centre, axis=1).max())
    part = {name: n % folds for n, name in enumerate(np.unique(layer))}
    fold = np.array([part[v] for v in layer])

    def judge(terms):
        """Mean error on layers left out in turn, for the best stiffness: (score, stiffness)."""
        scores = []
        for stiff in STIFF:
            errors = np.empty(len(p))
            for f in range(folds):
                out = fold == f
                errors[out] = np.linalg.norm(Bend(p[~out], off[~out], stiff, terms, centre, scale, rounds=2)(p[out])
                                             - off[out], axis=1)
            scores.append(float(np.mean(np.minimum(errors, 2))))
        best = min(scores)
        return best, max(s for s, v in zip(STIFF, scores) if v <= 1.005 * best)

    terms, (score, stiff) = [], judge([])
    said = {"none": round(score, 4)}
    helix = find_helix(p, off[:, 0], axis_yx)
    step, seen = find_step(p, off, axis_yx, [helix] if helix else []), None
    if step is not None and look is not None:
        seen = look(step.height)
        step = step if seen is None else Step(seen[0])
    rings = Rings(axis_yx, np.hypot(*(p[:, 1:] - axis_yx).T).max())
    for term in (helix, step, rings):
        if term is None:
            continue
        better, stiffer = judge(terms + [term])
        said[term.kind] = round(better, 4)
        if better < 0.99 * score:
            terms, score, stiff = terms + [term], better, stiffer
    bend = Bend(p, off, stiff, terms, centre, scale)
    facts = {"stiffness": stiff, "left_out_layers_mean": said, "blocks": len(p), "odd_blocks": int((~keep).sum()),
             "terms": [t.kind for t in terms], "helix": None, "step": None}
    if bend.table("helix") is not None:
        t = bend.table("helix")[:Helix.nodes, 0]
        h = next(t for t in terms if t.kind == "helix")
        facts["helix"] = {"pitch": round(h.pitch, 2), "height_error": [round(float(t.min() - t.mean()), 2),
                                                                      round(float(t.max() - t.mean()), 2)],
                          "stands_still_below": round(h.low) if h.low > -1e8 else None,
                          "and_above": round(h.high) if h.high < 1e8 else None}
    if bend.table("step") is not None:
        s = next(t for t in terms if t.kind == "step")
        facts["step"] = {"old_z": round(s.height, 1), "jump_xyz": np.round(bend.table("step")[0][::-1], 2).tolist(),
                         "seen_in_the_slices": None if seen is None else seen[1]}
    return FineMap(matrix, bend), facts
