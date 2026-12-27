"""Maps fitted to matched blocks: one matrix, and the fine map for what no single matrix can follow.

    fine(p) = M p + D(p) + the terms the blocks ask for

D is a smooth bend, a regularised thin-plate spline D(p) = [1 u] A + sum_i w_i * -|u - c_i|, u = (p - centre) / scale:
the model that the Vesuvius project's own registration uses for its deformations, written anew. The terms describe how
a reconstruction goes wrong:

* Helix: a helical scan reconstructed with a slightly wrong pitch puts each place too high or too low, and turned a
  little, by an amount that depends on where it lies on the screw line: it grows along one turn, then jumps back. In
  the first and the last turn the reconstruction uses one fixed set of views, so there the screw stands still and the
  slices are not stretched.
* Step: at one height the volume lacks slices, or has some twice.
* Rings: a shift that depends on the distance from the rotation axis (a tilted or shifted detector).

Which terms are used, and how stiff the bend is, gets decided by leaving out whole layers of the *fitted* blocks in
turn. The layers held out for the report take no part in any choice made here. Points are (z, y, x). The shift within
a slice is kept as one complex number, x + iy, so that "outwards" and "around" stay the same numbers all around."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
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


def both(a, b):
    """Every product of a column of a with a column of b: weights for a table with two sides."""
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)


def bending(count, other=None):
    """The penalty for a table that is not straight between its nodes, and a trifle for not being zero, because a
    table that is the same everywhere cannot be told from the matrix. `other`: nodes along a second side."""
    d = np.diff(np.eye(count), 2, axis=0)
    one = d.T @ d
    if other is None:
        return one + 1e-3 * np.eye(count)
    e = np.diff(np.eye(other), 2, axis=0)
    return np.kron(one, np.eye(other)) + np.kron(np.eye(count), e.T @ e) + 1e-2 * np.eye(count * other)


def blocks(*parts):
    """Square matrices along the diagonal of one."""
    size = sum(len(p) for p in parts)
    out, at = np.zeros((size, size)), 0
    for p in parts:
        out[at:at + len(p), at:at + len(p)] = p
        at += len(p)
    return out


class Around:
    """Distance from the rotation axis, 0 to 1, and direction from it, as a complex number of size 1."""

    def __init__(self, axis_yx, radius):
        self.axis_yx, self.radius = np.asarray(axis_yx, float), float(radius)

    def polar(self, p):
        w = p[:, 2] - self.axis_yx[1] + 1j * (p[:, 1] - self.axis_yx[0])
        r = np.abs(w)
        return r / self.radius, w / np.maximum(r, 1e-6)

    def numbers(self):
        return {"axis_yx": self.axis_yx.tolist(), "radius": self.radius}


class Helix(Around):
    kind, nodes, coarse, rings = "helix", 24, 12, 5

    def __init__(self, axis_yx, radius, pitch, jump, low=-1e9, high=1e9):
        super().__init__(axis_yx, radius)
        self.pitch, self.jump, self.low, self.high = float(pitch), float(jump), float(low), float(high)

    def phase(self, p):
        """The place on the screw line, 0 to 1 from one side of the jump to the other."""
        turn = np.angle(self.polar(p)[1]) / (2 * np.pi)
        return np.mod(turn - np.clip(p[:, 0], self.low, self.high) / self.pitch - self.jump, 1.0)

    def ends(self, p):
        return np.column_stack([np.minimum(p[:, 0] - self.low, 0), np.maximum(p[:, 0] - self.high, 0)]) / 1000

    def height(self, p):
        at = self.phase(p)
        return np.column_stack([hats(at, self.nodes), self.ends(p),
                                both(hats(at, self.coarse), hats(self.polar(p)[0], self.rings))])

    def plane(self, p):
        r, out = self.polar(p)
        return both(hats(self.phase(p), self.coarse), hats(r, self.rings)[:, 1:]) * out[:, None]

    def penalties(self):
        return blocks(bending(self.nodes), 1e-3 * np.eye(2), bending(self.coarse, self.rings)), \
            bending(self.coarse, self.rings - 1)

    def numbers(self):
        return super().numbers() | {"pitch": self.pitch, "jump": self.jump, "low": self.low, "high": self.high}


class Step:
    kind = "step"

    def __init__(self, height):
        self.at = float(height)

    def height(self, p):
        return (p[:, :1] > self.at).astype(float)

    plane = height

    def penalties(self):
        return 1e-3 * np.eye(1), 1e-3 * np.eye(1)

    def numbers(self):
        return {"height": self.at}


class Rings(Around):
    kind, nodes = "rings", 12

    def height(self, p):
        r, out = self.polar(p)
        table = hats(r, self.nodes)
        return np.column_stack([table, table[:, 1:] * out.real[:, None], table[:, 1:] * out.imag[:, None]])

    def plane(self, p):
        r, out = self.polar(p)
        table = hats(r, self.nodes)
        return np.column_stack([table, table[:, 1:] * out[:, None], table[:, 1:] * out.conj()[:, None]])

    def penalties(self):
        one = blocks(bending(self.nodes), bending(self.nodes - 1), bending(self.nodes - 1))
        return one, one


KINDS = {t.kind: t for t in (Helix, Step, Rings)}


class Bend:
    """The spline and the terms, fitted together to the shifts `off` that the matrix leaves at points `p`."""

    def __init__(self, p, off, stiff, terms=(), centre=None, scale=None, rounds=3):
        self.points = np.asarray(p, float)
        self.centre = self.points.mean(0) if centre is None else np.asarray(centre, float)
        self.scale = float(np.linalg.norm(self.points - self.centre, axis=1).max()) if scale is None else float(scale)
        self.stiff, self.terms = float(stiff), list(terms)
        n, up, flat = len(self.points), self._side(self.points, "height"), self._side(self.points, "plane")
        # The tables are held together by a penalty of a few percent of what the blocks say about them.
        know = 0.02 * n / (self.stiff + 0.3)
        hold = [blocks(1e-9 * np.eye(4), *[know / len(t.penalties()[k]) * t.penalties()[k] for t in self.terms])
                for k in (0, 1)]
        near = 2.5 - cdist(self._unit(self.points), self._unit(self.points))  # the 2.5 falls out: the weights sum to 0
        right = np.column_stack([up, flat.real, flat.imag, off])
        want = [off[:, 0], off[:, 2] + 1j * off[:, 1]]
        weight, a, b = np.ones(n), up.shape[1], flat.shape[1]
        for _ in range(rounds):  # blocks far from what the rest says count less and less
            solved = cho_solve(cho_factor(near + np.diag(self.stiff / weight), check_finite=False), right,
                               check_finite=False)
            parts = [(up, solved[:, :a], solved[:, a + 2 * b], hold[0], want[0]),
                     (flat, solved[:, a:a + b] + 1j * solved[:, a + b:a + 2 * b],
                      solved[:, a + 2 * b + 2] + 1j * solved[:, a + 2 * b + 1], hold[1], want[1])]
            self.sides, pull = [], []
            for side, eased, value, held, _ in parts:
                t = side.conj().T
                found = np.linalg.solve(t @ eased + held, t @ value)
                self.sides.append(found)
                pull.append(value - eased @ found)
            self.weights = np.column_stack([pull[0], pull[1].imag, pull[1].real])
            left = np.linalg.norm(self.stiff / weight[:, None] * self.weights, axis=1)
            weight = 1 / np.maximum(1, left / max(3 * np.median(left), 0.05))

    def _unit(self, p):
        return (p - self.centre) / self.scale

    def _side(self, p, what):
        return np.column_stack([np.ones(len(p)), self._unit(p)] + [getattr(t, what)(p) for t in self.terms])

    def __call__(self, p):
        p = np.asarray(p, float)
        flat = p.reshape(-1, 3)
        out, ends = np.empty_like(flat), self._unit(self.points)
        for k in range(0, len(flat), 20000):
            part = flat[k:k + 20000]
            plane = self._side(part, "plane") @ self.sides[1]
            out[k:k + 20000] = np.column_stack([self._side(part, "height") @ self.sides[0], plane.imag, plane.real]) \
                - cdist(self._unit(part), ends) @ self.weights
        return out.reshape(p.shape)

    def fitted(self):
        """The fitted numbers of every term: (height, plane) each."""
        at, out = [4, 4], []
        for term in self.terms:
            size = [len(q) for q in term.penalties()]
            out.append([side[i:i + n] for side, i, n in zip(self.sides, at, size)])
            at = [i + n for i, n in zip(at, size)]
        return out


class FineMap:
    def __init__(self, matrix, bend):
        self.matrix, self.bend = np.asarray(matrix, float), bend

    def there(self, p):
        p = np.asarray(p, float)
        return p @ self.matrix[:, :3].T + self.matrix[:, 3] + self.bend(p)

    def back(self, q, rounds=8):
        """The way back, by correcting a first guess with the way there until nothing is left. Next to a jump of the
        helix or a step no place, or two, may lead to q; there the result is off by up to the size of the jump."""
        linear = np.linalg.inv(self.matrix[:, :3]).T
        flat = np.asarray(q, float).reshape(-1, 3)
        p, todo = (flat - self.matrix[:, 3]) @ linear, np.arange(len(flat))
        for _ in range(rounds):
            step = (self.there(p[todo]) - flat[todo]) @ linear
            p[todo] -= step
            todo = todo[np.abs(step).max(1) > 1e-6]
            if len(todo) == 0:
                break
        return p.reshape(np.shape(q))

    def record(self, old, new):
        """As plain numbers for a file. The matrix is in (x, y, z) order as in the catalogue; the rest is in
        (z, y, x) order as in this package, and says so."""
        b = self.bend
        return {"form": "framemaps-fine/1", "from_volume_id": old, "to_volume_id": new,
                "matrix_xyz": np.hstack([self.matrix[::-1, :3][:, ::-1], self.matrix[::-1, 3:]]).tolist(),
                "bend_zyx": {"centre": b.centre.tolist(), "scale": b.scale, "stiffness": b.stiff,
                             "points": np.round(b.points, 2).tolist(), "weights": np.round(b.weights, 7).tolist(),
                             "height": np.round(b.sides[0], 7).tolist(),
                             "plane_x": np.round(b.sides[1].real, 7).tolist(),
                             "plane_y": np.round(b.sides[1].imag, 7).tolist(),
                             "terms": [{"kind": t.kind} | t.numbers() for t in b.terms]}}

    @classmethod
    def read(cls, data):
        m, d = np.asarray(data["matrix_xyz"], float), data["bend_zyx"]
        bend = Bend.__new__(Bend)
        bend.points, bend.weights = np.asarray(d["points"], float), np.asarray(d["weights"], float)
        bend.sides = [np.asarray(d["height"], float), np.asarray(d["plane_x"]) + 1j * np.asarray(d["plane_y"])]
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


def left_over(columns, v, cap=1.5):
    """Mean distance that a least-squares fit of these columns leaves, large ones capped."""
    t = columns.conj().T
    a = t @ columns
    a = a + 1e-6 * np.trace(a).real / len(a) * np.eye(len(a))
    left = np.abs(v - columns @ np.linalg.solve(a, t @ v))
    return float(np.mean(np.minimum(left, cap)))


def find_helix(p, left, axis_yx, pitches=(250, 5000), least=40.0):
    """A screw pattern in the shifts `left` (slow parts taken out): a list of none, or of two, without and with ends
    where the screw stands still. Tries every pitch, both ways round. Weak patterns are let through: whether the
    term is worth having is decided on layers left out."""
    radius = np.hypot(*(p[:, 1:] - axis_yx).T).max()
    out = Around(axis_yx, radius).polar(p)[1]
    low, high = np.percentile(left, [1, 99], axis=0)
    left = np.clip(left, low, high)
    height, plane, z = left[:, 0], (left[:, 2] + 1j * left[:, 1]) * out.conj(), p[:, 0]
    fine = 0.25 / np.ptp(z)
    rates = np.arange(1 / pitches[1], 1 / pitches[0], fine)
    if len(rates) < 20:
        return []
    rates = np.concatenate([-rates[::-1], rates])
    # One turn of the screw is one wave: how strong is it at each pitch, against the typical strength?
    turned = np.column_stack([height, plane, plane.conj()]) * out.conj()[:, None]
    size = np.abs(np.concatenate([np.exp(2j * np.pi * rates[k:k + 256, None] * z[None]) @ turned
                                  for k in range(0, len(rates), 256)]))
    strong = ((size / np.median(size, axis=0)) ** 2).sum(1)
    if strong.max() < least:
        return []
    rate = rates[np.argmax(strong)]
    # The middle turns first. The run of the shift along a turn is taken as a cubic here, which cannot follow a jump:
    # so every block on the wrong side of it costs its full distance, and the jump is found to a degree or two.
    turn, slow = abs(1 / rate), background(p, axis_yx)[:, 1:]
    inner = (z > z.min() + 1.7 * turn) & (z < z.max() - 1.7 * turn)
    inner = inner if inner.sum() > 0.4 * len(z) else np.ones(len(z), bool)

    def misfit(helix, use, ends=False):
        along = helix.phase(p[use])[:, None] ** np.arange(4)
        up = np.column_stack([along] + ([helix.ends(p[use])] if ends else []) + [slow[use]])
        return left_over(up, height[use]) + left_over(along, plane[use])

    def best_of(helices, *how):
        return min(((misfit(h, *how), h) for h in helices), key=lambda t: t[0])

    _, best = best_of([Helix(axis_yx, radius, pitch, j) for pitch in 1 / (rate + np.linspace(-1.5, 1.5, 25) * fine)
                       for j in np.arange(0, 1, 1 / 36)], inner)
    _, best = best_of([Helix(axis_yx, radius, pitch, j)
                       for pitch in 1 / (1 / best.pitch + np.linspace(-0.15, 0.15, 13) * fine)
                       for j in best.jump + np.arange(-6, 7) / 216], inner)
    everywhere = np.ones(len(z), bool)
    _, ended = best_of([Helix(axis_yx, radius, best.pitch, best.jump, low, high)
                            for low in z.min() + np.arange(0, 2.01, 0.1) * turn
                            for high in z.max() - np.arange(0, 2.01, 0.1) * turn], everywhere, True)
    return [best, ended]


def find_step(p, off, axis_yx, others=(), least=0.3):
    """The height where the leftover jumps by at least `least` voxels at once, or None."""
    slow = np.column_stack([background(p, axis_yx)] + [t.height(p) for t in others])
    z = p[:, 0]
    margin, stride = min(500, 0.1 * np.ptp(z)), min(50, np.ptp(z) / 60)

    def score(h):
        return left_over(np.column_stack([slow, z > h]), off)

    rough = min(np.arange(z.min() + margin, z.max() - margin, stride), key=score)
    height = min(rough + np.arange(-10, 11) * stride / 8, key=score)
    jump = np.linalg.lstsq(np.column_stack([slow, z > height]), off, rcond=None)[0][-1]
    gain = score(height) < 0.97 * left_over(slow, off)
    return Step(height) if gain and np.linalg.norm(jump) >= least else None


def fit_fine(p, q, layer, matrix, axis_yx, look=None, folds=5):
    """The fine map from points p to q; `layer` says which layer of the scroll each belongs to. `look`, if given, is
    asked for the exact slice of a step that the blocks place only between two heights: (low, high) -> (height,
    clearness) or None."""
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
    said, seen = {"none": round(score, 4)}, {}
    # The rings may show only once the helix is out of the way, and one step after another.
    for kind in ("rings", "helix", *["step"] * 5, "rings"):
        if kind != "step" and any(t.kind == kind for t in terms):
            continue
        if kind == "rings":
            found = [Rings(axis_yx, np.hypot(*(p[:, 1:] - axis_yx).T).max())]
        elif kind == "helix":
            found = find_helix(p, off - Bend(p, off, 1.0, terms, centre, scale)(p), axis_yx)
        else:
            step = find_step(p, off, axis_yx, terms)
            exact = None
            if step is not None and look is not None:
                z = p[:, 0]  # no block between two heights knows where in between the jump is
                exact = look(z[z <= step.at].max() - 64, z[z > step.at].min() + 64)
            found = [] if step is None else [step if exact is None else Step(exact[0])]
            if exact is not None:
                seen[found[0].at] = exact[1]
        tried = [(*judge(terms + [term]), term) for term in found]
        if not tried:
            continue
        better, stiffer, term = min(tried, key=lambda t: t[0])
        said[kind] = round(better, 4)
        if better < 0.99 * score:
            terms, score, stiff = terms + [term], better, stiffer
    bend = Bend(p, off, stiff, terms, centre, scale)
    use = {t.kind: t for t in terms}
    facts = {"stiffness": stiff, "left_out_layers_mean": said, "blocks": len(p), "odd_blocks": int((~keep).sum()),
             "terms": [t.kind for t in terms], "helix": None, "steps": []}
    if "helix" in use:
        h = use["helix"]
        t = bend.fitted()[terms.index(h)][0]
        t = t[:h.nodes] + hats(np.linspace(0, 1, h.nodes), h.coarse) @ t[h.nodes + 2:].reshape(h.coarse, -1).mean(1)
        facts["helix"] = {"pitch": round(h.pitch, 1), "height_error": [round(float(t.min() - t.mean()), 2),
                                                                      round(float(t.max() - t.mean()), 2)],
                          "stands_still_below": round(h.low) if h.low > -1e8 else None,
                          "and_above": round(h.high) if h.high < 1e8 else None}
    for term, (up, flat) in zip(terms, bend.fitted()):
        if term.kind == "step":
            facts["steps"].append({"old_z": round(term.at, 1),
                                   "jump_xyz": [round(float(v), 2) for v in (flat[0].real, flat[0].imag, up[0])],
                                   "seen_in_the_slices": seen.get(term.at)})
    return FineMap(matrix, bend), facts
