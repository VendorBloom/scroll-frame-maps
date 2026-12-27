"""Find the affine map from one volume of a scroll to another, and say how good it is.

1. Start: both volumes at a coarse level, whole. First the plain guess (same way up, slices
   stretched to the new count); if the blocks do not agree with it, every flip and every turn
   about the long axis is tried.
2. Ladder: at finer and finer levels, blocks of the old volume are matched to the new one by phase
   correlation, and an affine map is fitted to the matches.
3. Finish: many small blocks at full resolution. Whole layers of the scroll (every fifth) are kept out
   of the fit, and the error is read on the blocks of those layers only. Two maps are fitted to the other
   layers: one matrix, as the catalogue holds it, and the fine map of bend.py.

Matrices in this file are 3x4, in array order (z, y, x), and take a level-0 voxel index of the old
volume to one of the new volume. `swap_axes` turns them into the catalogue's (x, y, z) order.
"""

from __future__ import annotations

import itertools
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np
from scipy import fft, ndimage

from .bend import Bend, fit_fine, least_absolute, lone_wolves
from .stores import InMemory, open_levels


@dataclass
class Settings:
    slabs: int = 40          # layers of equal height along the scroll
    per_slab: int = 60       # blocks measured in each layer at full resolution
    keep_out: int = 5        # every how many layers one is kept out of the fit
    block: int = 64          # block edge at full resolution, in voxels
    coarse_side: int = 760   # the whole volume is held in memory at the first level this small
    seed: int = 1
    threads: int = 4
    sure: float = 0.7        # likeness of the coarse blocks from which the plain guess is taken as the start
    # What a block must fulfil to count at all. None of these looks at the fitted map.
    cover: float = 0.98      # share of its voxels that are not empty, in both volumes
    ncc: float = 0.30        # likeness of the two blocks once aligned (windowed correlation)
    clear: float = 12.0      # height of the correlation peak over its background, in deviations
    # Only a flag: the two readings of the shift, peak and refined, differ by more than this many voxels.
    # Such blocks count, because they are not spread evenly: they sit where one of the volumes is torn or bent.
    agree: float = 0.50
    least_held_out: int = 30


# What the held-out blocks have to say about a map before it is given out: (median, 90th percentile), in voxels.
# B is good for carrying surfaces and labels, not for work below a voxel. What misses B is left out.
GRADES = {"A": (0.3, 1.0), "B": (0.6, 1.5)}


# ---------------------------------------------------------------- matrices

def swap_axes(m):
    """A 3x4 map between (z, y, x) and (x, y, z) order, either way."""
    m = np.asarray(m, float)
    return np.hstack([m[::-1, :3][:, ::-1], m[::-1, 3:]])


def apply(m, points):
    m = np.asarray(m, float)
    return np.asarray(points, float) @ m[:, :3].T + m[:, 3]


def inverse(m):
    back = np.linalg.inv(np.asarray(m, float)[:, :3])
    return np.hstack([back, -back @ np.asarray(m, float)[:, 3:]])


# ---------------------------------------------------------------- one block

@lru_cache(maxsize=8)
def window(size):
    out = np.ones(size, np.float32)
    for axis, n in enumerate(size):
        shape = [1, 1, 1]
        shape[axis] = n
        out = out * np.hanning(n + 2)[1:-1].astype(np.float32).reshape(shape)
    return out


@lru_cache(maxsize=8)
def smoother(size, blur):
    """Weights that let the phase correlation peak become a Gaussian of `blur` voxels."""
    parts = [np.exp(-0.5 * (2 * np.pi * f * blur) ** 2) for f in
             (np.fft.fftfreq(size[0]), np.fft.fftfreq(size[1]), np.fft.rfftfreq(size[2]))]
    return (parts[0][:, None, None] * parts[1][None, :, None] * parts[2][None, None, :]).astype(np.float32)


def top(cross, size, reach, blur):
    """The place of the correlation peak (sub-voxel), and its height in deviations of the rest."""
    cc = fft.irfftn(cross * smoother(size, blur), s=size, workers=1)
    reach = [min(reach, n // 2 - 2) for n in size]
    near = cc[np.ix_(*[np.arange(-r - 1, r + 2) % n for r, n in zip(reach, size)])]
    inner = near[1:-1, 1:-1, 1:-1]
    peak = np.array(np.unravel_index(np.argmax(inner), inner.shape))
    height, spread = float(inner[tuple(peak)]), float(cc.std())
    place = peak - np.array(reach, float)
    if height <= 0 or spread == 0:
        return place, 0.0
    for axis in range(3):
        # Three points on the logarithm of a Gaussian give its centre exactly.
        around = [near[tuple(peak + 1 + step * (np.arange(3) == axis))] for step in (-1, 0, 1)]
        low, mid, high = np.log(np.maximum(around, 1e-3 * height))
        bend = low - 2 * mid + high
        if bend < 0:
            place[axis] += np.clip(0.5 * (low - high) / bend, -0.5, 0.5)
    return place, height / spread


def spectra(a, b):
    w = window(a.shape)
    return (fft.rfftn((a - float(a.mean())) * w, workers=1), fft.rfftn((b - float(b.mean())) * w, workers=1))


def shift_between(a, b, reach, blur=1.0):
    """How far block b is moved against block a: b(i + shift) looks like a(i).

    Phase correlation: only the phases of the two spectra count, not their strengths, so two
    reconstructions with different filters can be compared and a far shift is still found.
    Returns the shift and the height of the peak in deviations of the background."""
    fa, fb = spectra(a, b)
    cross = np.conj(fa) * fb
    strength = np.abs(cross)
    cross /= strength + 1e-9 * float(strength.max()) + 1e-30
    return top(cross, a.shape, reach, blur)


@lru_cache(maxsize=8)
def rings(size):
    """For the half spectrum of a block: the ring of equal wavelength each entry is in, how many entries of the
    whole spectrum it stands for, and its angular frequency along each axis."""
    f = [np.fft.fftfreq(size[0]), np.fft.fftfreq(size[1]), np.fft.rfftfreq(size[2])]
    grid = np.meshgrid(*f, indexing="ij")
    far = np.sqrt(sum(g**2 for g in grid))
    ring = np.minimum((far * min(size)).round().astype(np.int32), min(size) // 2 + 1)
    twice = np.full(far.shape, 2.0, np.float32)
    twice[..., 0] = 1
    if size[2] % 2 == 0:
        twice[..., -1] = 1
    return ring.ravel(), twice.ravel(), [2 * np.pi * g.ravel().astype(np.float32) for g in grid]


def last_step(a, b):
    """The small shift that is left between two blocks already close to each other, as exactly as the data allow.

    Each wavelength counts by how well the two blocks agree at it (ring correlation c, weight c/(1-c^2), which is
    the most likely shift for a common signal under independent noise). Returns the shift and its expected error."""
    fa, fb = (f.ravel() for f in spectra(a, b))
    ring, twice, omega = rings(a.shape)
    cross = np.conj(fa) * fb
    power = [np.bincount(ring, (f.real**2 + f.imag**2) * twice) for f in (fa, fb)]
    common = np.bincount(ring, cross.real * twice) / np.sqrt(power[0] * power[1] + 1e-30)
    common = np.clip(common, 0, 0.999)
    common[0] = common[min(a.shape) // 2:] = 0  # the mean, and the corners beyond the shortest full wave
    weight = common / (1 - common**2) / np.sqrt(power[0] * power[1] + 1e-30) * np.bincount(ring, twice)
    weight = weight[ring] * twice
    pull, hold = weight * cross.imag, weight * cross.real
    slope = np.array([-float((pull * o).sum()) for o in omega])
    bend = np.array([[float((hold * p * q).sum()) for q in omega] for p in omega])
    if np.linalg.eigvalsh(bend)[0] <= 0:
        return np.zeros(3), 9.0
    # 3.4: the window ties neighbouring frequencies together, so fewer of them are independent.
    return np.linalg.solve(bend, slope), float(np.sqrt(3.4 / np.linalg.eigvalsh(bend)[0]))


def likeness(a, b):
    """Windowed normalised correlation of two blocks, -1 to 1."""
    w = window(a.shape)
    a, b = (a - float(a.mean())) * w, (b - float(b.mean())) * w
    size = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / size) if size > 0 else 0.0


class Follow:
    """The part of volume B that map m lays over a block of volume A, sampled on A's voxels."""

    def __init__(self, level_b, m, factor_a, origin, size, order, about=(0, 0, 0), reach=4):
        self.size, self.order, self.about, self.reach = size, order, np.asarray(about, float), reach
        fa, fb = factor_a, level_b.factor
        self.step = m[:, :3] * (fa / fb)
        first = m[:, :3] @ (fa * np.asarray(origin, float) + (fa - 1) / 2) + m[:, 3]
        self.start = (first - (fb - 1) / 2) / fb
        corners = self.start + (np.array(list(itertools.product(*[(0, n - 1) for n in size])))
                                + self.about) @ self.step.T
        pad = (2 if order == 1 else 9) + np.abs(self.step).sum(1) * reach
        self.low = np.floor(corners.min(0) - pad).astype(int)
        patch = level_b.read(self.low, np.ceil(corners.max(0) + pad).astype(int) + 1)
        self.patch, self.spline = patch.astype(np.float32), None

    def covers(self, move):
        return np.abs(np.asarray(move) - self.about).max() <= self.reach

    def block(self, move=(0, 0, 0), order=None):
        """The block, with every voxel of A's grid moved by `move` of A's voxels first."""
        order = order or self.order
        source = self.patch
        if order > 1:
            if self.spline is None:
                self.spline = ndimage.spline_filter(self.patch, order, output=np.float32)
            source = self.spline
        offset = self.start + self.step @ np.asarray(move, float) - self.low
        return ndimage.affine_transform(source, self.step, offset, output_shape=self.size, order=order,
                                        prefilter=False, output=np.float32)


def measure_block(level_a, level_b, m, origin, size, reach, order, passes, wanted):
    """Where the content of one block of A is found in B. Returns a dict, with `why` set if it does not count."""
    fa = level_a.factor
    centre = fa * (np.asarray(origin, float) + (np.asarray(size) - 1) / 2) + (fa - 1) / 2
    out = {"centre": centre, "why": None}
    a = level_a.read(origin, np.asarray(origin) + size)
    out["cover_a"] = float(np.count_nonzero(a)) / a.size
    if out["cover_a"] < wanted.cover or a.std() == 0:
        return out | {"why": "empty in the old volume"}
    a = a.astype(np.float32)
    there = Follow(level_b, m, fa, origin, size, order)
    b = there.block(order=1)
    out["cover_b"] = float(np.count_nonzero(b > 0.5)) / b.size
    if out["cover_b"] < wanted.cover or b.std() == 0:
        return out | {"why": "empty in the new volume"}
    out["ncc_start"] = likeness(a, b)
    if order > 1:
        b = there.block()
    move, clear = np.zeros(3), 0.0
    for _ in range(passes):
        step, clear = shift_between(a, b, reach)
        move = move + step
        if not there.covers(move):  # further than the voxels at hand: read again around the new place
            there = Follow(level_b, m, fa, origin, size, order, about=move)
        b = there.block(move)
    # The peak gives the place to a fraction of a voxel, the last step refines it. They have to agree.
    step, sigma = last_step(a, b)
    differ = float(np.linalg.norm(step))
    move = move + np.clip(step, -1, 1)
    out.update(shift=move * fa, clear=clear, differ=differ, sigma=sigma * fa, ncc=likeness(a, b),
               there=apply(m, centre + move * fa))
    if out["ncc"] < wanted.ncc:
        out["why"] = "not alike"
    elif clear < wanted.clear:
        out["why"] = "no clear peak"
    out["unsure"] = differ > wanted.agree
    return out


def measure(level_a, level_b, m, origins, size, reach, order, passes, wanted, shifts=None):
    """measure_block for many blocks. `shifts`: how far from the map's place to start, for each block."""
    def one(job):
        origin, shift = job
        start = np.hstack([m[:, :3], (m[:, 3] + shift)[:, None]])
        return measure_block(level_a, level_b, start, origin, size, reach, order, passes, wanted)

    shifts = np.zeros((len(origins), 3)) if shifts is None else shifts
    with ThreadPoolExecutor(wanted.threads) as pool:
        return list(pool.map(one, [(np.asarray(o), s) for o, s in zip(origins, shifts)]))


# ---------------------------------------------------------------- where to put the blocks

def filled(coarse, low, high):
    """Share of voxels that are not empty in boxes given in level-0 voxels, read off a coarse level."""
    table = getattr(coarse, "table", None)
    if table is None:
        table = np.zeros(np.array(coarse.shape) + 1, np.int32)
        table[1:, 1:, 1:] = (coarse.array > 0).cumsum(0, np.int32).cumsum(1, np.int32).cumsum(2, np.int32)
        coarse.table = table
    a = np.floor(np.asarray(low) / coarse.factor + 0.25).astype(int)
    b = np.maximum(np.ceil(np.asarray(high) / coarse.factor - 0.25).astype(int), a + 1)
    volume = np.prod(b - a, axis=-1)
    a, b = (np.clip(v, 0, coarse.shape) for v in (a, b))
    total = 0
    for pick in itertools.product((0, 1), repeat=3):
        corner = [np.where(p, b[..., k], a[..., k]) for k, p in enumerate(pick)]
        total = total + (-1) ** (3 - sum(pick)) * table[tuple(corner)].astype(np.int64)
    return total / volume


def place_blocks(level_a, coarse_a, coarse_b, m, size, count, slabs, rng, cover):
    """Block origins inside the scroll in both volumes, `count` in each of `slabs` layers, at random.

    Blocks sit on the store's own chunks, so that one block is one request; only a small volume with
    too few such places gets blocks in between."""
    size = np.asarray(size)
    f = level_a.factor
    step = size if getattr(level_a, "chunk", None) == tuple(size) else np.maximum(size // 2, 1)
    # A block that has to be full must be full in the new volume too: look at its corners and its middle.
    corners = np.array(list(itertools.product((0, 1), repeat=3))) * (size - 1)
    looks = np.vstack([corners, size / 2]) if cover > 0.9 else [size / 2]
    while True:
        axes = [np.arange(0, max(n - s, 0) + 1, t) for n, s, t in zip(level_a.shape, size, step)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        grid = grid[filled(coarse_a, grid * f, (grid + size) * f) >= cover]
        for look in looks:
            there = apply(m, (grid + look) * f)
            grid = grid[filled(coarse_b, there - 0.5, there + 0.5) > 0]
        if len(grid) >= 2 * count * slabs or step.max() <= max(4, size.max() // 8):
            break
        step = np.maximum(step // 2, 1)
    if len(grid) == 0:
        return grid, np.zeros(0, int)
    middle = grid[:, 0] + size[0] / 2
    low, high = middle.min(), middle.max() + 1e-6
    slab = np.minimum(((middle - low) / (high - low) * slabs).astype(int), slabs - 1)
    chosen = [rng.permutation(np.flatnonzero(slab == s))[:count] for s in range(slabs)]
    chosen = np.concatenate(chosen).astype(int)
    return grid[chosen], slab[chosen]


# ---------------------------------------------------------------- fitting

def fit_affine(p, q):
    a = np.hstack([p, np.ones((len(p), 1))])
    return np.linalg.lstsq(a, q, rcond=None)[0].T


def fit_robust(p, q, limit, seed=0, tries=600):
    """Affine map from points p to q that ignores matches further than `limit` from the consensus."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if len(p) < 8:
        raise ValueError(f"only {len(p)} matches")
    rng = np.random.default_rng(seed)
    centre, spread = p.mean(0), p.std(0) + 1e-9
    unit = (p - centre) / spread
    best = np.zeros(len(p), bool)
    for _ in range(tries):
        pick = rng.choice(len(p), 5, replace=False)
        if np.linalg.svd(np.hstack([unit[pick], np.ones((5, 1))]), compute_uv=False)[-1] < 0.15:
            continue  # nearly in one plane
        m = fit_affine(unit[pick], q[pick])
        good = np.linalg.norm(apply(m, unit) - q, axis=1) <= limit
        if good.sum() > best.sum():
            best = good
    if best.sum() < 8:
        raise ValueError("the matches do not agree on one map")
    for _ in range(20):
        m = fit_affine(unit[best], q[best])
        good = np.linalg.norm(apply(m, unit) - q, axis=1) <= limit
        if (good == best).all():
            break
        best = good
        if best.sum() < 8:
            raise ValueError("the matches do not agree on one map")
    linear = m[:, :3] / spread
    return np.hstack([linear, (m[:, 3] - linear @ centre)[:, None]]), best


# ---------------------------------------------------------------- the start

def load_coarse(levels, side):
    """The first level whose longest side is at most `side`, whole, in memory."""
    level = next((v for v in levels if max(v.shape) <= side), levels[-1])
    array = level.read((0, 0, 0), level.shape)
    while max(array.shape) > 1.5 * side:  # a store without coarse levels
        array = pool_mean(array)
        level = InMemory(array, level.factor * 2)
    return InMemory(array, level.factor)


def pool_mean(array):
    z, y, x = (n // 2 * 2 for n in array.shape)
    a = array[:z, :y, :x].astype(np.float32)
    return a.reshape(z // 2, 2, y // 2, 2, x // 2, 2).mean((1, 3, 5)).astype(array.dtype)


def plain_guess(shape_a, shape_b, ratio):
    """Same way up, same axis; slices stretched to the new count when that is a small change."""
    a, b = np.asarray(shape_a, float), np.asarray(shape_b, float)
    scale = np.full(3, ratio)
    if abs(b[0] / (a[0] * ratio) - 1) < 0.03:
        scale[0] = b[0] / a[0]
    return np.hstack([np.diag(scale), ((b - 1) / 2 - scale * (a - 1) / 2)[:, None]])


def shrink(volume, um, spacing):
    """A small copy with voxels of `spacing` micrometres, and its grid step and origin in level-0 voxels."""
    ratio = spacing / (um * volume.factor)
    a = ndimage.gaussian_filter(volume.array.astype(np.float32), max(0.4 * ratio, 0.01))
    size = [max(int(np.ceil(n / ratio)), 1) for n in a.shape]
    small = ndimage.affine_transform(a, np.full(3, ratio), 0.5 * ratio - 0.5, output_shape=size, order=1)
    small = ndimage.gaussian_filter(small, 0.6) - ndimage.gaussian_filter(small, 5)
    return small, spacing / um, spacing / um / 2 - 0.5


def global_search(coarse_a, coarse_b, um_a, um_b, threads, turn=6, side=112, keep=8):
    """Every flip and every turn about the long axis, on small copies. The best few starts, best first."""
    length = max(max(coarse_a.shape) * coarse_a.factor * um_a, max(coarse_b.shape) * coarse_b.factor * um_b)
    spacing = max(length / side, um_a * coarse_a.factor, um_b * coarse_b.factor)
    a, step_a, zero_a = shrink(coarse_a, um_a, spacing)
    b, step_b, zero_b = shrink(coarse_b, um_b, spacing)
    wide = int(np.ceil(np.hypot(*a.shape[1:]))) + 2
    box = np.array([a.shape[0], wide, wide])
    full = [fft.next_fast_len(int(p + q), real=True) for p, q in zip(box, b.shape)]
    fb = fft.rfftn(b, s=full)
    norm = float(np.sqrt((a * a).sum() * (b * b).sum())) + 1e-30

    def one(job):
        up, side_, angle = job
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        turned = np.diag([up, 1.0, side_]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        shift = (np.array(a.shape) - 1) / 2 - turned @ ((box - 1) / 2)
        block = ndimage.affine_transform(a, turned, shift, output_shape=tuple(box), order=1)
        cc = fft.irfftn(np.conj(fft.rfftn(block, s=full)) * fb, s=full)
        place = np.array(np.unravel_index(np.argmax(cc), cc.shape))
        score = float(cc[tuple(place)]) / norm
        move = np.where(place >= np.array(b.shape), place - np.array(full), place).astype(float)
        back = np.linalg.inv(turned)
        linear = back * (step_b / step_a)
        offset = step_b * (back @ (-zero_a / step_a - shift) + move) + zero_b
        return score, job, np.hstack([linear, offset[:, None]])

    jobs = list(itertools.product((1.0, -1.0), (1.0, -1.0), range(0, 360, turn)))
    with ThreadPoolExecutor(threads) as pool:
        found = sorted(pool.map(one, jobs), key=lambda f: -f[0])
    kept = []
    for score, job, m in found:
        near = any(job[:2] == other[:2] and min((job[2] - other[2]) % 360, (other[2] - job[2]) % 360) <= 2 * turn
                   for _s, other, _m in kept)
        if not near:
            kept.append((score, job, m))
        if len(kept) == keep:
            break
    return kept


def settle(coarse_a, coarse_b, m, wanted, rounds=5):
    """Pull a rough map into place on the coarse level. Returns the map and the median likeness of its blocks."""
    rng = np.random.default_rng(wanted.seed)
    edge = int(np.clip(min(coarse_a.shape[1:]) // 3 // 2 * 2, 16, 48))
    loose = Settings(cover=0.5, ncc=-1, clear=0, agree=1e9, threads=wanted.threads)
    for turn in range(rounds):
        origins, _ = place_blocks(coarse_a, coarse_a, coarse_b, m, (edge,) * 3, 4, 20, rng, 0.6)
        if len(origins) < 12:
            return m, -1.0
        found = [f for f in measure(coarse_a, coarse_b, m, origins, (edge,) * 3, edge // 3, 1, 1, loose)
                 if f["why"] is None and f["clear"] > 4]
        if len(found) < 12:
            return m, -1.0
        p, q = np.array([f["centre"] for f in found]), np.array([f["there"] for f in found])
        if turn == 0:
            m = m.copy()
            m[:, 3] += np.median(q - apply(m, p), axis=0)
            continue
        try:
            m, _ = fit_robust(p, q, (3.0 if turn < 3 else 1.5) * coarse_b.factor, seed=turn)
        except ValueError:
            return m, -1.0
        if not 0.5 < abs(np.linalg.det(m[:, :3])) ** (1 / 3) / (coarse_b.um / coarse_a.um) ** -1 < 2:
            return m, -1.0
    found = measure(coarse_a, coarse_b, m, origins, (edge,) * 3, 4, 1, 1, loose)
    likes = [f["ncc_start"] for f in found if "ncc_start" in f]
    return m, float(np.median(likes)) if likes else -1.0


# ---------------------------------------------------------------- the whole way

@dataclass
class Result:
    matrix: np.ndarray            # 3x4, (z, y, x), old level-0 index to new level-0 index
    matrix_facts: dict            # held_out, fitted, passed, why_not
    fine: object                  # FineMap, same direction and order
    fine_facts: dict
    blocks: list                  # every full-resolution block: centre, there, slab, held_out, error, fine_error ...
    history: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)

    @property
    def passed(self):
        return self.matrix_facts["passed"] or self.fine_facts["passed"]


def spread_of(errors):
    errors = np.asarray(errors, float)
    if len(errors) == 0:
        return {"blocks": 0, "median": None, "p90": None, "max": None, "over_1": None}
    return {"blocks": len(errors), "median": round(float(np.median(errors)), 4),
            "p90": round(float(np.percentile(errors, 90)), 4), "max": round(float(errors.max()), 4),
            "over_1": int((errors > 1).sum())}


def torn_slice(level, low, high, centres, places=8):
    """The exact place of a jump that the blocks put between two heights, or None if the slices do not show it.

    Where a volume lacks a slice, two neighbouring slices are less alike than all others around; where it has one
    twice, more. Looked at in a few columns inside the scroll. The place has to stand out alone."""
    edge = min(128, min(level.shape[1:]) // 3)
    low, high = max(int(low), 0), min(int(high), level.shape[0])
    near = centres[np.argsort(np.abs(centres[:, 0] - (low + high) / 2))[:places * 4]][::4]
    alike = []
    for _, y, x in near:
        a = level.read((low, int(y) - edge // 2, int(x) - edge // 2),
                       (high, int(y) + edge // 2, int(x) + edge // 2)).astype(np.float32)
        if (a == 0).mean() > 0.05:
            continue
        a = a.reshape(len(a), -1) - a.reshape(len(a), -1).mean(1, keepdims=True)
        a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
        alike.append((a[1:] * a[:-1]).sum(1))
    if len(alike) < 2:
        return None
    alike = np.median(alike, axis=0)
    off = np.zeros_like(alike)
    off[1:-1] = np.abs(alike[1:-1] - (alike[:-2] + alike[2:]) / 2)
    at = int(np.argmax(off))
    clear = float(off[at] / (1.4826 * np.median(off) + 1e-6))
    others = np.delete(off, np.arange(max(at - 2, 0), min(at + 3, len(off))))
    return (low + at + 0.5, round(clear, 1)) if clear > 8 and off[at] > 1.5 * others.max() else None


def verdict(errors, asked, wanted, thin=()):
    """What the held-out blocks say about a map, and the grade it earns, if any.

    `asked`: held-out blocks that are not empty in either volume. If more than one in twenty of them, or most of
    those of one layer (`thin`), are not found again, a part of the scroll went somewhere the map does not know of:
    then the blocks that were found say nothing about the rest, and there is no grade."""
    held = spread_of(errors)
    why, grade = [], None
    if held["blocks"] < wanted.least_held_out or held["blocks"] < 0.95 * asked:
        why.append(f"only {held['blocks']} of {asked} held-out blocks were found again")
    if len(thin):
        why.append(f"hardly any block found again in the layers {list(thin)}")
    if not why:
        grade = next((g for g, (mid, most) in GRADES.items() if held["median"] <= mid and held["p90"] <= most), None)
        if grade is None:
            why.append(f"held-out median {held['median']} and 90th percentile {held['p90']} miss {GRADES['B']}")
    return {"held_out": held | {"asked": asked}, "grade": grade, "passed": grade is not None, "why_not": why}


def find(old, new, um_old=1.0, um_new=1.0, wanted=None, say=print):
    """The map from volume `old` to volume `new` (addresses or lists of levels), checked on layers left out."""
    wanted = wanted or Settings()
    clock = time.time()
    levels_a = open_levels(old) if isinstance(old, str) else old
    levels_b = open_levels(new) if isinstance(new, str) else new
    history = []

    def note(**what):
        what["seconds"] = round(time.time() - clock, 1)
        history.append(what)
        say("  " + ", ".join(f"{k} {v}" for k, v in what.items()))

    coarse_a, coarse_b = load_coarse(levels_a, wanted.coarse_side), load_coarse(levels_b, wanted.coarse_side)
    coarse_a.um, coarse_b.um = um_old, um_new
    note(step="open", old=list(levels_a[0].shape), new=list(levels_b[0].shape),
         coarse=[coarse_a.factor, coarse_b.factor])

    m, like = settle(coarse_a, coarse_b, plain_guess(levels_a[0].shape, levels_b[0].shape, um_old / um_new), wanted)
    note(step="plain guess", likeness=round(like, 3))
    if like < wanted.sure:
        tried = [(like, "plain", m)]
        for _score, job, start in global_search(coarse_a, coarse_b, um_old, um_new, wanted.threads):
            moved, alike = settle(coarse_a, coarse_b, start, wanted)
            tried.append((alike, job, moved))
        tried.sort(key=lambda t: -t[0])
        like, job, m = tried[0]
        note(step="all turns and flips", best=str(job), likeness=round(like, 3), next=round(tried[1][0], 3))
    if like < 0.2:
        raise ValueError(f"no start was found: the best likeness of the coarse blocks is {like:.2f}")

    # The ladder. The last rung is where one voxel of the old volume is about one of the new, or finer.
    last = max(1.0, 2.0 ** round(np.log2(um_new / um_old)))
    rungs = sorted({v.factor for v in levels_a if last <= v.factor < coarse_a.factor}, reverse=True)
    rungs = [f for f in rungs if f in (last, last * 2, last * 8)] or [levels_a[0].factor]
    rng, bend = np.random.default_rng(wanted.seed), None
    for factor in rungs:
        final = factor == rungs[-1]
        level_a = next(v for v in levels_a if v.factor == factor)
        level_b = min(levels_b, key=lambda v: abs(np.log(v.factor * um_new / (factor * um_old))))
        edge = min(wanted.block, max(16, min(level_a.shape) // 3 // 2 * 2))
        size = (edge,) * 3
        origins, slab = place_blocks(level_a, coarse_a, coarse_b, m, size, wanted.per_slab if final else 6,
                                     wanted.slabs, rng, 0.999 if final else 0.98)
        middles = factor * (np.asarray(origins) + (edge - 1) / 2) + (factor - 1) / 2
        found = measure(level_a, level_b, m, origins, size, edge // 4, 3 if final else 1, 2, wanted,
                        None if bend is None else bend(middles))
        good = [f for f in found if f["why"] is None]
        if not final:
            if len(good) < 12:
                note(step=f"level x{factor:g}", blocks=len(found), usable=len(good), skipped=True)
                continue
            p, q = np.array([f["centre"] for f in good]), np.array([f["there"] for f in good])
            m, kept = fit_robust(p, q, 3 * level_b.factor)
            off = q - apply(m, p)
            error = np.linalg.norm(off, axis=1)
            tame = ~lone_wolves(p, off, 3 * level_b.factor)
            bend = Bend(p[tame], off[tame], 0.1, rounds=1) if tame.sum() > 30 else None
            note(step=f"level x{factor:g}", blocks=len(found), usable=len(good), agree=int(kept.sum()),
                 median=round(float(np.median(error)), 2), ncc=round(float(np.median([f["ncc"] for f in good])), 3))

    for f, s in zip(found, slab):
        f["slab"], f["held_out"] = int(s), bool(s % wanted.keep_out == wanted.keep_out // 2)
    held = [f for f in good if f["held_out"]]
    into = [f for f in good if not f["held_out"]]
    if len(into) < 20 or len(held) < 5:
        raise ValueError(f"only {len(good)} of {len(found)} blocks could be matched at full resolution")
    p, q = np.array([f["centre"] for f in into]), np.array([f["there"] for f in into])
    wolves = lone_wolves(p, q - apply(least_absolute(p, q), p))
    m = least_absolute(p[~wolves], q[~wolves])
    axis = (np.array(levels_a[0].shape[1:]) - 1) / 2
    fine, how = fit_fine(p, q, [f["slab"] for f in into], m, axis,
                         lambda low, high: torn_slice(levels_a[0], low, high, p))
    centres, places = np.array([f["centre"] for f in good]), np.array([f["there"] for f in good])
    for f, e, g in zip(good, np.linalg.norm(apply(m, centres) - places, axis=1),
                       np.linalg.norm(fine.there(centres) - places, axis=1)):
        f["error"], f["fine_error"] = float(e), float(g)
    solid = [f for f in found if not (f["why"] or "").startswith("empty")]
    asked = sum(f["held_out"] for f in solid)
    shares = {k: np.mean([f["why"] is None for f in solid if f["slab"] == k]) for k in {f["slab"] for f in solid}}
    thin = sorted(k for k, share in shares.items() if share < 0.5)
    single = verdict([f["error"] for f in held], asked, wanted, thin) | {"fitted": spread_of([f["error"] for f in into])}
    bent = verdict([f["fine_error"] for f in held], asked, wanted, thin) | \
        {"fitted": spread_of([f["fine_error"] for f in into])} | how
    note(step="full resolution", blocks=len(found), usable=len(good), odd=int(wolves.sum()), held_out=len(held),
         matrix=[single["held_out"]["median"], single["held_out"]["p90"]],
         fine=[bent["held_out"]["median"], bent["held_out"]["p90"]], terms=how["terms"],
         ncc=round(float(np.median([f["ncc"] for f in good])), 3))
    return Result(m, single, fine, bent, found, history, asdict(wanted))
