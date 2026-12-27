"""Try a map on surfaces the project has published for the old volume: does the carried surface lie on the same
papyrus in the new volume?

Around many places of a surface, the CT is read along the surface normal, 16 voxels to either side: once in the old
volume, where the surface was made, and in the new volume with the old coordinates, through the matrix and through the
fine map. If the map is right, the surface sees the same pattern of papyrus and gaps again. This test knows nothing of
the blocks the maps were fitted to. Only averages are written down, no images of the surface."""

from __future__ import annotations

import io
import json
import os

import numpy as np
from scipy import ndimage

from . import catalogue
from .stores import Folder, Web, open_levels  # noqa: F401  Folder: for tests
from .surfaces import load_map

REACH, PATCH, FEW = 16, 7, 20


def published_surfaces(sample, volume_id):
    """(id, address) of the tifxyz surfaces that the catalogue lists in the frame of a volume."""
    found = []
    for name, segment in catalogue.by_id(sample.get("segments")):
        for d in segment.get("data") or []:
            if d.get("type") == "tifxyz-transformed" and (d.get("parameters") or {}).get("target_volume") == volume_id:
                found.append((name, catalogue.address(d)))
    return sorted(found)


def fetch(address):
    """The grid of a published surface, (rows, columns, 3) in x, y, z, with nan where it is empty."""
    import tifffile

    files = Web(address)
    grid = np.stack([tifffile.imread(io.BytesIO(files.get(f"{n}.tif"))) for n in "xyz"], -1).astype(np.float64)
    grid[(grid == -1).all(-1) | (grid[..., 2] <= 0)] = np.nan
    return grid


def places_on(grid, count, rng, step=1.0):
    """Small square patches of a surface, and the positions along its normal, `step` voxels from one to the next:
    (patches, points, steps, 3)."""
    half = PATCH // 2 + 1
    solid = np.isfinite(grid).all(-1)
    whole = ndimage.minimum_filter(solid, 2 * half + 1, mode="constant", cval=False)
    rows, columns = np.nonzero(whole)
    pick = rng.permutation(len(rows))[:count]
    steps = step * np.arange(-REACH, REACH + 1)[:, None]
    out = []
    for i, j in zip(rows[pick], columns[pick]):
        p = grid[i - half:i + half + 1, j - half:j + half + 1]
        across, down = (p[1:-1, 2:] - p[1:-1, :-2]), (p[2:, 1:-1] - p[:-2, 1:-1])
        n = np.cross(across, down)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        out.append(p[1:-1, 1:-1].reshape(-1, 1, 3) + steps[None] * n.reshape(-1, 1, 3))
    return np.array(out)


def look(level, places):
    """CT at places (points, steps, 3) in x, y, z; None if some lie outside the scroll."""
    zyx = (places[..., ::-1] - (level.factor - 1) / 2) / level.factor
    low = np.floor(zyx.reshape(-1, 3).min(0)).astype(int) - 1
    high = np.ceil(zyx.reshape(-1, 3).max(0)).astype(int) + 2
    if np.prod(high - low) > 4e7:
        return None
    patch = level.read(low, high).astype(np.float32)
    seen = ndimage.map_coordinates(patch, np.moveaxis(zyx - low, -1, 0), order=1)
    return None if (seen < 1).mean() > 0.02 else seen


def alike(a, b, lag=0):
    a, b = a[:, 8:-8], b[:, 8 + lag:b.shape[1] - 8 + lag]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def off_sheet(a, b):
    """How far along the normal pattern a is found in b, in voxels."""
    score = np.array([alike(a, b, lag) for lag in range(-8, 9)])
    k = int(np.argmax(score))
    if 0 < k < 16:
        bend = score[k - 1] - 2 * score[k] + score[k + 1]
        return k - 8 + (0.5 * (score[k - 1] - score[k + 1]) / bend if bend < 0 else 0)
    return k - 8


def trial(folder, meta, surfaces=4, count=60, seed=0):
    """Test the maps of a result folder on published surfaces. Returns the numbers, or None if there are none."""
    from concurrent.futures import ThreadPoolExecutor

    with open(os.path.join(folder, "report.json")) as f:
        facts = json.load(f)
    pair, rng = facts["pair"], np.random.default_rng(seed)
    listed = published_surfaces(meta["samples"][pair["scroll"]], pair["old"])
    if not listed:
        return None
    chosen = [listed[k] for k in np.unique(np.linspace(0, len(listed) - 1, surfaces).round().astype(int))]
    fine = load_map(os.path.join(folder, "fine_map.json"))
    matrix = np.array(facts["matrix"]["xyz_old_to_new"])
    ratio = pair["um_old"] / pair["um_new"]
    ways = {"no map": lambda p: p * ratio, "matrix": lambda p: p @ matrix[:, :3].T + matrix[:, 3], "fine map": fine}
    # Steps of one voxel of the coarser volume; a finer old volume is read at the level of that size.
    step = max(1.0, 1 / ratio)
    old = min(open_levels(pair["old_url"]), key=lambda v: abs(np.log(v.factor / step)))
    new = open_levels(pair["new_url"])[0]
    patches = np.concatenate([places_on(fetch(address), count, rng, step) for _, address in chosen])

    def one(p):
        first = look(old, p)
        seen = {name: look(new, way(p)) for name, way in ways.items()} if first is not None else {}
        if first is None or seen["matrix"] is None or seen["fine map"] is None:
            return None
        # Without a map a place can fall outside the scroll: then there is nothing to compare there.
        return {name: None if v is None else (alike(first, v), off_sheet(first, v)) for name, v in seen.items()}

    with ThreadPoolExecutor(4) as pool:
        found = [r for r in pool.map(one, patches) if r is not None]
    if len(found) < FEW:
        return None
    out = {"surfaces": [name for name, _ in chosen], "patches": len(found)}
    for name in ways:
        inside = [r[name] for r in found if r[name] is not None]
        out[name] = None
        if len(inside) >= FEW:
            same, off = np.array(inside).T
            out[name] = {"patches": len(inside), "alike_median": round(float(np.median(same)), 3),
                         "alike_over_0.8": round(float((same > 0.8).mean()), 3),
                         "off_the_sheet_median": round(float(np.median(np.abs(off))), 3),
                         "off_the_sheet_p90": round(float(np.percentile(np.abs(off), 90)), 3)}
    return out


def run(root, folders, source=None):
    meta, rows = catalogue.load(source), []
    for folder in folders:
        got = trial(folder, meta)
        if got is None:
            continue
        with open(os.path.join(folder, "surface_trial.json"), "w") as f:
            json.dump(got, f, indent=1)
        rows.append((folder, got))
        print(folder, json.dumps(got), flush=True)
    text = ["# The maps tried on published surfaces", "", "CT read along the normal of a published surface, 8 voxels to "
            "either side, in the old volume and again in the new one. Alike: correlation of the two readings, median over "
            "small patches. Off the sheet: how far along the normal the old reading is found again, in voxels. An empty "
            "cell: the old coordinates point outside the scroll there.", "",
            "|Scroll|Old volume|New volume|Patches|Alike: no map|matrix|fine map|Off the sheet: matrix|fine map|",
            "|---|---|---|---|---|---|---|---|---|"]

    def cell(way, key):
        return f"{way[key]:.2f}" if way else ""

    for folder, q in rows:
        scroll, volumes = os.path.normpath(folder).split(os.sep)[-2:]
        text.append(f"|{scroll}|{volumes.replace('-', '|')}|{q['patches']}|"
                    + "|".join(cell(q[k], "alike_median") for k in ("no map", "matrix", "fine map")) + "|"
                    + "|".join(cell(q[k], "off_the_sheet_median") for k in ("matrix", "fine map")) + "|")
    with open(os.path.join(root, "SURFACES.md"), "w") as f:
        f.write("\n".join(text) + "\n")
    return rows
