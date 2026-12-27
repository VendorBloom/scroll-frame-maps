"""The proof picture: the same small window of a scroll in the old volume, in the new volume at the same
coordinates, and in the new volume through the map, with the published surface prediction of the old frame drawn
over all three. Plain CT only. Below it, the error of every scroll without and with its map."""

from __future__ import annotations

import csv
import json
import os

import numpy as np
from scipy import ndimage

from . import catalogue
from .bend import FineMap
from .report import reports_in
from .stores import open_levels


def sample(level, places):
    """Voxel values of a level-0 array at any places (..., 3) in z, y, x order."""
    low = np.floor(places.reshape(-1, 3).min(0)).astype(int) - 2
    high = np.ceil(places.reshape(-1, 3).max(0)).astype(int) + 3
    patch = level.read(low, high).astype(np.float32)
    return ndimage.map_coordinates(patch, np.moveaxis(places - low, -1, 0), order=1)


def grid(centre, size, plane):
    """Level-0 places of a flat square window around a centre: plane "xy" (one slice) or "xz" (upright cut)."""
    a = np.arange(size) - (size - 1) / 2
    u, v = np.meshgrid(a, a, indexing="ij")
    zero = np.zeros_like(u)
    return np.asarray(centre, float) + np.stack([zero, u, v] if plane == "xy" else [u, zero, v], -1)


def far_block(folder):
    """A held-out block that moved a lot and matched well: a place the map was not fitted to."""
    with open(os.path.join(folder, "blocks.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["held_out"] == "1" and not r["refused"]]
    old = np.array([[float(r[k]) for k in ("old_z", "old_y", "old_x")] for r in rows])
    new = np.array([[float(r[k]) for k in ("new_z", "new_y", "new_x")] for r in rows])
    apart, alike = np.linalg.norm(new - old, axis=1), np.array([float(r["ncc"]) for r in rows])
    far = apart >= np.percentile(apart, 70)
    return old[np.argmax(np.where(far, alike, -1))]


def windows(folder, pair, meta, size=300, plane="xy", centre=None):
    """The three cuts and the published surface prediction of the old frame, for the scroll of a result folder."""
    centre = far_block(folder) if centre is None else np.asarray(centre, float)
    places = grid(centre, size, plane)
    with open(os.path.join(folder, "fine_map.json")) as f:
        fine = FineMap.read(json.load(f))

    def there(p):
        return fine.there(np.reshape(p, (-1, 3))).reshape(np.shape(p))

    old, new = open_levels(pair["old_url"])[0], open_levels(pair["new_url"])[0]
    out = {"scroll": pair["scroll"], "centre": centre, "plane": plane, "um": pair["um_old"],
           "old": sample(old, places), "same": sample(new, places * pair["um_old"] / pair["um_new"]),
           "mapped": sample(new, there(places)), "moved": float(np.linalg.norm(there(centre) - centre))}
    volume = dict(catalogue.by_id(meta["samples"][pair["scroll"]]["volumes"]))[pair["old"]]
    found = [catalogue.address(d) for d in volume["data"] if d["type"] == "surface-prediction-zarr"]
    if found:
        surface = open_levels(found[0])[0]
        factor = round(old.shape[0] / surface.shape[0])
        out["surface"] = sample(surface, (places - (factor - 1) / 2) / factor)
    return out


def draw(cuts, reports, target):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, red, blue, green = "#1c1c1a", "#6d6c66", "#d1495b", "#2f6fb0", "#2a8c62"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": soft, "ytick.color": ink})
    rows = len(cuts)
    tall = 0.30 * len(reports) + 1.5
    fig = plt.figure(figsize=(12, 4.35 * rows + tall), dpi=125, facecolor="white")
    shares = fig.add_gridspec(2, 1, height_ratios=[4.35 * rows, tall], hspace=0.09, left=0.02, right=0.98,
                              top=1 - 0.05 / rows, bottom=0.55 / (4.35 * rows + tall))
    top = shares[0].subgridspec(rows, 3, wspace=0.03, hspace=0.16)
    for r, cut in enumerate(cuts):
        low, high = np.percentile(cut["old"][cut["old"] > 0], [1, 99.5])
        words = ["old volume and its published surface prediction", "new volume, same coordinates",
                 "new volume through the map"]
        for c, key in enumerate(("old", "same", "mapped")):
            ax = fig.add_subplot(top[r, c])
            image = cut[key]
            a, b = (low, high) if key == "old" else np.percentile(cut["mapped"][cut["mapped"] > 0], [1, 99.5])
            ax.imshow(image, cmap="gray", vmin=a, vmax=b, interpolation="nearest")
            if "surface" in cut and np.ptp(cut["surface"]) > 0:
                level = (float(cut["surface"].max()) + float(cut["surface"].min())) / 2
                ax.contour(ndimage.gaussian_filter(cut["surface"], 0.7), levels=[level],
                           colors=[blue if key == "old" else red if key == "same" else green], linewidths=0.9)
            ax.set_xlim(-0.5, image.shape[1] - 0.5), ax.set_ylim(image.shape[0] - 0.5, -0.5)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            head = f"{cut['scroll']}: " if c == 0 else ""
            ax.set_title(head + words[c] + (f" ({cut['moved']:.0f} voxels away)" if key == "same" else ""),
                         fontsize=10, loc="left", color=ink)
            if c == 0:
                bar = 1000 / cut["um"]
                ax.plot([12, 12 + bar], [image.shape[0] - 14] * 2, color="white", lw=3)
                ax.text(12, image.shape[0] - 20, "1 mm", color="white", fontsize=9, va="bottom")
    ax = fig.add_subplot(shares[1])
    reports = sorted(reports, key=lambda q: q["without_map"]["median"])
    for y, q in enumerate(reports):
        a, b = max(q["without_map"]["median"], 0.02), max(q["fine_map"]["held_out"]["median"], 0.02)
        ax.plot([b, a], [y, y], color="#d9d7d0", lw=2, zorder=1)
        ax.scatter([a], [y], color=red, s=34, zorder=3, label="without a map" if y == 0 else None)
        ax.scatter([max(q["matrix"]["held_out"]["median"], 0.02)], [y], facecolor="white", edgecolor=green, s=30, zorder=3,
                   label="one matrix (catalogue form)" if y == 0 else None)
        ax.scatter([b], [y], color=green, s=34, zorder=4, label="fine map" if y == 0 else None)
    ax.set_yticks(range(len(reports)), [q["pair"]["scroll"] for q in reports])
    ax.set_xscale("log")
    ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10, 30, 100], ["0.03", "0.1", "0.3", "1", "3", "10", "30", "100"])
    ax.set_ylim(-0.7, len(reports) - 0.3)
    ax.grid(axis="x", color="#ecebe6", lw=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("distance between a place and its true position in the new volume, voxels "
                  "(median over blocks kept out of the fit)")
    ax.legend(loc="lower right", frameon=False, ncols=3, bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    place = ax.get_position()
    ax.set_position([0.09, place.y0, 0.89, place.height * 0.93])
    fig.savefig(target)
    plt.close(fig)


def make(root, shown, target, source=None, plane="xy"):
    """The picture for all reports under `root`; `shown` names the scrolls whose windows are drawn."""
    meta = catalogue.load(source)
    found = [(folder, q) for folder, q in reports_in(root) if q["passed"]]
    cuts = [windows(folder, q["pair"], meta, plane=plane) for folder, q in found if q["pair"]["scroll"] in shown]
    cuts.sort(key=lambda c: shown.index(c["scroll"]))
    draw(cuts, [q for _, q in found], target)
