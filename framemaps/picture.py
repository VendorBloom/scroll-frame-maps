"""The proof picture: a published surface of a scroll as a line in one slice of the old volume, in the new volume at
the same coordinates, and carried to the new volume through the map. Plain CT only. Below it, the error of every
scroll without and with its map. And the picture of the helix."""

from __future__ import annotations

import csv
import json
import os

import numpy as np
from scipy import ndimage

from . import catalogue
from .bend import FineMap
from .report import reports_in, same_size
from .stores import open_levels
from .surfaces import load_map
from .trial import fetch, published_surfaces


INK, SOFT, RED, BLUE, GREEN = "#1c1c1a", "#6d6c66", "#d1495b", "#2f6fb0", "#2a8c62"
STYLE = {"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT,
         "ytick.color": INK}


def sample(level, places):
    """Voxel values of a level-0 array at any places (..., 3) in z, y, x order."""
    low = np.floor(places.reshape(-1, 3).min(0)).astype(int) - 2
    high = np.ceil(places.reshape(-1, 3).max(0)).astype(int) + 3
    patch = level.read(low, high).astype(np.float32)
    return ndimage.map_coordinates(patch, np.moveaxis(places - low, -1, 0), order=1)


def cut_line(grid, height):
    """Where a surface grid (rows, columns, 3; x, y, z) meets the slice at a height: pieces of line, (points, 2)."""
    z = grid[..., 2]
    if np.nanmedian(np.abs(np.diff(z, axis=0))) < np.nanmedian(np.abs(np.diff(z, axis=1))):
        grid = grid.transpose(1, 0, 2)  # the rows of some surfaces run up the scroll, those of others around it
    z = grid[..., 2] - height
    with np.errstate(invalid="ignore"):
        rows, columns = np.nonzero(z[:-1] * z[1:] < 0)
    a, b = grid[rows, columns], grid[rows + 1, columns]
    points = (a + ((height - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None] * (b - a))[:, :2]
    pieces, by_column = [], {c: points[columns == c] for c in np.unique(columns)}
    for c, here in by_column.items():
        there = by_column.get(c + 1)
        for p in here if there is not None else ():  # join each crossing with the nearest one in the next column
            d = np.linalg.norm(there - p, axis=1)
            if d.min() < 60:
                pieces.append(np.array([p, there[np.argmin(d)]]))
    return pieces


def windows(folder, pair, meta, size=240, seed=0):
    """A slice of the old volume with a published surface, and the same in the new volume without and with the map.
    The place: among those that the map moves far, one where the surface follows bright papyrus next to dark gaps."""
    listed = published_surfaces(meta["samples"][pair["scroll"]], pair["old"])
    carry = load_map(os.path.join(folder, "fine_map.json"))
    old, new = open_levels(pair["old_url"])[0], open_levels(pair["new_url"])[0]
    ratio, found = pair["um_old"] / pair["um_new"], []

    def window(level, at):
        low = np.round(at[::-1] - [0, size / 2, size / 2]).astype(int)
        return level.read(low, low + [1, size, size])[0], low

    def lines(grid, low):
        near = np.abs(grid - [*(low[:0:-1] + size / 2), low[0]]).max(-1) < size
        rows, columns = np.nonzero(near)
        grid = grid[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
        shifted = [q - low[:0:-1] for q in cut_line(grid, low[0] + 1e-3)]
        return [q for q in shifted if (q > -40).all() and (q < size + 40).all()]

    for name, address in listed[:: max(1, len(listed) // 6)]:
        surface = fetch(address)
        solid = ndimage.minimum_filter(np.isfinite(surface).all(-1), 9, mode="constant", cval=False)
        rows, columns = np.nonzero(solid)
        if len(rows) == 0:
            continue
        pick = np.random.default_rng(seed).permutation(len(rows))[:300]
        p = surface[rows[pick], columns[pick]]
        moved = np.linalg.norm(carry(p) - p * ratio, axis=1)
        for k in np.argsort(-moved)[:60:6]:
            image, low = window(old, p[k])
            along = np.concatenate([np.linspace(*q, 8) for q in lines(surface, low)] or [np.zeros((1, 2))])
            on = ndimage.map_coordinates(image.astype(np.float32), along.T[::-1], order=1, mode="constant")
            if (image > 0).mean() > 0.97 and len(along) > 60:
                # how much of the line lies on papyrus, and how clear the picture is
                score = (on > np.percentile(image, 55)).mean() * image.std() / image.mean()
                found.append((float(score), float(moved[k]), name, surface, p[k]))
    _, moved, name, surface, centre = max(found, key=lambda f: f[0])
    there = carry(centre)

    whole = np.isfinite(surface).all(-1)
    carried = np.full(surface.shape, np.nan)
    carried[whole] = carry(surface[whole])
    out = {"scroll": pair["scroll"], "um": pair["um_old"], "moved": moved, "surface": name}
    for key, level, at, g in (("old", old, centre, surface), ("same", new, centre * ratio, surface * ratio),
                              ("mapped", new, there, carried)):
        image, low = window(level, at)
        out[key], out[key + "_lines"] = image, lines(g, low)
    return out


def draw(cuts, reports, target):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)
    rows = len(cuts)
    tall = 0.30 * len(reports) + 1.5
    fig = plt.figure(figsize=(12, 4.35 * rows + tall), dpi=125, facecolor="white")
    shares = fig.add_gridspec(2, 1, height_ratios=[4.35 * rows, tall], hspace=0.05, left=0.02, right=0.98,
                              top=1 - 0.05 / rows, bottom=0.55 / (4.35 * rows + tall))
    top = shares[0].subgridspec(rows, 3, wspace=0.03, hspace=0.16)
    for r, cut in enumerate(cuts):
        words = [f"{cut['scroll']}, old volume, published surface", f"new volume, same coordinates: {cut['moved']:.0f} voxels off",
                 "new volume, carried through the map"]
        for c, (key, tint) in enumerate((("old", "#58a6ff"), ("same", "#ff6b6b"), ("mapped", "#4ddb9a"))):
            ax = fig.add_subplot(top[r, c])
            image = cut[key]
            a, b = np.percentile(image[image > 0], [1, 99.5])
            ax.imshow(image, cmap="gray", vmin=a, vmax=b, interpolation="nearest")
            for q in cut[key + "_lines"]:
                ax.plot(q[:, 0], q[:, 1], color=tint, lw=2.0, solid_capstyle="round")
            ax.set_xlim(-0.5, image.shape[1] - 0.5), ax.set_ylim(image.shape[0] - 0.5, -0.5)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(words[c], fontsize=10, loc="left", color=INK)
            if c == 0:
                bar = 500 / cut["um"]
                ax.plot([10, 10 + bar], [image.shape[0] - 11] * 2, color="white", lw=3)
                ax.text(10, image.shape[0] - 16, "0.5 mm", color="white", fontsize=9, va="bottom")
    ax = fig.add_subplot(shares[1])
    reports = sorted(reports, key=lambda q: q["without_map"]["median"])
    for y, q in enumerate(reports):
        a, b = max(q["without_map"]["median"], 0.02), max(q["fine_map"]["held_out"]["median"], 0.02)
        ax.plot([b, a], [y, y], color="#d9d7d0", lw=2, zorder=1)
        ax.scatter([a], [y], color=RED, s=34, zorder=3, label="without a map" if y == 0 else None)
        ax.scatter([max(q["matrix"]["held_out"]["median"], 0.02)], [y], facecolor="white", edgecolor=GREEN, s=30, zorder=3,
                   label="one matrix (catalogue form)" if y == 0 else None)
        ax.scatter([b], [y], color=GREEN, s=34, zorder=4, label="fine map" if y == 0 else None)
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


def make(root, shown, target, source=None):
    """The picture for all reports under `root`; `shown` names the scrolls whose windows are drawn."""
    meta = catalogue.load(source)
    found = [(folder, q) for folder, q in reports_in(root) if q["passed"] and same_size(q["pair"])]
    cuts = [windows(folder, q["pair"], meta) for folder, q in found if q["pair"]["scroll"] in shown]
    cuts.sort(key=lambda c: shown.index(c["scroll"]))
    draw(cuts, [q for _, q in found], target)


def helix(root, target, columns=5, bare=5):
    """One small panel for each old volume: how much too high or too low its places are, along one turn of the scan.
    Volumes with a strong helix first, then `bare` of the others for comparison. Every dot is one block."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .bend import hats

    panels = []
    for folder, q in reports_in(root):
        path = os.path.join(folder, "fine_map.json")
        if not q["fine_map"]["helix"] or not same_size(q["pair"]) or not os.path.exists(path):
            continue
        with open(path) as f:
            fine = FineMap.read(json.load(f))
        with open(os.path.join(folder, "blocks.csv")) as f:
            rows = [r for r in csv.DictReader(f) if r["new_z"] and not r["refused"]]
        old = np.array([[float(r[k]) for k in ("old_z", "old_y", "old_x")] for r in rows])
        term = next(t for t in fine.bend.terms if t.kind == "helix")
        table = fine.bend.fitted()[fine.bend.terms.index(term)][0]
        # What is left once the matrix and the smooth part of the fine map are taken out: the helix and the noise.
        height = np.array([float(r["new_z"]) for r in rows]) - fine.there(old)[:, 0] + term.height(old) @ table
        line = table[:term.nodes] + hats(np.linspace(0, 1, term.nodes), term.coarse) @ \
            table[term.nodes + 2:].reshape(term.coarse, -1).mean(1)
        middle = (old[:, 0] > term.low) & (old[:, 0] < term.high)
        size = max(q["fine_map"]["helix"]["height_error"])
        panels.append((size, q["pair"], term.phase(old)[middle], (height - np.median(height))[middle], line - line.mean()))
    strong = sorted((p for p in panels if p[0] >= 0.5), key=lambda p: (p[1]["um_old"], p[1]["scroll"]))
    weak = sorted((p for p in panels if p[0] < 0.5), key=lambda p: p[1]["scroll"])[:bare]
    shown = strong + weak
    rows = -(-len(strong) // columns) + -(-len(weak) // columns)
    plt.rcParams.update(STYLE)
    fig, grid = plt.subplots(rows, columns, figsize=(12, 1.95 * rows + 0.9), dpi=125, sharex=True, sharey=True,
                             squeeze=False, facecolor="white")
    places = [a for a in grid.flat]
    first_weak = -(-len(strong) // columns) * columns
    for n, (size, pair, phase, height, line) in enumerate(shown):
        ax = places[n if n < len(strong) else first_weak + n - len(strong)]
        ax.scatter(phase, height, s=2, color=BLUE, alpha=0.35, linewidths=0, rasterized=True)
        if size >= 0.5:
            ax.plot(np.linspace(0, 1, len(line)), line, color=RED, lw=1.4)
        ax.set_title(f"{pair['scroll']}  {pair['um_old']} \u00b5m", fontsize=9.5, loc="left", color=INK)
        ax.used = True
    for ax in places:
        ax.set_ylim(-2.6, 2.6), ax.set_xlim(0, 1), ax.set_yticks([-2, 0, 2]), ax.set_xticks([0, 0.5, 1], ["0", "\u00bd", "1"])
        ax.grid(axis="y", color="#ecebe6", lw=0.8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        if not getattr(ax, "used", False):
            ax.set_visible(False)
    fig.supxlabel("place on the screw line of the scan, in turns, counted from the jump", fontsize=10, y=0.012)
    fig.supylabel("height error of the old volume, voxels", fontsize=10, x=0.012)
    fig.subplots_adjust(left=0.065, right=0.99, top=1 - 0.32 / (1.95 * rows + 0.9), bottom=0.62 / (1.95 * rows + 0.9),
                        hspace=0.34, wspace=0.08)
    fig.savefig(target)
    plt.close(fig)
