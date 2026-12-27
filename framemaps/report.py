"""Write down what a run found: the maps, every measured block, and a readable summary."""

from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np

from . import __version__
from .catalogue import entries, transform_file
from .register import apply, inverse, plain_guess, spread_of, swap_axes


def distances(m, blocks):
    return np.linalg.norm(apply(m, [f["centre"] for f in blocks]) - [f["there"] for f in blocks], axis=1)


def outer(blocks, key):
    """The errors of the outermost fifth of the blocks of each layer: the windings where maps go wrong first."""
    out = []
    for s in {f["slab"] for f in blocks}:
        mine = [f for f in blocks if f["slab"] == s]
        yx = np.array([f["centre"][1:] for f in mine])
        far = np.linalg.norm(yx - yx.mean(0), axis=1)
        out += [f[key] for f, d in zip(mine, far) if d >= np.percentile(far, 80)]
    return spread_of(out)


def describe(result, pair, published=None):
    """The numbers of a run as a dict that can be written to a file."""
    m = result.matrix
    good = [f for f in result.blocks if f["why"] is None]
    held = [f for f in good if f["held_out"]]
    ratio = pair["um_old"] / pair["um_new"]
    same = np.hstack([np.eye(3) * ratio, np.zeros((3, 1))])
    stretched = plain_guess(pair["old_shape"], pair["new_shape"], ratio)
    linear = m[:, :3] / ratio
    size = np.sqrt((linear**2).sum(0))
    turn = np.degrees(np.arccos(np.clip(np.abs(np.diag(linear / size)), -1, 1)))
    here = np.array([f["centre"] for f in good])
    out = {
        "pair": pair, "version": __version__, "passed": result.passed,
        "without_map": spread_of(distances(same, held)),
        "slices_only_stretched": spread_of(distances(stretched, held)),
        "matrix": result.matrix_facts | {"outer_windings": outer(held, "error"),
                                         "xyz_old_to_new": swap_axes(m).tolist()},
        "fine_map": result.fine_facts | {"outer_windings": outer(held, "fine_error")},
        "scale_xyz": [round(float(v), 6) for v in size[::-1]],
        "largest_tilt_degrees": round(float(turn.max()), 4),
        "mirrored": bool(np.linalg.det(linear) < 0),
        "likeness": round(float(np.median([f["ncc"] for f in good])), 3),
        "expected_block_error": round(float(np.median([f["sigma"] for f in good])), 4),
        "refused_blocks": {w: sum(f["why"] == w for f in result.blocks)
                           for w in sorted({f["why"] for f in result.blocks if f["why"]})},
        "unsure_blocks": sum(bool(f.get("unsure")) for f in good),
        "history": result.history, "settings": result.settings,
    }
    # The highest third of the old volume is reserved in the 3D ink prize; here is the same region in the new one.
    first = pair["old_shape"][0] * 2 / 3
    rim = np.array([[first, y, x] for y in np.linspace(here[:, 1].min(), here[:, 1].max(), 5)
                    for x in np.linspace(here[:, 2].min(), here[:, 2].max(), 5)])
    z = result.fine.there(rim)[:, 0]
    out["reserved_third"] = {"old_z_from": round(first, 1), "new_z_from_lowest": round(float(z.min()), 1),
                             "new_z_from_highest": round(float(z.max()), 1)}
    if published is not None:
        theirs = swap_axes(published)
        out["published_map"] = {
            "apart": spread_of(np.linalg.norm(apply(m, here) - apply(theirs, here), axis=1)),
            "their_error_on_held_out": spread_of(distances(theirs, held))}
    layers = []
    for s in sorted({f["slab"] for f in good}):
        mine = [f for f in good if f["slab"] == s]
        off = np.array([f["there"] for f in mine]) - apply(m, [f["centre"] for f in mine])
        layers.append({"layer": s, "held_out": mine[0]["held_out"], "blocks": len(mine),
                       "old_z": round(float(np.mean([f["centre"][0] for f in mine]))),
                       "off_xyz": [round(float(v), 3) for v in np.median(off, 0)[::-1]],
                       "matrix_error": round(float(np.median([f["error"] for f in mine])), 3),
                       "fine_error": round(float(np.median([f["fine_error"] for f in mine])), 3)})
    out["layers"] = layers
    return out


def summary(facts):
    """The same in a few lines of markdown."""
    p = facts["pair"]
    lines = [f"### {p['scroll']} {p['old']} to {p['new']}"]
    for key, name in (("matrix", "one matrix"), ("fine_map", "fine map")):
        q, h = facts[key], facts[key]["held_out"]
        lines.append(f"- {name}: **{'grade ' + q['grade'] if q['grade'] else 'NO GRADE'}**, {h['blocks']} of {h['asked']} held-out "
                     f"blocks: median **{h['median']}**, p90 **{h['p90']}**, max {h['max']}, over 1 voxel {h['over_1']}; "
                     f"outer windings {q['outer_windings']['median']} / {q['outer_windings']['p90']}; "
                     f"fitted blocks {q['fitted']['median']} / {q['fitted']['p90']}"
                     + "".join(f"; {w}" for w in q["why_not"]))
    f = facts["fine_map"]
    lines += [f"- fine map: terms {f['terms']}, stiffness {f['stiffness']:.3g}, helix {f['helix']}, steps {f['steps']}, "
              f"left-out layers {f['left_out_layers_mean']}, odd blocks {f['odd_blocks']}",
              f"- same blocks without a map: median {facts['without_map']['median']}, max {facts['without_map']['max']}; "
              f"slices only stretched: median {facts['slices_only_stretched']['median']}, "
              f"max {facts['slices_only_stretched']['max']}",
              f"- scale x y z {facts['scale_xyz']}, largest tilt {facts['largest_tilt_degrees']} degrees, mirrored "
              f"{facts['mirrored']}, likeness {facts['likeness']}, unsure {facts['unsure_blocks']}, "
              f"refused {facts['refused_blocks']}"]
    if "published_map" in facts:
        q = facts["published_map"]
        lines.append(f"- against the published map: apart median **{q['apart']['median']}**, p90 {q['apart']['p90']}, "
                     f"max **{q['apart']['max']}** voxels; their error on our held-out blocks: median "
                     f"{q['their_error_on_held_out']['median']}, p90 {q['their_error_on_held_out']['p90']}")
    q = facts["reserved_third"]
    lines.append(f"- reserved highest third: old z from {q['old_z_from']}, new z from {q['new_z_from_lowest']} "
                 f"to {q['new_z_from_highest']}")
    return "\n".join(lines) + "\n\n"


def write(result, pair, folder, published=None):
    """report.json, summary.md and blocks.csv always; a map only when it earns a grade."""
    os.makedirs(folder, exist_ok=True)
    facts = describe(result, pair, published)
    with open(os.path.join(folder, "report.json"), "w") as f:
        json.dump(facts, f, indent=1)
    with open(os.path.join(folder, "summary.md"), "w") as f:
        f.write(summary(facts))
    with open(os.path.join(folder, "blocks.csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow("layer held_out refused unsure old_x old_y old_z new_x new_y new_z matrix_error fine_error "
                     "ncc sigma peak".split())
        for b in result.blocks:
            there = b.get("there")
            out.writerow([b["slab"], int(b["held_out"]), b["why"] or "", int(bool(b.get("unsure"))),
                          *[round(float(v), 2) for v in b["centre"][::-1]],
                          *([round(float(v), 3) for v in there[::-1]] if there is not None else ["", "", ""]),
                          *[round(float(b[k]), 4) if k in b else ""
                            for k in ("error", "fine_error", "ncc", "sigma", "clear")]])
    old, new, m = pair["old"], pair["new"], result.matrix
    if result.fine_facts["passed"]:
        with open(os.path.join(folder, "fine_map.json"), "w") as f:
            json.dump(result.fine.record(old, new), f)
    if result.matrix_facts["passed"]:
        with open(os.path.join(folder, "volume_transforms.json"), "w") as f:
            json.dump(entries(old, new, m), f, indent=2, ensure_ascii=False)
        into = [b for b in result.blocks if b["why"] is None and not b["held_out"]]
        some = into[::max(1, len(into) // 40)]
        fit = {"method": "landmark-fit", "model": "affine12", "parameters": 12, "selection": "forced",
               "landmark_pairs": len(into)}
        here, there = [b["centre"] for b in some], [b["there"] for b in some]
        for name, target, map_, a, b in ((f"{old}-to-{new}.json", pair["new_name"], m, here, there),
                                         (f"{new}-to-{old}.json", pair["old_name"], inverse(m), there, here)):
            with open(os.path.join(folder, name), "w") as f:
                json.dump(transform_file(target, map_, a, b, fit), f, indent=1)
    return facts


def whole(folder):
    """True if nearly every block that is not empty was found again, in every layer: the rule of the package, asked
    once more of the list of blocks itself, so that no map goes out that knows only a part of its scroll."""
    layers = {}
    with open(os.path.join(folder, "blocks.csv")) as f:
        for row in csv.DictReader(f):
            if not row["refused"].startswith("empty"):
                layers.setdefault(row["layer"], []).append(not row["refused"])
    every = [found for layer in layers.values() for found in layer]
    return sum(every) >= 0.95 * len(every) and all(sum(layer) >= 0.5 * len(layer) for layer in layers.values())


def same_size(pair):
    """True for two volumes with the same voxel size: only there do old coordinates mean something in the new volume."""
    return abs(pair["um_old"] / pair["um_new"] - 1) < 0.01


def reports_in(root):
    found = []
    for path in sorted(glob.glob(os.path.join(root, "**", "report.json"), recursive=True)):
        with open(path) as f:
            found.append((os.path.dirname(path), json.load(f)))
    return found


def table(root, finer=False):
    """The result table from every report under a folder: pairs of volumes with the same voxel size, or with `finer`
    those whose old volume has smaller voxels."""
    def cell(q):
        h = q["held_out"]
        return f"{h['median']:.2f}&nbsp;/&nbsp;{h['p90']:.2f} **{q['grade'] or 'left out'}**"

    def found(f):
        out, lost = [], []
        if f["helix"] and max(f["helix"]["height_error"]) >= 0.5:
            low, high = f["helix"]["height_error"]
            out.append(f"screw, {low:+.1f} to {high:+.1f}")
        for step in f["steps"]:
            if step["seen_in_the_slices"] and abs(step["jump_xyz"][2] - 1) < 0.2:
                lost.append(str(int(step["old_z"])))
            else:
                out.append(f"jump of {step['jump_xyz'][2]:+.1f} at {step['old_z']:.0f}")
        if lost:
            out.append(f"slice{'s' * (len(lost) > 1)} lost after {', '.join(lost)}")
        return ", ".join(out)

    lines = ["|Scroll|Old volume, new volume|No map|Slices stretched|One matrix|Fine map|Seen in the old volume|",
             "|---|---|---|---|---|---|---|"]
    if finer:
        lines = ["|Scroll|Old volume, new volume|Old voxel, \u00b5m|One matrix|Fine map|", "|---|---|---|---|---|"]
    for _, q in reports_in(root):
        pair = q["pair"]
        if finer != (pair["um_old"] / pair["um_new"] < 0.7):
            continue
        start = f"|{pair['scroll']}|{pair['old']}<br>{pair['new']}|"
        maps = f"{cell(q['matrix'])}|{cell(q['fine_map'])}|"
        if finer:
            lines.append(f"{start}{pair['um_old']}|{maps}")
        else:
            lines.append(f"{start}{q['without_map']['median']:.1f}|{q['slices_only_stretched']['median']:.1f}|{maps}"
                         f"{found(q['fine_map'])}|")
    return "\n".join(lines) + "\n"
