"""Write down what a run found: the map in both directions, every measured block, and a readable summary."""

from __future__ import annotations

import csv
import json
import os

import numpy as np

from . import __version__
from .catalogue import entries, transform_file
from .register import apply, inverse, plain_guess, spread_of, swap_axes


def distances(m, blocks):
    return np.linalg.norm(apply(m, [f["centre"] for f in blocks]) - [f["there"] for f in blocks], axis=1)


def describe(result, pair, published=None):
    """The numbers of a run as a dict that can be written to a file."""
    m = result.matrix
    held = [f for f in result.blocks if f["held_out"] and f["why"] is None]
    good = [f for f in result.blocks if f["why"] is None]
    ratio = pair["um_old"] / pair["um_new"]
    same = np.hstack([np.eye(3) * ratio, np.zeros((3, 1))])
    stretched = plain_guess(pair["old_shape"], pair["new_shape"], ratio)
    linear = m[:, :3] / ratio
    size = np.sqrt((linear**2).sum(0))
    turn = np.degrees(np.arccos(np.clip(np.abs(np.diag(linear / size)), -1, 1)))
    out = {
        "pair": pair, "version": __version__, "passed": result.passed, "why_not": result.reasons,
        "held_out": result.held_out, "fitted": result.fitted,
        "without_map": spread_of(distances(same, held)),
        "slices_only_stretched": spread_of(distances(stretched, held)),
        "matrix_xyz_old_to_new": swap_axes(m).tolist(),
        "scale_xyz": [round(float(v), 6) for v in size[::-1]],
        "largest_tilt_degrees": round(float(turn.max()), 4),
        "mirrored": bool(np.linalg.det(linear) < 0),
        "ncc_median": round(float(np.median([f["ncc"] for f in good])), 3) if good else None,
        "refused_blocks": {w: sum(f["why"] == w for f in result.blocks)
                           for w in sorted({f["why"] for f in result.blocks if f["why"]})},
        "history": result.history, "settings": result.settings,
    }
    # The highest third of the old volume is reserved in the 3D ink prize; here is the same region in the new one.
    first = pair["old_shape"][0] * 2 / 3
    here = np.array([f["centre"] for f in good])
    if len(here):
        rim = np.array([[first, y, x] for y in np.percentile(here[:, 1], [0, 100])
                        for x in np.percentile(here[:, 2], [0, 100])])
        z = apply(m, rim)[:, 0]
        out["reserved_third"] = {"old_from": round(first, 1), "new_from_lowest": round(float(z.min()), 1),
                                 "new_from_highest": round(float(z.max()), 1)}
    if published is not None:
        theirs = swap_axes(published)
        apart = np.linalg.norm(apply(m, here) - apply(theirs, here), axis=1)
        out["published_map"] = {"apart": spread_of(apart), "their_error_on_held_out": spread_of(distances(theirs, held))}
    layers = []
    for s in sorted({f["slab"] for f in good}):
        mine = [f for f in good if f["slab"] == s]
        off = np.array([f["there"] for f in mine]) - apply(m, [f["centre"] for f in mine])
        layers.append({"layer": s, "held_out": mine[0]["held_out"], "blocks": len(mine),
                       "old_z": round(float(np.mean([f["centre"][0] for f in mine]))),
                       "off_xyz": [round(float(v), 3) for v in np.median(off, 0)[::-1]],
                       "error": round(float(np.median(np.linalg.norm(off, axis=1))), 3)})
    out["layers"] = layers
    return out


def summary(facts):
    """The same in a few lines of markdown."""
    p, h = facts["pair"], facts["held_out"]
    lines = [f"### {p['scroll']} {p['old']} to {p['new']}: {'PASSED' if facts['passed'] else 'NOT PASSED'}",
             *[f"- not passed: {w}" for w in facts["why_not"]],
             f"- held-out blocks {h['blocks']} of {h['asked']} in {h['layers']} layers: median **{h['median']}**, "
             f"p90 **{h['p90']}**, max {h['max']} voxels; over 1 voxel: {h['over_1']}",
             f"- fitted on {facts['fitted']['used']} of {facts['fitted']['blocks']} blocks, median {facts['fitted']['median']}",
             f"- same blocks without a map: median {facts['without_map']['median']}, max {facts['without_map']['max']}; "
             f"slices only stretched: median {facts['slices_only_stretched']['median']}, max {facts['slices_only_stretched']['max']}",
             f"- scale x y z {facts['scale_xyz']}, largest tilt {facts['largest_tilt_degrees']} degrees, "
             f"mirrored {facts['mirrored']}, likeness {facts['ncc_median']}, refused blocks {facts['refused_blocks']}"]
    if "published_map" in facts:
        q = facts["published_map"]
        lines.append(f"- against the published map: apart median **{q['apart']['median']}**, p90 {q['apart']['p90']}, "
                     f"max **{q['apart']['max']}** voxels; their error on our held-out blocks: median "
                     f"{q['their_error_on_held_out']['median']}, p90 {q['their_error_on_held_out']['p90']}")
    if "reserved_third" in facts:
        q = facts["reserved_third"]
        lines.append(f"- reserved highest third: old z from {q['old_from']}, new z from {q['new_from_lowest']} "
                     f"to {q['new_from_highest']}")
    lines += ["", "|layer|old z|blocks|held out|off x|off y|off z|median error|", "|---|---|---|---|---|---|---|---|"]
    for v in facts["layers"]:
        lines.append(f"|{v['layer']}|{v['old_z']}|{v['blocks']}|{'yes' if v['held_out'] else ''}|"
                     f"{v['off_xyz'][0]}|{v['off_xyz'][1]}|{v['off_xyz'][2]}|{v['error']}|")
    return "\n".join(lines) + "\n"


def write(result, pair, folder, published=None):
    """report.json, summary.md and blocks.csv always; the map itself only when the scroll keeps the limits."""
    os.makedirs(folder, exist_ok=True)
    facts = describe(result, pair, published)
    with open(os.path.join(folder, "report.json"), "w") as f:
        json.dump(facts, f, indent=1)
    with open(os.path.join(folder, "summary.md"), "w") as f:
        f.write(summary(facts))
    with open(os.path.join(folder, "blocks.csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow("layer held_out used refused old_x old_y old_z new_x new_y new_z error ncc sigma peak".split())
        for b in result.blocks:
            there = b.get("there")
            out.writerow([b["slab"], int(b["held_out"]), int(b["used"]), b["why"] or "",
                          *[round(float(v), 2) for v in b["centre"][::-1]],
                          *([round(float(v), 3) for v in there[::-1]] if there is not None else ["", "", ""]),
                          *[round(float(b[k]), 4) if k in b else "" for k in ("error", "ncc", "sigma", "clear")]])
    if result.passed:
        old, new, m = pair["old"], pair["new"], result.matrix
        with open(os.path.join(folder, "volume_transforms.json"), "w") as f:
            json.dump(entries(old, new, m), f, indent=2)
        used = [b for b in result.blocks if b["used"]][::max(1, sum(b["used"] for b in result.blocks) // 40)]
        fit = {"method": "landmark-fit", "model": "affine12", "parameters": 12, "selection": "forced",
               "landmark_pairs": result.fitted["used"]}
        here, there = [b["centre"] for b in used], [b["there"] for b in used]
        for name, target, map_, a, b in ((f"{old}-to-{new}.json", pair["new_name"], m, here, there),
                                         (f"{new}-to-{old}.json", pair["old_name"], inverse(m), there, here)):
            with open(os.path.join(folder, name), "w") as f:
                json.dump(transform_file(target, map_, a, b, fit), f, indent=1)
    return facts
