"""Carry surfaces and points through a map: tifxyz folders, centre lines, point collections, tables."""

from __future__ import annotations

import csv
import json
import os
import shutil

import numpy as np

from .bend import FineMap
from .catalogue import volume_transforms


class Map:
    """A map read from a file, for points in (x, y, z) order. Call it with an array (..., 3)."""

    def __init__(self, matrix, start=None, end=None, fine=None, back=False):
        self.matrix, self.start, self.end, self.fine, self.back = np.asarray(matrix, float)[:3], start, end, fine, back

    def __call__(self, xyz):
        xyz = np.asarray(xyz, float)
        if self.fine is None:
            return xyz @ self.matrix[:, :3].T + self.matrix[:, 3]
        way = self.fine.back if self.back else self.fine.there
        return way(xyz[..., ::-1].reshape(-1, 3))[..., ::-1].reshape(xyz.shape)

    def turned(self):
        linear = np.linalg.inv(self.matrix[:, :3])
        return Map(np.hstack([linear, -linear @ self.matrix[:, 3:]]), self.end, self.start, self.fine, not self.back)


def load_map(path, old=None, new=None):
    """A map from any file this package or the catalogue writes: fine_map.json, volume_transforms.json, or a
    transform file. `old` and `new` are the volume ids to go from and to, where the file leaves a choice."""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict) and data.get("form") == "framemaps-fine/1":
        found = Map(data["matrix_xyz"], data["from_volume_id"], data["to_volume_id"], FineMap.read(data))
        return found.turned() if old == found.end or new == found.start else found
    if isinstance(data, dict) and "transformation_matrix" in data:
        return Map(data["transformation_matrix"], None, data.get("fixed_volume"))
    if isinstance(data, dict) and "samples" in data:  # the whole catalogue, or a file with its form
        groups = [group for sample in data["samples"].values() for group in volume_transforms(sample)]
    else:
        groups = data.get("volume_transforms") or [] if isinstance(data, dict) else data
    found = {(group["from_volume_id"], item["to_volume_id"]): item["matrix"] for group in groups
             for item in group["transforms"] if item.get("matrix")
             and old in (None, group["from_volume_id"]) and new in (None, item["to_volume_id"])}
    if len(found) != 1:
        raise ValueError(f"{path} holds {len(found) or 'no'} map{'s' * (len(found) > 1)} from {old or 'any volume'} to "
                         f"{new or 'any volume'}" + "; say which volumes: " * (len(found) > 1)
                         + ", ".join(f"{a} to {b}" for a, b in list(found)[:6]))
    (start, end), matrix = found.popitem()
    return Map(matrix, start, end)


def carry_surface(through, source, target):
    """Write the tifxyz surface in folder `source` to folder `target`, in the coordinates the map leads to.

    Empty cells (-1, -1, -1) stay empty. Other files of the folder (mask, winding numbers, ...) belong to the
    grid, not to the frame, and are copied. The grid spacing in meta.json is only touched when the map
    changes lengths by more than 2 percent, so that renders of both surfaces have the same size."""
    import tifffile

    source, target = os.fspath(source), os.fspath(target)
    if os.path.exists(target):
        raise FileExistsError(target)
    axes = [tifffile.imread(os.path.join(source, f"{n}.tif")) for n in "xyz"]
    xyz = np.stack(axes, -1).astype(np.float64)
    used = np.isfinite(xyz).all(-1) & ~(xyz == -1).all(-1)
    mask = os.path.join(source, "mask.tif")
    counted = used.copy()
    if os.path.exists(mask):
        m = tifffile.imread(mask)
        m = m if m.ndim == 2 else m[..., 0]
        if m.shape == used.shape:
            counted &= m != 0
    out = np.full(xyz.shape, -1.0, np.float32)
    out[used] = through(xyz[used])
    shutil.copytree(source, target)
    for n, name in enumerate("xyz"):
        tifffile.imwrite(os.path.join(target, f"{name}.tif"), out[..., n])
    path = os.path.join(target, "meta.json")
    meta = {}
    if os.path.exists(path):
        with open(path) as f:
            meta = json.load(f)
    box = [out[counted].min(0).tolist(), out[counted].max(0).tolist()] if counted.any() else [[-1.0] * 3] * 2
    det = float(np.linalg.det(through.matrix[:, :3]))
    length = abs(det) ** (1 / 3)
    if "scale" in meta and abs(length - 1) > 0.02:
        meta["scale"] = [v / length for v in meta["scale"]]
    meta["frame_map"] = {"matrix_xyz": through.matrix.tolist(), "fine": through.fine is not None,
                         "from_volume": through.start, "to_volume": through.end, "source_uuid": meta.get("uuid"),
                         "mirrored": det < 0}
    meta["bbox"], meta["uuid"] = box, os.path.basename(os.path.normpath(target))
    if through.end:
        meta["target_volume"] = through.end
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    return {"cells": int(used.sum()), "bbox": box, "mirrored": det < 0}


def carry_points(through, source, target, order="xyz"):
    """Carry the points of a file across. Known forms:

    * .csv or .txt: the first three columns are the point, in `order`; a first line of names is kept
    * .json with `control_points` (a centre line): every {x, y, z}
    * .json with `collections` (VC3D point collections): every `p`"""
    pick = [order.index(c) for c in "xyz"]
    back = ["xyz".index(c) for c in order]

    def one(p):
        return [float(v) for v in through([[float(p[i]) for i in pick]])[0][back]]

    count = 0
    if os.fspath(source).endswith(".json"):
        with open(source) as f:
            data = json.load(f)
        if "control_points" in data:
            for p in data["control_points"]:
                p["x"], p["y"], p["z"] = (float(v) for v in through([[p["x"], p["y"], p["z"]]])[0])
                count += 1
        elif "collections" in data:
            for group in data["collections"].values():
                points = group.get("points") or {}
                for p in points.values() if isinstance(points, dict) else points:
                    p["p"] = [float(v) for v in through([p["p"]])[0]]
                    count += 1
        else:
            raise ValueError("the json file has neither control_points nor collections")
        with open(target, "w") as f:
            json.dump(data, f, indent=2)
        return count
    with open(source, newline="") as f:
        text = f.read()
    comma = "," if "," in text else ("\t" if "\t" in text else " ")
    rows = [r for r in csv.reader(text.splitlines(), delimiter=comma, skipinitialspace=True) if r]
    with open(target, "w", newline="") as f:
        write = csv.writer(f, delimiter=comma)
        for n, row in enumerate(rows):
            try:
                there = one(row[:3])
            except ValueError:
                if n:
                    raise
                write.writerow(row)  # the names of the columns
                continue
            write.writerow([f"{v:.4f}" for v in there] + row[3:])
            count += 1
    return count
