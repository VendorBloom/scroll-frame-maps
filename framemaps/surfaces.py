"""Carry surfaces and points through a map: tifxyz folders, centre lines, point collections, tables."""

from __future__ import annotations

import csv
import json
import os
import shutil

import numpy as np


def move(matrix, xyz):
    """Points (..., 3) in x, y, z order through a 3x4 map in the same order."""
    matrix = np.asarray(matrix, float)
    return np.asarray(xyz, float) @ matrix[:, :3].T + matrix[:, 3]


def carry_surface(matrix, source, target, volume=None, origin=None):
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
    out[used] = move(matrix, xyz[used])
    shutil.copytree(source, target)
    for n, name in enumerate("xyz"):
        tifffile.imwrite(os.path.join(target, f"{name}.tif"), out[..., n])
    path = os.path.join(target, "meta.json")
    meta = {}
    if os.path.exists(path):
        with open(path) as f:
            meta = json.load(f)
    box = [out[counted].min(0).tolist(), out[counted].max(0).tolist()] if counted.any() else [[-1.0] * 3] * 2
    det = float(np.linalg.det(np.asarray(matrix, float)[:, :3]))
    length = abs(det) ** (1 / 3)
    if "scale" in meta and abs(length - 1) > 0.02:
        meta["scale"] = [v / length for v in meta["scale"]]
    meta["frame_map"] = {"matrix_xyz": np.asarray(matrix, float).tolist(), "from_volume": origin, "to_volume": volume,
                         "source_uuid": meta.get("uuid"), "mirrored": det < 0}
    meta["bbox"], meta["uuid"] = box, os.path.basename(os.path.normpath(target))
    if volume:
        meta["target_volume"] = volume
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    return {"cells": int(used.sum()), "bbox": box, "mirrored": det < 0}


def carry_points(matrix, source, target, order="xyz"):
    """Carry the points of a file across. Known forms:

    * .csv or .txt: the first three columns are the point, in `order`; a first line of names is kept
    * .json with `control_points` (a centre line): every {x, y, z}
    * .json with `collections` (VC3D point collections): every `p`"""
    pick = [order.index(c) for c in "xyz"]
    back = ["xyz".index(c) for c in order]

    def one(p):
        return [float(v) for v in move(matrix, [float(p[i]) for i in pick])[back]]

    count = 0
    if os.fspath(source).endswith(".json"):
        with open(source) as f:
            data = json.load(f)
        if "control_points" in data:
            for p in data["control_points"]:
                p["x"], p["y"], p["z"] = (float(v) for v in move(matrix, [p["x"], p["y"], p["z"]]))
                count += 1
        elif "collections" in data:
            for group in data["collections"].values():
                points = group.get("points") or {}
                for p in points.values() if isinstance(points, dict) else points:
                    p["p"] = [float(v) for v in move(matrix, p["p"])]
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
