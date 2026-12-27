"""The open data catalogue: which volumes a scroll has, which maps between them are published, and
how to write a new map down in the catalogue's own form."""

from __future__ import annotations

import json
import os

import numpy as np

from .register import inverse, swap_axes
from .stores import BUCKET, https

CATALOGUE = BUCKET + "metadata.min.json"


def load(source=None):
    """The catalogue as a dict, from the public bucket or a file."""
    source = os.fspath(source or os.environ.get("FRAMEMAPS_CATALOGUE") or CATALOGUE)
    if not source.startswith(("https://", "s3://")):
        with open(source) as f:
            return json.load(f)
    import requests

    reply = requests.get(https(source), timeout=120)
    reply.raise_for_status()
    return reply.json()


def by_id(listed):
    """(id, entry) of a list of the catalogue. The short catalogue keeps the ids only as the names of the entries."""
    if isinstance(listed, dict):
        return list(listed.items())
    return [(entry["id"], entry) for entry in listed or []]


def address(data):
    """The public address of one published piece of data."""
    for origin in data.get("origins") or []:
        for root in origin.get("access_roots") or []:
            if (root.get("url") or "").startswith("s3://vesuvius-challenge-open-data"):
                return https(root["url"].rstrip("/") + "/" + origin["path"].strip("/"))
    return None


def volumes(sample):
    """The CT volumes of a scroll by id: address, shape (z, y, x), voxel size in micrometres.

    Many volumes are published twice, plain and packed with vc-delta3d (without loss). `url` is the plain copy,
    where a block that is one chunk is one request; `small_url` the packed one, which costs less to read elsewhere."""
    out = {}
    for name, volume in by_id(sample.get("volumes")):
        data = {d.get("type"): address(d) for d in reversed(volume.get("data") or [])}
        plain, packed = data.get("ome-zarr"), data.get("ome-zarr-vcd3d")
        if not (plain or packed):
            continue
        facts = volume.get("properties") or {}
        out[name] = {"id": name, "url": plain or packed, "small_url": packed or plain, "shape": facts.get("shape"),
                             "um": facts.get("pixel_size_um"), "keV": facts.get("energy_keV"),
                             "types": sorted(k for k in data if k)}
    return out


def volume_transforms(sample):
    """The `volume_transforms` of a scroll as the catalogue lists them."""
    return ((sample.get("sample") or {}).get("properties") or {}).get("volume_transforms") or []


def transforms(sample):
    """Every published map of a scroll: (from, to) -> (3x4 matrix in x, y, z order, the entry itself)."""
    out = {}
    for group in volume_transforms(sample):
        for item in group.get("transforms") or []:
            if item.get("matrix"):
                out[group["from_volume_id"], item["to_volume_id"]] = (np.array(item["matrix"], float)[:3], item)
    return out


def made_on(sample, volume_id):
    """What was published in the frame of a volume: (number of surfaces, kinds of predictions and centre lines)."""
    surfaces = 0
    for _, s in by_id(sample.get("segments")):
        frames = {s.get("original_volume_id")} | {(d.get("parameters") or {}).get("target_volume")
                                                  for d in s.get("data") or [] if d.get("type") == "tifxyz-transformed"}
        surfaces += volume_id in frames
    volume = dict(by_id(sample.get("volumes"))).get(volume_id) or {}
    kinds = {d.get("type") for d in volume.get("data") or []}
    return surfaces, sorted(k for k in kinds if k and not k.startswith("ome-zarr") and "vcd3d" not in k)


def pairs(meta, day="20261223"):
    """Scrolls with a volume of that day, each with its older volumes: what a map would connect."""
    out = []
    for name, sample in sorted(meta["samples"].items()):
        have, known = volumes(sample), transforms(sample)
        for new in sorted(v for v in have if v.startswith(day)):
            for old in sorted(v for v in have if v < day):
                out.append({"scroll": name, "old": old, "new": new, "um_old": have[old]["um"],
                            "um_new": have[new]["um"], "old_shape": have[old]["shape"],
                            "new_shape": have[new]["shape"], "surfaces": made_on(sample, old)[0],
                            "predictions": made_on(sample, old)[1],
                            "published": (old, new) in known or (new, old) in known})
    return out


def entries(old, new, m, created=None):
    """Both directions of a map (3x4, z y x order, old to new) in the form of the catalogue's `volume_transforms`.

    There the measured direction is new to old, and old to new is its inverse; `steps` says so."""
    from datetime import datetime, timezone

    created = created or datetime.now(timezone.utc).isoformat(timespec="seconds")

    def one(start, end, matrix, turned):
        step = {"from_volume_id": new, "to_volume_id": old, "revision": 1, "inverted": turned}
        return {"from_volume_id": start, "transforms": [
            {"to_volume_id": end, "revision": 1, "created": created, "steps": [step],
             "matrix": swap_axes(matrix).tolist(),
             "derivation_path": f"{start}-{end}" + ("\u207b\u00b9" if turned else "")}]}

    return [one(old, new, m, True), one(new, old, inverse(m), False)]


def transform_file(fixed, m, moving_points, fixed_points, fit):
    """One direction in the project's transform file form (`transform_schema.json`, version 1.1.0), which
    `vc_render_tifxyz --affine` reads. `m` and the points are in z, y, x order; the file is in x, y, z."""
    def flip(points):
        return [[round(float(v), 3) for v in p[::-1]] for p in points]

    return {"schema_version": "1.1.0", "fixed_volume": fixed, "transformation_matrix": swap_axes(m).tolist(),
            "fixed_landmarks": flip(fixed_points), "moving_landmarks": flip(moving_points), "fit": fit}
