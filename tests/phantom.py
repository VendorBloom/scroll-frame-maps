"""Made-up scroll volumes: many soft blobs inside a lopsided column, in two frames that differ by a known map."""

import itertools
import json
import os

import numpy as np

from framemaps.register import apply, inverse


def rotation(z=0.0, y=0.0, x=0.0):
    """Degrees about each axis, for (z, y, x) vectors."""
    out = np.eye(3)
    for angle, (i, j) in ((z, (1, 2)), (y, (0, 2)), (x, (0, 1))):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        r = np.eye(3)
        r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
        out = r @ out
    return out


def about_centres(linear, shape_a, shape_b, shift=(0, 0, 0)):
    """A 3x4 map with this linear part that takes the middle of A to the middle of B plus `shift`."""
    linear = np.asarray(linear, float)
    ca, cb = (np.array(shape_a) - 1) / 2, (np.array(shape_b) - 1) / 2
    return np.hstack([linear, (cb + np.asarray(shift, float) - linear @ ca)[:, None]])


def column(p, shape):
    """True inside a lopsided column that nearly fills a volume of this shape."""
    c = (np.array(shape) - 1) / 2
    z, y, x = (np.moveaxis(p, -1, 0) - c[:, None, None, None]) / c[:, None, None, None]
    angle = np.arctan2(y, x)
    edge = 0.80 + 0.07 * np.cos(2 * angle + 0.4) + 0.06 * np.cos(3 * angle + 1.0 + z)
    return (np.hypot(y, x) < edge) & (np.abs(z) < 0.94)


def paint(blobs, m, shape, shape_a, seed, noise, gamma=1.0, bend=None):
    """The blobs of frame A drawn in the frame that map m leads to."""
    back = inverse(m)
    out = np.full(shape, 110.0, np.float32)
    scale = abs(np.linalg.det(m[:, :3])) ** (1 / 3)
    for (z, y, x, width, height) in blobs:
        there = apply(m, [z, y, x])
        if bend is not None:
            there = there + bend(np.array([z, y, x]))
        r = 4 * width * scale + 1
        low = np.maximum(np.floor(there - r).astype(int), 0)
        high = np.minimum(np.ceil(there + r).astype(int) + 1, shape)
        if (low >= high).any():
            continue
        q = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(low, high)], indexing="ij"), -1)
        d = (q - there) @ back[:, :3].T
        out[tuple(slice(a, b) for a, b in zip(low, high))] += height * np.exp(-(d**2).sum(-1) / (2 * width**2))
    out = 255 * np.clip(out / 255, 0, 1) ** gamma
    out += np.random.default_rng(seed).normal(0, noise, shape)
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    inside = column(apply(back, grid.reshape(-1, 3)).reshape(grid.shape), shape_a)
    return np.where(inside, np.clip(np.rint(out), 1, 255), 0).astype(np.uint8)


def pair(m, shape_a, shape_b, seed=0, count=None, bend=None):
    rng = np.random.default_rng(seed)
    count = count or int(np.prod(shape_a) / 900)
    blobs = np.column_stack([rng.uniform(0, n, count) for n in shape_a]
                            + [rng.uniform(1.6, 3.5, count), rng.choice([-1, 1], count) * rng.uniform(25, 60, count)])
    a = paint(blobs, np.eye(3, 4), shape_a, shape_a, seed + 1, 5)
    b = paint(blobs, m, shape_b, shape_a, seed + 2, 5, gamma=1.3, bend=bend)
    return a, b


def pyramid(array, count):
    out = [array]
    for _ in range(count - 1):
        a = out[-1]
        a = np.pad(a, [(0, n % 2) for n in a.shape], mode="edge")
        z, y, x = a.shape
        out.append(np.rint(a.reshape(z // 2, 2, y // 2, 2, x // 2, 2).astype(np.float32).mean((1, 3, 5))).astype(np.uint8))
    return out


def write_old(path, array, levels=3, chunk=32, um=1.0):
    """The old published layout: zarr v2, plain chunks, scales in voxels. Empty chunks are left out."""
    os.makedirs(path)
    data = []
    for n, a in enumerate(pyramid(array, levels)):
        os.makedirs(f"{path}/{n}")
        meta = dict(zarr_format=2, shape=a.shape, chunks=[chunk] * 3, dtype="|u1", compressor=None, fill_value=0,
                    order="C", filters=None, dimension_separator=".")
        with open(f"{path}/{n}/.zarray", "w") as f:
            json.dump(meta, f)
        for index in itertools.product(*[range(-(-s // chunk)) for s in a.shape]):
            part = a[tuple(slice(i * chunk, (i + 1) * chunk) for i in index)]
            if part.any():
                full = np.zeros((chunk,) * 3, np.uint8)
                full[tuple(slice(0, s) for s in part.shape)] = part
                full.tofile(f"{path}/{n}/{'.'.join(map(str, index))}")
        data.append(dict(path=str(n), coordinateTransformations=[dict(type="scale", scale=[2.0**n] * 3)]))
    with open(f"{path}/.zgroup", "w") as f:
        json.dump(dict(zarr_format=2), f)
    with open(f"{path}/.zattrs", "w") as f:
        json.dump(dict(multiscales=[dict(version="0.4", datasets=data)]), f)
    return str(path)


def write_new(path, array, levels=3, chunk=32, shard=64, um=9.362):
    """The new published layout: zarr v3, vc-delta3d chunks in shards, scales in micrometres under `ome`."""
    import zarr
    from vc_delta3d.zarr3 import Delta3DCodec
    from zarr.codecs import BytesCodec

    group = zarr.create_group(str(path), zarr_format=3)
    data = []
    for n, a in enumerate(pyramid(array, levels)):
        z = group.create_array(str(n), shape=a.shape, dtype="uint8", chunks=(chunk,) * 3, shards=(shard,) * 3,
                               serializer=BytesCodec(endian="little"), compressors=Delta3DCodec(predictor="fast"),
                               fill_value=0)
        z[...] = a
        data.append(dict(path=str(n), coordinateTransformations=[dict(type="scale", scale=[um * 2.0**n] * 3)]))
    group.attrs["ome"] = dict(version="0.5", multiscales=[dict(datasets=data)])
    return str(path)
