"""Read OME-Zarr scroll volumes in both published layouts, over https or from a folder.

* old layout: zarr v2, one object per 128^3 chunk, mostly not compressed
* new layout: zarr v3, chunks of 64^3 packed into shards, each chunk coded with vc-delta3d

Only what a registration needs is here: open the pyramid, read a box of voxels. Chunks that a
store does not hold read as the fill value, as zarr does. Any other failure is raised after
several tries, because voxels quietly replaced by zeros would spoil a measurement.
"""

from __future__ import annotations

import itertools
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
NOWHERE = 2**64 - 1  # what a shard index holds for a chunk that is not stored
TRIES = 7
IO = ThreadPoolExecutor(max_workers=48, thread_name_prefix="read")


def https(url: str) -> str:
    """The https address of an s3:// location in a public bucket."""
    if url.startswith("s3://"):
        bucket, _, key = url[5:].partition("/")
        host = BUCKET if BUCKET.startswith(f"https://{bucket}.") else f"https://{bucket}.s3.amazonaws.com/"
        return host + key
    return url


class Folder:
    """Objects of a store on disk."""

    def __init__(self, root):
        self.root = os.fspath(root)

    def get(self, key, first=None, count=None):
        """The bytes of an object, or `count` of them from `first` (negative: the last ones)."""
        try:
            with open(os.path.join(self.root, key), "rb") as f:
                if count is None:
                    return f.read()
                f.seek(-count if first is None else first, os.SEEK_END if first is None else os.SEEK_SET)
                return f.read(count)
        except FileNotFoundError:
            return None


class Web:
    """Objects of a store behind https, with retries. A missing object is told apart from a failure."""

    def __init__(self, root):
        import requests
        from requests.adapters import HTTPAdapter

        self.root = https(root).rstrip("/") + "/"
        self.session = requests.Session()
        self.session.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=64))
        self.missing = {404}
        self.bytes = 0
        self.requests = 0
        # A bucket that does not let strangers list it answers 403 for an object that is not there.
        # Ask once for one that cannot exist, so that such an answer is not taken for a refusal.
        reply = self.session.get(self.root + "no-such-object-7f3a", timeout=60)
        if reply.status_code == 403:
            self.missing.add(403)

    def get(self, key, first=None, count=None):
        headers = {}
        if count is not None:
            headers["Range"] = f"bytes=-{count}" if first is None else f"bytes={first}-{first + count - 1}"
        problem = None
        for attempt in range(TRIES):
            if attempt:
                time.sleep(min(20, 0.4 * 2**attempt))
            try:
                reply = self.session.get(self.root + key, headers=headers, timeout=60)
                self.requests += 1
                if reply.status_code in self.missing:
                    return None
                if reply.status_code in (200, 206):
                    data = reply.content
                    if count is not None and reply.status_code == 200:  # the server sent it all
                        data = data[-count:] if first is None else data[first:first + count]
                    if count is not None and len(data) != count:
                        raise IOError(f"asked for {count} bytes, got {len(data)}")
                    self.bytes += len(data)
                    return data
                problem = IOError(f"status {reply.status_code}")
                if reply.status_code < 500 and reply.status_code != 429:
                    break
            except Exception as error:  # noqa: BLE001  a dropped line is worth another try
                problem = error
        raise IOError(f"cannot read {self.root + key}: {problem}")


def decoder(codecs):
    """A function from the stored bytes of one chunk to its plain bytes, for a zarr v3 codec list."""
    steps = []
    for codec in codecs:
        name, how = codec["name"], codec.get("configuration") or {}
        if name == "bytes":
            if how.get("endian", "little") != "little":
                raise ValueError("only little endian chunks are read")
        elif name == "vc-delta3d":
            from vc_delta3d import Delta3D

            steps.append(Delta3D().decode)
        elif name == "crc32c":
            steps.append(lambda data: bytes(data)[:-4])
        elif name in ("zstd", "gzip"):
            steps.append(numcodecs.get_codec({"id": name}).decode)
        elif name == "blosc":
            steps.append(numcodecs.get_codec({"id": "blosc"}).decode)
        else:
            raise ValueError(f"no decoder for codec {name}")

    def decode(data):
        for step in reversed(steps):
            data = step(data)
        return data

    return decode


class Level:
    """One resolution of a volume. `factor` is how many level-0 voxels one of its voxels spans."""

    def __init__(self, files, path, factor=1.0):
        self.files, self.path, self.factor = files, path.strip("/"), float(factor)
        self._index, self._locks, self._guard = {}, {}, threading.Lock()
        raw = files.get(f"{self.path}/.zarray")
        if raw is not None:
            self._open_v2(json.loads(raw))
        else:
            raw = files.get(f"{self.path}/zarr.json")
            if raw is None:
                raise FileNotFoundError(f"no zarr array at {self.path}")
            self._open_v3(json.loads(raw))

    def _open_v2(self, meta):
        if meta.get("order", "C") != "C" or meta.get("filters"):
            raise ValueError("only plain C order zarr v2 arrays are read")
        self.layout = 2
        self.shape, self.chunk = tuple(meta["shape"]), tuple(meta["chunks"])
        self.dtype, self.fill = np.dtype(meta["dtype"]), meta.get("fill_value") or 0
        if meta.get("compressor"):
            if meta["compressor"].get("id") == "vc-delta3d":
                import vc_delta3d  # noqa: F401  registers the codec
            self._decode = numcodecs.get_codec(meta["compressor"]).decode
        else:
            self._decode = None
        self._separator = meta.get("dimension_separator", ".")
        self.shard = None

    def _open_v3(self, meta):
        self.layout = 3
        self.shape = tuple(meta["shape"])
        self.dtype, self.fill = np.dtype(meta["data_type"]).newbyteorder("<"), meta.get("fill_value") or 0
        outer = tuple(meta["chunk_grid"]["configuration"]["chunk_shape"])
        encoding = meta.get("chunk_key_encoding") or {}
        if encoding.get("name", "default") != "default":
            raise ValueError("only the default zarr v3 chunk names are read")
        self._separator = (encoding.get("configuration") or {}).get("separator", "/")
        codecs = meta["codecs"]
        if len(codecs) == 1 and codecs[0]["name"] == "sharding_indexed":
            how = codecs[0]["configuration"]
            self.shard, self.chunk = outer, tuple(how["chunk_shape"])
            self._decode = decoder(how["codecs"])
            self._tail = 4 if any(c["name"] == "crc32c" for c in how.get("index_codecs", [])) else 0
            self._at_end = how.get("index_location", "end") == "end"
        else:
            self.shard, self.chunk = None, outer
            self._decode = decoder(codecs)

    def _shard_index(self, shard):
        """Where the chunks of one shard lie: offsets and lengths, or None for a shard that is not there."""
        with self._guard:
            lock = self._locks.setdefault(shard, threading.Lock())
        with lock:
            if shard not in self._index:
                grid = tuple(s // c for s, c in zip(self.shard, self.chunk))
                size = 16 * int(np.prod(grid)) + self._tail
                raw = self.files.get(self._name(shard), None if self._at_end else 0, size)
                self._index[shard] = None if raw is None else \
                    np.frombuffer(raw[:size - self._tail], "<u8").reshape(*grid, 2)
            return self._index[shard]

    def _name(self, index):
        lead = "c" + self._separator if self.layout == 3 else ""
        return f"{self.path}/{lead}{self._separator.join(map(str, index))}"

    def _chunk(self, index):
        """One chunk as an array, or None where the store holds none."""
        if self.shard is None:
            data = self.files.get(self._name(index))
        else:
            per = tuple(s // c for s, c in zip(self.shard, self.chunk))
            shard = tuple(i // p for i, p in zip(index, per))
            where = self._shard_index(shard)
            if where is None:
                return None
            offset, length = (int(v) for v in where[tuple(i % p for i, p in zip(index, per))])
            if offset == NOWHERE:
                return None
            data = self.files.get(self._name(shard), offset, length)
        if data is None:
            return None
        if self._decode is not None:
            data = self._decode(data)
        return np.frombuffer(data, self.dtype).reshape(self.chunk)

    def read(self, low, high):
        """The voxels low <= index < high (z, y, x). Outside the array, and where nothing is stored: the fill value."""
        low, high = np.asarray(low, int), np.asarray(high, int)
        out = np.full(tuple(high - low), self.fill, self.dtype)
        a, b = np.maximum(low, 0), np.minimum(high, self.shape)
        if (a >= b).any():
            return out
        chunk = np.asarray(self.chunk)
        ranges = [range(p, q) for p, q in zip(a // chunk, -(-b // chunk))]
        todo = list(itertools.product(*ranges))
        for index, data in zip(todo, IO.map(self._chunk, todo)):
            if data is None:
                continue
            corner = np.asarray(index) * chunk
            p, q = np.maximum(a, corner), np.minimum(b, corner + chunk)
            out[tuple(slice(i - o, j - o) for i, j, o in zip(p, q, low))] = \
                data[tuple(slice(i - o, j - o) for i, j, o in zip(p, q, corner))]
        return out


class InMemory:
    """An array held in memory behind the same `read`, for the coarse levels that fit whole."""

    def __init__(self, array, factor):
        self.array, self.shape, self.factor, self.dtype = array, array.shape, float(factor), array.dtype

    def read(self, low, high):
        low, high = np.asarray(low, int), np.asarray(high, int)
        out = np.zeros(tuple(high - low), self.array.dtype)
        a, b = np.maximum(low, 0), np.minimum(high, self.shape)
        if (a < b).all():
            out[tuple(slice(i - o, j - o) for i, j, o in zip(a, b, low))] = \
                self.array[tuple(slice(i, j) for i, j in zip(a, b))]
        return out


def open_levels(address):
    """Every resolution of a volume, finest first. Takes https://, s3:// or a folder; both zarr layouts."""
    address = os.fspath(address)
    files = Web(address) if address.startswith(("https://", "http://", "s3://")) else Folder(address)
    raw = files.get(".zattrs")
    if raw is not None:
        attributes = json.loads(raw)
    else:
        raw = files.get("zarr.json")
        if raw is None:
            raise FileNotFoundError(f"no zarr group at {address}")
        attributes = json.loads(raw).get("attributes") or {}
        attributes = attributes.get("ome", attributes)
    scales = attributes.get("multiscales")
    if not scales:
        return [Level(files, "0", 1.0)]
    found = []
    for data in scales[0]["datasets"]:
        scale = [t["scale"] for t in data.get("coordinateTransformations", []) if t.get("type") == "scale"]
        found.append((data["path"], scale[0] if scale else None))
    # The old stores give the scale in voxels (1, 2, 4 ...), the new ones in micrometres: only the ratio counts.
    base = found[0][1]
    levels = []
    for number, (path, scale) in enumerate(found):
        ratio = 2.0**number if scale is None or base is None else scale[0] / base[0]
        near = 2.0 ** round(np.log2(ratio))
        levels.append(Level(files, path, near if abs(ratio / near - 1) < 0.01 else ratio))
    return sorted(levels, key=lambda level: level.factor)
