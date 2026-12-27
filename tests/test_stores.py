"""Both layouts must read exactly what zarr itself reads."""

import numpy as np
import pytest
import zarr

from framemaps.stores import open_levels
from phantom import write_new, write_old


@pytest.fixture(scope="module")
def volume():
    rng = np.random.default_rng(2)
    a = rng.integers(1, 255, (150, 97, 101)).astype(np.uint8)
    a[:, :40, :50] = 0  # whole chunks that the stores leave out
    return a


@pytest.mark.parametrize("layout", ["old", "new"])
def test_boxes_match_zarr(layout, volume, tmp_path):
    path = (write_old if layout == "old" else write_new)(tmp_path / "v.zarr", volume)
    levels = open_levels(path)
    assert [v.factor for v in levels] == [1, 2, 4]
    assert levels[0].layout == (2 if layout == "old" else 3)
    truth = zarr.open_group(path, mode="r")
    rng = np.random.default_rng(3)
    for level in levels:
        whole = truth[level.path][...]
        assert level.shape == whole.shape and np.array_equal(level.read((0, 0, 0), level.shape), whole)
        for _ in range(12):
            low = rng.integers(-20, np.array(level.shape))
            high = low + rng.integers(1, 60, 3)
            want = np.zeros(high - low, np.uint8)
            a, b = np.maximum(low, 0), np.minimum(high, level.shape)
            if (a < b).all():
                want[tuple(slice(p - o, q - o) for p, q, o in zip(a, b, low))] = \
                    whole[tuple(slice(p, q) for p, q in zip(a, b))]
            assert np.array_equal(level.read(low, high), want)


def test_a_damaged_chunk_is_an_error(volume, tmp_path):
    path = write_new(tmp_path / "v.zarr", volume, levels=1)
    shard = tmp_path / "v.zarr" / "0" / "c" / "1" / "1" / "1"
    raw = bytearray(shard.read_bytes())
    raw[:64] = bytes(64)
    shard.write_bytes(raw)
    with pytest.raises(Exception):
        open_levels(path)[0].read((64, 64, 64), (128, 97, 101))
