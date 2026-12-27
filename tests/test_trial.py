"""The trial on published surfaces, with a made-up catalogue, surface and pair of volumes."""

import json

import numpy as np
import tifffile

from framemaps import catalogue, picture, report, trial
from framemaps.register import Settings, find
from phantom import about_centres, pair, write_new, write_old


def test_a_surface_is_found_again_through_the_map_only(tmp_path, monkeypatch):
    shape_a, shape_b = (224, 128, 128), (228, 128, 128)
    truth = about_centres(np.diag([1.012, 1, 1]), shape_a, shape_b, (9, 4, -3))
    a, b = pair(truth, shape_a, shape_b, seed=51, count=9000)
    urls = write_old(tmp_path / "old.zarr", a), write_new(tmp_path / "new.zarr", b)
    angle, height = np.meshgrid(np.linspace(0, 2 * np.pi, 60), np.linspace(40, 180, 40))
    grid = np.stack([63.5 + 26 * np.cos(angle), 63.5 + 26 * np.sin(angle), height], -1).astype(np.float32)
    (tmp_path / "surface").mkdir()
    for n, name in enumerate("xyz"):
        tifffile.imwrite(tmp_path / "surface" / f"{name}.tif", grid[..., n])
    facts = dict(scroll="S", old="1", new="2", um_old=9.0, um_new=9.0, old_shape=shape_a, new_shape=shape_b,
                 old_name="old.zarr", new_name="new.zarr", old_url=urls[0], new_url=urls[1])
    result = find(*urls, 9.0, 9.0, Settings(coarse_side=70, block=32, slabs=15, per_slab=14))
    folder = tmp_path / "maps" / "S" / "1-2"
    report.write(result, facts, folder)
    meta = {"samples": {"S": {"volumes": {"1": {"data": []}}, "segments": {"s1": {"data": [
        {"type": "tifxyz-transformed", "parameters": {"target_volume": "1"}, "at": str(tmp_path / "surface")}]}}}}}
    monkeypatch.setattr(catalogue, "address", lambda d: d["at"])
    monkeypatch.setattr(trial, "Web", trial.Folder)
    assert catalogue.made_on(meta["samples"]["S"], "1") == (1, [])
    got = trial.trial(folder, meta)
    print(got)
    assert got["fine map"]["alike_median"] > 0.8 > 0.4 > got["no map"]["alike_median"]
    assert got["fine map"]["off_the_sheet_median"] < 0.3
    assert report.whole(folder)
    again = json.loads((folder / "report.json").read_text())
    again["pair"]["um_old"] = 90.0  # as if the old voxels were ten times larger: old coordinates point far outside
    (folder / "report.json").write_text(json.dumps(again))
    far = trial.trial(folder, meta)
    assert far["no map"] is None and far["fine map"] == got["fine map"]
    line = np.concatenate(picture.cut_line(grid.astype(float), 100.2))
    assert np.abs(np.hypot(*(line - 63.5).T) - 26).max() < 0.1
    json.dumps(got)
