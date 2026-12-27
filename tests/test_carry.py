"""Surfaces and points must land where the map says, and nothing else may change."""

import json

import numpy as np
import pytest
import tifffile

from framemaps import catalogue, cli, report
from framemaps.register import Settings, apply, find, swap_axes
from framemaps.surfaces import load_map
from phantom import about_centres, pair, rotation, write_new, write_old



def move(m, p):
    return np.asarray(p, float) @ m[:, :3].T + m[:, 3]


MAP = np.array([[1.0, 0.01, 0, 5], [-0.01, 1.0, 0, -3], [0, 0.002, 1.0065, 40]])


def surface(folder):
    folder.mkdir()
    rng = np.random.default_rng(0)
    xyz = rng.uniform(100, 900, (30, 40, 3)).astype(np.float32)
    xyz[:4, :5] = -1
    for n, name in enumerate("xyz"):
        tifffile.imwrite(folder / f"{name}.tif", xyz[..., n])
    mask = np.full((30, 40), 255, np.uint8)
    mask[10, 10] = 0
    tifffile.imwrite(folder / "mask.tif", mask)
    (folder / "meta.json").write_text(json.dumps(dict(format="tifxyz", type="seg", uuid="s1", scale=[0.05, 0.05])))
    return xyz


def test_surface_there_and_back(tmp_path):
    xyz = surface(tmp_path / "s1")
    maps = tmp_path / "volume_transforms.json"
    maps.write_text(json.dumps(catalogue.entries("111", "222", swap_axes(MAP))))
    assert cli.main(["carry", str(maps), str(tmp_path / "s1"), str(tmp_path / "s2"), "--old", "111"]) == 0
    got = np.stack([tifffile.imread(tmp_path / "s2" / f"{n}.tif") for n in "xyz"], -1)
    used = ~(xyz == -1).all(-1)
    assert got.dtype == np.float32 and (got[~used] == -1).all()
    assert np.abs(got[used] - move(MAP, xyz[used])).max() < 1e-3
    meta = json.loads((tmp_path / "s2" / "meta.json").read_text())
    assert meta["scale"] == [0.05, 0.05] and meta["target_volume"] == "222" and meta["uuid"] == "s2"
    counted = used.copy()
    counted[10, 10] = False
    assert np.allclose(meta["bbox"], [got[counted].min(0), got[counted].max(0)])
    assert np.array_equal(tifffile.imread(tmp_path / "s2" / "mask.tif"), tifffile.imread(tmp_path / "s1" / "mask.tif"))
    # The other direction of the same file brings it home.
    assert cli.main(["carry", str(maps), str(tmp_path / "s2"), str(tmp_path / "s3"), "--old", "222"]) == 0
    home = np.stack([tifffile.imread(tmp_path / "s3" / f"{n}.tif") for n in "xyz"], -1)
    assert np.abs(home[used] - xyz[used]).max() < 2e-3


def test_the_right_map_out_of_a_file_with_many(tmp_path):
    other = MAP + 1
    samples = {name: {"sample": {"properties": {"volume_transforms": catalogue.entries(a, b, swap_axes(m))}}}
               for name, a, b, m in (("S", "111", "222", MAP), ("T", "333", "444", other))}
    maps = tmp_path / "volume_transforms.json"
    maps.write_text(json.dumps({"samples": samples}))
    assert np.allclose(load_map(maps, old="333").matrix, other) and np.allclose(load_map(maps, new="222").matrix, MAP)
    assert np.allclose(load_map(maps, "222", "111")(move(MAP, [[7.0, 8, 9]])), [[7, 8, 9]])
    for wrong in ((None, None), ("111", "444"), ("555", None)):  # rather no map than one of another scroll
        with pytest.raises(ValueError):
            load_map(maps, *wrong)
    with pytest.raises(SystemExit):
        cli.main(["carry", str(maps), "a", "b"])


def test_points_in_every_form(tmp_path):
    maps = tmp_path / "m.json"
    maps.write_text(json.dumps(catalogue.transform_file("222", swap_axes(MAP), [], [], {"method": "landmark-fit"})))
    p = np.array([[10.0, 20, 30], [400, 500, 600]])
    want = move(MAP, p)
    (tmp_path / "p.csv").write_text("z,y,x,name\n" + "".join(f"{z},{y},{x},a\n" for x, y, z in p))
    cli.main(["carry", str(maps), str(tmp_path / "p.csv"), str(tmp_path / "q.csv"), "--order", "zyx"])
    rows = [r.split(",") for r in (tmp_path / "q.csv").read_text().split()]
    assert rows[0] == ["z", "y", "x", "name"] and rows[1][3] == "a"
    assert np.allclose(np.array([r[:3] for r in rows[1:]], float)[:, ::-1], want, atol=1e-3)
    (tmp_path / "u.json").write_text(json.dumps(dict(control_points=[dict(x=x, y=y, z=z) for x, y, z in p])))
    cli.main(["carry", str(maps), str(tmp_path / "u.json"), str(tmp_path / "v.json")])
    line = json.loads((tmp_path / "v.json").read_text())["control_points"]
    assert np.allclose([[q["x"], q["y"], q["z"]] for q in line], want)
    (tmp_path / "c.json").write_text(json.dumps(dict(collections={"1": dict(points={"7": dict(p=p[0].tolist())})})))
    cli.main(["carry", str(maps), str(tmp_path / "c.json"), str(tmp_path / "d.json")])
    assert np.allclose(json.loads((tmp_path / "d.json").read_text())["collections"]["1"]["points"]["7"]["p"], want[0])


def test_the_whole_command_against_a_published_map(tmp_path):
    """A small catalogue with a wrong-by-a-little published map: `find` must see how far it is off."""
    shape_a, shape_b = (224, 128, 128), (226, 128, 128)
    truth = about_centres(np.diag([1.009, 1, 1]) @ rotation(z=0.3), shape_a, shape_b, (2, 1, 0))
    a, b = pair(truth, shape_a, shape_b, seed=31)
    urls = write_old(tmp_path / "old.zarr", a), write_new(tmp_path / "new.zarr", b)
    theirs = truth.copy()
    theirs[0, 3] += 0.5
    facts = dict(scroll="S", old="1", new="2", um_old=9.362, um_new=9.362, old_shape=shape_a, new_shape=shape_b,
                 old_name="old.zarr", new_name="new.zarr")
    result = find(*urls, 9.362, 9.362, Settings(coarse_side=70, block=32, slabs=15, per_slab=14))
    got = report.write(result, facts, tmp_path / "out", published=swap_axes(theirs))
    assert got["matrix"]["passed"] and abs(got["published_map"]["apart"]["median"] - 0.5) < 0.1
    assert got["without_map"]["median"] > 2 > got["matrix"]["held_out"]["median"]
    p = np.array([[60.0, 70, 110], [50, 40, 30]])
    want = apply(truth, p[:, ::-1])[:, ::-1]
    for name in ("volume_transforms.json", "fine_map.json", "1-to-2.json"):
        there = load_map(tmp_path / "out" / name, old=None if name.startswith("1") else "1")
        assert there.end in ("2", "new.zarr") and np.abs(there(p) - want).max() < 0.2, name
        assert np.abs(there.turned()(there(p)) - p).max() < 1e-6
        if not name.startswith("1"):
            back = load_map(tmp_path / "out" / name, old="2")
            assert (back.start, back.end) == ("2", "1") and np.abs(back(there(p)) - p).max() < 1e-6
    entry = json.loads((tmp_path / "out" / "volume_transforms.json").read_text())
    assert [g["from_volume_id"] for g in entry] == ["1", "2"]
    assert set(entry[0]["transforms"][0]) == {"to_volume_id", "revision", "created", "steps", "matrix", "derivation_path"}
    assert entry[0]["transforms"][0]["derivation_path"] == "1-2\u207b\u00b9"
    assert "|S|1<br>2|" in report.table(tmp_path) and "|S|" not in report.table(tmp_path, finer=True)
    cli.main(["entry", str(tmp_path / "out" / "report.json"), str(tmp_path / "entry.json")])
    again = json.loads((tmp_path / "entry.json").read_text())
    assert np.allclose(again[1]["transforms"][0]["matrix"], entry[1]["transforms"][0]["matrix"])
    # The fine map carries a surface as well.
    xyz = surface(tmp_path / "s1")
    cli.main(["carry", str(tmp_path / "out" / "fine_map.json"), str(tmp_path / "s1"), str(tmp_path / "s2")])
    got = np.stack([tifffile.imread(tmp_path / "s2" / f"{n}.tif") for n in "xyz"], -1)
    used = ~(xyz == -1).all(-1)
    assert np.abs(got[used] - load_map(tmp_path / "out" / "fine_map.json")(xyz[used])).max() < 1e-3
