"""The method must find a map it has not been told, and must refuse when there is none."""

import json

import numpy as np
import pytest

from framemaps.bend import FineMap, fit_fine, least_absolute
from framemaps.register import Settings, apply, find, inverse, last_step, likeness, shift_between, swap_axes
from phantom import about_centres, pair, rotation, write_new, write_old

SMALL = dict(coarse_side=70, block=32, slabs=15, per_slab=14, seed=3)
SHAPE = (224, 128, 128)

CASES = {
    "shift": (np.eye(3), (224, 128, 128), (3.3, -2.6, 1.7)),
    "slices stretched as in a corrected pitch": (np.diag([1.018, 1, 1]), (228, 129, 129), (1.2, 0.4, -0.7)),
    "scale and small tilt": (1.03 * rotation(z=1.5, y=0.8, x=-0.6), (236, 136, 136), (2.0, 1.0, -3.0)),
    "upside down": (np.diag([-1.0, 1.0, -1.0]) @ rotation(z=2), (224, 128, 128), (2.5, 0, 1)),
    "mirrored slices": (np.diag([-1.0, 1.0, 1.0]), (230, 130, 130), (0.5, -1.5, 2)),
    "turned by 127 degrees": (0.98 * rotation(z=127, y=1), (224, 132, 132), (-3, 2, 1)),
}


def worst_error(found, truth, shape):
    corners = np.stack(np.meshgrid(*[(0, n / 2, n - 1) for n in shape], indexing="ij"), -1).reshape(-1, 3)
    return np.linalg.norm(apply(found, corners) - apply(truth, corners), axis=1).max()


@pytest.mark.parametrize("name", CASES)
def test_known_map_is_found(name, tmp_path):
    linear, shape_b, shift = CASES[name]
    truth = about_centres(linear, SHAPE, shape_b, shift)
    a, b = pair(truth, SHAPE, shape_b, seed=5)
    old, new = write_old(tmp_path / "old.zarr", a), write_new(tmp_path / "new.zarr", b)
    result = find(old, new, wanted=Settings(**SMALL))
    assert result.matrix_facts["grade"] == result.fine_facts["grade"] == "A", result.matrix_facts
    error = worst_error(result.matrix, truth, SHAPE)
    print(f"{name}: worst corner {error:.3f} voxel, held-out median {result.matrix_facts['held_out']['median']}, "
          f"fine {result.fine_facts['held_out']['median']}")
    assert not {"helix", "step"} & set(result.fine_facts["terms"])
    assert error < 0.15
    # What the held-out blocks say must be the truth as well: the reported error is not flattering.
    held = [f for f in result.blocks if f["held_out"] and f["why"] is None]
    true_error = np.linalg.norm(np.array([f["there"] for f in held])
                                - apply(truth, [f["centre"] for f in held]), axis=1)
    assert np.median(true_error) < 0.12
    back = apply(inverse(result.matrix), apply(result.matrix, [[10.0, 20, 30]]))
    assert np.allclose(back, [[10, 20, 30]])


def test_different_voxel_sizes(tmp_path):
    truth = about_centres(0.75 * rotation(z=40), SHAPE, (180, 104, 104), (1, 2, -1))
    a, b = pair(truth, SHAPE, (180, 104, 104), seed=8)
    old, new = write_old(tmp_path / "old.zarr", a), write_new(tmp_path / "new.zarr", b)
    result = find(old, new, um_old=7.5, um_new=10.0, wanted=Settings(**SMALL | dict(block=32)))
    assert result.matrix_facts["passed"], result.matrix_facts
    assert worst_error(result.matrix, truth, SHAPE) < 0.2


def test_two_unrelated_volumes_are_refused(tmp_path):
    same = np.eye(3, 4)
    a, _ = pair(same, SHAPE, SHAPE, seed=11)
    _, b = pair(same, SHAPE, SHAPE, seed=99)
    try:
        result = find(write_old(tmp_path / "old.zarr", a), write_new(tmp_path / "new.zarr", b),
                      wanted=Settings(**SMALL))
    except ValueError as refusal:
        print("refused:", refusal)
    else:
        assert not result.passed


def bent_pair(tmp_path, size, period):
    truth = about_centres(np.eye(3), SHAPE, SHAPE, (1, 0, 0))

    def bend(p):
        return np.array([size * np.sin(p[0] / period * 2 * np.pi), 0, 0])

    a, b = pair(truth, SHAPE, SHAPE, seed=21, bend=bend)
    return write_old(tmp_path / "old.zarr", a), write_new(tmp_path / "new.zarr", b), truth, bend


def test_a_smooth_bend_is_followed_by_the_fine_map_only(tmp_path):
    old, new, truth, bend = bent_pair(tmp_path, 5.0, 260)
    result = find(old, new, wanted=Settings(**SMALL))
    held = [f for f in result.blocks if f["held_out"] and f["why"] is None]
    p = np.array([f["centre"] for f in held])
    want = apply(truth, p) + np.array([bend(v) for v in p])
    error = np.linalg.norm(result.fine.there(p) - want, axis=1)
    print("matrix", result.matrix_facts["held_out"], "fine", result.fine_facts["held_out"], "true", np.median(error))
    assert not result.matrix_facts["passed"] and result.fine_facts["grade"] == "A"
    assert np.median(error) < 0.15
    assert np.abs(result.fine.back(result.fine.there(p)) - p).max() < 1e-4  # a bend a hundred times too strong


def test_a_missing_slice_is_found_to_the_slice(tmp_path):
    a, b = pair(about_centres(np.eye(3), SHAPE, SHAPE, (0.4, 1, 0)), SHAPE, SHAPE, seed=41)
    torn = np.concatenate([a[:97], a[98:]])  # slice 97 is lost: 96 and 97 of the torn volume do not belong together
    result = find(write_old(tmp_path / "old.zarr", torn), write_new(tmp_path / "new.zarr", b), wanted=Settings(**SMALL))
    step, = result.fine_facts["steps"]
    print(step, result.matrix_facts["held_out"], result.fine_facts["held_out"])
    assert step["old_z"] == 96.5 and abs(step["jump_xyz"][2] - 1) < 0.25
    assert result.fine_facts["passed"]


def test_a_part_that_went_elsewhere_earns_no_grade(tmp_path):
    """The upper quarter of the scroll lies elsewhere in the new volume: the rest fits, but the map must not pass."""
    a, b = pair(about_centres(np.eye(3), SHAPE, SHAPE, (0.4, 1, 0)), SHAPE, SHAPE, seed=43)
    b[168:] = np.random.default_rng(0).permutation(b[168:].reshape(56, -1), axis=0).reshape(56, 128, 128)
    result = find(write_old(tmp_path / "old.zarr", a), write_new(tmp_path / "new.zarr", b), wanted=Settings(**SMALL))
    print(result.fine_facts["held_out"], result.fine_facts["why_not"])
    assert not result.passed


def test_a_bend_that_no_map_can_follow_is_refused(tmp_path):
    old, new, _, _ = bent_pair(tmp_path, 4.0, 30)
    try:
        result = find(old, new, wanted=Settings(**SMALL))
    except ValueError as refusal:
        print("refused:", refusal)
    else:
        print(result.matrix_facts["held_out"], result.fine_facts["held_out"])
        assert not result.passed


def test_the_helix_of_a_wrong_pitch_is_found_and_written_down():
    """Matches as they come from a volume whose slices sit too high or low by their place on the screw line."""
    rng = np.random.default_rng(4)
    p = np.column_stack([rng.uniform(0, 20000, 2000), rng.uniform(1500, 6500, 2000), rng.uniform(1500, 6500, 2000)])
    axis = [4000.0, 4100.0]
    m = np.array([[1.0033, 0, 0, 12], [0, 1, 0.0001, 3], [0, -0.0001, 1, -2]])
    turn = np.mod(np.arctan2(p[:, 1] - axis[0], p[:, 2] - axis[1]) / (2 * np.pi) - p[:, 0] / 1050.0 - 0.3, 1)
    height, around = 2.5 * (turn - 0.5), 0.5 * (turn - 0.5)
    y, x = p[:, 1] - axis[0], p[:, 2] - axis[1]
    slow, r = 0.4 * np.sin(p[:, 0] / 9000), np.hypot(y, x)
    q = apply(m, p) + rng.normal(0, 0.05, p.shape) + \
        np.column_stack([height + slow, slow + around * x / r, -around * y / r])
    layer = (p[:, 0] / 500).astype(int)
    out = layer % 5 == 2
    fine, facts = fit_fine(p[~out], q[~out], layer[~out], least_absolute(p[~out], q[~out]), axis)
    error = np.linalg.norm(fine.there(p[out]) - q[out], axis=1)
    print(facts, np.percentile(error, [50, 90]))
    assert abs(facts["helix"]["pitch"] - 1050) < 1 and facts["steps"] == []
    assert np.median(error) < 0.12 and np.percentile(error, 90) < 0.2
    again = FineMap.read(json.loads(json.dumps(fine.record("1", "2"))))
    assert np.abs(again.there(p) - fine.there(p)).max() < 1e-4


def test_shift_of_a_block_to_a_hundredth():
    from scipy import ndimage
    noise = np.random.default_rng(0).normal(size=(96, 96, 96)).astype(np.float32)
    field = ndimage.gaussian_filter(noise, 1.5)
    want = np.array([2.37, -1.81, 0.46])
    spectrum = np.fft.fftn(field)
    ramp = sum(np.fft.fftfreq(96).reshape([-1 if k == axis else 1 for k in range(3)]) * want[axis] for axis in range(3))
    moved = np.fft.ifftn(spectrum * np.exp(-2j * np.pi * ramp)).real.astype(np.float32)
    got, clear = shift_between(field, moved, 8)
    assert np.abs(got - want).max() < 0.03 and clear > 50
    # The refining step, from a start that is a quarter of a voxel off, with strong noise in both blocks.
    near = np.fft.ifftn(spectrum * np.exp(-2j * np.pi * ramp * 0.1)).real.astype(np.float32)
    rng = np.random.default_rng(1)
    errors, expected = [], []
    for _ in range(6):
        noisy = [f + rng.normal(0, 2 * field.std(), f.shape).astype(np.float32) for f in (field, near)]
        step, sigma = last_step(*noisy)
        errors.append(np.linalg.norm(step - 0.1 * want))
        expected.append(sigma)
    print("errors", np.round(errors, 4), "expected", np.round(expected, 4))
    assert max(errors) < 0.05 and np.median(errors) < 4 * np.median(expected)
    assert likeness(field, field) == pytest.approx(1, abs=1e-5)


def test_axis_order_is_swapped_both_ways():
    m = np.array([[1.0, 2, 3, 10], [4, 5, 6, 20], [7, 8, 9, 30]])
    zyx = np.array([5.0, 6, 7])
    assert np.allclose(apply(swap_axes(m), zyx[::-1])[::-1], apply(m, zyx))
    assert np.allclose(swap_axes(swap_axes(m)), m)
