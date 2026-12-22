"""Motion records: cutting, resampling and joining."""

import numpy as np
import pytest

from msmodels.motion import G0, Motion, concatenate
from msmodels.svc import SVC6DoF
from msmodels.synth import sinusoid


def _counter(n: int, fs: float) -> Motion:
    """Record whose forward acceleration is the index of the sample."""
    acc = np.zeros((n, 3))
    acc[:, 0] = np.arange(n)
    return Motion(fs=fs, acc=acc)


@pytest.mark.parametrize(
    ("t0", "t1", "first", "last"),
    [
        (0.3, 0.7, 3, 6),  # both bounds on a sample; 0.7 * 10 is 7.000000000000001
        (0.05, 0.35, 1, 3),
        (0.25, 0.75, 3, 7),
        (0.0, 0.14, 0, 1),
        (-1.0, 0.3, 0, 2),
        (9.5, None, 95, 99),
    ],
)
def test_crop_returns_the_samples_between_the_bounds(t0, t1, first, last):
    acc = _counter(100, 10.0).crop(t0, t1).acc[:, 0]
    assert np.array_equal(acc, np.arange(first, last + 1))


@pytest.mark.parametrize(("t0", "t1"), [(0.0, -1.0), (3.0, 1.0), (20.0, None), (0.0, 0.0)])
def test_crop_outside_the_record_is_empty(t0, t1):
    assert _counter(100, 10.0).crop(t0, t1).n == 0


@pytest.mark.parametrize("fs", [3.0, 7.0, 10.0, 12.5, 60.0, 100.0, 104.17])
def test_crop_bounds_on_a_sample_time_are_exact(fs):
    """Rounding in ``t0 * fs`` does not move a bound that equals a sample time."""
    m = _counter(2000, fs)
    for i in range(0, 2000, 37):
        assert m.crop(m.t[i], m.t[i] + 5.0 / fs).acc[:, 0].tolist() == list(
            range(i, min(i + 5, 2000))
        )


def test_resample_holds_a_single_sample():
    one = Motion(fs=10.0, acc=[[1.0, 2.0, 3.0]])
    assert np.array_equal(one.resample(50.0).acc, np.tile([1.0, 2.0, 3.0], (5, 1)))
    assert np.array_equal(one.resample(2.0).acc, one.acc)
    assert one.crop(1.0).resample(50.0).n == 0


@pytest.mark.parametrize(("fs", "fs_new"), [(4.0, 20.0), (10.0, 50.0), (50.0, 20.0)])
def test_resampled_body_at_rest_has_no_conflict(fs, fs_new):
    m = Motion(fs=fs, acc=np.zeros((round(20.0 * fs), 3))).resample(fs_new)
    assert np.abs(m.gravity - [0.0, 0.0, -G0]).max() < 1e-12
    assert SVC6DoF().drive(m).max() < 1e-12


@pytest.mark.parametrize(
    ("fs", "fs_new"), [(99.96, 10.0), (100.02, 10.0), (2048.0, 1.0), (1024.0, 1.0), (10.0, 99.96)]
)
def test_resample_reaches_the_requested_rate(fs, fs_new):
    """Measured sampling rates and low targets need more than a simple ratio of integers."""
    m = sinusoid(fs, 60.0, 0.1, peak=1.0, axis="x").resample(fs_new)
    assert m.fs == pytest.approx(fs_new, rel=1e-6)
    inner = (m.t > 10.0) & (m.t < 50.0)
    assert m.acc[inner, 0] == pytest.approx(np.sin(0.2 * np.pi * m.t[inner]), abs=2e-3)


def test_records_resampled_to_one_rate_can_be_joined():
    parts = [Motion(fs=fs, acc=np.zeros((500, 3))).resample(10.0) for fs in (99.96, 100.02, 50.0)]
    assert concatenate(parts).n == sum(p.n for p in parts)
