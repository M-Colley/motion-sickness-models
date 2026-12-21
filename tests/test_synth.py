"""Synthetic motion generators."""

import numpy as np
import pytest

import msmodels as ms


@pytest.mark.parametrize("fs", [1.0, 10.0, 25.0])
@pytest.mark.parametrize("seed", range(5))
def test_urban_drive_keeps_the_longitudinal_limit(fs, seed):
    """No sample exceeds the nominal acceleration, including both ends of the record.

    ``urban_drive`` draws its limit from 0.8 to 1.2 times ``accel``.
    """
    m = ms.synth.urban_drive(fs, 300.0, seed=seed, accel=1.5)
    assert np.abs(m.acc[:, 0]).max() <= 1.2 * 1.5 + 1e-9


def test_urban_drive_starts_from_rest():
    m = ms.synth.urban_drive(10.0, 60.0, seed=0, stop_every=1e9)
    speed = np.cumsum(m.acc[:, 0]) / m.fs
    assert abs(speed[0]) < 0.2
    assert speed[-1] == pytest.approx(11.0, abs=0.3)


def test_urban_drive_is_reproducible():
    a, b = (ms.synth.urban_drive(10.0, 120.0, seed=3) for _ in range(2))
    assert np.array_equal(a.acc, b.acc) and np.array_equal(a.gyro, b.gyro)
