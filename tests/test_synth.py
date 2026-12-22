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


def test_urban_drive_cuts_a_turn_at_the_end():
    """A turn that outlasts the record keeps its length of 4 to 8 s and is cut.

    Squeezed into the rest of the record, such a turn reached a lateral jerk of 18 m/s^3.
    Complete turns stay below 6 m/s^3.
    """
    for seed in range(100):
        m = ms.synth.urban_drive(10.0, 300.0, seed=seed)
        assert np.abs(np.diff(m.acc[:, 1])).max() * m.fs < 6.0, f"seed {seed}"


def test_urban_drive_is_reproducible():
    a, b = (ms.synth.urban_drive(10.0, 120.0, seed=3) for _ in range(2))
    assert np.array_equal(a.acc, b.acc) and np.array_equal(a.gyro, b.gyro)


@pytest.mark.parametrize("seed", range(3))
def test_urban_drive_speed_equals_np_clip_reference(seed):
    """The rate limiter gives the same bits as ``np.clip`` on every sample."""
    fs, duration, v_cruise, stop_every, accel = 10.0, 200.0, 11.0, 30.0, 1.5
    rng = np.random.default_rng(seed)
    n, dt = round(duration * fs), 1.0 / fs
    target = np.full(n, v_cruise)
    t_event = rng.exponential(stop_every)
    while t_event < duration:
        dwell = rng.uniform(2.0, 8.0)
        target[round(t_event * fs) : min(round((t_event + dwell) * fs), n)] = 0.0
        t_event += dwell + v_cruise / accel + rng.exponential(stop_every)
    a_lim = accel * rng.uniform(0.8, 1.2)
    v, v_now = np.empty(n), 0.0
    for i in range(n):
        v_now += np.clip(target[i] - v_now, -a_lim * dt, a_lim * dt)
        v[i] = v_now
    half = 5  # half of the 11-sample moving average
    padded = np.concatenate([np.zeros(half), v, np.full(half, v[-1])])
    v = np.convolve(padded, np.ones(11) / 11, mode="valid")

    m = ms.synth.urban_drive(fs, duration, seed=seed, stop_every=stop_every, accel=accel)
    assert np.array_equal(m.acc[:, 0], np.gradient(v, dt))
