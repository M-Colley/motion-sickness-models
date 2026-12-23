"""Synthetic motion generators.

They serve three purposes: reproducing the laboratory conditions that the
classic models were fitted to (single-axis sinusoids), unit tests, and virtual
journeys for closed-loop studies.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from .motion import AXES, Motion


def sinusoid(
    fs: float,
    duration: float,
    freq: float,
    *,
    rms: float | None = None,
    peak: float | None = None,
    axis: str = "z",
) -> Motion:
    """Single-axis sinusoidal linear acceleration.

    Exactly one of ``rms`` and ``peak`` (both in m/s^2) must be given.
    """
    if (rms is None) == (peak is None):
        raise ValueError("give exactly one of rms and peak")
    amp = peak if peak is not None else rms * np.sqrt(2.0)
    t = np.arange(round(duration * fs)) / fs
    acc = np.zeros((t.size, 3))
    acc[:, AXES[axis]] = amp * np.sin(2.0 * np.pi * freq * t)
    return Motion(
        fs=fs, acc=acc, meta={"kind": "sinusoid", "freq": freq, "peak": amp, "axis": axis}
    )


def band_noise(
    fs: float,
    duration: float,
    f_lo: float,
    f_hi: float,
    rms: float,
    *,
    axis: str = "y",
    seed: int | None = None,
) -> Motion:
    """Single-axis band-limited Gaussian acceleration with a set r.m.s. value."""
    rng = np.random.default_rng(seed)
    n = round(duration * fs)
    sos = signal.butter(4, [f_lo, f_hi], btype="bandpass", fs=fs, output="sos")
    x = signal.sosfiltfilt(sos, rng.standard_normal(n))
    x *= rms / np.sqrt(np.mean(x**2))
    acc = np.zeros((n, 3))
    acc[:, AXES[axis]] = x
    return Motion(fs=fs, acc=acc, meta={"kind": "band_noise", "band": (f_lo, f_hi), "rms": rms})


def planar_drive(fs: float, speed: np.ndarray, curvature: np.ndarray) -> Motion:
    """Planar vehicle motion from a speed profile (m/s) and path curvature (1/m).

    Longitudinal acceleration is ``dv/dt``, lateral acceleration is ``v^2 kappa``
    (positive to the left) and yaw rate is ``v kappa``. Roll and pitch are
    neglected.
    """
    v = np.asarray(speed, dtype=float)
    kappa = np.asarray(curvature, dtype=float)
    ax = np.gradient(v, 1.0 / fs)
    ay = v**2 * kappa
    wz = v * kappa
    return Motion.from_axes(fs, ax=ax, ay=ay, wz=wz, meta={"kind": "planar_drive"})


def slalom(
    fs: float,
    duration: float,
    *,
    freq: float = 0.2,
    peak_lateral: float = 4.0,
    speed: float = 13.9,
) -> Motion:
    """Constant-speed slalom with sinusoidal lateral acceleration.

    The defaults (0.2 Hz, 4 m/s^2 peak) follow the sickening drive used in
    several test-track studies.
    """
    t = np.arange(round(duration * fs)) / fs
    ay = peak_lateral * np.sin(2.0 * np.pi * freq * t)
    kappa = ay / speed**2
    m = planar_drive(fs, np.full(t.size, speed), kappa)
    return m.with_meta(kind="slalom", freq=freq, peak_lateral=peak_lateral, speed=speed)


def urban_drive(
    fs: float,
    duration: float,
    *,
    seed: int | None = None,
    v_cruise: float = 11.0,
    stop_every: float = 45.0,
    turn_every: float = 25.0,
    accel: float = 1.5,
    lateral: float = 2.5,
) -> Motion:
    """Stochastic urban journey with stops and turns.

    The journey alternates cruising with braking to a stop and accelerating
    back, and inserts left and right turns as raised-cosine curvature pulses.
    Event spacing is exponential with the given means in seconds. ``accel`` is
    the nominal longitudinal acceleration and ``lateral`` the nominal peak
    lateral acceleration in a turn, both in m/s^2.
    """
    rng = np.random.default_rng(seed)
    n = round(duration * fs)
    dt = 1.0 / fs

    # Speed profile: piecewise-constant target tracked with a rate limit.
    target = np.full(n, v_cruise)
    t_event = rng.exponential(stop_every)
    while t_event < duration:
        dwell = rng.uniform(2.0, 8.0)
        i0, i1 = round(t_event * fs), min(round((t_event + dwell) * fs), n)
        target[i0:i1] = 0.0
        t_event += dwell + v_cruise / accel + rng.exponential(stop_every)
    v = np.empty(n)
    v_now = 0.0
    step = accel * rng.uniform(0.8, 1.2) * dt
    # Built-ins on Python floats: np.clip on single samples dominates the run time.
    for i, goal in enumerate(target.tolist()):
        v_now += min(max(goal - v_now, -step), step)
        v[i] = v_now
    # Smooth the jerk with a short moving average. The record starts from rest and
    # ends at the current speed, so the padding holds these values. Zero padding at
    # the end would brake the vehicle at more than 10 m/s^2 in the last half second.
    win = max(round(1.0 * fs), 1) | 1
    half = win // 2
    padded = np.concatenate([np.zeros(half), v, np.full(half, v[-1])])
    v = np.convolve(padded, np.ones(win) / win, mode="valid")

    # Curvature: raised-cosine pulses of 4 to 8 s.
    kappa = np.zeros(n)
    t_event = rng.exponential(turn_every)
    while t_event < duration:
        length = rng.uniform(4.0, 8.0)
        i0 = round(t_event * fs)
        n_turn = round(length * fs)
        i1 = min(i0 + n_turn, n)
        v_ref = max(float(np.mean(v[i0:i1])) if i1 > i0 else v_cruise, 3.0)
        peak = rng.choice([-1.0, 1.0]) * lateral * rng.uniform(0.6, 1.2) / v_ref**2
        # The end of the record cuts a turn. It must not squeeze the pulse.
        phase = np.linspace(0.0, 2.0 * np.pi, n_turn, endpoint=False)[: i1 - i0]
        kappa[i0:i1] += peak * 0.5 * (1.0 - np.cos(phase))
        t_event += length + rng.exponential(turn_every)

    m = planar_drive(fs, v, kappa)
    return m.with_meta(kind="urban_drive", seed=seed)
