"""Motion containers and the frame conventions shared by every model.

Conventions
-----------
* Body-fixed, right-handed frame: x forward, y left, z up. This matches ISO 8855
  for vehicles and the basicentric axes of ISO 2631-1 for a seated person.
* ``acc`` is the inertial (kinematic) linear acceleration, gravity excluded.
* ``gravity`` is the gravitational acceleration expressed in the body frame. At
  rest and upright it equals ``(0, 0, -G0)``.
* An ideal accelerometer reads the specific force ``acc - gravity``. The
  subjective-vertical literature calls the same vector the gravito-inertial
  acceleration (GIA). At rest it points up with magnitude ``G0``.
* ``gyro`` is the angular velocity of the body expressed in the body frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

import numpy as np
from scipy.signal import resample_poly

G0 = 9.80665
"""Standard gravity in m/s^2."""

AXES = {"x": 0, "y": 1, "z": 2}


def _n3(x: Any, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (n, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


@dataclass(frozen=True)
class Visual:
    """Visual self-motion input for visual-vestibular models.

    Every field is optional and has shape (n, 3) in the body frame.

    Attributes
    ----------
    omega : visually perceived angular velocity in rad/s.
    vertical : visually perceived vertical (points up, any magnitude).
    velocity : visually perceived linear velocity in m/s.
    """

    omega: np.ndarray | None = None
    vertical: np.ndarray | None = None
    velocity: np.ndarray | None = None

    def __post_init__(self) -> None:
        for name in ("omega", "vertical", "velocity"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _n3(value, f"visual.{name}"))


@dataclass(frozen=True)
class Motion:
    """Uniformly sampled 6-DOF motion of one rigid body (head, seat, or vehicle).

    Parameters
    ----------
    fs : sampling rate in Hz.
    acc : inertial linear acceleration in m/s^2, shape (n, 3), gravity excluded.
    gyro : angular velocity in rad/s, shape (n, 3). Defaults to zero.
    gravity : gravitational acceleration in the body frame in m/s^2, shape (n, 3).
        Defaults to ``(0, 0, -G0)``, an upright body.
    visual : optional visual self-motion input.
    meta : free-form provenance (dataset, participant, condition).
    """

    fs: float
    acc: np.ndarray
    gyro: np.ndarray | None = None
    gravity: np.ndarray | None = None
    visual: Visual | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.fs > 0:
            raise ValueError("fs must be positive")
        acc = _n3(self.acc, "acc")
        n = acc.shape[0]
        gyro = np.zeros((n, 3)) if self.gyro is None else _n3(self.gyro, "gyro")
        if self.gravity is None:
            gravity = np.tile([0.0, 0.0, -G0], (n, 1))
        else:
            gravity = _n3(self.gravity, "gravity")
        if gyro.shape[0] != n or gravity.shape[0] != n:
            raise ValueError("acc, gyro and gravity must have the same length")
        object.__setattr__(self, "fs", float(self.fs))
        object.__setattr__(self, "acc", acc)
        object.__setattr__(self, "gyro", gyro)
        object.__setattr__(self, "gravity", gravity)

    # -- basic properties ---------------------------------------------------
    @property
    def n(self) -> int:
        return self.acc.shape[0]

    @property
    def dt(self) -> float:
        return 1.0 / self.fs

    @property
    def duration(self) -> float:
        return self.n / self.fs

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n) / self.fs

    @property
    def specific_force(self) -> np.ndarray:
        """Accelerometer reading / gravito-inertial acceleration, ``acc - gravity``."""
        return self.acc - self.gravity

    # -- constructors -------------------------------------------------------
    @classmethod
    def from_axes(
        cls,
        fs: float,
        *,
        ax: Any = None,
        ay: Any = None,
        az: Any = None,
        wx: Any = None,
        wy: Any = None,
        wz: Any = None,
        meta: dict[str, Any] | None = None,
    ) -> Motion:
        """Build a record from single-axis signals. Missing axes are zero."""
        given = [np.asarray(v, dtype=float) for v in (ax, ay, az, wx, wy, wz) if v is not None]
        if not given:
            raise ValueError("at least one axis is required")
        n = given[0].shape[0]

        def col(v: Any) -> np.ndarray:
            return np.zeros(n) if v is None else np.asarray(v, dtype=float)

        acc = np.column_stack([col(ax), col(ay), col(az)])
        gyro = np.column_stack([col(wx), col(wy), col(wz)])
        return cls(fs=fs, acc=acc, gyro=gyro, meta=dict(meta or {}))

    @classmethod
    def from_specific_force(
        cls,
        fs: float,
        specific_force: Any,
        gyro: Any = None,
        *,
        gravity: Any = None,
        meta: dict[str, Any] | None = None,
    ) -> Motion:
        """Build a record from accelerometer readings.

        ``gravity`` is the gravitational acceleration in the body frame. If it is
        omitted the body is assumed level, which holds for a vehicle-fixed sensor
        on ordinary roads to within the road gradient and body roll.
        """
        sf = _n3(specific_force, "specific_force")
        if gravity is None:
            grav = np.tile([0.0, 0.0, -G0], (sf.shape[0], 1))
        else:
            grav = _n3(gravity, "gravity")
        return cls(fs=fs, acc=sf + grav, gyro=gyro, gravity=grav, meta=dict(meta or {}))

    # -- transforms ---------------------------------------------------------
    def with_meta(self, **meta: Any) -> Motion:
        return replace(self, meta={**self.meta, **meta})

    def with_visual(self, visual: Visual | None) -> Motion:
        return replace(self, visual=visual)

    def crop(self, t0: float = 0.0, t1: float | None = None) -> Motion:
        """Return the samples with ``t0 <= t < t1``."""

        def index(t: float) -> int:
            """First sample at or after ``t``. The tolerance absorbs the rounding of ``t * fs``."""
            return min(max(math.ceil(t * self.fs - 1e-6), 0), self.n)

        i0, i1 = index(t0), self.n if t1 is None else index(t1)
        vis = self.visual
        if vis is not None:
            vis = Visual(
                **{
                    k: (None if getattr(vis, k) is None else getattr(vis, k)[i0:i1])
                    for k in ("omega", "vertical", "velocity")
                }
            )
        return replace(
            self,
            acc=self.acc[i0:i1],
            gyro=self.gyro[i0:i1],
            gravity=self.gravity[i0:i1],
            visual=vis,
        )

    def resample(self, fs_new: float) -> Motion:
        """Resample to ``fs_new`` with a polyphase anti-aliasing filter."""
        if np.isclose(fs_new, self.fs):
            return self
        # The filter grows with the denominator, so the search starts small. A low target rate
        # can need more than 1000: 99.96 Hz to 10 Hz is 250/2499, 2048 Hz to 1 Hz is 1/2048.
        for limit in (10**3, 10**4, 10**5):
            ratio = Fraction(fs_new / self.fs).limit_denominator(limit)
            if math.isclose(self.fs * ratio, fs_new, rel_tol=1e-6):
                break
        up, down = ratio.numerator, ratio.denominator

        def rs(x: np.ndarray | None) -> np.ndarray | None:
            if x is None:
                return None
            if len(x) < 2:  # one sample gives no line to extend the record with
                return np.repeat(x, math.ceil(up / down), axis=0)
            # The branches of the polyphase filter differ by up to 7e-4 in their gain at 0 Hz,
            # which makes a constant gravity oscillate. The mean is therefore not filtered.
            mean = x.mean(axis=0)
            return mean + resample_poly(x - mean, up, down, axis=0, padtype="line")

        vis = self.visual
        if vis is not None:
            vis = Visual(omega=rs(vis.omega), vertical=rs(vis.vertical), velocity=rs(vis.velocity))
        return replace(
            self,
            fs=self.fs * up / down,
            acc=rs(self.acc),
            gyro=rs(self.gyro),
            gravity=rs(self.gravity),
            visual=vis,
        )

    def repeat(self, times: int) -> Motion:
        """Concatenate the record with itself ``times`` times."""
        if self.visual is not None:
            raise NotImplementedError("repeat does not support visual input")
        return replace(
            self,
            acc=np.tile(self.acc, (times, 1)),
            gyro=np.tile(self.gyro, (times, 1)),
            gravity=np.tile(self.gravity, (times, 1)),
        )


def concatenate(parts: list[Motion]) -> Motion:
    """Join records that share one sampling rate."""
    if not parts:
        raise ValueError("no records to concatenate")
    fs = parts[0].fs
    if any(not np.isclose(p.fs, fs) for p in parts):
        raise ValueError("all records must share one sampling rate")
    if any(p.visual is not None for p in parts):
        raise NotImplementedError("concatenate does not support visual input")
    return Motion(
        fs=fs,
        acc=np.concatenate([p.acc for p in parts]),
        gyro=np.concatenate([p.gyro for p in parts]),
        gravity=np.concatenate([p.gravity for p in parts]),
        meta=dict(parts[0].meta),
    )
