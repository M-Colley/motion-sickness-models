"""Drive stages that need no perception model: weighted accelerations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from . import filters
from .base import Drive, param
from .motion import AXES, Motion


@dataclass(frozen=True)
class WeightedAcceleration(Drive):
    """Magnitude of the frequency-weighted acceleration on the chosen axes.

    Parameters
    ----------
    weighting : name of a weighting in ``filters.WEIGHTINGS``.
    axes : any combination of ``x``, ``y`` and ``z``. With several axes the
        drive is the Euclidean norm, so an ``EnergyDose`` accumulator returns
        the root-sum-of-squares of the per-axis dose values.
    """

    weighting: str = "Wf"
    axes: str = "z"
    requires: ClassVar[frozenset[str]] = frozenset({"acc"})

    def drive(self, motion: Motion) -> np.ndarray:
        idx = [AXES[a] for a in self.axes]
        aw = filters.apply(filters.weighting(self.weighting), motion.acc[:, idx], motion.fs)
        return np.linalg.norm(aw, axis=1)


@dataclass(frozen=True)
class AccelerationMagnitude(Drive):
    """Unweighted acceleration magnitude on the chosen axes."""

    axes: str = "xyz"
    requires: ClassVar[frozenset[str]] = frozenset({"acc"})

    def drive(self, motion: Motion) -> np.ndarray:
        idx = [AXES[a] for a in self.axes]
        return np.linalg.norm(motion.acc[:, idx], axis=1)


@dataclass(frozen=True)
class AccelerationEnvelope(Drive):
    """Equivalent sinusoidal amplitude of the acceleration, ``sqrt(2 LP(|a|^2))``.

    For a single-frequency oscillation the envelope equals its amplitude, the
    quantity Irmak et al. (2022) used as a proxy for the sensory conflict. For
    broadband motion it is the amplitude of the sinusoid with equal power. The
    smoothing time constant ``tau`` is an implementation choice.
    """

    axes: str = "xyz"
    tau: float = param(5.0, 0.5, 60.0, "s", log=True, doc="power smoothing time constant")
    requires: ClassVar[frozenset[str]] = frozenset({"acc"})

    def drive(self, motion: Motion) -> np.ndarray:
        idx = [AXES[a] for a in self.axes]
        power = np.sum(np.square(motion.acc[:, idx]), axis=1)
        return np.sqrt(2.0 * np.maximum(filters.lowpass1(power, motion.fs, self.tau), 0.0))
