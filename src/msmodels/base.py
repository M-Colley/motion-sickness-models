"""Common model interface.

Most published models factor into two stages:

1. a *drive* stage that maps motion to an instantaneous, non-negative scalar
   (a frequency-weighted acceleration or a sensory conflict magnitude), and
2. an *accumulator* that maps the drive signal to sickness over time.

``SicknessModel`` composes one of each. The split is what lets the benchmark
cross every drive stage with every accumulator, and what lets a mitigation act
on the drive without touching the accumulation dynamics.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar

import numpy as np

from .motion import Motion


class Scale(StrEnum):
    """Quantity a model predicts."""

    MSI = "msi_percent"
    """Motion sickness incidence: percentage of people who vomit (0 to 100)."""
    MISC = "misc"
    """Misery Scale, 0 (no problems) to 10 (vomiting)."""
    ILLNESS_RATING = "illness_rating"
    """Lawther and Griffin illness rating, 0 (all right) to 3 (absolutely dreadful)."""
    DOSE = "dose"
    """Model-specific dose without a fixed mapping to a rating scale."""


@dataclass(frozen=True)
class Reference:
    """Bibliographic source of a model or parameter set."""

    key: str
    citation: str
    doi: str | None = None


def param(
    default: float,
    lo: float,
    hi: float,
    unit: str = "",
    *,
    log: bool = False,
    doc: str = "",
    below: str | None = None,
) -> Any:
    """Declare a numeric model parameter with fitting bounds and a unit.

    ``below`` names another parameter of the same stage that must not be smaller
    than this one in a fit, such as the slow time constant of a fast path.
    """
    return field(
        default=default,
        metadata={
            "param": True,
            "bounds": (lo, hi),
            "unit": unit,
            "log": log,
            "doc": doc,
            "below": below,
        },
    )


@dataclass(frozen=True)
class ParamSpec:
    """Description of one free parameter, used by fitting code."""

    name: str
    value: float
    bounds: tuple[float, float]
    unit: str
    log: bool
    doc: str
    below: str | None = None
    """Name of the parameter that bounds this one from above in a fit, or ``None``.

    The box ``bounds`` do not encode this order. Fitting code has to impose it,
    for example by a change of variables.
    """


class Parametrised:
    """Mixin for frozen dataclasses whose numeric fields are declared with ``param``."""

    def param_specs(self) -> list[ParamSpec]:
        specs = []
        for f in dataclasses.fields(self):  # type: ignore[arg-type]
            if f.metadata.get("param"):
                specs.append(
                    ParamSpec(
                        name=f.name,
                        value=float(getattr(self, f.name)),
                        bounds=f.metadata["bounds"],
                        unit=f.metadata["unit"],
                        log=f.metadata["log"],
                        doc=f.metadata["doc"],
                        below=f.metadata.get("below"),
                    )
                )
        return specs

    def with_params(self, **values: float) -> Any:
        return dataclasses.replace(self, **values)  # type: ignore[type-var]


class Drive(Parametrised, ABC):
    """Maps motion to a non-negative scalar drive signal, one value per sample.

    A drive stage keeps no state and starts from rest in every call. Compute the
    drive of the whole record in one call.
    """

    requires: ClassVar[frozenset[str]] = frozenset({"acc"})
    """Motion channels the stage reads: subset of acc, gyro, gravity, visual."""
    unit: ClassVar[str] = "m/s^2"

    @abstractmethod
    def drive(self, motion: Motion) -> np.ndarray: ...


class Accumulator(Parametrised, ABC):
    """Maps a drive signal to sickness over time.

    ``run`` starts from the rested state unless ``state`` is given. Passing the
    returned state back in continues the same exposure, so a drive signal can be
    accumulated in consecutive chunks. A state belongs to one sampling rate and one
    parameter set. ``run`` does not check either.
    """

    scale: ClassVar[Scale] = Scale.DOSE

    @abstractmethod
    def run(self, drive: np.ndarray, fs: float, state: Any = None) -> tuple[np.ndarray, Any]: ...


@dataclass(frozen=True)
class Prediction:
    """Model output for one motion record."""

    t: np.ndarray
    sickness: np.ndarray
    scale: Scale
    drive: np.ndarray | None = None
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def final(self) -> float:
        return float(self.sickness[-1])

    @property
    def peak(self) -> float:
        return float(np.max(self.sickness))

    def at(self, times: Any) -> np.ndarray:
        """Linearly interpolate the prediction at the given times in seconds."""
        return np.interp(np.asarray(times, dtype=float), self.t, self.sickness)


class Model(ABC):
    """Anything that predicts sickness from a motion record."""

    name: str
    scale: Scale
    references: tuple[Reference, ...]
    summary: str
    status: str

    @abstractmethod
    def predict(self, motion: Motion) -> Prediction: ...


VERIFIED = "verified"
"""Implementation reproduces published check values (see the test suite)."""
EQUATIONS = "equations"
"""Implemented from the published equations; no published check value available."""
ADAPTED = "adapted"
"""Published idea with documented implementation choices where the source is silent."""


@dataclass(frozen=True)
class SicknessModel(Model):
    """Two-stage model: drive stage followed by an accumulator."""

    name: str
    drive_stage: Drive
    accumulator: Accumulator
    references: tuple[Reference, ...] = ()
    summary: str = ""
    status: str = EQUATIONS

    @property
    def scale(self) -> Scale:  # type: ignore[override]
        return self.accumulator.scale

    @property
    def requires(self) -> frozenset[str]:
        return self.drive_stage.requires

    def predict(self, motion: Motion) -> Prediction:
        d = self.drive_stage.drive(motion)
        s, _ = self.accumulator.run(d, motion.fs)
        return Prediction(t=motion.t, sickness=s, scale=self.scale, drive=d)

    # -- parameters ----------------------------------------------------------
    def param_specs(self) -> list[ParamSpec]:
        """All free parameters, prefixed with ``drive.`` or ``acc.``."""
        out = []
        for prefix, stage in (("drive", self.drive_stage), ("acc", self.accumulator)):
            for s in stage.param_specs():
                below = f"{prefix}.{s.below}" if s.below else None
                out.append(dataclasses.replace(s, name=f"{prefix}.{s.name}", below=below))
        return out

    def with_params(self, **values: float) -> SicknessModel:
        """Return a copy with parameters replaced.

        Keys use the ``drive.`` and ``acc.`` prefixes of ``param_specs``; double
        underscores are accepted in place of the dot (``acc__tau=600``).
        """
        drive_kw: dict[str, float] = {}
        acc_kw: dict[str, float] = {}
        for key, value in values.items():
            prefix, _, name = key.replace("__", ".").partition(".")
            if prefix == "drive":
                drive_kw[name] = value
            elif prefix == "acc":
                acc_kw[name] = value
            else:
                raise KeyError(f"parameter {key!r} needs a 'drive.' or 'acc.' prefix")
        return dataclasses.replace(
            self,
            drive_stage=self.drive_stage.with_params(**drive_kw),
            accumulator=self.accumulator.with_params(**acc_kw),
        )
