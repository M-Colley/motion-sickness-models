"""Motion sickness incidence model of McCauley et al. (1976)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from ..base import EQUATIONS, Model, Prediction, Reference, Scale
from ..motion import G0, Motion
from ..registry import register

MCCAULEY1976 = Reference(
    "mccauley1976motion",
    "McCauley, M. E., Royal, J. W., Wylie, C. D., O'Hanlon, J. F., and Mackie, R. R. (1976). "
    "Motion sickness incidence: exploratory studies of habituation, pitch and roll, and the "
    "refinement of a mathematical model. Technical Report 1733-2, Human Factors Research "
    "Inc., Goleta, CA (DTIC AD-A024709).",
)


def mccauley_msi(freq_hz: float, acc_rms_g: float, minutes: np.ndarray | float) -> np.ndarray:
    """Percentage of people vomiting during vertical sinusoidal motion.

    ``MSI = 100 Phi(z_a) Phi(z_t)`` with
    ``z_a = 2.128 log10(a) - 9.277 log10(f) - 5.809 log10(f)^2 - 1.851`` and
    ``z_t = 1.134 z_a + 1.989 log10(t) - 2.904``, where ``a`` is the r.m.s.
    acceleration in g, ``f`` the frequency in Hz and ``t`` the exposure in
    minutes.
    """
    t = np.maximum(np.asarray(minutes, dtype=float), 1e-9)
    lf = np.log10(freq_hz)
    z_a = 2.128 * np.log10(max(acc_rms_g, 1e-12)) - 9.277 * lf - 5.809 * lf**2 - 1.851
    z_t = 1.134 * z_a + 1.989 * np.log10(t) - 2.904
    return 100.0 * norm.cdf(z_a) * norm.cdf(z_t)


@dataclass(frozen=True)
class McCauleyMSI(Model):
    """Closed-form incidence for a single-frequency vertical oscillation.

    The model is defined for sinusoidal heave only. ``predict`` therefore
    requires a record built by ``msmodels.synth.sinusoid`` on the z axis, whose
    metadata carry the frequency and amplitude.
    """

    name: str = "mccauley1976_msi"
    scale: Scale = Scale.MSI
    references: tuple[Reference, ...] = (MCCAULEY1976,)
    summary: str = (
        "Empirical surface fitted to vomiting incidence of more than 500 seated men in "
        "vertical sinusoidal motion, as a function of frequency, r.m.s. acceleration and "
        "exposure time. The coefficients are the ones reproduced throughout the secondary "
        "literature. They were not checked against the original report, which could not "
        "be retrieved. The surface agrees with ISO 2631-1 dose predictions within a few "
        "percentage points (see the test suite)."
    )
    status: str = EQUATIONS
    requires: frozenset[str] = frozenset({"acc"})

    def predict(self, motion: Motion) -> Prediction:
        meta = motion.meta
        if meta.get("kind") != "sinusoid" or meta.get("axis") != "z":
            raise ValueError("McCauleyMSI needs a vertical sinusoid from msmodels.synth.sinusoid")
        rms_g = meta["peak"] / np.sqrt(2.0) / G0
        t = motion.t
        return Prediction(
            t=t, sickness=mccauley_msi(meta["freq"], rms_g, t / 60.0), scale=self.scale
        )


@register("mccauley1976_msi")
def mccauley1976_msi() -> McCauleyMSI:
    return McCauleyMSI()
