"""Accumulation stages: drive signal in, sickness over time out.

Each accumulator is a frozen dataclass with published defaults, declared
fitting bounds, and a ``run`` method that can continue from a saved state.
Time runs along the last axis, so a drive of shape ``(batch, n)`` simulates a
batch of exposures in one call.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import signal

from . import filters
from .base import Accumulator, Scale, param


@lru_cache(maxsize=1024)
def _lag_design(tau: float, fs: float, gain: float, order: int) -> np.ndarray:
    return filters.to_sos((np.array([]), np.full(order, -1.0 / tau), gain), fs)


def _lag_sos(tau: float, fs: float, gain: float, order: int) -> np.ndarray:
    """Discretised lag ``gain / (s + 1 / tau)^order`` with coincident real poles.

    The design costs more than filtering a short record, and closed-loop studies run
    the same filter once per trial, so designs are cached. The caller gets a copy,
    because ``scipy.signal.sosfilt`` accepts writable arrays only.
    """
    return _lag_design(tau, fs, gain, order).copy()


def _lag2_sos(tau: float, fs: float, gain: float = 1.0) -> np.ndarray:
    """Critically damped second-order lag ``gain / (tau s + 1)^2``."""
    return _lag_sos(tau, fs, gain / tau**2, 2)


def _sos_run(sos: np.ndarray, x: np.ndarray, zi: np.ndarray | None) -> tuple[np.ndarray, Any]:
    """Filter along the last axis from rest or from a saved state."""
    x = np.asarray(x, dtype=float)
    if zi is None:
        zi = np.zeros((sos.shape[0], *x.shape[:-1], 2))
    if x.shape[-1] == 0:  # scipy cannot filter an empty chunk, and the state stays as it is
        return x, zi
    return signal.sosfilt(sos, x, axis=-1, zi=zi)


@dataclass(frozen=True)
class EnergyDose(Accumulator):
    """Dose value ``gain * sqrt(integral drive^2 dt)``.

    With a W_f-weighted vertical acceleration as drive this is the motion
    sickness dose value MSDV_z of ISO 2631-1 (m/s^1.5). ``gain = 1/3`` converts
    it to the percentage of unadapted adults who may vomit (K_m, ISO 2631-1
    Annex D). ``gain = 1/50`` converts it to the Lawther and Griffin illness
    rating. The dose never decreases, so the model has no recovery.
    """

    gain: float = param(1.0 / 3.0, 1e-3, 10.0, "%/(m s^-1.5)", log=True, doc="dose to output gain")
    scale: Scale = Scale.MSI

    def run(self, drive: np.ndarray, fs: float, state: Any = None) -> tuple[np.ndarray, Any]:
        d = np.asarray(drive, dtype=float)
        start = np.zeros(d.shape[:-1]) if state is None else np.asarray(state, dtype=float)
        integral = start[..., None] + np.cumsum(np.square(d), axis=-1) / fs
        end = integral[..., -1] if d.shape[-1] else start
        return self.gain * np.sqrt(integral), end


@dataclass(frozen=True)
class LeakyDose(Accumulator):
    """First-order net dose ``ds/dt = gain * drive - s / tau``.

    The leak gives exponential recovery with time constant ``tau`` once the
    motion stops. This is the structure of the net-dose model of Kufver and
    Forstberg.
    """

    gain: float = param(1.0, 1e-4, 1e3, "1/(m/s)", log=True, doc="accumulation rate")
    tau: float = param(600.0, 10.0, 1e4, "s", log=True, doc="recovery time constant")
    scale: Scale = Scale.DOSE

    def run(self, drive: np.ndarray, fs: float, state: Any = None) -> tuple[np.ndarray, Any]:
        return _sos_run(_lag_sos(self.tau, fs, self.gain, 1), drive, state)


@dataclass(frozen=True)
class HillLag2(Accumulator):
    """Hill saturation followed by a critically damped second-order lag.

    ``s = P * h / (tau s + 1)^2`` with ``h = (d/b)^n / (1 + (d/b)^n)``. This is
    the accumulation stage of the subjective vertical conflict models of Bos
    and Bles (1998) and Kamiji et al. (2007). The output is the motion sickness
    incidence in percent.
    """

    b: float = param(0.5, 0.01, 10.0, "m/s^2", log=True, doc="conflict at half saturation")
    n: float = param(2.0, 0.5, 6.0, "", doc="Hill exponent")
    tau: float = param(720.0, 30.0, 7200.0, "s", log=True, doc="lag time constant")
    p_max: float = param(85.0, 1.0, 100.0, "%", doc="asymptotic incidence")
    scale: Scale = Scale.MSI

    def run(self, drive: np.ndarray, fs: float, state: Any = None) -> tuple[np.ndarray, Any]:
        h = filters.hill(drive, self.b, self.n)
        return _sos_run(_lag2_sos(self.tau, fs, self.p_max), h, state)


@dataclass(frozen=True)
class OmanHill(Accumulator):
    """Two-path accumulation with Misery Scale output ("OmanHILL").

    The Hill-saturated conflict ``h`` drives a slow path ``u_s = h / (beta2 s + 1)^2``.
    The fast path is driven by the product of conflict and slow state,
    ``u_f = K h u_s / (beta1 s + 1)^2``, so the slow path sets the sensitivity
    of the fast path. The output is ``MISC = u_s + u_f``.

    Structure and default values follow the MIT-licensed reference code of
    Inoue, Dang, Liu and Wada (2025), which reports group-averaged parameters.
    The output saturates at ``1 + K``. The paper writes the slow path with a
    first-order lag ``1 / (beta2 s + 1)`` (Eq. 2). The reference code integrates
    the second-order lag used here.

    The fitting bounds are the search ranges of the paper (Table 2): b 0 to
    50 m/s^2, beta1 0 to 1000 s, beta2 0 to 7200 s, K 0 to 10, with
    ``beta1 < beta2``. The zero lower bounds are raised to 1e-3 m/s^2, 1 s and
    0.1 so that every parameter can be fitted on a log scale. At a sampling
    rate of 1 Hz, the bilinear discretisation maps a time constant below 0.5 s
    to a negative pole, which alternates in sign. ``beta1`` declares
    ``below="beta2"``. A fit with ``beta1 > beta2`` makes the path driven by
    the conflict alone the faster one, which the paper excludes.
    """

    b: float = param(1.9, 1e-3, 50.0, "m/s^2", log=True, doc="conflict at half saturation")
    n: float = param(2.0, 0.5, 6.0, "", doc="Hill exponent")
    beta1: float = param(
        23.9, 1.0, 1000.0, "s", log=True, doc="fast path time constant", below="beta2"
    )
    beta2: float = param(277.0, 1.0, 7200.0, "s", log=True, doc="slow path time constant")
    k: float = param(5.97, 0.1, 10.0, "", log=True, doc="fast path gain")
    scale: Scale = Scale.MISC

    def run(self, drive: np.ndarray, fs: float, state: Any = None) -> tuple[np.ndarray, Any]:
        zi_slow, zi_fast = (None, None) if state is None else state
        h = filters.hill(drive, self.b, self.n)
        u_s, zf_slow = _sos_run(_lag2_sos(self.beta2, fs), h, zi_slow)
        u_f, zf_fast = _sos_run(_lag2_sos(self.beta1, fs, self.k), h * u_s, zi_fast)
        return u_s + u_f, (zf_slow, zf_fast)


@dataclass(frozen=True)
class OmanPower(Accumulator):
    """Oman two-path nausea dynamics with an output power law.

    ``u_s = K2 d / (tau2 s + 1)^2`` is the slow path. It sets the gain of the
    fast path, ``u_f = K1 u_s d / (tau1 s + 1)^2``. The output is
    ``(u_s + u_f)^p``. For a constant drive ``A`` the output settles at
    ``(K2 A + K1 K2 A^2)^p``.

    With ``k2 = 1`` this is the form fitted to individual Misery Scale ratings
    by Irmak et al. (2021, 2022); the defaults are their 2022 group medians for
    a drive in m/s^2. Kotian et al. (2025) keep both gains and tie them as
    ``K2 = 5 K1``. Oman (1990) proposed ``p = 2``; Irmak et al. (2022) found
    ``p = 0.4`` to describe their data better.

    The fitting bounds of ``k1``, ``tau1``, ``tau2`` and ``p`` are the search
    ranges of Inoue et al. (2025, Table 2) for OmanAP, which is this structure
    with ``K2 = 1`` and a conflict input in m/s^2: K 0 to 200, beta1 0 to
    1000 s, beta2 0 to 7200 s, output exponent 0.1 to 5, with
    ``beta1 < beta2``. The paper writes the slow path with a first-order lag.
    The zero lower bounds of K and of the time constants are raised to 1e-2
    and 1 s, so that these parameters can be fitted on a log scale (see
    ``OmanHill``). ``tau1`` declares
    ``below="tau2"``, because every source names the path with ``tau1`` the
    fast one. No source gives a range for ``k2``.
    """

    k1: float = param(70.8, 1e-2, 200.0, "", log=True, doc="fast path gain")
    k2: float = param(1.0, 1e-3, 1e3, "", log=True, doc="slow path gain")
    tau1: float = param(
        66.2, 1.0, 1000.0, "s", log=True, doc="fast path time constant", below="tau2"
    )
    tau2: float = param(502.4, 1.0, 7200.0, "s", log=True, doc="slow path time constant")
    p: float = param(0.4, 0.1, 5.0, "", doc="output exponent")
    scale: Scale = Scale.MISC

    def run(self, drive: np.ndarray, fs: float, state: Any = None) -> tuple[np.ndarray, Any]:
        zi_slow, zi_fast = (None, None) if state is None else state
        d = np.abs(np.asarray(drive, dtype=float))
        u_s, zf_slow = _sos_run(_lag2_sos(self.tau2, fs, self.k2), d, zi_slow)
        u_f, zf_fast = _sos_run(_lag2_sos(self.tau1, fs, self.k1), d * u_s, zi_fast)
        return np.maximum(u_s + u_f, 0.0) ** self.p, (zf_slow, zf_fast)
