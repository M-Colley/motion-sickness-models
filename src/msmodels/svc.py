"""Six-degree-of-freedom subjective vertical conflict (6DoF-SVC) perception.

The drive signal is the magnitude of the conflict between the vertical sensed
by the vestibular organs and the vertical expected by an internal model.

One integration kernel covers the published family:

* the vertical-motion model of Bos and Bles (1998), which feeds back only the
  integrated vertical conflict,
* the original 6DoF-SVC of Kamiji et al. (2007) with integral feedback of all
  three conflicts (called "In3" by Wada and Bos 2025), and
* the "IN1" variant of Inoue, Liu and Wada (2023) with proportional feedback
  of the acceleration and angular velocity conflicts.

The IN1 equations are a port of the MIT-licensed MATLAB reference code of the
model authors (T. Wada, https://github.com/wachan459, repositories
``6DoF-SVC_model-IN1_Vestibular`` and ``6DoF-SVC_model_IN1_OmanHILL_MISC``).
Two integration schemes are available: forward Euler, which the reference
uses, and classical Runge-Kutta, which is the default.

Notation follows the reference. ``f`` is the gravito-inertial acceleration
``g + a`` with ``g`` pointing up, which equals ``Motion.specific_force``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ._jit import HAVE_NUMBA, njit
from .base import Drive, param
from .motion import Motion

_NS = 24  # number of perception states


@njit
def _svc_rhs(x, w, f, a, par, dx):
    """Right-hand side of the 6DoF-SVC perception model, written into ``dx``.

    State layout: x_scc (0:3), dotx_scc (3:6), v_s (6:9), hv_s (9:12),
    x_hscc (12:15), x_vc (15:18), x_ac (18:21), x_wc (21:24). ``par`` holds
    ka, kw, kwc, kvc, kac, taud, taua, tau, and three flags: second-order
    canal, integral acceleration feedback, integral angular velocity feedback.
    """
    ka, kw, kwc, kvc, kac = par[0], par[1], par[2], par[3], par[4]
    taud, taua, tau = par[5], par[6], par[7]

    # Semicircular canals: sensed angular velocity w_s.
    if par[8] > 0.5:
        c1 = 1.0 / taud + 1.0 / taua
        c0 = 1.0 / (taud * taua)
        ws0 = c1 * x[3] + c0 * x[0] + w[0]
        ws1 = c1 * x[4] + c0 * x[1] + w[1]
        ws2 = c1 * x[5] + c0 * x[2] + w[2]
        dx[0], dx[1], dx[2] = x[3], x[4], x[5]
        dx[3], dx[4], dx[5] = -ws0, -ws1, -ws2
    else:
        ws0, ws1, ws2 = x[0] + w[0], x[1] + w[1], x[2] + w[2]
        dx[0], dx[1], dx[2] = -ws0 / taud, -ws1 / taud, -ws2 / taud
        dx[3], dx[4], dx[5] = 0.0, 0.0, 0.0

    # Internal model, angular velocity: expected canal signal hw_s.
    if par[10] > 0.5:
        hws0 = x[12] + kw * w[0] + kwc * x[21]
        hws1 = x[13] + kw * w[1] + kwc * x[22]
        hws2 = x[14] + kw * w[2] + kwc * x[23]
        dx[21], dx[22], dx[23] = ws0 - hws0, ws1 - hws1, ws2 - hws2
    else:
        iw = 1.0 / (1.0 + kwc)
        hws0 = iw * (x[12] + kw * w[0] + kwc * ws0)
        hws1 = iw * (x[13] + kw * w[1] + kwc * ws1)
        hws2 = iw * (x[14] + kw * w[2] + kwc * ws2)
        dx[21], dx[22], dx[23] = 0.0, 0.0, 0.0
    dx[12], dx[13], dx[14] = -hws0 / taud, -hws1 / taud, -hws2 / taud

    # Internal model, specific force: expected otolith signal hf.
    if par[9] > 0.5:
        hf0 = ka * a[0] + kac * x[18] + kvc * x[15]
        hf1 = ka * a[1] + kac * x[19] + kvc * x[16]
        hf2 = ka * a[2] + kac * x[20] + kvc * x[17]
        # acceleration conflict (f - v_s) - (hf - hv_s)
        dx[18] = (f[0] - x[6]) - (hf0 - x[9])
        dx[19] = (f[1] - x[7]) - (hf1 - x[10])
        dx[20] = (f[2] - x[8]) - (hf2 - x[11])
    else:
        ia = 1.0 / (1.0 + kac)
        hf0 = ia * (ka * a[0] + kvc * x[15] + kac * (f[0] - x[6] + x[9]))
        hf1 = ia * (ka * a[1] + kvc * x[16] + kac * (f[1] - x[7] + x[10]))
        hf2 = ia * (ka * a[2] + kvc * x[17] + kac * (f[2] - x[8] + x[11]))
        dx[18], dx[19], dx[20] = 0.0, 0.0, 0.0

    # v_s' = (f - v_s)/tau - w_s x v_s
    dx[6] = (f[0] - x[6]) / tau - (ws1 * x[8] - ws2 * x[7])
    dx[7] = (f[1] - x[7]) / tau - (ws2 * x[6] - ws0 * x[8])
    dx[8] = (f[2] - x[8]) / tau - (ws0 * x[7] - ws1 * x[6])
    # hv_s' = (hf - hv_s)/tau - hw_s x hv_s
    dx[9] = (hf0 - x[9]) / tau - (hws1 * x[11] - hws2 * x[10])
    dx[10] = (hf1 - x[10]) / tau - (hws2 * x[9] - hws0 * x[11])
    dx[11] = (hf2 - x[11]) / tau - (hws0 * x[10] - hws1 * x[9])
    # x_vc' = v_s - hv_s
    dx[15] = x[6] - x[9]
    dx[16] = x[7] - x[10]
    dx[17] = x[8] - x[11]


@njit
def _svc_simulate(w, f, a, x0, dt, n_sub, euler, par):
    """Integrate the perception model and return the conflict at each sample.

    ``conflict[i]`` is the state at the time of sample ``i``. Inputs are
    interpolated linearly between samples (first-order hold), which keeps the
    output time-aligned at low sampling rates.
    """
    n = w.shape[0]
    ns = len(x0)
    conflict = np.empty((n, 3))
    # Work vectors are copies of x0, so they are arrays when compiled and lists when not.
    x, xt = x0.copy(), x0.copy()
    k1, k2, k3, k4 = x0.copy(), x0.copy(), x0.copy(), x0.copy()
    wi, fi, ai = x0[:3].copy(), x0[:3].copy(), x0[:3].copy()
    h = dt / n_sub
    for k in range(3):
        conflict[0, k] = x[6 + k] - x[9 + k]
    for i in range(n - 1):
        for s in range(n_sub):
            th = s / n_sub
            for k in range(3):
                wi[k] = w[i, k] + th * (w[i + 1, k] - w[i, k])
                fi[k] = f[i, k] + th * (f[i + 1, k] - f[i, k])
                ai[k] = a[i, k] + th * (a[i + 1, k] - a[i, k])
            _svc_rhs(x, wi, fi, ai, par, k1)
            if euler:
                for j in range(ns):
                    x[j] += h * k1[j]
                continue
            th = (s + 0.5) / n_sub
            for k in range(3):
                wi[k] = w[i, k] + th * (w[i + 1, k] - w[i, k])
                fi[k] = f[i, k] + th * (f[i + 1, k] - f[i, k])
                ai[k] = a[i, k] + th * (a[i + 1, k] - a[i, k])
            for j in range(ns):
                xt[j] = x[j] + 0.5 * h * k1[j]
            _svc_rhs(xt, wi, fi, ai, par, k2)
            for j in range(ns):
                xt[j] = x[j] + 0.5 * h * k2[j]
            _svc_rhs(xt, wi, fi, ai, par, k3)
            th = (s + 1.0) / n_sub
            for k in range(3):
                wi[k] = w[i, k] + th * (w[i + 1, k] - w[i, k])
                fi[k] = f[i, k] + th * (f[i + 1, k] - f[i, k])
                ai[k] = a[i, k] + th * (a[i + 1, k] - a[i, k])
            for j in range(ns):
                xt[j] = x[j] + h * k3[j]
            _svc_rhs(xt, wi, fi, ai, par, k4)
            for j in range(ns):
                x[j] += (h / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j])
        for k in range(3):
            conflict[i + 1, k] = x[6 + k] - x[9 + k]
    return conflict, x


@dataclass(frozen=True)
class SVC6DoF(Drive):
    """6DoF subjective vertical conflict perception model.

    Defaults are the IN1 values of ``setSVCIN1Param.m`` in the reference code.

    Parameters
    ----------
    ka, kw : gains on the actual acceleration and angular velocity entering
        the internal model (efference copy or anticipation).
    kwc, kac : feedback gains on the angular velocity and acceleration
        conflicts. Their unit is 1/s when the feedback is integral.
    kvc : integral feedback gain on the vertical conflict, 1/s.
    taud : semicircular canal time constant, s.
    taua : canal adaptation time constant, s. Used when ``scc_adaptation``.
    tau : time constant of the vertical estimate, s.
    scc_adaptation : if true the canal is the second-order transfer function
        ``taua taud s^2 / ((taua s + 1)(taud s + 1))``; if false it is the
        first-order high-pass ``taud s / (taud s + 1)``.
    integral_a, integral_w : if true the acceleration or angular velocity
        conflict is fed back through an integrator (Kamiji et al. 2007); if
        false proportionally (IN1).
    use_rotation : if false the angular velocity input is ignored, which
        reduces the model to translation only.
    method : ``"rk4"`` or ``"euler"``.
    max_step : largest internal integration step in seconds. The step is
        shorter when large feedback gains need it for a stable Runge-Kutta
        integration. Forward Euler also diverges beyond ``1 / kvc``, so set a
        smaller ``max_step`` when ``kvc`` is above 20.
        Inputs are interpolated linearly between samples. Records sampled below about
        5 Hz should be resampled first, because linear interpolation then
        attenuates the motion.
    """

    ka: float = param(0.1, 0.0, 1.0, "", doc="gain on actual acceleration")
    kw: float = param(0.1, 0.0, 1.0, "", doc="gain on actual angular velocity")
    kwc: float = param(10.0, 0.1, 100.0, "", log=True, doc="angular velocity conflict gain")
    kvc: float = param(5.0, 0.1, 100.0, "1/s", log=True, doc="vertical conflict gain")
    kac: float = param(0.5, 0.0, 100.0, "", doc="acceleration conflict gain")
    taud: float = param(7.0, 1.0, 30.0, "s", doc="canal time constant")
    taua: float = param(190.0, 30.0, 600.0, "s", doc="canal adaptation time constant")
    tau: float = param(2.0, 0.2, 20.0, "s", log=True, doc="vertical estimate time constant")
    scc_adaptation: bool = True
    integral_a: bool = False
    integral_w: bool = False
    use_rotation: bool = True
    method: str = "rk4"
    max_step: float = 0.05
    requires: ClassVar[frozenset[str]] = frozenset({"acc", "gyro", "gravity"})

    def initial_state(self, g_up: np.ndarray) -> np.ndarray:
        """Fixed point for a stationary body with up-pointing gravity ``g_up``."""
        x0 = np.zeros(_NS)
        x0[6:9] = g_up
        x0[9:12] = g_up
        x0[15:18] = g_up / self.kvc
        return x0

    def _n_substeps(self, dt: float) -> int:
        """Integration steps per sample interval ``dt``.

        The step is at most ``max_step`` and at most 2 over the fastest rate of
        the feedback loops. Classical Runge-Kutta diverges beyond 2.785 over
        that rate. The bounds on the rates follow from the loop equations.
        """
        # Acceleration and vertical loops: s^2 + damping s + stiffness = 0.
        # Proportional feedback divides the loop gain by 1 + kac.
        if self.integral_a:
            damping, stiffness = self.kac + 1.0 / self.tau, self.kvc / self.tau
        else:
            damping = 1.0 / ((1.0 + self.kac) * self.tau)
            stiffness = self.kvc * damping
        rate = max(damping, np.sqrt(stiffness))
        # Integral angular velocity feedback has its pole at -(kwc + 1/taud).
        if self.integral_w:
            rate = max(rate, self.kwc + 1.0 / self.taud)
        return max(int(np.ceil(dt * max(1.0 / self.max_step, rate / 2.0) - 1e-9)), 1)

    def conflict(self, motion: Motion) -> np.ndarray:
        """Vertical conflict vector ``v_s - hv_s`` in m/s^2, shape (n, 3)."""
        if self.method not in ("rk4", "euler"):
            raise ValueError("method must be 'rk4' or 'euler'")
        if motion.n == 0:
            return np.empty((0, 3))
        par = np.array(
            [
                self.ka,
                self.kw,
                self.kwc,
                self.kvc,
                self.kac,
                self.taud,
                self.taua,
                self.tau,
                1.0 if self.scc_adaptation else 0.0,
                1.0 if self.integral_a else 0.0,
                1.0 if self.integral_w else 0.0,
            ]
        )
        gyro = motion.gyro if self.use_rotation else np.zeros_like(motion.gyro)
        w, f, a = (np.ascontiguousarray(v) for v in (gyro, motion.specific_force, motion.acc))
        x0 = self.initial_state(-motion.gravity[0])
        if not HAVE_NUMBA:
            # Python floats take the interpreter a quarter of the time of NumPy scalars, and
            # both are IEEE doubles. Lists and memory views return Python floats.
            w, f, a = memoryview(w), memoryview(f), memoryview(a)
            x0, par = x0.tolist(), par.tolist()
        n_sub, euler = self._n_substeps(motion.dt), self.method == "euler"
        conflict, _ = _svc_simulate(w, f, a, x0, motion.dt, n_sub, euler, par)
        return conflict

    def drive(self, motion: Motion) -> np.ndarray:
        return np.linalg.norm(self.conflict(motion), axis=1)


def svc_bos1998(tau: float = 5.0, kvc: float = 5.0) -> SVC6DoF:
    """Bos and Bles (1998) conflict stage: integral vertical-conflict feedback only.

    The conflict responds to specific force as ``s / (tau s^2 + s + K)``, a
    resonance at ``sqrt(K / tau) / (2 pi)`` = 0.16 Hz for the defaults.
    """
    return SVC6DoF(
        ka=0.0,
        kw=0.0,
        kwc=1.0,
        kac=0.0,
        kvc=kvc,
        tau=tau,
        scc_adaptation=False,
        use_rotation=False,
    )
