"""Line-by-line NumPy port of the MIT-licensed MATLAB reference code.

Sources (copies of the original files sit next to this module):

* ``wada_in1_msi/``: github.com/wachan459/6DoF-SVC_model-IN1_Vestibular,
  commit ee80347cb688b6e75977c71a3feeafdff402219d
* ``wada_in1_omanhill_misc/``: github.com/wachan459/6DoF-SVC_model_IN1_OmanHILL_MISC,
  commit 546efca4ea1315ffafe4509b9b3d4cd696bbbafc

Copyright (c) 2025, 2026 Takahiro Wada, MIT License.

The port keeps the state layout, the forward-Euler step and the gravity
renormalisation of the originals. It is the oracle for the parity tests of
``msmodels.svc``. It has not been compared with output produced by MATLAB.
Running ``test6dofSVC_IN1_public.m`` in MATLAB and comparing ``MSIfile.dat``
with ``run_msi`` closes that gap.
"""

from __future__ import annotations

import numpy as np

IN1_PARAM = dict(
    Ka=0.1, Kw=0.1, Kwc=10.0, Kvc=5.0, Kac=0.5, taud=7.0, taua=190.0, tau=2.0,
    P=85.0, tauI=720.0, b=0.5,
)  # fmt: skip
OMANHILL_PARAM = dict(
    Ka=0.1, Kw=0.1, Kwc=10.0, Kac=0.5, Kvc=5.0, taud=7.0, tau=2.0,
    P=85.0, b=1.9, beta1=23.9, beta2=277.0, K=5.97,
)  # fmt: skip


def step_in1(x: np.ndarray, u: np.ndarray, dt: float, p: dict) -> np.ndarray:
    """``sixdofSVC_IN1_public.m``: 23 states."""
    x_scc, dotx_scc, v_s, hv_s = x[0:3], x[3:6], x[6:9], x[9:12]
    x_hscc, x_vc, g = x[12:15], x[15:18], x[18:21]
    dot_msi, msi = x[21], x[22]
    omega, f = u[0:3], u[3:6]
    a = f - g

    omega_s = (1 / p["taud"] + 1 / p["taua"]) * dotx_scc + x_scc / p["taud"] / p["taua"] + omega
    a_s = f - v_s
    hf = (1 / (1 + p["Kac"])) * (p["Ka"] * a + p["Kvc"] * x_vc + p["Kac"] * (a_s + hv_s))
    homega_s = (1 / (1 + p["Kwc"])) * (x_hscc + p["Kw"] * omega + p["Kwc"] * omega_s)
    dumm = (np.linalg.norm(v_s - hv_s) / p["b"]) ** 2
    x_h = dumm / (1 + dumm)

    fnc = np.concatenate(
        [
            dotx_scc,
            -(1 / p["taud"] + 1 / p["taua"]) * dotx_scc - x_scc / p["taud"] / p["taua"] - omega,
            (f - v_s) / p["tau"] - np.cross(omega_s, v_s),
            (hf - hv_s) / p["tau"] - np.cross(homega_s, hv_s),
            -x_hscc / p["taud"] - (p["Kw"] * omega + p["Kwc"] * (omega_s - homega_s)) / p["taud"],
            v_s - hv_s,
            -np.cross(omega, g),
            [(-2 * p["tauI"] * dot_msi - msi + p["P"] * x_h) / p["tauI"] / p["tauI"]],
            [dot_msi],
        ]
    )
    xn = x + fnc * dt
    xn[18:21] = xn[18:21] / np.linalg.norm(xn[18:21]) * 9.81
    return xn


def step_omanhill(x: np.ndarray, u: np.ndarray, dt: float, p: dict) -> np.ndarray:
    """``sixdofSVC_IN1_OmanHILL.m``: 22 states."""
    x_scc, v_s, hv_s = x[0:3], x[3:6], x[6:9]
    x_hscc, x_vc, g = x[9:12], x[12:15], x[15:18]
    uf, dotuf, us, dotus = x[18], x[19], x[20], x[21]
    omega, f = u[0:3], u[3:6]
    a = f - g

    omega_s = x_scc + omega
    a_s = f - v_s
    hf = (1 / (1 + p["Kac"])) * (p["Ka"] * a + p["Kvc"] * x_vc + p["Kac"] * (a_s + hv_s))
    homega_s = (1 / (1 + p["Kwc"])) * (x_hscc + p["Kw"] * omega + p["Kwc"] * omega_s)
    dumm = (np.linalg.norm(v_s - hv_s) / p["b"]) ** 2
    x_h = dumm / (1 + dumm)

    fnc = np.concatenate(
        [
            -x_scc / p["taud"] - omega / p["taud"],
            (f - v_s) / p["tau"] - np.cross(omega_s, v_s),
            (hf - hv_s) / p["tau"] - np.cross(homega_s, hv_s),
            -x_hscc / p["taud"] - (p["Kw"] * omega + p["Kwc"] * (omega_s - homega_s)) / p["taud"],
            v_s - hv_s,
            -np.cross(omega, g),
            [dotuf],
            [-2 / p["beta1"] * dotuf - uf / p["beta1"] ** 2 + p["K"] / p["beta1"] ** 2 * x_h * us],
            [dotus],
            [-2 / p["beta2"] * dotus - us / p["beta2"] ** 2 + x_h / p["beta2"] ** 2],
        ]
    )
    xn = x + fnc * dt
    xn[15:18] = xn[15:18] / np.linalg.norm(xn[15:18]) * 9.81
    return xn


def vertical_sinusoid_input(duration: float, dt: float, rms_g: float, freq: float) -> np.ndarray:
    """Input of the reference test scripts: rows of ``[omega, f]``."""
    t = np.arange(0.0, duration + dt / 2, dt)
    u = np.zeros((t.size, 6))
    u[:, 5] = 9.81 + 9.81 * np.sqrt(2) * rms_g * np.sin(2 * np.pi * freq * t)
    return u


def run_msi(u: np.ndarray, dt: float, p: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Main loop of ``test6dofSVC_IN1_public.m``. Returns (conflict norm, MSI)."""
    p = IN1_PARAM if p is None else p
    g0 = np.array([0.0, 0.0, 9.81])
    x = np.concatenate([np.zeros(6), g0, g0, np.zeros(3), g0 / p["Kvc"], g0, [0.0, 0.0]])
    conflict = np.empty(u.shape[0])
    msi = np.empty(u.shape[0])
    for i in range(u.shape[0]):
        x = step_in1(x, u[i], dt, p)
        conflict[i] = np.linalg.norm(x[6:9] - x[9:12])
        msi[i] = x[22]
    return conflict, msi


def run_misc(u: np.ndarray, dt: float, p: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Main loop of ``test6dofSVC_IN1_OmanHILL.m``. Returns (conflict norm, MISC)."""
    p = OMANHILL_PARAM if p is None else p
    g0 = np.array([0.0, 0.0, 9.81])
    x = np.concatenate([np.zeros(3), g0, g0, np.zeros(3), g0 / p["Kvc"], g0, np.zeros(4)])
    conflict = np.empty(u.shape[0])
    misc = np.empty(u.shape[0])
    for i in range(u.shape[0]):
        x = step_omanhill(x, u[i], dt, p)
        conflict[i] = np.linalg.norm(x[3:6] - x[6:9])
        misc[i] = x[18] + x[20]
    return conflict, misc
