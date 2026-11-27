"""Parity of ``msmodels.svc`` with the port of the MATLAB reference code."""

import sys
from pathlib import Path

import numpy as np
import pytest

import msmodels as ms
from msmodels.motion import Motion

sys.path.insert(0, str(Path(__file__).parent / "reference"))
import wada_port

DT = 0.01
DURATION = 300.0
RMS_G, FREQ = 0.234, 0.2


def _motion(u: np.ndarray) -> Motion:
    """Reference input ``[omega, f]`` as a Motion record with 9.81 m/s^2 gravity."""
    gravity = np.tile([0.0, 0.0, -9.81], (u.shape[0], 1))
    return Motion.from_specific_force(1.0 / DT, u[:, 3:6], u[:, 0:3], gravity=gravity)


@pytest.fixture(scope="module")
def u() -> np.ndarray:
    return wada_port.vertical_sinusoid_input(DURATION, DT, RMS_G, FREQ)


def test_in1_msi_euler_matches_reference(u):
    conflict_ref, msi_ref = wada_port.run_msi(u, DT)
    model = ms.get_model("svc6dof_in1_msi")
    euler = ms.SicknessModel(
        name="in1_euler",
        drive_stage=type(model.drive_stage)(method="euler", max_step=DT),
        accumulator=model.accumulator,
    )
    pred = euler.predict(_motion(u))
    # Same Euler scheme: the conflict agrees to rounding. The reference stores
    # the state after each step, the library the state at each sample time.
    assert np.allclose(pred.drive[1:], conflict_ref[:-1], rtol=1e-9, atol=1e-9)
    # The reference integrates the accumulation with Euler, the library with
    # the bilinear transform. Both discretise a 720 s lag at 100 Hz.
    assert pred.final == pytest.approx(msi_ref[-1], rel=2e-3)


def test_euler_reference_overestimates_resonant_conflict(u):
    """Forward Euler at 100 Hz inflates the conflict at the 0.2 Hz resonance.

    The vertical-estimate loop is lightly damped near 0.2 Hz, and forward Euler
    removes damping in proportion to the step. The reference scheme therefore
    reads about 5 % above the converged solution of the same equations.
    """
    conflict_ref, _ = wada_port.run_msi(u, DT)
    stage = ms.get_model("svc6dof_in1_msi").drive_stage
    rk4 = stage.drive(_motion(u))
    fine = type(stage)(max_step=0.001).drive(_motion(u))
    steady = slice(int(60 / DT), None)
    assert np.abs(rk4[steady] - fine[steady]).max() < 1e-6 * fine[steady].max()
    ratio = conflict_ref[steady].max() / rk4[steady].max()
    assert 1.04 < ratio < 1.06


def test_in1_omanhill_misc_matches_reference(u):
    conflict_ref, misc_ref = wada_port.run_misc(u, DT)
    model = ms.get_model("svc6dof_in1_omanhill_misc")
    euler = ms.SicknessModel(
        name="omanhill_euler",
        drive_stage=type(model.drive_stage)(scc_adaptation=False, method="euler", max_step=DT),
        accumulator=model.accumulator,
    )
    pred = euler.predict(_motion(u))
    assert np.allclose(pred.drive[1:], conflict_ref[:-1], rtol=1e-9, atol=1e-9)
    assert pred.final == pytest.approx(misc_ref[-1], rel=5e-3)
    assert pred.scale is ms.Scale.MISC


def test_stationary_body_has_no_conflict():
    n = 2000
    m = Motion(fs=100.0, acc=np.zeros((n, 3)))
    drive = ms.get_model("svc6dof_in1_msi").drive_stage.drive(m)
    assert np.max(np.abs(drive)) < 1e-9


def test_sample_rate_independence():
    """A 10 Hz record gives the same conflict as a 100 Hz record."""
    lo = ms.synth.sinusoid(10.0, 300.0, 0.2, rms=2.0, axis="x")
    hi = ms.synth.sinusoid(100.0, 300.0, 0.2, rms=2.0, axis="x")
    stage = ms.get_model("svc6dof_in1_msi").drive_stage
    d_lo, d_hi = stage.drive(lo), stage.drive(hi)[::10]
    steady = slice(1000, None)
    assert np.sqrt(np.mean((d_lo[steady] - d_hi[steady]) ** 2)) < 0.03 * d_hi[steady].max()
