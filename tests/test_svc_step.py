"""Integration step of the 6DoF-SVC perception model."""

import numpy as np
import pytest

import msmodels as ms
from msmodels import svc
from msmodels.motion import Motion


def _motion(fs: float) -> Motion:
    """Slow lateral and yaw motion that 10 Hz sampling still resolves."""
    t = np.arange(round(30.0 * fs)) / fs
    return Motion.from_axes(
        fs, ay=2.0 * np.sin(2.0 * np.pi * 0.2 * t), wz=0.3 * np.sin(2.0 * np.pi * 0.15 * t)
    )


@pytest.mark.parametrize("fs", [10.0, 20.0])
@pytest.mark.parametrize("gain", ["kwc", "kac"])
@pytest.mark.parametrize("name", ["svc6dof_in3_msi", "svc_kotian2025_am0_misc"])
def test_large_integral_gain_stays_stable(name, gain, fs):
    model = ms.get_model(name)
    stage = model.drive_stage.with_params(**{gain: 100.0})
    model = ms.SicknessModel(name=name, drive_stage=stage, accumulator=model.accumulator)
    fine = model.predict(_motion(400.0)).final
    assert model.predict(_motion(fs)).final == pytest.approx(fine, rel=0.02)


@pytest.mark.parametrize(
    "name",
    [
        "svc6dof_in1_msi",
        "svc6dof_in1_omanhill_misc",
        "svc6dof_in3_msi",
        "svc_kotian2025_am0_misc",
        "svc_bos1998_msi",
    ],
)
def test_preset_step_is_set_by_max_step(name):
    """The default gains are slow enough for the 50 ms step: 2, 1 and 1 substeps."""
    stage = ms.get_model(name).drive_stage
    assert [stage._n_substeps(1.0 / fs) for fs in (10.0, 50.0, 100.0)] == [2, 1, 1]


@pytest.mark.parametrize("integral", [False, True])
def test_compiled_and_interpreted_kernels_agree(integral, monkeypatch):
    stage = svc.SVC6DoF(kwc=100.0, kac=100.0, integral_a=integral, integral_w=integral)
    compiled = stage.conflict(_motion(10.0))
    for name in ("_svc_rhs", "_svc_simulate"):
        kernel = getattr(svc, name)
        monkeypatch.setattr(svc, name, getattr(kernel, "py_func", kernel))
    monkeypatch.setattr(svc, "HAVE_NUMBA", False)
    interpreted = stage.conflict(_motion(10.0))
    assert np.isfinite(compiled).all()
    np.testing.assert_allclose(compiled, interpreted, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kvc", [25.0, 50.0, 100.0])
def test_euler_is_stable_below_the_documented_step(kvc):
    """With the default ``max_step`` the Euler conflict of these gains grows without limit."""
    m = _motion(20.0)
    exact = svc.SVC6DoF(kvc=kvc).conflict(m)
    euler = svc.SVC6DoF(kvc=kvc, method="euler", max_step=0.9 / kvc).conflict(m)
    assert np.max(np.abs(euler)) < 1.5 * np.max(np.abs(exact))


@pytest.mark.parametrize("method", ["rk4", "euler"])
def test_interpreter_works_on_python_floats(method, monkeypatch):
    """NumPy scalars give the same bits and make the interpreted kernel four times slower."""
    simulate, rhs = (getattr(k, "py_func", k) for k in (svc._svc_simulate, svc._svc_rhs))
    kinds = set()

    def spy(x, w, f, a, par, dx):
        kinds.update(type(v) for vector in (x, w, f, a, par) for v in vector)
        rhs(x, w, f, a, par, dx)

    monkeypatch.setattr(svc, "_svc_simulate", simulate)
    monkeypatch.setattr(svc, "_svc_rhs", spy)
    stage = svc.SVC6DoF(method=method)
    monkeypatch.setattr(svc, "HAVE_NUMBA", False)
    on_floats = stage.conflict(_motion(10.0))
    assert kinds == {float}
    monkeypatch.setattr(svc, "HAVE_NUMBA", True)
    on_arrays = stage.conflict(_motion(10.0))
    assert np.array_equal(on_floats, on_arrays)
