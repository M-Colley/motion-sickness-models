"""Analytic and cross-model checks for the model presets."""

import numpy as np
import pytest

import msmodels as ms
from msmodels.__main__ import main
from msmodels.accumulators import EnergyDose, HillLag2, LeakyDose, OmanHill, OmanPower
from msmodels.drives import AccelerationEnvelope
from msmodels.models.mccauley import mccauley_msi

ACCUMULATORS = [EnergyDose(), LeakyDose(), HillLag2(), OmanHill(), OmanPower()]


@pytest.mark.parametrize("freq", [0.05, 0.1, 0.159, 0.3, 0.6])
def test_bos1998_conflict_transfer_function(freq):
    """Conflict amplitude equals |s / (tau s^2 + s + K)| for vertical oscillation."""
    tau, k = 5.0, 5.0
    m = ms.synth.sinusoid(50.0, 400.0, freq, peak=1.0, axis="z")
    drive = ms.get_model("svc_bos1998_msi").drive_stage.drive(m)
    w = 2.0 * np.pi * freq
    theory = abs(1j * w / (k - tau * w**2 + 1j * w))
    last_cycles = drive[-int(50.0 / freq * 3) :]
    assert last_cycles.max() == pytest.approx(theory, rel=2e-3)


def test_in3_conflict_transfer_function():
    """Integral acceleration feedback adds damping: s / (tau s^2 + (1 + Kac tau) s + Kvc)."""
    stage = ms.get_model("svc6dof_in3_msi").drive_stage
    freq = 0.2
    m = ms.synth.sinusoid(50.0, 400.0, freq, peak=1.0, axis="z")
    # Ka scales the actual acceleration into the internal model; remove it for the check.
    drive = stage.with_params(ka=0.0).drive(m)
    w = 2.0 * np.pi * freq
    theory = abs(1j * w / (stage.kvc - stage.tau * w**2 + 1j * w * (1 + stage.kac * stage.tau)))
    assert drive[-750:].max() == pytest.approx(theory, rel=2e-3)


def test_in1_conflict_transfer_function():
    """Proportional acceleration feedback: s / ((1 + Kac) tau s^2 + s + Kvc)."""
    stage = ms.get_model("svc6dof_in1_msi").drive_stage
    freq = 0.3
    m = ms.synth.sinusoid(50.0, 400.0, freq, peak=1.0, axis="x")
    drive = stage.with_params(ka=0.0).drive(m)
    w = 2.0 * np.pi * freq
    theory = abs(1j * w / (stage.kvc - (1 + stage.kac) * stage.tau * w**2 + 1j * w))
    assert drive[-500:].max() == pytest.approx(theory, rel=5e-3)


def test_oman_power_steady_state():
    acc = OmanPower(k1=70.8, k2=1.0, tau1=66.2, tau2=502.4, p=0.4)
    y, _ = acc.run(np.full(200_000, 1.0), 10.0)
    assert y[-1] == pytest.approx((70.8 + 1.0) ** 0.4, rel=1e-6)
    acc = OmanPower(k1=18.0, k2=90.0, tau1=60.0, tau2=420.0, p=0.4)
    y, _ = acc.run(np.full(200_000, 0.2), 10.0)
    assert y[-1] == pytest.approx((90.0 * 0.2 + 18.0 * 90.0 * 0.04) ** 0.4, rel=1e-6)


def test_oman_power_hypersensitivity():
    """After a rest the second exposure reaches a given level faster than the first."""
    fs = 1.0
    drive = np.concatenate([np.ones(1200), np.zeros(600), np.ones(1200)])
    y, _ = OmanPower().run(drive, fs)
    level = 0.8 * y[1199]
    t_first = np.argmax(y[:1200] >= level)
    t_second = np.argmax(y[1800:] >= level)
    assert y[1799] < y[1199]  # recovery during the rest
    assert t_second < 0.6 * t_first


def test_oman_hill_saturates_at_one_plus_k():
    acc = OmanHill()
    y, _ = acc.run(np.full(100_000, 1e3), 1.0)
    assert y[-1] == pytest.approx(1.0 + acc.k, rel=1e-3)


def test_oman_hill_bounds_follow_inoue2025_table2():
    """Search ranges of the paper, zero floors raised for log-scale fits, beta1 below beta2."""
    specs = {s.name: s for s in OmanHill().param_specs()}
    assert specs["b"].bounds == (1e-3, 50.0)
    assert specs["beta1"].bounds == (1.0, 1000.0)
    assert specs["beta2"].bounds == (1.0, 7200.0)
    assert specs["k"].bounds == (0.1, 10.0)
    assert specs["beta1"].below == "beta2"
    assert all(s.below is None for name, s in specs.items() if name != "beta1")


@pytest.mark.parametrize("acc", ACCUMULATORS, ids=lambda a: type(a).__name__)
def test_order_constraints_are_consistent(acc):
    """``below`` names a parameter of the same stage and kind, and the defaults obey it."""
    specs = {s.name: s for s in acc.param_specs()}
    for s in specs.values():
        if s.below is None:
            continue
        upper = specs[s.below]
        assert (upper.unit, upper.log) == (s.unit, s.log)
        assert s.value <= upper.value
        assert s.bounds[0] <= upper.bounds[0] and s.bounds[1] <= upper.bounds[1]


def test_oman_power_bounds_follow_inoue2025_table2():
    """OmanAP search ranges of the paper, zero floors raised for log-scale fits, tau1 below tau2."""
    specs = {s.name: s for s in OmanPower().param_specs()}
    assert specs["k1"].bounds == (1e-2, 200.0)
    assert specs["k2"].bounds == (1e-3, 1e3)
    assert specs["tau1"].bounds == (1.0, 1000.0)
    assert specs["tau2"].bounds == (1.0, 7200.0)
    assert specs["p"].bounds == (0.1, 5.0)
    assert specs["tau1"].below == "tau2"
    assert all(s.below is None for name, s in specs.items() if name != "tau1")


@pytest.mark.parametrize(
    ("name", "lower", "upper"),
    [
        ("svc6dof_in1_omanhill_misc", "acc.beta1", "acc.beta2"),
        ("oman_irmak2022_misc", "acc.tau1", "acc.tau2"),
        ("svc_kotian2025_am0_misc", "acc.tau1", "acc.tau2"),
    ],
)
def test_model_param_specs_prefix_order_constraints(name, lower, upper):
    specs = {s.name: s for s in ms.get_model(name).param_specs()}
    assert specs[lower].below == upper
    assert specs[upper].below is None


def test_leaky_dose_recovers_with_tau():
    acc = LeakyDose(gain=1.0, tau=100.0)
    drive = np.concatenate([np.ones(15000), np.zeros(1000)])
    y, _ = acc.run(drive, 10.0)
    assert y[14999] == pytest.approx(100.0, rel=1e-3)
    assert y[-1] == pytest.approx(y[14999] * np.exp(-1.0), rel=1e-2)


def test_envelope_of_sinusoid_is_its_amplitude():
    m = ms.synth.sinusoid(20.0, 120.0, 0.3, peak=2.5, axis="x")
    env = AccelerationEnvelope().drive(m)
    assert np.mean(env[-600:]) == pytest.approx(2.5, rel=0.02)


@pytest.mark.parametrize("acc", ACCUMULATORS, ids=lambda a: type(a).__name__)
def test_chunked_run_equals_single_run(acc):
    rng = np.random.default_rng(0)
    drive = np.abs(rng.standard_normal(4000))
    full, _ = acc.run(drive, 10.0)
    first, state = acc.run(drive[:1500], 10.0)
    second, _ = acc.run(drive[1500:], 10.0, state)
    assert np.allclose(np.concatenate([first, second]), full, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", ["oman_irmak2022_misc", "netdose_forstberg2000"])
def test_whole_drive_accumulated_in_chunks_equals_predict(name):
    """The order that the README gives: one drive signal, then chunks with one state."""
    model = ms.get_model(name)
    m = ms.synth.urban_drive(10.0, 300.0, seed=1)
    drive, state, chunks = model.drive_stage.drive(m), None, []
    for i in range(0, m.n, 7):
        y, state = model.accumulator.run(drive[i : i + 7], m.fs, state)
        chunks.append(y)
    assert np.array_equal(np.concatenate(chunks), model.predict(m).sickness)


def test_mccauley_surface_agrees_with_iso_dose():
    """Two independent descriptions of the same HFR data agree near the sensitive band."""
    iso = ms.get_model("iso2631_msdv_z")
    for freq in (0.167, 0.2):
        for rms in np.linspace(0.5, 2.0, 16):
            m = ms.synth.sinusoid(10.0, 7200.0, freq, rms=rms, axis="z")
            mc = float(mccauley_msi(freq, rms / ms.G0, 120.0))
            assert abs(mc - iso.predict(m).final) < 7.0


def test_mccauley_peaks_near_one_sixth_hertz():
    freqs = np.linspace(0.08, 0.5, 200)
    msi = [float(mccauley_msi(f, 0.2, 120.0)) for f in freqs]
    assert 0.14 < freqs[int(np.argmax(msi))] < 0.19


def test_mccauley_predict_requires_vertical_sinusoid():
    model = ms.get_model("mccauley1976_msi")
    pred = model.predict(ms.synth.sinusoid(1.0, 7200.0, 0.2, rms=2.0, axis="z"))
    assert 50.0 < pred.final < 70.0
    with pytest.raises(ValueError):
        model.predict(ms.synth.urban_drive(10.0, 60.0, seed=0))


@pytest.mark.parametrize("name", [n for n in ms.model_names() if n != "mccauley1976_msi"])
def test_every_preset_runs_on_a_journey(name):
    journey = ms.synth.urban_drive(20.0, 600.0, seed=5)
    model = ms.get_model(name)
    pred = model.predict(journey)
    assert pred.sickness.shape == (journey.n,)
    assert np.all(np.isfinite(pred.sickness))
    assert np.all(pred.sickness >= -1e-9)
    assert np.all(pred.drive >= 0.0)
    specs = {s.name: s for s in model.param_specs()}
    for spec in specs.values():
        lo, hi = spec.bounds
        assert lo <= spec.value <= hi, f"{name}.{spec.name} outside its bounds"
        if spec.below is not None:
            assert spec.value <= specs[spec.below].value, f"{name}.{spec.name} above {spec.below}"


def test_with_params_roundtrip():
    model = ms.get_model("svc6dof_in1_omanhill_misc")
    changed = model.with_params(**{"acc.k": 3.0, "drive__tau": 4.0})
    assert changed.accumulator.k == 3.0
    assert changed.drive_stage.tau == 4.0
    assert model.accumulator.k == 5.97
    with pytest.raises(KeyError):
        model.with_params(k=1.0)


def test_list_models_metadata():
    infos = {i.name: i for i in ms.list_models()}
    assert infos["iso2631_msdv_z"].status == "verified"
    assert infos["svc6dof_in1_msi"].requires == ("acc", "gravity", "gyro")
    assert all(i.references for i in infos.values())


def test_command_line_prints_every_source(capsys):
    """The README sends readers to ``python -m msmodels`` for the publications to cite."""
    main([])
    printed = capsys.readouterr().out
    for info in ms.list_models():
        assert info.name in printed
        assert all(reference in printed for reference in info.references)


@pytest.mark.parametrize("acc", ACCUMULATORS, ids=lambda a: type(a).__name__)
def test_batched_run_equals_row_by_row(acc):
    rng = np.random.default_rng(1)
    drive = np.abs(rng.standard_normal((3, 500)))
    batch, _ = acc.run(drive, 10.0)
    for i in range(3):
        single, _ = acc.run(drive[i], 10.0)
        assert np.allclose(batch[i], single, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("acc", ACCUMULATORS, ids=lambda a: type(a).__name__)
def test_repeated_runs_are_identical(acc):
    """Filter designs are cached. A run must not change what the next run gets."""
    drive = np.abs(np.random.default_rng(2).standard_normal(300))
    first, _ = acc.run(drive, 1.0)
    second, _ = acc.run(drive, 1.0)
    assert np.array_equal(first, second)


@pytest.mark.parametrize("acc", ACCUMULATORS, ids=lambda a: type(a).__name__)
def test_empty_chunk_keeps_the_state(acc):
    """A live loop can deliver a chunk without samples. It must not change the exposure."""
    drive = np.abs(np.random.default_rng(3).standard_normal(400))
    full, _ = acc.run(drive, 10.0)
    before, state = acc.run(drive[:0], 10.0)
    first, state = acc.run(drive[:150], 10.0, state)
    between, state = acc.run(drive[:0], 10.0, state)
    second, _ = acc.run(drive[150:], 10.0, state)
    assert before.shape == between.shape == (0,)
    assert np.allclose(np.concatenate([first, second]), full, rtol=1e-9, atol=1e-12)
    assert acc.run(np.empty((3, 0)), 10.0)[0].shape == (3, 0)


@pytest.mark.parametrize("name", ms.model_names())
def test_empty_record_gives_an_empty_prediction(name):
    record = ms.synth.sinusoid(10.0, 0.0, 0.2, peak=1.0)
    pred = ms.get_model(name).predict(record)
    assert pred.t.shape == pred.sickness.shape == (0,)
