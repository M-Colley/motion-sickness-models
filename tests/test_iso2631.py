"""ISO 2631-1 W_f weighting and MSDV."""

import numpy as np
import pytest

import msmodels as ms
from msmodels import filters
from msmodels.models.iso2631 import msdv

# ISO 2631-1:1997 Table 3, W_f factors x 1000 at nominal one-third-octave
# centre frequencies. The values were transcribed without access to the
# standard document and agree with a table computed independently from the
# filter constants in Rimell and Mansfield (2007).
WF_TABLE = {
    0.02: 24.2,
    0.025: 37.7,
    0.0315: 59.7,
    0.04: 97.1,
    0.05: 157.0,
    0.063: 267.0,
    0.08: 461.0,
    0.1: 695.0,
    0.125: 895.0,
    0.16: 1006.0,
    0.2: 992.0,
    0.25: 854.0,
    0.315: 619.0,
    0.4: 384.0,
    0.5: 224.0,
    0.63: 116.0,
    0.8: 53.0,
    1.0: 23.5,
    1.25: 9.98,
    1.6: 3.77,
    2.0: 1.55,
    2.5: 0.64,
    3.15: 0.25,
    4.0: 0.097,
}


def test_wf_matches_iso_table():
    """The analog prototype reproduces all 24 tabulated factors at the nominal band centres."""
    nominal = np.array(list(WF_TABLE))
    ref = np.array(list(WF_TABLE.values()))
    calc = np.abs(filters.frequency_response(filters.iso2631_wf_zpk(), nominal)) * 1000.0
    rel = np.abs(calc / ref - 1.0)
    # The table is rounded to three significant digits.
    assert rel.max() < 0.012
    assert np.median(rel) < 0.002


def test_wf_peak_location():
    f = np.linspace(0.05, 0.6, 2000)
    h = np.abs(filters.frequency_response(filters.iso2631_wf_zpk(), f))
    assert 0.15 < f[np.argmax(h)] < 0.19


def test_digital_filter_matches_analog_prototype():
    fs, freq, rms = 20.0, 0.2, 1.0
    m = ms.synth.sinusoid(fs, 600.0, freq, rms=rms)
    aw = filters.apply(filters.iso2631_wf_zpk(), m.acc[:, 2], fs)
    steady = aw[int(300 * fs) :]
    gain = np.abs(filters.frequency_response(filters.iso2631_wf_zpk(), freq))[0]
    assert np.sqrt(np.mean(steady**2)) == pytest.approx(gain * rms, rel=5e-3)


def test_drive_stage_designs_its_filter_once(monkeypatch):
    """Closed-loop studies run the same drive stage once per trial. The design is the slow part."""
    designs = []
    zpk2sos = filters.signal.zpk2sos
    monkeypatch.setattr(filters.signal, "zpk2sos", lambda *a: designs.append(a) or zpk2sos(*a))
    m = ms.synth.sinusoid(11.7, 60.0, 0.2, rms=1.0)
    stage = ms.get_model("iso2631_msdv_z").drive_stage
    first, second = stage.drive(m), stage.drive(m)
    assert len(designs) == 1
    assert np.array_equal(first, second)


def test_cached_filters_are_safe_from_the_caller():
    zpk = filters.iso2631_wf_zpk()
    sos = filters.to_sos(zpk, 10.0)
    expected = sos.copy()
    sos[:] = 0.0
    assert np.array_equal(filters.to_sos(zpk, 10.0), expected)
    with pytest.raises(ValueError, match="read-only"):
        zpk[1][0] = 0.0


def test_msdv_of_stationary_sinusoid():
    # MSDV = a_w,rms * sqrt(T) for stationary motion (ISO 2631-1, 9.2).
    fs, freq, rms, dur = 10.0, 0.2, 1.0, 3600.0
    m = ms.synth.sinusoid(fs, dur, freq, rms=rms)
    gain = np.abs(filters.frequency_response(filters.iso2631_wf_zpk(), freq))[0]
    assert msdv(m) == pytest.approx(gain * rms * np.sqrt(dur), rel=1e-2)


def test_vomiting_incidence_uses_km():
    m = ms.synth.sinusoid(10.0, 3600.0, 0.2, rms=1.0)
    pred = ms.get_model("iso2631_msdv_z").predict(m)
    assert pred.scale is ms.Scale.MSI
    assert pred.final == pytest.approx(msdv(m) / 3.0, rel=1e-9)


def test_msdv_ignores_horizontal_axes_by_default():
    m = ms.synth.sinusoid(10.0, 600.0, 0.2, rms=1.0, axis="y")
    assert msdv(m) == pytest.approx(0.0, abs=1e-12)
    assert msdv(m, axes="xyz") > 1.0


def test_accumulator_state_continuation():
    m = ms.synth.sinusoid(10.0, 1200.0, 0.2, rms=1.0)
    model = ms.get_model("iso2631_msdv_z")
    d = model.drive_stage.drive(m)
    full, _ = model.accumulator.run(d, m.fs)
    first, state = model.accumulator.run(d[:6000], m.fs)
    second, _ = model.accumulator.run(d[6000:], m.fs, state)
    assert np.allclose(np.concatenate([first, second]), full)
