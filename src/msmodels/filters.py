"""Linear filters shared by the models.

Every continuous-time filter is defined once as an analog zero-pole-gain triple
and discretised with the bilinear transform. Corner frequencies in this domain
lie below 1 Hz, so frequency warping is negligible at the usual sampling rates
(10 Hz and above). ``frequency_response`` evaluates the analog prototype and is
the reference for unit tests against tabulated standard values.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import signal

ZPK = tuple[np.ndarray, np.ndarray, float]


def _second_order_poles(f0: float, q: float) -> np.ndarray:
    """Poles of ``s^2 + (w0/q) s + w0^2`` for corner ``f0`` in Hz."""
    w0 = 2.0 * np.pi * f0
    return np.roots([1.0, w0 / q, w0**2])


def highpass2_zpk(f0: float, q: float = 1.0 / np.sqrt(2.0)) -> ZPK:
    """Two-pole high-pass with unit gain at high frequency."""
    return np.zeros(2), _second_order_poles(f0, q), 1.0


def lowpass2_zpk(f0: float, q: float = 1.0 / np.sqrt(2.0)) -> ZPK:
    """Two-pole low-pass with unit gain at DC."""
    w0 = 2.0 * np.pi * f0
    return np.array([]), _second_order_poles(f0, q), w0**2


def step2_zpk(f_num: float, q_num: float, f_den: float, q_den: float) -> ZPK:
    """Biquad step ``(s^2 + w5/Q5 s + w5^2) / (s^2 + w6/Q6 s + w6^2)``.

    Unit gain at high frequency and ``(f_num / f_den)^2`` at DC. This is the
    upward-step stage of the ISO 2631-1 weightings.
    """
    return _second_order_poles(f_num, q_num), _second_order_poles(f_den, q_den), 1.0


def cascade(*stages: ZPK) -> ZPK:
    """Multiply transfer functions given as zero-pole-gain triples."""
    z = np.concatenate([np.atleast_1d(s[0]) for s in stages]) if stages else np.array([])
    p = np.concatenate([np.atleast_1d(s[1]) for s in stages]) if stages else np.array([])
    k = float(np.prod([s[2] for s in stages])) if stages else 1.0
    # The standard weightings are cached and shared, so nobody may change them in place.
    z.flags.writeable = p.flags.writeable = False
    return z, p, k


def frequency_response(zpk: ZPK, freq_hz: np.ndarray | float) -> np.ndarray:
    """Complex response of the analog prototype at ``freq_hz``."""
    z, p, k = zpk
    w = 2.0 * np.pi * np.atleast_1d(np.asarray(freq_hz, dtype=float))
    _, h = signal.freqs_zpk(z, p, k, worN=w)
    return h


@lru_cache(maxsize=1024)
def _design(z: tuple[complex, ...], p: tuple[complex, ...], k: float, fs: float) -> np.ndarray:
    zd, pd, kd = signal.bilinear_zpk(np.array(z), np.array(p), k, fs)
    return signal.zpk2sos(zd, pd, kd)


def to_sos(zpk: ZPK, fs: float) -> np.ndarray:
    """Discretise an analog prototype into second-order sections.

    Designs are cached. For a record of a few minutes the design of ``W_f`` takes
    longer than the filtering. The caller gets a copy.
    """
    z, p, k = zpk
    return _design(tuple(np.ravel(z)), tuple(np.ravel(p)), k, fs).copy()


def apply(zpk: ZPK, x: np.ndarray, fs: float, axis: int = 0) -> np.ndarray:
    """Filter ``x`` along ``axis`` from rest (zero initial state)."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:  # scipy cannot filter an empty record
        return x
    return signal.sosfilt(to_sos(zpk, fs), x, axis=axis)


def lowpass1(x: np.ndarray, fs: float, tau: float, axis: int = 0) -> np.ndarray:
    """First-order lag ``1 / (tau s + 1)`` from rest."""
    return apply((np.array([]), np.array([-1.0 / tau]), 1.0 / tau), x, fs, axis=axis)


def lag2(x: np.ndarray, fs: float, tau: float, axis: int = 0) -> np.ndarray:
    """Critically damped second-order lag ``1 / (tau s + 1)^2`` from rest."""
    pole = -1.0 / tau
    return apply((np.array([]), np.array([pole, pole]), 1.0 / tau**2), x, fs, axis=axis)


def hill(x: np.ndarray, b: float, n: float = 2.0) -> np.ndarray:
    """Hill function ``(x/b)^n / (1 + (x/b)^n)`` for non-negative ``x``."""
    r = (np.abs(np.asarray(x, dtype=float)) / b) ** n
    return r / (1.0 + r)


# ---------------------------------------------------------------------------
# Standardised frequency weightings
# ---------------------------------------------------------------------------

_BUTTER_Q = 1.0 / np.sqrt(2.0)


@lru_cache(maxsize=1)
def iso2631_wf_zpk() -> ZPK:
    """ISO 2631-1:1997 motion sickness weighting ``W_f`` (vertical, z axis).

    Band limits f1 = 0.08 Hz and f2 = 0.63 Hz (Butterworth, Q = 1/sqrt 2),
    acceleration-velocity transition f3 = infinity, f4 = 0.25 Hz, Q4 = 0.86, and
    upward step f5 = 0.0625 Hz, Q5 = 0.80, f6 = 0.1 Hz, Q6 = 0.80 (ISO 2631-1,
    Annex A, Tables A.1 and A.2). BS 6841:1987 specifies the same weighting.
    """
    return cascade(
        highpass2_zpk(0.08, _BUTTER_Q),
        lowpass2_zpk(0.63, _BUTTER_Q),
        lowpass2_zpk(0.25, 0.86),
        step2_zpk(0.0625, 0.80, 0.1, 0.80),
    )


@lru_cache(maxsize=1)
def donohew2004_lateral_zpk() -> ZPK:
    """Realisation of the lateral weighting described by Donohew and Griffin (2004).

    The paper describes an acceleration weighting that is flat from 0.0315 to
    0.25 Hz and falls at 12 dB per octave from 0.25 to 0.8 Hz. This function
    realises that asymptotic description with a two-pole Butterworth low-pass
    at 0.25 Hz and a two-pole Butterworth high-pass at 0.02 Hz. The closed
    form of the original authors was not available, so the corner sharpness
    and the lower band limit are implementation choices.
    """
    return cascade(highpass2_zpk(0.02, _BUTTER_Q), lowpass2_zpk(0.25, _BUTTER_Q))


WEIGHTINGS = {"Wf": iso2631_wf_zpk, "Wlat": donohew2004_lateral_zpk}


def weighting(name: str) -> ZPK:
    """Return a named standard frequency weighting as an analog prototype."""
    try:
        return WEIGHTINGS[name]()
    except KeyError as err:
        raise KeyError(f"unknown weighting {name!r}; known: {sorted(WEIGHTINGS)}") from err
