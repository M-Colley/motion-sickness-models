"""Optional just-in-time compilation.

The nonlinear perception models integrate a small ODE at every sample. With
numba installed (``pip install motion-sickness-models[fast]``) the loops are
compiled and run about three orders of magnitude faster. Without it the same
code runs in the interpreter and gives identical results.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

try:
    from numba import njit as _njit

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - exercised only without numba
    HAVE_NUMBA = False


def njit(func: Callable[..., Any]) -> Callable[..., Any]:
    """Compile ``func`` in nopython mode when numba is available."""
    if HAVE_NUMBA:
        return _njit(cache=True)(func)
    return func
