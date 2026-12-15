"""Fracture pressure from overburden and pore pressure.

A hydraulic fracture opens against the least principal stress. In a relaxed
basin that is horizontal, and the standard estimates write it as the pore
pressure plus a fraction ``K`` of the vertical effective stress:

``P_frac = K * (S - Pp) + Pp``

with S the overburden and Pp the pore pressure. The methods differ in ``K``,
the effective stress ratio:

- Hubbert and Willis (1957): between 1/3 and 1/2 in normally faulted basins.
- Matthews and Kelly (1967): the "matrix stress coefficient", calibrated to
  leak-off tests as a function of depth.
- Eaton (1969): ``K = v / (1 - v)`` from Poisson's ratio ``v``, the
  uniaxial-strain result.

``K`` is calibrated to leak-off tests wherever they exist
(:func:`stress_ratio_from_leak_off`): the value that makes the equation
return the measured leak-off pressure.

References
----------
Eaton, B.A. (1969). Fracture gradient prediction and its application in
oilfield operations. *Journal of Petroleum Technology* 21(10), 1353-1360.

Hubbert, M.K. and Willis, D.G. (1957). Mechanics of hydraulic fracturing.
*Transactions of the AIME* 210, 153-168.

Matthews, W.R. and Kelly, J. (1967). How to predict formation pressure and
fracture gradient from electric and sonic logs. *Oil and Gas Journal* 65(8),
92-106.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

#: Effective stress ratio range of Hubbert and Willis (1957) for normally faulted basins.
HUBBERT_WILLIS_STRESS_RATIOS: Tuple[float, float] = (1.0 / 3.0, 0.5)


def _values(data: Any) -> np.ndarray:
    return np.asarray(getattr(data, "data", data), dtype=float)


def stress_ratio_from_poisson(poisson_ratio: Any) -> Any:
    """Effective stress ratio ``K = v / (1 - v)`` of Eaton (1969).

    ``poisson_ratio`` is the static Poisson's ratio of the rock, between 0
    and 0.5; values outside give NaN.
    """
    poisson = _values(poisson_ratio)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where((poisson >= 0) & (poisson < 0.5), poisson / (1.0 - poisson), np.nan)
    return float(ratio) if ratio.ndim == 0 else ratio


def fracture_pressure(
    overburden: Any,
    pore_pressure: Any,
    *,
    stress_ratio: Optional[Any] = None,
    poisson_ratio: Optional[Any] = None,
) -> Any:
    """Fracture pressure ``K * (S - Pp) + Pp``, in the unit of the inputs.

    Parameters
    ----------
    overburden, pore_pressure : array-like
        Vertical stress and pore pressure, in the same pressure unit.
    stress_ratio : float or array-like, optional
        Effective stress ratio ``K``: a number, or one value per sample for
        a ratio that changes with depth (Matthews and Kelly, 1967).
    poisson_ratio : float or array-like, optional
        Poisson's ratio, used as ``K = v / (1 - v)`` (Eaton, 1969). Give
        this or ``stress_ratio``.

    Returns
    -------
    numpy.ndarray or float
        NaN where an input is missing or the pore pressure exceeds the
        overburden.
    """
    if (stress_ratio is None) == (poisson_ratio is None):
        raise ValueError("Give stress_ratio or poisson_ratio (one of them)")
    if stress_ratio is not None:
        ratio = _values(stress_ratio)
    else:
        ratio = np.asarray(stress_ratio_from_poisson(_values(poisson_ratio)), dtype=float)
    given = np.atleast_1d(ratio)[np.isfinite(np.atleast_1d(ratio))]
    if np.any(given <= 0) or np.any(given > 1.5):
        raise ValueError("The effective stress ratio must be above 0 and no more than 1.5")
    stress = _values(overburden)
    pressure = _values(pore_pressure)
    with np.errstate(invalid="ignore"):
        result = np.where(pressure <= stress, ratio * (stress - pressure) + pressure, np.nan)
    return float(result) if result.ndim == 0 else result


def stress_ratio_from_leak_off(leak_off_pressure: Any, overburden: Any, pore_pressure: Any) -> Any:
    """Effective stress ratio ``K`` that reproduces leak-off pressures.

    ``K = (P_lot - Pp) / (S - Pp)``, with the overburden and pore pressure
    at each test depth and all three in the same pressure unit. A leak-off
    pressure is an upper estimate of the least stress; an extended leak-off
    test's closure pressure is closer to it.

    Returns
    -------
    numpy.ndarray or float
        One ratio per test; NaN where the pore pressure is not below the
        overburden.
    """
    leak_off = _values(leak_off_pressure)
    stress = _values(overburden)
    pressure = _values(pore_pressure)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(stress > pressure, (leak_off - pressure) / (stress - pressure), np.nan)
    return float(ratio) if ratio.ndim == 0 else ratio


__all__ = [
    "HUBBERT_WILLIS_STRESS_RATIOS",
    "fracture_pressure",
    "stress_ratio_from_leak_off",
    "stress_ratio_from_poisson",
]
