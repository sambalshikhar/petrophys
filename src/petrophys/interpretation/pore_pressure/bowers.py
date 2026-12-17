"""Pore pressure from sonic velocity by Bowers' effective-stress method.

Bowers (1995) relates the velocity of shale to the vertical effective stress
``sigma = S - Pp`` on two curves.

**Loading (virgin) curve**, followed while the effective stress has only
increased, as in normal compaction and under-compaction:

``V = V0 + A * sigma**B``

with V in ft/s, ``sigma`` in psi and ``V0`` the velocity of unconsolidated,
fluid-saturated sediment at the mudline, about 5000 ft/s.

**Unloading curve**, followed where the effective stress has been reduced
after the rock compacted, as by fluid expansion or lateral transfer. The
velocity then stays high for its effective stress:

``V = V0 + A * (sigma_max * (sigma / sigma_max)**(1 / U))**B``

where ``sigma_max = ((V_max - V0) / A)**(1 / B)`` is the effective stress at
the onset of unloading, at velocity ``V_max``, and ``U`` measures how
plastic the sediment is (1 gives the loading curve). Pore pressure is the
overburden less the effective stress.

The unloading curve holds inside the velocity reversal only: the shale
below the depth where the velocity reached ``V_max``. Shale above it that
is slower than ``V_max`` is slower because it is shallower and less
compacted, and stays on the loading curve. The functions therefore take the
unloaded samples as a mask (``unloading=``).

``A`` and ``B`` are fitted to a normally pressured shale section of the same
basin (:func:`fit_bowers`); Bowers' Gulf Coast example has ``A = 4.4567``,
``B = 0.8168`` and ``U = 3.13``. Unloading is to be diagnosed, not assumed:
a velocity reversal without a density reversal points to it.

References
----------
Bowers, G.L. (1995). Pore pressure estimation from velocity data: accounting
for overpressure mechanisms besides undercompaction. *SPE Drilling &
Completion* 10(2), 89-95.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from petrophys._internal.advice import Advice

#: psi per pressure unit.
_PSI_PER = {"psi": 1.0, "bar": 14.503774, "kPa": 0.14503774, "MPa": 145.03774}

#: Loading-curve ``(A, B)`` and unloading ``U`` of Bowers' (1995) Gulf Coast example (ft/s, psi).
BOWERS_GULF_COAST = {"a": 4.4567, "b": 0.8168, "u": 3.13}

#: Velocity of unconsolidated, fluid-saturated sediment at the mudline, ft/s (Bowers, 1995).
BOWERS_MUDLINE_VELOCITY_FT_S = 5000.0


def _values(data: Any) -> np.ndarray:
    return np.asarray(getattr(data, "data", data), dtype=float)


def _psi(pressure_unit: str) -> float:
    if pressure_unit not in _PSI_PER:
        raise ValueError("pressure_unit must be 'bar', 'psi', 'kPa' or 'MPa'")
    return _PSI_PER[pressure_unit]


def _velocity_ft_s(slowness_us_per_ft: Any) -> np.ndarray:
    slowness = _values(slowness_us_per_ft)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(slowness > 0, 1.0e6 / slowness, np.nan)


def _coefficients(a: float, b: float, v0_ft_s: float) -> Tuple[float, float, float]:
    a, b, v0_ft_s = float(a), float(b), float(v0_ft_s)
    if not (a > 0 and b > 0):
        raise ValueError("a and b must be positive")
    if not v0_ft_s > 0:
        raise ValueError("v0_ft_s must be a positive velocity in ft/s")
    return a, b, v0_ft_s


def bowers_effective_stress(
    slowness_us_per_ft: Any,
    *,
    a: float,
    b: float,
    v0_ft_s: float = BOWERS_MUDLINE_VELOCITY_FT_S,
    v_max_ft_s: Optional[float] = None,
    u: Optional[float] = None,
    unloading: Optional[Any] = None,
    pressure_unit: str = "bar",
) -> np.ndarray:
    """Vertical effective stress of shale from compressional slowness (Bowers, 1995).

    Parameters
    ----------
    slowness_us_per_ft : array-like
        Compressional slowness of shale, us/ft.
    a, b : float
        Loading-curve coefficients of ``V = V0 + A * sigma**B`` (ft/s, psi),
        from :func:`fit_bowers` or a regional calibration.
    v0_ft_s : float
        Mudline velocity ``V0``, ft/s; 5000 by default.
    v_max_ft_s, u : float, optional
        Give both to use the unloading curve: the velocity at the onset of
        unloading and the unloading exponent ``U`` (1 or more). Samples
        faster than ``v_max_ft_s`` stay on the loading curve.
    unloading : array-like of bool, optional
        The samples inside the velocity reversal, where the unloading curve
        applies: True below the depth at which the velocity reached
        ``v_max_ft_s`` (``depth > 3200``). Needed with ``v_max_ft_s`` and
        ``u`` for more than one sample; a single value is taken as unloaded.
        The other samples stay on the loading curve.
    pressure_unit : {"bar", "psi", "kPa", "MPa"}
        Unit of the returned stress.

    Returns
    -------
    numpy.ndarray
        Effective stress; NaN where the slowness is missing or the velocity
        is at or below ``v0_ft_s``.
    """
    a, b, v0 = _coefficients(a, b, v0_ft_s)
    scale = _psi(pressure_unit)
    if (v_max_ft_s is None) != (u is None):
        raise ValueError("The unloading curve needs both v_max_ft_s and u")
    if unloading is not None and u is None:
        raise ValueError("unloading= selects samples for the unloading curve, which needs v_max_ft_s and u")
    velocity = _velocity_ft_s(slowness_us_per_ft)
    with np.errstate(invalid="ignore"):
        excess = np.where(velocity > v0, velocity - v0, np.nan)
        loading = (excess / a) ** (1.0 / b)
    stress = loading
    if u is not None and v_max_ft_s is not None:
        exponent, onset = float(u), float(v_max_ft_s)
        if not exponent >= 1:
            raise ValueError("u must be 1 or more (1 is the loading curve)")
        if not onset > v0:
            raise ValueError("v_max_ft_s must exceed v0_ft_s")
        if unloading is None:
            if velocity.size > 1:
                raise ValueError(Advice(
                    "The unloading curve holds inside the velocity reversal only (Bowers, 1995): pass unloading=, "
                    "True for the samples below the depth where the velocity reached v_max_ft_s (depth > 3200). "
                    "Slower shale above that depth is less compacted, not unloaded.",
                    ("unloading",),
                ))
            unloaded = np.ones(velocity.shape, dtype=bool)
        else:
            unloaded = np.asarray(unloading, dtype=bool)
            if unloaded.shape != velocity.shape:
                raise ValueError(
                    f"unloading has shape {unloaded.shape} and the slowness {velocity.shape}: give one value per sample"
                )
        stress_max = ((onset - v0) / a) ** (1.0 / b)
        with np.errstate(invalid="ignore"):
            unloading_stress = stress_max * (loading / stress_max) ** exponent
            stress = np.where(unloaded & (velocity < onset), unloading_stress, loading)
    return stress / scale


def bowers_pore_pressure(
    overburden: Any,
    slowness_us_per_ft: Any,
    *,
    a: float,
    b: float,
    v0_ft_s: float = BOWERS_MUDLINE_VELOCITY_FT_S,
    v_max_ft_s: Optional[float] = None,
    u: Optional[float] = None,
    unloading: Optional[Any] = None,
    pressure_unit: str = "bar",
) -> np.ndarray:
    """Pore pressure of shale, the overburden less Bowers' effective stress.

    Parameters
    ----------
    overburden : array-like
        Vertical stress in ``pressure_unit``
        (:func:`~petrophys.interpretation.pore_pressure.overburden_pressure`).
    slowness_us_per_ft : array-like
        Compressional slowness of shale, us/ft; the method reads shale, so
        blank the other samples first.
    a, b, v0_ft_s, v_max_ft_s, u, unloading, pressure_unit
        As for :func:`bowers_effective_stress`.

    Returns
    -------
    numpy.ndarray
        Pore pressure in ``pressure_unit``; NaN where the effective stress
        exceeds the overburden (the shale is faster than the calibration
        allows at that depth).
    """
    stress = bowers_effective_stress(slowness_us_per_ft, a=a, b=b, v0_ft_s=v0_ft_s, v_max_ft_s=v_max_ft_s, u=u,
                                     unloading=unloading, pressure_unit=pressure_unit)
    pressure = _values(overburden) - stress
    with np.errstate(invalid="ignore"):
        return np.where(pressure >= 0, pressure, np.nan)


def fit_bowers(
    slowness_us_per_ft: Any,
    effective_stress: Any,
    *,
    v0_ft_s: float = BOWERS_MUDLINE_VELOCITY_FT_S,
    pressure_unit: str = "bar",
) -> Tuple[float, float, float]:
    """Loading-curve coefficients ``A`` and ``B`` from shale of known effective stress.

    Fits ``log(V - V0) = log(A) + B * log(sigma)`` by least squares. Use
    normally pressured shale, where the effective stress is the overburden
    less the hydrostatic pressure, or shale next to measured pressures.

    Parameters
    ----------
    slowness_us_per_ft : array-like
        Compressional slowness of the shale samples, us/ft.
    effective_stress : array-like
        Their vertical effective stress, in ``pressure_unit``.
    v0_ft_s : float
        Mudline velocity, ft/s; 5000 by default.
    pressure_unit : {"bar", "psi", "kPa", "MPa"}
        Unit of ``effective_stress``.

    Returns
    -------
    a, b : float
        For :func:`bowers_pore_pressure` (ft/s, psi).
    rms : float
        Root-mean-square velocity misfit, ft/s.
    """
    v0 = float(v0_ft_s)
    velocity = _velocity_ft_s(slowness_us_per_ft).reshape(-1)
    stress = _values(effective_stress).reshape(-1) * _psi(pressure_unit)
    if velocity.shape != stress.shape:
        raise ValueError(f"slowness has {velocity.size} values and effective_stress has {stress.size}")
    use = np.isfinite(velocity) & np.isfinite(stress) & (velocity > v0) & (stress > 0)
    if use.sum() < 5:
        raise ValueError("Fitting the loading curve needs at least 5 shale samples faster than v0_ft_s")
    b, log_a = np.polyfit(np.log(stress[use]), np.log(velocity[use] - v0), 1)
    a = float(np.exp(log_a))
    if not b > 0:
        raise ValueError("Velocity does not rise with effective stress in these samples: no loading curve fits")
    rms = float(np.sqrt(np.mean((v0 + a * stress[use] ** b - velocity[use]) ** 2)))
    return a, float(b), rms


__all__ = [
    "BOWERS_GULF_COAST",
    "BOWERS_MUDLINE_VELOCITY_FT_S",
    "bowers_effective_stress",
    "bowers_pore_pressure",
    "fit_bowers",
]
