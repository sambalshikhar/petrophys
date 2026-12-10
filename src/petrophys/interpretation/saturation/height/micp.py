"""Pore throats, permeability and relative permeability from mercury injection.

A mercury-injection capillary pressure (MICP) curve records how much of the
pore space mercury enters at each pressure. Each pressure corresponds to a
pore-throat radius (Washburn, 1921), so the curve is a cumulative
pore-throat size distribution, and several standard estimates follow.

- :func:`pore_throat_radius`: ``r = 2 * sigma * |cos(theta)| / Pc``.
- :func:`pore_throat_distribution`: the incremental mercury saturation per
  decade of radius.
- :func:`fit_pore_throat_modes`: one or two modes fitted to that
  distribution, Gaussian in ``log10(r)`` (Xu and Torres-Verdin, 2013) or
  generalized extreme value (GEV), which also follows skewed modes.
- :func:`purcell_permeability`: Purcell's (1949) bundle-of-tubes integral,
  ``k = F * phi * (sigma * cos(theta))**2 / 2 * integral(dS / Pc**2)``, with
  his lithology factor ``F`` (0.216 on average for his samples).
- :func:`swanson_permeability`: Swanson's (1981) correlation with the apex
  of the curve, the largest ratio of mercury saturation (% of bulk volume)
  to pressure, where mercury first spans the well-connected pore system:
  ``k_air = 399 * (Sb / Pc)**1.691`` (mD, psi).
- :func:`burdine_relative_permeability`: Burdine's (1953) drainage relative
  permeabilities, the same integral split at the wetting-phase saturation
  and multiplied by tortuosity factors.

Saturations are wetting-phase saturation ``SW`` (air in an air-mercury
test), so mercury saturation is ``1 - SW``. Pressures are in psi,
permeability in mD, radii in microns.

Relative permeability from MICP describes primary drainage only: it is a
screening estimate, not a replacement for core floods.

References
----------
Burdine, N.T. (1953). Relative permeability calculations from pore size
distribution data. *Journal of Petroleum Technology* 5(3), 71-78.

Purcell, W.R. (1949). Capillary pressures: their measurement using mercury
and the calculation of permeability therefrom. *Journal of Petroleum
Technology* 1(2), 39-48.

Swanson, B.F. (1981). A simple correlation between permeabilities and
mercury capillary pressures. *Journal of Petroleum Technology* 33(12),
2498-2504.

Washburn, E.W. (1921). Note on a method of determining the distribution of
pore sizes in a porous material. *Proceedings of the National Academy of
Sciences* 7(4), 115-116.

Xu, C. and Torres-Verdin, C. (2013). Pore system characterization and
petrophysical rock classification using a bimodal Gaussian density function.
*Mathematical Geosciences* 45(6), 753-771.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

_PA_PER_PSI = 6894.757293
_M2_PER_MD = 9.869233e-16

#: Purcell's (1949) average lithology factor.
PURCELL_LITHOLOGY_FACTOR = 0.216

#: ``(coefficient, exponent)`` of Swanson's (1981) correlations for air and brine permeability.
SWANSON_COEFFICIENTS = {"air": (399.0, 1.691), "brine": (355.0, 2.005)}


def _curve(pc_psi: Any, sw: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Valid points of a curve, ordered by rising pressure, with SW made non-increasing."""
    pressure = np.asarray(getattr(pc_psi, "data", pc_psi), dtype=float).reshape(-1)
    saturation = np.asarray(getattr(sw, "data", sw), dtype=float).reshape(-1)
    if pressure.shape != saturation.shape:
        raise ValueError(f"pc_psi has {pressure.size} values and sw has {saturation.size}")
    use = np.isfinite(pressure) & np.isfinite(saturation) & (pressure > 0)
    if use.sum() < 5:
        raise ValueError("A capillary pressure curve needs at least 5 points with positive pressure")
    if np.any(saturation[use] < -1e-6) or np.any(saturation[use] > 1 + 1e-6):
        raise ValueError("sw must be the wetting-phase saturation as a fraction, 0 to 1")
    order = np.argsort(pressure[use], kind="stable")
    pressure = pressure[use][order]
    saturation = np.minimum.accumulate(np.clip(saturation[use][order], 0.0, 1.0))
    return pressure, saturation


def pore_throat_radius(pc_psi: Any, *, ift: float = 480.0, theta: float = 140.0) -> Any:
    """Pore-throat radius (microns) entered at a capillary pressure (Washburn, 1921).

    ``r = 2 * sigma * |cos(theta)| / Pc``. With the air-mercury defaults
    (480 dyne/cm, 140 degrees) this is ``r = 106.7 / Pc`` with Pc in psi.

    Parameters
    ----------
    pc_psi : array-like
        Capillary pressure, psi.
    ift : float
        Interfacial tension, dyne/cm (mN/m).
    theta : float
        Contact angle, degrees.
    """
    pressure = np.asarray(getattr(pc_psi, "data", pc_psi), dtype=float)
    tension = float(ift) * 1.0e-3 * abs(np.cos(np.radians(float(theta))))       # N/m
    with np.errstate(invalid="ignore", divide="ignore"):
        radius = np.where(pressure > 0, 2.0 * tension / (pressure * _PA_PER_PSI) * 1.0e6, np.nan)
    return float(radius) if radius.ndim == 0 else radius


def pore_throat_distribution(pc_psi: Any, sw: Any, *, ift: float = 480.0, theta: float = 140.0) -> Tuple[np.ndarray, np.ndarray]:
    """Pore-throat size distribution of one curve.

    Returns
    -------
    radius : numpy.ndarray
        Geometric-mean radius of each pressure step, microns, largest first.
    density : numpy.ndarray
        Mercury saturation entering in the step per decade of radius,
        ``dS / dlog10(r)``; its integral over ``log10(r)`` is the mercury
        saturation reached.
    """
    pressure, saturation = _curve(pc_psi, sw)
    radius = pore_throat_radius(pressure, ift=ift, theta=theta)
    log_radius = np.log10(radius)
    width = -np.diff(log_radius)
    entered = -np.diff(saturation)
    keep = width > 0
    middle = 10.0 ** (0.5 * (log_radius[1:] + log_radius[:-1]))
    return middle[keep], entered[keep] / width[keep]


def purcell_permeability(
    pc_psi: Any,
    sw: Any,
    porosity: float,
    *,
    lithology_factor: float = PURCELL_LITHOLOGY_FACTOR,
    ift: float = 480.0,
    theta: float = 140.0,
) -> float:
    """Permeability (mD) of a plug from its capillary pressure curve (Purcell, 1949).

    ``k = F * phi * (sigma * cos(theta))**2 / 2 * integral(dS / Pc**2)``, the
    permeability of a bundle of capillary tubes with the curve's pore-throat
    sizes, reduced by the lithology factor ``F`` for the tortuous, connected
    pore space of rock.

    Parameters
    ----------
    pc_psi, sw : array-like
        The curve: capillary pressure (psi) and wetting-phase saturation (v/v).
    porosity : float
        Plug porosity, v/v.
    lithology_factor : float
        Purcell's ``F``; 0.216, the average of his samples, by default.
        Calibrate it to plugs of measured permeability.
    ift, theta : float
        Interfacial tension (dyne/cm) and contact angle (degrees) of the
        test fluids; air-mercury by default.
    """
    if not 0 < float(porosity) <= 1:
        raise ValueError("porosity must be a fraction above 0 and at most 1")
    if not float(lithology_factor) > 0:
        raise ValueError("lithology_factor must be positive")
    pressure, saturation = _curve(pc_psi, sw)
    inverse = 1.0 / (pressure * _PA_PER_PSI) ** 2
    # Mercury enters from SW = 1 down; integrate 1/Pc^2 over the saturation entered.
    integral = float(np.sum(0.5 * (inverse[1:] + inverse[:-1]) * -np.diff(saturation)))
    integral += float(inverse[0] * (1.0 - saturation[0]))            # entered below the first pressure
    tension = float(ift) * 1.0e-3 * np.cos(np.radians(float(theta)))
    return float(float(lithology_factor) * float(porosity) * tension ** 2 / 2.0 * integral / _M2_PER_MD)


def swanson_permeability(pc_psi: Any, sw: Any, porosity: float, *, fluid: str = "air") -> float:
    """Permeability (mD) from the apex of a mercury-injection curve (Swanson, 1981).

    ``k = c * (Sb / Pc)_max**e`` with ``Sb`` the mercury saturation in percent
    of bulk volume and Pc in psi: ``c = 399``, ``e = 1.691`` for air
    permeability and ``c = 355``, ``e = 2.005`` for brine permeability.
    The correlation was built on clean sandstones and carbonates; the curve
    must be an air-mercury test.

    Parameters
    ----------
    pc_psi, sw : array-like
        The air-mercury curve: capillary pressure (psi) and wetting-phase
        saturation (v/v).
    porosity : float
        Plug porosity, v/v.
    fluid : {"air", "brine"}
        Which permeability to estimate.
    """
    if fluid not in SWANSON_COEFFICIENTS:
        raise ValueError("fluid must be 'air' or 'brine'")
    if not 0 < float(porosity) <= 1:
        raise ValueError("porosity must be a fraction above 0 and at most 1")
    pressure, saturation = _curve(pc_psi, sw)
    bulk_percent = 100.0 * float(porosity) * (1.0 - saturation)
    coefficient, exponent = SWANSON_COEFFICIENTS[fluid]
    return float(coefficient * np.max(bulk_percent / pressure) ** exponent)


@dataclass(frozen=True)
class RelativePermeability:
    """Drainage relative permeability curves from a capillary pressure curve.

    Attributes
    ----------
    sw : numpy.ndarray
        Wetting-phase saturation, v/v, from the irreducible saturation to 1.
    krw, krnw : numpy.ndarray
        Relative permeability of the wetting and the non-wetting phase.
    swirr : float
        Irreducible wetting-phase saturation used.
    """

    sw: np.ndarray
    krw: np.ndarray
    krnw: np.ndarray
    swirr: float


def burdine_relative_permeability(pc_psi: Any, sw: Any, *, swirr: Optional[float] = None,
                                  n_points: int = 51) -> RelativePermeability:
    """Primary-drainage relative permeabilities from a capillary pressure curve (Burdine, 1953).

    With the normalised saturation ``S* = (Sw - Swirr) / (1 - Swirr)``:

    ``krw  = S***2 * integral(0..S*, dS / Pc**2) / integral(0..1, dS / Pc**2)``

    ``krnw = (1 - S*)**2 * integral(S*..1, dS / Pc**2) / integral(0..1, dS / Pc**2)``

    Parameters
    ----------
    pc_psi, sw : array-like
        The curve: capillary pressure (psi) and wetting-phase saturation (v/v).
    swirr : float, optional
        Irreducible wetting-phase saturation; the lowest saturation the
        curve reaches by default. Below the lowest measured saturation the
        pores are taken to add nothing to the integrals.
    n_points : int
        Number of saturations in the result.

    Returns
    -------
    RelativePermeability
        ``krw`` rises from 0 at ``swirr`` to 1 at ``Sw = 1``; ``krnw`` falls
        from 1 to 0.
    """
    pressure, saturation = _curve(pc_psi, sw)
    lowest = float(saturation.min())
    floor = lowest if swirr is None else float(swirr)
    if not 0 <= floor < 1:
        raise ValueError("swirr must be at least 0 and below 1")
    # Integrate 1/Pc^2 over wetting saturation rising from swirr to 1.
    order = np.argsort(saturation, kind="stable")
    s, p = saturation[order], pressure[order]
    keep = s >= floor - 1e-12
    s, p = s[keep], p[keep]
    s, first = np.unique(s, return_index=True)
    # At a repeated saturation the highest pressure is the one first reaching it.
    p = np.array([p[keep_index:next_index].max() for keep_index, next_index in zip(first, list(first[1:]) + [p.size])])
    if s.size < 3:
        raise ValueError("Too few distinct saturations above swirr for a relative permeability curve")
    inverse = 1.0 / p ** 2
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (inverse[1:] + inverse[:-1]) * np.diff(s))])
    if s[0] > floor:                                                 # nothing measured between swirr and the curve
        s = np.concatenate([[floor], s])
        cumulative = np.concatenate([[0.0], cumulative])
        inverse = np.concatenate([[0.0], inverse])
    if s[-1] < 1.0:                                                  # saturation entered below the first pressure
        cumulative = np.append(cumulative, cumulative[-1] + inverse[-1] * (1.0 - s[-1]))
        s = np.append(s, 1.0)
    total = cumulative[-1]
    if not total > 0:
        raise ValueError("The curve does not span a saturation range")
    out = np.linspace(floor, 1.0, int(n_points))
    partial = np.interp(out, s, cumulative, left=0.0)
    normalised = (out - floor) / (1.0 - floor)
    return RelativePermeability(sw=out, krw=normalised ** 2 * partial / total,
                                krnw=(1.0 - normalised) ** 2 * (total - partial) / total, swirr=floor)


@dataclass(repr=False)
class PoreThroatModes:
    """Modes fitted to the pore-throat size distribution of one curve.

    Attributes
    ----------
    table : pandas.DataFrame
        A row per mode, largest throats first: ``FRACTION`` (mercury
        saturation in the mode, v/v), ``MODE_RADIUS`` (microns, at the peak
        of the mode), ``LOCATION`` and ``SCALE`` in ``log10(r)``, and
        ``SHAPE`` (GEV only).
    distribution : str
        ``"gaussian"`` or ``"gev"``.
    rms : float
        Root-mean-square misfit of mercury saturation, v/v.
    """

    table: Any
    distribution: str
    rms: float
    log_radius: np.ndarray
    mercury_saturation: np.ndarray

    def __repr__(self) -> str:
        modes = ", ".join(f"{row.FRACTION:.2f} at {row.MODE_RADIUS:.3g} um" for row in self.table.itertuples())
        return f"PoreThroatModes({self.distribution}, {len(self.table)} mode(s): {modes}; rms {self.rms:.3f})"

    def saturation(self, radius: Any) -> np.ndarray:
        """Fitted mercury saturation (v/v) once throats down to ``radius`` (microns) are entered."""
        log_r = np.log10(np.asarray(radius, dtype=float))
        return _mixture(log_r, self.table[["FRACTION", "LOCATION", "SCALE", "SHAPE"]].to_numpy(dtype=float),
                        self.distribution)


def _mixture(log_radius: np.ndarray, modes: np.ndarray, distribution: str) -> np.ndarray:
    """Mercury saturation entered by throats larger than ``10**log_radius``."""
    from scipy import stats

    total = np.zeros(np.shape(log_radius), dtype=float)
    for fraction, location, scale, shape in modes:
        if distribution == "gaussian":
            total += fraction * stats.norm.sf(log_radius, loc=location, scale=scale)
        else:
            total += fraction * stats.genextreme.sf(log_radius, shape, loc=location, scale=scale)
    return total


def fit_pore_throat_modes(
    pc_psi: Any,
    sw: Any,
    *,
    n_modes: int = 2,
    distribution: str = "gaussian",
    ift: float = 480.0,
    theta: float = 140.0,
) -> PoreThroatModes:
    """Fit one or two modes to the pore-throat size distribution of a curve.

    The cumulative mercury saturation against ``log10`` of the pore-throat
    radius is fitted by least squares with a sum of ``n_modes`` distributions:
    Gaussian in ``log10(r)``, the bimodal model of Xu and Torres-Verdin
    (2013), or generalized extreme value (GEV), whose shape parameter lets a
    mode be skewed. The modes separate, for example, inter-particle from
    micro-porosity; their fractions, radii and widths describe the rock type.

    Parameters
    ----------
    pc_psi, sw : array-like
        The curve: capillary pressure (psi) and wetting-phase saturation (v/v).
    n_modes : {1, 2}
        Number of modes.
    distribution : {"gaussian", "gev"}
        Shape of each mode.
    ift, theta : float
        Interfacial tension (dyne/cm) and contact angle (degrees) of the test.
    """
    import pandas as pd
    from scipy import optimize

    if n_modes not in (1, 2):
        raise ValueError("n_modes must be 1 or 2")
    if distribution not in ("gaussian", "gev"):
        raise ValueError("distribution must be 'gaussian' or 'gev'")
    pressure, saturation = _curve(pc_psi, sw)
    log_r = np.log10(pore_throat_radius(pressure, ift=ift, theta=theta))
    mercury = 1.0 - saturation
    reached = float(mercury.max())
    if not reached > 0.05:
        raise ValueError("Mercury enters less than 5% of the pore space: no distribution to fit")
    span = float(log_r.max() - log_r.min())
    # Start from the quantiles of the measured distribution.
    cumulative = mercury / reached
    quantile = lambda q: float(np.interp(q, cumulative, log_r))      # noqa: E731
    per_mode = 4 if distribution == "gev" else 3

    def unpack(parameters):
        modes = np.zeros((n_modes, 4))
        modes[:, :per_mode] = np.reshape(parameters, (n_modes, per_mode))
        return modes

    if n_modes == 1:
        start = [reached, quantile(0.5), max(0.5 * abs(quantile(0.16) - quantile(0.84)), 0.05)]
    else:
        start = [0.6 * reached, quantile(0.3), max(0.5 * abs(quantile(0.1) - quantile(0.5)), 0.05),
                 0.4 * reached, quantile(0.8), max(0.5 * abs(quantile(0.6) - quantile(0.95)), 0.05)]
    lower_mode = [0.0, float(log_r.min()) - 1.0, 0.02]
    upper_mode = [1.0, float(log_r.max()) + 1.0, max(0.5 * span, 0.1)]
    if distribution == "gev":
        start = [value for i in range(n_modes) for value in start[3 * i:3 * i + 3] + [0.1]]
        lower_mode, upper_mode = lower_mode + [-0.5], upper_mode + [0.5]
    start = list(np.clip(start, np.array(lower_mode * n_modes) + 1e-6, np.array(upper_mode * n_modes) - 1e-6))

    def residual(parameters):
        modes = unpack(parameters)
        # The modes together cannot hold more than the whole pore space.
        excess = max(0.0, float(modes[:, 0].sum()) - 1.0)
        return np.append(_mixture(log_r, modes, distribution) - mercury, 10.0 * excess)

    fit = optimize.least_squares(residual, start, bounds=(lower_mode * n_modes, upper_mode * n_modes))
    modes = unpack(fit.x)
    rows = []
    for fraction, location, scale, shape in modes:
        if distribution == "gaussian":
            peak = location
        else:
            # Mode of scipy's genextreme (shape c): loc + scale * (1 - (1 - c)**c) / c, or loc for c = 0.
            peak = location if abs(shape) < 1e-9 else location + scale * (1.0 - (1.0 - shape) ** shape) / shape
        rows.append({"FRACTION": float(fraction), "MODE_RADIUS": float(10.0 ** peak), "LOCATION": float(location),
                     "SCALE": float(scale), "SHAPE": float(shape) if distribution == "gev" else 0.0})
    table = pd.DataFrame(rows).sort_values("MODE_RADIUS", ascending=False, ignore_index=True)
    table.index = pd.Index(range(1, len(table) + 1), name="MODE")
    rms = float(np.sqrt(np.mean(fit.fun[:-1] ** 2)))
    return PoreThroatModes(table=table, distribution=distribution, rms=rms, log_radius=log_r,
                           mercury_saturation=mercury)


__all__ = [
    "PURCELL_LITHOLOGY_FACTOR",
    "SWANSON_COEFFICIENTS",
    "PoreThroatModes",
    "RelativePermeability",
    "burdine_relative_permeability",
    "fit_pore_throat_modes",
    "pore_throat_distribution",
    "pore_throat_radius",
    "purcell_permeability",
    "swanson_permeability",
]
