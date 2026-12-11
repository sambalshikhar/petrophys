"""Brittleness indices of mudrocks from logs and mineralogy.

Brittleness has no single physical definition; log analysts use two proxies
and compare them.

**Elastic (Rickman et al., 2008).** Stiff rock that expands little sideways
is taken as brittle. Dynamic Young's modulus E and Poisson's ratio v from
sonic and density logs are each scaled between bounds and averaged:

``BI = 0.5 * ((E - E_min) / (E_max - E_min) + (v_max - v) / (v_max - v_min))``

Rickman et al. used E from 1 to 8 Mpsi and v from 0.15 to 0.40 for the
Barnett Shale. The bounds are a convention: fixed bounds compare wells on one
scale, bounds taken from the logged section rank its layers only.

**Mineral.** The weight fraction of brittle minerals in the rock:

- Jarvie et al. (2007): ``quartz / (quartz + carbonate + clay)``
- Wang and Gale (2009): ``(quartz + dolomite) / (quartz + dolomite + calcite + clay + TOC)``
- Jin et al. (2014): ``(quartz + feldspar + mica + carbonate) / total``

**Lame parameters (Goodway et al., 1997).** ``lambda * rho`` and
``mu * rho`` from the P and S impedances, ``lambda*rho = Ip**2 - 2*Is**2`` and
``mu*rho = Is**2``. Quartz-rich rock has a high rigidity ``mu`` and a low
incompressibility ``lambda``.

The elastic moduli here are dynamic (from sonic); static moduli from
triaxial tests are usually lower. Brittleness is not fracability: stress
contrast, natural fractures and pore pressure matter as much.

References
----------
Goodway, B., Chen, T. and Downton, J. (1997). Improved AVO fluid detection
and lithology discrimination using Lame petrophysical parameters. SEG
Technical Program Expanded Abstracts, 183-186.

Jarvie, D.M., Hill, R.J., Ruble, T.E. and Pollastro, R.M. (2007).
Unconventional shale-gas systems: the Mississippian Barnett Shale of
north-central Texas as one model for thermogenic shale-gas assessment.
*AAPG Bulletin* 91(4), 475-499.

Jin, X., Shah, S.N., Roegiers, J.-C. and Zhang, B. (2014). Fracability
evaluation in shale reservoirs: an integrated petrophysics and geomechanics
approach. SPE 168589.

Rickman, R., Mullen, M., Petre, E., Grieser, B. and Kundert, D. (2008). A
practical use of shale petrophysics for stimulation design optimization: all
shale plays are not clones of the Barnett Shale. SPE 115258.

Wang, F.P. and Gale, J.F.W. (2009). Screening criteria for shale-gas systems.
*Gulf Coast Association of Geological Societies Transactions* 59, 779-793.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from petrophys._internal.curve_lookup import find_well_curve, standard_curve_values
from petrophys.interpretation.rock_physics.elastic import elastic_properties

#: GPa per million psi.
GPA_PER_MPSI = 6.894757

#: Young's modulus bounds of Rickman et al. (2008), 1 and 8 Mpsi, in GPa.
RICKMAN_YOUNG_BOUNDS_GPA: Tuple[float, float] = (1.0 * GPA_PER_MPSI, 8.0 * GPA_PER_MPSI)

#: Poisson's ratio bounds of Rickman et al. (2008).
RICKMAN_POISSON_BOUNDS: Tuple[float, float] = (0.15, 0.40)

MINERAL_BRITTLENESS_METHODS: Tuple[str, str, str] = ("jarvie", "wang_gale", "jin")


def _values(data: Any) -> np.ndarray:
    return np.asarray(getattr(data, "data", data), dtype=float)


def _bounds(bounds: Any, name: str) -> Tuple[float, float]:
    low, high = (float(v) for v in bounds)
    if not (np.isfinite(low) and np.isfinite(high) and high > low):
        raise ValueError(f"{name} must be (minimum, maximum) with maximum above minimum")
    return low, high


def rickman_brittleness(
    young_mod_gpa: Any,
    poisson_ratio: Any,
    *,
    young_bounds_gpa: Tuple[float, float] = RICKMAN_YOUNG_BOUNDS_GPA,
    poisson_bounds: Tuple[float, float] = RICKMAN_POISSON_BOUNDS,
) -> np.ndarray:
    """Elastic brittleness index of Rickman et al. (2008), 0 (ductile) to 1 (brittle).

    Parameters
    ----------
    young_mod_gpa : array-like
        Young's modulus, GPa (dynamic from logs, or converted to static).
    poisson_ratio : array-like
        Poisson's ratio.
    young_bounds_gpa : (float, float)
        Young's modulus scaled to 0 and to 1; 1 and 8 Mpsi (6.89 and
        55.16 GPa) by default, the Barnett values of Rickman et al.
    poisson_bounds : (float, float)
        Poisson's ratio scaled to 1 and to 0; 0.15 and 0.40 by default.

    Returns
    -------
    numpy.ndarray
        The mean of the two scaled terms, limited to 0-1. Rickman et al.
        quote it in percent (multiply by 100).
    """
    e_low, e_high = _bounds(young_bounds_gpa, "young_bounds_gpa")
    v_low, v_high = _bounds(poisson_bounds, "poisson_bounds")
    young = _values(young_mod_gpa)
    poisson = _values(poisson_ratio)
    index = 0.5 * ((young - e_low) / (e_high - e_low) + (v_high - poisson) / (v_high - v_low))
    return np.where(np.isfinite(index), np.clip(index, 0.0, 1.0), np.nan)


def mineral_brittleness(
    quartz: Any,
    clay: Any,
    *,
    calcite: Any = 0.0,
    dolomite: Any = 0.0,
    feldspar: Any = 0.0,
    mica: Any = 0.0,
    toc: Any = 0.0,
    method: str = "wang_gale",
) -> Any:
    """Mineral brittleness index, 0 to 1, from weight fractions or percentages.

    Give every component in the same unit (wt% or weight fraction); the
    index is a ratio. Components left at 0 do not take part.

    Parameters
    ----------
    quartz, clay : array-like
        Quartz and total clay.
    calcite, dolomite, feldspar, mica, toc : array-like
        Calcite, dolomite, feldspar, mica and total organic carbon.
    method : {"jarvie", "wang_gale", "jin"}
        - ``"jarvie"`` (Jarvie et al., 2007): quartz over quartz, carbonate
          and clay.
        - ``"wang_gale"`` (Wang and Gale, 2009): quartz and dolomite over
          quartz, dolomite, calcite, clay and TOC.
        - ``"jin"`` (Jin et al., 2014): quartz, feldspar, mica and carbonate
          over all components including clay and TOC.

    Returns
    -------
    numpy.ndarray or float
        NaN where a component is missing or the components sum to zero.
    """
    if method not in MINERAL_BRITTLENESS_METHODS:
        raise ValueError(f"method must be one of {', '.join(MINERAL_BRITTLENESS_METHODS)}")
    qz, cl, cal, dol, fsp, mic, organic = np.broadcast_arrays(
        *(np.atleast_1d(_values(v)) for v in (quartz, clay, calcite, dolomite, feldspar, mica, toc)))
    components = (qz, cl, cal, dol, fsp, mic, organic)
    if any(np.any(c[np.isfinite(c)] < 0) for c in components):
        raise ValueError("Mineral amounts must be 0 or more")
    if method == "jarvie":
        brittle = qz
        total = qz + cal + dol + cl
    elif method == "wang_gale":
        brittle = qz + dol
        total = qz + dol + cal + cl + organic
    else:
        brittle = qz + fsp + mic + cal + dol
        total = brittle + cl + organic
    with np.errstate(invalid="ignore", divide="ignore"):
        index = np.where(total > 0, brittle / total, np.nan)
    scalar = all(np.ndim(v) == 0 for v in (quartz, clay, calcite, dolomite, feldspar, mica, toc))
    return float(index[0]) if scalar else index


@dataclass(frozen=True)
class LameParameters:
    """Lame parameters from density and sonic (Goodway et al., 1997).

    Attributes
    ----------
    lambda_rho, mu_rho : numpy.ndarray
        ``lambda * rho`` and ``mu * rho`` in GPa.g/cc.
    lambda_gpa, mu_gpa : numpy.ndarray
        Incompressibility ``lambda`` and rigidity ``mu`` (the shear modulus), GPa.
    mu_over_lambda : numpy.ndarray
        ``mu / lambda``; rises in stiff, quartz-rich rock.
    """

    lambda_rho: np.ndarray
    mu_rho: np.ndarray
    lambda_gpa: np.ndarray
    mu_gpa: np.ndarray
    mu_over_lambda: np.ndarray


def lame_parameters(rhob_gcc: Any, dtc_us_per_ft: Any, dts_us_per_ft: Any) -> LameParameters:
    """Lame parameters ``lambda*rho`` and ``mu*rho`` from density and sonic logs.

    ``mu*rho = Is**2`` and ``lambda*rho = Ip**2 - 2*Is**2`` with the P and S
    impedances ``Ip = rho*Vp`` and ``Is = rho*Vs`` (Goodway et al., 1997).
    Density in g/cc, slowness in us/ft; the sonic limits of
    :func:`~petrophys.interpretation.rock_physics.elastic_properties` apply.
    Scalar inputs give scalar fields.
    """
    density = np.atleast_1d(_values(rhob_gcc))
    elastic = elastic_properties(density, np.atleast_1d(_values(dtc_us_per_ft)), np.atleast_1d(_values(dts_us_per_ft)))
    density = np.broadcast_to(density, np.shape(elastic.vp_m_s))
    p_impedance = density * elastic.vp_m_s / 1000.0          # g/cc.km/s
    s_impedance = density * elastic.vs_m_s / 1000.0
    mu_rho = s_impedance ** 2
    lambda_rho = p_impedance ** 2 - 2.0 * mu_rho
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.where(density > 0, mu_rho / density, np.nan)
        lam = np.where(density > 0, lambda_rho / density, np.nan)
        ratio = np.where(lam > 0, mu / lam, np.nan)
    fields: Tuple[Any, ...] = (lambda_rho, mu_rho, lam, mu, ratio)
    if all(np.ndim(v) == 0 for v in (rhob_gcc, dtc_us_per_ft, dts_us_per_ft)):
        fields = tuple(float(np.asarray(f).reshape(-1)[0]) for f in fields)
    return LameParameters(*fields)


@dataclass(repr=False)
class BrittlenessResult:
    """Elastic brittleness along a well, with the moduli behind it.

    Attributes
    ----------
    depth : numpy.ndarray
        Measured depth, in ``depth_unit``.
    young_mod_gpa, poisson_ratio : numpy.ndarray
        Young's modulus (after ``static_factor``) and Poisson's ratio.
    brittleness : numpy.ndarray
        Rickman index, 0 to 1.
    lame : LameParameters
        ``lambda*rho``, ``mu*rho`` and ``mu/lambda``.
    young_bounds_gpa, poisson_bounds : tuple
        The bounds the index is scaled between.
    """

    depth: np.ndarray
    young_mod_gpa: np.ndarray
    poisson_ratio: np.ndarray
    brittleness: np.ndarray
    lame: LameParameters
    young_bounds_gpa: Tuple[float, float]
    poisson_bounds: Tuple[float, float]
    static_factor: float = 1.0
    depth_unit: str = "m"
    well_name: str = ""

    def __repr__(self) -> str:
        valid = np.isfinite(self.brittleness)
        if not valid.any():
            return "BrittlenessResult(no samples with density, DTC and DTS)"
        return (
            f"BrittlenessResult(Rickman index on {int(valid.sum())} samples, median "
            f"{np.nanmedian(self.brittleness):.2f}; E {np.nanmedian(self.young_mod_gpa):.1f} GPa, "
            f"Poisson {np.nanmedian(self.poisson_ratio):.2f}; bounds E {self.young_bounds_gpa[0]:.1f}-"
            f"{self.young_bounds_gpa[1]:.1f} GPa, v {self.poisson_bounds[0]:g}-{self.poisson_bounds[1]:g})"
        )

    def plot(self, *, color: Any = None, color_label: Optional[str] = None, title: Optional[str] = None,
             figsize: Tuple[float, float] = (6.5, 6.0)):
        """Young's modulus against Poisson's ratio; see :func:`petrophys.visualization.brittleness_plot`."""
        from petrophys.visualization.brittleness import brittleness_plot

        return brittleness_plot(self, color=color, color_label=color_label, title=title, figsize=figsize)


def brittleness_from_well(
    well: Any,
    *,
    density_curve: str = "RHOB",
    dtc_curve: Optional[str] = None,
    dts_curve: Optional[str] = None,
    young_bounds_gpa: Optional[Tuple[float, float]] = None,
    poisson_bounds: Optional[Tuple[float, float]] = None,
    static_factor: float = 1.0,
    add_curves: bool = False,
) -> BrittlenessResult:
    """Dynamic moduli, Lame parameters and the Rickman brittleness index along a well.

    Parameters
    ----------
    well : Well
        Well with bulk density, compressional and shear sonic.
    density_curve : str
        Bulk density (g/cc); default ``RHOB``.
    dtc_curve, dts_curve : str, optional
        Compressional and shear slowness (us/ft); ``DTC`` and ``DTS`` by
        default. A measured shear log is required. Each of the three names is
        a curve of the well or a standard name, found through the curve-name
        mapping and the alias tables (``RHOZ`` for ``RHOB``, ``DTSM`` for
        ``DTS``), and converted by its unit label to g/cc or us/ft (a density
        in kg/m3, a sonic in us/m).
    young_bounds_gpa, poisson_bounds : (float, float), optional
        Bounds of the index; those of Rickman et al. (2008) by default, so
        that wells compare on one scale.
    static_factor : float
        Multiplier from dynamic to static Young's modulus, applied before the
        index; 1 (dynamic) by default. Calibrate it to triaxial tests.
    add_curves : bool
        Add ``YME`` (GPa), ``PR``, ``BRIT``, ``LAMBDA_RHO`` and ``MU_RHO``.
    """
    names = {
        "density": (density_curve,),
        "compressional": (dtc_curve,) if dtc_curve else ("DTC",),
        "shear": (dts_curve,) if dts_curve else ("DTS", "DTSH"),
    }
    picked: Dict[str, str] = {}
    for role, candidates in names.items():
        found = next((name for name in (find_well_curve(well, n) for n in candidates) if name), None)
        if found is None:
            raise ValueError(f"The well has no {role} curve ({' or '.join(candidates)}, by that name or as a "
                             f"standard name) among {list(well.curves)}")
        picked[role] = found
    if not (np.isfinite(static_factor) and static_factor > 0):
        raise ValueError("static_factor must be positive")
    rhob = standard_curve_values(well, picked["density"], "RHOB")
    dtc = standard_curve_values(well, picked["compressional"], "DTC")
    dts = standard_curve_values(well, picked["shear"], "DTS")
    elastic = elastic_properties(rhob, dtc, dts)
    young = np.asarray(elastic.young_mod_gpa, dtype=float) * float(static_factor)
    poisson = np.asarray(elastic.poisson_ratio, dtype=float)
    e_bounds = RICKMAN_YOUNG_BOUNDS_GPA if young_bounds_gpa is None else _bounds(young_bounds_gpa, "young_bounds_gpa")
    v_bounds = RICKMAN_POISSON_BOUNDS if poisson_bounds is None else _bounds(poisson_bounds, "poisson_bounds")
    index = rickman_brittleness(young, poisson, young_bounds_gpa=e_bounds, poisson_bounds=v_bounds)
    lame = lame_parameters(rhob, dtc, dts)
    result = BrittlenessResult(
        depth=np.asarray(well.depth, dtype=float), young_mod_gpa=young, poisson_ratio=poisson, brittleness=index,
        lame=lame, young_bounds_gpa=e_bounds, poisson_bounds=v_bounds, static_factor=float(static_factor),
        depth_unit=str(well.depth_unit), well_name=str(getattr(well, "name", "") or ""),
    )
    if add_curves:
        kind = "dynamic" if static_factor == 1.0 else f"dynamic x {static_factor:g}"
        well.add_curve("YME", young, "GPa", f"Young's modulus ({kind})")
        well.add_curve("PR", poisson, "", "Poisson's ratio (dynamic)")
        well.add_curve("BRIT", index, "v/v", "Brittleness index (Rickman et al., 2008)")
        well.add_curve("LAMBDA_RHO", lame.lambda_rho, "GPa.g/cc", "Lambda-rho (Goodway et al., 1997)")
        well.add_curve("MU_RHO", lame.mu_rho, "GPa.g/cc", "Mu-rho (Goodway et al., 1997)")
    return result


__all__ = [
    "GPA_PER_MPSI",
    "MINERAL_BRITTLENESS_METHODS",
    "RICKMAN_POISSON_BOUNDS",
    "RICKMAN_YOUNG_BOUNDS_GPA",
    "BrittlenessResult",
    "LameParameters",
    "brittleness_from_well",
    "lame_parameters",
    "mineral_brittleness",
    "rickman_brittleness",
]
