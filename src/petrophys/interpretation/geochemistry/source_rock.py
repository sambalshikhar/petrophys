"""Total organic carbon (TOC) of source rocks from well logs.

Kerogen is light and slow: it lowers bulk density, raises sonic slowness and
neutron porosity. Once the rock is mature, generated hydrocarbons displace
pore water and raise resistivity. Two standard log methods follow.

**ΔlogR (Passey et al., 1990).** A porosity log is overlaid on the deep
resistivity, scaled so that one resistivity decade spans 50 us/ft of sonic
(0.4 g/cc of density, 0.25 v/v of neutron porosity). In water-wet,
organic-lean, fine-grained rock the two curves track each other: that is the
baseline. In organic-rich rock they separate by

- sonic:    ``dlogR = log10(R / Rb) + 0.02 * (DT - DTb)``      (DT in us/ft)
- density:  ``dlogR = log10(R / Rb) - 2.50 * (RHOB - RHOBb)``  (g/cc)
- neutron:  ``dlogR = log10(R / Rb) + 4.0 * (NPHI - NPHIb)``   (v/v)

and the separation converts to TOC (wt%) with the level of organic
metamorphism, LOM (Hood et al., 1975):

``TOC = dlogR * 10**(2.297 - 0.1688 * LOM)``

ΔlogR measures organic carbon in excess of the baseline shale. Where that
shale holds organic carbon itself (Passey et al. quote about 0.8 wt% for
an average lean shale), it is stated as ``toc_background`` and added.

The inputs that set the answer are the baseline, picked in an organic-lean
shale of the same section, and the LOM, taken from measured maturity or
fitted to core TOC (:func:`fit_lom`). The method reads fine-grained rock
only: reservoir rock with hydrocarbons, coal, tight carbonate and washed-out
hole separate the curves for other reasons.

**Density (Schmoker and Hester, 1983).** With a constant mineral matrix and
pore fluid, TOC is linear in the reciprocal of bulk density:
``TOC = a / RHOB - b``, with ``a = 154.497`` and ``b = 57.261`` for the
Bakken Formation. The constants are formation-specific;
:func:`fit_toc_density` fits them to core TOC.

**Uranium (Fertl and Chilingar, 1988).** Uranium is fixed with organic
matter under reducing conditions, so in marine source rocks TOC rises
linearly with the uranium of a spectral gamma ray:
``TOC = slope * U + intercept``. The line is local and is fitted to core
TOC (:func:`fit_toc_uranium`); it fails where uranium sits in phosphate or
along fractures.

In overmature gas shales resistivity can fall with maturity and ΔlogR
under-reads (Passey et al., 2010); the density and uranium lines, calibrated
to core, are the usual alternatives there.

TOC classes follow Peters and Cassa (1994).

References
----------
Fertl, W.H. and Chilingar, G.V. (1988). Total organic carbon content
determined from well logs. *SPE Formation Evaluation* 3(2), 407-419.

Hood, A., Gutjahr, C.C.M. and Heacock, R.L. (1975). Organic metamorphism and
the generation of petroleum. *AAPG Bulletin* 59(6), 986-996.

Passey, Q.R., Creaney, S., Kulla, J.B., Moretti, F.J. and Stroud, J.D. (1990).
A practical model for organic richness from porosity and resistivity logs.
*AAPG Bulletin* 74(12), 1777-1794.

Passey, Q.R., Bohacs, K.M., Esch, W.L., Klimentidis, R. and Sinha, S. (2010).
From oil-prone source rock to gas-producing shale reservoir: geologic and
petrophysical characterization of unconventional shale-gas reservoirs.
SPE 131350.

Peters, K.E. and Cassa, M.R. (1994). Applied source rock geochemistry. In
Magoon, L.B. and Dow, W.G. (eds), *The Petroleum System: From Source to
Trap*. AAPG Memoir 60, 93-120.

Schmoker, J.W. and Hester, T.C. (1983). Organic carbon in Bakken Formation,
United States portion of Williston Basin. *AAPG Bulletin* 67(12), 2165-2174.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from petrophys._internal.advice import Advice
from petrophys._internal.curve_lookup import find_well_curve, standard_curve_values
from petrophys._internal.stack import external_stacklevel

#: Resistivity decades per unit of the porosity log in the ΔlogR overlay
#: (Passey et al., 1990): sonic per us/ft, density per g/cc, neutron per v/v.
DELTA_LOG_R_SCALES: Dict[str, float] = {"sonic": 0.02, "density": -2.50, "neutron": 4.0}

#: Range of LOM the ΔlogR calibration covers (Passey et al., 1990).
PASSEY_LOM_RANGE: Tuple[float, float] = (6.0, 12.0)

#: ``(a, b)`` of ``TOC = a / RHOB - b`` for the Bakken Formation (Schmoker and Hester, 1983).
SCHMOKER_HESTER_BAKKEN: Tuple[float, float] = (154.497, 57.261)

#: TOC (wt%) class boundaries of Peters and Cassa (1994).
SOURCE_ROCK_TOC_THRESHOLDS: Tuple[float, float, float, float] = (0.5, 1.0, 2.0, 4.0)

#: Source-rock quality labels, in order of increasing TOC.
SOURCE_ROCK_CLASSES: Tuple[str, str, str, str, str] = ("poor", "fair", "good", "very good", "excellent")

#: Standard name of the porosity log of each overlay.
_POROSITY_CURVES = {"sonic": "DTC", "density": "RHOB", "neutron": "NPHI"}


def _values(data: Any) -> np.ndarray:
    return np.asarray(getattr(data, "data", data), dtype=float)


def _kind(kind: str) -> str:
    if kind not in DELTA_LOG_R_SCALES:
        raise ValueError("kind must be 'sonic', 'density' or 'neutron'")
    return kind


def delta_log_r(
    rt: Any,
    porosity_log: Any,
    rt_baseline: float,
    porosity_baseline: float,
    *,
    kind: str = "sonic",
) -> np.ndarray:
    """Separation of a scaled porosity log from deep resistivity, in resistivity decades.

    Parameters
    ----------
    rt : array-like
        Deep resistivity, ohm.m.
    porosity_log : array-like
        Compressional slowness (us/ft), bulk density (g/cc) or neutron
        porosity (v/v), by ``kind``.
    rt_baseline, porosity_baseline : float
        Resistivity and porosity-log value where the two curves overlay in
        organic-lean, fine-grained rock.
    kind : {"sonic", "density", "neutron"}
        Which porosity log is given.

    Returns
    -------
    numpy.ndarray
        ΔlogR. Positive where the rock reads more resistive and more "porous"
        than the baseline shale; NaN where an input is missing or the
        resistivity is not positive.
    """
    scale = DELTA_LOG_R_SCALES[_kind(kind)]
    if not (np.isfinite(rt_baseline) and rt_baseline > 0):
        raise ValueError("rt_baseline must be a positive resistivity in ohm.m")
    if not np.isfinite(porosity_baseline):
        raise ValueError("porosity_baseline must be a number")
    resistivity = _values(rt)
    porosity = _values(porosity_log)
    with np.errstate(invalid="ignore", divide="ignore"):
        decades = np.where(resistivity > 0, np.log10(resistivity / float(rt_baseline)), np.nan)
    separation: np.ndarray = decades + scale * (porosity - float(porosity_baseline))
    return separation


def _background(toc_background: float) -> float:
    background = float(toc_background)
    if not (np.isfinite(background) and background >= 0):
        raise ValueError("toc_background must be a TOC in wt%, 0 or more")
    return background


def _lom(lom: float) -> float:
    lom = float(lom)
    if not np.isfinite(lom):
        raise ValueError("lom must be a number")
    return lom


def toc_from_delta_log_r(delta_log_r: Any, lom: float, *, toc_background: float = 0.0) -> np.ndarray:
    """TOC (wt%) from ΔlogR and the level of organic metamorphism (Passey et al., 1990).

    ``TOC = dlogR * 10**(2.297 - 0.1688 * LOM) + toc_background``. A negative
    separation holds no organic carbon above the baseline shale and gives
    ``toc_background``. One LOM unit changes the first term by a factor of
    about 1.47, so LOM is to come from measured maturity or from
    :func:`fit_lom`.

    Parameters
    ----------
    delta_log_r : array-like
        ΔlogR from :func:`delta_log_r`.
    lom : float
        Level of organic metamorphism.
    toc_background : float
        TOC of the baseline shale, wt%; 0 by default.
    """
    background = _background(toc_background)
    separation = _values(delta_log_r)
    toc = np.maximum(separation, 0.0) * 10.0 ** (2.297 - 0.1688 * _lom(lom)) + background
    return np.where(np.isfinite(separation), toc, np.nan)


def fit_lom(delta_log_r: Any, toc: Any, *, toc_background: float = 0.0) -> Tuple[float, float]:
    """LOM that best reproduces measured TOC from ΔlogR, with the RMS misfit.

    Least squares of ``TOC = dlogR * 10**(2.297 - 0.1688 * LOM) + toc_background``
    over the samples where both values are present and ΔlogR is positive.

    Parameters
    ----------
    delta_log_r : array-like
        ΔlogR at the core or cuttings sample depths.
    toc : array-like
        Measured TOC, wt% (LECO or Rock-Eval).
    toc_background : float
        TOC of the baseline shale, wt%; 0 by default.

    Returns
    -------
    lom : float
        Fitted level of organic metamorphism.
    rms : float
        Root-mean-square TOC misfit at the fitted LOM, wt%.
    """
    background = _background(toc_background)
    separation = _values(delta_log_r).reshape(-1)
    measured = _values(toc).reshape(-1)
    if separation.shape != measured.shape:
        raise ValueError(f"delta_log_r has {separation.size} values and toc has {measured.size}")
    use = np.isfinite(separation) & np.isfinite(measured) & (separation > 0) & (measured >= 0)
    if use.sum() < 3:
        raise ValueError("Fitting LOM needs at least 3 samples with measured TOC and positive delta log R")
    excess = measured[use] - background
    multiplier = float(np.sum(separation[use] * excess) / np.sum(separation[use] ** 2))
    if multiplier <= 0:
        raise ValueError(
            "The measured TOC does not rise above toc_background where delta log R is positive: "
            "no LOM reproduces it")
    lom = (2.297 - np.log10(multiplier)) / 0.1688
    rms = float(np.sqrt(np.mean((separation[use] * multiplier - excess) ** 2)))
    return float(lom), rms


def toc_schmoker(rhob: Any, *, a: float = SCHMOKER_HESTER_BAKKEN[0], b: float = SCHMOKER_HESTER_BAKKEN[1]) -> np.ndarray:
    """TOC (wt%) from bulk density, ``TOC = a / RHOB - b`` (Schmoker and Hester, 1983).

    The default constants are those of the Bakken Formation (zero TOC at
    2.698 g/cc); fit ``a`` and ``b`` to core TOC elsewhere. The method assumes
    a constant mineral matrix and pore fluid: pyrite, porosity and lithology
    changes all move the answer. Negative results are returned as 0.
    """
    density = _values(rhob)
    with np.errstate(invalid="ignore", divide="ignore"):
        toc = np.where(density > 0, float(a) / density - float(b), np.nan)
    return np.where(np.isfinite(toc), np.maximum(toc, 0.0), np.nan)


def _paired(log_value: Any, toc: Any, names: Tuple[str, str]) -> Tuple[np.ndarray, np.ndarray]:
    x = _values(log_value).reshape(-1)
    y = _values(toc).reshape(-1)
    if x.shape != y.shape:
        raise ValueError(f"{names[0]} has {x.size} values and {names[1]} has {y.size}")
    use = np.isfinite(x) & np.isfinite(y)
    if use.sum() < 3:
        raise ValueError(f"The fit needs at least 3 samples with both {names[0]} and {names[1]}")
    return x[use], y[use]


def fit_toc_density(rhob: Any, toc: Any) -> Tuple[float, float, float]:
    """Constants of ``TOC = a / RHOB - b`` that best reproduce measured TOC.

    Parameters
    ----------
    rhob : array-like
        Bulk density (g/cc) at the core sample depths.
    toc : array-like
        Measured TOC, wt%.

    Returns
    -------
    a, b : float
        Constants for :func:`toc_schmoker`.
    rms : float
        Root-mean-square TOC misfit, wt%.
    """
    density, measured = _paired(rhob, toc, ("rhob", "toc"))
    if np.any(density <= 0):
        raise ValueError("rhob must be positive bulk density in g/cc")
    design = np.column_stack([1.0 / density, np.ones(density.size)])
    (a, minus_b), *_ = np.linalg.lstsq(design, measured, rcond=None)
    rms = float(np.sqrt(np.mean((design @ np.array([a, minus_b]) - measured) ** 2)))
    return float(a), float(-minus_b), rms


def toc_from_uranium(uranium: Any, *, slope: float, intercept: float) -> np.ndarray:
    """TOC (wt%) from spectral-gamma uranium (ppm), ``TOC = slope * U + intercept``.

    The line is local: take ``slope`` and ``intercept`` from
    :func:`fit_toc_uranium` on core TOC of the same formation (Fertl and
    Chilingar, 1988). Negative results are returned as 0.
    """
    toc = float(slope) * _values(uranium) + float(intercept)
    return np.where(np.isfinite(toc), np.maximum(toc, 0.0), np.nan)


def fit_toc_uranium(uranium: Any, toc: Any) -> Tuple[float, float, float]:
    """Line ``TOC = slope * U + intercept`` that best reproduces measured TOC.

    Parameters
    ----------
    uranium : array-like
        Uranium (ppm) from a spectral gamma ray, at the core sample depths.
    toc : array-like
        Measured TOC, wt%.

    Returns
    -------
    slope, intercept : float
        For :func:`toc_from_uranium`.
    rms : float
        Root-mean-square TOC misfit, wt%.
    """
    concentration, measured = _paired(uranium, toc, ("uranium", "toc"))
    design = np.column_stack([concentration, np.ones(concentration.size)])
    (slope, intercept), *_ = np.linalg.lstsq(design, measured, rcond=None)
    rms = float(np.sqrt(np.mean((design @ np.array([slope, intercept]) - measured) ** 2)))
    return float(slope), float(intercept), rms


def classify_source_rock(
    toc: Any, *, thresholds: Sequence[float] = SOURCE_ROCK_TOC_THRESHOLDS
) -> np.ndarray:
    """Source-rock quality by TOC (Peters and Cassa, 1994).

    Below 0.5 wt% poor, 0.5-1 fair, 1-2 good, 2-4 very good, above 4
    excellent. TOC alone does not make a source rock: kerogen type and
    maturity decide what it generated.

    Returns
    -------
    numpy.ndarray of object
        One of :data:`SOURCE_ROCK_CLASSES` per sample, ``""`` where TOC is missing.
    """
    limits = np.asarray(list(thresholds), dtype=float)
    if limits.size != 4 or np.any(np.diff(limits) <= 0):
        raise ValueError("thresholds must be four increasing TOC values in wt%")
    values = _values(toc)
    labels = np.full(values.shape, "", dtype=object)
    valid = np.isfinite(values)
    index = np.searchsorted(limits, values[valid], side="right")
    labels[valid] = np.asarray(SOURCE_ROCK_CLASSES, dtype=object)[index]
    return labels


@dataclass(repr=False)
class SourceRockResult:
    """ΔlogR and TOC along a well, with the baseline and LOM behind them.

    Attributes
    ----------
    depth : numpy.ndarray
        Measured depth, in ``depth_unit``.
    rt, porosity_log : numpy.ndarray
        Deep resistivity (ohm.m) and the porosity log of ``kind``.
    delta_log_r : numpy.ndarray
        ΔlogR on every sample.
    toc : numpy.ndarray
        TOC (wt%) on the fine-grained samples, NaN elsewhere.
    lom : float
        Level of organic metamorphism used.
    rt_baseline, porosity_baseline : float
        Baseline values of the overlay.
    toc_background : float
        TOC of the baseline shale (wt%), included in ``toc``.
    fine_grained : numpy.ndarray of bool, optional
        Samples TOC is reported on; None when every sample is.
    """

    depth: np.ndarray
    rt: np.ndarray
    porosity_log: np.ndarray
    delta_log_r: np.ndarray
    toc: np.ndarray
    lom: float
    rt_baseline: float
    porosity_baseline: float
    toc_background: float = 0.0
    kind: str = "sonic"
    rt_curve: str = "RDEP"
    porosity_curve: str = "DTC"
    depth_unit: str = "m"
    well_name: str = ""
    baseline_interval: Optional[Tuple[float, float]] = None
    fine_grained: Optional[np.ndarray] = None
    notes: list = field(default_factory=list)

    def __repr__(self) -> str:
        valid = np.isfinite(self.toc)
        if not valid.any():
            return f"SourceRockResult({self.kind}, LOM {self.lom:g}: no TOC computed)"
        return (
            f"SourceRockResult({self.kind} delta log R, LOM {self.lom:g}, baseline "
            f"{self.rt_baseline:.3g} ohm.m / {self.porosity_baseline:.4g}; TOC on {int(valid.sum())} samples, "
            f"median {np.nanmedian(self.toc):.2f}, P90 {np.nanpercentile(self.toc[valid], 90):.2f} wt%)"
        )

    def at(self, depth: Any) -> Dict[str, np.ndarray]:
        """ΔlogR and TOC interpolated at ``depth`` (same reference and unit as the well).

        TOC is NaN where the nearest log samples are not fine-grained.
        """
        z = np.asarray(depth, dtype=float)
        order = np.argsort(self.depth)
        base = self.depth[order]
        step = float(np.nanmedian(np.abs(np.diff(base)))) if base.size > 1 else 0.0
        out = {}
        for name, values in (("delta_log_r", self.delta_log_r), ("toc", self.toc)):
            series = np.asarray(values, dtype=float)[order]
            ok = np.isfinite(series) & np.isfinite(base)
            if ok.sum() < 2:
                out[name] = np.full(z.shape, np.nan)
                continue
            valid_depth, valid_values = base[ok], series[ok]
            value = np.interp(z, valid_depth, valid_values, left=np.nan, right=np.nan)
            # A gap of more than two log steps between valid samples is not bridged.
            upper = np.clip(np.searchsorted(valid_depth, z), 1, valid_depth.size - 1)
            gap = valid_depth[upper] - valid_depth[upper - 1]
            out[name] = np.where(gap <= 2 * step + 1e-9, value, np.nan)
        return out

    def calibrate(self, depth: Any, toc: Any) -> Tuple[float, float]:
        """Fit LOM to measured TOC (wt%) at sample depths; see :func:`fit_lom`.

        Uses this result's ``toc_background``. Returns the LOM and the RMS
        misfit. Rerun :func:`source_rock_from_well` with ``lom=`` to apply it.
        """
        return fit_lom(self.at(depth)["delta_log_r"], toc, toc_background=self.toc_background)

    def summary(self, top: Optional[float] = None, bottom: Optional[float] = None):
        """Thickness and TOC of each Peters and Cassa class in a depth window.

        Returns
        -------
        pandas.DataFrame
            One row per class: ``thickness`` (in ``depth_unit``), ``share (%)``
            of the rated thickness and ``mean TOC (wt%)``.
        """
        import pandas as pd

        window = np.isfinite(self.toc)
        if top is not None:
            window &= self.depth >= float(top)
        if bottom is not None:
            window &= self.depth <= float(bottom)
        step = float(np.nanmedian(np.abs(np.diff(self.depth)))) if self.depth.size > 1 else 0.0
        classes = classify_source_rock(self.toc)
        total = int(window.sum())
        rows = {}
        for label in SOURCE_ROCK_CLASSES:
            chosen = window & (classes == label)
            count = int(chosen.sum())
            rows[label] = {
                "thickness": count * step,
                "share (%)": 100.0 * count / total if total else np.nan,
                "mean TOC (wt%)": float(np.mean(self.toc[chosen])) if count else np.nan,
            }
        return pd.DataFrame.from_dict(rows, orient="index")

    def plot(self, *, core_depth: Any = None, core_toc: Any = None, top: Optional[float] = None,
             bottom: Optional[float] = None, title: Optional[str] = None, figsize: Tuple[float, float] = (7.5, 9.0)):
        """The ΔlogR overlay and the TOC track; see :func:`petrophys.visualization.delta_log_r_plot`."""
        from petrophys.visualization.source_rock import delta_log_r_plot

        return delta_log_r_plot(self, core_depth=core_depth, core_toc=core_toc, top=top, bottom=bottom,
                                title=title, figsize=figsize)


def _named_curve(well: Any, name: str) -> str:
    """The well's curve for a name the caller gave: its own name, or a standard name."""
    found = find_well_curve(well, name)
    if found is None:
        raise ValueError(f"The well has no curve {name!r}, by that name or as a standard name; "
                         f"it has {list(well.curves)}")
    return found


def source_rock_from_well(
    well: Any,
    *,
    lom: float,
    baseline: Optional[Tuple[float, float]] = None,
    rt_baseline: Optional[float] = None,
    porosity_baseline: Optional[float] = None,
    toc_background: float = 0.0,
    kind: str = "sonic",
    rt_curve: Optional[str] = None,
    porosity_curve: Optional[str] = None,
    fine_grained: Optional[Any] = None,
    add_curves: bool = False,
) -> SourceRockResult:
    """ΔlogR and TOC along a well (Passey et al., 1990).

    Parameters
    ----------
    well : Well
        Well with deep resistivity and a sonic, density or neutron log.
    lom : float
        Level of organic metamorphism (Hood et al., 1975), from measured
        maturity or :meth:`SourceRockResult.calibrate`. The calibration of
        Passey et al. covers LOM 6 to 12.
    baseline : (float, float), optional
        Top and bottom depth of an organic-lean, fine-grained interval where
        the two curves overlay. The baseline is the median of each log there (the median of
        log10 for resistivity), over the fine-grained samples when
        ``fine_grained`` is given.
    rt_baseline, porosity_baseline : float, optional
        Baseline values given directly; used as given, in place of ``baseline``.
    toc_background : float
        TOC of the baseline shale, wt%, added to every value: measured TOC in
        the baseline interval, or about 0.8 wt% for an average lean shale
        (Passey et al., 1990). 0 by default.
    kind : {"sonic", "density", "neutron"}
        Porosity log of the overlay; sonic is the original and most used.
    rt_curve, porosity_curve : str, optional
        Curves to use, by the well's names or standard names. By default the
        well's deep resistivity (``RDEP``) and its sonic (``DTC``), density
        (``RHOB``) or neutron (``NPHI``), each found through the curve-name
        mapping and the alias tables in their priority order: the true
        resistivity of an array tool's inversion ranks above its deepest
        curve. The result names the curves used. Each is converted by its
        unit label to ohm.m, us/ft, g/cc or v/v (a sonic in us/m, a density
        in kg/m3, a neutron in percent, a conductivity).
    fine_grained : array-like of bool, optional
        Samples of fine-grained rock, one per depth sample (e.g.
        ``well["VCL"].data > 0.5`` or a gamma-ray cut-off). TOC is reported on
        these samples and left blank elsewhere. Without it TOC is computed on
        every sample and is to be read in shale only.
    add_curves : bool
        Add ``DLOGR`` and ``TOC`` to the well.
    """
    kind = _kind(kind)
    lom = _lom(lom)
    background = _background(toc_background)
    notes: list = []
    depth = np.asarray(well.depth, dtype=float)
    if rt_curve is None:
        rt_curve = find_well_curve(well, "RDEP")
        if rt_curve is None:
            raise ValueError(Advice(
                f"No deep resistivity (RDEP or one of its aliases) among {list(well.curves)}; pass rt_curve=",
                ("rt_curve",)))
    else:
        rt_curve = _named_curve(well, rt_curve)
    if porosity_curve is None:
        standard = _POROSITY_CURVES[kind]
        porosity_curve = find_well_curve(well, standard)
        if porosity_curve is None:
            raise ValueError(Advice(
                f"No {kind} log ({standard} or one of its aliases) among {list(well.curves)}; pass porosity_curve=",
                ("porosity_curve",)))
    else:
        porosity_curve = _named_curve(well, porosity_curve)
    rt = standard_curve_values(well, rt_curve, "RDEP")
    porosity = standard_curve_values(well, porosity_curve, _POROSITY_CURVES[kind])
    if kind == "neutron" and np.nanmedian(porosity) > 1.5:
        raise ValueError(f"{porosity_curve} looks like percent; the neutron overlay takes v/v")

    mask = None
    if fine_grained is not None:
        mask = np.asarray(fine_grained, dtype=bool).reshape(-1)
        if mask.shape != depth.shape:
            raise ValueError(f"fine_grained has {mask.size} values; the well has {depth.size} depth samples")

    interval = None
    if (rt_baseline is None) != (porosity_baseline is None):
        raise ValueError(Advice("Give rt_baseline and porosity_baseline together, or baseline=(top, bottom)",
                                ("rt_baseline", "porosity_baseline", "baseline")))
    if rt_baseline is not None and porosity_baseline is not None:
        rt_base, porosity_base = float(rt_baseline), float(porosity_baseline)
        notes.append(f"Baseline as given: {rt_curve} {rt_base:.3g} ohm.m, {porosity_curve} {porosity_base:.4g}")
    else:
        if baseline is None:
            raise ValueError(Advice(
                "The overlay needs a baseline: baseline=(top, bottom) of an organic-lean shale, or "
                "rt_baseline= and porosity_baseline=", ("baseline", "rt_baseline", "porosity_baseline")))
        top, bottom = sorted(float(v) for v in baseline)
        interval = (top, bottom)
        chosen = (depth >= top) & (depth <= bottom) & np.isfinite(rt) & (rt > 0) & np.isfinite(porosity)
        if mask is not None:
            chosen &= mask
        if chosen.sum() < 5:
            raise ValueError(
                f"Only {int(chosen.sum())} usable samples between {top:g} and {bottom:g} {well.depth_unit}"
                f"{'' if mask is None else ' in fine-grained rock'}: too few for a baseline")
        rt_base = float(10.0 ** np.median(np.log10(rt[chosen])))
        porosity_base = float(np.median(porosity[chosen]))
        notes.append(
            f"Baseline from {int(chosen.sum())} samples at {top:g}-{bottom:g} {well.depth_unit}: "
            f"{rt_curve} {rt_base:.3g} ohm.m, {porosity_curve} {porosity_base:.4g}")

    low, high = PASSEY_LOM_RANGE
    if not low <= lom <= high:
        import warnings

        message = (f"LOM {lom:g} is outside {low:g}-{high:g}, the range the delta log R calibration covers "
                   "(Passey et al., 1990): read the TOC profile for its shape, not its level")
        notes.append(message)
        warnings.warn(message, UserWarning, stacklevel=external_stacklevel())

    separation = delta_log_r(rt, porosity, rt_base, porosity_base, kind=kind)
    toc = toc_from_delta_log_r(separation, lom, toc_background=background)
    if background:
        notes.append(f"TOC includes {background:g} wt% for the baseline shale (toc_background)")
    if mask is None:
        notes.append(Advice("No fine-grained mask: TOC computed on every sample; read it in shale only "
                            "(pass fine_grained=)", ("fine_grained",)))
    else:
        toc = np.where(mask, toc, np.nan)
        notes.append(f"TOC reported on {int(mask.sum())} fine-grained samples of {depth.size}; blank elsewhere")

    result = SourceRockResult(
        depth=depth, rt=rt, porosity_log=porosity, delta_log_r=separation, toc=toc, lom=lom,
        rt_baseline=rt_base, porosity_baseline=porosity_base, toc_background=background,
        kind=kind,
        rt_curve=rt_curve, porosity_curve=porosity_curve, depth_unit=str(well.depth_unit),
        well_name=str(getattr(well, "name", "") or ""), baseline_interval=interval, fine_grained=mask, notes=notes,
    )
    if add_curves:
        well.add_curve("DLOGR", separation, "", f"Delta log R ({kind} overlay on {rt_curve})")
        well.add_curve("TOC", toc, "wt%", f"Total organic carbon, delta log R at LOM {lom:g}")
    return result


__all__ = [
    "DELTA_LOG_R_SCALES",
    "PASSEY_LOM_RANGE",
    "SCHMOKER_HESTER_BAKKEN",
    "SOURCE_ROCK_CLASSES",
    "SOURCE_ROCK_TOC_THRESHOLDS",
    "SourceRockResult",
    "classify_source_rock",
    "delta_log_r",
    "fit_lom",
    "fit_toc_density",
    "fit_toc_uranium",
    "source_rock_from_well",
    "toc_from_delta_log_r",
    "toc_from_uranium",
    "toc_schmoker",
]
