"""
Curve statistics: the summary statistics petrophys reports for the samples of a
curve over an interval or a lithology group.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import numpy as np

from petrophys._internal.benchmark import reproducing_benchmark

# The statistics the reference context reports per curve, in its order.
STATISTICS = (
    "minimum",
    "maximum",
    "arithmetic_mean",
    "geometric_mean",
    "harmonic_mean",
    "third_power_average",
    "median",
    "mode",
    "standard_deviation",
)


def _as_float_array(values: Any) -> np.ndarray:
    arr = np.asarray(getattr(values, "data", values))
    if np.issubdtype(arr.dtype, np.number):
        return arr.astype(float).reshape(-1)
    output = np.full(arr.size, np.nan, dtype=float)
    for idx, value in enumerate(arr.reshape(-1)):
        try:
            output[idx] = float(value)
        except (TypeError, ValueError):
            output[idx] = np.nan
    return output


def percentile_key(p: float) -> str:
    """The key of a percentile in :func:`curve_statistics`: ``10`` -> ``p10``, ``2.5`` -> ``p2.5``."""
    return f"p{float(p):g}"


def curve_statistics(
    values: Any,
    percentiles: Iterable[float] = (),
) -> Optional[Dict[str, float]]:
    """Summary statistics of the finite samples of a curve.

    The statistics the reference context reports for a curve over a lithology
    group, unrounded: minimum, maximum, arithmetic mean, geometric and harmonic
    means, the third-power average (cube root of the mean cube), median, mode
    of the values rounded to 4 decimals and the population standard deviation;
    with the variance, the sample count and any requested percentiles.

    The geometric and harmonic means are over all finite samples, as defined
    for non-negative values: a zero sample makes both 0 (its logarithm and
    reciprocal are unbounded), and a negative sample leaves them undefined
    (NaN). So geometric mean <= arithmetic mean always holds. The benchmark
    reproduction takes both over the positive samples only (0 without any).

    Parameters
    ----------
    values : array-like or Curve
        Curve samples. Non-numeric and non-finite values are ignored.
    percentiles : iterable of float, optional
        Percentiles (0-100) to add, each under :func:`percentile_key`
        (``p10``, ``p2.5``).

    Returns
    -------
    dict or None
        ``count``, the :data:`STATISTICS`, ``variance`` and the requested
        percentiles; None when there is no finite sample.

    Examples
    --------
    >>> stats = curve_statistics([0.1, 0.2, float("nan"), 0.3], percentiles=[50])
    >>> stats["count"], round(stats["arithmetic_mean"], 6), round(stats["p50"], 6)
    (3, 0.2, 0.2)
    """
    arr = _as_float_array(values)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None

    positive = finite[finite > 0]
    rounded = np.round(finite, 4)
    unique, counts = np.unique(rounded, return_counts=True)
    mode_value = float(unique[int(np.argmax(counts))]) if unique.size else float(finite[0])

    if reproducing_benchmark():
        if positive.size:
            geometric_mean = float(np.exp(np.nanmean(np.log(positive))))
            harmonic_mean = float(positive.size / np.sum(1.0 / positive))
        else:
            geometric_mean = 0.0
            harmonic_mean = 0.0
    elif np.any(finite < 0):
        geometric_mean = harmonic_mean = float("nan")
    elif positive.size < finite.size:
        geometric_mean = harmonic_mean = 0.0
    else:
        geometric_mean = float(np.exp(np.mean(np.log(finite))))
        harmonic_mean = float(finite.size / np.sum(1.0 / finite))

    stats: Dict[str, float] = {
        "count": int(finite.size),
        "minimum": float(np.nanmin(finite)),
        "maximum": float(np.nanmax(finite)),
        "arithmetic_mean": float(np.nanmean(finite)),
        "geometric_mean": geometric_mean,
        "harmonic_mean": harmonic_mean,
        "third_power_average": float(np.cbrt(np.nanmean(np.power(finite, 3)))),
        "median": float(np.nanmedian(finite)),
        "mode": mode_value,
        "standard_deviation": float(np.nanstd(finite)),
        "variance": float(np.nanvar(finite)),
    }
    for p in percentiles:
        if not 0.0 <= float(p) <= 100.0:
            raise ValueError(f"percentile {p} is outside 0-100")
        stats[percentile_key(p)] = float(np.percentile(finite, float(p)))
    return stats


def zone_statistics(
    well: Any,
    zones: Any,
    curves: Optional[Iterable[str]] = None,
    *,
    percentiles: Iterable[float] = (10, 50, 90),
    rank: Optional[str] = None,
    **zone_options: Any,
):
    """Statistics of each curve in each zone, as a long table.

    Parameters
    ----------
    well : Well
        Well with the curves.
    zones : DataFrame, path, list or mapping
        Zones as :func:`petrophys.read_formations` reads them: a CSV/Excel
        file or DataFrame of formation tops, a list of ``{"name", "top",
        "bottom"}`` dicts, or ``{name: top}``. Give bottoms for every zone
        or for none; without bottoms a zone ends at the next zone's top (the
        last at the well's bottom).
    curves : iterable of str, optional
        Curves to summarise; by default every numeric curve with data.
    percentiles : iterable of float
        Percentiles added to each row (``p10``, ``p50``, ``p90``).
    rank : str, optional
        Keep one level of a hierarchical tops table (``"formation"``).
    **zone_options
        Passed to :func:`petrophys.read_formations`, e.g. ``sheet_name``,
        ``columns={"formation_name": "Surface", "top_depth": "MD"}`` or
        ``well_name`` for a multi-well table.

    Returns
    -------
    pandas.DataFrame
        One row per zone and curve: ``zone``, ``top``, ``bottom``,
        ``thickness``, ``curve``, ``unit``, ``samples`` (in the zone),
        ``coverage`` (percent with a value) and the :func:`curve_statistics`
        of the finite samples. A sample at a boundary belongs to the zone
        below it.
    """
    import pandas as pd

    from petrophys.io.geology_reader import read_formations

    table = read_formations(zones, well=well, rank=rank, **zone_options)
    depth = np.asarray(well.depth, dtype=float)
    well_bottom = float(np.nanmax(depth))
    tops = table["top_depth"].astype(float).to_numpy()
    bottoms = table["bottom_depth"].astype(float).to_numpy() if "bottom_depth" in table else np.full(tops.size, np.nan)
    order = np.argsort(tops, kind="stable")
    names = list(curves) if curves is not None else [
        name for name in well.curves
        if np.issubdtype(np.asarray(well.get(name).data).dtype, np.number)
        and np.isfinite(np.asarray(well.get(name).data, dtype=float)).any()
    ]
    missing = [name for name in names if well.get(name) is None]
    if missing:
        raise ValueError(f"No curve {missing} on the well")
    rows = []
    for position, index in enumerate(order):
        top = tops[index]
        bottom = bottoms[index]
        if not np.isfinite(bottom):
            later = tops[order[position + 1:]]
            later = later[later > top]
            bottom = float(later.min()) if later.size else well_bottom
        last = bottom >= well_bottom
        in_zone = (depth >= top) & ((depth <= bottom) if last else (depth < bottom))
        count = int(in_zone.sum())
        for name in names:
            curve = well.get(name)
            values = np.asarray(curve.data, dtype=float)[in_zone]
            stats = curve_statistics(values, percentiles) if count else None
            row = {
                "zone": str(table["formation_name"].iloc[index]), "top": float(top), "bottom": float(bottom),
                "thickness": float(bottom - top), "curve": name, "unit": str(getattr(curve, "unit", "") or ""),
                "samples": count,
                "coverage": round(100.0 * (stats["count"] if stats else 0) / count, 2) if count else 0.0,
            }
            if stats:
                row.update(stats)
            rows.append(row)
    return pd.DataFrame(rows)


def linear_regression(
    x: Any,
    y: Any,
    *,
    log_x: bool = False,
    log_y: bool = False,
) -> Optional[Dict[str, float]]:
    """Least-squares line of ``y`` on ``x`` and their Pearson correlation.

    Ordinary least squares over the samples where both values are finite
    (and positive for a logarithmic axis). The Pearson coefficient ``r`` is
    the covariance of the pairs over the product of their standard
    deviations; ``r_squared`` is the share of the variance of ``y`` the line
    explains. With ``x`` the depth, ``slope`` is the trend of ``y`` per depth
    unit (multiply by 100 for a trend per 100 ft or m); with ``x`` NPHI and
    ``y`` RHOB, it is the slope of the empirical density-neutron line.

    Parameters
    ----------
    x, y : array-like or Curve
        Paired samples, e.g. PHIT and PERM, or depth and PHIT.
    log_x, log_y : bool
        Fit against the base-10 logarithm of ``x`` or ``y`` (permeability).

    Returns
    -------
    dict or None
        ``count`` (pairs used), ``slope``, ``intercept``, ``pearson_r`` and
        ``r_squared``; ``pearson_r`` and ``r_squared`` are NaN where ``y`` is
        constant. None with fewer than 3 pairs or a constant ``x``.

    Examples
    --------
    >>> fit = linear_regression([1.0, 2.0, 3.0, 4.0], [2.0, 4.1, 5.9, 8.0])
    >>> fit["count"], round(fit["slope"], 3), round(fit["pearson_r"], 4)
    (4, 1.98, 0.9995)
    >>> round(linear_regression([0.1, 0.2, 0.3], [1.0, 10.0, 100.0], log_y=True)["slope"], 6)
    10.0
    """
    xs = _as_float_array(x)
    ys = _as_float_array(y)
    if xs.size != ys.size:
        raise ValueError(f"x has {xs.size} samples and y {ys.size}; give paired samples")
    keep = np.isfinite(xs) & np.isfinite(ys)
    if log_x:
        keep &= xs > 0
    if log_y:
        keep &= ys > 0
    xs = np.log10(xs[keep]) if log_x else xs[keep]
    ys = np.log10(ys[keep]) if log_y else ys[keep]
    if xs.size < 3 or np.ptp(xs) == 0.0:
        return None
    dx = xs - xs.mean()
    dy = ys - ys.mean()
    sxx = float(np.sum(dx * dx))
    syy = float(np.sum(dy * dy))
    slope = float(np.sum(dx * dy)) / sxx
    r = float(np.sum(dx * dy)) / float(np.sqrt(sxx * syy)) if syy > 0.0 else float("nan")
    return {
        "count": int(xs.size),
        "slope": slope,
        "intercept": float(ys.mean() - slope * xs.mean()),
        "pearson_r": r,
        "r_squared": r * r,
    }


def _label_missing(label: Any) -> bool:
    if label is None:
        return True
    if isinstance(label, (float, np.floating)) and not np.isfinite(label):
        return True
    return isinstance(label, str) and not label.strip()


def class_statistics(
    values: Any,
    classes: Any,
    percentiles: Iterable[float] = (),
) -> Dict[str, Dict[str, float]]:
    """Statistics of a curve within each class of a class curve.

    The :func:`curve_statistics` of the samples of ``values`` that carry each
    label of ``classes``, for example a permeability or quality index within
    each hydraulic flow unit or reservoir class.

    Parameters
    ----------
    values : array-like or Curve
        Curve samples.
    classes : array-like or Curve
        The class of each sample (labels or codes). A missing label (None,
        NaN or empty text) belongs to no class.
    percentiles : iterable of float, optional
        Percentiles (0-100) added to each class.

    Returns
    -------
    dict
        Label to its statistics, in order of first occurrence: ``samples``
        (samples with the label) and, where any value is finite, the
        :func:`curve_statistics` of those values; else ``count`` 0.

    Examples
    --------
    >>> stats = class_statistics([1.0, 2.0, 3.0, 10.0], ["A", "A", "A", "B"])
    >>> stats["A"]["arithmetic_mean"], stats["B"]["samples"]
    (2.0, 1)
    """
    data = _as_float_array(values)
    labels = np.asarray(getattr(classes, "data", classes), dtype=object).reshape(-1)
    if labels.size != data.size:
        raise ValueError(f"values has {data.size} samples and classes {labels.size}")
    keys = [None if _label_missing(label) else str(label) for label in labels]
    order: Dict[str, None] = {}
    for key in keys:
        if key is not None:
            order.setdefault(key, None)
    key_array = np.asarray(keys, dtype=object)
    result: Dict[str, Dict[str, float]] = {}
    for key in order:
        members = key_array == key
        stats = curve_statistics(data[members], percentiles)
        result[key] = {"samples": int(members.sum()), **(stats or {"count": 0})}
    return result


def flagged_intervals(
    flag: Any,
    depth: Any,
    *,
    of: Any = None,
    max_gap_factor: float = 3.0,
) -> Dict[str, Any]:
    """Count the samples where a flag or condition holds, and the depth runs they form.

    For a flag curve (CROSSOVER_FLAG, NET_PAY) or a joint condition such as
    ``(PERM > 10) & (FZI > 2)``: how many samples hold it, out of how many,
    their thickness and the depth intervals of consecutive flagged samples.
    An interval runs from the depth of its first to its last sample, as the
    context's class intervals do; it ends at an unflagged sample or a data
    gap (a step longer than ``max_gap_factor`` times the median step).

    Parameters
    ----------
    flag : array-like or Curve
        True or non-zero where the condition holds; NaN where it is
        undefined.
    depth : array-like
        Depth of each sample.
    of : array-like, optional
        True at the samples counted as the whole, e.g. where every curve of
        the condition has a value. Default: every sample with a defined flag.
    max_gap_factor : float
        Step, in median steps, that breaks an interval.

    Returns
    -------
    dict
        ``count`` (flagged samples), ``samples`` (the whole), ``fraction``,
        ``thickness`` (of the flagged samples' cells, in depth units) and
        ``intervals``: a list of ``[top, bottom]``.

    Examples
    --------
    >>> runs = flagged_intervals([0, 1, 1, 0, 1], [100.0, 100.5, 101.0, 101.5, 102.0])
    >>> runs["count"], runs["samples"], runs["intervals"]
    (3, 5, [[100.5, 101.0], [102.0, 102.0]])
    """
    from petrophys._internal.analysis_helpers import cell_thickness

    raw = _as_float_array(flag)
    z = np.asarray(depth, dtype=float).reshape(-1)
    if raw.size != z.size:
        raise ValueError(f"flag has {raw.size} samples and depth {z.size}")
    defined = np.isfinite(raw)
    whole = defined if of is None else np.asarray(getattr(of, "data", of), dtype=bool).reshape(-1) & defined
    flagged = whole & (raw != 0.0)
    thickness = cell_thickness(z, max_gap_factor)
    steps = np.abs(np.diff(z))
    positive = steps[np.isfinite(steps) & (steps > 0.0)]
    median_step = float(np.median(positive)) if positive.size else 0.0
    gap = ~np.isfinite(steps) | ((steps > max_gap_factor * median_step) if median_step > 0.0 else False)
    intervals = []
    start = None
    for i in range(z.size):
        if flagged[i] and start is None:
            start = i
        ends = start is not None and (i == z.size - 1 or not flagged[i + 1] or bool(gap[i]))
        if ends:
            intervals.append([float(z[start]), float(z[i])])
            start = None
    samples = int(whole.sum())
    count = int(flagged.sum())
    return {
        "count": count,
        "samples": samples,
        "fraction": count / samples if samples else float("nan"),
        "thickness": float(np.nansum(thickness[flagged])),
        "intervals": intervals,
    }


__all__ = [
    "STATISTICS",
    "class_statistics",
    "curve_statistics",
    "flagged_intervals",
    "linear_regression",
    "percentile_key",
    "zone_statistics",
]
