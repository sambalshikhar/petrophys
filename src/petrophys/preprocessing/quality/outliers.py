"""
Statistical outlier flags for log samples.

- :func:`sigma_outliers` flags samples more than ``n_sigma`` standard
  deviations from the mean of the curve (the three-sigma rule).
- :func:`hampel_outliers` flags samples inconsistent with their neighbours:
  further from the median of a centred window than ``n_sigma`` times the
  scaled median absolute deviation of that window (the Hampel identifier;
  Pearson, 2002, IEEE Trans. Control Systems Technology 10(4)).
- :func:`moving_average_anomalies` flags samples whose departure from a
  centred moving average exceeds ``n_sigma`` standard deviations of all the
  departures.

Each returns an :class:`OutlierFlags`: 1 where a sample is flagged, 0 where
it is tested and kept, NaN where it cannot be tested (no value, or too few
neighbours). A window never reaches across a data gap when depths are given.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

#: Scale of the median absolute deviation to the standard deviation of a
#: normal distribution, 1/Phi^-1(3/4).
MAD_TO_SIGMA = 1.4826


@dataclass
class OutlierFlags:
    """Outlier flags for the samples of one curve.

    Attributes
    ----------
    flag : numpy.ndarray
        1 where flagged, 0 where tested and kept, NaN where not tested.
    reference : numpy.ndarray
        The value each sample is compared with: the mean, the window median
        or the moving average.
    limit : numpy.ndarray
        The largest departure from ``reference`` that is kept.
    method : str
        ``sigma``, ``hampel`` or ``moving_average``.
    """

    flag: np.ndarray
    reference: np.ndarray
    limit: np.ndarray
    method: str

    @property
    def count(self) -> int:
        """Number of flagged samples."""
        return int(np.count_nonzero(self.flag == 1.0))

    @property
    def tested(self) -> int:
        """Number of samples tested."""
        return int(np.count_nonzero(np.isfinite(self.flag)))

    def __repr__(self) -> str:
        return f"OutlierFlags(method={self.method!r}, flagged={self.count} of {self.tested} tested)"


def _values(values: Any) -> np.ndarray:
    return np.asarray(getattr(values, "data", values), dtype=float).reshape(-1)


def _runs(size: int, depth: Any, max_gap_factor: float) -> np.ndarray:
    """Run number of each sample: a run ends at a data gap or a missing depth."""
    if depth is None:
        return np.zeros(size, dtype=int)
    z = np.asarray(depth, dtype=float).reshape(-1)
    if z.size != size:
        raise ValueError(f"values has {size} samples and depth {z.size}")
    steps = np.abs(np.diff(z))
    positive = steps[np.isfinite(steps) & (steps > 0.0)]
    median_step = float(np.median(positive)) if positive.size else 0.0
    breaks = ~np.isfinite(steps)
    if median_step > 0.0:
        breaks |= steps > max_gap_factor * median_step
    return np.concatenate([[0], np.cumsum(breaks)])


def _windows(size: int, runs: np.ndarray, window: int):
    """Yield each sample with the indices of its centred window in its own run."""
    half = window // 2
    for i in range(size):
        lo = max(0, i - half)
        hi = min(size, i + half + 1)
        index = np.arange(lo, hi)
        yield i, index[runs[index] == runs[i]]


def _check_window(window: int) -> int:
    window = int(window)
    if window < 3:
        raise ValueError(f"window must be at least 3 samples, not {window}")
    return window if window % 2 else window + 1


def sigma_outliers(values: Any, n_sigma: float = 3.0) -> OutlierFlags:
    """Flag samples more than ``n_sigma`` standard deviations from the mean.

    The mean and the (population) standard deviation are those of all finite
    samples, as :func:`petrophys.evaluation.summaries.curve_statistics`
    reports them; a constant curve has no outliers.

    Parameters
    ----------
    values : array-like or Curve
        Curve samples.
    n_sigma : float
        Number of standard deviations allowed.

    Returns
    -------
    OutlierFlags

    Examples
    --------
    >>> sigma_outliers([1.0] * 20 + [9.0]).count
    1
    """
    data = _values(values)
    finite = np.isfinite(data)
    mean = float(np.mean(data[finite])) if finite.any() else float("nan")
    sd = float(np.std(data[finite])) if finite.any() else float("nan")
    limit = n_sigma * sd
    flag = np.where(finite, (np.abs(data - mean) > limit).astype(float), np.nan)
    return OutlierFlags(flag, np.full(data.size, mean), np.full(data.size, limit), "sigma")


def hampel_outliers(
    values: Any,
    depth: Any = None,
    *,
    window: int = 11,
    n_sigma: float = 3.0,
    max_gap_factor: float = 3.0,
) -> OutlierFlags:
    """Flag samples inconsistent with their neighbours (Hampel identifier).

    A sample is flagged where it lies further from the median of the centred
    ``window`` of samples around it than ``n_sigma`` times 1.4826 times the
    median absolute deviation of that window. A sample whose window holds
    fewer than half its length of finite values is not tested. Where more than
    half the window has one value (deviation 0), any other value is flagged.

    Parameters
    ----------
    values : array-like or Curve
        Curve samples, e.g. DTC.
    depth : array-like, optional
        Depth of each sample; a window does not cross a data gap.
    window : int
        Samples in the window (odd; an even number is raised by one).
    n_sigma : float
        Number of scaled deviations allowed.
    max_gap_factor : float
        Step, in median steps, that is a data gap.

    Returns
    -------
    OutlierFlags

    Examples
    --------
    >>> hampel_outliers([80.0, 81, 80, 82, 81, 120, 80, 81, 82, 80, 81]).count
    1
    """
    data = _values(values)
    window = _check_window(window)
    runs = _runs(data.size, depth, max_gap_factor)
    reference = np.full(data.size, np.nan)
    limit = np.full(data.size, np.nan)
    flag = np.full(data.size, np.nan)
    for i, index in _windows(data.size, runs, window):
        local = data[index]
        local = local[np.isfinite(local)]
        if not np.isfinite(data[i]) or local.size < window // 2 + 1:
            continue
        median = float(np.median(local))
        scale = MAD_TO_SIGMA * float(np.median(np.abs(local - median)))
        reference[i] = median
        limit[i] = n_sigma * scale
        flag[i] = float(abs(data[i] - median) > limit[i])
    return OutlierFlags(flag, reference, limit, "hampel")


def moving_average_anomalies(
    values: Any,
    depth: Any = None,
    *,
    window: int = 3,
    n_sigma: float = 2.0,
    min_deviation: float = 0.0,
    max_gap_factor: float = 3.0,
) -> OutlierFlags:
    """Flag samples that depart from their centred moving average.

    The moving average of each sample is the mean of the ``window`` samples
    centred on it; a sample without a full window of finite values in its
    run (the ends of a run, next to a gap) is not tested. A sample is
    flagged where its departure from the moving average exceeds the larger of
    ``n_sigma`` standard deviations of all the departures and
    ``min_deviation``. For a window given as a length, divide the length by
    the depth step: 0.5 m at a 0.5 ft (0.1524 m) step is 3 samples.

    Parameters
    ----------
    values : array-like or Curve
        Curve samples, e.g. SW.
    depth : array-like, optional
        Depth of each sample; a window does not cross a data gap.
    window : int
        Samples in the moving average (odd; an even number is raised by one).
    n_sigma : float
        Number of standard deviations of the departures allowed.
    min_deviation : float
        Smallest departure flagged, in the curve's unit.
    max_gap_factor : float
        Step, in median steps, that is a data gap.

    Returns
    -------
    OutlierFlags

    Examples
    --------
    >>> sw = [0.2, 0.21, 0.2, 0.22, 0.21, 0.6, 0.2, 0.21, 0.2, 0.22, 0.21, 0.2]
    >>> int(np.nansum(moving_average_anomalies(sw).flag[5]))
    1
    """
    data = _values(values)
    window = _check_window(window)
    runs = _runs(data.size, depth, max_gap_factor)
    average = np.full(data.size, np.nan)
    for i, index in _windows(data.size, runs, window):
        local = data[index]
        if index.size == window and np.all(np.isfinite(local)):
            average[i] = float(np.mean(local))
    departure = data - average
    tested = np.isfinite(departure)
    sd = float(np.std(departure[tested])) if tested.any() else float("nan")
    limit = max(n_sigma * sd, float(min_deviation)) if np.isfinite(sd) else float("nan")
    flag = np.where(tested, (np.abs(departure) > limit).astype(float), np.nan)
    return OutlierFlags(flag, average, np.full(data.size, limit), "moving_average")


__all__ = [
    "MAD_TO_SIGMA",
    "OutlierFlags",
    "hampel_outliers",
    "moving_average_anomalies",
    "sigma_outliers",
]
