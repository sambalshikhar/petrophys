"""Seismic reflectivity from well logs: AVO and synthetic seismograms.

**Reflection coefficients.** A plane P wave meeting the interface between
two isotropic elastic layers is partly reflected. Its amplitude depends on
the angle of incidence and on the contrasts of P velocity, S velocity and
density:

- :func:`zoeppritz_pp`: the exact P-P coefficient (Zoeppritz, 1919), in the
  form of Aki and Richards (1980).
- :func:`aki_richards`: their linear approximation for small contrasts.
- :func:`shuey`: Shuey's (1985) rearrangement of it,
  ``R(theta) = R0 + G * sin(theta)**2 + F * (tan(theta)**2 - sin(theta)**2)``,
  whose first two terms give the intercept ``R0`` and gradient ``G`` of AVO
  analysis.

**AVO classes.** The top of a gas sand is classed by its intercept and
gradient (Rutherford and Williams, 1989; Castagna and Swan, 1997): class I
a hard sand that dims with offset, class II a near-zero intercept, class III
a soft sand that brightens with offset, class IV a soft sand that dims.

**Synthetic seismogram.** The logs are converted from depth to two-way time
by integrating the sonic, the reflection coefficients of the layered model
are computed at each angle and convolved with a wavelet
(:func:`synthetic_from_well`, :func:`ricker_wavelet`). The synthetic is
primaries-only: no multiples, transmission loss, attenuation or moveout.

Velocities are in m/s, densities in g/cc, angles in degrees.

References
----------
Aki, K. and Richards, P.G. (1980). *Quantitative Seismology: Theory and
Methods*. W.H. Freeman, San Francisco.

Castagna, J.P. and Swan, H.W. (1997). Principles of AVO crossplotting. *The
Leading Edge* 16(4), 337-344.

Ricker, N. (1953). The form and laws of propagation of seismic wavelets.
*Geophysics* 18(1), 10-40.

Rutherford, S.R. and Williams, R.H. (1989). Amplitude-versus-offset
variations in gas sands. *Geophysics* 54(6), 680-688.

Shuey, R.T. (1985). A simplification of the Zoeppritz equations.
*Geophysics* 50(4), 609-614.

Zoeppritz, K. (1919). Erdbebenwellen VIII B: Ueber Reflexion und Durchgang
seismischer Wellen durch Unstetigkeitsflaechen. *Goettinger Nachrichten* 1,
66-84.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from petrophys._internal.curve_lookup import find_well_curve, standard_curve_values

AVO_CLASSES: Tuple[str, str, str, str] = ("I", "II", "III", "IV")


def _layers(*values: Any) -> Tuple[np.ndarray, ...]:
    arrays = np.broadcast_arrays(*(np.asarray(getattr(v, "data", v), dtype=float) for v in values))
    return tuple(np.array(a, dtype=float) for a in arrays)


def _angles(angles: Any) -> np.ndarray:
    theta = np.asarray(angles, dtype=float)
    if np.any(theta[np.isfinite(theta)] < 0) or np.any(theta[np.isfinite(theta)] >= 90):
        raise ValueError("Angles of incidence must be 0 or more and below 90 degrees")
    radians: np.ndarray = np.radians(theta)
    return radians


def zoeppritz_pp(vp1: Any, vs1: Any, rho1: Any, vp2: Any, vs2: Any, rho2: Any, angles: Any) -> Any:
    """Exact P-P reflection coefficient of an interface (Zoeppritz; Aki and Richards, 1980).

    Parameters
    ----------
    vp1, vs1, rho1 : float or array-like
        P velocity, S velocity (m/s) and density (g/cc) of the upper layer.
    vp2, vs2, rho2 : float or array-like
        The same for the lower layer.
    angles : float or array-like
        Angles of incidence of the P wave in the upper layer, degrees.

    Returns
    -------
    numpy.ndarray or float
        The reflection coefficient at each angle. Beyond the critical angle
        the coefficient is complex; its real part is returned there.
    """
    theta = _angles(angles)
    a1, b1, r1, a2, b2, r2, theta = _layers(vp1, vs1, rho1, vp2, vs2, rho2, theta)
    scalar = all(np.ndim(v) == 0 for v in (vp1, vs1, rho1, vp2, vs2, rho2, angles))
    p = np.sin(theta) / a1                               # ray parameter
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_i1 = np.sqrt(1.0 - (p * a1) ** 2 + 0j)
        cos_i2 = np.sqrt(1.0 - (p * a2) ** 2 + 0j)
        cos_j1 = np.sqrt(1.0 - (p * b1) ** 2 + 0j)
        cos_j2 = np.sqrt(1.0 - (p * b2) ** 2 + 0j)
        a = r2 * (1.0 - 2.0 * (b2 * p) ** 2) - r1 * (1.0 - 2.0 * (b1 * p) ** 2)
        b = r2 * (1.0 - 2.0 * (b2 * p) ** 2) + 2.0 * r1 * (b1 * p) ** 2
        c = r1 * (1.0 - 2.0 * (b1 * p) ** 2) + 2.0 * r2 * (b2 * p) ** 2
        d = 2.0 * (r2 * b2 ** 2 - r1 * b1 ** 2)
        e = b * cos_i1 / a1 + c * cos_i2 / a2
        f = b * cos_j1 / b1 + c * cos_j2 / b2
        g = a - d * (cos_i1 / a1) * (cos_j2 / b2)
        h = a - d * (cos_i2 / a2) * (cos_j1 / b1)
        determinant = e * f + g * h * p ** 2
        coefficient = ((b * cos_i1 / a1 - c * cos_i2 / a2) * f
                       - (a + d * (cos_i1 / a1) * (cos_j2 / b2)) * h * p ** 2) / determinant
    result = np.real(coefficient)
    return float(result) if scalar else result


def _contrasts(vp1, vs1, rho1, vp2, vs2, rho2):
    a1, b1, r1, a2, b2, r2 = _layers(vp1, vs1, rho1, vp2, vs2, rho2)
    vp, vs, rho = 0.5 * (a1 + a2), 0.5 * (b1 + b2), 0.5 * (r1 + r2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a2 - a1) / vp, (b2 - b1) / vs, (r2 - r1) / rho, (vs / vp) ** 2


def aki_richards(vp1: Any, vs1: Any, rho1: Any, vp2: Any, vs2: Any, rho2: Any, angles: Any) -> Any:
    """Linearised P-P reflection coefficient of Aki and Richards (1980).

    ``R = 0.5 * (1 - 4 k sin^2) * drho/rho + dVp/Vp / (2 cos^2) - 4 k sin^2 * dVs/Vs``
    with ``k = (Vs/Vp)**2`` of the mean properties. Valid for small contrasts
    and angles well below the critical angle. Parameters as
    :func:`zoeppritz_pp`.
    """
    theta = _angles(angles)
    d_vp, d_vs, d_rho, k = _contrasts(vp1, vs1, rho1, vp2, vs2, rho2)
    d_vp, d_vs, d_rho, k, theta = np.broadcast_arrays(d_vp, d_vs, d_rho, k, theta)
    sin2 = np.sin(theta) ** 2
    result = (0.5 * (1.0 - 4.0 * k * sin2) * d_rho + d_vp / (2.0 * np.cos(theta) ** 2) - 4.0 * k * sin2 * d_vs)
    scalar = all(np.ndim(v) == 0 for v in (vp1, vs1, rho1, vp2, vs2, rho2, angles))
    return float(result) if scalar else np.array(result)


def avo_intercept_gradient(vp1: Any, vs1: Any, rho1: Any, vp2: Any, vs2: Any, rho2: Any) -> Tuple[Any, Any]:
    """AVO intercept ``R0`` and gradient ``G`` of an interface (Shuey, 1985).

    ``R0 = 0.5 * (dVp/Vp + drho/rho)`` and
    ``G = 0.5 * dVp/Vp - 2 * (Vs/Vp)**2 * (drho/rho + 2 * dVs/Vs)``.
    Parameters as :func:`zoeppritz_pp`; scalars give floats.
    """
    d_vp, d_vs, d_rho, k = _contrasts(vp1, vs1, rho1, vp2, vs2, rho2)
    intercept = 0.5 * (d_vp + d_rho)
    gradient = 0.5 * d_vp - 2.0 * k * (d_rho + 2.0 * d_vs)
    if all(np.ndim(v) == 0 for v in (vp1, vs1, rho1, vp2, vs2, rho2)):
        return float(intercept), float(gradient)
    return intercept, gradient


def shuey(vp1: Any, vs1: Any, rho1: Any, vp2: Any, vs2: Any, rho2: Any, angles: Any, *, terms: int = 3) -> Any:
    """Shuey's (1985) approximation of the P-P reflection coefficient.

    ``terms=2`` gives ``R0 + G * sin(theta)**2``, good to about 30 degrees;
    ``terms=3`` adds the far-angle term ``0.5 * dVp/Vp * (tan^2 - sin^2)``.
    Parameters as :func:`zoeppritz_pp`.
    """
    if terms not in (2, 3):
        raise ValueError("terms must be 2 or 3")
    theta = _angles(angles)
    d_vp, d_vs, d_rho, k = _contrasts(vp1, vs1, rho1, vp2, vs2, rho2)
    d_vp, d_vs, d_rho, k, theta = np.broadcast_arrays(d_vp, d_vs, d_rho, k, theta)
    sin2 = np.sin(theta) ** 2
    result = 0.5 * (d_vp + d_rho) + (0.5 * d_vp - 2.0 * k * (d_rho + 2.0 * d_vs)) * sin2
    if terms == 3:
        result = result + 0.5 * d_vp * (np.tan(theta) ** 2 - sin2)
    scalar = all(np.ndim(v) == 0 for v in (vp1, vs1, rho1, vp2, vs2, rho2, angles))
    return float(result) if scalar else np.array(result)


def avo_class(intercept: Any, gradient: Any, *, class_ii_limit: float = 0.02) -> Any:
    """AVO class of the top of a sand from its intercept and gradient.

    Rutherford and Williams (1989) classes I to III, with class IV of
    Castagna and Swan (1997):

    - ``"I"``: intercept above ``class_ii_limit``, gradient negative.
    - ``"II"``: intercept within ``class_ii_limit`` of zero, gradient negative.
    - ``"III"``: intercept below ``-class_ii_limit``, gradient negative.
    - ``"IV"``: intercept negative, gradient positive.

    Any other combination (a positive intercept with a positive gradient)
    is outside the scheme and gives ``""``.

    Parameters
    ----------
    intercept, gradient : float or array-like
        From :func:`avo_intercept_gradient`, for the top of the sand.
    class_ii_limit : float
        Half-width of the near-zero intercept band of class II; 0.02 by default.
    """
    r0, g = _layers(intercept, gradient)
    labels = np.full(r0.shape, "", dtype=object)
    falling = g < 0
    labels[falling & (r0 > class_ii_limit)] = "I"
    labels[falling & (np.abs(r0) <= class_ii_limit)] = "II"
    labels[falling & (r0 < -class_ii_limit)] = "III"
    labels[(g >= 0) & (r0 < 0)] = "IV"
    return str(labels[()]) if labels.ndim == 0 else labels


def ricker_wavelet(frequency_hz: float, *, dt_s: float = 0.002, length_s: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-phase Ricker wavelet (Ricker, 1953).

    ``w(t) = (1 - 2 (pi f t)**2) * exp(-(pi f t)**2)`` with peak frequency ``f``.

    Parameters
    ----------
    frequency_hz : float
        Peak frequency, Hz.
    dt_s : float
        Sample interval, s; 0.002 by default.
    length_s : float, optional
        Total length, s; by default long enough for the side lobes to die out.

    Returns
    -------
    time, amplitude : numpy.ndarray
        Time from the wavelet's centre (s) and amplitude, peak 1. The number
        of samples is odd.
    """
    frequency = float(frequency_hz)
    dt = float(dt_s)
    if not (frequency > 0 and dt > 0):
        raise ValueError("frequency_hz and dt_s must be positive")
    if frequency > 0.5 / dt:
        raise ValueError(f"A {frequency:g} Hz wavelet needs a sample interval below {0.5 / frequency:g} s")
    length = 3.0 / frequency if length_s is None else float(length_s)
    half = max(1, int(round(0.5 * length / dt)))
    time = np.arange(-half, half + 1) * dt
    argument = (np.pi * frequency * time) ** 2
    return time, (1.0 - 2.0 * argument) * np.exp(-argument)


@dataclass(repr=False)
class SyntheticSeismogram:
    """Synthetic seismogram of a well, on two-way time.

    Attributes
    ----------
    time : numpy.ndarray
        Two-way time below the top of the logs, s.
    angles : numpy.ndarray
        Angles of incidence of the traces, degrees.
    traces : numpy.ndarray
        Amplitudes, shape ``(time samples, angles)``.
    reflectivity : numpy.ndarray
        Reflection coefficients before the wavelet, same shape.
    depth_at_time : numpy.ndarray
        Depth of each time sample, in ``depth_unit``.
    time_at_depth : numpy.ndarray
        Two-way time of each log depth sample, s.
    impedance : numpy.ndarray
        Acoustic impedance on time, g/cc.km/s.
    """

    time: np.ndarray
    angles: np.ndarray
    traces: np.ndarray
    reflectivity: np.ndarray
    depth_at_time: np.ndarray
    time_at_depth: np.ndarray
    impedance: np.ndarray
    frequency_hz: float
    depth_unit: str = "m"
    well_name: str = ""
    notes: list = field(default_factory=list)

    def __repr__(self) -> str:
        return (
            f"SyntheticSeismogram({self.traces.shape[0]} samples at {1000.0 * (self.time[1] - self.time[0]):g} ms, "
            f"{self.time[-1]:.3f} s two-way time; {self.angles.size} angle(s) "
            f"{self.angles.min():g}-{self.angles.max():g} deg; {self.frequency_hz:g} Hz Ricker)"
        )

    def plot(self, *, top: Optional[float] = None, bottom: Optional[float] = None, gain: float = 1.0,
             title: Optional[str] = None, figsize: Tuple[float, float] = (8.0, 9.0)):
        """Impedance and the angle gather; see :func:`petrophys.visualization.synthetic_plot`."""
        from petrophys.visualization.synthetic import synthetic_plot

        return synthetic_plot(self, top=top, bottom=bottom, gain=gain, title=title, figsize=figsize)


def synthetic_from_well(
    well: Any,
    *,
    angles: Sequence[float] = (0.0,),
    frequency_hz: float = 30.0,
    dt_s: float = 0.002,
    density_curve: str = "RHOB",
    dtc_curve: Optional[str] = None,
    dts_curve: Optional[str] = None,
    top: Optional[float] = None,
    bottom: Optional[float] = None,
    method: str = "zoeppritz",
) -> SyntheticSeismogram:
    """Primaries-only synthetic seismogram of a well's logs.

    The logs are placed on two-way time by integrating the compressional
    slowness from the top of the interval, averaged in time samples of
    ``dt_s`` (slowness and density, so that travel time and mass are kept),
    turned into reflection coefficients at each angle and convolved with a
    zero-phase Ricker wavelet.

    Parameters
    ----------
    well : Well
        Well with bulk density and compressional sonic; shear sonic too for
        angles above zero.
    angles : sequence of float
        Angles of incidence of the traces, degrees; ``(0,)`` gives the
        zero-offset trace.
    frequency_hz : float
        Peak frequency of the Ricker wavelet, Hz; 30 by default.
    dt_s : float
        Time sample interval, s; 0.002 by default.
    density_curve, dtc_curve, dts_curve : str
        Curves to use; ``RHOB``, ``DTC`` and ``DTS`` by default. Each is a
        curve of the well or a standard name, found through the curve-name
        mapping and the alias tables (``RHOZ`` for ``RHOB``, ``DTSM`` for
        ``DTS``), and converted by its unit label to g/cc or us/ft (a density
        in kg/m3, a sonic in us/m).
    top, bottom : float, optional
        Depth interval; the interval where the logs are present by default.
        Gaps inside it are interpolated.
    method : {"zoeppritz", "aki_richards", "shuey"}
        Reflection coefficient used for the traces.

    Notes
    -----
    Depth is the well's measured depth: in a deviated well give a TVD-indexed
    well, or the times are too long. Time zero is the top of the interval,
    not the seismic datum.
    """
    if method not in ("zoeppritz", "aki_richards", "shuey"):
        raise ValueError("method must be 'zoeppritz', 'aki_richards' or 'shuey'")
    theta = np.atleast_1d(np.asarray(list(angles), dtype=float))
    _angles(theta)
    notes: list = []
    unit = str(well.depth_unit)
    to_m = 0.3048 if unit == "ft" else 1.0

    def pick(candidates, role, required=True):
        name = next((found for found in (find_well_curve(well, n) for n in candidates) if found), None)
        if name is None and required:
            raise ValueError(f"The well has no {role} curve ({' or '.join(candidates)}, by that name or as a "
                             f"standard name) among {list(well.curves)}")
        return name

    density_name = pick((density_curve,), "density")
    dtc_name = pick((dtc_curve,) if dtc_curve else ("DTC",), "compressional sonic")
    need_shear = bool(np.any(theta > 0))
    dts_name = pick((dts_curve,) if dts_curve else ("DTS", "DTSH"), "shear sonic", required=need_shear)

    depth = np.asarray(well.depth, dtype=float)
    rhob = standard_curve_values(well, density_name, "RHOB")
    dtc = standard_curve_values(well, dtc_name, "DTC")
    dts = standard_curve_values(well, dts_name, "DTS") if dts_name else None
    valid = np.isfinite(depth) & np.isfinite(rhob) & (rhob > 0) & np.isfinite(dtc) & (dtc > 0)
    if dts is not None and need_shear:
        valid &= np.isfinite(dts) & (dts > dtc)
    if top is not None:
        valid &= depth >= float(top)
    if bottom is not None:
        valid &= depth <= float(bottom)
    if valid.sum() < 10:
        raise ValueError("Fewer than 10 depth samples have the logs the synthetic needs")
    first, last = np.flatnonzero(valid)[[0, -1]]
    z = depth[first:last + 1]
    inside = valid[first:last + 1]
    gaps = int((~inside).sum())
    if gaps:
        notes.append(f"{gaps} depth samples without valid logs inside the interval were interpolated")

    def filled(values):
        return np.interp(z, z[inside], values[first:last + 1][inside])

    slowness = filled(dtc)                                  # us/ft
    density = filled(rhob)
    shear = filled(dts) if (dts is not None and need_shear) else None
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError(f"dt_s is the time sample in seconds and must be above 0; got {dt_s!r}")
    if np.any(np.diff(z) <= 0):
        raise ValueError("The depth must increase down the well for the depth-to-time conversion; sort the well by depth")
    # Two-way time of each depth sample: 2 * integral of slowness over depth.
    seconds_per_m = slowness * 1.0e-6 / 0.3048
    dz = np.diff(z) * to_m
    twt = np.concatenate([[0.0], np.cumsum(2.0 * 0.5 * (seconds_per_m[1:] + seconds_per_m[:-1]) * dz)])
    n = int(np.floor(twt[-1] / dt_s))
    if n < 3:
        raise ValueError("The interval spans fewer than three time samples: lengthen it or reduce dt_s")
    edges = np.arange(n + 1) * dt_s
    time = 0.5 * (edges[1:] + edges[:-1])
    depth_edges = np.interp(edges, twt, z)

    def layer_mean(values):
        # Mean over the depth span of each time sample, from the cumulative integral.
        cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (values[1:] + values[:-1]) * np.diff(z))])
        at_edges = np.interp(depth_edges, z, cumulative)
        return np.diff(at_edges) / np.diff(depth_edges)

    vp = 304800.0 / layer_mean(slowness)                    # m/s
    rho = layer_mean(density)
    vs = 304800.0 / layer_mean(shear) if shear is not None else np.full(vp.shape, np.nan)
    upper = (vp[:-1], vs[:-1], rho[:-1])
    lower = (vp[1:], vs[1:], rho[1:])
    reflectivity = np.zeros((n, theta.size))
    for column, angle in enumerate(theta):
        if angle == 0:
            z1, z2 = upper[0] * upper[2], lower[0] * lower[2]
            coefficient = (z2 - z1) / (z2 + z1)
        elif method == "zoeppritz":
            coefficient = zoeppritz_pp(*upper, *lower, angle)
        elif method == "aki_richards":
            coefficient = aki_richards(*upper, *lower, angle)
        else:
            coefficient = shuey(*upper, *lower, angle)
        # Interface i lies between time samples i and i + 1.
        reflectivity[1:, column] = np.where(np.isfinite(coefficient), coefficient, 0.0)
    _, wavelet = ricker_wavelet(frequency_hz, dt_s=dt_s)
    # The zero-phase wavelet is centred on each reflection coefficient: the
    # full convolution less half a wavelet at each end, one sample per time
    # sample whether the interval is longer or shorter than the wavelet.
    half = (wavelet.size - 1) // 2
    traces = np.column_stack(
        [np.convolve(reflectivity[:, c], wavelet, mode="full")[half:half + n] for c in range(theta.size)]
    )
    return SyntheticSeismogram(
        time=time, angles=theta, traces=traces, reflectivity=reflectivity,
        depth_at_time=np.interp(time, twt, z),
        time_at_depth=np.interp(depth, z, twt, left=np.nan, right=np.nan),
        impedance=vp * rho / 1000.0, frequency_hz=float(frequency_hz), depth_unit=unit,
        well_name=str(getattr(well, "name", "") or ""), notes=notes,
    )


__all__ = [
    "AVO_CLASSES",
    "SyntheticSeismogram",
    "aki_richards",
    "avo_class",
    "avo_intercept_gradient",
    "ricker_wavelet",
    "shuey",
    "synthetic_from_well",
    "zoeppritz_pp",
]
