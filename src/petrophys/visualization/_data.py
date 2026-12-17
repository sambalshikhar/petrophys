"""Numerical inputs shared by diagnostic plots; source wells are never modified."""

import warnings

import numpy as np

from petrophys._internal.advice import Advice
from petrophys._internal.analysis_helpers import curve_source_mnemonic
from petrophys._internal.validation import numeric_array
from petrophys.exceptions import DataQualityWarning
from petrophys.preprocessing.standardization.unit_converter import conversion_factor
from petrophys._internal.stack import external_stacklevel


def convert_values(values, source_unit, target_unit, name):
    """Convert a display copy, refusing a known incompatible unit."""
    values = numeric_array(values, name).copy()
    source = str(source_unit or "").strip()
    target = str(target_unit or "").strip()
    if not target:
        return values
    if not source:
        warnings.warn(f"{name}: no unit is declared; assuming {target} for this plot.",
                      DataQualityWarning, stacklevel=external_stacklevel())
        return values
    factor = conversion_factor(source, target)
    permeability = {"md": 1., "millidarcy": 1., "millidarcies": 1.,
                    "d": 1000., "darcy": 1000., "darcies": 1000.}
    if factor is None and source.lower() in permeability and target.lower() in permeability:
        factor = permeability[source.lower()] / permeability[target.lower()]
    if factor is None:
        raise ValueError(f"{name}: unit {source!r} cannot be converted to {target!r} for this plot")
    return values * factor


def depth_window(depth, depth_range):
    if depth_range is None:
        return np.ones(np.asarray(depth).shape, dtype=bool)
    limits = numeric_array(depth_range, "depth_range")
    if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] > limits[1]:
        raise ValueError("depth_range must be two finite depths in increasing order (top, bottom)")
    return (depth >= limits[0]) & (depth <= limits[1])


def curve_values(well, names, depth_range=None, unit=None):
    """Resolve names, convert each source before merging gaps, and identify sources."""
    from petrophys.visualization.log_viewer import _resolve_curve_name_for_well

    depth = numeric_array(well.depth, "well depth")
    candidates = []
    for name in names:
        resolved = _resolve_curve_name_for_well(well, name)
        if resolved is not None and resolved not in candidates:
            candidates.append(resolved)
    if not candidates:
        return None, depth, []
    values = np.full(depth.shape, np.nan)
    sources = []
    for name in candidates:
        curve = well.get(name)
        data = numeric_array(curve.data, name)
        if data.shape != depth.shape:
            raise ValueError(f"{name}: data shape {data.shape} must match well depth {depth.shape}")
        fill = ~np.isfinite(values) & np.isfinite(data)
        if not fill.any():
            continue
        converted = convert_values(data, curve.unit, unit, name) if unit else data.copy()
        values[fill] = converted[fill]
        sources.append(curve_source_mnemonic(curve) or name)
    values[~depth_window(depth, depth_range)] = np.nan
    return values, depth, sources


def positive_scalar(value, name):
    array = numeric_array(value, name)
    if array.ndim != 0 or not np.isfinite(array) or array <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(array)


def archie_parameters(rw, a, m, n):
    return tuple(positive_scalar(value, name) for name, value in (("rw", rw), ("a", a), ("m", m), ("n", n)))


def depth_limits(depth, top, bottom):
    """``(top, bottom)`` of a plot window, an end not given taken from ``depth``
    (or open); ``None`` when neither is given."""
    if top is None and bottom is None:
        return None
    values = np.asarray(depth, dtype=float) if depth is not None else np.empty(0)
    values = values[np.isfinite(values)]
    low = float(top) if top is not None else (float(values.min()) if values.size else -np.inf)
    high = float(bottom) if bottom is not None else (float(values.max()) if values.size else np.inf)
    if not low < high:
        raise ValueError(f"top ({low:g}) must be above bottom ({high:g})")
    return low, high


def clean_rock_only(well, phie, rt, depth_range, vcl_max):
    """Porosity and Rt with samples above ``vcl_max`` clay volume set to NaN.

    Archie charts (Pickett, Hingle) are read on clean rock; shaly samples plot
    off their lines whatever their saturation. Returns the arrays and the
    number of samples left out; ``None`` or a well without VCL keeps all.
    """
    if vcl_max is None:
        return phie, rt, 0
    vcl_max = float(vcl_max)
    if not 0.0 <= vcl_max <= 1.0:
        raise ValueError(f"vcl_max must be a clay volume between 0 and 1; got {vcl_max:g}")
    vcl, _, _ = curve_values(well, ["VCL"], depth_range, "v/v")
    if vcl is None:
        return phie, rt, 0
    plotted = np.isfinite(phie) & np.isfinite(rt)
    with np.errstate(invalid="ignore"):
        shaly = plotted & ~(vcl <= vcl_max)
    return np.where(shaly, np.nan, phie), np.where(shaly, np.nan, rt), int(shaly.sum())


def formation_rw(well, phie, rt, depth_range):
    """Median of the well's RW curve (Rw at formation temperature) over the plotted samples."""
    rw_curve, _, _ = curve_values(well, ["RW"], depth_range, "ohm.m")
    used = np.isfinite(phie) & np.isfinite(rt)
    values = rw_curve[used] if rw_curve is not None else np.array([])
    values = values[np.isfinite(values) & (values > 0)]
    if not values.size:
        raise ValueError(Advice("rw is needed: the well has no RW curve over the plotted samples; pass rw=", ("rw",)))
    return float(np.median(values))


def paired_values(x, y, color=None):
    x, y = numeric_array(x, "x values"), numeric_array(y, "y values")
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("Plot x and y values must be one-dimensional arrays with matching lengths")
    if color is not None:
        color = numeric_array(color, "colour values")
        if color.shape != x.shape:
            raise ValueError("Plot colour values must have the same shape as x and y values")
    return x, y, color


def porosity_label(sources):
    names = [str(name).upper() for name in sources]
    if names and all(name.startswith("PHIT") for name in names):
        return "Total porosity [v/v]"
    if names and all(name.startswith("PHIE_CC") for name in names):
        return "Core-calibrated effective porosity [v/v]"
    if any(name.startswith("PHIT") for name in names):
        return "Porosity, effective and total [v/v]"
    return "Effective porosity [v/v]"


def clip_past_frame(ax, line) -> None:
    """Clip a log curve a line width beyond the track's sides, so a curve that
    sits on a scale limit (SW = 1 on a 1-0 track) is drawn over the frame at
    full width instead of half hidden under it."""
    from matplotlib.patches import Rectangle

    width_in = ax.get_position().width * ax.figure.get_figwidth()
    if width_in <= 0:
        return
    margin = (line.get_linewidth() / 72.0) / width_in
    line.set_clip_path(Rectangle((-margin, 0.0), 1.0 + 2.0 * margin, 1.0, transform=ax.transAxes))


def depth_downward(colorbar, label) -> None:
    """A colour bar of depth reads downward, as a log does: deeper at the bottom."""
    if str(label or "").strip().upper().split(" ")[0] in {"DEPTH", "DEPT", "MD", "TVD", "TVDSS"}:
        colorbar.ax.invert_yaxis()


def add_note(ax, text):
    """A note in the chart's lower-left corner; several notes stack in one box
    instead of printing over each other."""
    notes = ax.__dict__.setdefault("_petrophys_notes", [])
    notes.append(str(text))
    previous = ax.__dict__.get("_petrophys_note_artist")
    if previous is not None:
        previous.remove()
    ax._petrophys_note_artist = ax.text(
        .01, .01, "\n".join(notes), transform=ax.transAxes, fontsize=7, color="0.3",
        ha="left", va="bottom", zorder=5,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5))


def note_outside_axes(ax, x, y):
    x, y = np.asarray(x), np.asarray(y)
    finite = np.isfinite(x) & np.isfinite(y)
    x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
    outside = finite & ((x < x0) | (x > x1) | (y < y0) | (y > y1))
    count = int(outside.sum())
    if count:
        add_note(ax, f"{count} of {int(finite.sum())} points outside the plotted range")
    elif not finite.any():
        ax.text(.5, .5, "No finite data in this depth window", ha="center", va="center",
                transform=ax.transAxes, color="0.35")


def chart_limits(value, name, *, logarithmic=False):
    values = numeric_array(value, name)
    if (values.shape != (2,) or not np.isfinite(values).all() or values[0] >= values[1]
            or (logarithmic and values[0] <= 0)):
        raise ValueError(f"{name} must contain two finite increasing {'positive ' if logarithmic else ''}limits")
    return tuple(values)
