"""Shared typography and export settings for Petrophys figures."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import matplotlib as mpl

__all__ = ["plot_style", "use_plot_style", "save_figure"]

DISPLAY_DPI = 120
EXPORT_DPI = 150
PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.labelcolor": "#262626",
    "axes.edgecolor": "#595959",
    "axes.linewidth": 0.8,
    "axes.facecolor": "white",
    "axes.axisbelow": True,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.color": "#404040",
    "ytick.color": "#404040",
    "legend.fontsize": 8,
    "legend.title_fontsize": 9,
    "legend.framealpha": 0.9,
    "legend.facecolor": "white",
    "legend.edgecolor": "#d9d9d9",
    "grid.color": "#b0b0b0",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.3,
    "figure.titlesize": 13,
    "figure.titleweight": "bold",
    "figure.facecolor": "white",
    "figure.dpi": DISPLAY_DPI,
    "savefig.dpi": EXPORT_DPI,
    "savefig.facecolor": "white",
    "savefig.edgecolor": "white",
    "savefig.transparent": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
    "savefig.format": "png",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}

_active_style = ContextVar("petrophys_plot_style", default=False)


@contextmanager
def plot_style(overrides=None):
    """Temporarily apply the shared figure style, with optional rc overrides.

    Library plotters use this context automatically without changing the
    caller's Matplotlib defaults. An enclosing context also styles custom
    Matplotlib figures and preserves its overrides inside library plotters.
    Curve colours, colormaps, scales and figure dimensions are not changed.
    """
    settings = dict(PLOT_STYLE)
    settings.update(overrides or {})
    token = _active_style.set(True)
    interactive = mpl.is_interactive()
    try:
        with mpl.rc_context(settings):
            try:
                yield
            finally:
                interactive = mpl.is_interactive()
    finally:
        _active_style.reset(token)
        # A notebook's inline backend turns on interactive mode when the first
        # figure is drawn; keep it, or later figures would not display.
        mpl.interactive(interactive)


def use_plot_style():
    """Apply the shared defaults to a notebook or plotting session explicitly.

    Unlike importing Petrophys or calling a plotter, this changes Matplotlib's
    session defaults. Use :func:`plot_style` for a temporary context instead.
    """
    mpl.rcParams.update(PLOT_STYLE)


from petrophys._internal.analysis_helpers import as_well as _as_well  # noqa: E402


def _styled_plot(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        # Plotters that take a well also take an interpretation result.
        if args:
            args = (_as_well(args[0]),) + tuple(args[1:])
        if "well" in kwargs:
            kwargs["well"] = _as_well(kwargs["well"])
        if _active_style.get():
            return _label_short_log_axes(function(*args, **kwargs))
        with plot_style():
            return _label_short_log_axes(function(*args, **kwargs))

    return wrapped


def _legend_below(ax, **options):
    """Place an axes legend under its x-axis label, clear of the data.

    The legend hangs a fixed distance (in points) below the axes, so it clears
    the tick labels and axis label in a small figure as in a large one, and
    ``tight_layout`` makes room for it.
    """
    from matplotlib.transforms import ScaledTranslation

    below = ax.transAxes + ScaledTranslation(0.0, -38.0 / 72.0, ax.figure.dpi_scale_trans)
    settings = {"fontsize": 7, "frameon": False}
    settings.update(options)
    return ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), bbox_transform=below, **settings)


def _label_short_log_axes(result):
    """Label 1-2-5 steps on log axes spanning under two decades.

    Matplotlib labels only the decades, so such an axis shows one number or
    none. Axes whose ticks a plotter set itself are left as they are.
    """
    from matplotlib.figure import Figure
    from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

    figure = result if isinstance(result, Figure) else getattr(result, "fig", None)
    if figure is None and isinstance(result, tuple) and result and isinstance(result[0], Figure):
        figure = result[0]
    if figure is None:
        return result
    for ax in figure.axes:
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            low, high = sorted(limits)
            if axis.get_scale() != "log" or low <= 0 or high / low >= 100:
                continue
            if not isinstance(axis.get_major_locator(), LogLocator):
                continue
            shown = [tick for tick in axis.get_majorticklocs() if low <= tick <= high]
            if len(shown) > 2:
                continue
            axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            axis.set_major_formatter(FormatStrFormatter("%g"))
            axis.set_minor_formatter(NullFormatter())
    return result


def save_figure(figure, filename, dpi=EXPORT_DPI, **kwargs):
    """Save a figure on white at 150 dpi, with consistent tight margins.

    The filename extension selects the format (PNG by default; PDF and SVG
    are supported). Explicit keyword arguments override the export defaults.
    """
    options = {
        "dpi": dpi,
        "bbox_inches": "tight",
        "pad_inches": PLOT_STYLE["savefig.pad_inches"],
        "facecolor": "white",
        "edgecolor": "white",
        "transparent": False,
    }
    options.update(kwargs)
    with plot_style():
        figure.savefig(filename, **options)


#: Most distinct values a colour curve may hold to be drawn as categories.
_MAX_CATEGORIES = 10


def display_unit(unit) -> str:
    """A unit as plot labels spell it, the log plot headers' way (gAPI -> API, g/cm3 -> g/cc, MD -> mD)."""
    import re

    from petrophys.visualization.log_viewer import UNIT_DISPLAY_ALIASES

    text = str(unit or "").strip()
    if text.lower() in {"", "-", "none", "nan"}:
        return ""
    key = re.sub(r"\s+", " ", text.lower().replace("_", " ")).strip()
    key = key.replace("ohm-m", "ohm.m").replace("ohm m", "ohm.m")
    return UNIT_DISPLAY_ALIASES.get(key, text)


def draw_categories(ax, x, y, values, label, *, size=6.0, alpha=0.7, labels=None, colors=None) -> bool:
    """Scatter coloured by category when ``values`` hold a few whole numbers
    (hydraulic flow units, facies, a 0/1 flag): one colour and legend entry each,
    not a continuous colour bar. Returns False, drawing nothing, otherwise.

    ``labels`` and ``colors`` map a class code to its name and colour (a curve's
    ``metadata.custom["category_labels"]`` and ``["category_colors"]``); other
    classes are named "<label> <code>" in the tab10 colours."""
    import numpy as np
    from matplotlib import colormaps

    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size or np.any(finite != np.round(finite)):
        return False
    categories = np.unique(finite)
    # Class codes are small numbers (flags, flow units, facies); a log that
    # happens to hold few whole values (GR 20, 40, 60) keeps its colour bar.
    if categories.size > _MAX_CATEGORIES or categories.min() < -1 or categories.max() > 20:
        return False
    import re

    label = re.sub(r"\s*[\[(]\s*[\])]\s*$", "", str(label or ""))  # "HFU []" -> "HFU"
    palette = colormaps["tab10"]
    for index, category in enumerate(categories):
        chosen = values == category
        code = int(category)
        name = (labels or {}).get(code, f"{label} {category:g}".strip())
        ax.scatter(np.asarray(x)[chosen], np.asarray(y)[chosen], s=size, alpha=alpha, edgecolors="none",
                   color=(colors or {}).get(code, palette(index % 10)), label=name)
    missing = ~np.isfinite(values)
    if missing.any():
        ax.scatter(np.asarray(x)[missing], np.asarray(y)[missing], s=size, alpha=alpha, edgecolors="none",
                   color="0.6", label="no value")
    ax.legend(fontsize=8, markerscale=2, loc="best", frameon=True, framealpha=0.85)
    return True
