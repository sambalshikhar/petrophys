"""The ΔlogR overlay of a porosity log on resistivity, with the TOC it gives."""

from typing import Any, Optional, Tuple

import numpy as np

from petrophys.visualization.base import Plot
from petrophys.visualization.style import _legend_below, _styled_plot

_POROSITY_LABEL = {
    "sonic": ("Sonic", "us/ft"),
    "density": ("Density", "g/cc"),
    "neutron": ("Neutron", "v/v"),
}


@_styled_plot
def delta_log_r_plot(
    result: Any,
    *,
    core_depth: Any = None,
    core_toc: Any = None,
    top: Optional[float] = None,
    bottom: Optional[float] = None,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (7.5, 9.0),
):
    """Plot a :class:`~petrophys.interpretation.geochemistry.SourceRockResult`.

    Left track: deep resistivity on a logarithmic scale with the porosity log
    scaled as Passey et al. (1990) prescribe (50 us/ft of sonic, 0.4 g/cc of
    density or 0.25 v/v of neutron porosity per resistivity decade) and
    shifted so the two curves meet on the baseline. The shaded separation is
    ΔlogR. Right track: TOC, with measured TOC as points when
    ``core_depth`` and ``core_toc`` are given.

    Parameters
    ----------
    result : SourceRockResult
        From :func:`~petrophys.interpretation.geochemistry.source_rock_from_well`.
    core_depth, core_toc : array-like, optional
        Measured TOC (wt%) and its depths, on the well's depth reference.
    top, bottom : float, optional
        Depth window; the whole log by default.
    title : str, optional
        Figure title; the well name and LOM by default.
    figsize : (float, float)
        Figure size in inches.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    from petrophys.interpretation.geochemistry.source_rock import DELTA_LOG_R_SCALES

    depth = np.asarray(result.depth, dtype=float)
    window = np.isfinite(depth)
    if top is not None:
        window &= depth >= float(top)
    if bottom is not None:
        window &= depth <= float(bottom)
    if not window.any():
        raise ValueError("No log samples in the depth window")
    z = depth[window]
    rt = np.asarray(result.rt, dtype=float)[window]
    porosity = np.asarray(result.porosity_log, dtype=float)[window]
    toc = np.asarray(result.toc, dtype=float)[window]
    scale = DELTA_LOG_R_SCALES[result.kind]

    positive = rt[np.isfinite(rt) & (rt > 0)]
    if positive.size == 0:
        raise ValueError("No positive resistivity in the depth window")
    baseline_decade = np.log10(result.rt_baseline)
    # Resistivity the porosity log plots at: equal to the resistivity baseline on the porosity baseline.
    overlay = 10.0 ** (baseline_decade - scale * (porosity - result.porosity_baseline))
    both = np.concatenate([positive, overlay[np.isfinite(overlay)], [result.rt_baseline]])
    low = np.floor(np.log10(np.percentile(both, 0.5)))
    high = np.ceil(np.log10(np.percentile(both, 99.5)))
    if high - low < 3:
        high = low + 3

    fig, (ax, ax_toc) = plt.subplots(1, 2, figsize=figsize, sharey=True, gridspec_kw={"width_ratios": [2.0, 1.0]})
    ax.set_xscale("log")
    ax.set_xlim(10.0 ** low, 10.0 ** high)
    ax.plot(rt, z, color="black", linewidth=0.9, label=f"{result.rt_curve} [ohm.m]")
    name, unit = _POROSITY_LABEL[result.kind]
    ax.plot(overlay, z, color="tab:blue", linewidth=0.9, label=f"{result.porosity_curve} [{unit}]")
    separated = np.isfinite(rt) & np.isfinite(overlay) & (rt > overlay)
    ax.fill_betweenx(z, overlay, rt, where=separated, color="tab:orange", alpha=0.45, linewidth=0,
                     label="delta log R > 0")
    if result.baseline_interval is not None:
        ax.axhspan(*result.baseline_interval, color="0.85", zorder=0, label="baseline interval")
    ax.set_xlabel(f"{result.rt_curve} [ohm.m]")
    ax.grid(True, which="both", axis="x", alpha=0.25)
    ax.grid(True, which="major", axis="y", alpha=0.25)
    # Under the axis label, clear of the curves.
    _legend_below(ax, ncol=2)

    # The porosity log's own scale along the top of the overlay track.
    top_axis = ax.twiny()
    top_axis.set_xscale("log")
    top_axis.set_xlim(ax.get_xlim())
    left_value = result.porosity_baseline + (baseline_decade - low) / scale
    right_value = result.porosity_baseline - (high - baseline_decade) / scale
    span = abs(right_value - left_value)
    step = next(s for s in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200) if span / s <= 8)
    first = np.ceil(min(left_value, right_value) / step) * step
    labels = np.arange(first, max(left_value, right_value) + 1e-9, step)
    if result.kind != "neutron":
        labels = labels[labels > 0]          # slowness and density are positive
    positions = 10.0 ** (baseline_decade - scale * (labels - result.porosity_baseline))
    top_axis.xaxis.set_major_locator(FixedLocator(positions))
    top_axis.set_xticklabels([f"{value:g}" for value in labels])
    top_axis.xaxis.set_minor_locator(FixedLocator([]))
    top_axis.set_xlabel(f"{name} {result.porosity_curve} [{unit}]", color="tab:blue")
    top_axis.tick_params(axis="x", colors="tab:blue")

    ax_toc.plot(toc, z, color="saddlebrown", linewidth=0.9)
    ax_toc.fill_betweenx(z, 0.0, toc, where=np.isfinite(toc), color="saddlebrown", alpha=0.35, linewidth=0)
    limit = float(np.nanmax(toc)) if np.isfinite(toc).any() else 1.0
    if core_depth is not None and core_toc is not None:
        measured_depth = np.asarray(core_depth, dtype=float)
        measured = np.asarray(core_toc, dtype=float)
        shown = np.isfinite(measured_depth) & np.isfinite(measured)
        shown &= (measured_depth >= z.min()) & (measured_depth <= z.max())
        ax_toc.scatter(measured[shown], measured_depth[shown], s=14, color="black", zorder=3, label="measured TOC")
        if shown.any():
            limit = max(limit, float(measured[shown].max()))
            _legend_below(ax_toc)
    ax_toc.set_xlim(0.0, max(1.0, np.ceil(limit * 1.05)))
    ax_toc.set_xlabel("TOC [wt%]")
    ax_toc.grid(True, alpha=0.25)

    ax.set_ylim(z.max(), z.min())
    ax.set_ylabel(f"Depth [{result.depth_unit}]")
    heading = title
    if heading is None:
        well = f"{result.well_name}: " if result.well_name else ""
        heading = f"{well}delta log R ({result.kind}), LOM {result.lom:g}"
    fig.suptitle(heading)
    fig.tight_layout()
    return Plot(fig)
