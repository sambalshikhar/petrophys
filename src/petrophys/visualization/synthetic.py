"""Synthetic seismograms and AVO curves."""

from typing import Any, Optional, Sequence, Tuple

import numpy as np

from petrophys.visualization.base import Plot
from petrophys.visualization.style import _styled_plot


@_styled_plot
def synthetic_plot(
    result: Any,
    *,
    top: Optional[float] = None,
    bottom: Optional[float] = None,
    gain: float = 1.0,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (8.0, 9.0),
):
    """Plot a :class:`~petrophys.interpretation.rock_physics.SyntheticSeismogram`.

    Left: acoustic impedance. Right: the traces as wiggles, one per angle,
    with positive amplitudes filled (an increase of impedance downward is a
    peak, SEG normal polarity). Two-way time runs down the page; the right
    edge carries the depth of the time samples.

    Parameters
    ----------
    result : SyntheticSeismogram
        From :func:`~petrophys.interpretation.rock_physics.synthetic_from_well`.
    top, bottom : float, optional
        Depth window, in the well's depth unit; the whole synthetic by default.
    gain : float
        Multiplier of the trace amplitudes; 1 scales the largest amplitude
        to one trace spacing.
    title : str, optional
        Figure title.
    figsize : (float, float)
        Figure size in inches.
    """
    import matplotlib.pyplot as plt

    time = np.asarray(result.time, dtype=float)
    depth = np.asarray(result.depth_at_time, dtype=float)
    shown = np.ones(time.shape, dtype=bool)
    if top is not None:
        shown &= depth >= float(top)
    if bottom is not None:
        shown &= depth <= float(bottom)
    if shown.sum() < 3:
        raise ValueError("Fewer than three time samples in the depth window")
    t = time[shown]
    traces = np.asarray(result.traces, dtype=float)[shown]
    angles = np.asarray(result.angles, dtype=float)
    peak = float(np.nanmax(np.abs(traces))) or 1.0
    spacing = float(np.median(np.diff(angles))) if angles.size > 1 else 1.0
    scaled = float(gain) * spacing * traces / peak

    fig, (ax_ai, ax) = plt.subplots(1, 2, figsize=figsize, sharey=True, gridspec_kw={"width_ratios": [1.0, 3.0]})
    ax_ai.plot(np.asarray(result.impedance, dtype=float)[shown], t, color="black", linewidth=0.8)
    ax_ai.set_xlabel("Acoustic impedance\n[g/cc.km/s]")
    ax_ai.set_ylabel("Two-way time below the top of the logs [s]")
    ax_ai.grid(True, alpha=0.25)
    for column, angle in enumerate(angles):
        wiggle = angle + scaled[:, column]
        ax.plot(wiggle, t, color="black", linewidth=0.6)
        ax.fill_betweenx(t, angle, wiggle, where=wiggle > angle, color="black", linewidth=0)
    ax.set_xlabel("Angle of incidence [deg]")
    if angles.size > 1:
        ax.set_xlim(angles.min() - spacing, angles.max() + spacing)
    else:
        ax.set_xlim(angles[0] - 2.0 * abs(float(gain)), angles[0] + 2.0 * abs(float(gain)))
        ax.set_xticks([angles[0]])
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_ylim(t.max(), t.min())

    depth_axis = ax.twinx()
    depth_axis.set_ylim(ax.get_ylim())
    low, high = float(depth[shown].min()), float(depth[shown].max())
    step = next(s for s in (5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000) if (high - low) / s <= 10)
    ticks = np.arange(np.ceil(low / step) * step, high + 1e-9, step)
    depth_axis.set_yticks(np.interp(ticks, depth[shown], t))
    depth_axis.set_yticklabels([f"{value:g}" for value in ticks])
    depth_axis.set_ylabel(f"Depth [{result.depth_unit}]")

    heading = title
    if heading is None:
        well = f"{result.well_name}: " if result.well_name else ""
        heading = f"{well}synthetic seismogram, {result.frequency_hz:g} Hz Ricker"
    fig.suptitle(heading)
    fig.tight_layout()
    return Plot(fig)


@_styled_plot
def avo_plot(
    vp1: float,
    vs1: float,
    rho1: float,
    vp2: float,
    vs2: float,
    rho2: float,
    *,
    angles: Optional[Sequence[float]] = None,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (6.5, 4.5),
):
    """Reflection coefficient of one interface against the angle of incidence.

    Draws the exact Zoeppritz coefficient with Shuey's two-term line, and
    reports the intercept, gradient and AVO class of the interface.

    Parameters
    ----------
    vp1, vs1, rho1 : float
        P velocity, S velocity (m/s) and density (g/cc) above the interface.
    vp2, vs2, rho2 : float
        The same below it.
    angles : sequence of float, optional
        Angles of incidence, degrees; 0 to 40 by default.
    title : str, optional
        Figure title.
    figsize : (float, float)
        Figure size in inches.
    """
    import matplotlib.pyplot as plt

    from petrophys.interpretation.rock_physics.avo import avo_class, avo_intercept_gradient, shuey, zoeppritz_pp

    theta = np.linspace(0.0, 40.0, 81) if angles is None else np.asarray(list(angles), dtype=float)
    layers = (vp1, vs1, rho1, vp2, vs2, rho2)
    intercept, gradient = avo_intercept_gradient(*layers)
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(theta, zoeppritz_pp(*layers, theta), color="black", linewidth=1.3, label="Zoeppritz")
    ax.plot(theta, shuey(*layers, theta, terms=2), color="tab:red", linewidth=1.0, linestyle="--",
            label="Shuey, two terms")
    ax.axhline(0.0, color="0.5", linewidth=0.6)
    ax.set_xlabel("Angle of incidence [deg]")
    ax.set_ylabel("P-P reflection coefficient")
    ax.grid(True, alpha=0.25)
    kind = avo_class(intercept, gradient)
    label = f"R0 {intercept:+.3f}, G {gradient:+.3f}" + (f", class {kind}" if kind else "")
    ax.legend(fontsize=8, title=label, title_fontsize=8)
    ax.set_title(title if title is not None else "AVO response")
    fig.tight_layout()
    return Plot(fig, ax)
