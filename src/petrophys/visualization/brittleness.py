"""Young's modulus against Poisson's ratio with lines of equal Rickman brittleness."""

from typing import Any, Optional, Tuple

import numpy as np

from petrophys.visualization.base import Plot
from petrophys.visualization.style import _styled_plot


@_styled_plot
def brittleness_plot(
    result: Any,
    *,
    color: Any = None,
    color_label: Optional[str] = None,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (6.5, 6.0),
):
    """Plot a :class:`~petrophys.interpretation.rock_physics.BrittlenessResult`.

    The crossplot of Rickman et al. (2008): Poisson's ratio along x, Young's
    modulus along y, so brittle rock (stiff, low Poisson's ratio) plots to the
    upper left. Straight lines mark equal brittleness for the result's bounds.

    Parameters
    ----------
    result : BrittlenessResult
        From :func:`~petrophys.interpretation.rock_physics.brittleness_from_well`.
    color : array-like, optional
        One value per depth sample to colour the points by (e.g. gamma ray
        or clay volume); the brittleness index by default.
    color_label : str, optional
        Colour-bar label for ``color``.
    title : str, optional
        Figure title; the well name by default.
    figsize : (float, float)
        Figure size in inches.
    """
    import matplotlib.pyplot as plt

    young = np.asarray(result.young_mod_gpa, dtype=float)
    poisson = np.asarray(result.poisson_ratio, dtype=float)
    limits: Tuple[Optional[float], Optional[float]]
    if color is None:
        shade = np.asarray(result.brittleness, dtype=float)
        label = "Brittleness index (Rickman)"
        limits = (0.0, 1.0)
    else:
        shade = np.asarray(getattr(color, "data", color), dtype=float).reshape(-1)
        if shade.shape != young.shape:
            raise ValueError(f"color has {shade.size} values; the result has {young.size} depth samples")
        label = color_label or "color"
        limits = (None, None)
    shown = np.isfinite(young) & np.isfinite(poisson) & np.isfinite(shade)
    if not shown.any():
        raise ValueError("No samples with Young's modulus and Poisson's ratio to plot")

    e_low, e_high = result.young_bounds_gpa
    v_low, v_high = result.poisson_bounds
    fig, ax = plt.subplots(figsize=figsize)
    points = ax.scatter(poisson[shown], young[shown], c=shade[shown], s=8, cmap="viridis",
                        vmin=limits[0], vmax=limits[1], linewidths=0)
    fig.colorbar(points, ax=ax, label=label)
    x_low = min(v_low, float(np.nanmin(poisson[shown]))) - 0.02
    x_high = max(v_high, float(np.nanmax(poisson[shown]))) + 0.02
    y_low = 0.0
    y_high = max(e_high, float(np.nanmax(young[shown]))) * 1.05
    x = np.array([x_low, x_high])
    for index in (0.2, 0.4, 0.6, 0.8):
        # BI = 0.5 * ((E - E_low) / (E_high - E_low) + (v_high - v) / (v_high - v_low))
        line = e_low + (e_high - e_low) * (2.0 * index - (v_high - x) / (v_high - v_low))
        ax.plot(x, line, color="0.35", linewidth=0.8, linestyle="--")
        # Label the line a little inside the top or right edge of the frame, wherever it leaves.
        slope = (e_high - e_low) / (v_high - v_low)
        leaves_at = min(x_high, x_low + (y_high - line[0]) / slope)
        at = leaves_at - 0.03 * (x_high - x_low)
        value = line[0] + slope * (at - x_low)
        if x_low < at < x_high and y_low < value < y_high:
            ax.text(at, value, f"BI {index:g} ", fontsize=7, color="0.25", va="top", ha="right")
    ax.set_xlim(x_low, x_high)
    ax.set_ylim(y_low, y_high)
    ax.set_xlabel("Poisson's ratio (dynamic)")
    factor = "" if result.static_factor == 1.0 else f" x {result.static_factor:g}"
    ax.set_ylabel(f"Young's modulus [GPa] (dynamic{factor})")
    ax.grid(True, alpha=0.25)
    ax.set_title(title if title is not None else (result.well_name or "Brittleness"))
    fig.tight_layout()
    return Plot(fig, ax)
