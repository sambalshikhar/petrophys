"""Pore-throat size distributions and relative permeability curves from capillary pressure."""

from typing import Any, Optional, Sequence, Tuple

import numpy as np

from petrophys.visualization.base import Plot
from petrophys.visualization.style import _styled_plot


@_styled_plot
def pore_throat_plot(
    data: Any,
    *,
    samples: Optional[Sequence[Any]] = None,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (6.5, 5.0),
):
    """Pore-throat size distributions of capillary-pressure plugs.

    Each curve is the mercury saturation entering per decade of pore-throat
    radius (Washburn's equation with the data's interfacial tension and
    contact angle), against the radius on a logarithmic axis, coloured by
    the plug's permeability. The vertical axis ends just above the 97th
    percentile of the plugs' peak values, so an isolated single-step spike
    runs off it.

    Parameters
    ----------
    data : CapillaryPressureData
        From :func:`~petrophys.interpretation.saturation.height.read_capillary_pressure`.
    samples : sequence, optional
        Plug names to draw; every plug by default.
    title : str, optional
        Figure title.
    figsize : (float, float)
        Figure size in inches.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    from petrophys.interpretation.saturation.height.micp import pore_throat_distribution

    table = data.table
    wanted = None if samples is None else {str(name) for name in samples}
    perms = data.samples["PERMEABILITY"].clip(lower=1e-3)
    norm = LogNorm(vmin=float(perms.min()), vmax=float(max(perms.max(), perms.min() * 10)))
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=figsize)
    drawn = 0
    values = []
    for sample, group in table.groupby("SAMPLE", sort=False):
        if wanted is not None and str(sample) not in wanted:
            continue
        try:
            radius, density = pore_throat_distribution(group["PC"], group["SW"], ift=data.ift, theta=data.theta)
        except ValueError:
            continue
        ax.plot(radius, density, color=cmap(norm(max(float(perms[sample]), 1e-3))), linewidth=0.8)
        values.append(density)
        drawn += 1
    if not drawn:
        raise ValueError("No plug with a usable capillary pressure curve among the samples asked for")
    ceiling = float(np.percentile([float(np.max(density)) for density in values], 97.0))
    ax.set_xscale("log")
    ax.set_xlabel("Pore-throat radius [um]")
    ax.set_ylabel("Mercury saturation per\ndecade of radius, dS/dlog10(r)")
    # One pressure step that takes in much of a plug's pore space is a spike far above the rest:
    # the axis ends just above the 97th percentile of the plugs' peaks and such a spike runs off it.
    ax.set_ylim(0.0, 1.15 * ceiling)
    ax.grid(True, which="both", alpha=0.25)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="Permeability [mD]")
    ax.set_title(title if title is not None else f"Pore-throat size distribution, {drawn} plug{'s' if drawn != 1 else ''}")
    fig.tight_layout()
    return Plot(fig, ax)


@_styled_plot
def relative_permeability_plot(
    result: Any,
    *,
    wetting: str = "wetting phase",
    non_wetting: str = "non-wetting phase",
    log_scale: bool = False,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (6.0, 4.5),
):
    """Relative permeability of both phases against wetting-phase saturation.

    Parameters
    ----------
    result : RelativePermeability
        From :func:`~petrophys.interpretation.saturation.height.burdine_relative_permeability`.
    wetting, non_wetting : str
        Legend names of the two phases, e.g. ``"water"`` and ``"gas"``.
    log_scale : bool
        Draw relative permeability on a logarithmic axis.
    title : str, optional
        Figure title.
    figsize : (float, float)
        Figure size in inches.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(result.sw, result.krw, color="tab:blue", linewidth=1.4, label=f"kr, {wetting}")
    ax.plot(result.sw, result.krnw, color="tab:red", linewidth=1.4, label=f"kr, {non_wetting}")
    ax.axvline(result.swirr, color="0.5", linewidth=0.7, linestyle="--", label=f"Swirr {result.swirr:.2f}")
    ax.set_xlim(0.0, 1.0)
    if log_scale:
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.0)
    else:
        ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Wetting-phase saturation [v/v]")
    ax.set_ylabel("Relative permeability")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title(title if title is not None else "Drainage relative permeability (Burdine)")
    fig.tight_layout()
    return Plot(fig, ax)
