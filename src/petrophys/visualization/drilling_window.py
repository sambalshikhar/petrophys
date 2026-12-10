"""Pore pressure, fracture pressure and overburden as equivalent mud weight against depth."""

from typing import Any, Optional, Sequence, Tuple

import numpy as np

from petrophys.visualization.base import Plot
from petrophys.visualization.style import _styled_plot

#: Pressure per g/cc of density per depth unit (as in the pore-pressure module).
_GRADIENT = {
    ("m", "bar"): 0.0980665, ("m", "kPa"): 9.80665, ("m", "MPa"): 0.00980665,
    ("m", "psi"): 1.42233, ("ft", "psi"): 0.433527, ("ft", "bar"): 0.0298907,
    ("ft", "kPa"): 2.98907, ("ft", "MPa"): 0.00298907,
}
_PPG_PER_G_CC = 8.345404


def _pairs(points: Any, name: str) -> Tuple[np.ndarray, np.ndarray]:
    table = np.asarray(points, dtype=float)
    if table.ndim != 2 or table.shape[1] != 2:
        raise ValueError(f"{name} must be pairs of (TVD, value)")
    return table[:, 0], table[:, 1]


@_styled_plot
def drilling_window_plot(
    tvd: Any,
    overburden: Any,
    pore_pressure: Any,
    *,
    hydrostatic: Optional[Any] = None,
    fracture_pressure: Optional[Any] = None,
    mud_weight: Optional[Sequence[Sequence[float]]] = None,
    leak_off: Optional[Sequence[Sequence[float]]] = None,
    measured: Optional[Sequence[Sequence[float]]] = None,
    casing_shoes: Optional[Sequence[float]] = None,
    depth_unit: str = "m",
    pressure_unit: str = "bar",
    unit: str = "g/cc",
    top: Optional[float] = None,
    bottom: Optional[float] = None,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (6.5, 9.5),
):
    """The drilling window: pore pressure, fracture pressure and overburden against depth.

    Depth runs down the page; the horizontal axis is pressure divided by
    depth below the rig floor, the density of a mud column that would
    balance it (equivalent mud weight). Drawn from left to right: the
    hydrostatic gradient, the pore pressure, the mud weight used, the
    fracture pressure (dashed) and the overburden. The safe mud weight lies
    between the pore pressure and the fracture pressure.

    Parameters
    ----------
    tvd : array-like
        True vertical depth below the rig floor of each sample.
    overburden, pore_pressure : array-like
        Vertical stress and pore pressure per sample, in ``pressure_unit``
        (:func:`~petrophys.interpretation.pore_pressure.overburden_pressure`;
        :func:`~petrophys.interpretation.pore_pressure.eaton_from_well` or
        :func:`~petrophys.interpretation.pore_pressure.bowers_pore_pressure`).
        A pore pressure from shale is blank between shales.
    hydrostatic : array-like, optional
        Hydrostatic pressure per sample, in ``pressure_unit``.
    fracture_pressure : array-like, optional
        Fracture pressure per sample, in ``pressure_unit``
        (:func:`~petrophys.interpretation.pore_pressure.fracture_pressure`).
    mud_weight : sequence of (float, float), optional
        Mud weights used while drilling, as pairs of TVD and density in
        g/cc, drawn as steps.
    leak_off : sequence of (float, float), optional
        Leak-off or formation-integrity tests, as pairs of TVD and
        equivalent mud weight in g/cc.
    measured : sequence of (float, float), optional
        Measured formation pressures (RFT/MDT, DST), as pairs of TVD and
        pressure in ``pressure_unit``.
    casing_shoes : sequence of float, optional
        Casing shoe depths (TVD), marked on the depth axis.
    depth_unit : {"m", "ft"}
        Unit of the depths.
    pressure_unit : {"bar", "psi", "kPa", "MPa"}
        Unit of the pressures.
    unit : {"g/cc", "ppg"}
        Unit of the equivalent mud weight axis.
    top, bottom : float, optional
        Depth window (TVD); the extent of ``tvd`` by default.
    title : str, optional
        Figure title.
    figsize : (float, float)
        Figure size in inches.
    """
    import matplotlib.pyplot as plt

    if unit not in ("g/cc", "ppg"):
        raise ValueError("unit must be 'g/cc' or 'ppg'")
    if (depth_unit, pressure_unit) not in _GRADIENT:
        raise ValueError("Use depth_unit 'm' or 'ft' and pressure_unit 'bar', 'psi', 'kPa' or 'MPa'")
    factor = 1.0 if unit == "g/cc" else _PPG_PER_G_CC
    gradient = _GRADIENT[(depth_unit, pressure_unit)]
    depth = np.asarray(getattr(tvd, "data", tvd), dtype=float).reshape(-1)

    def series(values: Any, name: str) -> np.ndarray:
        array = np.asarray(getattr(values, "data", values), dtype=float).reshape(-1)
        if array.shape != depth.shape:
            raise ValueError(f"{name} has {array.size} values; tvd has {depth.size}")
        return array

    def emw(pressure: Any, at: Any = depth) -> np.ndarray:
        at = np.asarray(at, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(at > 0, np.asarray(pressure, dtype=float) / (gradient * at), np.nan) * factor

    finite = depth[np.isfinite(depth)]
    if finite.size == 0:
        raise ValueError("tvd holds no depths")
    low = float(finite.min()) if top is None else float(top)
    high = float(finite.max()) if bottom is None else float(bottom)
    if not high > low:
        raise ValueError("bottom must be deeper than top")
    shown = np.isfinite(depth) & (depth >= low) & (depth <= high)
    if not shown.any():
        raise ValueError("No samples in the depth window")

    fig, ax = plt.subplots(figsize=figsize)
    if hydrostatic is not None:
        ax.plot(emw(series(hydrostatic, "hydrostatic"))[shown], depth[shown], color="tab:blue", linewidth=1.0,
                linestyle=":", label="hydrostatic")
    ax.plot(emw(series(pore_pressure, "pore_pressure"))[shown], depth[shown], color="tab:red", linewidth=0.9,
            label="pore pressure")
    ax.plot(emw(series(overburden, "overburden"))[shown], depth[shown], color="black", linewidth=1.1,
            label="overburden")
    if fracture_pressure is not None:
        # Dashed and drawn last, so it shows where it runs along the overburden.
        ax.plot(emw(series(fracture_pressure, "fracture_pressure"))[shown], depth[shown], color="tab:green",
                linewidth=1.4, linestyle="--", label="fracture pressure")
    if mud_weight is not None:
        at, density = _pairs(mud_weight, "mud_weight")
        order = np.argsort(at)
        ax.step(density[order] * factor, at[order], where="post", color="saddlebrown", linewidth=1.3,
                label="mud weight")
    if leak_off is not None:
        at, density = _pairs(leak_off, "leak_off")
        ax.scatter(density * factor, at, marker="v", s=55, color="tab:green", edgecolor="black", zorder=4,
                   label="leak-off test")
    if measured is not None:
        at, value = _pairs(measured, "measured")
        ax.scatter(emw(value, at), at, marker="o", s=22, color="tab:red", edgecolor="black", zorder=4,
                   label="measured pressure")
    if casing_shoes is not None:
        shoes = np.asarray(list(casing_shoes), dtype=float)
        shoes = shoes[(shoes >= low) & (shoes <= high)]
        ax.scatter(np.zeros(shoes.size), shoes, marker=">", s=70, color="black", clip_on=False, zorder=5,
                   transform=ax.get_yaxis_transform(), label="casing shoe")
    ax.set_ylim(high, low)
    ax.set_xlabel(f"Equivalent mud weight from the rig floor [{unit}]")
    ax.set_ylabel(f"TVD below the rig floor [{depth_unit}]")
    ax.grid(True, alpha=0.25)
    ax.set_title(title if title is not None else "Drilling window")
    # The legend sits under the plot, clear of the curves.
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0.0, 0.03 + 0.022 * ((len(labels) + 3) // 4), 1.0, 1.0))
    return Plot(fig, ax)
