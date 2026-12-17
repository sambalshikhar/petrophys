"""Borehole image panel, oriented to azimuth when the navigation curves are there."""

from __future__ import annotations

from petrophys._internal.advice import Advice
from petrophys.visualization._data import depth_limits
from petrophys.visualization.base import Plot
from petrophys.visualization.style import _styled_plot

import warnings
from typing import Optional, Tuple
from petrophys._internal.stack import external_stacklevel

try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:  # pragma: no cover
    HAS_MATPLOTLIB = False

from petrophys.interpretation.borehole_imaging import BoreholeImageData, get_navigation, orient_to_azimuth, plot_fmi


@_styled_plot
def fmi_panel(
    fmi_image: BoreholeImageData,
    top: Optional[float] = None,
    bottom: Optional[float] = None,

    orient: bool = True,
    equalize: str = "dynamic",
    figsize: Tuple[float, float] = (5, 11),
) -> Plot:
    """Borehole image panel: the image (oriented to azimuth when navigation
    is there) with the image-log colours, dark conductive and light resistive.
    ``top`` and ``bottom`` set the depth window."""
    _require_matplotlib()
    image = _prepared_fmi_image(fmi_image, depth_limits(fmi_image.depth, top, bottom), orient)
    fig, ax = plt.subplots(figsize=figsize)
    plot_fmi(image, ax=ax, equalize=equalize, interpolation="nearest")
    fig.tight_layout()
    return Plot(fig, ax)


def _prepared_fmi_image(
    image: BoreholeImageData,
    depth_range: Optional[Tuple[float, float]],
    orient: bool,
) -> BoreholeImageData:
    data = image.filter_by_depth(*depth_range) if depth_range is not None else image
    if orient and not data.metadata.get("oriented"):
        if get_navigation(data):
            return orient_to_azimuth(data)
        warnings.warn(
            Advice("fmi_panel: orientation requested but no navigation curve "
            "(P1AZ/HAZI/RB) was found; plotting the raw un-oriented image "
            "(x-axis is borehole sample, not azimuth). Provide navigation or "
            "pass orient=False to silence this.", ('orient',)),
            stacklevel=external_stacklevel(),
        )
    return data


def _require_matplotlib() -> None:
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for visualization")


__all__ = [
    "fmi_panel",
]
