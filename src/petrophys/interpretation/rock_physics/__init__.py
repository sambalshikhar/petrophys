"""Elastic and rock-physics calculations."""

from petrophys.interpretation.rock_physics.avo import (
    AVO_CLASSES,
    SyntheticSeismogram,
    aki_richards,
    avo_class,
    avo_intercept_gradient,
    ricker_wavelet,
    shuey,
    synthetic_from_well,
    zoeppritz_pp,
)
from petrophys.interpretation.rock_physics.brittleness import (
    GPA_PER_MPSI,
    MINERAL_BRITTLENESS_METHODS,
    RICKMAN_POISSON_BOUNDS,
    RICKMAN_YOUNG_BOUNDS_GPA,
    BrittlenessResult,
    LameParameters,
    brittleness_from_well,
    lame_parameters,
    mineral_brittleness,
    rickman_brittleness,
)
from petrophys.interpretation.rock_physics.elastic import (
    ElasticProperties,
    elastic_properties,
    velocity_from_slowness_us_per_ft,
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
    "GPA_PER_MPSI",
    "MINERAL_BRITTLENESS_METHODS",
    "RICKMAN_POISSON_BOUNDS",
    "RICKMAN_YOUNG_BOUNDS_GPA",
    "BrittlenessResult",
    "LameParameters",
    "brittleness_from_well",
    "lame_parameters",
    "mineral_brittleness",
    "rickman_brittleness",
    "ElasticProperties",
    "elastic_properties",
    "velocity_from_slowness_us_per_ft",
]
