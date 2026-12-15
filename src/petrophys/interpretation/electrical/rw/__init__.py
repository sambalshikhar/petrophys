"""
Formation water resistivity (Rw) from SP, salinity or a measured value, at formation temperature.

This module provides multiple methods for calculating formation
water resistivity at formation temperature.
"""

from petrophys.interpretation.electrical.rw.rw_module import RwModule, calculate_rw
from petrophys.interpretation.electrical.rw.sp_rw import (
    calculate_ssp, sp_lines, rw_from_sp, rw_from_ssp, rw_from_ssp_bateman_konen,
)
from petrophys.interpretation.electrical.rw.salinity_rw import rw_from_salinity, salinity_from_rw
from petrophys.interpretation.electrical.rw.temp_correction import correct_rw_temperature
from petrophys.interpretation.electrical.rw.sp_window import SpRwEstimate, sp_rw_in_window
from petrophys.interpretation.electrical.rw.rwa import apparent_water_resistivity, sw_from_rwa

__all__ = [
    "RwModule",
    "calculate_rw",
    "sp_lines",
    "rw_from_sp",
    "rw_from_ssp",
    "rw_from_ssp_bateman_konen",
    "calculate_ssp",
    "SpRwEstimate",
    "sp_rw_in_window",
    "rw_from_salinity",
    "salinity_from_rw",
    "correct_rw_temperature",
    "apparent_water_resistivity",
    "sw_from_rwa",
]
