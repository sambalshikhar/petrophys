"""
Quality checks and borehole-condition diagnostics.

This umbrella module contains tools for:
- Bad hole detection (washout, flags)
- Plausibility-range checks
- Held (stuck or padded) tool readings
- Curves off depth against each other
- Statistical outliers (three-sigma, Hampel, moving average)
"""
from petrophys.preprocessing.quality.bad_hole import (
    WashoutDetection,
    apply_quality_flags,
    detect_washout,
    bad_hole_flags,
    large_hole_flag,
    low_density_flag,
    pef_exclusion_flag,
    washout_flag,
    mask_bad_hole_curves,
)
from petrophys.preprocessing.quality.depth_match import DepthMatch, depth_match
from petrophys.preprocessing.quality.depth_alignment import (
    LogDepthShift,
    find_log_depth_shift,
    shift_curves,
)
from petrophys.preprocessing.quality.held_readings import (
    HeldReadings,
    find_held_readings,
    held_reading_mask,
)
from petrophys.preprocessing.quality.value_ranges import (
    VALUE_RANGE_RULES,
    VALUE_RANGE_QC_PARAMETER,
    apply_value_range_qc,
    clean_curve_values,
    value_range_qc_note,
)
from petrophys.preprocessing.quality.outliers import (
    OutlierFlags,
    hampel_outliers,
    moving_average_anomalies,
    sigma_outliers,
)
from petrophys.preprocessing.quality.wellbore import WellboreQC

__all__ = [
    # Bad Hole
    "WashoutDetection",
    "detect_washout",
    "bad_hole_flags",
    "washout_flag",
    "large_hole_flag",
    "low_density_flag",
    "pef_exclusion_flag",
    "mask_bad_hole_curves",
    "apply_quality_flags",
    # Depth alignment
    "DepthMatch",
    "depth_match",
    "LogDepthShift",
    "find_log_depth_shift",
    "shift_curves",
    # Held readings
    "HeldReadings",
    "find_held_readings",
    "held_reading_mask",
    # Value Range QC
    "VALUE_RANGE_RULES",
    "VALUE_RANGE_QC_PARAMETER",
    "apply_value_range_qc",
    "clean_curve_values",
    "value_range_qc_note",
    # Outliers
    "OutlierFlags",
    "sigma_outliers",
    "hampel_outliers",
    "moving_average_anomalies",
    "WellboreQC",
]
