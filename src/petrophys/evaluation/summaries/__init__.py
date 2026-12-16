"""
Zone and formation summaries: averages, net-to-gross and formation analysis.
"""

from petrophys.evaluation.summaries.zone_summary import (
    ZoneSummary,
    calculate_zone_summary,
    summarize_zones,
)
from petrophys.evaluation.summaries.net_gross import (
    NetGrossResult,
    calculate_net_gross,
    ntg_by_zone,
)
from petrophys.evaluation.summaries.averages import (
    zone_averages,
    pay_averages,
    weighted_averages,
    pore_volume_weighted_sw,
)
from petrophys.evaluation.summaries.statistics import (
    class_statistics,
    curve_statistics,
    flagged_intervals,
    linear_regression,
    zone_statistics,
    percentile_key,
)
from petrophys.evaluation.summaries.ranking import (
    HIGHER_IS_BETTER,
    LOWER_IS_BETTER,
    best_and_weakest,
    property_direction,
)
from petrophys.evaluation.volumetrics.hydrocarbon_pore_volume import (
    HCPVResult,
    calculate_hcpv,
    ooip,
    ogip,
)
from petrophys.evaluation.summaries.formation_analysis import (
    Formation,
    FormationSummary,
    FormationAnalysisResult,
    load_formations_csv,
    analyze_formations,
    run_formation_analysis,
)

__all__ = [
    # Curve statistics
    "curve_statistics",
    "zone_statistics",
    "class_statistics",
    "linear_regression",
    "flagged_intervals",
    # Zone ranking
    "HIGHER_IS_BETTER",
    "LOWER_IS_BETTER",
    "best_and_weakest",
    "property_direction",
    "percentile_key",
    # Zone summary
    "ZoneSummary",
    "calculate_zone_summary",
    "summarize_zones",
    # Net gross
    "NetGrossResult",
    "calculate_net_gross",
    "ntg_by_zone",
    # Averages
    "zone_averages",
    "pay_averages",
    "weighted_averages",
    "pore_volume_weighted_sw",
    # HCPV
    "HCPVResult",
    "calculate_hcpv",
    "ooip",
    "ogip",
    # Formation analysis
    "Formation",
    "FormationSummary",
    "FormationAnalysisResult",
    "load_formations_csv",
    "analyze_formations",
    "run_formation_analysis",
]
