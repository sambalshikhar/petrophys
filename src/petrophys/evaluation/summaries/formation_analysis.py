"""
Formation-level analysis module.

This module provides tools for analyzing well log data by geological
formation. It reads formation tops from CSV files, runs per-formation
summaries, and exports comprehensive reports.

Supported CSV formats:
    1. Simple: formation_name, top_depth, bottom_depth
    2. NPD stratigraphic picks: Well identifier, Surface, MD columns
    3. Danish format: wellName, formationName, topDepth, bottomDepth
"""

from typing import Optional, List, Dict, Union, Any
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

from petrophys.evaluation.summaries.zone_summary import (
    ZoneSummary,
    _one_pay_gap_warning,
    calculate_zone_summary,
    pay_average_curves,
)
from petrophys.model.intervals import Formation, IntervalKind
from petrophys._internal.statistics import finite_min_max
from petrophys._internal.analysis_helpers import cell_thickness
from petrophys._internal.stack import external_stacklevel


@dataclass
class FormationSummary:
    """Summary results for a single formation."""
    formation: Formation
    zone_summary: ZoneSummary

    # Per-formation curve statistics (over entire formation, not just pay)
    avg_gr: float = np.nan
    avg_rhob: float = np.nan
    avg_nphi: float = np.nan
    avg_rdep: float = np.nan
    avg_phit: float = np.nan

    # Data coverage
    data_coverage_pct: float = 0.0


@dataclass
class FormationAnalysisResult:
    """Complete formation analysis results for a well."""
    well_name: str
    formations: List[Formation]
    summaries: List[FormationSummary]
    depth_unit: str = "m"
    union_gross: Optional[float] = None
    union_net_pay: Optional[float] = None
    #: Workflow result the summaries were computed from, when produced by
    #: :func:`run_formation_analysis` (inspect its trace for provenance).
    workflow_result: Optional[Any] = None
    #: Curve each pay average is taken from, e.g. ``{"Avg PHIE": "PHIE_CC"}``
    #: (see :func:`~petrophys.evaluation.summaries.zone_summary.pay_average_curves`).
    curves: Dict[str, Optional[str]] = field(default_factory=dict)

    @property
    def total_gross(self) -> float:
        if self.union_gross is not None:
            return self.union_gross
        return sum(s.zone_summary.gross_thickness for s in self.summaries)

    @property
    def total_net_pay(self) -> float:
        if self.union_net_pay is not None:
            return self.union_net_pay
        return sum(s.zone_summary.net_pay for s in self.summaries)

    def to_dataframe(self):
        """Convert results to a pandas DataFrame.

        ``N/G (reservoir)`` is net reservoir / gross and ``Pay/Gross`` is net
        pay / gross. ``Avg PHIE``, ``Avg Sw``, ``Avg VCL`` and ``Avg Perm
        (mD)`` are over the net-pay samples: porosity and clay volume
        weighted by thickness, Sw by pore volume (porosity times thickness),
        permeability a geometric mean. ``HCPV`` is the hydrocarbon pore
        thickness in the depth unit of the thickness columns and ``BVW`` the
        thickness-weighted bulk volume of water over net pay, v/v. ``Avg
        GR``, ``Avg RHOB``, ``Avg NPHI``, ``Avg RDEP`` and ``Avg PHIT`` are
        sample means over the whole formation. ``DataFrame.attrs["curves"]``
        names the curve each pay average is taken from. Where that is a
        core-corrected curve (``PHIE_CC``, ``PERM_CC``) that some pay
        samples lack, those samples read the plain curve, and
        ``DataFrame.attrs["plain_curve_pay_samples"]`` gives their number
        per formation, e.g. ``{"Etive Fm.": {"PERM": 12}}``.
        """
        import pandas as pd

        rows = []
        for s in self.summaries:
            zs = s.zone_summary
            rows.append({
                "Formation": s.formation.name,
                "Top": s.formation.top_depth,
                "Bottom": s.formation.bottom_depth,
                f"Gross ({self.depth_unit})": zs.gross_thickness,
                f"Net Rock ({self.depth_unit})": zs.net_rock,
                f"Net Reservoir ({self.depth_unit})": zs.net_reservoir,
                f"Net Pay ({self.depth_unit})": zs.net_pay,
                "N/G (reservoir)": zs.reservoir_ntg,
                "Pay/Gross": zs.ntg,
                "Avg PHIE": zs.avg_phie,
                "Avg Sw": zs.avg_sw,
                "Avg VCL": zs.avg_vcl,
                "Avg Perm (mD)": zs.avg_perm,
                "Avg GR": s.avg_gr,
                "Avg RHOB": s.avg_rhob,
                "Avg NPHI": s.avg_nphi,
                "Avg RDEP": s.avg_rdep,
                "Avg PHIT": s.avg_phit,
                "HCPV": zs.hcpv,
                "BVW": zs.bvw,
                "Samples": zs.n_samples,
                "Pay Samples": zs.n_pay_samples,
                "Data Coverage %": s.data_coverage_pct,
            })

        frame = pd.DataFrame(rows)
        frame.attrs["curves"] = dict(self.curves)
        frame.attrs["plain_curve_pay_samples"] = {
            s.formation.name: {key: count for key, count in (
                ("PHIE", s.zone_summary.phie_plain_samples), ("PERM", s.zone_summary.perm_plain_samples),
            ) if count}
            for s in self.summaries
            if s.zone_summary.phie_plain_samples or s.zone_summary.perm_plain_samples
        }
        return frame

    def to_csv(self, filepath: Union[str, Path]) -> None:
        """Export results to CSV."""
        df = self.to_dataframe()
        df.to_csv(filepath, index=False, float_format="%.4f")

    def print_report(self) -> None:
        """Print a formatted report to stdout."""
        print(f"\n{'=' * 90}")
        print(f"FORMATION ANALYSIS REPORT - {self.well_name}")
        print(f"{'=' * 90}")

        header = (f"{'Formation':<25s} {'Top':>8s} {'Bot':>8s} "
                  f"{'Gross':>7s} {'NtPay':>7s} {'Pay/G':>6s} "
                  f"{'PHIE':>6s} {'Sw':>6s} {'VCL':>6s} {'Perm':>8s}")
        print(header)
        print("-" * 90)

        for s in self.summaries:
            zs = s.zone_summary
            phie_str = f"{zs.avg_phie:.3f}" if not np.isnan(zs.avg_phie) else "  -  "
            sw_str = f"{zs.avg_sw:.3f}" if not np.isnan(zs.avg_sw) else "  -  "
            vcl_str = f"{zs.avg_vcl:.3f}" if not np.isnan(zs.avg_vcl) else "  -  "
            perm_str = f"{zs.avg_perm:.2f}" if not np.isnan(zs.avg_perm) else "    -   "

            print(f"{s.formation.name:<25s} "
                  f"{s.formation.top_depth:>8.1f} {s.formation.bottom_depth:>8.1f} "
                  f"{zs.gross_thickness:>7.1f} {zs.net_pay:>7.1f} "
                  f"{zs.ntg:>6.1%} "
                  f"{phie_str:>6s} {sw_str:>6s} {vcl_str:>6s} {perm_str:>8s}")

        print("-" * 90)
        print(f"{'TOTAL':<25s} "
              f"{'':>8s} {'':>8s} "
              f"{self.total_gross:>7.1f} {self.total_net_pay:>7.1f}")
        print(f"{'=' * 90}")


def load_formations_csv(
    filepath: Union[str, Path], well_name: Optional[str] = None,
    format: str = "auto", *, terminal_depth: Optional[float] = None,
    rank: Optional[str] = None, **read_options,
) -> List[Formation]:
    """Load bounded formations using the shared validated importer.

    Top-only inputs require terminal_depth; CSV/Excel/DataFrame options are
    forwarded to read_formations. The simple/NPD/Danish format names are
    accepted. rank selects one stratigraphic level when explicitly supplied.
    """
    from petrophys.model.formation_tops import FormationTops

    return FormationTops.from_csv(
        filepath, well_name=well_name, format=format,
        terminal_depth=terminal_depth, rank=rank, **read_options,
    ).intervals


def _get_formation_average(well, curve_name: str, mask: np.ndarray) -> float:
    """Get mean of a curve over a depth mask."""
    curve = well.get(curve_name)
    if curve is None:
        return np.nan
    data = curve.data[mask]
    valid = data[~np.isnan(data)]
    return float(np.mean(valid)) if len(valid) > 0 else np.nan


@_one_pay_gap_warning()
def analyze_formations(
    well,
    formations: List[Formation],
    net_pay_curve: str = "NET_PAY",
    net_reservoir_curve: str = "NET_RES",
    net_rock_curve: str = "NET_ROCK",
    *, terminal_depth: Optional[float] = None, rank: Optional[str] = None,
) -> FormationAnalysisResult:
    """
    Run formation-level analysis on a well with computed curves.

    The well should already have petrophysical curves computed
    (VCL, PHIE, SW, PERM, NET_PAY, etc.) before calling this function.

    Parameters
    ----------
    well : Well
        Well object with computed curves (after workflow execution)
    formations : list of Formation
        Formation definitions (from load_formations_csv or manual)
    net_pay_curve : str
        Name of the net pay flag curve
    net_reservoir_curve : str
        Name of the net reservoir flag curve
    net_rock_curve : str
        Name of the net rock flag curve
    terminal_depth : float, optional
        Bottom of the last formation, in the well's depth unit; required
        when the formations are tops without bottom depths
    rank : str, optional
        Stratigraphic level to analyze when the formations mix levels, e.g.
        ``"formation"`` or ``"group"``

    Returns
    -------
    FormationAnalysisResult
        Formation-level analysis results

    Examples
    --------
    >>> formations = load_formations_csv("formations.csv")
    >>> result = analyze_formations(well, formations)
    >>> result.print_report()
    >>> result.to_csv("formation_results.csv")
    """
    depth = getattr(well, "depth", None)
    depth_unit = getattr(well, "_depth_unit", "ft")

    if depth is None:
        return FormationAnalysisResult(
            well_name=well.header.well_name or "Unknown",
            formations=[],
            summaries=[],
            depth_unit=depth_unit,
        )
    depth = np.asarray(depth, dtype=float)

    # Filter formations to well depth range
    well_top, well_bottom = finite_min_max(depth)
    if well_top is None or well_bottom is None:
        return FormationAnalysisResult(
            well_name=well.header.well_name or "Unknown",
            formations=[],
            summaries=[],
            depth_unit=depth_unit,
        )

    from petrophys.io.geology_reader import read_formations
    from petrophys.model.formation_tops import FormationTops
    if formations is not None and not (isinstance(formations, (list, tuple)) and len(formations) == 0):
        table = read_formations(formations, well=well)
        formations = FormationTops._from_table(table, IntervalKind.FORMATION, terminal_depth, rank).intervals
    else:
        formations = []

    valid_formations = []
    for fm in formations:
        if fm.bottom_depth > well_top and fm.top_depth < well_bottom:
            # Clip to well range
            clipped = Formation(
                name=fm.name,
                top_depth=max(fm.top_depth, well_top),
                bottom_depth=min(fm.bottom_depth, well_bottom),
                lithology=fm.lithology,
                age=fm.age,
                metadata=dict(fm.metadata),
            )
            valid_formations.append(clipped)

    # Guard: if formations were supplied but NONE overlap the log, the tops are
    # almost certainly in a different depth reference/unit (e.g. metres vs feet).
    if formations and not valid_formations:
        import warnings
        fm_top = min(fm.top_depth for fm in formations)
        fm_bot = max(fm.bottom_depth for fm in formations)
        warnings.warn(
            f"None of the {len(formations)} formation tops "
            f"({fm_top:.0f}-{fm_bot:.0f}) overlap the well depth range "
            f"({well_top:.0f}-{well_bottom:.0f} {depth_unit}). Check that the tops "
            "use the same depth reference and unit (ft vs m) as the log.",
            stacklevel=external_stacklevel(),
        )

    summaries = []
    union_mask = np.zeros(depth.shape, dtype=bool)
    curves = pay_average_curves(well)
    for fm in valid_formations:
        # Zone summary (net pay, NTG, averages over pay)
        zs = calculate_zone_summary(
            well,
            top_depth=fm.top_depth,
            bottom_depth=fm.bottom_depth,
            zone_name=fm.name,
            net_pay_curve=net_pay_curve,
            net_reservoir_curve=net_reservoir_curve,
            net_rock_curve=net_rock_curve,
            include_bottom=fm.bottom_depth == well_bottom,
            phie_curve=curves["PHIE"],
            perm_curve=curves["PERM"],
        )

        # Formation-wide curve averages (over entire formation, not just pay)
        mask = (depth >= fm.top_depth) & (
            (depth <= fm.bottom_depth) if fm.bottom_depth == well_bottom else (depth < fm.bottom_depth)
        )
        union_mask |= mask

        avg_gr = _get_formation_average(well, "GR", mask)
        avg_rhob = _get_formation_average(well, "RHOB", mask)
        avg_nphi = _get_formation_average(well, "NPHI", mask)
        avg_rdep = _get_formation_average(well, "RDEP", mask)
        avg_phit = _get_formation_average(well, "PHIT", mask)

        # Data coverage: % of samples with valid RHOB in this formation
        rhob_curve = well.get("RHOB")
        if rhob_curve is not None:
            rhob_in_fm = rhob_curve.data[mask]
            valid_count = np.sum(~np.isnan(rhob_in_fm))
            total_count = len(rhob_in_fm)
            coverage = 100.0 * valid_count / total_count if total_count > 0 else 0.0
        else:
            coverage = 0.0

        summaries.append(FormationSummary(
            formation=fm,
            zone_summary=zs,
            avg_gr=avg_gr,
            avg_rhob=avg_rhob,
            avg_nphi=avg_nphi,
            avg_rdep=avg_rdep,
            avg_phit=avg_phit,
            data_coverage_pct=coverage,
        ))

    thickness = cell_thickness(depth)
    net_pay = well.get(net_pay_curve)
    pay_mask = union_mask & (net_pay.data > 0.5) if net_pay is not None else np.zeros_like(union_mask)
    return FormationAnalysisResult(
        well_name=well.header.well_name or "Unknown",
        formations=valid_formations,
        summaries=summaries,
        depth_unit=depth_unit,
        union_gross=float(np.sum(thickness[union_mask])),
        union_net_pay=float(np.sum(thickness[pay_mask])),
        curves={
            "Avg PHIE": curves["PHIE"],
            "Avg Sw": "SW" if well.get("SW") is not None else None,
            "Avg VCL": "VCL" if well.get("VCL") is not None else None,
            "Avg Perm (mD)": curves["PERM"],
        },
    )


def run_formation_analysis(
    las_path: Union[str, Path],
    formations_csv_path: Union[str, Path],
    well_name: Optional[str] = None,
    csv_format: str = "auto",
    workflow_config: Optional[Any] = None,
    standardize: bool = True,
    *,
    rank: Optional[str] = None,
    **workflow_kwargs
) -> FormationAnalysisResult:
    """
    End-to-end formation analysis: load LAS, run workflow, analyze by formation.

    This is a convenience function that combines:

    1. Loading the LAS file
    2. Standardizing curves
    3. Loading formation definitions from CSV and attaching them to the
       well, as ``petrophys.read(path, formations=...)`` does
    4. Running the dynamic workflow, which sees the formations
    5. Computing per-formation summaries

    Parameters
    ----------
    las_path : str or Path
        Path to LAS file
    formations_csv_path : str or Path
        Path to formations CSV file
    well_name : str, optional
        Well name for filtering formations (needed for NPD format)
    csv_format : str
        CSV format: "auto", "simple", "npd", "danish"
    workflow_config : DynamicWorkflowConfig, optional
        Workflow configuration (if None, uses workflow_kwargs)
    standardize : bool
        Whether to standardize curves before workflow
    rank : str, optional
        Stratigraphic level to analyze when the tops mix levels, e.g.
        ``"group"`` or ``"formation"``. For NPD-style picks without a rank
        column, the level is read from the name suffix (GP./Fm./Mb.).
    **workflow_kwargs
        Additional workflow configuration parameters

    Returns
    -------
    FormationAnalysisResult
        Formation-level analysis results. ``workflow_result`` holds the
        interpretation the summaries were computed from.

    Raises
    ------
    RuntimeError
        If the interpretation workflow fails; summaries are never computed
        from a failed interpretation.
    ValueError
        If no formations are found for the well.

    Examples
    --------
    >>> result = run_formation_analysis(
    ...     "well.las",
    ...     "formations.csv",
    ...     rw=0.05,
    ...     lithology="clastic",
    ... )
    >>> result.print_report()
    >>> result.to_csv("output.csv")
    """
    from petrophys.api import _attach_geology
    from petrophys.io import read_las
    from petrophys.preprocessing.standardization import standardize_curves
    from petrophys.workflow import run_dynamic_workflow

    # 1. Load LAS
    well = read_las(str(las_path))

    # 2. Standardize
    if standardize:
        well = standardize_curves(well, rename_curves=True, convert_units=True)

    # 3. Load formations and attach them before the workflow runs.
    formations = load_formations_csv(
        formations_csv_path,
        well_name=well_name,
        format=csv_format,
        terminal_depth=well.bottom,
        rank=rank,
        well=well,
    )

    if not formations:
        raise ValueError(
            f"No formations found in {formations_csv_path}"
            + (f" for well '{well_name}'" if well_name else "")
        )
    _attach_geology(
        well, formations=formations_csv_path,
        formation_options={"well_name": well_name} if well_name else None,
    )

    # 4. Run dynamic workflow; never summarize a failed interpretation.
    wf_result = run_dynamic_workflow(well, config=workflow_config, **workflow_kwargs)
    wf_result.raise_for_errors()

    # 5. Analyze by formation
    result = analyze_formations(well, formations)
    result.workflow_result = wf_result

    return result
