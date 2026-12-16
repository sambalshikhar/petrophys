"""
Main permeability estimation module.

References
----------
Buckles, R.S. (1965). Correlating and averaging connate water saturation
data. *Journal of Canadian Petroleum Technology* 4(1).
"""

from typing import TYPE_CHECKING, Optional, Sequence, Union, List, Dict, Any
from dataclasses import dataclass, field
import numpy as np

from petrophys.interpretation.core_analysis.calibration import (
    PorosityCorrection,
    PoroPermTransform,
    core_data,
    fit_porosity_correction,
    fit_log_poro_perm_transform_from_correction,
)
from petrophys.model.constants import DefaultParameters
from petrophys.interpretation.permeability.timur import timur
from petrophys.interpretation.permeability.coates_denoo import (
    WYLLIE_ROSE_PRESETS,
    coates_denoo,
    wyllie_rose,
)
from petrophys.interpretation.permeability.lith_vcl import (
    DEFAULT_MAX_PERM_MD,
    lith_vcl_parameter_labels,
    lith_vcl_permeability,
)
from petrophys._internal.analysis_helpers import get_curve, get_curve_data_depthwise
from petrophys._internal.benchmark import reproducing_benchmark

if TYPE_CHECKING:
    from petrophys.model.well import Well

PERMEABILITY_MAX_MD = DEFAULT_MAX_PERM_MD

#: Coates-Denoo constant ``a`` of a carbonate run, k = a * PHIE^4 *
#: ((1 - SWIRR) / SWIRR)^2, in place of the sandstone 10000. Carbonate core
#: (the 17 COSTA wells) asks for a median a of 3.2 at Swirr 0.05 and of 71.5
#: at Swirr 0.20; 15 is their geometric mean, within a factor of about 5 of
#: the core at either Swirr.
CARBONATE_COATES_COEFFICIENT = 15.0

#: Fewest core-log porosity pairs a gated core porosity correction may rest on
#: (see ``PermeabilityModule(min_porosity_r_squared=...)``). With 8 pairs an r^2
#: of 0.5 is the 5% significance level of the correlation: t = r sqrt(n - 2) /
#: sqrt(1 - r^2) = sqrt(6) = 2.45, the two-sided 5% point of Student's t with 6
#: degrees of freedom.
CORE_POROSITY_MIN_POINTS = 8

SWIRR_EXPLICIT_CURVES = ("SWIRR", "SWI", "SWIR")
NMR_SWIRR_CURVES = ("SWIRR_NMR", "NMR_SWIRR", "SWIRR_CMR", "CMR_SWIRR")
NMR_TOTAL_POROSITY_CURVES = (
    "NMR_PHIT",
    "MPHI",
    "TCMR",
    "CMRPHI",
    "NMRP",
    "PHINMR",
)
NMR_BVI_CURVES = ("NMR_BVI", "MBVI", "CBVI", "CMR_BVI", "BVI")
NMR_FFI_CURVES = ("NMR_FFI", "MFFI", "CMFF", "CMR_FFI", "FFI")


def _cap_permeability(perm: np.ndarray, max_perm: float = PERMEABILITY_MAX_MD) -> np.ndarray:
    """Cap finite permeability values while preserving NaNs."""
    capped = np.asarray(perm, dtype=float).copy()
    finite = np.isfinite(capped)
    capped[finite] = np.minimum(capped[finite], max_perm)
    return capped


def _as_fraction_if_percent(values: np.ndarray) -> np.ndarray:
    """Convert percentage-like saturation values to fractions."""
    arr = np.asarray(values, dtype=float).copy()
    finite = arr[np.isfinite(arr)]
    if not finite.size:
        return arr
    if reproducing_benchmark():
        # Apply the selected benchmark context profile's calculation rules.
        level = np.nanmax(np.abs(finite))
        if level > 1.5 and level <= 100.0:
            arr = arr / 100.0
        return arr
    # A percent curve has its typical value above 1.5; spikes in a v/v curve
    # do not make it one (they are rejected by _valid_swirr instead).
    if np.median(np.abs(finite)) > 1.5 and np.nanmax(np.abs(finite)) <= 100.0:
        arr = arr / 100.0
    return arr


def _valid_swirr(values: np.ndarray) -> np.ndarray:
    arr = _as_fraction_if_percent(values)
    return np.isfinite(arr) & (arr > 0.0) & (arr <= 1.0)


def _filled_swirr_result(
    data: np.ndarray,
    source: str,
    source_curve: Optional[str],
    metadata: Dict[str, Any],
) -> tuple[Union[float, np.ndarray], str, Optional[float], Dict[str, Any]]:
    """Return a Swirr curve when broadly populated, otherwise its valid median."""
    values = _as_fraction_if_percent(data)
    valid = _valid_swirr(values)
    valid_fraction = np.count_nonzero(valid) / max(len(values), 1)
    metadata = dict(metadata)
    metadata.update(
        {
            "source": source,
            "source_curve": source_curve,
            "valid_fraction": float(valid_fraction),
        }
    )
    if valid_fraction >= 0.5:
        filled = values.copy()
        filled[~valid] = float(np.nanmedian(values[valid]))
        return filled, source, None, metadata

    return float(np.nanmedian(values[valid])), f"{source}_median", None, metadata


@dataclass
class CorePermModel:
    """Core-derived porosity correction, with an optional poro-perm transform.

    ``perm_transform`` is None when the well has core porosity but no usable
    core permeability: the porosity correction (and PHIE_CC) still applies,
    it just predicts no permeability.
    """

    porosity_correction: PorosityCorrection
    source_well: str
    source_field: str
    perm_transform: Optional[PoroPermTransform] = None
    source_formation: Optional[str] = None
    source_type: str = "same_well_core"
    input_curve: str = "PHIE"
    core_porosity_curve: Optional[str] = None
    core_permeability_curve: Optional[str] = None
    #: The clay volume the transform's core plugs span (their 95th percentile);
    #: no permeability is predicted in rock more shaly than that.
    vcl_max: Optional[float] = None

    @property
    def n_core_points(self) -> int:
        """Return the number of matched core points the model is based on."""
        if self.perm_transform is not None:
            return self.perm_transform.n_points
        return self.porosity_correction.n_points

    def predict(
        self, porosity: np.ndarray, vcl: Optional[np.ndarray] = None,
        vcl_cap: Optional[Union[float, np.ndarray]] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict corrected porosity and permeability for a log curve.

        Permeability comes from the corrected porosity, on the scale of the
        core porosity the transform was fitted on. It is all-NaN when the
        model has no fitted poro-perm transform, and NaN where the sample lies
        outside the rock of the core pairs: corrected porosity outside their
        porosity range (shale, or shallow unconsolidated rock far more porous
        than the cored reservoir), or clay volume ``vcl`` above
        :attr:`vcl_max` or above ``vcl_cap`` (v/v, one value or one per
        sample; the net-rock clay cutoff of a run). The exponential transform
        is not extrapolated.
        """
        phi_corr = self.porosity_correction.predict(porosity)
        phi_flow = np.asarray(phi_corr, dtype=float)
        if self.perm_transform is None:
            perm = np.full_like(phi_flow, np.nan)
        else:
            perm = np.clip(self.perm_transform.predict(phi_flow), 0.001, PERMEABILITY_MAX_MD)
            low, high = self.perm_transform.porosity_min, self.perm_transform.porosity_max
            if not reproducing_benchmark() and np.isfinite(low) and np.isfinite(high):
                with np.errstate(invalid="ignore"):
                    perm = np.where((phi_flow < low) | (phi_flow > high), np.nan, perm)
            if not reproducing_benchmark() and vcl is not None:
                limits = [limit for limit in (self.vcl_max, vcl_cap) if limit is not None]
                with np.errstate(invalid="ignore"):
                    for limit in limits:
                        perm = np.where(np.asarray(vcl, dtype=float) > limit, np.nan, perm)
        return phi_corr, perm


@dataclass
class PermeabilityResult:
    """Result container for permeability."""

    perm: np.ndarray
    method: str
    swi_used: Optional[Union[float, np.ndarray]] = None
    swi_source: str = "not_used"
    bvw_irr: Optional[float] = None
    swi_metadata: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


def hc_swirr(
    sw: np.ndarray,
    rdep: np.ndarray,
    resflag: np.ndarray,
    rt_cutoff: float = 5.0,
    percentile: float = 5.0,
    min_samples: int = 10,
    fallback_swirr: float = 0.20,
) -> tuple[float, int, str]:
    """
    Estimate irreducible water saturation from hydrocarbon-bearing samples.

    The primary estimate is ``percentile(SW[resflag & RDEP > rt_cutoff])``.
    When the mask has too few samples, a scalar fallback Swirr is returned.
    """
    sw = np.asarray(sw, dtype=float)
    rdep = np.asarray(rdep, dtype=float)
    resflag = np.asarray(resflag, dtype=bool)
    hc_mask = resflag & np.isfinite(sw) & np.isfinite(rdep) & (rdep > rt_cutoff)
    n_samples = int(np.count_nonzero(hc_mask))
    if n_samples > min_samples:
        swirr = float(np.percentile(sw[hc_mask], percentile))
        return float(np.clip(swirr, 0.01, 1.0)), n_samples, "hc_mask_p5"
    return float(fallback_swirr), n_samples, "default_0.20"


def swirr_app(
    sw: np.ndarray,
    rdep: np.ndarray,
    resflag: np.ndarray,
    rt_cutoff: float = 5.0,
    percentile: float = 5.0,
    min_samples: int = 10,
    fallback_swirr: float = 0.20,
) -> tuple[np.ndarray, float, int, str]:
    """
    Build the SWIRR_APP curve from the hydrocarbon-mask Swirr method.

    The selected scalar Swirr is the P5 of ``SW`` where the reservoir flag is
    true and ``RDEP/RT`` exceeds the cutoff. The returned curve is a constant
    log so downstream exports can audit which Swirr value permeability used.
    """
    sw = np.asarray(sw, dtype=float)
    swirr, n_samples, source = hc_swirr(
        sw,
        rdep,
        resflag,
        rt_cutoff=rt_cutoff,
        percentile=percentile,
        min_samples=min_samples,
        fallback_swirr=fallback_swirr,
    )
    return np.full_like(sw, swirr, dtype=float), swirr, n_samples, source


def apparent_swirr(
    phi: np.ndarray,
    sw: np.ndarray,
    vcl: Optional[np.ndarray] = None,
    vcl_cutoff: float = 0.35,
    phi_cutoff: float = 0.10
) -> tuple[np.ndarray, float, int]:
    """
    Buckles-style Swirr estimate for direct callers.

    The dynamic workflow does not use this estimate; it uses
    ``hc_swirr`` through ``resolve_swirr``.
    """
    phi = np.asarray(phi, dtype=float)
    sw = np.asarray(sw, dtype=float)
    mask = np.isfinite(phi) & np.isfinite(sw) & (phi > phi_cutoff)
    if vcl is not None:
        vcl = np.asarray(vcl, dtype=float)
        mask &= np.isfinite(vcl) & (vcl <= vcl_cutoff)
    if np.count_nonzero(mask) < 10:
        mask = np.isfinite(phi) & np.isfinite(sw) & (phi > max(phi_cutoff * 0.7, 0.05))
    if np.count_nonzero(mask) == 0:
        raise ValueError("Cannot estimate apparent Swirr without valid PHIE/SW samples")
    bvw_irr = float(np.nanmedian(phi[mask] * sw[mask]))
    phi_safe = np.where(phi <= 1e-4, 1e-4, phi)
    swi_app = np.clip(bvw_irr / phi_safe, 0.01, 1.0)
    return swi_app, bvw_irr, int(np.count_nonzero(mask))


def _resolve_resflag(well: "Well", phi: np.ndarray) -> tuple[np.ndarray, str]:
    """Resolve a reservoir flag, deriving a fallback only for direct callers."""
    resflag, resflag_source, _ = get_curve_data_depthwise(well, ["RESFLAG", "NET_RES"])
    if resflag is not None:
        return np.asarray(resflag, dtype=float) > 0.5, resflag_source

    vcl, _, _ = get_curve_data_depthwise(well, ["VCL", "VCLAY"])
    if vcl is not None:
        resflag = (
            np.isfinite(vcl)
            & np.isfinite(phi)
            & (vcl < DefaultParameters.VCL_CUTOFF_CARBONATE)  # strict clean-sample mask (0.30)
            & (phi > DefaultParameters.PHIE_CUTOFF_CLASTIC)
        )
        return resflag, "derived_vcl_phie"

    resflag = np.isfinite(phi) & (phi > DefaultParameters.PHIE_CUTOFF_CLASTIC)
    return resflag, "derived_phie"


def _resolve_nmr_swirr_details(
    well: "Well",
) -> Optional[tuple[Union[float, np.ndarray], str, Optional[float], Dict[str, Any]]]:
    """Resolve Swirr from NMR curves without creating a separate output curve."""
    data, source_curve, meta = get_curve_data_depthwise(well, NMR_SWIRR_CURVES)
    if data is not None:
        valid = _valid_swirr(data)
        if np.any(valid):
            return _filled_swirr_result(
                data,
                "nmr_swirr",
                source_curve,
                {
                    "method": "nmr_swirr_curve",
                    "input_curves": [source_curve] if source_curve else [],
                    "source_counts": meta.get("source_counts", {}),
                },
            )

    total, total_source, total_meta = get_curve_data_depthwise(
        well, NMR_TOTAL_POROSITY_CURVES
    )
    if total is None:
        return None

    bvi, bvi_source, bvi_meta = get_curve_data_depthwise(well, NMR_BVI_CURVES)
    ffi, ffi_source, ffi_meta = get_curve_data_depthwise(well, NMR_FFI_CURVES)

    method = None
    if bvi is not None:
        numerator = bvi
        method = "nmr_bvi_over_total_porosity"
    elif ffi is not None:
        numerator = total - ffi
        method = "nmr_total_minus_ffi_over_total_porosity"
    else:
        return None

    with np.errstate(divide="ignore", invalid="ignore"):
        swirr = np.where(
            np.isfinite(total) & (total > 0) & np.isfinite(numerator),
            numerator / total,
            np.nan,
        )
    swirr = np.where(swirr > 0.0, swirr, np.nan)
    valid = _valid_swirr(swirr)
    if not np.any(valid):
        return None

    input_curves = [name for name in (total_source, bvi_source, ffi_source) if name]
    return _filled_swirr_result(
        swirr,
        "nmr_derived",
        total_source,
        {
            "method": method,
            "input_curves": input_curves,
            "nmr_total_porosity_curve": total_source,
            "nmr_total_porosity_source_counts": total_meta.get("source_counts", {}),
            "nmr_bvi_curve": bvi_source,
            "nmr_bvi_source_counts": bvi_meta.get("source_counts", {}),
            "nmr_ffi_curve": ffi_source,
            "nmr_ffi_source_counts": ffi_meta.get("source_counts", {}),
        },
    )


def _resolve_swirr_details(
    well: "Well",
    phi: Optional[np.ndarray] = None,
) -> tuple[Union[float, np.ndarray], str, Optional[float], Dict[str, Any]]:
    """Resolve Swirr plus trace metadata."""
    if phi is None:
        phi, _, _ = get_curve_data_depthwise(well, ["PHIE", "PHIT"])
        if phi is None:
            raise ValueError("PHIE or PHIT with finite samples required to resolve Swirr")
    phi = np.asarray(phi, dtype=float)

    data, swirr_source_curve, swirr_meta = get_curve_data_depthwise(
        well, SWIRR_EXPLICIT_CURVES
    )
    if data is not None:
        valid = _valid_swirr(data)
        if np.any(valid):
            return _filled_swirr_result(
                data,
                "swirr",
                swirr_source_curve,
                {"source_counts": swirr_meta.get("source_counts", {})},
            )

    nmr_result = _resolve_nmr_swirr_details(well)
    if nmr_result is not None:
        return nmr_result

    sw, sw_source, _ = get_curve_data_depthwise(well, ["SW", "SWA", "SWT-LOG"])
    rdep, rdep_source, rdep_meta = get_curve_data_depthwise(well, ["RDEP", "RT"])
    if sw is None or rdep is None:
        return 0.20, "default_0.20", None, {
            "reason": "SW or RDEP/RT unavailable",
            "fallback_swirr": 0.20,
            "swirr_app": np.full_like(phi, 0.20, dtype=float),
            "swirr_app_method": "default_0.20",
        }

    resflag, resflag_source = _resolve_resflag(well, phi)
    if not reproducing_benchmark():
        # Buckles (1965): at irreducible saturation the bulk volume of water
        # PHIE x SW is about constant, so Swirr = BVWirr / PHIE at each depth,
        # with BVWirr the median BVW of the hydrocarbon-bearing reservoir.
        sw_arr, rdep_arr = np.asarray(sw, dtype=float), np.asarray(rdep, dtype=float)
        with np.errstate(invalid="ignore"):
            hc = (np.asarray(resflag, dtype=bool) & np.isfinite(sw_arr) & np.isfinite(rdep_arr)
                  & (rdep_arr > 5.0) & np.isfinite(phi) & (phi > 0.0))
        n_hc = int(np.count_nonzero(hc))
        if n_hc > 10:
            bvw_irr = float(np.median(phi[hc] * sw_arr[hc]))
            with np.errstate(invalid="ignore", divide="ignore"):
                # Rock without effective porosity holds only irreducible water:
                # Swirr = 1 there, as in the low-porosity rock beside it.
                phi_safe = np.where(np.isfinite(phi) & (phi <= 1e-4), 1e-4, phi)
                curve = np.clip(bvw_irr / phi_safe, 0.01, 1.0)
            return curve, "buckles_bvw_irr", bvw_irr, {
                "resflag_source": resflag_source,
                "sw_curve": sw_source,
                "rt_curve": rdep_source,
                "rt_source_counts": rdep_meta.get("source_counts", {}),
                "rt_cutoff": 5.0,
                "min_samples": 10,
                "hc_mask_samples": n_hc,
                "bvw_irr": bvw_irr,
                "swirr_app": curve,
                "swirr_app_method": "buckles_bvw_irr",
            }
    apparent, swirr, n_samples, source = swirr_app(
        sw,
        rdep,
        resflag,
    )
    return swirr, source, None, {
        "resflag_source": resflag_source,
        "sw_curve": sw_source,
        "rt_curve": rdep_source,
        "rt_source_counts": rdep_meta.get("source_counts", {}),
        "rt_cutoff": 5.0,
        "percentile": 5.0,
        "min_samples": 10,
        "hc_mask_samples": n_samples,
        "fallback_swirr": 0.20,
        "swirr_app": apparent,
        "swirr_app_method": source,
    }


def resolve_swirr(
    well: "Well",
    phi: Optional[np.ndarray] = None
) -> tuple[Union[float, np.ndarray], str, Optional[float]]:
    """
    Resolve irreducible water saturation for permeability equations.

    Priority:

    1. Explicit ``SWIRR`` / ``SWI`` curves
    2. NMR-derived Swirr from NMR curves when available
    3. Buckles: ``BVWirr / PHIE`` at each depth, with ``BVWirr`` the median
       ``PHIE x SW`` where the reservoir flag is true and ``RDEP > 5 ohm.m``
       (the benchmark profiles take ``P5(SW)`` over those samples)
    4. Scalar fallback ``0.20``
    """
    swirr, source, bvw_irr, _ = _resolve_swirr_details(well, phi=phi)
    return swirr, source, bvw_irr


def _normalize_key(value: Any) -> str:
    """Normalize a string key for matching."""
    return str(value or "").strip().lower()


#: Permeability methods accepted by :class:`PermeabilityModule`.
PERMEABILITY_METHODS = ("auto", "timur", "coates", "wyllie_rose", "lith_vcl")

#: Accepted alternative spellings and their canonical permeability method.
PERMEABILITY_METHOD_ALIASES = {
    "coates_denoo": "coates",
    "coates-denoo": "coates",
    "wyllie-rose": "wyllie_rose",
    "lithology_vcl": "lith_vcl",
    "lith-vcl": "lith_vcl",
    "lith_vcl_perm": "lith_vcl",
    "dunite": "lith_vcl",
    "dunite_basic": "lith_vcl",
}


def _normalize_perm_method(value: str) -> str:
    """Normalize permeability method aliases."""
    method = str(value or "").strip().lower()
    return PERMEABILITY_METHOD_ALIASES.get(method, method)


def _resolve_porosity_curve_name(well: "Well") -> str:
    """Resolve the porosity curve used for permeability work."""
    for curve_name in ("PHIE", "PHIT"):
        if get_curve(well, [curve_name]) is not None:
            return curve_name
    raise ValueError("PHIE or PHIT with finite samples required")


def _core_porosity_curve_name(well: "Well", preferred: Optional[str] = None) -> str:
    """The log porosity curve a core porosity correction is fitted to and applied on.

    ``preferred`` when the well has it with finite samples, else PHIE, else PHIT.
    """
    if preferred and get_curve(well, [preferred]) is not None:
        return preferred
    return _resolve_porosity_curve_name(well)


def _matching_porosity_curve(well: "Well", phi: np.ndarray, names: Sequence[str]) -> Optional[str]:
    """The well curve holding exactly the values ``phi``: of ``names`` first, then any other."""
    phi = np.asarray(phi, dtype=float)
    for name in dict.fromkeys([*names, *well.curves]):
        curve = well.get(name)
        if curve is None:
            continue
        values = np.asarray(curve.data, dtype=float)
        if values.shape == phi.shape and np.array_equal(values, phi, equal_nan=True):
            return curve.mnemonic
    return None


def _porosity_correction_rejection(correction: PorosityCorrection, min_r_squared: float) -> Optional[str]:
    """Why a core porosity correction fails the quality gate, or None when it passes.

    The correction is an ordinary least-squares line of core porosity on log
    porosity. Scatter in the log flattens such a line towards the mean core
    porosity (regression dilution; Frost and Thompson, 2000), and the flattened
    line hands its intercept to tight rock, so a fit is rejected when it rests
    on fewer than ``CORE_POROSITY_MIN_POINTS`` pairs, when its slope is not
    positive (core porosity cannot fall as log porosity rises) or when it
    explains less than ``min_r_squared`` of the core porosity variance.
    """
    if correction.n_points < CORE_POROSITY_MIN_POINTS:
        return "too_few_porosity_points"
    if not correction.A > 0.0:
        return "non_positive_porosity_slope"
    if not correction.r_squared >= min_r_squared:
        return "low_porosity_r_squared"
    return None


def _resolve_lithology_input(
    well: "Well",
    lithology: Optional[Union[str, np.ndarray]] = None,
    lithology_curve: Optional[str] = None,
) -> tuple[Optional[Union[str, np.ndarray]], str]:
    """Resolve the best available lithology input curve for permeability.

    ``lithology_curve`` names the lithology code curve read first; None reads
    the well's own (``LITHOLOGY_GEOLINK``, or another lithology-code curve as
    :func:`~petrophys.interpretation.lithology.matrix_inference.find_lithology_code_curve`
    finds it).
    """
    if lithology is not None:
        return lithology, "provided_lithology"

    if lithology_curve is None:
        from petrophys.interpretation.lithology.matrix_inference import find_lithology_code_curve

        lithology_curve = find_lithology_code_curve(well)
    lith_curve = get_curve(well, [lithology_curve]) if lithology_curve else None
    if lith_curve is not None:
        try:
            return np.asarray(lith_curve.data, dtype=float), lith_curve.mnemonic
        except (TypeError, ValueError):
            return np.asarray(lith_curve.data, dtype=object), lith_curve.mnemonic

    lith_class_curve = well.get("LITHO_CLASS")
    if lith_class_curve is not None:
        lith_class = np.asarray(lith_class_curve.data, dtype=object)
        if any(str(item).strip() for item in lith_class):
            return lith_class, lith_class_curve.mnemonic

    computed_lith_curve = get_curve(well, ["LITHO"])
    if computed_lith_curve is not None:
        lith_codes = np.asarray(computed_lith_curve.data, dtype=float)
        lith = np.full(lith_codes.shape, "sandstone", dtype=object)
        lith[np.isclose(lith_codes, 2)] = "limestone"
        lith[np.isclose(lith_codes, 3)] = "dolomite"
        lith[np.isclose(lith_codes, 5)] = "anhydrite"
        lith[np.isclose(lith_codes, 7)] = "coal"
        return lith, computed_lith_curve.mnemonic

    return None, "not_available"


def _resolve_lith_vcl_inputs(
    well: "Well",
    phi: np.ndarray,
    lithology: Optional[Union[str, np.ndarray]] = None,
    lithology_curve: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray, Optional[Union[str, np.ndarray]], Dict[str, Any]]:
    """Resolve PHIT, VCL, and lithology inputs for lith_vcl permeability."""
    phit, phit_source, _ = get_curve_data_depthwise(well, ["PHIT"])
    if phit is not None:
        phit = np.asarray(phit, dtype=float)
    else:
        phit = np.asarray(phi, dtype=float)
        phit_source = "PHIT_missing_using_permeability_porosity"

    vcl, vcl_source, _ = get_curve_data_depthwise(well, ["VCL", "VCLAY"])
    if vcl is None:
        raise ValueError("VCL or VCLAY with finite samples required for lith_vcl permeability")
    vcl = np.asarray(vcl, dtype=float)

    lith, lith_source = _resolve_lithology_input(
        well, lithology=lithology, lithology_curve=lithology_curve
    )
    if lith_source == "not_available":
        lith_source = "default_sandstone"

    labels = lith_vcl_parameter_labels(lith)
    unique_labels = sorted({str(label) for label in np.ravel(labels) if str(label)})
    metadata = {
        "phit_curve": phit_source,
        "vcl_curve": vcl_source,
        "lithology_curve": lith_source,
        "lithology_parameter_groups": unique_labels,
        "permvclscalar": 1.2,
        "equation": "10 ** min(4.5, slope * PHIT * (1 - VCL * 1.2) + intercept)",
    }
    return phit, vcl, lith, metadata


def _get_formation_tops(
    well: "Well",
    formation_tops: Optional[Any] = None,
) -> Optional[Any]:
    """Get formation tops from an explicit argument or well parameters."""
    if formation_tops is not None:
        return formation_tops
    return well.get_parameter("formation_tops")


def _serialize_core_model(model: CorePermModel) -> Dict[str, Any]:
    """Convert a core-derived permeability model to simple metadata."""
    record = {
        "source_well": model.source_well,
        "source_field": model.source_field,
        "source_formation": model.source_formation,
        "source_type": model.source_type,
        "input_curve": model.input_curve,
        "core_porosity_curve": model.core_porosity_curve,
        "core_permeability_curve": model.core_permeability_curve,
        "n_core_points": model.n_core_points,
        "porosity_correction": {
            "A": model.porosity_correction.A,
            "B": model.porosity_correction.B,
        },
        "perm_transform": (
            {
                "A": model.perm_transform.A,
                "B": model.perm_transform.B,
            }
            if model.perm_transform is not None
            else None
        ),
    }
    if not reproducing_benchmark() and model.vcl_max is not None:
        record["vcl_max"] = model.vcl_max
    return record


def _fit_core_perm_model(
    source_well: "Well",
    formation_tops: Optional[Any] = None,
    formation_name: Optional[str] = None,
    min_core_points: int = 3,
    rejected_models: Optional[List[Dict[str, Any]]] = None,
    porosity_curve: Optional[str] = None,
    min_porosity_r_squared: Optional[float] = None,
) -> Optional[CorePermModel]:
    """
    Fit a core-derived porosity correction, and a poro-perm transform when possible.

    If ``formation_name`` is provided, the fit is limited to that formation
    interval using the supplied ``formation_tops``. ``porosity_curve`` is the
    log porosity the correction is fitted to (default: PHIE, else PHIT). With
    ``min_porosity_r_squared`` a porosity correction that fails the quality
    gate of :func:`_porosity_correction_rejection` rejects the whole model.

    The porosity correction only needs core porosity, so it is fitted (and,
    if it passes the quality gate, returned) even when the well has no usable
    core permeability; the returned model then has ``perm_transform=None`` and
    predicts porosity only. Core permeability is required solely for the
    poro-perm transform that rides along with it.
    """
    porosity_curve = _core_porosity_curve_name(source_well, porosity_curve)
    top = None
    bottom = None

    if formation_name is not None:
        tops = _get_formation_tops(source_well, formation_tops)
        if tops is None:
            return None

        interval = tops.get_by_name(formation_name)
        if interval is None:
            return None

        top = interval.top_depth
        bottom = interval.bottom_depth

    def _reject(reason: str, **details: Any) -> None:
        if rejected_models is None:
            return
        rejected_models.append(
            {
                "source_well": source_well.name,
                "source_field": source_well.header.field,
                "source_formation": formation_name,
                "reason": reason,
                **details,
            }
        )

    try:
        core = core_data(source_well, top=top, bottom=bottom)
    except ValueError:
        _reject("no_core_curves")
        return None

    if core.porosity is None:
        _reject(
            "missing_core_porosity",
            core_porosity_curve=core.metadata.get("core_porosity_curve"),
            core_permeability_curve=core.metadata.get("core_permeability_curve"),
        )
        return None

    try:
        correction = fit_porosity_correction(
            source_well,
            core,
            log_curve=porosity_curve,
        )
    except ValueError as exc:
        _reject(
            "fit_failed",
            error=str(exc),
            core_porosity_curve=core.metadata.get("core_porosity_curve"),
            core_permeability_curve=core.metadata.get("core_permeability_curve"),
        )
        return None

    if min_porosity_r_squared is not None:
        reason = _porosity_correction_rejection(correction, min_porosity_r_squared)
        if reason is not None:
            _reject(
                reason,
                input_curve=porosity_curve,
                porosity_correction={"A": correction.A, "B": correction.B},
                r_squared=correction.r_squared,
                n_porosity_points=correction.n_points,
                min_r_squared=min_porosity_r_squared,
                min_porosity_points=CORE_POROSITY_MIN_POINTS,
                core_porosity_curve=core.metadata.get("core_porosity_curve"),
                core_permeability_curve=core.metadata.get("core_permeability_curve"),
            )
            return None

    transform: Optional[PoroPermTransform] = None
    if core.permeability is not None:
        try:
            transform = fit_log_poro_perm_transform_from_correction(
                source_well,
                core,
                correction,
                porosity_curve=porosity_curve,
            )
        except ValueError as exc:
            _reject(
                "perm_fit_failed",
                error=str(exc),
                core_porosity_curve=core.metadata.get("core_porosity_curve"),
                core_permeability_curve=core.metadata.get("core_permeability_curve"),
            )
        else:
            if transform.n_points < min_core_points:
                _reject(
                    "too_few_core_perm_points",
                    n_core_points=transform.n_points,
                    min_core_points=min_core_points,
                    core_porosity_curve=core.metadata.get("core_porosity_curve"),
                    core_permeability_curve=core.metadata.get("core_permeability_curve"),
                )
                transform = None

    if transform is None and correction.n_points < min_core_points:
        _reject(
            "too_few_core_points",
            n_core_points=correction.n_points,
            min_core_points=min_core_points,
            core_porosity_curve=core.metadata.get("core_porosity_curve"),
            core_permeability_curve=core.metadata.get("core_permeability_curve"),
        )
        return None

    return CorePermModel(
        porosity_correction=correction,
        perm_transform=transform,
        vcl_max=_plug_vcl_max(source_well, core) if transform is not None else None,
        source_well=source_well.name,
        source_field=source_well.header.field,
        source_formation=formation_name,
        source_type="same_well_core" if formation_name is None else "same_well_core_formation",
        input_curve=porosity_curve,
        core_porosity_curve=core.metadata.get("core_porosity_curve"),
        core_permeability_curve=core.metadata.get("core_permeability_curve"),
    )


def _porosity_fit_summary(model: CorePermModel) -> Dict[str, Any]:
    """The porosity correction of a core model with its fit statistics."""
    correction = model.porosity_correction
    return {
        "source_well": model.source_well,
        "source_formation": model.source_formation,
        "source_type": model.source_type,
        "input_curve": model.input_curve,
        "A": correction.A,
        "B": correction.B,
        "r_squared": correction.r_squared,
        "n_points": correction.n_points,
    }


def _model_rank(model: CorePermModel) -> tuple[float, float, float]:
    """Rank a core model by matched core coverage."""
    return (
        float(model.n_core_points),
        0.0,
        0.0,
    )


def _plug_vcl_max(well: "Well", core: Any) -> Optional[float]:
    """The 95th percentile of the log clay volume at the core plugs with porosity
    and permeability, or None without a VCL curve or such plugs."""
    vcl_curve = get_curve(well, ["VCL"])
    if vcl_curve is None or core.depth is None or core.porosity is None or core.permeability is None:
        return None
    plugs = np.isfinite(core.porosity) & np.isfinite(core.permeability)
    depth = np.asarray(well.depth, dtype=float)
    if not np.any(plugs) or depth.size == 0:
        return None
    index = np.clip(np.searchsorted(depth, np.asarray(core.depth, dtype=float)[plugs]), 0, depth.size - 1)
    values = np.asarray(vcl_curve.data, dtype=float)[index]
    values = values[np.isfinite(values)]
    return float(np.percentile(values, 95)) if values.size else None


def _vcl_for_perm(well: "Well", bound: bool = True) -> Optional[np.ndarray]:
    """The clay volume that bounds core-transform permeability, or None without
    VCL, with ``bound`` off, and under benchmark reproduction (whose packages
    had no such bound)."""
    if reproducing_benchmark() or not bound:
        return None
    curve = get_curve(well, ["VCL"])
    return None if curve is None else np.asarray(curve.data, dtype=float)


def _masked(values: Optional[Union[float, np.ndarray]], mask: np.ndarray) -> Optional[Union[float, np.ndarray]]:
    """``values`` at ``mask`` when it holds one value per sample, else as given."""
    if values is None or np.ndim(values) == 0:
        return values
    return np.asarray(values, dtype=float)[mask]


def _apply_core_model(
    phi_input: np.ndarray,
    mask: np.ndarray,
    model: CorePermModel,
    phi_corecal: np.ndarray,
    perm_core: np.ndarray,
    vcl: Optional[np.ndarray] = None,
    vcl_cap: Optional[Union[float, np.ndarray]] = None,
    declined: Optional[np.ndarray] = None,
):
    """Apply a fitted core model into masked portions of full-length arrays.

    ``declined``, when given, records the samples where a model with a
    poro-perm transform predicted no permeability (outside its plugs'
    porosity range or clay bound); another model does not fill them.
    """
    if not np.any(mask):
        return
    phi_corr, perm = model.predict(
        phi_input[mask], None if vcl is None else vcl[mask], _masked(vcl_cap, mask))
    phi_corecal[mask] = phi_corr
    perm_core[mask] = perm
    if declined is not None and model.perm_transform is not None:
        declined[mask] = ~np.isfinite(perm)


def _build_same_well_core_prediction(
    well: "Well",
    formation_tops: Optional[Any] = None,
    min_core_points: int = 3,
    include_global: bool = True,
    rejected_models: Optional[List[Dict[str, Any]]] = None,
    porosity_curve: Optional[str] = None,
    min_porosity_r_squared: Optional[float] = None,
    bound: bool = True,
    vcl_cap: Optional[Union[float, np.ndarray]] = None,
    declined: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, List[CorePermModel]]:
    """Build same-well core-calibrated porosity and permeability.

    ``bound``, ``vcl_cap`` and ``declined`` are those of
    :class:`PermeabilityModule` (``bound_core_rock``, ``core_vcl_max``) and
    :func:`_apply_core_model`.
    """
    porosity_curve = _core_porosity_curve_name(well, porosity_curve)
    phi_input = np.asarray(well.get(porosity_curve).data, dtype=float)
    vcl = _vcl_for_perm(well, bound)
    depth = np.asarray(well.depth, dtype=float)

    phi_corecal = np.full_like(phi_input, np.nan, dtype=float)
    perm_core = np.full_like(phi_input, np.nan, dtype=float)
    models: List[CorePermModel] = []

    tops = _get_formation_tops(well, formation_tops)
    if tops is not None:
        for interval in tops.intervals:
            model = _fit_core_perm_model(
                well,
                formation_tops=tops,
                formation_name=interval.name,
                min_core_points=min_core_points,
                rejected_models=rejected_models,
                porosity_curve=porosity_curve,
                min_porosity_r_squared=min_porosity_r_squared,
            )
            if model is None:
                continue

            mask = interval.contains(depth)
            _apply_core_model(phi_input, mask, model, phi_corecal, perm_core, vcl, vcl_cap, declined)
            models.append(model)

    unresolved = ~np.isfinite(perm_core)
    if bound and not reproducing_benchmark() and declined is not None:
        unresolved &= ~declined
    if include_global and np.any(unresolved):
        model = _fit_core_perm_model(
            well,
            formation_tops=None,
            formation_name=None,
            min_core_points=min_core_points,
            rejected_models=rejected_models,
            porosity_curve=porosity_curve,
            min_porosity_r_squared=min_porosity_r_squared,
        )
        if model is not None:
            _apply_core_model(phi_input, unresolved, model, phi_corecal, perm_core, vcl, vcl_cap)
            models.append(model)

    return phi_corecal, perm_core, models


def _build_peer_core_prediction(
    well: "Well",
    peer_wells: Optional[List["Well"]] = None,
    formation_tops: Optional[Any] = None,
    min_core_points: int = 3,
    rejected_models: Optional[List[Dict[str, Any]]] = None,
    porosity_curve: Optional[str] = None,
    min_porosity_r_squared: Optional[float] = None,
    bound: bool = True,
    vcl_cap: Optional[Union[float, np.ndarray]] = None,
    declined: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, List[CorePermModel]]:
    """
    Build permeability from peer wells in the same field and formation.

    This requires ``FormationTops`` on the target well and on candidate peer
    wells (stored on each well as ``well.set_parameter("formation_tops", tops)``).
    ``bound``, ``vcl_cap`` and ``declined`` are those of
    :func:`_build_same_well_core_prediction`.
    """
    phi_input = np.asarray(well.get(_core_porosity_curve_name(well, porosity_curve)).data, dtype=float)
    vcl = _vcl_for_perm(well, bound)
    depth = np.asarray(well.depth, dtype=float)
    phi_corecal = np.full_like(phi_input, np.nan, dtype=float)
    perm_core = np.full_like(phi_input, np.nan, dtype=float)
    models: List[CorePermModel] = []

    if not peer_wells:
        return phi_corecal, perm_core, models

    target_field = _normalize_key(well.header.field)
    target_tops = _get_formation_tops(well, formation_tops)
    if not target_field or target_tops is None:
        return phi_corecal, perm_core, models

    for interval in target_tops.intervals:
        best_model: Optional[CorePermModel] = None

        for peer_well in peer_wells:
            if peer_well is None or peer_well is well:
                continue

            if _normalize_key(peer_well.header.field) != target_field:
                continue

            peer_tops = _get_formation_tops(peer_well)
            if peer_tops is None or peer_tops.get_by_name(interval.name) is None:
                continue

            model = _fit_core_perm_model(
                peer_well,
                formation_tops=peer_tops,
                formation_name=interval.name,
                min_core_points=min_core_points,
                rejected_models=rejected_models,
                porosity_curve=porosity_curve,
                min_porosity_r_squared=min_porosity_r_squared,
            )
            if model is None:
                continue

            model.source_type = "peer_field_formation"
            if best_model is None or _model_rank(model) > _model_rank(best_model):
                best_model = model

        if best_model is None:
            continue

        mask = interval.contains(depth)
        _apply_core_model(phi_input, mask, best_model, phi_corecal, perm_core, vcl, vcl_cap, declined)
        models.append(best_model)

    return phi_corecal, perm_core, models


def _describe_auto_method(
    same_well_models: List[CorePermModel],
    peer_models: List[CorePermModel],
    used_empirical: bool,
    fallback_method: str,
) -> str:
    """Build a readable method label for the final permeability curve."""
    parts: List[str] = []
    if same_well_models:
        parts.append("same_well_core")
    if peer_models:
        parts.append("peer_field_formation_core")
    if used_empirical or not parts:
        parts.append(fallback_method)
    return "+".join(parts)


def _auto_empirical_methods(fallback_method: str) -> List[str]:
    """Return empirical methods in workflow priority order.

    The fallback method is tried first, then coates, timur and lith_vcl. The
    benchmark packages tried coates first whatever the fallback.
    """
    fallback = _normalize_perm_method(fallback_method)
    if reproducing_benchmark():
        methods: List[str] = ["coates"]
        if fallback not in {"", "coates", "timur", "lith_vcl"}:
            methods.append(fallback)
        methods.append("timur")
        methods.append("lith_vcl")
        return list(dict.fromkeys(methods))
    methods = [fallback] if fallback else []
    methods.extend(["coates", "timur", "lith_vcl"])
    return list(dict.fromkeys(methods))


class PermeabilityModule:
    """Permeability estimation module.

    Parameters
    ----------
    method : str, optional
        ``"auto"`` (core calibration where possible, empirical elsewhere),
        ``"timur"``, ``"coates"``, ``"wyllie_rose"`` or ``"lith_vcl"``.
    fallback_method : str, optional
        Empirical method where core cannot calibrate.
    min_core_points : int, optional
        Fewest matched core points of a poro-perm transform.
    use_peer_core : bool, optional
        Calibrate with core from same-field peer wells.
    porosity_curves : sequence of str, optional
        Porosity curve preference of the permeability equation, in order
        (default: the core-corrected PHIE_CC, then PHIE, then PHIT). A core
        porosity correction is fitted on log porosity: the same list without
        PHIE_CC.
    core_porosity_curve : str, optional
        Log porosity curve the core porosity correction is fitted to and
        applied on, when the well has it, e.g. ``"PHIT"``: helium porosity of
        cleaned, oven-dried plugs includes the pore space of the clay-bound
        water (API RP 40, 1998). Default: PHIE, else PHIT.
    min_porosity_r_squared : float, optional
        Quality gate for the core porosity correction. When set, a fit with a
        lower r^2, a slope that is not positive, or fewer than
        ``CORE_POROSITY_MIN_POINTS`` core-log pairs is rejected with its
        poro-perm transform and listed with the reason in
        ``metadata["core_rejected_models"]``, so no corrected porosity or
        permeability comes from it. Default None: every fit is used.
    lithology_curve : str, optional
        Lithology code curve that ``"lith_vcl"`` reads when ``calculate`` is
        given no lithology. Default: the well's lithology code curve,
        ``LITHOLOGY_GEOLINK`` or another lithology-code curve as
        :func:`petrophys.interpret` reads it.
    coefficients : mapping, optional
        Any of ``a`` (coefficient), ``b`` (porosity exponent) and ``c`` (Swirr
        exponent) of the Timur, Coates-Denoo or Wyllie-Rose equation, over
        the equation's own; ``lith_vcl`` takes none.
    """

    def __init__(
        self,
        method: str = "auto",
        fallback_method: str = "coates",
        min_core_points: int = 3,
        use_peer_core: bool = False,
        porosity_curves: Optional[Sequence[str]] = None,
        core_porosity_curve: Optional[str] = None,
        min_porosity_r_squared: Optional[float] = None,
        lithology_curve: Optional[str] = None,
        coefficients: Optional[Dict[str, float]] = None,
        bound_core_rock: bool = True,
        core_vcl_max: Optional[Union[float, np.ndarray]] = None,
        coates_coefficient: Optional[float] = None,
    ):
        self.method = _normalize_perm_method(method)
        #: Keep the core permeability to rock like its plugs: a sample a
        #: formation's transform leaves without permeability is not filled by
        #: another model, and no core permeability is predicted above the
        #: plugs' clay volume. The core model itself is applied over the
        #: whole well.
        self.bound_core_rock = bool(bound_core_rock)
        #: Clay volume (v/v; one value or one per sample) above which no core
        #: permeability is predicted, e.g. the net-rock clay cutoff.
        self.core_vcl_max = core_vcl_max
        self.fallback_method = _normalize_perm_method(fallback_method)
        self.min_core_points = int(min_core_points)
        self.use_peer_core = bool(use_peer_core)
        #: Porosity curve preference of the equation, in order (None: PHIE_CC, PHIE, PHIT).
        self._porosity_curves = list(porosity_curves) if porosity_curves else None
        #: Log porosity the core porosity correction is fitted to (None: PHIE, else PHIT).
        self.core_porosity_curve = core_porosity_curve
        #: Minimum r^2 of a core porosity correction (None: no quality gate).
        self.min_porosity_r_squared = min_porosity_r_squared
        #: Lithology code curve read by lith_vcl (None: the well's own).
        self.lithology_curve = lithology_curve
        #: ``a``, ``b`` and ``c`` of the empirical equation, over its own.
        self.coefficients = dict(coefficients or {})
        #: Coates-Denoo ``a`` in place of 10000 (e.g.
        #: ``CARBONATE_COATES_COEFFICIENT``); an ``a`` of ``coefficients`` wins.
        self.coates_coefficient = None if coates_coefficient is None else float(coates_coefficient)

    def _coates_coefficients(self) -> Dict[str, float]:
        """``a``, ``b`` and ``c`` given to the Coates-Denoo equation."""
        if self.coates_coefficient is None:
            return dict(self.coefficients)
        return {"a": self.coates_coefficient, **self.coefficients}

    @property
    def porosity_curves(self) -> List[str]:
        """Porosity curve preference of the permeability equation, in order.

        The effective porosity of the run: the core-corrected PHIE_CC, then
        PHIE, then PHIT. Benchmark context profiles read PHIE then PHIT.
        """
        if self._porosity_curves is not None:
            return list(self._porosity_curves)
        if reproducing_benchmark():
            return ["PHIE", "PHIT"]
        return ["PHIE_CC", "PHIE", "PHIT"]

    @porosity_curves.setter
    def porosity_curves(self, names: Optional[Sequence[str]]) -> None:
        self._porosity_curves = list(names) if names else None

    def _log_porosity_curves(self) -> List[str]:
        """Log porosity a core correction is fitted on: the preference without PHIE_CC."""
        return [name for name in self.porosity_curves if name.upper() != "PHIE_CC"] or ["PHIE", "PHIT"]

    def _core_options(self, porosity_curve: Optional[str] = None) -> Dict[str, Any]:
        """Core-model fitting options shared by every core calibration route.

        ``porosity_curve`` replaces ``core_porosity_curve`` when given.
        """
        return {
            "min_core_points": self.min_core_points,
            "porosity_curve": porosity_curve if porosity_curve is not None else self.core_porosity_curve,
            "min_porosity_r_squared": self.min_porosity_r_squared,
        }

    @property
    def _bounded(self) -> bool:
        """Whether core predictions are kept to the rock of the plugs."""
        return self.bound_core_rock and not reproducing_benchmark()

    def _bound_options(self) -> Dict[str, Any]:
        """Clay bound of the core permeability, for the core prediction builders."""
        return {"bound": self.bound_core_rock, "vcl_cap": self.core_vcl_max if self._bounded else None}

    def _core_porosity_for(self, well: "Well", phi: np.ndarray, phi_given: bool) -> Optional[str]:
        """Log porosity curve the core model is fitted to and applied on.

        ``core_porosity_curve``; when that is None and the caller passed
        ``phi``, the well curve holding those values, so that the model is
        fitted on the porosity it is applied to.
        """
        if self.core_porosity_curve is not None or not phi_given:
            return self.core_porosity_curve
        return _matching_porosity_curve(well, phi, self._log_porosity_curves())

    def _core_input_porosity(
        self, well: "Well", phi: np.ndarray, porosity_curve: Optional[str] = None
    ) -> np.ndarray:
        """Porosity the same-well global core model is applied on.

        ``phi`` unless ``porosity_curve`` (default ``core_porosity_curve``) is
        set; then the curve the model was fitted to.
        """
        porosity_curve = porosity_curve if porosity_curve is not None else self.core_porosity_curve
        if porosity_curve is None:
            return phi
        curve = well.get(_core_porosity_curve_name(well, porosity_curve))
        return np.asarray(curve.data, dtype=float)

    def _calculate_empirical(
        self,
        well: "Well",
        phi: np.ndarray,
        swi: Optional[Union[float, np.ndarray]] = None,
        method: Optional[str] = None,
        lithology: Optional[Union[str, np.ndarray]] = None,
    ) -> PermeabilityResult:
        """Calculate permeability using an empirical equation."""
        empirical_method = _normalize_perm_method(method or self.method)

        swi_source = "user" if swi is not None else "not_required"
        bvw_irr = None
        swi_metadata: Dict[str, Any] = {"source": "user"} if swi is not None else {"source": "not_required"}

        if empirical_method == "timur":
            if swi is None:
                swi, swi_source, bvw_irr, swi_metadata = _resolve_swirr_details(well, phi=phi)
            perm = timur(phi, swi, **self.coefficients)
        elif empirical_method == "coates":
            if swi is None:
                swi, swi_source, bvw_irr, swi_metadata = _resolve_swirr_details(well, phi=phi)
            perm = coates_denoo(phi, swi, **self._coates_coefficients())
        elif empirical_method == "wyllie_rose":
            if swi is None:
                swi, swi_source, bvw_irr, swi_metadata = _resolve_swirr_details(well, phi=phi)
            perm = wyllie_rose(phi, swi, p=self.coefficients.get("a"), q=self.coefficients.get("b"),
                               r=self.coefficients.get("c"))
        elif empirical_method == "lith_vcl":
            phit, vcl, lith, lith_metadata = _resolve_lith_vcl_inputs(
                well, phi, lithology=lithology, lithology_curve=self.lithology_curve
            )
            perm = lith_vcl_permeability(phit, vcl, lith)
            swi_metadata = {"source": "not_required", "reason": "lith_vcl permeability does not use Swirr"}
        else:
            raise ValueError(f"Unknown permeability method: {empirical_method}")

        perm = _cap_permeability(perm)
        if not reproducing_benchmark() and empirical_method in ("timur", "coates", "wyllie_rose"):
            # No effective porosity, no flow: 0 mD, not the equation's value at
            # the 0.001 porosity it is evaluated on.
            phi_values = np.asarray(phi, dtype=float)
            with np.errstate(invalid="ignore"):
                perm = np.where(np.isfinite(phi_values) & (phi_values <= 1e-4), 0.0, perm)
        finite_count = int(np.count_nonzero(np.isfinite(perm)))
        if finite_count == 0:
            raise ValueError(f"{empirical_method} permeability produced no finite samples")

        _, phi_source, _ = get_curve_data_depthwise(well, self.porosity_curves)
        input_curves = [phi_source or "PHIE"]
        method_metadata: Dict[str, Any] = {}
        if empirical_method == "lith_vcl":
            method_metadata = lith_metadata
            input_curves = [
                lith_metadata["phit_curve"],
                lith_metadata["vcl_curve"],
                lith_metadata["lithology_curve"],
            ]
        elif empirical_method == "coates":
            coates_a = 10000.0 if self.coates_coefficient is None else self.coates_coefficient
            method_metadata = {
                "equation": f"{coates_a:g} * PHIE^4 * ((1 - SWIRR) / SWIRR)^2",
                "coefficient": coates_a,
                "porosity_exponent": 4.0,
            }
            if self.coates_coefficient is not None:
                method_metadata["carbonate_coefficient"] = True
        elif swi_source != "user":
            input_curves.extend(
                swi_metadata.get("input_curves")
                or [swi_metadata.get("source_curve") or "SWIRR/SW"]
            )
        if empirical_method == "wyllie_rose":
            # Morris and Biggs (1967) medium-gravity oil: sqrt(k) = 250 phi^3 / Swirr.
            p, q, r = WYLLIE_ROSE_PRESETS["morris_biggs_oil"]
            method_metadata = {
                "equation": f"{p:g} * PHIE^{q:g} / SWIRR^{r:g}",
                "preset": "morris_biggs_oil",
                "coefficient": p,
                "porosity_exponent": q,
                "swirr_exponent": r,
            }

        if self.coefficients and empirical_method in {"timur", "coates", "wyllie_rose"}:
            coates_a = 10000.0 if self.coates_coefficient is None else self.coates_coefficient
            defaults = {"timur": (0.136, 4.4, 2.0), "coates": (coates_a, 4.0, 2.0),
                        "wyllie_rose": WYLLIE_ROSE_PRESETS["morris_biggs_oil"]}[empirical_method]
            a, b, c = (float(self.coefficients.get(key, value)) for key, value in zip("abc", defaults))
            method_metadata = {
                "equation": {
                    "timur": f"{a:g} * (100 * PHIE)^{b:g} / (100 * SWIRR)^{c:g}",
                    "coates": f"{a:g} * PHIE^{b:g} * ((1 - SWIRR) / SWIRR)^{c:g}",
                    "wyllie_rose": f"{a:g} * PHIE^{b:g} / SWIRR^{c:g}",
                }[empirical_method],
                "coefficient": a,
                "porosity_exponent": b,
                "swirr_exponent": c,
                "coefficients_set": dict(self.coefficients),
            }

        if empirical_method == "coates" and swi_source != "user":
            input_curves.extend(
                swi_metadata.get("input_curves")
                or [swi_metadata.get("source_curve") or "SWIRR/SW"]
            )

        return PermeabilityResult(
            perm=perm,
            method=empirical_method,
            swi_used=swi,
            swi_source=swi_source,
            bvw_irr=bvw_irr,
            swi_metadata=swi_metadata,
            metadata={
                "strategy": empirical_method,
                "empirical_perm": perm,
                "empirical_method": empirical_method,
                "empirical_attempted_methods": [empirical_method],
                "empirical_finite_count": finite_count,
                "input_curves": input_curves,
                "method_metadata": method_metadata,
                "swi_metadata": swi_metadata,
                "perm_max_clip_md": PERMEABILITY_MAX_MD,
            },
        )

    def calculate_core_correction(
        self,
        well: "Well",
        phi: Optional[np.ndarray] = None,
        peer_wells: Optional[List["Well"]] = None,
        formation_tops: Optional[Any] = None,
    ) -> PermeabilityResult:
        """Calculate same-well/peer core-corrected PHIE_CC and PERM_CC only."""
        phi_given = phi is not None
        if phi is None:
            phi, porosity_curve, _ = get_curve_data_depthwise(well, self._log_porosity_curves())
            if phi is None:
                raise ValueError("PHIE or PHIT with finite samples required")
            phi = np.asarray(phi, dtype=float)
        else:
            porosity_curve = _resolve_porosity_curve_name(well) if get_curve(well, self.porosity_curves) is not None else "PHIE"
            phi = np.asarray(phi, dtype=float)

        phi_corecal = np.full_like(phi, np.nan, dtype=float)
        perm_core = np.full_like(phi, np.nan, dtype=float)
        core_rejected_models: List[Dict[str, Any]] = []
        core_curve = self._core_porosity_for(well, phi, phi_given)
        declined = np.zeros(phi.shape, dtype=bool) if self._bounded else None

        same_well_phi, same_well_perm, same_well_models = _build_same_well_core_prediction(
            well,
            formation_tops=formation_tops,
            include_global=False,
            rejected_models=core_rejected_models,
            declined=declined,
            **self._core_options(core_curve),
            **self._bound_options(),
        )
        # Porosity and permeability resolve independently: a model with no
        # usable core permeability still supplies PHIE_CC, so a later stage
        # (peer wells, same-well global fit) is only asked to fill whichever
        # of the two is still missing, never to redo one already resolved.
        phi_mask = np.isfinite(same_well_phi)
        if np.any(phi_mask):
            phi_corecal[phi_mask] = same_well_phi[phi_mask]
        perm_mask = np.isfinite(same_well_perm)
        if np.any(perm_mask):
            perm_core[perm_mask] = same_well_perm[perm_mask]

        phi_unresolved = ~np.isfinite(phi_corecal)
        perm_unresolved = ~np.isfinite(perm_core)
        peer_models: List[CorePermModel] = []
        if np.any(phi_unresolved | perm_unresolved) and peer_wells and self.use_peer_core:
            peer_phi, peer_perm, peer_models = _build_peer_core_prediction(
                well,
                peer_wells=peer_wells,
                formation_tops=formation_tops,
                rejected_models=core_rejected_models,
                declined=declined,
                **self._core_options(core_curve),
                **self._bound_options(),
            )
            peer_phi_mask = phi_unresolved & np.isfinite(peer_phi)
            if np.any(peer_phi_mask):
                phi_corecal[peer_phi_mask] = peer_phi[peer_phi_mask]
            peer_perm_mask = perm_unresolved & np.isfinite(peer_perm)
            if np.any(peer_perm_mask):
                perm_core[peer_perm_mask] = peer_perm[peer_perm_mask]
            phi_unresolved = ~np.isfinite(phi_corecal)
            perm_unresolved = ~np.isfinite(perm_core)

        if declined is not None:
            perm_unresolved &= ~declined
        need_mask = phi_unresolved | perm_unresolved
        if np.any(need_mask):
            same_well_global = _fit_core_perm_model(
                well,
                formation_tops=None,
                formation_name=None,
                rejected_models=core_rejected_models,
                **self._core_options(core_curve),
            )
            if same_well_global is not None:
                core_phi = self._core_input_porosity(well, phi, core_curve)
                vcl = _vcl_for_perm(well, self.bound_core_rock)
                phi_global, perm_global = same_well_global.predict(
                    core_phi[need_mask], None if vcl is None else vcl[need_mask],
                    _masked(self._bound_options()["vcl_cap"], need_mask))
                global_phi = np.full_like(phi_corecal, np.nan)
                global_perm = np.full_like(perm_core, np.nan)
                global_phi[need_mask] = phi_global
                global_perm[need_mask] = perm_global
                global_phi_mask = phi_unresolved & np.isfinite(global_phi)
                if np.any(global_phi_mask):
                    phi_corecal[global_phi_mask] = global_phi[global_phi_mask]
                global_perm_mask = perm_unresolved & np.isfinite(global_perm)
                if np.any(global_perm_mask):
                    perm_core[global_perm_mask] = global_perm[global_perm_mask]
                same_well_models.append(same_well_global)

        perm_core = _cap_permeability(perm_core)
        core_models = same_well_models + peer_models
        metadata = {
            "strategy": _describe_auto_method(
                same_well_models=same_well_models,
                peer_models=peer_models,
                used_empirical=False,
                fallback_method=self.fallback_method,
            ),
            "porosity_curve": porosity_curve,
            "core_models": [_serialize_core_model(model) for model in core_models],
            "core_porosity_fits": [_porosity_fit_summary(model) for model in core_models],
            "core_sections_count": int(np.count_nonzero(np.isfinite(perm_core))),
            "phi_corecal": phi_corecal if np.any(np.isfinite(phi_corecal)) else None,
            "perm_core": perm_core if np.any(np.isfinite(perm_core)) else None,
            "peer_wells_considered": int(len(peer_wells or [])),
            "peer_core_enabled": bool(self.use_peer_core),
            "same_well_core_models": int(len(same_well_models)),
            "peer_core_models": int(len(peer_models)),
            "core_min_points": int(self.min_core_points),
            "core_rejected_models": core_rejected_models,
            "perm_max_clip_md": PERMEABILITY_MAX_MD,
        }
        return PermeabilityResult(
            perm=perm_core,
            method=metadata["strategy"],
            swi_source="not_used",
            metadata=metadata,
        )

    def calculate(
        self,
        well: "Well",
        swi: Optional[Union[float, np.ndarray]] = None,
        phi: Optional[np.ndarray] = None,
        lithology: Optional[Union[str, np.ndarray]] = None,
        peer_wells: Optional[List["Well"]] = None,
        formation_tops: Optional[Any] = None,
    ) -> PermeabilityResult:
        """Calculate permeability.

        The equation reads :attr:`porosity_curves` (PHIE_CC first); a core
        model is fitted on, and applied to, log porosity.
        """
        phi_given = phi is not None
        if phi is None:
            phi, porosity_curve, _ = get_curve_data_depthwise(well, self.porosity_curves)
            if phi is None:
                raise ValueError("PHIE or PHIT with finite samples required")
            phi = np.asarray(phi, dtype=float)
            log_phi, _, _ = get_curve_data_depthwise(well, self._log_porosity_curves())
            log_phi = phi if log_phi is None else np.asarray(log_phi, dtype=float)
        else:
            porosity_curve = _resolve_porosity_curve_name(well) if get_curve(well, self.porosity_curves) is not None else "PHIE"
            phi = np.asarray(phi, dtype=float)
            log_phi = phi

        if self.method in {"timur", "coates", "wyllie_rose", "lith_vcl"}:
            return self._calculate_empirical(well, phi, swi=swi, method=self.method, lithology=lithology)

        if self.method != "auto":
            raise ValueError(f"Unknown permeability method: {self.method}")

        perm = np.full_like(phi, np.nan, dtype=float)
        phi_corecal = np.full_like(phi, np.nan, dtype=float)
        perm_core = np.full_like(phi, np.nan, dtype=float)
        empirical_result: Optional[PermeabilityResult] = None
        empirical_error: Optional[str] = None
        core_rejected_models: List[Dict[str, Any]] = []

        empirical_methods = _auto_empirical_methods(self.fallback_method)
        core_curve = self._core_porosity_for(well, log_phi, phi_given)
        declined = np.zeros(phi.shape, dtype=bool) if self._bounded else None

        empirical_errors: List[str] = []
        empirical_attempted_methods: List[str] = []
        for empirical_method in empirical_methods:
            empirical_attempted_methods.append(empirical_method)
            try:
                empirical_result = self._calculate_empirical(
                    well,
                    phi,
                    swi=swi,
                    method=empirical_method,
                    lithology=lithology,
                )
                break
            except ValueError as exc:
                empirical_errors.append(f"{empirical_method}: {exc}")
        if empirical_errors:
            empirical_error = " | ".join(empirical_errors)

        same_well_phi, same_well_perm, same_well_models = _build_same_well_core_prediction(
            well,
            formation_tops=formation_tops,
            include_global=False,
            rejected_models=core_rejected_models,
            declined=declined,
            **self._core_options(core_curve),
            **self._bound_options(),
        )
        same_mask = np.isfinite(same_well_perm)
        same_phi_mask = np.isfinite(same_well_phi)
        phi_corecal[same_phi_mask] = same_well_phi[same_phi_mask]
        if np.any(same_mask):
            perm[same_mask] = same_well_perm[same_mask]
            perm_core[same_mask] = same_well_perm[same_mask]

        unresolved = ~np.isfinite(perm)
        peer_phi = np.full_like(phi, np.nan, dtype=float)
        peer_perm = np.full_like(phi, np.nan, dtype=float)
        peer_models: List[CorePermModel] = []
        if np.any(unresolved | ~np.isfinite(phi_corecal)) and peer_wells and self.use_peer_core:
            peer_phi, peer_perm, peer_models = _build_peer_core_prediction(
                well,
                peer_wells=peer_wells,
                formation_tops=formation_tops,
                rejected_models=core_rejected_models,
                declined=declined,
                **self._core_options(core_curve),
                **self._bound_options(),
            )
            peer_mask = unresolved & np.isfinite(peer_perm)
            peer_phi_mask = ~np.isfinite(phi_corecal) & np.isfinite(peer_phi)
            phi_corecal[peer_phi_mask] = peer_phi[peer_phi_mask]
            if np.any(peer_mask):
                perm[peer_mask] = peer_perm[peer_mask]
                perm_core[peer_mask] = peer_perm[peer_mask]
                unresolved = ~np.isfinite(perm)

        core_unresolved = unresolved if declined is None else unresolved & ~declined
        needed = core_unresolved | ~np.isfinite(phi_corecal)
        if np.any(needed):
            same_well_global = _fit_core_perm_model(
                well,
                formation_tops=None,
                formation_name=None,
                rejected_models=core_rejected_models,
                **self._core_options(core_curve),
            )
            if same_well_global is not None:
                core_phi = self._core_input_porosity(well, log_phi, core_curve)
                vcl = _vcl_for_perm(well, self.bound_core_rock)
                phi_global, perm_global = same_well_global.predict(
                    core_phi[needed], None if vcl is None else vcl[needed],
                    _masked(self._bound_options()["vcl_cap"], needed))
                global_phi = np.full_like(phi_corecal, np.nan)
                global_perm = np.full_like(perm_core, np.nan)
                global_phi[needed] = phi_global
                global_perm[needed] = perm_global
                phi_mask = ~np.isfinite(phi_corecal) & np.isfinite(global_phi)
                phi_corecal[phi_mask] = global_phi[phi_mask]
                perm_mask = core_unresolved & np.isfinite(global_perm)
                perm_core[perm_mask] = global_perm[perm_mask]
                perm[perm_mask] = global_perm[perm_mask]
                same_well_models.append(same_well_global)
                unresolved = ~np.isfinite(perm)

        if np.any(unresolved):
            if empirical_result is None:
                raise ValueError(empirical_error or "SW or measured Swirr data required for permeability")
            perm[unresolved] = empirical_result.perm[unresolved]

        perm = _cap_permeability(perm)
        perm_core = _cap_permeability(perm_core)
        core_models = same_well_models + peer_models
        metadata = {
            "strategy": _describe_auto_method(
                same_well_models=same_well_models,
                peer_models=peer_models,
                used_empirical=empirical_result is not None,
                fallback_method=empirical_result.method if empirical_result is not None else self.fallback_method,
            ),
            "porosity_curve": porosity_curve,
            "core_models": [_serialize_core_model(model) for model in core_models],
            "core_porosity_fits": [_porosity_fit_summary(model) for model in core_models],
            "core_sections_count": int(np.count_nonzero(np.isfinite(perm_core))),
            "phi_corecal": phi_corecal if np.any(np.isfinite(phi_corecal)) else None,
            "perm_core": perm_core if np.any(np.isfinite(perm_core)) else None,
            "peer_wells_considered": int(len(peer_wells or [])),
            "peer_core_enabled": bool(self.use_peer_core),
            "same_well_core_models": int(len(same_well_models)),
            "peer_core_models": int(len(peer_models)),
            "core_min_points": int(self.min_core_points),
            "core_rejected_models": core_rejected_models,
            "empirical_fallback": empirical_result.method if empirical_result is not None else None,
            "empirical_perm": empirical_result.perm if empirical_result is not None else None,
            "empirical_method": empirical_result.method if empirical_result is not None else self.fallback_method,
            "empirical_error": empirical_error,
            "empirical_attempted_methods": empirical_attempted_methods,
            "swi_metadata": empirical_result.swi_metadata if empirical_result is not None else {},
            "input_curves": empirical_result.metadata.get("input_curves", []) if empirical_result is not None else [],
            "method_metadata": empirical_result.metadata.get("method_metadata", {}) if empirical_result is not None else {},
            "perm_max_clip_md": PERMEABILITY_MAX_MD,
        }

        swi_used = empirical_result.swi_used if empirical_result is not None else None
        swi_source = empirical_result.swi_source if empirical_result is not None else "not_used"
        bvw_irr = empirical_result.bvw_irr if empirical_result is not None else None
        swi_metadata = empirical_result.swi_metadata if empirical_result is not None else {}

        return PermeabilityResult(
            perm=perm,
            method=metadata["strategy"],
            swi_used=swi_used,
            swi_source=swi_source,
            bvw_irr=bvw_irr,
            swi_metadata=swi_metadata,
            metadata=metadata,
        )


def calculate_permeability(
    well: "Well",
    method: str = "auto",
    **kwargs
) -> np.ndarray:
    """Calculate permeability."""
    fallback_method = kwargs.pop("fallback_method", "coates")
    min_core_points = kwargs.pop("min_core_points", 3)
    use_peer_core = kwargs.pop("use_peer_core", False)
    module = PermeabilityModule(
        method=method,
        fallback_method=fallback_method,
        min_core_points=min_core_points,
        use_peer_core=use_peer_core,
    )
    result = module.calculate(well, **kwargs)
    return result.perm
