"""
Curve alias definitions for standardization.

This module provides mapping of common curve name variations
to standard mnemonics used throughout the library.
"""

from typing import Dict, List, Optional

from petrophys._internal.analysis_helpers import base_curve_mnemonic
from petrophys._internal.benchmark import reproducing_benchmark, reproducing_context_package

# Standard mnemonic to aliases mapping
ALIAS_MAP: Dict[str, List[str]] = {
    # Core plug measurements, with values at the plug depths only. They are
    # distinct from the calculated curves: an alias here says core (CORE_POR,
    # CPOR, CKH) or names a laboratory measurement (KAIR, KLINK, grain
    # density). POROSITY, PERM, KH or PHI on a log file are log-derived
    # curves and are no aliases; a curve-name mapping places such a curve.
    "SWC": ["SW_CORE", "CORE_SW", "CSW", "CSW-AMB", "CSW_AMB"],
    "SOC": ["SO_CORE", "CORE_SO", "CSO", "CSO-AMB", "CSO_AMB"],
    "SGC": ["SG_CORE", "CORE_SG", "CSG"],
    # Core porosity (PHIC).
    "PHIC": [
        "PHIC", "CPOR", "CORE_POR", "CORE_PHI", "CORE_POROSITY", "POR_CORE", "PHI_CORE",
        "COREPOR", "COREPHI", "CPORE", "CPOR-AMB", "CPOR_AMB",
    ],
    # Horizontal core permeability (KH_CORE): the Klinkenberg-corrected
    # (liquid-equivalent) names rank above the air permeability ones.
    "KH_CORE": [
        "KH_CORE", "CPERM", "K_CORE", "PERM_CORE", "CORE_PERM", "CORE_K", "CORE_PERMEABILITY",
        "KCORE", "COREPERM", "CKH", "CKHL", "CPERM-AMB-KL", "CPERM_AMB_KL", "KLINK",
        "CKHG", "KAIR", "CPERM-AMB-AIR", "CPERM_AMB_AIR", "CPERM-AB-AIR",
    ],
    # Vertical core permeability (KV_CORE), never read as the horizontal one.
    "KV_CORE": ["KV_CORE", "KVCORE", "CORE_KV", "CKV", "CKVL", "CKVG"],
    # Core grain density (GDEN).
    "GDEN": ["GDEN", "CGD", "GRAIN_DENSITY", "GRAIN_DEN", "CORE_GDEN"],
    # Deep Resistivity (RDEP): the 90 in array curve is the deepest reading,
    # so it ranks above the 60 in curve.
    "RDEP": [
        "RT",
        "ILD",
        "RILD",
        "LLD",
        "AT90",
        "AT60",
        # RT_HRLT is the true resistivity of the HRLA inversion.
        "RT_HRLT",
        "HRLT",
        "RESD",
        "RD",
        "RDEEP",
        "AO60",
        "AO90",
        "RLA5",
        "ILS",
        "M2RX",
        "RESDEP",
        "RVDR",
        # AIT-H/M 90 in and 60 in curves (1, 2 and 4 ft resolution) and the
        # HRLA/HALS deep laterologs.
        "AHT90",
        "AHO90",
        "AHF90",
        "AHT60",
        "AHO60",
        "HLLD",
        "HDRS",
        "IDPH",
    ],
    # Medium Resistivity (RMED)
    # NOTE: AT10 (10in array induction) and RLLS (laterolog shallow) belong to RSHA,
    # not here: each alias maps to one standard curve. AT30 (30in) is the medium curve.
    # RESS and SFLU are RSHA aliases: the rest of the library (analysis, workflow
    # gating, log viewer) treats RESS as shallow/flushed-zone, and SFL-family
    # curves are the shallow member of the classic DIL-SFL suite.
    "RMED": [
        "ILM",
        "RILM",
        "AT30",
        "RM",
        "RMED",
        "RLA3",
        "RESMED",
        "AHT30",
        "AHO30",
        "IMPH",
    ],
    # Shallow Resistivity (RSHA)
    # AT30 is not here: it is the medium array-induction spacing (RMED).
    "RSHA": [
        "LLS",
        "RLLS",
        "AT10",
        "AT20",
        "SFL",
        "SFLU",
        "RSFL",
        "RESS",
        "RLA1",
        "RS",
        "RSHAL",
        "RSHALLOW",
        "RVSR",
        "LL3",
        "RLL3",
        "AHT10",
        "AHO10",
        "AHT20",
        "AHO20",
        "HLLS",
    ],
    # Flushed zone Resistivity (RXO)
    "RXO": [
        "MSFL",
        "MCFL",
        "MLL",
        "RXOZ",
        "RXO_HRLT",
        "RXO",
        "RMLL",
        "PL",
        "RESMIC",
        "RMIC",
        "RXO8",
        "RXO82",
        "RXOI",
        "RXR",
    ],
    # Bulk Density (RHOB)
    "RHOB": [
        "RHOB",
        "ZDEN",
        "RHOZ",
        "DEN",
        "DENSITY",
        "DENS",
        "RHOBN",
        "RHOM",
        "DENB",
        "BULK_DEN",
        "RHO8",
        "RHOI",
    ],
    # Density Correction (DRHO)
    "DRHO": ["DRHO", "DCOR", "HDRA", "DENC", "RHOC", "CORR", "DRH"],
    # Neutron Porosity (NPHI)
    "NPHI": [
        "NPHI",
        "TNPH",
        "CNL",
        "CNLS",
        "NPLS",
        "NEUT",
        "NPOR",
        "CNCF",
        "NPRL",
        "NEU",
        "APLC",
        "PHIS_NEU",
        "NPHI_LS",
        "CNC",
        # Sandstone-referenced neutron: see NEUTRON_MATRIX_REFERENCE.
        "NPSS",
        "CNSS",
        "NPHI_SS",
    ],
    # Compressional Sonic (DTC)
    "DTC": [
        "DT",
        "DTC",
        "AC",
        "SONIC",
        "DTCO",
        "DT4P",
        "DT24",
        "DTLN",
        "DTL",
        "SLOWNESS",
        "BHC",
    ],
    # Shear Sonic (DTS). Do not alias DTE: several LAS exports use DTE for
    # non-slowness telemetry, and those values can be orders of magnitude too large.
    "DTS": ["DTS", "DTSM", "DT4S", "DTRS", "SHEAR"],
    # Photoelectric Factor (PEF)
    "PEF": ["PE", "PEF", "PEFZ", "PEFL", "PEF8", "PHOTO"],
    # Caliper (CALI)
    "CALI": [
        "CALI", "HCAL", "CAL", "CALIPER", "C1", "C2", "HD1_PPC1", "HD2_PPC1",
        "CALD", "DCAL", "MCAL", "CALX", "CALA", "LCAL",
        "CAL1", "CAL2", "CAL3", "CAL4", "CAL5", "CAL6", "CAL7", "CAL8",
    ],
    # Gamma Ray (GR)
    "GR": [
        "GR",
        "SGR",
        "CGR",
        "GAMMA",
        "GAPI",
        "GRN",
        "GRD",
        "GR_EDTC",
        "HSGR",
        "ECGR",
        "ECGR_EDTC",
        "HGR",
        "HGR_EDTC",
    ],
    # Spectral Gamma - Total (SGR)
    "SGR": ["SGR", "GR_S", "HSGR", "SGRC"],
    # Spectral Gamma - Computed (CGR): HCGR is the HNGS uranium-free GR.
    "CGR": ["CGR", "GR_C", "GRC", "HCGR"],
    # Spontaneous Potential (SP)
    "SP": ["SP", "SPON", "SSP", "PSP"],
    # Bit Size (BS)
    "BS": ["BS", "BIT", "BITSZ", "BIT_SIZE"],
    # Depth variants. TVD/TVDSS are deliberately NOT aliased to DEPTH: they are
    # physically distinct from measured depth and must not collide with it on
    # deviated wells.
    "DEPTH": ["DEPT", "DEPTH", "MD", "DEPH"],
    # Temperature
    "TEMP": ["TEMP", "TEMPERATURE", "BHT", "TLOG", "GTMP", "CMR_TEMP"],
    # Interpreted porosity and shale/clay volume
    "PHIT": ["PHIT", "PHIT_HILT"],
    "PHIE": ["PHIE", "PHIE_HILT", "PHIE_D", "PHIE_ND", "PHIE_S"],
    "VCL": ["VCL", "VCLAY", "VSH", "VSH_GR", "VSH_ND", "VCL_HILT"],
    # Core-calibrated porosity
    "PHIE_CC": ["PHIE_CC", "PHIE_CORECAL"],
    # Core-calibrated permeability
    "PERM_CC": ["PERM_CC", "PERM_CORECAL"],
    # NMR processed outputs, including vendor-specific aliases
    "NMR_PHIT": ["MPHI", "TCMR", "CMRPHI", "NMRP", "PHINMR"],
    "NMR_FFI": ["MFFI", "CMFF", "CMR_FFI", "NMR_FFI", "FFI"],
    "NMR_BVI": ["MBVI", "CBVI", "CMR_BVI", "NMR_BVI", "BVI"],
    "NMR_T2LM": ["T2LM", "T2ML", "T2LOGMEAN"],
    "NMR_T2CUTOFF": ["T2CUTOFF", "T2_CUTOFF", "T2CUT"],
    "NMR_KSDR": ["KSDR", "K_SDR", "KSDR_CMR"],
    "NMR_KTIM": ["KTIM", "K_TIM", "KTC", "K_COATES"],
    "NMR_3MS": ["CMRP_3MS", "CMR_3MS"],
    "NMR_SWIRR": ["SWIRR_NMR", "NMR_SWIRR", "SWIRR_CMR", "CMR_SWIRR"],
}

# Reverse mapping: alias -> standard mnemonic
_REVERSE_MAP: Dict[str, str] = {}
for standard, aliases in ALIAS_MAP.items():
    for alias in aliases:
        _REVERSE_MAP[alias.upper()] = standard
    _REVERSE_MAP[standard.upper()] = standard

#: Neutron aliases of NPHI recorded on a matrix other than limestone, which
#: NPHI is read on. The curve keeps the reference in its description and in
#: ``metadata.custom["neutron_matrix_reference"]``.
NEUTRON_MATRIX_REFERENCE: Dict[str, str] = {
    "NPSS": "sandstone",
    "CNSS": "sandstone",
    "NPHI_SS": "sandstone",
}

#: Core curves that are standard curves of the alias table: saturations,
#: porosity, horizontal and vertical permeability and grain density.
CORE_STANDARD_CURVES = ("SWC", "SOC", "SGC", "PHIC", "KH_CORE", "KV_CORE", "GDEN")

#: Core entries the context packages were computed without: the standard
#: curves PHIC, KH_CORE, KV_CORE and GDEN, and the saturation aliases below.
#: Within a context profile these names are no aliases, so each core step
#: reads the curve names its package was computed with.
_PACKAGE_MISSING_CORE_STANDARDS = ("PHIC", "KH_CORE", "KV_CORE", "GDEN")
_PACKAGE_MISSING_CORE_ALIASES: Dict[str, tuple] = {
    "SWC": ("CSW", "CSW-AMB", "CSW_AMB"),
    "SOC": ("CSO", "CSO-AMB", "CSO_AMB"),
    "SGC": ("CSG",),
}
_PACKAGE_MISSING_CORE_NAMES = frozenset(
    [name.upper() for standard in _PACKAGE_MISSING_CORE_STANDARDS for name in (standard, *ALIAS_MAP[standard])]
    + [name for names in _PACKAGE_MISSING_CORE_ALIASES.values() for name in names]
)

#: NPHI aliases the benchmark context packages did not have.
_BENCHMARK_MISSING_NPHI_ALIASES = ("NPHI_LS", "NPSS", "CNSS", "NPHI_SS", "CNC")
#: Deep-resistivity aliases the benchmark context packages did not have.
_BENCHMARK_MISSING_RDEP_ALIASES = ("AHT90", "AHO90", "AHF90", "AHT60", "AHO60", "HLLD", "HDRS", "IDPH", "RT_HRLT")
#: Other aliases the benchmark context packages did not have: the density and
#: microlog calipers, the density correction CORR, the medium induction RILM,
#: the shallow laterolog-3 and the AIT-H/M and HRLA/HALS curves.
_BENCHMARK_MISSING_ALIASES: Dict[str, tuple] = {
    "CALI": ("CALD", "DCAL", "MCAL", "CALX", "CALA", "LCAL",
             "CAL1", "CAL2", "CAL3", "CAL4", "CAL5", "CAL6", "CAL7", "CAL8"),
    "DRHO": ("CORR", "DRH"),
    "RMED": ("RILM", "AHT30", "AHO30", "IMPH"),
    "RSHA": ("LL3", "RLL3", "AHT10", "AHO10", "AHT20", "AHO20", "HLLS"),
}

#: Alias priorities for benchmark context profiles: RDEP ranks AT60 before
#: AT90, HCGR is a GR alias, and NPHI excludes NPHI_LS and
#: sandstone-referenced aliases. These priorities override :data:`ALIAS_MAP`
#: within the benchmark calculation context.
_BENCHMARK_ALIAS_MAP: Dict[str, List[str]] = {
    "PERM_CC": ["PERM_CC"],
    "RDEP": [
        name if name not in ("AT60", "AT90") else {"AT60": "AT90", "AT90": "AT60"}[name]
        for name in ALIAS_MAP["RDEP"] if name not in _BENCHMARK_MISSING_RDEP_ALIASES
    ],
    "GR": [*ALIAS_MAP["GR"][:ALIAS_MAP["GR"].index("HGR")], "HCGR", *ALIAS_MAP["GR"][ALIAS_MAP["GR"].index("HGR"):]],
    "CGR": [name for name in ALIAS_MAP["CGR"] if name != "HCGR"],
    "RXO": [name for name in ALIAS_MAP["RXO"] if name not in ("RMIC", "RXO_HRLT")],
    "NPHI": [name for name in ALIAS_MAP["NPHI"] if name not in _BENCHMARK_MISSING_NPHI_ALIASES],
    **{
        standard: [name for name in ALIAS_MAP[standard] if name not in missing]
        for standard, missing in _BENCHMARK_MISSING_ALIASES.items()
    },
}
_BENCHMARK_REVERSE_MAP: Dict[str, str] = {
    "HCGR": "GR",
    "RMIC": "RMIC",
    "RXO_HRLT": "RXO_HRLT",
    **{name: name for name in _BENCHMARK_MISSING_NPHI_ALIASES},
    **{name: name for name in _BENCHMARK_MISSING_RDEP_ALIASES},
    "PERM_CORECAL": "PERM_CORECAL",
    **{name: name for names in _BENCHMARK_MISSING_ALIASES.values() for name in names},
}


def get_standard_mnemonic(mnemonic: str) -> str:
    """
    Get the standard mnemonic for a curve alias.

    Parameters
    ----------
    mnemonic : str
        Curve mnemonic (may be an alias)

    Returns
    -------
    str
        Standard mnemonic, or original if not found

    Examples
    --------
    >>> get_standard_mnemonic("ILD")
    'RDEP'
    >>> get_standard_mnemonic("ZDEN")
    'RHOB'
    >>> get_standard_mnemonic("UNKNOWN")
    'UNKNOWN'
    """
    normalized = str(mnemonic).strip().upper()
    base = base_curve_mnemonic(normalized)
    if reproducing_context_package() and (
        normalized in _PACKAGE_MISSING_CORE_NAMES or base in _PACKAGE_MISSING_CORE_NAMES
    ):
        return normalized
    if reproducing_benchmark():
        historical = _BENCHMARK_REVERSE_MAP.get(normalized, _BENCHMARK_REVERSE_MAP.get(base))
        if historical is not None:
            return historical
    return _REVERSE_MAP.get(normalized, _REVERSE_MAP.get(base, normalized))


def get_aliases(standard_mnemonic: str) -> List[str]:
    """
    Get all aliases for a standard mnemonic.

    Parameters
    ----------
    standard_mnemonic : str
        Standard mnemonic

    Returns
    -------
    list of str
        List of aliases in priority order for the active calculation profile
    """
    standard = standard_mnemonic.upper()
    if reproducing_context_package():
        if standard in _PACKAGE_MISSING_CORE_STANDARDS:
            return []
        if standard in _PACKAGE_MISSING_CORE_ALIASES:
            return [name for name in ALIAS_MAP[standard] if name not in _PACKAGE_MISSING_CORE_ALIASES[standard]]
    if reproducing_benchmark() and standard in _BENCHMARK_ALIAS_MAP:
        return list(_BENCHMARK_ALIAS_MAP[standard])
    return ALIAS_MAP.get(standard, [])


def standard_names() -> List[str]:
    """The standard curve names of the alias table, in its order."""
    if reproducing_context_package():
        return [name for name in ALIAS_MAP if name not in _PACKAGE_MISSING_CORE_STANDARDS]
    return list(ALIAS_MAP)


def curve_names(standard_mnemonic: str) -> List[str]:
    """A standard curve's name and its aliases, in priority order, without repeats.

    >>> curve_names("GDEN")
    ['GDEN', 'CGD', 'GRAIN_DENSITY', 'GRAIN_DEN', 'CORE_GDEN']
    """
    standard = standard_mnemonic.upper()
    return list(dict.fromkeys([standard, *(name.upper() for name in get_aliases(standard))]))


def find_curve_type(mnemonic: str) -> Optional[str]:
    """
    Identify the curve type from mnemonic.

    Parameters
    ----------
    mnemonic : str
        Curve mnemonic

    Returns
    -------
    str or None
        Curve type description, or None if unknown
    """
    standard = get_standard_mnemonic(mnemonic)

    type_map = {
        "RDEP": "Deep Resistivity",
        "RMED": "Medium Resistivity",
        "RSHA": "Shallow Resistivity",
        "RXO": "Flushed zone Resistivity",
        "RHOB": "Bulk Density",
        "DRHO": "Density Correction",
        "NPHI": "Neutron Porosity",
        "DTC": "Compressional Sonic",
        "DTS": "Shear Sonic",
        "PEF": "Photoelectric Factor",
        "CALI": "Caliper",
        "GR": "Gamma Ray",
        "SGR": "Spectral Gamma Ray (Total)",
        "CGR": "Computed Gamma Ray",
        "SP": "Spontaneous Potential",
        "BS": "Bit Size",
        "DEPTH": "Depth",
        "TEMP": "Temperature",
        "PHIT": "Total Porosity",
        "PHIE": "Effective Porosity",
        "VCL": "Clay Volume",
        "SWC": "Core Water Saturation",
        "SOC": "Core Oil Saturation",
        "SGC": "Core Gas Saturation",
        "PHIC": "Core Porosity",
        "KH_CORE": "Horizontal Core Permeability",
        "KV_CORE": "Vertical Core Permeability",
        "GDEN": "Core Grain Density",
        "NMR_PHIT": "NMR Total Porosity",
        "NMR_FFI": "NMR Free Fluid",
        "NMR_BVI": "NMR Bound Fluid",
        "NMR_T2LM": "NMR T2 Log Mean",
        "NMR_T2CUTOFF": "NMR T2 Cutoff",
        "NMR_KSDR": "NMR SDR Permeability",
        "NMR_KTIM": "NMR Timur/Coates Permeability",
        "NMR_3MS": "CMR 3ms Porosity",
        "NMR_SWIRR": "NMR Irreducible Water Saturation",
    }

    return type_map.get(standard)


# Standard units for each curve type
STANDARD_UNITS: Dict[str, str] = {
    "SWC": "v/v",
    "SOC": "v/v",
    "SGC": "v/v",
    "RDEP": "ohm.m",
    "RMED": "ohm.m",
    "RSHA": "ohm.m",
    "RXO": "ohm.m",
    "RHOB": "g/cm3",
    "DRHO": "g/cm3",
    "NPHI": "v/v",
    "DTC": "us/ft",
    "DTS": "us/ft",
    "PEF": "b/e",
    "CALI": "in",
    "GR": "API",
    "SGR": "API",
    "CGR": "API",
    "SP": "mV",
    "BS": "in",
    "DEPTH": "ft",
    "TEMP": "F",
    "PHIT": "v/v",
    "PHIE": "v/v",
    "VCL": "v/v",
    "NMR_PHIT": "pu",
    "NMR_FFI": "pu",
    "NMR_BVI": "pu",
    "NMR_T2LM": "ms",
    "NMR_T2CUTOFF": "ms",
    "NMR_KSDR": "mD",
    "NMR_KTIM": "mD",
    "NMR_3MS": "pu",
    "NMR_SWIRR": "v/v",
}


def get_standard_unit(mnemonic: str) -> Optional[str]:
    """
    Get the standard unit for a curve type.

    Parameters
    ----------
    mnemonic : str
        Curve mnemonic

    Returns
    -------
    str or None
        Standard unit, or None if unknown
    """
    standard = get_standard_mnemonic(mnemonic)
    return STANDARD_UNITS.get(standard)
