"""Find a well's curve by its own name or by a standard name, and read it in the standard unit."""

import warnings
from typing import Any, Dict, List, Optional

import numpy as np
from petrophys._internal.stack import external_stacklevel


def _has_values(well: Any, mnemonic: str) -> bool:
    curve = well.get(mnemonic)
    if curve is None:
        return False
    try:
        return bool(np.isfinite(np.asarray(curve.data, dtype=float)).any())
    except (TypeError, ValueError):
        return False


def find_well_curve(well: Any, name: str) -> Optional[str]:
    """The well's mnemonic for ``name``, or None when it has no such curve.

    ``name`` is a curve of the well or a standard name (``RDEP``, ``DTC``,
    ``RHOB``). A standard name is found as the library reads curves: a curve
    the user's curve-name mapping gives that name first, then the curve of
    that name, then its aliases in their priority order (``RT`` before
    ``RLA5`` for ``RDEP``). A curve without a finite sample is passed over
    while another has values.
    """
    from petrophys._internal.analysis_helpers import base_curve_mnemonic
    from petrophys.preprocessing.standardization.alias_map import get_aliases
    from petrophys.preprocessing.standardization.user_aliases import curve_aliases_of

    wanted = str(name).strip().upper()
    curves = [str(mnemonic) for mnemonic in getattr(well, "curves", [])]
    mapping = curve_aliases_of(well)
    for mnemonic in curves:
        if mapping.get(mnemonic.upper()) == wanted and mnemonic.upper() != wanted and _has_values(well, mnemonic):
            return mnemonic
    by_base: Dict[str, List[str]] = {}
    for mnemonic in curves:
        # A curve the user maps to another standard name is not this one.
        if mapping.get(mnemonic.upper()) not in (None, wanted):
            continue
        by_base.setdefault(base_curve_mnemonic(mnemonic), []).append(mnemonic)
    for candidate in dict.fromkeys([wanted, *(str(alias).upper() for alias in get_aliases(wanted))]):
        for mnemonic in by_base.get(candidate, []):
            if _has_values(well, mnemonic):
                return mnemonic
    direct = well.get(wanted)
    return None if direct is None else str(getattr(direct, "mnemonic", wanted))


def well_curve_names(well: Any, standard: str) -> List[str]:
    """The names a well's curve for ``standard`` is read under, in reading order.

    The curves the user's curve-name mapping gives that name come first, then
    the standard name and its aliases in the alias table's order. An alias
    the user maps to another standard name is left out. A step that fills a
    curve depth by depth from several names (``PHIC``, then ``CPOR``) reads
    this list; :func:`find_well_curve` gives the single curve.
    """
    from petrophys.preprocessing.standardization.alias_map import curve_names
    from petrophys.preprocessing.standardization.user_aliases import curve_aliases_of

    wanted = str(standard).strip().upper()
    mapping = curve_aliases_of(well)
    mapped = [
        str(mnemonic) for mnemonic in getattr(well, "curves", [])
        if mapping.get(str(mnemonic).upper()) == wanted and str(mnemonic).upper() != wanted
    ]
    listed = [name for name in curve_names(wanted) if mapping.get(name) in (None, wanted)]
    return list(dict.fromkeys([*mapped, *listed]))


def standard_curve_values(well: Any, mnemonic: str, standard: str) -> np.ndarray:
    """Values of the well's curve ``mnemonic`` in the unit of the standard curve ``standard``.

    The curve is converted as the library converts a curve it reads as
    ``standard`` (``RDEP`` in ohm.m, ``DTC`` and ``DTS`` in us/ft, ``RHOB`` in
    g/cm3, ``NPHI`` in v/v): by its unit label, a conductivity inverted to
    resistivity, a porosity under a percent label divided by 100 unless its
    values are fractions. A curve without a unit label, or with a label the
    library has no conversion for, is used as it is, the latter with a
    :class:`~petrophys.exceptions.DataQualityWarning`; a resistivity whose
    unit cannot be converted raises ``ValueError``. The well's curve is left
    unchanged.
    """
    from petrophys.preprocessing.standardization.alias_map import get_standard_unit
    from petrophys.preprocessing.standardization.curve_standardizer import (
        _check_sonic_scale,
        _convert_to_standard_unit,
    )

    curve = well.get(mnemonic)
    if curve is None:
        raise ValueError(f"The well has no curve {mnemonic!r}")
    working = curve.copy()
    working._data = np.asarray(working.data, dtype=float).copy()
    unit = str(getattr(working, "unit", "") or "").strip()
    standard = str(standard).upper()
    standard_unit = str(get_standard_unit(standard) or "")
    if unit and standard_unit:
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")
            usable = _convert_to_standard_unit(
                working, unit, str(mnemonic), standard, standard_unit,
                relabel_equivalent_units=True, historical=False,
            )
        if not usable:
            raise ValueError(
                f"{mnemonic}: unit {unit!r} cannot be converted to {standard_unit}; "
                "correct the unit label or name another curve"
            )
        for warning in raised:
            warnings.warn(warning.message, warning.category, stacklevel=external_stacklevel())
    values = np.asarray(working._data, dtype=float)
    if standard == "DTC":
        _check_sonic_scale(working, values, unit)
    return values


__all__ = ["find_well_curve", "standard_curve_values"]
