"""Find a well's curve by its own name or by a standard name."""

from typing import Any, Dict, List, Optional

import numpy as np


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


__all__ = ["find_well_curve"]
