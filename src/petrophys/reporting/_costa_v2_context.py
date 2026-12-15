"""The COSTA context package of the ``costa_v2`` profile: the regular carbonate interpretation.

Each of the 17 COSTA wells (``petrophys/datasets/costa``) is read and
interpreted as :func:`petrophys.export_context` interprets the wells of any
package. The profile's call is::

    petrophys.export_context(
        folder, out, layout="package",
        lithology_domain="carbonate",          # the only interpretation setting
        formations=tops,                       # one formation per well
        split_by_lithology=True,               # one group per lithology run
    )

Nothing comes from a table of per-well parameters:

- Rw with its temperature, the bottom-hole temperature and the Archie
  exponents are read from each LAS header, as for any LAS.
- Clay volume, porosity, saturation, permeability, the calcite-dolomite solve
  and the flags are the workflow's own, with its defaults.
- The files' ``PHIE_CC`` and ``PERM_CC`` curves are the run's core-corrected
  porosity and permeability, as for any file that carries them.
- ``SW_INPUT``, the dataset's own saturation, is the run's ``SW`` wherever it
  holds a value, as for any file that carries an input saturation curve;
  Archie computes ``SW`` at the other depths.

Each well is one formation, ``KHARAIB-2 FM. TOP``, from its first logged
sample (:func:`~petrophys.reporting._costa_context.write_costa_formation_tops`),
split into context groups by the lithology the run computes, as any package
with ``split_by_lithology=True`` is: each run of one lithology thicker than
2 ft (the export's ``minimum_group_thickness`` of 2.0, in the wells' depth
unit) is a group. The calcite-dolomite solve finds limestone almost throughout
(about 1% of the samples are dolomite) and leaves about 12% of the samples
without a solution; those samples have no lithology (``LITHO`` 0,
``no_lithology``), and a run of them is a group of its own, named
``NO_LITHOLOGY_DATA_GROUP_n``.

``costa_v1`` (:mod:`petrophys.reporting._costa_context`) computes the package
of the same wells that takes per-well parameters and reference mineral
volumes from tables.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

from petrophys.reporting._costa_context import _costa_source, write_costa_formation_tops

#: The interpretation settings of the profile, as keywords of ``petrophys.export_context``.
COSTA_V2_SETTINGS = {"lithology_domain": "carbonate"}
#: Each well's formation is split into one context group per lithology run.
COSTA_V2_SPLIT_BY_LITHOLOGY = True
_TOPS_NAME = "costa_formation_tops_whole_well.xlsx"


def _export_costa_v2(
    source: Path,
    output_dir: str | Path,
    *,
    well_names: Optional[Sequence[str]],
    pattern: str,
    tops_file: Optional[str | Path] = None,
    **options: Any,
):
    """Interpret the COSTA LAS as a regular package export does, with the profile's settings."""
    from petrophys.reporting.reference_export import (
        export_reference_json_work_package_by_category_formation_lithology as exporter,
    )

    def run(tops: str | Path):
        return exporter(
            input_dir=source,
            output_dir=output_dir,
            tops_file=tops,
            pattern=pattern,
            well_names=well_names,
            split_by_lithology=COSTA_V2_SPLIT_BY_LITHOLOGY,
            **COSTA_V2_SETTINGS,
            **options,
        )

    if tops_file is not None:
        results = run(tops_file)
    else:
        with tempfile.TemporaryDirectory(prefix="petrophys-costa-tops-") as folder:
            results = run(write_costa_formation_tops(source, Path(folder) / _TOPS_NAME))
    if not results:
        raise FileNotFoundError(f"No COSTA LAS files matching {pattern!r} in {source}")
    failed = [item for item in results if not item.success]
    if failed:
        raise RuntimeError(
            "COSTA context failed: "
            + "; ".join(f"{Path(item.source_file).stem}: {' | '.join(item.errors)}" for item in failed[:5])
        )
    return results


def reproduce_costa_v2_context(
    output_dir: str | Path,
    *,
    work_dir: str | Path,
    input_dir: Optional[str | Path] = None,
    well_names: Optional[Sequence[str]] = None,
    pattern: str = "*.las",
):
    """Compute the COSTA context package of the ``costa_v2`` profile.

    Parameters
    ----------
    output_dir : str or Path
        Folder for the category context JSON.
    work_dir : str or Path
        Folder for the interpreted LAS the context is computed from, with
        their workflow traces (``processed_las``), and the formation tops the
        context used.
    input_dir : str or Path, optional
        Folder of the COSTA LAS files; default the bundled
        ``petrophys/datasets/costa`` copies.
    well_names : sequence of str, optional
        Only these wells (file stems).
    pattern : str
        File pattern within ``input_dir``.

    Returns
    -------
    list of ExampleFormatExportResult
        One per context file.
    """
    from petrophys.reporting.reference_export import write_reference_curve_name_mapping

    source = _costa_source(input_dir)
    work = Path(work_dir)
    results = _export_costa_v2(
        source,
        output_dir,
        well_names=well_names,
        pattern=pattern,
        tops_file=write_costa_formation_tops(source, work / _TOPS_NAME),
        processed_las_dir=work / "processed_las",
    )
    write_reference_curve_name_mapping(output_dir)
    return results
