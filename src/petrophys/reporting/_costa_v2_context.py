"""The COSTA context package of the ``costa_v2`` profile: the regular carbonate interpretation.

Each of the 17 COSTA wells (``petrophys/datasets/costa``) is read and
interpreted as :func:`petrophys.export_context` interprets the wells of any
package. The profile's call is::

    petrophys.export_context(
        folder, out, layout="package",
        lithology_domain="carbonate",
        matrix_type="limestone",               # the Kharaib limestone
        swirr=0.05,                            # irreducible Sw of the permeability equation
        formations=tops,                       # one formation per well
        split_by_lithology=True,               # one group per lithology run
    )

``matrix_type="limestone"`` is the matrix of the density and neutron
porosity: the Kharaib-2 reservoir is limestone, and its density porosity on a
limestone matrix agrees with the core porosity (CPOR) of the wells. A matrix
picked from core grain density would put HW-29 and HW-3 on dolomite: HW-29's
grain density from RHOB and CPOR sits near the limestone-dolomite midpoint
once the fluid density is corrected for oil, and HW-3's density disagrees with
its neutron and core porosity.

``swirr=0.05`` is the irreducible water saturation of the oil column: the
110 COSTA mercury-injection plugs (``petrophys.sample("costa_core_pc")``),
converted to reservoir conditions with Craig Phillips's brine and oil
densities, have a median saturation of 0.060 at 300 ft and 0.049 at 400 ft
above the free-water level, and the 5th percentile of the dataset's own SW in
the oil zone is 0.05.

Nothing else comes from a table of per-well parameters:

- Rw with its temperature, the bottom-hole temperature and the Archie
  exponents are read from each LAS header, as for any LAS.
- Clay volume, porosity, saturation, permeability, the mineral solve (calcite
  and dolomite, as in any carbonate run) and the flags are the workflow's own,
  with its defaults.
- The files carry core porosity (``CPOR``) but no core permeability, so the
  run corrects the files' ``PHIE_CC`` (kept as ``PHIE_CC_INPUT``) to ``CPOR``
  and writes it as ``PHIE_CC``, and uses the files' ``PERM_CC`` as it stands.
- ``PERM`` is Coates-Denoo with the carbonate constant
  (``CARBONATE_COATES_COEFFICIENT``) and ``swirr``.
- ``SW_INPUT``, the dataset's own saturation, is the run's ``SW`` wherever it
  holds a value, as for any file that carries an input saturation curve;
  Archie computes ``SW`` at the other depths.

Each well is one formation, ``KHARAIB-2 FM. TOP``, from its first logged
sample (:func:`write_costa_formation_tops`),
split into context groups by the lithology the run computes, as any package
with ``split_by_lithology=True`` is: each run of one lithology thicker than
2 ft (the export's ``minimum_group_thickness`` of 2.0, in the wells' depth
unit) is a group. The mineral solve finds limestone almost throughout (about
1% of the samples are dolomite). The 63 samples of HW-8 and HW-9 that carry no
logs have no mineral solution and so no lithology (``LITHO`` 0,
``no_lithology``), and a run of them is a group of its own, named
``NO_LITHOLOGY_DATA_GROUP_n``.
"""

from __future__ import annotations

import tempfile
from importlib import resources
from pathlib import Path
from typing import Any, Optional, Sequence

#: Wells of the COSTA package, by file stem.
COSTA_WELLS = (
    "HW-10", "HW-24", "HW-25", "HW-26", "HW-27", "HW-28", "HW-29", "HW-3", "HW-30",
    "HW-31", "HW-32", "HW-4", "HW-5", "HW-6", "HW-7", "HW-8", "HW-9",
)
#: The one formation of each COSTA file, from its first logged sample.
FORMATION_NAME = "KHARAIB-2 FM. TOP"

#: The interpretation settings of the profile, as keywords of ``petrophys.export_context``.
COSTA_V2_SETTINGS = {"lithology_domain": "carbonate", "matrix_type": "limestone", "swirr": 0.05}
#: Each well's formation is split into one context group per lithology run.
COSTA_V2_SPLIT_BY_LITHOLOGY = True
_TOPS_NAME = "costa_formation_tops_whole_well.xlsx"


def _costa_source(input_dir: Optional[str | Path]) -> Path:
    """The COSTA LAS folder: ``input_dir``, or the copies bundled with petrophys."""
    if input_dir is None:
        return Path(str(resources.files("petrophys").joinpath("datasets/costa")))
    return Path(input_dir)


def write_costa_formation_tops(processed_dir: str | Path, tops_file: str | Path) -> Path:
    """One formation, KHARAIB-2 FM. TOP, from the first sample of each LAS in ``processed_dir``."""
    import pandas as pd

    from petrophys.io import read_las

    rows = []
    for file_path in sorted(Path(processed_dir).glob("*.las")):
        well = read_las(file_path)
        if well.top is not None:
            rows.append({"well": file_path.stem, "formation": FORMATION_NAME, "md_top": float(well.top)})
    output = Path(tops_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_excel(output, index=False)
    return output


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
    from petrophys.reporting.context import _settings_into_config
    from petrophys.reporting.reference_export import (
        export_reference_json_work_package_by_category_formation_lithology as exporter,
    )

    # Settings the exporter takes no keyword for go into its workflow_config,
    # as export_context puts them.
    options = _settings_into_config({**COSTA_V2_SETTINGS, **options}, exporter)

    def run(tops: str | Path):
        return exporter(
            input_dir=source,
            output_dir=output_dir,
            tops_file=tops,
            pattern=pattern,
            well_names=well_names,
            split_by_lithology=COSTA_V2_SPLIT_BY_LITHOLOGY,
            **options,
        )

    from petrophys._internal.benchmark import regular_package

    with regular_package():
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
