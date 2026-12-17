"""Compact, size-bounded JSON summaries of wells and results for LLMs and other tools."""

from __future__ import annotations

from petrophys._internal.advice import Advice, restated
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, Optional

from petrophys._internal.serialization import json_object
from petrophys.model.well import Well
from petrophys.version import __version__
from petrophys._internal.stack import external_stacklevel


CONTEXT_SCHEMA_VERSION = "1.0"
DEFAULT_MAX_BYTES = 1_000_000
#: No limit on a package's total size by default: a package holds one file per
#: group and category (the published GeoLink package is about 740 MB); each
#: file is held to ``max_bytes``.
DEFAULT_MAX_TOTAL_BYTES: Optional[int] = None


class ContextSizeError(ValueError):
    """A context exceeds its explicitly configured UTF-8 byte budget."""


def _validate_limit(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _encode(payload: Any, max_bytes: int) -> bytes:
    _validate_limit(max_bytes, "max_bytes")
    data = json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    if len(data) > max_bytes:
        raise ContextSizeError(
            f"Context requires {len(data)} UTF-8 bytes, exceeding "
            f"max_bytes={max_bytes}. Select a smaller interval/category or "
            "explicitly increase the limit; nothing was truncated."
        )
    return data


def build_context(
    data: Any,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    category: Optional[str] = None,
) -> dict:
    """Build a deterministic JSON-safe summary of a well or workflow result.

    This serializer does not invent inputs or rerun an interpretation. Pass an
    interpretation result when calculated curves and workflow provenance are
    required. The command-line generator always interprets its well inputs.
    """
    _validate_limit(max_bytes, "max_bytes")
    if isinstance(data, (str, Path)):
        from petrophys.api import read

        data = read(data)

    result = data if hasattr(data, "well") else None
    well = result.well if result is not None else data
    if not isinstance(well, Well):
        raise TypeError("build_context expects a Well, interpretation result, or well-file path")
    if result is not None and hasattr(result, "raise_for_errors"):
        result.raise_for_errors()
    if result is not None and hasattr(result, "base_result"):
        for run in [result.base_result, *result.zone_results]:
            run.raise_for_errors()

    from petrophys.reporting import reference_export as reference

    if category is not None and category not in reference.CATEGORY_CONTEXT_SPECS:
        raise ValueError(
            f"Unknown category {category!r}; choose from "
            f"{sorted(reference.CATEGORY_CONTEXT_SPECS)}"
        )

    interpretation = None
    if result is not None:
        interpretation = (
            result.summary()
            if hasattr(result, "summary")
            else {
                "base": result.base_result.summary(),
                "zones": [run.summary() for run in result.zone_results],
                "warnings": list(result.warnings),
            }
        )
    payload = {
        "schema_version": CONTEXT_SCHEMA_VERSION,
        "petrophys_version": __version__,
        "context_kind": "well_summary",
        "well": well.describe(),
        "interpretation": interpretation,
        "geology": well.get_parameter("_geology_context") or {},
        "include_raw_traces_in_context": False,
    }
    if category is not None:
        payload["category"] = category
        payload["analysis"] = reference._category_analysis_result(
            category,
            deepcopy(well),
            result,
        ).to_dict()
    payload = json_object(payload)
    _encode(payload, max_bytes)
    return payload


def _filesystem_path(path: Path) -> Path:
    """Use Windows extended paths for I/O, retaining public logical filenames."""
    if os.name != "nt":
        return path
    value = os.path.abspath(path)
    if value.startswith("\\\\?\\"):
        return Path(value)
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


def _write_bytes(path: Path, data: bytes, overwrite: bool) -> None:
    shown = path
    path = _filesystem_path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            Advice(f"Output already exists: {shown}; pass overwrite=True "
            "(--overwrite on the command line) to replace it", ('overwrite',))
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        with path.open("xb") as handle:
            handle.write(data)
        return
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=path.parent,
            prefix=".petrophys-",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(data)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


#: The export_context options a context profile takes; the package fixes the rest.
_PROFILE_OPTIONS = {"well_names", "pattern", "recursive", "tops_file", "lithology_mapping_file"}
#: The names these inputs share with petrophys.read, interpret and plot.
_INPUT_NAMES = {"formations": "tops_file", "lithology": "lithology_file", "lithology_codes": "lithology_mapping_file"}


def _config_fields() -> set:
    import dataclasses

    from petrophys.workflow.dynamic_workflow import DynamicWorkflowConfig

    return {item.name for item in dataclasses.fields(DynamicWorkflowConfig) if not item.name.startswith("_")}


def _settings_into_config(options: dict, exporter: Any) -> dict:
    """Interpretation settings given as keywords (``rw=0.07``) moved into ``workflow_config``."""
    import difflib
    import inspect

    from petrophys.workflow.dynamic_workflow import DynamicWorkflowConfig, _copy_config

    accepted = set(inspect.signature(exporter).parameters)
    fields = _config_fields()
    unknown = sorted(name for name in options if name not in accepted and name not in fields)
    if unknown:
        known = sorted((accepted | fields | set(_INPUT_NAMES)) - set(_INPUT_NAMES.values()))
        hints = []
        for name in unknown:
            close = difflib.get_close_matches(name, known, n=1)
            hints.append(f"{name!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
        raise TypeError("export_context() got unknown option(s): " + ", ".join(hints))
    settings = {name: options.pop(name) for name in list(options) if name not in accepted}
    if settings:
        base = options.get("workflow_config")
        options["workflow_config"] = (
            DynamicWorkflowConfig(**settings) if base is None else _copy_config(base, **settings)
        )
    return options


def export_context(
    data: Any,
    output_path: Any = None,
    *,
    layout: str = "well",
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_total_bytes: Optional[int] = DEFAULT_MAX_TOTAL_BYTES,
    overwrite: bool = False,
    context_profile: Optional[str] = None,
    split_by_lithology: bool = True,
    **options: Any,
):
    """Write a well summary or a fully computed context package.

    ``layout="well"`` (the default) summarizes one well or interpretation
    result in one JSON file at ``output_path``; without ``output_path`` the
    summary is returned as a dict (``category`` selects one category's
    document). ``layout="package"`` interprets every well file of the
    ``data`` folder and writes the context package to the new folder
    ``output_path``: one folder per category, well and formation (or zone),
    one JSON file per group. ``formations``, ``lithology`` and
    ``lithology_codes`` are the formation tops, lithology intervals and
    lithology codebook, as for :func:`petrophys.read`; a tops or zones table
    for several wells needs a ``well`` column.

    Without ``context_profile``, package layouts read the well files in the
    ``data`` folder, apply optional formation and lithology inputs, interpret
    each well with the supplied ``workflow_config`` or defaults, and write
    context JSON. Files are read by :func:`petrophys.read` from their
    extension: LAS, DLIS, CSV or TSV. ``pattern`` selects them (default
    ``"*.las"``; e.g. ``"*.dlis"`` or ``"*.csv"``), and ``reader_options``
    are passed to the reader, e.g. ``{"depth_unit": "m"}`` for a CSV or TSV
    file, which records no depth unit, or ``{"step": 0.1524}`` for a DLIS
    sampling step in metres.

    ``zones`` (package layout only) is a CSV or Excel file
    or a table of your own intervals: one row per zone with its name
    (``zone`` or ``name``), ``top`` and ``bottom``, and a ``well`` column
    when it covers several wells. The zones take the place of the
    formations, and their documents carry ``zone_info`` and ``zone_name``.
    Setting columns (``rw``, ``m`` ...) apply inside their zone, as in
    ``petrophys.interpret(well, zones=...)``.

    Interpretation settings for every well of a package are keywords, as for
    :func:`petrophys.interpret` (``rw=0.07, sw_model="indonesia"``), or a
    complete ``workflow_config``; keywords override its fields.

    In a package each formation (or zone; the whole well without either) is
    split into lithology groups, runs of samples with one lithology, or with
    ``split_by_lithology=False`` is one group; such a group's documents give
    its ``dominant_lithology``.

    ``context_profile`` computes a published package from its delivery's raw
    LAS files with the package's own pipeline and calculations
    (:mod:`petrophys.reporting.context_profiles`): ``"geolink"`` (``data``:
    the raw ``eval`` folder; also ``formations``, the NPD picks workbook, and
    ``lithology_codes``, the GeoLink lithology codebook),
    ``"geolink_train"`` (the ``LAS_with_petrophys_params`` raw LAS; also the
    NPD picks workbook and the GeoLink codebook), ``"danish"``
    (the Danish raw LAS; also its tops workbook and the codebook) or
    ``"costa"`` (the COSTA LAS, or None for the copies bundled with
    petrophys). A profile fixes the package's settings, so ``workflow_config``
    and the other interpretation options are rejected; only ``well_names``,
    ``pattern``, ``formations`` and ``lithology_codes`` apply. Context
    profiles apply only to the package layout, and only the context JSON is
    written to ``output_path``.

    ``max_bytes`` (default 1,000,000) is the largest size of one JSON
    document and ``max_total_bytes`` (default: no limit) that of a whole
    package; a larger export raises ``ContextSizeError`` and writes nothing.
    A well summary is not written over an existing file unless
    ``overwrite=True``; a package always needs a folder that does not exist
    yet. The well layout returns the summary (a dict) or the path of the
    written file, and the package layout a list with one export result per
    written context file (``source_file``, ``output_file``, ``success``,
    ``warnings`` and ``errors``).
    """
    for name, internal in _INPUT_NAMES.items():
        if internal in options:
            raise TypeError(f"export_context() got an unexpected keyword argument {internal!r}")
        if name in options:
            options[internal] = options.pop(name)
    if layout not in {"well", "package"}:
        raise ValueError("Unknown context layout; choose well or package")
    _validate_limit(max_bytes, "max_bytes")
    if max_total_bytes is not None:
        _validate_limit(max_total_bytes, "max_total_bytes")
    output = Path(output_path) if output_path is not None else None
    if layout == "well":
        if context_profile is not None:
            raise ValueError("context_profile applies to layout='package'")
        if not split_by_lithology:
            raise TypeError("split_by_lithology applies to layout='package'")
        package_only = sorted(name for name in options if name != "category")
        settings = sorted(set(package_only) & _config_fields())
        if settings:
            raise TypeError(
                f"{', '.join(settings)}: a well summary holds an interpretation as it was run; "
                "interpret with the settings first, e.g. export_context(petrophys.interpret(well, "
                f"{settings[0]}=...))"
            )
        if package_only:
            shown = {internal: name for name, internal in _INPUT_NAMES.items()}
            raise TypeError(
                f"{', '.join(shown.get(name, name) for name in package_only)} applies to layout='package'"
            )
        payload = build_context(data, max_bytes=max_bytes, **options)
        if output is None:
            return payload
        _write_bytes(output, _encode(payload, max_bytes), overwrite)
        return output

    if output is None:
        raise TypeError("A package export needs output_path, the new folder to write")
    if context_profile is not None and not split_by_lithology:
        raise ValueError(f"context_profile {context_profile!r} fixes its package's groups; remove split_by_lithology")
    if context_profile is not None:
        fixed = sorted(
            name
            for name, value in options.items()
            if name not in _PROFILE_OPTIONS
            and value not in (None, {}, [], ())
            and not (name == "minimum_group_thickness" and value == 2.0)
        )
        if fixed:
            raise ValueError(
                f"context_profile {context_profile!r} runs its package's own settings; "
                f"remove {', '.join(fixed)}"
            )
    output_io = _filesystem_path(output)
    if overwrite:
        raise ValueError(
            "overwrite applies only to single-file exports (layout='well'); "
            "package exports always write a new output directory"
        )
    if output_io.exists():
        raise FileExistsError(
            "Package exports require a new output directory; existing "
            "packages are never overwritten"
        )

    if data is None and context_profile is None:
        raise ValueError("Package exports need the folder of well files as data")
    source = None if data is None and context_profile is not None else Path(data)
    if source is not None and not source.is_dir():
        if source.is_file():
            raise ValueError(
                f"{source} is a file; package exports read a folder of well files. "
                "Put the well in a folder and pass the folder."
            )
        raise FileNotFoundError(f"Input well directory not found: {source}")

    from petrophys.reporting import reference_export as reference

    exporter = reference.export_reference_json_work_package_by_category_formation_lithology
    if context_profile is None:
        options = _settings_into_config(options, exporter)
    output_io.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".petrophys-context-", dir=output_io.parent) as directory:
        staged = Path(directory) / "package"
        if context_profile is None:
            results = exporter(input_dir=source, output_dir=staged,
                               split_by_lithology=split_by_lithology, **options)
        else:
            from petrophys.reporting.context_profiles import export_context_profile

            # The package's own pipeline fixes its formation layout, thickness
            # rule and workflow settings; its inputs and well selection apply.
            results = export_context_profile(
                source,
                staged,
                context_profile=context_profile,
                work_dir=Path(directory) / "work",
                well_names=options.get("well_names"),
                pattern=options.get("pattern", "*.las"),
                recursive=options.get("recursive", False),
                tops_file=options.get("tops_file"),
                lithology_mapping_file=options.get("lithology_mapping_file"),
            )
        if not results:
            reason = "check well selection, formations, and minimum thickness"
            pattern = options.get("pattern", "*.las")
            found = [] if source is None else sorted(
                source.rglob(pattern) if options.get("recursive") else source.glob(pattern)
            )
            wanted = [str(name) for name in options.get("well_names") or []]
            if source is not None and not found:
                reason = f"no input file matches {pattern!r} in {source}"
            elif found and wanted and not reference._filter_input_files_by_well_names(
                found, wanted
            ):
                reason = (
                    f"no input file is named after well {', '.join(wanted)} "
                    f"(files: {', '.join(path.name for path in found[:10])})"
                )
            raise ValueError(f"No context files generated; {reason}")
        failures = [item for item in results if not item.success]
        if failures:
            errors = [error for item in failures for error in item.errors]
            raise ValueError(restated("Context export failed: " + "; ".join(errors), *errors))

        if not (staged / "curve_name_mapping.json").exists():
            reference.write_reference_curve_name_mapping(staged)
        total = 0
        for path in sorted(staged.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() == ".json":
                if path.stat().st_size > max_bytes:
                    raise ContextSizeError(
                        f"{path.name} exceeds max_bytes={max_bytes}; "
                        "no package was published"
                    )
            total += path.stat().st_size
            if max_total_bytes is not None and total > max_total_bytes:
                raise ContextSizeError(
                    f"Package exceeds max_total_bytes={max_total_bytes}; "
                    "no package was published"
                )

        for item in results:
            for field in ("output_file", "json_file"):
                value = getattr(item, field)
                if value:
                    setattr(item, field, str(output / Path(value).relative_to(staged)))
        staged.rename(output_io)
    if options.get("tops_file") is not None or options.get("zones") is not None:
        # Where the groups differ from the formations or zones given.
        import warnings

        shown = set()
        for item in results:
            for note in getattr(item, "grouping_warnings", ()):
                key = (Path(item.source_file).stem, note)
                if key not in shown:
                    shown.add(key)
                    warnings.warn(f"{key[0]}: {note}", UserWarning, stacklevel=external_stacklevel())
    return results
