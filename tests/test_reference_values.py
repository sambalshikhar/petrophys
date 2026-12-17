"""Interpretations of bundled wells reproduce their stored reference numbers.

A failure lists every quantity that moved. When the change is intended, run
``python tests/make_reference.py <scenario>`` and commit the updated JSON.
"""

import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path

from reference_cases import SCENARIOS, reference_path, run

import petrophys as pp

# Relative tolerance: absorbs floating-point differences between numpy and scipy
# versions and platforms, not changes of method or setting.
RTOL = 1e-6
ATOL = 1e-9


def differences(expected, actual, path=""):
    """Paths at which two JSON trees differ beyond the tolerance."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        found = []
        for key in sorted(set(expected) | set(actual)):
            if key not in actual:
                found.append(f"{path}/{key}: missing")
            elif key not in expected:
                found.append(f"{path}/{key}: new")
            else:
                found += differences(expected[key], actual[key], f"{path}/{key}")
        return found
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{path}: {len(expected)} items -> {len(actual)}"]
        found = []
        for index, (left, right) in enumerate(zip(expected, actual)):
            found += differences(left, right, f"{path}[{index}]")
        return found
    numbers = (int, float)
    if (isinstance(expected, numbers) and isinstance(actual, numbers)
            and not isinstance(expected, bool) and not isinstance(actual, bool)):
        if math.isclose(expected, actual, rel_tol=RTOL, abs_tol=ATOL):
            return []
        return [f"{path}: {expected!r} -> {actual!r}"]
    return [] if expected == actual else [f"{path}: {expected!r} -> {actual!r}"]


class ReferenceValueTests(unittest.TestCase):
    def test_scenarios_reproduce_their_reference(self):
        for name in SCENARIOS:
            with self.subTest(scenario=name):
                path = reference_path(name)
                if not path.exists():
                    self.fail(f"No reference for {name}; run python tests/make_reference.py {name}")
                expected = json.loads(path.read_text(encoding="utf-8"))
                found = differences(expected, run(name))
                if found:
                    shown = "\n  ".join(found[:40])
                    more = f"\n  ... and {len(found) - 40} more" if len(found) > 40 else ""
                    self.fail(f"{name}: {len(found)} values moved\n  {shown}{more}\n"
                              f"If intended: python tests/make_reference.py {name}")


class CostaProfileTests(unittest.TestCase):
    """The "costa" context profile is costa_v1, the COSTA package computed with its parameter tables."""

    def test_names(self):
        from petrophys.reporting import get_context_profile, identify_context_profile

        self.assertEqual(get_context_profile("costa").name, "costa_v1")
        self.assertEqual(get_context_profile("costa-v1").name, "costa_v1")
        self.assertEqual(identify_context_profile(pp.sample("HW-3")).name, "costa_v1")

    def test_the_profile_reads_the_files_of_its_package(self):
        """The package's files hold no core porosity curve: the profile reads the bundled files without CPOR."""
        from petrophys.reporting._costa_context import package_input_files

        with tempfile.TemporaryDirectory() as folder:
            staged = package_input_files(Path(pp.sample("HW-3")).parent, Path(folder) / "input", "HW-3.las")
            bundled = Path(pp.sample("HW-3")).read_bytes().decode("latin-1").splitlines()
            read = (staged / "HW-3.las").read_bytes().decode("latin-1").splitlines()
            self.assertEqual(len(read), len(bundled) - 1)                       # the CPOR curve line
            self.assertTrue(any(line.startswith("CPOR") for line in bundled))
            self.assertFalse(any(line.startswith("CPOR") for line in read))
            start = bundled.index(next(line for line in bundled if line.startswith("~A")))
            # Every data row is the bundled row without its last column, the kept columns as they are.
            for kept, row in zip(read[start:], bundled[start + 1:]):
                self.assertTrue(row.startswith(kept) and len(row[len(kept):].split()) == 1, row)
            self.assertNotIn("CPOR", pp.read(staged / "HW-3.las").curves)
            # A file of the package, without the curve, is copied as it is.
            again = package_input_files(staged, Path(folder) / "again")
            self.assertEqual((again / "HW-3.las").read_bytes(), (staged / "HW-3.las").read_bytes())

    def test_the_context_leaves_core_porosity_out(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = pp.interpret(pp.sample("HW-3"), context_profile="costa")
        self.assertEqual(result.context_profile, "costa_v1")
        self.assertIsNone(result.well.get("CPOR"))
        self.assertIsNone(result.well.get("PHIC"))


class ProfileCalculationTests(unittest.TestCase):
    def test_each_profile_runs_under_its_packages_calculations(self):
        from petrophys._internal.benchmark import reproducing_benchmark
        from petrophys.reporting.context_profiles import profile_calculations
        from petrophys.workflow.dynamic_workflow import _DATASET_CALCULATIONS_REQUESTED

        with profile_calculations(None):
            self.assertFalse(reproducing_benchmark())
        for name, dataset in (("geolink", None), ("geolink_train", "geolink_train"),
                              ("danish", "danish"), ("costa", "costa")):
            with self.subTest(profile=name), profile_calculations(name):
                self.assertTrue(reproducing_benchmark())
                self.assertEqual(_DATASET_CALCULATIONS_REQUESTED.get(), dataset)
        self.assertFalse(reproducing_benchmark())                      # restored after the block
        self.assertIsNone(_DATASET_CALCULATIONS_REQUESTED.get())
        with self.assertRaises(ValueError), profile_calculations("no_such_profile"):
            pass

    def test_an_analysis_of_a_costa_well_reads_the_costa_package_limits(self):
        """The carbonate check under the costa profile's calculations keeps the PEF and RHOB limits of its package."""
        import numpy as np

        from petrophys.evaluation.diagnostics.lithology_analysis import LithologyAnalysis
        from petrophys.reporting.context_profiles import profile_calculations

        well = pp.Well(name="litho")
        well.depth = np.arange(1000.0, 1003.0, 0.5)
        well.add_curve("LITHO", np.array([2, 2, 2, 3, 3, 0]), "")
        well.add_curve("RHOB", np.full(6, 2.5), "g/cm3")
        well.add_curve("GR", np.full(6, 20.0), "gAPI")
        well.add_curve("PEF", np.array([5.0, 5.0, 5.0, 3.0, 3.0, 1.5]), "b/e")
        regular = LithologyAnalysis().analyze(well, add_curves=False).sections["carbonate_analysis"].intervals
        with profile_calculations("costa"):
            costa = LithologyAnalysis().analyze(well, add_curves=False).sections["carbonate_analysis"].intervals
        self.assertEqual(regular["CARBONATE_UNDETERMINED"], ["1000.0-1002.5 ft"])
        self.assertEqual(costa["CARBONATE_LOG_MISMATCH"], ["1000.0-1002.0 ft"])
        self.assertEqual(costa["NON_CARBONATE"], ["1002.5-1002.5 ft"])


class SelectedCurveCountTests(unittest.TestCase):
    """The context counts the samples each curve supplies when the first finite one is taken."""

    def test_counts(self):
        import numpy as np

        from petrophys.reporting.reference_export import _selected_curve_counts_text

        well = pp.Well(name="counts")
        well.depth = np.arange(1000.0, 1003.0, 0.5)
        well.add_curve("PHIE_CC", np.array([0.2, 0.2, np.nan, np.nan, np.nan, 0.1]), "v/v")
        well.add_curve("PHIE", np.array([0.1, 0.1, 0.1, np.nan, np.nan, 0.1]), "v/v")
        self.assertEqual(_selected_curve_counts_text(well, ("PHIE_CC", "PHIE", "PHIT")),
                         "PHIE_CC at 3/6 samples, PHIE at 1/6, no value at 2/6")
        self.assertEqual(_selected_curve_counts_text(well, ("PERM_CC", "PERM")), "")


class LithologyAnalysisSourceTests(unittest.TestCase):
    """Without an input lithology curve the distribution reads the computed LITHO; the carbonate check reads the RHOmaa-Umaa matrix and is undetermined without RHOB, NPHI and PEF."""

    def test_computed_litho_and_missing_pef(self):
        import numpy as np

        from petrophys.evaluation.diagnostics.lithology_analysis import LithologyAnalysis

        well = pp.Well(name="litho")
        well.depth = np.arange(1000.0, 1003.0, 0.5)
        well.add_curve("LITHO", np.array([2, 2, 2, 3, 3, 0]), "")
        well.add_curve("RHOB", np.full(6, 2.5), "g/cm3")
        well.add_curve("GR", np.full(6, 20.0), "gAPI")
        sections = LithologyAnalysis().analyze(well, add_curves=False).sections
        distribution = sections["lithology_distribution_classification"].intervals
        self.assertEqual(distribution["LIMESTONE"], ["1000.0-1001.0 ft"])
        self.assertEqual(distribution["DOLOMITE"], ["1001.5-1002.0 ft"])
        self.assertEqual(distribution["NO_LITHOLOGY_DATA"], ["1002.5-1002.5 ft"])
        carbonate = sections["carbonate_analysis"].intervals
        self.assertEqual(carbonate["CARBONATE_UNDETERMINED"], ["1000.0-1002.5 ft"])
        self.assertNotIn("NON_CARBONATE", carbonate)

        well.add_curve("PEF", np.array([5.0, 5.0, 5.0, 3.0, 3.0, 1.5]), "b/e")
        carbonate = LithologyAnalysis().analyze(well, add_curves=False).sections["carbonate_analysis"].intervals
        self.assertEqual(carbonate["CARBONATE_UNDETERMINED"], ["1000.0-1002.5 ft"])

        # The context profiles keep the PEF and bulk RHOB limits their packages were computed with.
        from petrophys._internal.benchmark import historical_benchmark

        with historical_benchmark():
            section = LithologyAnalysis().analyze(well, add_curves=False).sections["carbonate_analysis"]
        self.assertEqual(section.intervals["CARBONATE_LOG_MISMATCH"], ["1000.0-1002.0 ft"])
        self.assertEqual(section.intervals["NON_CARBONATE"], ["1002.5-1002.5 ft"])
        self.assertTrue(section.calculation_thresholds.endswith("CARBONATE_INDICATOR: PEF > 2.8 and RHOB > 2.6."))

    def test_carbonate_check_reads_the_matrix(self):
        """Water-filled calcite, dolomite and quartz at 10-20% porosity are read by their matrix, not their bulk density."""
        import numpy as np

        from petrophys.evaluation.diagnostics.lithology_analysis import LithologyAnalysis

        def rock(rho_ma, u_ma, phi, nphi):
            rhob = (1 - phi) * rho_ma + phi * 1.0
            pef = ((1 - phi) * u_ma + phi * 0.398) / ((rhob + 0.1883) / 1.0704)
            return rhob, nphi, pef

        calcite, dolomite, quartz = rock(2.71, 13.8, 0.20, 0.20), rock(2.87, 9.0, 0.10, 0.13), rock(2.65, 4.8, 0.20, 0.16)
        barite = (calcite[0], calcite[1], 8.0)
        samples = [  # LITHO code, logs, VSH
            (2, calcite, 0.05), (3, dolomite, 0.05), (2, quartz, 0.05), (1, calcite, 0.05),
            (1, quartz, 0.05), (2, calcite, 0.50), (2, barite, 0.05),
        ]
        well = pp.Well(name="matrix")
        well.depth = 1000.0 + 0.5 * np.arange(len(samples))
        well.add_curve("LITHO", np.array([s[0] for s in samples], dtype=float), "")
        for i, name in enumerate(("RHOB", "NPHI", "PEF")):
            well.add_curve(name, np.array([s[1][i] for s in samples]), "")
        well.add_curve("VSH", np.array([s[2] for s in samples]), "v/v")
        self.assertLess(calcite[0], 2.6)  # the bulk density of a porous limestone is below any matrix limit

        result = LithologyAnalysis(class_tables="canonical").analyze(well, add_curves=True)
        labels = list(result.sections["carbonate_analysis"].raw_labels)
        self.assertEqual(labels, [
            "LIMESTONE_CONFIRMED", "DOLOMITE_CONFIRMED", "CARBONATE_LOG_MISMATCH",
            "NON_CARBONATE_CARBONATE_SIGNATURE", "NON_CARBONATE",
            "CARBONATE_UNDETERMINED", "CARBONATE_UNDETERMINED",
        ])
        np.testing.assert_array_equal(well["CARBONATE_INDICATOR"].data, [1, 1, 0, 1, 0, np.nan, np.nan])


if __name__ == "__main__":
    unittest.main()
