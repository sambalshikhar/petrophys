"""The textbook equations against values worked by hand, and the rules that pick
an interpretation's inputs: each test runs in well under a second, so a change
that moves a result is caught before the reference suite runs."""

import math
import tempfile
import warnings
import unittest
from pathlib import Path

import numpy as np

import _support  # noqa: F401 - import path and plotting backend

import petrophys as pp
from petrophys.evaluation.rock_quality.rock_quality_module import calculate_fzi, calculate_phi_z, calculate_rqi
from petrophys.interpretation.clay_volume import vcl_from_gr
from petrophys.interpretation.electrical.rw.salinity_rw import rw_from_salinity
from petrophys.interpretation.permeability import timur
from petrophys.interpretation.permeability.coates_denoo import coates_denoo
from petrophys.interpretation.porosity.density_porosity import density_porosity
from petrophys.interpretation.porosity.sonic_porosity import raymer_hunt_gardner, wyllie_time_average
from petrophys.interpretation.saturation import archie, indonesia, simandoux
from petrophys.interpretation.temperature.temp_corrections import arps_equation
from petrophys.preprocessing import depth_match, find_log_depth_shift, shift_curves
from petrophys.preprocessing.quality.depth_match import _moved


class SaturationEquations(unittest.TestCase):
    def test_archie(self):
        # Sw = (a Rw / (phi^m Rt))^(1/n)
        self.assertAlmostEqual(archie(rt=20.0, rw=0.05, phi=0.2), 0.25, places=12)
        self.assertAlmostEqual(archie(rt=20.0, rw=0.05, phi=0.2, a=0.81), math.sqrt(0.81 * 0.05 / (0.04 * 20)), places=12)
        self.assertAlmostEqual(archie(rt=20.0, rw=0.05, phi=0.2, n=2.5), 0.0625 ** (1 / 2.5), places=12)

    def test_shaly_sand_models_reduce_to_archie_in_clean_rock(self):
        clean = archie(rt=20.0, rw=0.05, phi=0.2)
        self.assertAlmostEqual(simandoux(rt=20.0, rw=0.05, phi=0.2, vcl=0.0, rcl=2.0), clean, places=9)
        self.assertAlmostEqual(indonesia(rt=20.0, rw=0.05, phi=0.2, vcl=0.0, rcl=2.0), clean, places=9)

    def test_clay_conduction_lowers_sw(self):
        clean = archie(rt=20.0, rw=0.05, phi=0.2)
        self.assertLess(simandoux(rt=20.0, rw=0.05, phi=0.2, vcl=0.3, rcl=2.0), clean)
        self.assertLess(indonesia(rt=20.0, rw=0.05, phi=0.2, vcl=0.3, rcl=2.0), clean)


class Porosity(unittest.TestCase):
    def test_density_porosity(self):
        # (rho_ma - rho_b) / (rho_ma - rho_fl)
        self.assertAlmostEqual(density_porosity(2.32, rhob_matrix=2.65, rhob_fluid=1.0), 0.2, places=12)

    def test_sonic_porosity(self):
        # Wyllie: (dt - dt_ma) / (dt_fl - dt_ma); Raymer-Hunt-Gardner approximation: 0.625 (dt - dt_ma) / dt
        self.assertAlmostEqual(wyllie_time_average(88.8), 33.3 / 133.5, places=12)
        self.assertAlmostEqual(raymer_hunt_gardner(88.8, approximate=True), 0.625 * 33.3 / 88.8, places=12)


class ClayVolume(unittest.TestCase):
    def test_gamma_ray_index_and_larionov(self):
        np.testing.assert_allclose(vcl_from_gr(np.array([20.0, 60.0, 100.0]), gr_min=20, gr_max=100), [0.0, 0.5, 1.0])
        # Larionov (1969): older rocks 0.33 (2^(2 IGR) - 1), Tertiary 0.083 (2^(3.7 IGR) - 1)
        self.assertAlmostEqual(vcl_from_gr(60.0, 20, 100, method="larionov_older"), 0.33, places=12)
        self.assertAlmostEqual(vcl_from_gr(60.0, 20, 100, method="larionov_tertiary"), 0.083 * (2 ** 1.85 - 1), places=12)


class Permeability(unittest.TestCase):
    def test_coates_denoo(self):
        # k = 10000 phi^4 ((1 - Swi) / Swi)^2
        self.assertAlmostEqual(coates_denoo(0.25, 0.2), 625.0, places=9)

    def test_timur(self):
        # k = 0.136 (100 phi)^4.4 / (100 Swi)^2, porosity and Swi in percent
        self.assertAlmostEqual(timur(0.25, 0.2), 0.136 * 25 ** 4.4 / 20 ** 2, delta=1e-9 * 0.136 * 25 ** 4.4 / 400)

    def test_rock_quality_index_and_flow_zone_indicator(self):
        # RQI = 0.0314 sqrt(k / phi), phi_z = phi / (1 - phi), FZI = RQI / phi_z
        rqi = calculate_rqi(100.0, 0.2)
        self.assertAlmostEqual(rqi, 0.0314 * math.sqrt(500.0), places=12)
        self.assertAlmostEqual(calculate_phi_z(0.2), 0.25, places=12)
        self.assertAlmostEqual(calculate_fzi(rqi, 0.25), rqi / 0.25, places=12)

    def test_rock_without_effective_porosity_has_no_permeability(self):
        # Buckles: Swirr = BVWirr / PHIE, so Swirr is 1 and k is 0 where PHIE is 0, not undefined.
        from petrophys.interpretation.permeability.perm_module import _resolve_swirr_details

        well = pp.Well(name="sand over shale")
        well.depth = np.arange(2000.0, 2020.0, 0.5)
        well.depth_unit = "m"
        pay = np.arange(40) < 30
        phie = np.where(pay, 0.20, 0.0)
        phie[-1] = np.nan
        well.add_curve("PHIE", phie, "v/v")
        well.add_curve("SW", np.where(pay, 0.30, 1.0), "v/v")
        well.add_curve("RDEP", np.where(pay, 20.0, 2.0), "ohm.m")
        well.add_curve("RESFLAG", pay.astype(float), "")
        swirr, source, bvw_irr, _ = _resolve_swirr_details(well, phie)
        self.assertEqual(source, "buckles_bvw_irr")
        self.assertAlmostEqual(bvw_irr, 0.06, places=12)
        np.testing.assert_allclose(swirr[:30], 0.30)
        np.testing.assert_array_equal(swirr[30:-1], 1.0)
        np.testing.assert_array_equal(coates_denoo(phie, swirr)[30:-1], 0.0)
        self.assertTrue(np.isnan(swirr[-1]))  # no porosity value: no Swirr
        from petrophys.interpretation.permeability.perm_module import PermeabilityModule

        for method in ("coates", "timur", "wyllie_rose"):
            perm = PermeabilityModule(method=method).calculate(well).perm
            self.assertGreater(perm[0], 1.0)
            np.testing.assert_array_equal(perm[30:-1], 0.0)  # exactly 0, so a log-scale comparison leaves it out
            self.assertTrue(np.isnan(perm[-1]))


class RockNames(unittest.TestCase):
    def test_igneous_names_and_names_recording_no_lithology(self):
        from petrophys.interpretation.lithology.labels import lithology_group_for_label, records_no_lithology

        names = ("Extrusive", "INTRUSIVE", "Plutonic Rock", "Cinerite", "Volcanic Tuff")
        self.assertEqual([lithology_group_for_label(name) for name in names], ["igneous"] * 5)
        self.assertTrue(all(records_no_lithology(name) for name in ("NO_LITHOLOGY_DATA", "N/A", "none")))
        self.assertFalse(any(records_no_lithology(name) for name in ("Sandstone", "Gap", None)))


class IgneousRock(unittest.TestCase):
    """15/9-14 logs the Balder tuff (lithology codes of the igneous group) at 2404-2421 m."""

    def test_left_out_of_net_reservoir_unless_kept(self):
        well = pp.read(pp.sample("15_9-14"))
        codes = np.asarray(well["LITHOLOGY_GEOLINK"].data, dtype=float)
        igneous = np.isin(codes, (19, 20, 23, 24, 28))
        self.assertGreater(igneous.sum(), 50)

        default = pp.interpret(well)
        labels = default.well["NET_EXCLUSION"].metadata.custom["category_labels"]
        code = next(key for key, kind in labels.items() if kind == "igneous")
        exclusion = np.asarray(default.well["NET_EXCLUSION"].data, dtype=float)
        self.assertEqual(np.asarray(default.well["NET_RES"].data)[igneous].sum(), 0)
        self.assertGreater(np.count_nonzero(exclusion[igneous] == code), 50)
        self.assertGreater(np.asarray(default.well["NET_ROCK"].data)[igneous].sum(), 50)  # in net rock, like coal

        kept = pp.interpret(well, igneous_reservoir=True)
        self.assertNotIn("igneous", kept.well["NET_EXCLUSION"].metadata.custom["category_labels"].values())
        self.assertGreater(np.asarray(kept.well["NET_RES"].data)[igneous].sum(), 50)


class NmrPorosityUnits(unittest.TestCase):
    """A LAS with fractional NMR porosity: SDR 4 phi^4 T2lm^2 = 64 mD at 20 pu and 100 ms whatever the unit label."""

    @staticmethod
    def las(folder, unit):
        path = Path(folder) / "nmr.las"
        path.write_text(
            "~Version\nVERS. 2.0 :\nWRAP. NO :\n~Well\nSTRT.M 1000.0 :\nSTOP.M 1000.5 :\nSTEP.M 0.5 :\nNULL. -999.25 :\n"
            f"~Curve\nDEPT.M :\nMPHI.{unit} :\nMFFI.{unit} :\nMBVI.{unit} :\nT2LM.MS :\n"
            "~A\n1000.0 0.20 0.15 0.05 100\n1000.5 0.22 0.16 0.06 100\n", encoding="utf-8")
        return path

    def test_unlabelled_fraction_is_read_as_fraction(self):
        from petrophys.interpretation.nmr.nmr_data import NMRData

        with tempfile.TemporaryDirectory() as folder:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                labelled = NMRData.from_las(self.las(folder, "V/V"))
                stated = NMRData.from_las(self.las(folder, ""), porosity_unit="v/v")
                as_given = NMRData.from_las(self.las(folder, ""), porosity_unit="pu")
            with self.assertWarnsRegex(UserWarning, "read as v/v"):
                unlabelled = NMRData.from_las(self.las(folder, ""))
        for data in (labelled, stated, unlabelled):
            np.testing.assert_allclose(data.mphi, [20.0, 22.0])
            np.testing.assert_allclose(data.mffi, [15.0, 16.0])
            np.testing.assert_allclose(data.mbvi, [5.0, 6.0])
        np.testing.assert_allclose(as_given.mphi, [0.20, 0.22])


class LithologyNamesAndNetPay(unittest.TestCase):
    def test_granite_wash_is_clastic_and_basement_warns(self):
        import pandas as pd
        from petrophys.interpretation.lithology.labels import lithology_group_for_label

        self.assertEqual([lithology_group_for_label(name) for name in ("Granite Wash", "Lower Granite Wash", "Granite")],
                         ["clastic_coarse", "clastic_coarse", "igneous"])
        well = pp.read(pp.sample("cheal-1"))

        def run(rock, **settings):
            table = pd.DataFrame({"top": [float(well.depth[0])], "bottom": [float(well.depth[-1])], "lithology": [rock]})
            result = pp.interpret(well, lithology_intervals=table, **settings)
            pay = int(np.nansum(np.asarray(result.well["NET_PAY"].data, dtype=float)))
            return pay, [message for message in result.warnings if message.startswith("Igneous rock removed")]

        wash_pay, wash_warning = run("Granite Wash")
        basement_pay, basement_warning = run("Basement")
        kept_pay, kept_warning = run("Basement", igneous_reservoir=True)
        self.assertGreater(wash_pay, 0)
        self.assertEqual(wash_warning, [])
        self.assertEqual(basement_pay, 0)
        self.assertEqual(len(basement_warning), 1)
        self.assertIn("igneous_reservoir=True", basement_warning[0])
        self.assertGreater(kept_pay, 0)
        self.assertEqual(kept_warning, [])


class MudFiltrateTemperature(unittest.TestCase):
    def test_header_rmf_without_a_temperature_warns(self):
        # 30/6-5 gives RMF 0.08 ohm.m without RMFT, and filtrate chlorides that put that value near 187 degF.
        well = pp.read(pp.sample("30_6-5"))
        assumed = [m for m in pp.interpret(well, skip_steps=["permeability"]).warnings if m.startswith("Header RMF")]
        self.assertEqual(len(assumed), 1)
        self.assertIn("75 degF", assumed[0])
        self.assertIn("agree at about 187 degF", assumed[0])
        stated = pp.interpret(well, skip_steps=["permeability"], rmf_meas_temp="187 degF").warnings
        self.assertFalse([m for m in stated if m.startswith("Header RMF")])


class FormationWater(unittest.TestCase):
    def test_arps(self):
        # R2 = R1 (T1 + 6.77) / (T2 + 6.77) in degF; (T + 21.5) in degC
        self.assertAlmostEqual(arps_equation(0.1, 75.0, 200.0), 0.1 * 81.77 / 206.77, places=12)
        self.assertAlmostEqual(arps_equation(0.1, 25.0, 90.0, temp_unit="C"), 0.1 * 46.5 / 111.5, places=12)

    def test_brine_resistivity_from_salinity(self):
        # 35,000 ppm NaCl reads about 0.18 ohm.m at 75 degF on the Schlumberger Gen-9 chart.
        self.assertAlmostEqual(float(rw_from_salinity(35000.0, 75.0)), 0.18, delta=0.005)
        # Saltier water conducts better; hotter water too.
        self.assertLess(float(rw_from_salinity(200000.0, 75.0)), float(rw_from_salinity(35000.0, 75.0)))
        self.assertLess(float(rw_from_salinity(35000.0, 200.0)), float(rw_from_salinity(35000.0, 75.0)))


class SpWaterResistivity(unittest.TestCase):
    def test_equivalent_resistivities(self):
        # Bateman and Konen (1977): Rmfe = 0.85 Rmf above 0.1 ohm.m at 75 degF, Rwe = Rmfe / 10^(-SSP/K),
        # K = 61 + 0.133 T; Rw at 75 degF = (77 Rwe + 5) / (146 - 337 Rwe) to Rwe 0.12, else 10^(0.69 Rwe - 0.24) - 0.58.
        from petrophys.interpretation.electrical.rw import rw_from_ssp_bateman_konen as rw_sp

        k = 61.0 + 0.133 * 150.0
        rwe = 0.85 * 0.5 / 10 ** (50.0 / k)
        self.assertAlmostEqual(rw_sp(-50.0, 0.5, 75.0, 150.0), (77 * rwe + 5) / (146 - 337 * rwe) * 81.77 / 156.77, places=12)
        self.assertAlmostEqual(rw_sp(-50.0, 0.5, 75.0, 150.0), 0.060334, places=5)
        fresh = 0.85 * 0.5 / 10 ** (-20.0 / k)                                  # above 0.12: the other branch
        self.assertAlmostEqual(rw_sp(20.0, 0.5, 75.0, 150.0), (10 ** (0.69 * fresh - 0.24) - 0.58) * 81.77 / 156.77, places=12)
        salty = (146 * 0.05 - 5) / (337 * 0.05 + 77)                            # Rmf at most 0.1 ohm.m at 75 degF
        self.assertAlmostEqual(rw_sp(0.0, 0.05, 75.0, 75.0), (77 * salty + 5) / (146 - 337 * salty), places=12)
        self.assertAlmostEqual(rw_sp(0.0, 0.05, 75.0, 75.0), 0.05, places=12)   # no deflection: the filtrate itself
        self.assertAlmostEqual(rw_sp(-50.0, 0.5, 23.889, 65.556, "C"), rw_sp(-50.0, 0.5, 75.0, 150.0), places=5)
        self.assertTrue(np.isnan(rw_sp(-20.0, 0.03, 75.0, 150.0)))             # salt-saturated mud: outside the fit

    def test_sp_water_is_one_salinity_and_chooses_the_equation(self):
        # 15/9-14 has no Rw in its header: the SP gives a saline water, so the shaly sands take Simandoux.
        result = pp.interpret(pp.read(pp.sample("15_9-14")))
        rw, saturation = result.step("rw"), result.step("saturation")
        self.assertEqual(rw.method, "sp_clean_water")
        salinity = rw.parameters["salinity_ppm_estimated"]
        self.assertGreater(salinity, 20000.0)
        self.assertEqual(saturation.parameters["salinity_ppm"], salinity)
        self.assertEqual(saturation.parameters["sw_model"], "simandoux+archie")
        temperature = np.asarray(result.well["TEMP"].data, dtype=float)
        np.testing.assert_allclose(np.asarray(result.well["RW"].data, dtype=float),
                                   rw_from_salinity(salinity, temperature), rtol=1e-9)
        self.assertTrue(any("RMFT" in message or "Rw was estimated from the SP" in message for message in result.warnings))


class RwSourceOrder(unittest.TestCase):
    """An Rw you give beats a salinity you give, which beats the header's Rw (30/6-5: 0.07 at 230 degF)."""

    @classmethod
    def setUpClass(cls):
        cls.well = pp.read(pp.sample("30_6-5"))

    def median_rw(self, **settings):
        return float(np.nanmedian(pp.interpret(self.well, **settings).well["RW"].data))

    def test_order(self):
        header = self.median_rw()
        given = self.median_rw(rw=0.035, rw_meas_temp="230 degF", salinity_ppm=10000)
        salinity = self.median_rw(salinity_ppm=150000)
        # The header value at formation temperature; half of it when Rw is given at half.
        self.assertAlmostEqual(given / header, 0.5, places=6)
        # A salinity you give displaces the header Rw: 150,000 ppm is far saltier than 0.07 ohm.m at 230 degF.
        self.assertLess(salinity, 0.5 * header)


class CrossoverWithoutBadHole(unittest.TestCase):
    """CROSSOVER_FLAG needs no bad-hole flag; BAD_HOLE removes only the samples it marks."""

    def test_a_well_without_bad_hole_has_a_crossover_flag(self):
        from petrophys.evaluation.diagnostics.hydrocarbon_analysis import HydrocarbonAnalysis

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            well = pp.interpret(pp.sample("HW-3"), lithology_domain="carbonate", matrix_type="limestone").well
        # HW-3 has no CALI, BS or DRHO, so the run builds no BAD_HOLE.
        self.assertIsNone(well.get("BAD_HOLE"))
        flag = np.asarray(HydrocarbonAnalysis().analyze(well).derived_curves["CROSSOVER_FLAG"].data, dtype=float)
        # The porosity condition reads PHIE_CC, the file's PHIE_CC corrected to its core porosity.
        self.assertEqual((int(np.isfinite(flag).sum()), int(np.nansum(flag))), (431, 316))
        bad = np.zeros(well.n_samples)
        bad[flag == 1] = 1.0
        well.add_curve("BAD_HOLE", bad, "", "bad-hole flag")
        flag = np.asarray(HydrocarbonAnalysis().analyze(well).derived_curves["CROSSOVER_FLAG"].data, dtype=float)
        self.assertEqual(int(np.nansum(flag)), 0)


class CarbonateCoreRwaAndCoates(unittest.TestCase):
    """HW-3 as the costa_v2 profile runs it: core porosity (CPOR) and no core
    permeability, a limestone carbonate run with Swirr 0.05."""

    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.result = pp.interpret(
                pp.sample("HW-3"), lithology_domain="carbonate", matrix_type="limestone", swirr=0.05
            )
        cls.well = cls.result.well

    def test_input_phie_cc_is_corrected_to_core_porosity(self):
        fit, = self.result.step("core_correction").parameters["core_porosity_fits"]
        self.assertEqual(fit["input_curve"], "PHIE_CC_INPUT")
        self.assertEqual((round(fit["A"], 3), round(fit["B"], 3), fit["n_points"]), (0.882, 0.05, 325))
        source = np.asarray(self.well["PHIE_CC_INPUT"].data, dtype=float)
        corrected = np.asarray(self.well["PHIE_CC"].data, dtype=float)
        finite = np.isfinite(source)
        # Input porosity at or below 0.01 lies outside the fitted range and keeps its value.
        expected = np.where(source <= 0.01, source, np.clip(fit["A"] * source + fit["B"], 0.0, 0.5))
        np.testing.assert_allclose(corrected[finite], expected[finite])
        # No core permeability: the file's PERM_CC is used as it stands.
        self.assertIsNone(self.well.get("PERM_CC_INPUT"))
        file_perm = np.asarray(pp.read(pp.sample("HW-3"))["PERM_CC"].data, dtype=float)
        np.testing.assert_array_equal(np.asarray(self.well["PERM_CC"].data, dtype=float), file_perm)

    def test_rwa_is_written_without_a_water_resistivity(self):
        phi = np.asarray(self.well["PHIE_CC"].data, dtype=float)
        phi = np.where(np.isfinite(phi), phi, np.asarray(self.well["PHIE"].data, dtype=float))
        rt = np.asarray(self.well["RT"].data, dtype=float)
        rwa = np.asarray(self.well["RWA"].data, dtype=float)
        valid = np.isfinite(rt) & np.isfinite(phi) & (rt > 0) & (phi > 0)
        self.assertTrue(np.array_equal(np.isfinite(rwa), valid))
        # Archie a = 1 and m = 2.03 of the HW-3 header.
        np.testing.assert_allclose(rwa[valid], rt[valid] * phi[valid] ** 2.03)

    def test_the_rwa_check_names_the_curve_it_reads(self):
        rw = self.result.step("rw")
        self.assertIn("RWA", rw.output_curves)
        note = rw.parameter_notes["rwa_median_over_rw"]
        self.assertIn("over Rw (the RWA curve of this step)", note)
        self.assertNotIn("not written", note)

    def test_carbonate_coates_constant(self):
        from petrophys.interpretation.permeability.perm_module import (
            CARBONATE_COATES_COEFFICIENT,
            PermeabilityModule,
        )

        self.assertEqual(CARBONATE_COATES_COEFFICIENT, 15.0)
        metadata = self.result.step("permeability").parameters["empirical_method_metadata"]
        self.assertEqual(metadata["equation"], "15 * PHIE^4 * ((1 - SWIRR) / SWIRR)^2")
        # The equation reads the effective porosity of the run: PHIE_CC, else PHIE.
        phi = np.asarray(self.well["PHIE_CC"].data, dtype=float)
        phi = np.where(np.isfinite(phi), phi, np.asarray(self.well["PHIE"].data, dtype=float))
        perm = np.asarray(self.well["PERM"].data, dtype=float)
        finite = np.isfinite(perm) & (phi > 1e-3)
        np.testing.assert_allclose(perm[finite], coates_denoo(phi[finite], 0.05, a=15.0))
        # An ``a`` the user sets wins over the carbonate constant.
        module = PermeabilityModule(coates_coefficient=15.0, coefficients={"a": 50.0})
        self.assertEqual(module._coates_coefficients(), {"a": 50.0})

    def test_permeability_porosity_preference(self):
        from petrophys._internal.benchmark import historical_benchmark
        from petrophys.interpretation.permeability.perm_module import PermeabilityModule

        module = PermeabilityModule()
        self.assertEqual(module.porosity_curves, ["PHIE_CC", "PHIE", "PHIT"])
        # A core porosity correction is fitted on log porosity, never on PHIE_CC.
        self.assertEqual(module._log_porosity_curves(), ["PHIE", "PHIT"])
        with historical_benchmark():
            self.assertEqual(module.porosity_curves, ["PHIE", "PHIT"])
        self.assertEqual(PermeabilityModule(porosity_curves=["PHIT"]).porosity_curves, ["PHIT"])


class NoLithology(unittest.TestCase):
    """A sample with no mineral solution has no lithology: LITHO 0, named no_lithology."""

    def test_unsolved_carbonate_samples_have_no_lithology(self):
        from petrophys.interpretation.lithology.labels import NO_LITHOLOGY, records_no_lithology
        from petrophys.interpretation.lithology.lithology_module import LithologyModule

        self.assertEqual(NO_LITHOLOGY, "no_lithology")
        self.assertEqual(LithologyModule.LITHOLOGY_CODES[NO_LITHOLOGY], 0)
        self.assertTrue(records_no_lithology(NO_LITHOLOGY))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            well = pp.interpret(pp.sample("HW-9"), lithology_domain="carbonate").well
        litho = np.asarray(well["LITHO"].data, dtype=float)
        solved = np.isfinite(np.asarray(well["VCALC"].data, dtype=float))
        # HW-9: 50 of the 407 samples carry no logs, so the mineral solve has no solution there.
        self.assertEqual((int(solved.sum()), solved.size), (357, 407))
        self.assertTrue(np.all(litho[~solved] == 0))
        self.assertTrue(np.all(litho[solved] > 0))
        self.assertEqual(well["LITHO"].metadata.custom["category_labels"][0], NO_LITHOLOGY)

    def test_a_carbonate_run_is_the_mineral_solve_with_calcite_and_dolomite(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = pp.interpret(pp.sample("HW-4"), lithology_domain="carbonate")
        step, well = result.step("lithology"), result.well
        self.assertEqual(step.method, "multi_mineral_solver")
        self.assertEqual(step.parameters["minerals"], ["calcite", "dolomite"])
        volumes = {name: np.asarray(well[name].data, dtype=float) for name in ("VQUAR", "VCALC", "VDOLO", "VANHY")}
        # Every one of the 361 samples has logs, and each is solved as calcite and dolomite.
        self.assertEqual(int(np.isfinite(volumes["VCALC"]).sum()), 361)
        self.assertTrue(np.all(volumes["VQUAR"] == 0) and np.all(volumes["VANHY"] == 0))
        self.assertTrue(np.all(np.asarray(well["LITHO"].data, dtype=float) == 2))
        # One mineral solve: there is no field calibration to choose.
        with self.assertRaisesRegex(TypeError, "carbonate_calibration"):
            pp.interpret(pp.sample("HW-4"), lithology_domain="carbonate", carbonate_calibration="costa")

    def test_a_clastic_sample_without_density_has_no_lithology(self):
        from petrophys.interpretation.lithology.labels import NO_LITHOLOGY
        from petrophys.interpretation.lithology.lithology_module import LithologyModule

        name = LithologyModule(lithology="auto")._classify_sample(
            rhob=float("nan"), nphi=0.2, gr=40.0, dtc=float("nan"), vcl=0.1,
            v_quartz=0.6, v_calcite=0.0, v_dolomite=0.0, v_anhydrite=0.0)
        self.assertEqual(name, NO_LITHOLOGY)


class CarbonatePermeabilityWithoutCore(unittest.TestCase):
    """HW-3 carries core-corrected PERM_CC; without it a carbonate run warns that PERM has no core behind it."""

    @staticmethod
    def warned(well):
        result = pp.interpret(well, lithology="carbonate")
        return any("carbonate well is" in str(message) for message in result.warnings)

    def test_warns_only_without_core(self):
        well = pp.read(pp.sample("HW-3"))
        self.assertFalse(self.warned(well))
        for name in ("PERM_CC", "PHIE_CC"):
            well.remove_curve(name)
        self.assertTrue(self.warned(well))


class InputSaturation(unittest.TestCase):
    """HW-10 carries SW_INPUT: a run keeps it as SW where it has values, as it keeps PHIE_CC and PERM_CC."""

    @staticmethod
    def run_well(well, **options):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pp.interpret(well, lithology="carbonate", **options)

    def test_input_saturation_is_sw_where_given(self):
        result = self.run_well(pp.read(pp.sample("HW-10")))
        sw = np.asarray(result.well.get("SW").data, dtype=float)
        given = np.asarray(result.well.get("SW_INPUT").data, dtype=float)
        has = np.isfinite(given)
        self.assertGreater(int(has.sum()), 100)
        np.testing.assert_array_equal(sw[has], given[has])
        # The other depths are computed, and the curves that follow SW read the SW written.
        self.assertTrue(np.all(np.isfinite(sw[~has])))
        np.testing.assert_allclose(np.asarray(result.well.get("SXO").data, dtype=float)[has], given[has] ** 0.2)
        self.assertTrue(any("Input saturation SW_INPUT is used as SW" in str(message) for message in result.warnings))
        step = next(step for step in result.steps_executed if step.step == "saturation")
        self.assertEqual(step.parameters["source_sw_curve"], "SW_INPUT")
        self.assertEqual(step.parameters["source_sw_samples_used"], int(has.sum()))

    def test_switched_off_or_without_the_curve_sw_is_computed(self):
        well = pp.read(pp.sample("HW-10"))
        given = np.asarray(well.get("SW_INPUT").data, dtype=float)
        has = np.isfinite(given)
        off = self.run_well(pp.read(pp.sample("HW-10")), use_input_saturation=False)
        well.remove_curve("SW_INPUT")
        without = self.run_well(well)
        for result in (off, without):
            sw = np.asarray(result.well.get("SW").data, dtype=float)
            self.assertGreater(float(np.median(np.abs(sw[has] - given[has]))), 0.05)
            self.assertFalse(any("Input saturation" in str(message) for message in result.warnings))
        np.testing.assert_array_equal(np.asarray(off.well.get("SW").data, dtype=float),
                                      np.asarray(without.well.get("SW").data, dtype=float))

    def test_a_delivered_curve_named_sw_is_kept_as_sw_input(self):
        well = pp.read(pp.sample("HW-10"))
        given = np.asarray(well.get("SW_INPUT").data, dtype=float)
        has = np.isfinite(given)
        well.add_curve("SW", given, "v/v", "the file's saturation")
        well.remove_curve("SW_INPUT")
        result = self.run_well(well)
        np.testing.assert_array_equal(np.asarray(result.well.get("SW").data, dtype=float)[has], given[has])
        np.testing.assert_array_equal(np.asarray(result.well.get("SW_INPUT").data, dtype=float)[has], given[has])
        self.assertTrue(any("the SW curve the well was read with" in str(message) for message in result.warnings))
        self.assertEqual(result.step("saturation").parameters["source_sw_curve"], "SW_INPUT")

    def test_an_interpreted_well_fed_back_is_computed_again(self):
        well = pp.read(pp.sample("HW-10"))
        well.remove_curve("SW_INPUT")
        first = self.run_well(well)
        again = self.run_well(first.well, rw=0.02, rw_meas_temp="242 degF")
        self.assertIsNone(again.well.get("SW_INPUT"))
        self.assertFalse(any("Input saturation" in str(message) for message in again.warnings))
        # The second run's Rw acts: its SW is not the first run's.
        self.assertFalse(np.allclose(np.asarray(again.well.get("SW").data, dtype=float),
                                     np.asarray(first.well.get("SW").data, dtype=float), equal_nan=True))
        # So does an interpreted LAS read back, which carries the PP_VERSION parameter.
        with tempfile.TemporaryDirectory() as folder:
            first.to_las(Path(folder) / "interpreted.las")
            back = self.run_well(pp.read(Path(folder) / "interpreted.las"))
        self.assertIsNone(back.well.get("SW_INPUT"))


class DepthAlignment(unittest.TestCase):
    def well_with_lag(self, lag):
        rng = np.random.default_rng(0)
        depth = np.arange(1000.0, 1500.0, 0.5)
        signal = np.convolve(rng.normal(size=depth.size + 40), np.ones(9) / 9, mode="same")[:depth.size]
        well = pp.Well(name="synthetic")
        well.depth = depth
        well.depth_unit = "m"
        well.add_curve("NPHI", 0.25 + 0.05 * signal, "v/v")
        # Density mirrors neutron, recorded `lag` samples too deep.
        well.add_curve("RHOB", 2.45 - 0.2 * np.roll(signal, lag), "g/cc")
        return well

    def test_finds_and_removes_a_shift(self):
        well = self.well_with_lag(20)  # 10 m too deep
        found = find_log_depth_shift(well, "RHOB", "NPHI")
        self.assertAlmostEqual(found.shift, -10.0)
        self.assertLess(found.correlation, -0.95)
        self.assertTrue(found.off_depth)
        aligned = shift_curves(well, ["RHOB"], found.shift)
        self.assertAlmostEqual(find_log_depth_shift(aligned, "RHOB", "NPHI").shift, 0.0)
        np.testing.assert_array_equal(well["RHOB"].data[:5], self.well_with_lag(20)["RHOB"].data[:5])  # copy

    def test_curves_on_depth_are_left(self):
        found = find_log_depth_shift(self.well_with_lag(0), "RHOB", "NPHI")
        self.assertEqual(found.shift, 0.0)
        self.assertFalse(found.off_depth)


class DepthMatchVaryingShift(unittest.TestCase):
    """A second pass of the 30/6-5 gamma ray, spliced and stretched by known amounts, is matched back."""

    def test_splice_and_stretch_are_recovered(self):
        well = pp.read(pp.sample("30_6-5"))
        depth = np.asarray(well.depth, dtype=float)
        gr = np.asarray(well["GR"].data, dtype=float)
        # On depth above 2500 m, 1.5 m too deep below, and stretching to 2.5 m at the base.
        true = np.where(depth < 2500, 0.0, np.where(depth < 2800, -1.5, -1.5 - (depth - 2800) / (depth.max() - 2800)))
        noise = np.random.default_rng(1).normal(0.0, 3.0, depth.size)
        well.add_curve("GR_PASS2", _moved(depth, gr, -true) + noise, "API")
        well.add_curve("GR_SAME", gr + noise, "API")
        match = depth_match(well, "GR_PASS2", "GR")
        logged = np.isfinite(gr) & (depth > 600)
        error = np.abs(match.shift - true)[logged]
        step = float(np.median(np.diff(depth)))
        self.assertGreater(np.mean(error <= step + 1e-9), 0.85)   # within one sample at most depths
        self.assertLess(np.percentile(error, 95), 0.5)
        self.assertGreater(match.correlation_after, match.correlation_before)
        self.assertEqual(depth_match(well, "GR_SAME", "GR").max_shift, 0.0)  # on depth: left alone
        moved = shift_curves(well, ["GR_PASS2"], match)
        self.assertGreater(np.corrcoef(*[np.nan_to_num(v) for v in (moved["GR_PASS2"].data[logged], gr[logged])])[0, 1],
                           np.corrcoef(*[np.nan_to_num(v) for v in (well["GR_PASS2"].data[logged], gr[logged])])[0, 1])


class PlotObject(unittest.TestCase):
    def test_every_plot_saves_and_exposes_its_axes(self):
        chart = pp.bar_chart(["A", "B"], [3.0, 5.0])
        self.assertIs(chart.ax, chart.axes[0])
        with tempfile.TemporaryDirectory() as folder:
            chart.save(Path(folder) / "chart.png")
            self.assertTrue((Path(folder) / "chart.png").stat().st_size > 0)
        chart.close()

    def test_top_and_bottom_set_the_window(self):
        plot = pp.zone_flags_plot(pp.interpret(pp.read(pp.sample("HW-3"))), ["NET_PAY"], top=7850, bottom=7900)
        self.assertEqual(sorted(plot.ax.get_ylim()), [7850.0, 7900.0])
        plot.close()

    def test_histogram_legend_names_the_largest_of_many_datasets(self):
        rng = np.random.default_rng(0)
        layers = {f"L{index}": rng.normal(size=5 + index) for index in range(1, 31)}
        plot = pp.histograms(layers)
        labels = [text.get_text() for text in plot.ax.get_legend().get_texts()]
        self.assertEqual(labels, [f"L{index}" for index in range(11, 31)] + ["and 10 more"])
        self.assertEqual(len(plot.ax.containers), 30)  # every dataset is drawn
        plot.close()
        few = pp.histograms({"A": rng.normal(size=20), "B": rng.normal(size=30)})
        self.assertEqual([text.get_text() for text in few.ax.get_legend().get_texts()], ["A", "B"])
        few.close()

    def test_lithology_table_on_the_log_plot(self):
        import pandas as pd

        well = pp.read(pp.sample("15_9-14"))
        table = pd.DataFrame({
            "top_depth": [480.0, 600.0, 650.0, 700.0],
            "base_depth": [600.0, 650.0, 700.0, 800.0],
            "lithology": ["NO_LITHOLOGY_DATA", "SILT", "SHALY SANDSTONE", "LIMESTONE"],
        })
        plot = pp.plot(well, lithology=table, curves=["DTC"], top=480, bottom=800)
        legends = [axis.get_legend() for axis in plot.fig.axes if axis.get_legend() is not None]
        # With a rock outside the built-in names, every rock keeps the table's name; an
        # interval recording no lithology is left blank.
        self.assertEqual([text.get_text() for text in legends[0].get_texts()], ["SILT", "SHALY SANDSTONE", "LIMESTONE"])
        # A sonic slower than 140 us/ft is drawn again on the 240-140 us/ft backup scale.
        header = [text.get_text() for axis in plot.fig.axes for text in axis.texts]
        self.assertIn("backup", header)
        self.assertIn("240", header)
        plot.close()
        joined = pp.plot(well, lithology=table.assign(lithology=["shale", "sandstone", "shale", "sandstone"]),
                         curves=["DTC"], top=480, bottom=800)
        legends = [axis.get_legend() for axis in joined.fig.axes if axis.get_legend() is not None]
        names = [text.get_text() for text in legends[0].get_texts()]
        joined.close()
        self.assertEqual(names, ["Shale/Claystone", "Sandstone"])  # built-in names are listed by family


class SampleStatistics(unittest.TestCase):
    """Correlation, trends, class statistics, condition counts and outlier flags worked by hand."""

    def test_linear_regression_and_pearson(self):
        from petrophys.evaluation.summaries import linear_regression

        fit = linear_regression([1, 2, 3, 4, 5], [2, 4, 5, 4, 5])
        # sum dx*dy = 6, sum dx^2 = 10, sum dy^2 = 6
        self.assertEqual(fit["count"], 5)
        self.assertAlmostEqual(fit["slope"], 0.6, places=12)
        self.assertAlmostEqual(fit["intercept"], 2.2, places=12)
        self.assertAlmostEqual(fit["pearson_r"], 6 / math.sqrt(60), places=12)
        self.assertAlmostEqual(fit["r_squared"], 0.6, places=12)
        # log10 k = 10 phi - 1; the non-positive and NaN samples are left out
        log_fit = linear_regression([0.1, 0.2, 0.3, 0.25, np.nan], [1.0, 10.0, 100.0, 0.0, 5.0], log_y=True)
        self.assertEqual(log_fit["count"], 3)
        self.assertAlmostEqual(log_fit["slope"], 10.0, places=9)
        self.assertAlmostEqual(log_fit["intercept"], -1.0, places=9)
        self.assertIsNone(linear_regression([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))
        self.assertTrue(math.isnan(linear_regression([1.0, 2.0, 3.0], [4.0, 4.0, 4.0])["pearson_r"]))

    def test_class_statistics(self):
        from petrophys.evaluation.summaries import class_statistics

        stats = class_statistics([0.1, 0.3, 2.0, np.nan, 5.0], ["MESO", "MESO", "MEGA", "MEGA", None])
        self.assertEqual(list(stats), ["MESO", "MEGA"])
        self.assertAlmostEqual(stats["MESO"]["arithmetic_mean"], 0.2, places=12)
        self.assertEqual((stats["MEGA"]["samples"], stats["MEGA"]["count"]), (2, 1))

    def test_flagged_intervals(self):
        from petrophys.evaluation.summaries import flagged_intervals

        depth = [100.0, 100.5, 101.0, 105.0, 105.5, 106.0]
        runs = flagged_intervals([1, 1, 1, 1, 0, np.nan], depth)
        # the 4 ft step is a gap, so the run ends at 101.0; the NaN sample is not counted
        self.assertEqual(runs["intervals"], [[100.0, 101.0], [105.0, 105.0]])
        self.assertEqual((runs["count"], runs["samples"]), (4, 5))
        self.assertAlmostEqual(runs["fraction"], 0.8, places=12)
        self.assertAlmostEqual(runs["thickness"], 2.0, places=12)
        joint = flagged_intervals([1, 0, 1, 0, 0, 0], depth, of=[True, True, False, True, True, True])
        self.assertEqual((joint["count"], joint["samples"]), (1, 5))

    def test_sigma_outliers(self):
        from petrophys.preprocessing.quality import sigma_outliers

        # one value v among n zeros lies sqrt(n) population standard deviations from the mean
        self.assertEqual(sigma_outliers([0.0] * 10 + [1.0]).count, 1)
        self.assertEqual(sigma_outliers([0.0] * 8 + [1.0]).count, 0)
        flags = sigma_outliers([0.0] * 10 + [1.0, np.nan])
        self.assertTrue(math.isnan(flags.flag[-1]))
        self.assertEqual(flags.tested, 11)

    def test_hampel_outliers(self):
        from petrophys.preprocessing.quality.outliers import MAD_TO_SIGMA, hampel_outliers

        flags = hampel_outliers([10, 11, 12, 13, 50, 15, 16, 17, 18], window=5)
        # window 12, 13, 50, 15, 16: median 15, MAD 2
        self.assertEqual(flags.reference[4], 15.0)
        self.assertAlmostEqual(flags.limit[4], 3 * MAD_TO_SIGMA * 2, places=12)
        self.assertEqual(flags.flag.tolist(), [0, 0, 0, 0, 1, 0, 0, 0, 0])
        # across a data gap the window holds only its own side
        gapped = hampel_outliers([1.0, 1.0, 1.0, 9.0, 9.0, 9.0], [0, 1, 2, 50, 51, 52], window=5)
        self.assertEqual(gapped.count, 0)

    def test_moving_average_anomalies(self):
        from petrophys.preprocessing.quality import moving_average_anomalies

        flags = moving_average_anomalies([0, 0, 0, 0, 1, 0, 0, 0, 0], window=3, n_sigma=2.0)
        # departures 0, 0, -1/3, 2/3, -1/3, 0, 0: standard deviation sqrt(6/63)
        self.assertAlmostEqual(flags.limit[0], 2 * math.sqrt(6 / 63), places=12)
        self.assertEqual(flags.count, 1)
        self.assertEqual(flags.flag[4], 1.0)
        self.assertTrue(math.isnan(flags.flag[0]) and math.isnan(flags.flag[-1]))
        floor = moving_average_anomalies([0, 0, 0, 0, 1, 0, 0, 0, 0], window=3, min_deviation=0.7)
        self.assertEqual(floor.count, 0)


class CoreCurveNames(unittest.TestCase):
    """Core curves are found by the alias table and the user's mapping, as logs are."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.text = Path(pp.sample("HW-6")).read_text()

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def renamed(self, name, **read_options):
        """COSTA HW-6 with its core porosity curve CPOR under another name."""
        import re

        path = Path(self.folder.name) / f"HW-6_{name}.las"
        path.write_text(re.sub(r"^CPOR(\s*\.)", lambda m: name.ljust(4) + m.group(1), self.text, flags=re.M))
        return pp.read(path, **read_options)

    @staticmethod
    def fits_core_porosity(well):
        """True when the run fitted its core model: the input PHIE_CC is set aside."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return "PHIE_CC_INPUT" in pp.interpret(well).well.curves

    def test_each_alias_names_one_standard_curve(self):
        from petrophys.preprocessing.standardization.alias_map import ALIAS_MAP

        owners = {}
        for standard, names in ALIAS_MAP.items():
            for name in {standard, *names}:
                owners.setdefault(name.upper(), set()).add(standard)
        # SGR, CGR and HSGR are spectral curves that also stand in for GR.
        shared = {name: sorted(found) for name, found in owners.items()
                  if len(found) > 1 and name not in {"SGR", "CGR", "HSGR"}}
        self.assertEqual(shared, {})

    def test_core_porosity_names(self):
        for name in ("CPOR", "PHIC", "CORE_POR", "PHI_CORE", "CORE_POROSITY", "CPOR_AMB"):
            with self.subTest(name=name):
                self.assertTrue(self.fits_core_porosity(self.renamed(name)))
        # A porosity that does not say core is a log-derived curve.
        for name in ("POROSITY", "PHI"):
            with self.subTest(name=name):
                self.assertFalse(self.fits_core_porosity(self.renamed(name)))

    def test_user_mapping_places_a_core_curve(self):
        self.assertFalse(self.fits_core_porosity(self.renamed("LABPOR")))
        self.assertTrue(self.fits_core_porosity(self.renamed("LABPOR", curve_aliases={"LABPOR": "PHIC"})))
        # An alias stands for its standard name in a mapping, as RT does for RDEP.
        self.assertTrue(self.fits_core_porosity(self.renamed("LABPOR", curve_aliases={"LABPOR": "CPOR"})))

    def test_core_permeability_names(self):
        def fits_core_permeability(name):
            well = pp.read(pp.sample("HW-6"))
            well.add_curve(name, np.asarray(well["PERM_CC"].data, dtype=float), unit="mD")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return "PERM_CC_INPUT" in pp.interpret(well).well.curves

        for name in ("KH_CORE", "CORE_PERM", "KAIR", "KLINK"):
            with self.subTest(name=name):
                self.assertTrue(fits_core_permeability(name))
        # KH may be a log-derived curve or a permeability-thickness, and a
        # vertical permeability is never read as the horizontal one.
        for name in ("KH", "KV_CORE", "CKV"):
            with self.subTest(name=name):
                self.assertFalse(fits_core_permeability(name))

    def test_core_data_reads_the_alias_table(self):
        from petrophys.interpretation.core_analysis import core_data

        reference = core_data(pp.read(pp.sample("HW-6")))
        well = self.renamed("CORE_POR")
        np.testing.assert_array_equal(core_data(well).porosity, reference.porosity)
        mapped = self.renamed("LABPOR", curve_aliases={"LABPOR": "PHIC"})
        np.testing.assert_array_equal(core_data(mapped).porosity, reference.porosity)
        # Named curves are read as given: the well has no curve PHIC.
        with self.assertRaises(ValueError):
            core_data(well, porosity_curves=["PHIC"])

    def test_context_profiles_keep_their_core_names(self):
        from petrophys._internal.benchmark import historical_benchmark, regular_package
        from petrophys.preprocessing.standardization.alias_map import (
            get_aliases, get_standard_mnemonic, standard_names,
        )

        self.assertEqual(get_standard_mnemonic("CORE_POR"), "PHIC")
        self.assertEqual(get_standard_mnemonic("CSW"), "SWC")
        self.assertIn("PHIC", standard_names())
        for gate in (historical_benchmark, regular_package):
            with self.subTest(gate=gate.__name__), gate():
                for name in ("CORE_POR", "CPOR", "KAIR", "CGD", "CSW", "PHIC:1"):
                    self.assertEqual(get_standard_mnemonic(name), name)
                self.assertEqual(get_aliases("PHIC"), [])
                self.assertEqual(get_aliases("SWC"), ["SW_CORE", "CORE_SW"])
                self.assertFalse({"PHIC", "KH_CORE", "KV_CORE", "GDEN"} & set(standard_names()))
        with regular_package():
            self.assertFalse(self.fits_core_porosity(self.renamed("CORE_POR")))
            self.assertTrue(self.fits_core_porosity(self.renamed("CPOR")))


if __name__ == "__main__":
    unittest.main()
