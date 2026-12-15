"""Source-rock, brittleness, pore-pressure, AVO and mercury-injection tools against worked values."""

import unittest
import warnings

import _support  # noqa: F401  (puts src/ on the import path)
import numpy as np

import petrophys as pp
from petrophys.interpretation.geochemistry import (
    classify_source_rock,
    delta_log_r,
    fit_lom,
    fit_toc_density,
    fit_toc_uranium,
    source_rock_from_well,
    toc_from_delta_log_r,
    toc_from_uranium,
    toc_schmoker,
)
from petrophys.interpretation.pore_pressure import (
    bowers_effective_stress,
    bowers_pore_pressure,
    fit_bowers,
    fracture_pressure,
    stress_ratio_from_leak_off,
    stress_ratio_from_poisson,
)
from petrophys.interpretation.rock_physics import (
    aki_richards,
    avo_class,
    avo_intercept_gradient,
    brittleness_from_well,
    elastic_properties,
    lame_parameters,
    mineral_brittleness,
    rickman_brittleness,
    ricker_wavelet,
    shuey,
    synthetic_from_well,
    zoeppritz_pp,
)
from petrophys.interpretation.saturation.height import (
    burdine_relative_permeability,
    capillary_pressure_from_thomeer,
    fit_pore_throat_modes,
    fit_thomeer,
    pore_throat_distribution,
    pore_throat_radius,
    purcell_permeability,
    read_capillary_pressure,
    swanson_permeability,
    thomeer_bulk_volume,
    thomeer_permeability,
)


class SourceRock(unittest.TestCase):
    def test_delta_log_r_and_toc(self):
        # Resistivity 15 on a 2.5 ohm.m baseline, sonic 105 on 90 us/ft: 0.778 + 0.02 * 15 decades.
        separation = delta_log_r(15.0, 105.0, 2.5, 90.0)
        self.assertAlmostEqual(float(separation), np.log10(6.0) + 0.3, places=12)
        self.assertAlmostEqual(float(delta_log_r(15.0, 2.34, 2.5, 2.50, kind="density")), np.log10(6.0) + 0.4, places=12)
        self.assertAlmostEqual(float(delta_log_r(15.0, 0.32, 2.5, 0.27, kind="neutron")), np.log10(6.0) + 0.2, places=12)
        self.assertAlmostEqual(float(toc_from_delta_log_r(separation, 10.0)), 1.0781512503836436 * 10 ** 0.609, places=10)
        # One LOM unit changes TOC by 10**0.1688.
        ratio = toc_from_delta_log_r(separation, 9.0) / toc_from_delta_log_r(separation, 10.0)
        self.assertAlmostEqual(float(ratio), 10 ** 0.1688, places=10)
        self.assertEqual(float(toc_from_delta_log_r(-0.2, 10.0)), 0.0)
        self.assertAlmostEqual(float(toc_from_delta_log_r(-0.2, 10.0, toc_background=0.8)), 0.8)

    def test_fit_lom_recovers_the_maturity(self):
        separation = np.array([0.2, 0.5, 1.0, 1.5])
        lom, rms = fit_lom(separation, toc_from_delta_log_r(separation, 9.3))
        self.assertAlmostEqual(lom, 9.3, places=9)
        self.assertAlmostEqual(rms, 0.0, places=9)
        lom, _ = fit_lom(separation, toc_from_delta_log_r(separation, 11.0, toc_background=0.8), toc_background=0.8)
        self.assertAlmostEqual(lom, 11.0, places=9)

    def test_density_and_uranium_lines(self):
        self.assertAlmostEqual(float(toc_schmoker(2.5)), 154.497 / 2.5 - 57.261)
        self.assertEqual(float(toc_schmoker(2.75)), 0.0)                 # denser than the zero-TOC density
        rhob = np.array([2.3, 2.4, 2.5, 2.6])
        a, b, rms = fit_toc_density(rhob, 120.0 / rhob - 43.0)
        self.assertAlmostEqual(a, 120.0, places=6)
        self.assertAlmostEqual(b, 43.0, places=6)
        self.assertLess(rms, 1e-9)
        uranium = np.array([2.0, 10.0, 25.0, 40.0])
        slope, intercept, rms = fit_toc_uranium(uranium, 0.13 * uranium + 1.4)
        self.assertAlmostEqual(slope, 0.13, places=9)
        self.assertAlmostEqual(intercept, 1.4, places=9)
        np.testing.assert_allclose(toc_from_uranium(uranium, slope=slope, intercept=intercept), 0.13 * uranium + 1.4)

    def test_classes(self):
        labels = classify_source_rock([0.2, 0.5, 0.99, 1.0, 2.0, 3.9, 4.0, np.nan])
        self.assertEqual(list(labels), ["poor", "fair", "fair", "good", "very good", "very good", "excellent", ""])

    def test_marcellus_well_against_core(self):
        import pandas as pd

        well = pp.read(pp.sample("marcellus"))
        core = pd.read_csv(pp.sample("marcellus_core"))
        depth = core["Depth_ft"].to_numpy() + 7.5                      # core to log depth
        toc = core["TOC_wt%"].to_numpy()
        self.assertEqual(len(core), 93)
        rhob = np.interp(depth, well.depth, well["RHOZ"].data)
        a, b, rms = fit_toc_density(rhob, toc)
        self.assertLess(rms, 0.9)
        self.assertGreater(np.corrcoef(toc_schmoker(rhob, a=a, b=b), toc)[0, 1], 0.7)
        uranium = np.interp(depth, well.depth, well["HURA"].data)
        slope, intercept, rms = fit_toc_uranium(uranium, toc)
        self.assertLess(rms, 0.9)
        self.assertGreater(slope, 0.0)
        # The well's curves by the alias tables: the inversion's true resistivity, DT, RHOZ.
        result = source_rock_from_well(well, lom=10, baseline=(8380, 8460), toc_background=0.8)
        self.assertEqual((result.rt_curve, result.porosity_curve), ("RT_HRLT", "DT"))
        self.assertAlmostEqual(result.rt_baseline, 74.6, delta=0.5)
        by_name = source_rock_from_well(well, lom=10, baseline=(8380, 8460), rt_curve="RLA5", kind="density")
        self.assertEqual((by_name.rt_curve, by_name.porosity_curve), ("RLA5", "RHOZ"))
        self.assertAlmostEqual(by_name.rt_baseline, 70.8, delta=0.5)
        standard = source_rock_from_well(well, lom=10, baseline=(8380, 8460), rt_curve="RDEP", porosity_curve="DTC")
        self.assertEqual((standard.rt_curve, standard.porosity_curve), ("RT_HRLT", "DT"))
        with self.assertRaises(ValueError):
            source_rock_from_well(well, lom=10, baseline=(8380, 8460), rt_curve="NOPE")
        self.assertGreater(np.nanmedian(result.at(depth)["delta_log_r"]), 0.1)     # the source rock separates
        with self.assertRaises(ValueError):
            source_rock_from_well(well, lom=10)                         # no baseline
        with self.assertWarns(UserWarning):
            source_rock_from_well(well, lom=14, baseline=(8380, 8460), rt_curve="RT_HRLT")


class CurveLookup(unittest.TestCase):
    def test_standard_names_on_a_well(self):
        from petrophys._internal.curve_lookup import find_well_curve

        well = pp.read(pp.sample("marcellus"))
        found = {name: find_well_curve(well, name) for name in ("RDEP", "RXO", "DTC", "RHOB", "RLA5", "DTS", "NOPE")}
        self.assertEqual(found, {"RDEP": "RT_HRLT", "RXO": "RXO_HRLT", "DTC": "DT", "RHOB": "RHOZ", "RLA5": "RLA5",
                                 "DTS": None, "NOPE": None})
        # The user's curve-name mapping outranks the alias tables.
        mapped = pp.read(pp.sample("marcellus"), curve_aliases={"RLA3": "RDEP"})
        self.assertEqual(find_well_curve(mapped, "RDEP"), "RLA3")
        self.assertIsNone(find_well_curve(mapped, "RMED"))
        # A curve without a finite sample is passed over.
        well["RT_HRLT"].data[:] = np.nan
        self.assertEqual(find_well_curve(well, "RDEP"), "RLA5")

    def test_tools_read_vendor_names(self):
        well = pp.read(pp.sample("marcellus"))
        synthetic = synthetic_from_well(well, top=8400, bottom=8800)       # RHOB is RHOZ, DTC is DT
        self.assertEqual(synthetic.traces.shape[1], 1)
        with self.assertRaisesRegex(ValueError, "shear"):
            brittleness_from_well(well)

    def test_tools_convert_units(self):
        from petrophys.exceptions import DataQualityWarning

        settings = dict(lom=10, baseline=(8380, 8460), toc_background=0.8)
        well = pp.read(pp.sample("marcellus"))
        relabelled = pp.read(pp.sample("marcellus"))
        for name, factor, unit in (("DT", 3.28084, "us/m"), ("RHOZ", 1000.0, "kg/m3"), ("NPHI", 100.0, "%")):
            relabelled[name].data = relabelled[name].data * factor
            relabelled[name].unit = unit
        relabelled["RT_HRLT"].data = 1000.0 / relabelled["RT_HRLT"].data       # conductivity
        relabelled["RT_HRLT"].unit = "mmho/m"
        for kind in ("sonic", "density", "neutron"):
            expected = source_rock_from_well(well, kind=kind, **settings)
            with self.assertWarnsRegex(DataQualityWarning, "conductivity"):
                converted = source_rock_from_well(relabelled, kind=kind, **settings)
            self.assertAlmostEqual(converted.rt_baseline, expected.rt_baseline, places=3)
            self.assertAlmostEqual(converted.porosity_baseline, expected.porosity_baseline, places=3)
            np.testing.assert_allclose(converted.toc, expected.toc, rtol=1e-4, atol=1e-4, equal_nan=True)
        self.assertEqual(relabelled["DT"].unit, "us/m")                        # the well keeps its curves
        # A resistivity in a unit with no conversion is refused; another log is used as it is, with a warning.
        relabelled["RT_HRLT"].unit = "furlong"
        with self.assertRaisesRegex(ValueError, "cannot be converted"):
            source_rock_from_well(relabelled, **settings)
        unknown = pp.read(pp.sample("marcellus"))
        unknown["DT"].unit = "furlong"
        with self.assertWarnsRegex(DataQualityWarning, "unconverted"):
            source_rock_from_well(unknown, **settings)

        north_sea = pp.read(pp.sample("35_11-10"))
        metric = pp.read(pp.sample("35_11-10"))
        for name, factor, unit in (("DTC", 3.28084, "us/m"), ("DTS", 3.28084, "us/m"), ("RHOB", 1000.0, "kg/m3")):
            metric[name].data = metric[name].data * factor
            metric[name].unit = unit
        np.testing.assert_allclose(brittleness_from_well(metric).brittleness,
                                   brittleness_from_well(north_sea).brittleness, rtol=1e-4, atol=1e-5, equal_nan=True)
        angles = dict(angles=(0, 20), top=2200, bottom=2450)
        np.testing.assert_allclose(synthetic_from_well(metric, **angles).traces,
                                   synthetic_from_well(north_sea, **angles).traces, rtol=1e-3, atol=1e-5)


class Brittleness(unittest.TestCase):
    def test_rickman_from_sonic_and_density(self):
        elastic = elastic_properties(2.48, 78.0, 128.0)
        self.assertAlmostEqual(float(elastic.young_mod_gpa), 33.88, places=2)
        self.assertAlmostEqual(float(elastic.poisson_ratio), 0.2047, places=4)
        index = rickman_brittleness(elastic.young_mod_gpa, elastic.poisson_ratio)
        self.assertAlmostEqual(float(index), 0.670, places=3)
        self.assertEqual(float(rickman_brittleness(100.0, 0.05)), 1.0)   # limited to 0-1
        self.assertEqual(float(rickman_brittleness(2.0, 0.45)), 0.0)

    def test_mineral_indices(self):
        rock = dict(quartz=45, clay=26, calcite=12, dolomite=3, feldspar=6, toc=5)
        self.assertAlmostEqual(mineral_brittleness(**rock, method="jarvie"), 45 / 86)
        self.assertAlmostEqual(mineral_brittleness(**rock, method="wang_gale"), 48 / 91)
        self.assertAlmostEqual(mineral_brittleness(**rock, method="jin"), 66 / 97)
        with self.assertRaises(ValueError):
            mineral_brittleness(45, 26, method="rickman")

    def test_lame_parameters(self):
        lame = lame_parameters(2.48, 78.0, 128.0)
        self.assertAlmostEqual(lame.mu_rho, 34.87, places=2)
        self.assertAlmostEqual(lame.lambda_rho, 24.17, places=2)
        self.assertAlmostEqual(lame.mu_over_lambda, 1.443, places=3)

    def test_well_with_shear_sonic(self):
        well = pp.read(pp.sample("35_11-10"))
        result = brittleness_from_well(well, add_curves=True)
        self.assertGreater(int(np.isfinite(result.brittleness).sum()), 10000)
        self.assertTrue(0.0 <= np.nanmin(result.brittleness) and np.nanmax(result.brittleness) <= 1.0)
        for name in ("YME", "PR", "BRIT", "LAMBDA_RHO", "MU_RHO"):
            self.assertIsNotNone(well.get(name))
        with self.assertRaises(ValueError):
            brittleness_from_well(pp.read(pp.sample("marcellus")), density_curve="RHOZ")   # no shear sonic


class PorePressure(unittest.TestCase):
    def test_bowers_loading_and_unloading(self):
        stress = np.array([500.0, 1000.0, 2000.0, 3000.0, 4000.0, 6000.0])     # psi
        slowness = 1.0e6 / (5000.0 + 4.4567 * stress ** 0.8168)
        np.testing.assert_allclose(bowers_effective_stress(slowness, a=4.4567, b=0.8168, pressure_unit="psi"), stress)
        a, b, rms = fit_bowers(slowness, stress, pressure_unit="psi")
        self.assertAlmostEqual(a, 4.4567, places=6)
        self.assertAlmostEqual(b, 0.8168, places=6)
        self.assertLess(rms, 1e-6)
        # Unloading: slower than the onset velocity, the effective stress is lower than the loading curve gives.
        kwargs = dict(a=4.4567, b=0.8168, pressure_unit="psi")
        loading = bowers_effective_stress(1.0e6 / 9000.0, **kwargs)
        unloading = bowers_effective_stress(1.0e6 / 9000.0, v_max_ft_s=10500.0, u=3.13, **kwargs)
        stress_max = ((10500.0 - 5000.0) / 4.4567) ** (1 / 0.8168)
        self.assertAlmostEqual(float(unloading), stress_max * (float(loading) / stress_max) ** 3.13, places=6)
        self.assertLess(float(unloading), float(loading))
        pressure = bowers_pore_pressure(8000.0, 1.0e6 / 9000.0, **kwargs)
        self.assertAlmostEqual(float(pressure), 8000.0 - float(loading), places=6)
        with self.assertRaises(ValueError):
            bowers_effective_stress(100.0, a=4.4567, b=0.8168, u=3.13)   # the onset velocity is missing
        # A normally compacted profile on the loading curve: hydrostatic at every depth. The unloading curve
        # applies inside the reversal only, so the slower shale above the onset keeps its loading-curve pressure.
        depth = np.linspace(2000.0, 12000.0, 11)                                # ft; overburden 1 psi/ft
        velocity = 5000.0 + 4.4567 * (depth * 0.535) ** 0.8168
        below = depth > depth[7]
        pressure = bowers_pore_pressure(depth, 1.0e6 / velocity, v_max_ft_s=velocity[7], u=3.13, unloading=below, **kwargs)
        np.testing.assert_allclose(pressure / depth, 0.465, rtol=1e-9)
        reversal = velocity.copy()
        reversal[8:] = velocity[7] - 800.0                                      # the velocity drops below the onset
        pressure = bowers_pore_pressure(depth, 1.0e6 / reversal, v_max_ft_s=velocity[7], u=3.13, unloading=below, **kwargs)
        np.testing.assert_allclose(pressure[:8] / depth[:8], 0.465, rtol=1e-9)
        self.assertTrue((pressure[8:] / depth[8:] > 0.6).all())
        with self.assertRaisesRegex(ValueError, "velocity reversal"):
            bowers_pore_pressure(depth, 1.0e6 / reversal, v_max_ft_s=velocity[7], u=3.13, **kwargs)   # which samples?

    def test_fracture_pressure(self):
        self.assertAlmostEqual(stress_ratio_from_poisson(0.25), 1.0 / 3.0)
        self.assertAlmostEqual(fracture_pressure(500.0, 250.0, poisson_ratio=0.25), 250.0 + 250.0 / 3.0)
        self.assertAlmostEqual(fracture_pressure(500.0, 250.0, stress_ratio=0.5), 375.0)
        self.assertAlmostEqual(stress_ratio_from_leak_off(400.0, 500.0, 250.0), 0.6)
        with self.assertRaises(ValueError):
            fracture_pressure(500.0, 250.0)


class Reflectivity(unittest.TestCase):
    shale = (3048.0, 1244.0, 2.40)
    gas_sand = (2438.0, 1625.0, 2.14)

    def test_normal_incidence_is_the_impedance_contrast(self):
        z1, z2 = self.shale[0] * self.shale[2], self.gas_sand[0] * self.gas_sand[2]
        self.assertAlmostEqual(zoeppritz_pp(*self.shale, *self.gas_sand, 0.0), (z2 - z1) / (z2 + z1), places=12)
        self.assertEqual(zoeppritz_pp(*self.shale, *self.shale, 30.0), 0.0)

    def test_approximations_agree_for_a_small_contrast(self):
        upper, lower = (3000.0, 1500.0, 2.30), (3060.0, 1540.0, 2.32)
        angles = np.array([0.0, 10.0, 20.0, 30.0])
        exact = zoeppritz_pp(*upper, *lower, angles)
        np.testing.assert_allclose(aki_richards(*upper, *lower, angles), exact, atol=5e-5)
        np.testing.assert_allclose(shuey(*upper, *lower, angles), aki_richards(*upper, *lower, angles), atol=1e-12)
        intercept, gradient = avo_intercept_gradient(*upper, *lower)
        np.testing.assert_allclose(shuey(*upper, *lower, angles, terms=2),
                                   intercept + gradient * np.sin(np.radians(angles)) ** 2, atol=1e-12)

    def test_gas_sand_class(self):
        intercept, gradient = avo_intercept_gradient(*self.shale, *self.gas_sand)
        self.assertEqual(avo_class(intercept, gradient), "III")
        self.assertEqual(list(avo_class([0.1, 0.0, -0.1, -0.1, 0.1], [-0.2, -0.2, -0.2, 0.1, 0.1])),
                         ["I", "II", "III", "IV", ""])

    def test_ricker_wavelet(self):
        time, amplitude = ricker_wavelet(30.0)
        self.assertEqual(amplitude.size % 2, 1)
        self.assertEqual(float(time[np.argmax(amplitude)]), 0.0)
        self.assertEqual(float(amplitude.max()), 1.0)
        self.assertAlmostEqual(float(amplitude.sum()), 0.0, places=4)    # no zero-frequency energy
        with self.assertRaises(ValueError):
            ricker_wavelet(300.0, dt_s=0.004)

    def test_synthetic_of_a_well(self):
        well = pp.read(pp.sample("35_11-10"))
        synthetic = synthetic_from_well(well, angles=(0, 15, 30), frequency_hz=30)
        self.assertEqual(synthetic.traces.shape, (synthetic.time.size, 3))
        self.assertAlmostEqual(float(synthetic.time[1] - synthetic.time[0]), 0.002)
        # The two-way time equals twice the integrated sonic over the interval.
        valid = np.isfinite(well["DTC"].data) & np.isfinite(well["RHOB"].data) & np.isfinite(well["DTS"].data)
        depth, slowness = well.depth[valid], well["DTC"].data[valid]
        seconds_per_m = slowness * 1.0e-6 / 0.3048
        expected = 2.0 * float(np.sum(0.5 * (seconds_per_m[1:] + seconds_per_m[:-1]) * np.diff(depth)))
        self.assertAlmostEqual(float(np.nanmax(synthetic.time_at_depth)), expected, delta=0.01 * expected)
        self.assertTrue(np.all(np.abs(synthetic.reflectivity) < 1.0))
        self.assertTrue(np.all(np.diff(synthetic.depth_at_time) > 0))
        with self.assertRaises(ValueError):
            synthetic_from_well(pp.read(pp.sample("marcellus")), angles=(0, 20), density_curve="RHOZ")
        # An interval shorter in two-way time than the wavelet (51 samples at 30 Hz): one trace sample per
        # time sample, equal to the whole-well trace there away from the window's ends, and the plot draws.
        whole = synthetic_from_well(well, frequency_hz=30)
        short = synthetic_from_well(well, top=2250, bottom=2400, frequency_hz=30)
        self.assertLess(short.time.size, 51)
        self.assertEqual(short.traces.shape, (short.time.size, 1))
        self.assertEqual(short.reflectivity.shape, short.traces.shape)
        short.plot().close()
        self.assertEqual(whole.traces.shape, (whole.time.size, 1))
        with self.assertRaisesRegex(ValueError, "dt_s"):
            synthetic_from_well(well, dt_s=0.0)

    def test_eaton_reads_density_by_name_and_unit(self):
        from petrophys.interpretation.pore_pressure import eaton_from_well, fit_normal_compaction_trend

        def pressure(change=None):
            well = pp.read(pp.sample("35_11-10"))
            if change:
                change(well)
            depth, dtc, gr = (np.asarray(v, dtype=float) for v in (well.depth, well["DTC"].data, well["GR"].data))
            shale = (gr > 90) & np.isfinite(dtc)
            trend = fit_normal_compaction_trend(depth, dtc, kind="sonic", mask=shale, mudline=380)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return eaton_from_well(well, trend, vertical=True, water_depth=355, air_gap=25,
                                       density_above_log=1.95, shale=shale).pore_pressure

        def in_kg_m3(well):
            curve = well["RHOB"]
            curve._data = np.asarray(curve.data, dtype=float) * 1000.0
            curve.unit = "kg/m3"

        def as_rhoz(well):
            curve = well["RHOB"]
            well.add_curve("RHOZ", np.asarray(curve.data, dtype=float), curve.unit)
            well.remove_curve("RHOB")

        def mislabelled(well):
            curve = well["RHOB"]
            curve._data = np.asarray(curve.data, dtype=float) * 1000.0      # kg/m3 values under the g/cm3 label

        reference = pressure()
        np.testing.assert_allclose(pressure(in_kg_m3), reference, equal_nan=True)
        np.testing.assert_allclose(pressure(as_rhoz), reference, equal_nan=True)
        with self.assertRaisesRegex(ValueError, "not a bulk density"):
            pressure(mislabelled)


class MercuryInjection(unittest.TestCase):
    def test_pore_throat_radius(self):
        self.assertAlmostEqual(pore_throat_radius(1.0), 106.66, places=2)   # air-mercury, microns at 1 psi
        np.testing.assert_allclose(pore_throat_radius(np.array([10.0, 100.0])), [10.666, 1.0666], rtol=1e-4)

    def test_purcell_single_tube_size(self):
        # All throats of radius r: k = F * phi * r**2 / 8.
        radius = 5.0e-6
        pressure = 2 * 0.48 * abs(np.cos(np.radians(140.0))) / radius / 6894.757293
        steps = pressure * np.array([0.9999, 1.0, 1.0, 1.0, 1.0, 1.0001])
        permeability = purcell_permeability(steps, [1.0, 0.8, 0.6, 0.4, 0.2, 0.0], 0.2, lithology_factor=1.0)
        self.assertAlmostEqual(permeability, 0.2 * radius ** 2 / 8 / 9.869233e-16, delta=0.5)

    def test_swanson_apex(self):
        pressure = np.array([10.0, 20.0, 40.0, 80.0, 160.0, 320.0])
        saturation = np.array([1.0, 0.9, 0.5, 0.3, 0.2, 0.15])
        apex = np.max(100 * 0.2 * (1 - saturation) / pressure)
        self.assertAlmostEqual(swanson_permeability(pressure, saturation, 0.2), 399.0 * apex ** 1.691)
        self.assertAlmostEqual(swanson_permeability(pressure, saturation, 0.2, fluid="brine"), 355.0 * apex ** 2.005)

    def test_burdine_matches_brooks_corey(self):
        # Pc = Pd * S***(-1/lam) gives krw = S***((2 + 3 lam) / lam), krnw = (1 - S*)**2 (1 - S***((2 + lam) / lam)).
        lam, swirr = 2.0, 0.2
        normalised = np.linspace(1e-4, 1.0, 4000)
        curve = burdine_relative_permeability(10.0 * normalised ** (-1.0 / lam), swirr + normalised * (1 - swirr),
                                              swirr=swirr, n_points=6)
        s = (curve.sw - swirr) / (1 - swirr)
        np.testing.assert_allclose(curve.krw, s ** ((2 + 3 * lam) / lam), atol=2e-4)
        np.testing.assert_allclose(curve.krnw, (1 - s) ** 2 * (1 - s ** ((2 + lam) / lam)), atol=2e-4)

    def test_costa_plugs(self):
        data = read_capillary_pressure(pp.sample("costa_core_pc"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimates = data.permeability_estimates()
        self.assertEqual(len(estimates), 110)
        ratio = np.log10(estimates["SWANSON"] / estimates["PERMEABILITY"])
        self.assertLess(abs(float(ratio.median())), 0.15)                 # Swanson is unbiased on these plugs
        self.assertGreater(float((ratio.abs() < np.log10(3)).mean()), 0.7)
        group = data.table[data.table["SAMPLE"] == estimates.index[10]]
        radius, density = pore_throat_distribution(group["PC"], group["SW"])
        entered = float(np.sum(density[:-1] * -np.diff(np.log10(radius))))
        self.assertAlmostEqual(entered, 1.0 - float(group["SW"].min()), delta=0.02)
        modes = fit_pore_throat_modes(group["PC"], group["SW"], n_modes=2)
        self.assertEqual(len(modes.table), 2)
        self.assertLessEqual(float(modes.table["FRACTION"].sum()), 1.0 + 1e-6)
        self.assertLess(modes.rms, 0.05)


class Thomeer(unittest.TestCase):
    def test_hyperbola_and_permeability(self):
        # One system: BV = BV_inf * exp(-G / log10(Pc / Pd)); two systems add.
        volume = thomeer_bulk_volume([1.0, 10.0, 100.0, 1000.0], [5.0, 200.0], [0.3, 0.2], [15.0, 5.0])
        expected = [0.0, 15 * np.exp(-0.3 / np.log10(2.0)), 15 * np.exp(-0.3 / np.log10(20.0)),
                    15 * np.exp(-0.3 / np.log10(200.0)) + 5 * np.exp(-0.2 / np.log10(5.0))]
        np.testing.assert_allclose(volume, expected, rtol=1e-12)
        np.testing.assert_allclose(thomeer_bulk_volume([10.0, 100.0], 5.0, 0.3, 15.0), expected[1:3], rtol=1e-12)
        self.assertAlmostEqual(thomeer_permeability(10.0, 0.2, 20.0), 3.8068 * 0.2 ** -1.3334 * 4.0)
        self.assertTrue(np.isnan(thomeer_permeability(0.0, 0.2, 20.0)))
        with self.assertRaises(ValueError):
            thomeer_bulk_volume([10.0], [5.0, 200.0], [0.3], [15.0, 5.0])

    def test_arab_d_rosetta_stone(self):
        import pandas as pd

        table = pd.read_excel(pp.sample("arab_d"), sheet_name="main")
        self.assertEqual(len(table), 444)
        ratio = np.log10(thomeer_permeability(table["Pd1"], table["G1"], table["BV1"]) / table["Permeability"])
        self.assertGreater(float((ratio.abs() < np.log10(3)).mean()), 0.7)
        self.assertGreater(np.corrcoef(ratio + np.log10(table["Permeability"]), np.log10(table["Permeability"]))[0, 1],
                           0.95)
        curves = capillary_pressure_from_thomeer(table)
        self.assertEqual(curves.n_samples, 444)
        self.assertEqual(curves.system, "air_mercury")
        # The first plug has one pore system: fitting its rebuilt curve returns the tabulated parameters.
        plug = curves.table[curves.table["SAMPLE"] == 1]
        fit = fit_thomeer(plug["PC"], 100.0 * plug["POROSITY"] * (1.0 - plug["SW"]))
        self.assertAlmostEqual(fit["Pd"], 1.29, places=2)
        self.assertAlmostEqual(fit["G"], 0.49, places=2)
        self.assertAlmostEqual(fit["BV_INF"], 25.81, places=1)
        with self.assertRaises(ValueError):
            capillary_pressure_from_thomeer(table, porosity="PHI")


class Plots(unittest.TestCase):
    def test_new_plots_draw(self):
        import matplotlib

        matplotlib.use("Agg")
        well = pp.read(pp.sample("35_11-10"))
        plots = [
            brittleness_from_well(well).plot(),
            synthetic_from_well(well, angles=(0, 10, 20, 30)).plot(top=2200, bottom=2450),
            pp.avo_plot(3048.0, 1244.0, 2.40, 2438.0, 1625.0, 2.14),
            pp.pore_throat_plot(read_capillary_pressure(pp.sample("costa_core_pc"))),
            pp.relative_permeability_plot(burdine_relative_permeability([10, 20, 40, 80, 160], [1, 0.7, 0.4, 0.25, 0.2])),
            source_rock_from_well(pp.read(pp.sample("marcellus")), lom=10, baseline=(8380, 8460),
                                  rt_curve="RT_HRLT").plot(top=8360, bottom=8790),
        ]
        depth = np.linspace(500.0, 3000.0, 200)
        overburden, hydrostatic = 0.0980665 * 2.1 * depth, 0.0980665 * 1.03 * depth
        plots.append(pp.drilling_window_plot(
            depth, overburden, 1.1 * hydrostatic, hydrostatic=hydrostatic,
            fracture_pressure=fracture_pressure(overburden, 1.1 * hydrostatic, stress_ratio=0.7),
            mud_weight=[(500, 1.2), (2000, 1.4)], leak_off=[(1000, 1.7)], measured=[(2500, 280.0)],
            casing_shoes=[1000], top=400))
        for plot in plots:
            self.assertTrue(plot.axes)
            plot.close()
        with self.assertRaises(ValueError):
            pp.drilling_window_plot(depth, overburden[:-1], hydrostatic)

    def test_hrla_curves_on_the_resistivity_track(self):
        import matplotlib

        matplotlib.use("Agg")
        from petrophys._internal.benchmark import historical_benchmark
        from petrophys.preprocessing.standardization.alias_map import get_aliases, get_standard_mnemonic

        self.assertEqual(get_standard_mnemonic("RT_HRLT"), "RDEP")
        self.assertEqual(get_standard_mnemonic("RXO_HRLT"), "RXO")
        with historical_benchmark():
            # The benchmark packages were built without these names.
            self.assertEqual(get_standard_mnemonic("RT_HRLT"), "RT_HRLT")
            self.assertEqual(get_standard_mnemonic("RXO_HRLT"), "RXO_HRLT")
            self.assertNotIn("RT_HRLT", get_aliases("RDEP"))
            self.assertNotIn("RXO_HRLT", get_aliases("RXO"))

        well = pp.read(pp.sample("marcellus"))

        def tracks(**options):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                plot = pp.plot(well, top=8500, bottom=8600, **options)
            found = {track.display_name: track for track in plot.template.tracks}
            plot.close()
            return found

        # Every resistivity curve of the well, on the logarithmic track; none on a generic one.
        drawn = tracks()
        self.assertEqual(drawn["RESISTIVITY"].scale, "log")
        self.assertEqual(len(drawn["RESISTIVITY"].curves), 5)
        self.assertEqual(drawn["RESISTIVITY"].curves[-1].curve_name, "RLA5")
        generic = {spec.curve_name.upper() for name, track in drawn.items() if name != "RESISTIVITY"
                   for spec in track.curves}
        self.assertFalse(generic & {"RT_HRLT", "RXO_HRLT", "RLA1", "RLA3", "RLA5"})
        # Asked for alone, a curve of a family takes the family's place and style.
        alone = tracks(curves=["GR", "RLA5"])["RESISTIVITY"].curves
        self.assertEqual([(spec.curve_name, spec.display_name, spec.color) for spec in alone],
                         [("RLA5", "RLA5", "#a50f15")])
        both = tracks(curves=["RT_HRLT", "RLA5"])["RESISTIVITY"].curves
        self.assertEqual(len(both), 2)
        self.assertNotEqual(both[0].color, both[1].color)


if __name__ == "__main__":
    unittest.main()
