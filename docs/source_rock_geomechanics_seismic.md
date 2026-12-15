---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Source rock, geomechanics and seismic

Petrophys has functions for five analyses that sit beside formation
evaluation: organic richness of source rocks, brittleness of mudrocks, pore
pressure and fracture pressure for drilling, seismic reflectivity of the
logs, and pore throats from mercury injection. Each follows a published
method, takes arrays or a `Well`, and returns plain results;
`pp.interpret` runs none of them.

```{code-cell} python
:tags: [remove-cell]

import warnings

# Warnings as one line, without the source file.
warnings.formatwarning = lambda message, category, *args, **kwargs: f"{category.__name__}: {message}\n"
import numpy as np
import pandas as pd

pd.set_option("display.width", 100)
pd.set_option("display.max_columns", 12)
```

Two sample wells carry the examples:

- **Snow Shoe 4-8HG** (Pennsylvania): logs through the Marcellus Shale, a
  gas-window source rock, with 93 core samples of measured total organic
  carbon (TOC) and X-ray diffraction mineralogy (U.S. Geological Survey
  data release, Flaum and Birdwell, 2025).
- **35/11-10** (North Sea): logs with compressional and shear sonic from
  1150 m, through a Fensfjord Formation gas cap over oil, with MDT formation
  pressures and a leak-off test.

## Organic richness: TOC from logs

```{code-cell} python
import petrophys as pp

well = pp.read(pp.sample("marcellus"))
core = pd.read_csv(pp.sample("marcellus_core"))
core[["Depth_ft", "Interval", "TOC_wt%", "Quartz_wt%", "Calcite_wt%", "Pyrite_wt%"]].head(3)
```

Core depths and log depths differ. Uranium is measured on both, by ICP on
the core and by the spectral gamma ray in the hole, so the shift that best
correlates the two puts the core on log depth:

```{code-cell} python
shifts = np.arange(0.0, 15.5, 0.5)
match = [np.corrcoef(np.interp(core["Depth_ft"] + shift, well.depth, well["HURA"].data), core["U_mg/kg"])[0, 1]
         for shift in shifts]
shift = float(shifts[int(np.argmax(match))])
depth, toc = core["Depth_ft"].to_numpy() + shift, core["TOC_wt%"].to_numpy()
print(f"core is {shift:g} ft shallow of the logs; uranium correlation {max(match):.2f} (unshifted {match[0]:.2f})")
```

**ΔlogR (Passey et al., 1990).** The sonic is overlaid on the deep
resistivity at 50 us/ft per resistivity decade and the two are made to meet
in an organic-lean shale, the baseline. In organic-rich rock they separate,
and the separation converts to TOC with the level of organic metamorphism
(LOM). The tool takes the well's deep resistivity as the library reads it,
here `RT_HRLT`, the true resistivity of the array laterolog's inversion;
`rt_curve=` names another curve. The baseline is the shale above the
Marcellus; `toc_background`
is the organic carbon of that baseline shale, for which Passey et al. quote
0.8 wt% in an average lean shale. LOM is fitted to the core:

```{code-cell} python
from petrophys.interpretation.geochemistry import source_rock_from_well

settings = dict(baseline=(8380, 8460), toc_background=0.8)
lom, misfit = source_rock_from_well(well, lom=10, **settings).calibrate(depth, toc)
source = source_rock_from_well(well, lom=round(lom, 1), **settings)
print(f"fitted LOM {lom:.1f}, misfit {misfit:.2f} wt%")
source
```

```{code-cell} python
source.plot(core_depth=depth, core_toc=toc, top=8360, bottom=8790)
```

The overlay separates through the whole Marcellus and most where the core
TOC is highest, near the base. The resistivity spikes are tight carbonate
beds: ΔlogR reads fine-grained rock only, and `fine_grained=` (a boolean per
depth sample) blanks the rest.

**Density and uranium.** In a gas-window shale the resistivity no longer
rises with maturity as the ΔlogR calibration assumes (Passey et al., 2010),
and two simpler lines, calibrated to core, usually follow TOC more closely:
Schmoker and Hester's (1983) ``TOC = a / RHOB - b`` and the uranium line of
Fertl and Chilingar (1988). Both are fitted here and compared with ΔlogR at
the core depths:

```{code-cell} python
from petrophys.interpretation.geochemistry import (fit_toc_density, fit_toc_uranium, toc_from_uranium,
                                                   toc_schmoker)

rhob = np.interp(depth, well.depth, well["RHOZ"].data)
uranium = np.interp(depth, well.depth, well["HURA"].data)
a, b, _ = fit_toc_density(rhob, toc)
slope, intercept, _ = fit_toc_uranium(uranium, toc)
estimates = {
    "delta log R": source.at(depth)["toc"],
    f"density, {a:.1f} / RHOB - {b:.1f}": toc_schmoker(rhob, a=a, b=b),
    f"uranium, {slope:.3f} U + {intercept:.2f}": toc_from_uranium(uranium, slope=slope, intercept=intercept),
}
pd.DataFrame({name: {"correlation with core TOC": np.corrcoef(value, toc)[0, 1],
                     "RMS misfit (wt%)": np.sqrt(np.mean((value - toc) ** 2))}
              for name, value in estimates.items()}).T.round(2)
```

`classify_source_rock` rates TOC by the classes of Peters and Cassa (1994),
and `source.summary(top, bottom)` tabulates their thickness.

## Brittleness

**From mineralogy.** The mineral indices are ratios of weight fractions:
Jarvie et al. (2007) count quartz as brittle, Wang and Gale (2009) add
dolomite and count TOC as ductile, Jin et al. (2014) count feldspar and
carbonate as brittle too. With the core X-ray diffraction of the same
well, by stratigraphic interval:

```{code-cell} python
from petrophys.interpretation.rock_physics import mineral_brittleness

minerals = dict(
    quartz=core["Quartz_wt%"],
    clay=core[["Muscovite/illite_wt%", "Clinochlore_wt%", "Kaolinite_wt%"]].sum(axis=1),
    calcite=core["Calcite_wt%"],
    dolomite=core[["Dolomite_wt%", "Ankerite_wt%"]].sum(axis=1),
    feldspar=core[["Albite_wt%", "Microcline_wt%", "Anorthite_wt%"]].sum(axis=1),
    toc=core["TOC_wt%"],
)
indices = pd.DataFrame({method: mineral_brittleness(**minerals, method=method)
                        for method in ("jarvie", "wang_gale", "jin")})
indices.groupby(core["Interval"], sort=False).mean().round(2)
```

The indices disagree most in the carbonate-rich intervals (Cherry Valley,
Onondaga), where only Jin's counts calcite as brittle.

**From sonic and density.** Rickman et al. (2008) scale dynamic Young's
modulus and Poisson's ratio between bounds and average them. It needs a
measured shear log, which 35/11-10 has:

```{code-cell} python
from petrophys.interpretation.rock_physics import brittleness_from_well

north_sea = pp.read(pp.sample("35_11-10"))
brittleness = brittleness_from_well(north_sea)
brittleness
```

```{code-cell} python
brittleness.plot(color=north_sea["GR"].data, color_label="Gamma ray [API]", title="35/11-10")
```

Brittle rock plots to the upper left; the dashed lines are equal brittleness
for the bounds of Rickman et al. (Young's modulus 1 to 8 Mpsi, Poisson's
ratio 0.15 to 0.40). `brittleness.lame` holds the Lame parameters
``lambda*rho`` and ``mu*rho`` of Goodway et al. (1997). The moduli are
dynamic; `static_factor=` scales Young's modulus to a static value
calibrated on core.

## Pore pressure and fracture pressure

Eaton's method is described in {doc}`analysis_tools`. Two further pieces
complete a drilling window: Bowers' (1995) effective-stress method and the
fracture pressure.

35/11-10 was drilled with the rig floor 22 m above sea level in 353.5 m of
water. Its MDT pressures, between 1972 and 2870 m, are hydrostatic:

```{code-cell} python
import lasio
from petrophys.interpretation.pore_pressure import hydrostatic_pressure, overburden_pressure

RIG_FLOOR, WATER_DEPTH = 22.0, 353.5                      # m, completion report (Sodir)
stations = lasio.read(pp.sample("35_11_10_mdt")).df().reset_index().query("QC == 0")
mdt_tvd = stations["DEPT"].to_numpy() + RIG_FLOOR         # the station depths are below sea level
mdt_bar = stations["PRES"].to_numpy()
print(f"{len(stations)} valid stations, equivalent mud weight "
      f"{np.median(mdt_bar / (0.0980665 * mdt_tvd)):.3f} g/cc from the rig floor")
```

The overburden integrates the density log below a stated sediment density
for the unlogged section above 1150 m:

```{code-cell} python
tvd = north_sea.depth                                     # the well is within 5 degrees of vertical
dtc, gr = north_sea["DTC"].data, north_sea["GR"].data
overburden = overburden_pressure(tvd, north_sea["RHOB"].data, water_depth=WATER_DEPTH, air_gap=RIG_FLOOR,
                                 density_above_log=1.95)
hydrostatic = hydrostatic_pressure(tvd, air_gap=RIG_FLOOR)
```

**Bowers.** The loading curve ``V = V0 + A * sigma**B`` relates shale
velocity to vertical effective stress. Its coefficients are fitted where the
effective stress is known: here the shales of this normally pressured well,
where it is the overburden less the hydrostatic pressure. The fitted curve
then turns shale velocity into pore pressure, in this well or the next:

```{code-cell} python
from petrophys.interpretation.pore_pressure import bowers_pore_pressure, fit_bowers

shale = (gr > 90) & np.isfinite(dtc)
a, b, misfit = fit_bowers(dtc[shale], (overburden - hydrostatic)[shale])
pore = bowers_pore_pressure(overburden, np.where(shale, dtc, np.nan), a=a, b=b)
# Shale pressures scatter sample by sample; a running median over 60 m of hole gives the trend.
pore = pd.Series(pore).rolling(401, center=True, min_periods=50).median().to_numpy()
print(f"A {a:.3f}, B {b:.3f} (ft/s, psi), velocity misfit {misfit:.0f} ft/s; "
      f"pore pressure {np.nanmedian(pore / (0.0980665 * tvd)):.3f} g/cc from {int(shale.sum())} shale samples")
```

The unloading curve, for shale whose effective stress has been reduced
after compaction, takes `v_max_ft_s=`, `u=` and `unloading=`, a mask of the
samples inside the velocity reversal (`unloading=tvd > 3200`): the curve
applies below the depth where the velocity reached `v_max_ft_s`, and the
slower, less compacted shale above it stays on the loading curve (Bowers, 1995).

**Fracture pressure.** ``P_frac = K * (S - Pp) + Pp`` with the effective
stress ratio ``K``: from Poisson's ratio as ``v / (1 - v)`` (Eaton, 1969),
or calibrated to leak-off tests (Matthews and Kelly, 1967). The well's
leak-off test below the 13 3/8 in casing shoe, 1.68 g/cc at 1161 m, gives:

```{code-cell} python
from petrophys.interpretation.pore_pressure import fracture_pressure, stress_ratio_from_leak_off

LOT_TVD, LOT_EMW = 1161.0, 1.68                           # m and g/cc, completion report
at_lot = np.interp(LOT_TVD, tvd, overburden), np.interp(LOT_TVD, tvd, hydrostatic)
ratio = stress_ratio_from_leak_off(LOT_EMW * 0.0980665 * LOT_TVD, *at_lot)
print(f"overburden {at_lot[0] / (0.0980665 * LOT_TVD):.2f} g/cc at the test; effective stress ratio {ratio:.2f}")
```

The test reached the computed overburden, whose shallow part rests on the
stated 1.95 g/cc above the logs; shallow, plastic clay commonly leaks off
near the overburden. A fracture is not held open above the overburden, so
the ratio used is 1:

```{code-cell} python
fracture = fracture_pressure(overburden, hydrostatic, stress_ratio=min(ratio, 1.0))
pp.drilling_window_plot(
    tvd, overburden, pore, hydrostatic=hydrostatic, fracture_pressure=fracture, top=1100,
    mud_weight=[(1152, 1.25), (1906, 1.25), (2078, 1.26), (2362, 1.25), (2950, 1.25)],     # g/cc, Sodir
    leak_off=[(LOT_TVD, LOT_EMW)], measured=np.column_stack([mdt_tvd, mdt_bar]), casing_shoes=[1152],
    title="35/11-10 drilling window",
)
```

The pressures are drawn as the density of a mud column from the rig floor
that would balance them. The mud weight used, 1.25 g/cc, sits between the
measured pore pressure and the fracture pressure.

## AVO and synthetic seismograms

A synthetic seismogram places the logs on two-way time by integrating the
sonic, turns the layering into reflection coefficients and convolves them
with a wavelet. With a shear log the coefficients follow the angle of
incidence, here by the Zoeppritz equations:

```{code-cell} python
from petrophys.interpretation.rock_physics import synthetic_from_well

synthetic = synthetic_from_well(north_sea, angles=range(0, 45, 5), frequency_hz=30)
synthetic
```

```{code-cell} python
synthetic.plot(top=2200, bottom=2450)
```

The hydrocarbon-bearing Fensfjord sand at about 2297-2312 m, with gas above
the gas-oil contact at 2299 m and oil down to the oil-water contact at 2312 m
(completion report), is a low-impedance layer: a trough at its top and a peak
at its base. The synthetic holds primary reflections only, and its time zero
is the top of the logs.

For one interface, `avo_intercept_gradient` gives the intercept and gradient
of Shuey's (1985) approximation and `avo_class` the class of Rutherford and
Williams (1989), extended by Castagna and Swan (1997). The layer properties
here are medians of the logs over the shaly interval above the sand and over
the sand itself:

```{code-cell} python
from petrophys.interpretation.rock_physics import avo_class, avo_intercept_gradient

logs = north_sea.to_dataframe().set_index("DEPTH")

def layer(top, bottom):
    """Median P velocity, S velocity (m/s) and density (g/cc) of an interval."""
    part = logs.loc[top:bottom]
    return 304800 / part["DTC"].median(), 304800 / part["DTS"].median(), part["RHOB"].median()

above, sand = layer(2280, 2296), layer(2297, 2311)
intercept, gradient = avo_intercept_gradient(*above, *sand)
print(f"intercept {intercept:+.3f}, gradient {gradient:+.3f}: class {avo_class(intercept, gradient)}")
pp.avo_plot(*above, *sand, title="35/11-10: top of the Fensfjord hydrocarbon sand")
```

`zoeppritz_pp`, `aki_richards` and `shuey` return the reflection coefficient
of an interface at any angles; `ricker_wavelet` the wavelet.

## Pore throats from mercury injection

A mercury-injection capillary pressure curve is a cumulative pore-throat
size distribution: each pressure corresponds to a throat radius (Washburn,
1921). The 110 COSTA carbonate plugs:

```{code-cell} python
from petrophys.interpretation.saturation.height import read_capillary_pressure

plugs = read_capillary_pressure(pp.sample("costa_core_pc"))
pp.pore_throat_plot(plugs)
```

**Permeability from the curve.** Purcell's (1949) integral and Swanson's
(1981) correlation with the apex of the curve, beside the measured
permeability of each plug:

```{code-cell} python
estimates = plugs.permeability_estimates()
decades = np.log10(estimates[["PURCELL", "SWANSON"]].div(estimates["PERMEABILITY"], axis=0))
pd.DataFrame({"median ratio to measured": 10 ** decades.median(),
              "within a factor of 3 (%)": 100 * (decades.abs() < np.log10(3)).mean()}).round(2)
```

Purcell's lithology factor, 0.216 on average for his samples, is the
number to calibrate: `plugs.permeability_estimates(lithology_factor=...)`.

**Modes of the distribution.** `fit_pore_throat_modes` fits one or two
modes to a plug's distribution, Gaussian in the logarithm of the radius (Xu
and Torres-Verdin, 2013) or generalized extreme value. Their fractions and
radii describe the pore system, for example macro- and micro-porosity:

```{code-cell} python
from petrophys.interpretation.saturation.height import burdine_relative_permeability, fit_pore_throat_modes

plug = plugs.table[plugs.table["SAMPLE"] == estimates.index[10]]
modes = fit_pore_throat_modes(plug["PC"], plug["SW"], n_modes=2)
modes.table.round(3)
```

**Relative permeability.** Burdine's (1953) integrals give the primary
drainage relative permeabilities of the wetting and non-wetting phases from
the same curve. They describe a first fill of the pore space, as in
migration and charge, and are a screening estimate, not a replacement for
core floods:

```{code-cell} python
pp.relative_permeability_plot(burdine_relative_permeability(plug["PC"], plug["SW"]),
                              wetting="air", non_wetting="mercury")
```

**A table of Thomeer parameters: the Arab D "Rosetta Stone".** Clerke et al.
(2008) characterised 444 plugs of the Arab D limestone of Ghawar field by
fitting each mercury-injection curve with Thomeer hyperbolas, one per pore
system: an entry pressure `Pd`, a pore geometrical factor `G` and the bulk
volume `BV` the system holds. The table gives those parameters with each
plug's porosity, permeability and petrophysical rock type; it does not give
the measured points.

```{code-cell} python
arab_d = pd.read_excel(pp.sample("arab_d"), sheet_name="main")
print(f"{len(arab_d)} plugs, {int((arab_d['BV2'] > 0).sum())} with a second pore system")
arab_d[["Sample", "Porosity", "Permeability", "Pd1", "G1", "BV1", "Pd2", "G2", "BV2", "PRT"]].head(3)
```

Thomeer's (1983) permeability uses the parameters of the first,
largest-pore system, ``k = 3.8068 * G**-1.3334 * (BV / Pd)**2``. Against the
measured permeability of the plugs:

```{code-cell} python
from petrophys.interpretation.saturation.height import thomeer_permeability

decades = np.log10(thomeer_permeability(arab_d["Pd1"], arab_d["G1"], arab_d["BV1"]) / arab_d["Permeability"])
print(f"median ratio to measured {10 ** decades.median():.2f}; within a factor of 3 for "
      f"{100 * (decades.abs() < np.log10(3)).mean():.0f}% of the plugs; correlation of the logarithms "
      f"{np.corrcoef(decades + np.log10(arab_d['Permeability']), np.log10(arab_d['Permeability']))[0, 1]:.2f}")
```

`capillary_pressure_from_thomeer` rebuilds each plug's curve from its
parameters, so the same displays and estimates apply. The curves are the
model the parameters describe, not laboratory points. Two plugs of the most
common rock type, `M_1`, a macro-pore system with a finer one beside it:

```{code-cell} python
from petrophys.interpretation.saturation.height import capillary_pressure_from_thomeer

rebuilt = capillary_pressure_from_thomeer(arab_d)
bimodal = arab_d[arab_d["PRT"].astype(str) == "M_1"].nlargest(2, "BV2")["Sample"]
pp.pore_throat_plot(rebuilt, samples=bimodal, title="Arab D, two M_1 plugs (from Thomeer parameters)")
```

## References

- Bowers, G.L. (1995). Pore pressure estimation from velocity data: accounting for overpressure mechanisms besides undercompaction. *SPE Drilling & Completion* 10(2), 89-95.
- Burdine, N.T. (1953). Relative permeability calculations from pore size distribution data. *Journal of Petroleum Technology* 5(3), 71-78.
- Castagna, J.P. and Swan, H.W. (1997). Principles of AVO crossplotting. *The Leading Edge* 16(4), 337-344.
- Clerke, E.A., Mueller, H.W., Phillips, E.C., Eyvazzadeh, R.Y., Jones, D.H., Ramamoorthy, R. and Srivastava, A. (2008). Application of Thomeer Hyperbolas to decode the pore systems, facies and reservoir properties of the Upper Jurassic Arab D Limestone, Ghawar field, Saudi Arabia: A "Rosetta Stone" approach. *GeoArabia* 13(4), 113-160.
- Eaton, B.A. (1969). Fracture gradient prediction and its application in oilfield operations. *Journal of Petroleum Technology* 21(10), 1353-1360.
- Fertl, W.H. and Chilingar, G.V. (1988). Total organic carbon content determined from well logs. *SPE Formation Evaluation* 3(2), 407-419.
- Flaum, J.A. and Birdwell, J.E. (2025). Wireline geophysical logs, bulk geochemistry, and mineralogical data for the Devonian Marcellus Shale interval in the Enerplus Snow Shoe 4-8HG wellbore and core, Centre County, Pennsylvania. U.S. Geological Survey data release, <https://doi.org/10.5066/P14MHAZT>.
- Goodway, B., Chen, T. and Downton, J. (1997). Improved AVO fluid detection and lithology discrimination using Lame petrophysical parameters. SEG Technical Program Expanded Abstracts, 183-186.
- Jarvie, D.M., Hill, R.J., Ruble, T.E. and Pollastro, R.M. (2007). Unconventional shale-gas systems: the Mississippian Barnett Shale of north-central Texas as one model for thermogenic shale-gas assessment. *AAPG Bulletin* 91(4), 475-499.
- Jin, X., Shah, S.N., Roegiers, J.-C. and Zhang, B. (2014). Fracability evaluation in shale reservoirs: an integrated petrophysics and geomechanics approach. SPE 168589.
- Matthews, W.R. and Kelly, J. (1967). How to predict formation pressure and fracture gradient from electric and sonic logs. *Oil and Gas Journal* 65(8), 92-106.
- Passey, Q.R., Creaney, S., Kulla, J.B., Moretti, F.J. and Stroud, J.D. (1990). A practical model for organic richness from porosity and resistivity logs. *AAPG Bulletin* 74(12), 1777-1794.
- Passey, Q.R., Bohacs, K.M., Esch, W.L., Klimentidis, R. and Sinha, S. (2010). From oil-prone source rock to gas-producing shale reservoir. SPE 131350.
- Peters, K.E. and Cassa, M.R. (1994). Applied source rock geochemistry. AAPG Memoir 60, 93-120.
- Purcell, W.R. (1949). Capillary pressures: their measurement using mercury and the calculation of permeability therefrom. *Journal of Petroleum Technology* 1(2), 39-48.
- Rickman, R., Mullen, M., Petre, E., Grieser, B. and Kundert, D. (2008). A practical use of shale petrophysics for stimulation design optimization. SPE 115258.
- Rutherford, S.R. and Williams, R.H. (1989). Amplitude-versus-offset variations in gas sands. *Geophysics* 54(6), 680-688.
- Schmoker, J.W. and Hester, T.C. (1983). Organic carbon in Bakken Formation, United States portion of Williston Basin. *AAPG Bulletin* 67(12), 2165-2174.
- Shuey, R.T. (1985). A simplification of the Zoeppritz equations. *Geophysics* 50(4), 609-614.
- Swanson, B.F. (1981). A simple correlation between permeabilities and mercury capillary pressures. *Journal of Petroleum Technology* 33(12), 2498-2504.
- Thomeer, J.H.M. (1960). Introduction of a pore geometrical factor defined by the capillary pressure curve. *Journal of Petroleum Technology* 12(3), 73-77.
- Thomeer, J.H.M. (1983). Air permeability as a function of three pore-network parameters. *Journal of Petroleum Technology* 35(4), 809-814.
- Wang, F.P. and Gale, J.F.W. (2009). Screening criteria for shale-gas systems. *Gulf Coast Association of Geological Societies Transactions* 59, 779-793.
- Washburn, E.W. (1921). Note on a method of determining the distribution of pore sizes in a porous material. *Proceedings of the National Academy of Sciences* 7(4), 115-116.
- Xu, C. and Torres-Verdin, C. (2013). Pore system characterization and petrophysical rock classification using a bimodal Gaussian density function. *Mathematical Geosciences* 45(6), 753-771.

## Next

{doc}`analysis_tools`: gap filling, clay typing, heterogeneity, zonation, uncertainty and Eaton pore pressure.
