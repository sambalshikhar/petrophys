---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# What Petrophys can do

You have interpreted a first well and read your own files. The guide continues from there, from interpretation and review to LLM agents; this page maps each part of the library to the page that covers it, then shows what the results look like.

```{code-cell} python
:tags: [remove-cell]
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from myst_nb import glue

from petrophys.visualization import use_plot_style

# The gallery shows figures only; the pages its cards link to show each run's warnings.
warnings.simplefilter("ignore")
use_plot_style()
THUMB, LOG_THUMB = (4, 3), (4, 4)  # inches: gallery thumbnails, and log-plot thumbnails


def thumb(key, plot):
    """Store a plot's figure as the thumbnail of its gallery card."""
    fig = getattr(plot, "fig", plot)
    for ax in fig.axes:
        ax.xaxis.set_minor_formatter(NullFormatter())  # no crowded minor labels on log axes
    fig.tight_layout()
    glue(key, fig, display=False)
    plt.close(fig)
```

## At a glance

| Area | What you get | Start with | Covered in |
| --- | --- | --- | --- |
| Prepare the data | LAS, DLIS, CSV and Excel reading; standard names and units; range QC; bad-hole flags; normalization; ML gap filling | `pp.read`, `pp.impute` | {doc}`own_data`, {doc}`data_model`, {ref}`review-inputs`, {ref}`analysis-gap-filling` |
| Interpret the rock | Temperature, clay volume, porosity, lithology and minerals, Rw, eight Sw models, permeability, rock physics | `pp.interpret` | {doc}`workflows` |
| Review the answer | Warnings, the step-by-step trace, the cutoffs used, net pay per formation | `result.print_trace()`, `result.formation_summary()` | {ref}`review-interpretation` |
| Your own recipe | Built-in and custom steps, checked before they run, saved as JSON and run on many wells | `Workflow`, `@workflow_step` | {doc}`custom_workflows` |
| Plots and delivery | Log viewer templates, crossplots, multi-well charts; LAS, JSON, CSV and Excel exports | `pp.plot` | {doc}`visualization_reporting` |
| Core and specialist data | Core calibration, NMR, spectral gamma, saturation-height, borehole images, formation pressures | `core_data`, `NMRData` | {doc}`specialist_data` |
| Further analyses | Rock-quality and matrix indicators, shale distribution, heterogeneity, zonation, Monte Carlo, invasion, pore pressure | `zone_well`, `monte_carlo` | {doc}`analysis_tools` |
| Source rock, geomechanics and seismic | TOC from logs, brittleness, Bowers pore pressure and fracture pressure, AVO and synthetic seismograms, pore throats and relative permeability from mercury injection | `source_rock_from_well`, `synthetic_from_well` | {doc}`source_rock_geomechanics_seismic` |
| Many wells | Batch and zoned runs over a folder of wells | `pp.interpret(folder)`, `BatchProcessor` | {ref}`workflows-batch`, {doc}`custom_workflows` |
| LLMs | Bounded JSON context files of interpreted wells; an MCP server that lets a model run Petrophys | `pp.export_context`, `petrophys-mcp` | {doc}`context`, {doc}`mcp` |

The {doc}`complete tour <tutorials/complete_tour>` runs every part of the library on real wells in one notebook.

## What the results look like

Every figure below was computed from the bundled sample wells when these docs were built, by the call under it; the code is at the end of the page.
Depth logs show one representative interval, so the curves can be read.

### Prepare the data

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Reading and QC
```{glue:figure} cap_qc
```
Bad hole (shaded) from caliper against bit size and the density correction: gauge hole above 3060 m on 30/6-5, washed out below.

`pp.plot(pp.interpret(well), curves=["GR", "CALI", "BS"])`
+++
{doc}`Tutorial 02: QC and standardization <tutorials/part_a/02_qaqc_and_standardization>`
:::

:::{grid-item-card} ML gap filling
```{glue:figure} cap_ml
```
The density of COSTA well HW-24 (red) against its prediction from the other logs (black), by a model trained on this well and the 16 other wells. Each measured depth is predicted by a model that did not learn from that fifth of the well: mean absolute error 0.035 g/cm3, R² 0.89 over 433 samples.

`pp.impute(well, "RHOB", train_wells=[...])` · `pp.plot(well, curves=["RHOB", "RHOB_PREDICTED"])`
+++
{doc}`Tutorial 13: ML curve imputation <tutorials/part_b/13_ml_curve_imputation>`
:::
::::

### Interpret the rock

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Clay, porosity and lithology
```{glue:figure} cap_nd
```
Neutron-density crossplot of the 30/6-5 Brent Group, with the matrix lines.

`pp.crossplot(well, "NPHI", "RHOB")`
+++
{doc}`Tutorial 05: lithology and minerals <tutorials/part_a/05_lithology_and_mineral_solver>`
:::

:::{grid-item-card} Mineral volumes
```{glue:figure} cap_minerals
```
The mineral solver splits the 15/9-14 chalk into porosity and mineral volumes, mostly calcite.

`pp.plot(pp.interpret(well), template="minerals")`
+++
{doc}`Tutorial 05: lithology and minerals <tutorials/part_a/05_lithology_and_mineral_solver>`
:::

:::{grid-item-card} Rw and the Pickett plot
```{glue:figure} cap_pickett
```
Check Rw and the Archie exponents against the 30/6-5 Statfjord water leg.

`pp.crossplot(result, "PHIE", "RDEP")`
+++
{doc}`Tutorial 06: formation water <tutorials/part_a/06_formation_water_and_environment>` · {doc}`Tutorial 07: the Pickett plot <tutorials/part_a/07_water_saturation>`
:::

:::{grid-item-card} Water-saturation models
```{glue:figure} cap_sw
```
Brent Group net pay under four saturation models, one setting apart.

`pp.interpret(well, sw_model="simandoux")`
+++
{doc}`Tutorial 07: water saturation <tutorials/part_a/07_water_saturation>`
:::
::::

### Evaluate the reservoir

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Permeability from core
```{glue:figure} cap_poroperm
```
A poro-perm transform fitted to the 30/6-5 core plugs: permeability on a log scale against porosity, coloured by depth.

`pp.crossplot(core, "PHIC", "KH_CORE")`
+++
{doc}`Tutorial 08: permeability <tutorials/part_a/08_permeability>`
:::

:::{grid-item-card} Rock quality and flow units
```{glue:figure} cap_flow
```
The 30/6-5 core plugs grouped into hydraulic flow units by FZI.

`pp.crossplot(core_data(well), "PHI_Z", "RQI")`
+++
{doc}`Tutorial 09: reservoir quality <tutorials/part_a/09_reservoir_quality_and_net_pay>`
:::

:::{grid-item-card} Many wells
```{glue:figure} cap_costa
```
Seventeen COSTA carbonate wells interpreted in one call, ranked by Kharaib-2 net pay.

`pp.interpret(wells)` · `results.summary()`
+++
{doc}`Tutorial 18: multi-well study <tutorials/part_b/18_multiwell_field_study>`
:::
::::

### Core and specialist data

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Core calibration
```{glue:figure} cap_calibration
```
The bias and scatter of 30/6-5 density porosity against core.

`calibration_plot(calibrate_porosity(well, core, log_curve="PHID"))`
+++
{doc}`Tutorial 12: core calibration <tutorials/part_b/12_core_calibration_and_digital_core>`
:::

:::{grid-item-card} NMR
```{glue:figure} cap_nmr
```
Timur-Coates permeability from the Daydream CMR, checked against the vendor's.

`NMRData.from_las(path)` · `nmr.permeability_coates()`
+++
{doc}`Tutorial 14: NMR <tutorials/part_b/14_nmr_petrophysics>`
:::

:::{grid-item-card} Spectral gamma
```{glue:figure} cap_sgr
```
Thorium against uranium on 25/5-1 with the Th/U = 2 and 7 lines of Adams and Weaver (1958): the uranium-rich Draupne shale (2905-2955 m) falls in the marine reducing field, flagged where uranium dominates the gamma ray.

`interpret_spectral_gamma(well)` · `pp.crossplot(well, "URANIUM", "THORIUM")`
+++
{doc}`Tutorial 12, part 3 <tutorials/part_b/12_core_calibration_and_digital_core>`
:::

:::{grid-item-card} Pressures and contacts
```{glue:figure} cap_height
```
The free-water level of 35/11-13 from its MDT station pressures, with no fluid labels given: 3113.2 m TVD MSL, against 3112.6 m in the completion report.

`read_formation_pressure(path).infer_contacts()` · `pp.contact_plot(data, fit)`
+++
{doc}`Tutorial 15: capillary pressure and contacts <tutorials/part_b/15_capillary_pressure_saturation_height>`
:::
::::

### Source rock, geomechanics and seismic

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} TOC from logs
```{glue:figure} cap_toc
```
The sonic overlaid on resistivity through the Marcellus Shale (ΔlogR), and the TOC it gives beside 93 core measurements.

`source_rock_from_well(well, lom=..., baseline=(top, bottom))` · `fit_toc_density(rhob, toc)`
+++
{doc}`Tutorial 22: source rock, geomechanics and seismic <tutorials/part_b/22_source_rock_geomechanics_seismic>`
:::

:::{grid-item-card} Brittleness
```{glue:figure} cap_brittleness
```
Young's modulus against Poisson's ratio of 35/11-10 from its compressional and shear sonic, with lines of equal Rickman brittleness.

`brittleness_from_well(well)` · `mineral_brittleness(quartz, clay, ...)`
+++
{doc}`Tutorial 22: source rock, geomechanics and seismic <tutorials/part_b/22_source_rock_geomechanics_seismic>`
:::

:::{grid-item-card} Drilling window
```{glue:figure} cap_window
```
35/11-10: pore pressure from shale velocity (Bowers), fracture pressure calibrated to the leak-off test, the mud weight used and the measured MDT pressures.

`bowers_pore_pressure(...)` · `fracture_pressure(...)` · `pp.drilling_window_plot(...)`
+++
{doc}`Tutorial 22: source rock, geomechanics and seismic <tutorials/part_b/22_source_rock_geomechanics_seismic>`
:::

:::{grid-item-card} Synthetic seismogram
```{glue:figure} cap_synthetic
```
An angle gather from the logs of 35/11-10: the Fensfjord hydrocarbon sand is the trough and peak near 2300 m.

`synthetic_from_well(well, angles=range(0, 45, 5))`
+++
{doc}`Tutorial 22: source rock, geomechanics and seismic <tutorials/part_b/22_source_rock_geomechanics_seismic>`
:::

:::{grid-item-card} AVO
```{glue:figure} cap_avo
```
The reflection at the top of that sand against the angle of incidence, exact and by Shuey's two terms, with its intercept, gradient and class.

`avo_intercept_gradient(...)` · `avo_class(intercept, gradient)` · `pp.avo_plot(...)`
+++
{doc}`Tutorial 22: source rock, geomechanics and seismic <tutorials/part_b/22_source_rock_geomechanics_seismic>`
:::

:::{grid-item-card} Pore throats
```{glue:figure} cap_throats
```
Pore-throat size distributions of the 110 COSTA plugs from mercury injection, coloured by permeability.

`pp.pore_throat_plot(plugs)` · `plugs.permeability_estimates()` · `thomeer_permeability(pd, g, bv)`
+++
{doc}`Tutorial 22: source rock, geomechanics and seismic <tutorials/part_b/22_source_rock_geomechanics_seismic>`
:::
::::

Borehole images (FMI) are oriented, equalized and displayed from DLIS or LAS arrays; they need `petrophys[dlis]` and a 112 MB file, so they are shown in {doc}`Tutorial 16 <tutorials/part_b/16_borehole_image_fmi>` and not built here.

## What Petrophys does not do

- No automatic depth matching between runs, or tool-depth correction.
- DLIS: processed channels, not every raw acquisition product.
- Borehole images: preparation and display, not dip or fracture picking.
- NMR: delivered distributions or curves, not raw echo trains.
- Empirical models still need local calibration and expert review.

## How the gallery is built

Each card's figure comes from the call under it.

```{code-cell} python
---
tags: [hide-input]
mystnb:
  code_prompt_show: "Show the code: reading, QC, interpretation and Sw models"
  code_prompt_hide: "Hide the code: reading, QC, interpretation and Sw models"
---
import petrophys as pp

well = pp.read(pp.sample("30_6-5"), formations=pp.sample("formations_30_6-5"),
               lithology=pp.sample("lithology_30_6-5"))
result = pp.interpret(well, rw=0.07, rw_meas_temp="230 degF")   # Rw 0.07 ohm.m at 230 degF

thumb("cap_qc", pp.plot(result, top=3000, bottom=3110, curves=["GR", "CALI", "BS"],
                        figsize=LOG_THUMB).fig)
thumb("cap_nd", pp.crossplot(well, "NPHI", "RHOB", top=2841, bottom=2958, figsize=THUMB).fig)
chalk = pp.interpret(pp.read(pp.sample("15_9-14")))
thumb("cap_minerals", pp.plot(chalk, top=2840, bottom=2900, template="minerals",
                              figsize=LOG_THUMB).fig)
thumb("cap_pickett", pp.crossplot(result, "PHIE", "RDEP", top=3223, bottom=3556, a=0.8, m=2.0, n=2.0,
                                  figsize=THUMB).fig)

# Dual Water needs a bound-water resistivity (rwb) and Waxman-Smits a CEC;
# 30/6-5 gives neither, so they are left out.
models = ["archie", "simandoux", "indonesia", "auto"]
pay = [pp.interpret(well, rw=0.07, rw_meas_temp="230 degF", sw_model=model)
       .summary(top=2841, bottom=2958)["net_thickness"]["net_pay"] for model in models]
chart = pp.bar_chart(models, pay, value_labels=True, figsize=THUMB,
                     ylabel="Brent Group net pay [m]", title="Net pay by Sw model, 30/6-5")
chart.ax.set_ylim(0, 1.2 * max(pay))
thumb("cap_sw", chart)
```

```{code-cell} python
---
tags: [hide-input]
mystnb:
  code_prompt_show: "Show the code: core, flow units, spectral gamma and many wells"
  code_prompt_hide: "Hide the code: core, flow units, spectral gamma and many wells"
---
from petrophys.interpretation.core_analysis import (
    calibrate_porosity, core_data,
)
from petrophys.interpretation.geochemistry import interpret_spectral_gamma

core = core_data(result)  # the PHIC, KH_CORE, GDEN and SWC plugs in the LAS
thumb("cap_poroperm", pp.crossplot(core, "PHIC", "KH_CORE", title="30/6-5 core poro-perm", figsize=THUMB).fig)
thumb("cap_flow", pp.crossplot(core, "PHI_Z", "RQI", title="30/6-5 flow units", figsize=THUMB).fig)
thumb("cap_calibration", pp.calibration_plot(calibrate_porosity(result, core, log_curve="PHID"),
                                             title="Density porosity vs core", figsize=THUMB))

gamma_well = pp.read(pp.sample("25_5-1"))
interpret_spectral_gamma(gamma_well, alias_overrides={"SGR": ["GR"]})  # adds THORIUM, URANIUM, ...
chart = pp.crossplot(gamma_well, "URANIUM", "THORIUM", color="SGR_URANIUM_EXCESS_FLAG", xlim=(-1, 35), ylim=(0, 25),
                     title="25/5-1 spectral gamma", figsize=THUMB)
for text, label in zip(chart.ax.get_legend().get_texts(), ["no uranium excess", "uranium excess"]):
    text.set_text(label)
thumb("cap_sgr", chart.fig)

# Seventeen COSTA wells, each covering the Kharaib-2 interval only.
field = pp.interpret(pp.read([pp.sample(name) for name in pp.list_samples("costa")],
                             formations=pp.sample("formations_costa")),
                     lithology_domain="carbonate", vcl_cutoff=0.30, phie_cutoff=0.10, sw_cutoff=0.60)
pay = field.summary().set_index("Well")["Net pay"].sort_values(ascending=False)
thumb("cap_costa", pp.bar_chart(list(pay.index), list(pay.values), figsize=THUMB,
                                ylabel="Net pay [ft]", title="Kharaib-2 net pay, COSTA field"))
```

```{code-cell} python
---
tags: [hide-input]
mystnb:
  code_prompt_show: "Show the code: gap filling, NMR and contacts"
  code_prompt_hide: "Hide the code: gap filling, NMR and contacts"
---
from petrophys.interpretation.nmr import NMRData
import lasio
from petrophys.interpretation.saturation.height import read_formation_pressure

# Gap filling: HW-24 density predicted at every depth, out of fold, with the 16 other wells.
hw24 = pp.read(pp.sample("HW-24"))
pp.impute(hw24, "RHOB", train_wells=[pp.sample(name) for name in pp.list_samples("costa")
                                     if name != "HW-24"])
thumb("cap_ml", pp.plot(hw24, curves=["RHOB", "RHOB_PREDICTED"], top=8510, bottom=8580,
                        figsize=LOG_THUMB).fig)

# NMR: the library's Timur-Coates permeability against the vendor KTIM curve.
nmr = NMRData.from_las(pp.sample("daydream1_cmr"), mphi_mnemonic="TCMR", mffi_mnemonic="CMFF")
cmr = pp.read(pp.sample("daydream1_cmr"))
cmr.add_curve("K_TC_LIBRARY", nmr.permeability_coates(prefer_stored=False), "mD")
chart = pp.crossplot(cmr, "KTIM", "K_TC_LIBRARY", xlim=(1e-4, 1e2), ylim=(1e-4, 1e2), x_log=True, y_log=True,
                     title="Daydream CMR permeability", figsize=THUMB)
chart.add_line([1e-4, 1e2], [1e-4, 1e2], color="red", linewidth=1, label="1:1")
thumb("cap_nmr", chart)

# Contacts: the free-water level of 35/11-13 from its valid MDT station pressures.
stations = lasio.read(pp.sample("35_11_13_mdt"))
stations.append_curve("USE_FIT", (stations["QC"] == 0).astype(int))
pressures = read_formation_pressure(stations)
thumb("cap_height", pp.contact_plot(pressures, pressures.infer_contacts(), figsize=THUMB,
                                   title="35/11-13 MDT pressures"))
```

```{code-cell} python
---
tags: [hide-input]
mystnb:
  code_prompt_show: "Show the code: TOC, brittleness, drilling window, seismic and pore throats"
  code_prompt_hide: "Hide the code: TOC, brittleness, drilling window, seismic and pore throats"
---
import numpy as np
import pandas as pd

from petrophys.interpretation.geochemistry import source_rock_from_well
from petrophys.interpretation.pore_pressure import (bowers_pore_pressure, fit_bowers, fracture_pressure,
                                                    hydrostatic_pressure, overburden_pressure,
                                                    stress_ratio_from_leak_off)
from petrophys.interpretation.rock_physics import brittleness_from_well, synthetic_from_well
from petrophys.interpretation.saturation.height import read_capillary_pressure

# TOC: the Marcellus Shale well, its core moved 7 ft down onto log depth.
shale_well = pp.read(pp.sample("marcellus"))
toc_core = pd.read_csv(pp.sample("marcellus_core"))
source = source_rock_from_well(shale_well, lom=10, baseline=(8380, 8460), toc_background=0.8)
thumb("cap_toc", source.plot(core_depth=toc_core["Depth_ft"] + 7.0, core_toc=toc_core["TOC_wt%"], top=8500,
                             bottom=8790, title="Marcellus delta log R", figsize=LOG_THUMB))

north_sea = pp.read(pp.sample("35_11-10"))
thumb("cap_brittleness", brittleness_from_well(north_sea).plot(title="35/11-10 brittleness", figsize=THUMB))

# Drilling window: rig floor 22 m above sea level, 353.5 m of water, leak-off 1.68 g/cc at 1161 m.
tvd, dtc = north_sea.depth, north_sea["DTC"].data
overburden = overburden_pressure(tvd, north_sea["RHOB"].data, water_depth=353.5, air_gap=22.0,
                                 density_above_log=1.95)
hydrostatic = hydrostatic_pressure(tvd, air_gap=22.0)
shale = (north_sea["GR"].data > 90) & np.isfinite(dtc)
a, b, _ = fit_bowers(dtc[shale], (overburden - hydrostatic)[shale])
pore = bowers_pore_pressure(overburden, np.where(shale, dtc, np.nan), a=a, b=b)
pore = pd.Series(pore).rolling(401, center=True, min_periods=50).median().to_numpy()
ratio = stress_ratio_from_leak_off(1.68 * 0.0980665 * 1161.0, np.interp(1161.0, tvd, overburden),
                                   np.interp(1161.0, tvd, hydrostatic))
stations = lasio.read(pp.sample("35_11_10_mdt")).df().reset_index().query("QC == 0")
thumb("cap_window", pp.drilling_window_plot(
    tvd, overburden, pore, hydrostatic=hydrostatic,
    fracture_pressure=fracture_pressure(overburden, hydrostatic, stress_ratio=min(ratio, 1.0)),
    mud_weight=[(1152, 1.25), (1906, 1.25), (2078, 1.26), (2362, 1.25), (2950, 1.25)], leak_off=[(1161.0, 1.68)],
    measured=np.column_stack([stations["DEPT"] + 22.0, stations["PRES"]]), top=1100,
    title="35/11-10 drilling window", figsize=LOG_THUMB))

thumb("cap_synthetic", synthetic_from_well(north_sea, angles=range(0, 45, 5)).plot(
    top=2200, bottom=2450, title="35/11-10 synthetic", figsize=LOG_THUMB))

logs = north_sea.to_dataframe().set_index("DEPTH")


def layer(top, bottom):
    part = logs.loc[top:bottom]      # median P velocity, S velocity (m/s) and density (g/cc)
    return 304800 / part["DTC"].median(), 304800 / part["DTS"].median(), part["RHOB"].median()


thumb("cap_avo", pp.avo_plot(*layer(2280, 2296), *layer(2297, 2311), title="Top Fensfjord sand", figsize=THUMB))
thumb("cap_throats", pp.pore_throat_plot(read_capillary_pressure(pp.sample("costa_core_pc")),
                                         title="COSTA pore throats", figsize=THUMB))
```

## Next

{doc}`workflows`: interpret a well with `pp.interpret`, read its trace and review the answer.
