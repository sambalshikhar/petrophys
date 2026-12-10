# Marcellus Shale: Enerplus Snow Shoe 4-8HG (Pennsylvania, USA)

Wireline logs and core measurements through the Devonian Marcellus Shale in
the Enerplus Snow Shoe 4-8HG well, Centre County, Pennsylvania (API
37-027-21672), a thermally overmature (gas window) source rock.

| File | Contents |
|---|---|
| `snow_shoe_4-8hg.las` | Logs from 8000 to 8922 ft, 0.5 ft step: gamma ray, caliper, density, density correction, neutron, photoelectric factor, compressional sonic, array laterolog resistivity (`RT_HRLT`, `RXO_HRLT`, `RLA1`, `RLA3`, `RLA5`), spectral gamma ray (`HSGR`, `HCGR`, `HFK`, `HTHO`, `HURA`), hole deviation and true vertical depth. |
| `snow_shoe_4-8hg_core.csv` | 93 core samples from 8560 to 8744 ft (core depth): stratigraphic interval, LECO total organic carbon and total carbon, programmed-pyrolysis S1, S2, S3 and Tmax, major elements, thorium and uranium by ICP-OES/MS, and X-ray diffraction mineralogy in weight percent. |

Depths are in feet below the kelly bushing, 25 ft above ground level
(1544 ft above mean sea level). The well is within 4 degrees of vertical over
the interval. The core depths are driller's core depths: the spectral gamma
ray's uranium, thorium and potassium match the core values best with the core
shifted 7 to 7.5 ft deeper.

```python
import pandas as pd
import petrophys as pp

well = pp.read(pp.sample("snow_shoe_4-8hg"))
core = pd.read_csv(pp.sample("snow_shoe_4-8hg_core"))
```

## Source

Flaum, J.A. and Birdwell, J.E. (2025). *Wireline geophysical logs, bulk
geochemistry, and mineralogical data for the Devonian Marcellus Shale interval
in the Enerplus Snow Shoe 4-8HG wellbore and core, Centre County,
Pennsylvania*. U.S. Geological Survey data release,
<https://doi.org/10.5066/P14MHAZT>. Released under the Creative Commons CC0
1.0 Universal dedication (public domain).

## Changes from the source files

- `snow_shoe_4-8hg.las` combines three of the release's LAS files on the
  0.5 ft depth grid of the main log: the PEX-HRLA-BHC main pass (run 2A), the
  HNGS spectral gamma ray (run 2C) and the GPIT true vertical depth (run 2C,
  1 ft, interpolated). It keeps the interval 8000-8922 ft and the curves
  listed above; values are unchanged, except that the density tool's absent
  value at the bottom of the run is written as null.
- `snow_shoe_4-8hg_core.csv` holds 32 of the 83 columns of
  `MarcellusCore_data.xlsx` (the trace elements are left out). The column
  `Albite_wt%_wt%` is named `Albite_wt%` and `Microcline` is named
  `Microcline_wt%`. A mineral reported as `ND` (not detected) is written as 0
  and a Tmax reported as `UD` (undetermined) is left blank.
