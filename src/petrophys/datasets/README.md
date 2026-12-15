# Repository datasets

All repository-owned well data live below this directory.

Third-party data retain their suppliers' rights. See `THIRD_PARTY_DATA.md` in
the distribution and each collection's README for sources and terms.

- Small sample datasets ship with `petrophys`, so tutorials and demos work
  after both `git clone` and `pip install`.
- Larger native deliveries and validation LAS files live beside related
  samples in the same collection folder. They use Git LFS and are excluded
  from wheels and source distributions; `integration_fixture` downloads them
  on first use.

## Bundled samples

```python
import petrophys
from petrophys.io import read_las

well = read_las(petrophys.sample("HW-3"))
well = read_las(petrophys.sample("30_6-5"))

petrophys.list_samples()
petrophys.list_samples("costa")
```

`petrophys.sample(name)` returns a bundled file path. Application code can pass
any user-owned path directly to `read_las()` or `read_dlis()`.

| Folder or file | Purpose |
|---|---|
| `costa/` | The 17-well Costa carbonate field used by the multiwell field-study and screening notebooks. Each file covers only the Kharaib-2 reservoir interval, not the whole well. |
| `geolink/30_6-5.las` | Main North Sea clastic tutorial well with a rich curve suite and vendor lithology. Its header RW, 0.070 ohm.m at 230 degF (RWT), is the Rw of Statoil's 1981 petrophysical evaluation in the completion report (Sodir), whose pay table Tutorial 09 reproduces. |
| `geolink/16_7-1.las` | A well with a Zechstein evaporite (halite) section whose resistivity exceeds the tool range, and no neutron or PEF; the imperfect-well and curve-wrapping example. |
| `geolink/15_9-14.las` | Mineral-solver tutorial well with vendor lithology. |
| `geolink/25_5-1.las` | Core-bearing North Sea example with PHIC, permeability, saturation, and grain-density curves; its Hugin and Sleipner sands hold a light oil. |
| `geolink/25_5-3.las` | Gas well: a 42 m gas column in the Hugin Formation over the gas-water contact at 2426 m (Sodir), cored through the gas zone; the gas-setting (`hc_type`) example. Its header RW, 0.05 ohm.m at 87 degC, is the log-derived Rw of the completion report. |
| `geolink/35_11-10.las` | Logs from 1150 to 2885 m with compressional and shear sonic (`DTC`, `DTS`), through a Fensfjord Formation gas cap over oil (gas-oil contact 2299 m, oil-water contact 2312 m RKB; completion report, Sodir). Rig floor 22 m above sea level, water depth 353.5 m, leak-off test 1.68 g/cm3 at 1161 m. Its MDT pressures are `formation_pressure/35_11_10_mdt.las`. The pore-pressure, AVO and synthetic-seismogram example. |
| `kgs/1046123714.las` | Morgan No. 1-17, a LAS example with blank and incorrect curve units, and generic CSV formation tops. |
| `taranaki/` | Cheal-1 and Tuhua-7, onshore Taranaki Basin (New Zealand), with formation intervals; CDLA-Sharing-1.0. See `taranaki/README.md`. |
| `teapot/` | Two 1970s Teapot Dome (Wyoming) wells as delivered, logged in feet, with casing near 500 ft. See `teapot/README.md`. |
| `marcellus/` | Enerplus Snow Shoe 4-8HG through the Marcellus Shale (Pennsylvania): logs with spectral gamma ray, and 93 core samples with TOC, pyrolysis and XRD mineralogy; the source-rock (TOC) and brittleness example. USGS data release, CC0. See `marcellus/README.md`. |
| `daydream/daydream1_cmr.las` | Daydream 1 processed CMR summary, 3755-4145 m. |
| `daydream/daydream1_cmr_shallow.las` | Daydream 1 processed CMR summary, 2839.5-3050 m. |
| `phillips/` | Seven small NMR, paired core, COSTA capillary-pressure and Arab D Thomeer-parameter (Clerke et al., 2008) reference datasets from Craig Phillips. See `phillips/README.md` for provenance, units and limitations; CSV and Excel paths are available through `sample()`. |
| `epslog/` | EDE-01 XRF, grain-size estimates, scanner strength and probe permeability, with matching composite well logs from NLOG.NL. See `epslog/README.md`; discover with `list_samples("epslog")`. |
| `formations_30_6-5.csv` | Formation tops for 30/6-5, from the NPD stratigraphic picks. The Brent Group (Ness and Etive formations, 2841-2958 m) is `BRENT GP.` as Sodir lists it; the picks file labels it `BAAT GP.`. The Statfjord Group keeps the picks' label `Statfjord Fm.`. |
| `formations_15_9-14.csv`, `formations_16_7-1.csv`, `formations_25_5-1.csv`, `formations_25_5-3.csv` | Formation tops of the other GeoLink wells: names and tops from the NPD stratigraphic picks, as for 30/6-5; base depths and parent groups from Sodir FactPages. The Zechstein Group of 16/7-1 is not in the picks and is Sodir's row. The 25/5-1 Utsira top is the picks' 612 m; Sodir now lists 444 m. Measured depth in m. |
| `epslog/formations_ede-01.csv` | Lithostratigraphy of EDE-01 from NLOG.NL: 28 units with top and base, along-hole depth in m from the rotary table, as the logs. |
| `formation_pressure/` | MDT pressure stations for 35/11-13 and 35/11-10, without fluid interpretation (Tutorial 15 infers the contacts from the pressures), and three raw MDT pretest records from IODP Hole C0009A (original DLIS and LAS copies). See `formation_pressure/README.md`. |
| `formations_costa.csv` | The KHARAIB-2 interval of each Costa well (first to last logged sample, in ft), as a multi-well table: `pp.read(pp.sample("HW-3"), formations=pp.sample("formations_costa"))` selects the row for the well. |
| `lithology_30_6-5.csv` | Per-interval lithology for 30/6-5. |

## Repository fixtures

Large LAS/DLIS test files use the same domain folders as the bundled
samples but are explicitly catalogued and resolved separately, so they are
never confused with installed samples:

```python
from petrophys.datasets import integration_fixture

path = integration_fixture("daydream1_fmi_processed_dynamic_image.dlis")
```

A source checkout's copy is used when it is complete; otherwise the file is
downloaded once into `data_dir()` (`PETROPHYS_DATA_DIR`) from `DATA_URL`
(`PETROPHYS_DATA_URL`) and checked against its SHA-256. See `daydream/README.md` for
provenance, checksums, and validation commands.

The Costa wells are all retained intentionally: the public multiwell notebooks
load and compare the complete 17-well set. The larger external GeoLink
development collection is not a repository dependency.
