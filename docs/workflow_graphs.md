# Workflow graphs

`pp.interpret(well)` runs the **dynamic workflow**: one call that reads what the
well actually holds and builds the interpretation from it. Each step checks its
inputs before it runs, picks its method from the curves and values it finds
(your settings first, then the LAS header, then estimates from the logs), and
records what it did. A step that cannot run is skipped with the reason, and the
steps after it work with what is there. A well with gamma ray and resistivity
only gets clay volume and a reduced interpretation; a well with a full suite,
core and header parameters gets calibrated porosity, permeability and pay.

These graphs are the blueprint of that run, one per stage, drawn from the code
of `DynamicWorkflow`. They show the default run (`calculation_profile="current"`);
the [benchmark profiles](benchmark_context.md) differ in places.

```{mermaid}
flowchart LR
    a(["a curve on the well"]):::inp
    b(["a setting or<br/>header value"]):::par
    c["a calculation"]:::calc
    d{"a decision"}:::dec
    e[["a curve the<br/>step writes"]]:::out
    f["a skip or warning<br/>on the record"]:::skip
    a ~~~ b ~~~ c ~~~ d ~~~ e ~~~ f
```

Solid arrows are always taken. A dotted arrow is a route the workflow chooses
from the data: a condition, a fallback, or a setting you gave.

(workflow-graph-overview)=
## The whole run

The steps run in this order. Each one reads the curves the steps before it
wrote, so the order is the dependency chain: porosity needs clay volume,
saturation needs porosity and Rw, net pay needs saturation.

```{mermaid}
flowchart TB
    IN(["Well: curves and LAS header"]):::inp
    SET(["Your settings"]):::par
    IN --> PREP
    SET --> PREP
    subgraph PREP["Prepare the well"]
        direction LR
        p1["normalization<br/>names, units,<br/>implausible values"]:::calc --> p2["input_context<br/>lithology log<br/>or intervals"]:::calc --> p3["temperature"]:::calc --> p4["bad_hole"]:::calc
    end
    subgraph ROCK["Rock"]
        direction LR
        r1["vclay"]:::calc --> r2["rcl"]:::calc --> r3["rmf"]:::calc --> r4["hc_correction<br/>opt-in"]:::calc --> r5["porosity"]:::calc --> r6["lithology"]:::calc --> r7["core_correction"]:::calc
    end
    subgraph FLUID["Water and saturation"]
        direction LR
        f1["rw"]:::calc --> f2["invasion"]:::calc --> f3["saturation"]:::calc
    end
    subgraph RES["Reservoir"]
        direction LR
        q1["permeability"]:::calc --> q2["rock_quality"]:::calc --> q3["bvw"]:::calc --> q4["mhi"]:::calc --> q5["net_pay"]:::calc
    end
    PREP -->|"TEMP, BAD_HOLE"| ROCK
    ROCK -->|"VCL, RMF, PHIT, PHIE,<br/>mineral volumes, PHIE_CC"| FLUID
    FLUID -->|"RW, SW, SXO"| RES
    RES --> OUT[["DynamicWorkflowResult<br/>curves, trace, warnings"]]:::out
```

Every step in that chain passes the same gate:

```{mermaid}
flowchart TB
    s(["next step"]):::calc --> g1{"Named in<br/>skip_steps?"}:::dec
    g1 -.->|"yes"| k1["skipped:<br/>Disabled in skip_steps"]:::skip
    g1 -.->|"no"| g2{"Its inputs<br/>on the well?"}:::dec
    g2 -.->|"no"| k2["skipped, with what<br/>is missing"]:::skip
    g2 -.->|"yes"| run["run the step"]:::calc
    run --> rec[["trace: method, inputs,<br/>outputs, parameters,<br/>decisions"]]:::out
    run -.->|"an assumed value"| w["warning names<br/>the assumption"]:::skip
    run -.->|"the step fails"| e["error recorded;<br/>the run continues"]:::skip
```

`result.print_trace()` prints that record; `result.specific_steps_skipped`
holds each skip reason. The steps `spectral_gamma`, `elemental_spectroscopy`
and `porosity_refinement` are listed in the trace as skipped: spectral gamma
and spectroscopy have their own functions
(`interpret_spectral_gamma`, `interpret_elemental_spectroscopy`), and porosity
is computed once. With `zones=` (or `RW_Z1`-style zones in the header), the
workflow runs the whole well, then runs it again with each zone's settings and
takes that zone's depths from that run.

## Reading and quality control

The `normalization` step standardizes the curves before anything is computed.
It does not shift or rescale logs between wells.

```{mermaid}
flowchart TB
    file(["LAS, DLIS, CSV<br/>or Excel"]):::inp --> read["pp.read<br/>names and units as in the file"]:::calc
    read --> chk{"Depth index and<br/>finite log samples?"}:::dec
    chk -.->|"no"| stop["run stops<br/>with an error"]:::skip
    chk -.->|"yes"| alias["Standard name for each curve<br/>from the alias table<br/>(AT90, ILD, LLD → RDEP ...)"]:::calc
    alias --> unit["Standard units: g/cm3, v/v,<br/>us/ft, in, ohm.m, degF<br/>depth kept in the file's unit"]:::calc
    unit --> nss{"Sandstone-scale<br/>neutron?"}:::dec
    nss -.->|"NPSS, CNSS"| lime["to limestone scale<br/>(Por-11), warning"]:::calc
    nss -.->|"no"| scr
    lime --> scr["Nulls to NaN; percent<br/>porosity to fraction"]:::calc
    scr --> rng{"Samples outside<br/>plausible range?"}:::dec
    rng -.->|"some"| m1["those samples masked"]:::calc
    rng -.->|"half or more"| m2["whole curve masked,<br/>warning"]:::skip
    rng -.->|"none"| ceil
    m1 --> ceil
    m2 --> ceil
    ceil{"Resistivity held at<br/>a tool ceiling?"}:::dec
    ceil -.->|"yes"| m3["ceiling samples masked,<br/>warning"]:::skip
    ceil -.->|"no"| std
    m3 --> std[["RHOB, NPHI, GR, RDEP, DTC,<br/>PEF, CALI ... added beside<br/>the vendor curves"]]:::out
```

Bad hole is flagged, not repaired: no curve is masked, and the flag removes
samples from net pay and from the neutron-density clay-point pick.

```{mermaid}
flowchart TB
    bs(["BS curve, header bit<br/>runs or header BS"]):::inp --> bit["Bit size per depth;<br/>a header size outside<br/>3 to 36 in is ignored"]:::calc
    cali(["CALI"]):::inp
    drho(["DRHO"]):::inp
    can{"DRHO, or CALI with<br/>a known bit size?"}:::dec
    bit --> can
    cali --> can
    drho --> can
    can -.->|"neither"| sk["bad_hole skipped<br/>(no size is assumed)"]:::skip
    can -.->|"yes"| t1["CALI - BS above 1.5 in<br/>where the bit size is known"]:::calc
    can -.->|"yes"| t2["abs(DRHO) above 0.15 g/cm3"]:::calc
    can -.->|"yes"| t3["BS above 17.5 in"]:::calc
    t1 --> any["any test true"]:::calc
    t2 --> any
    t3 --> any
    any --> bh[["BAD_HOLE"]]:::out
    bh -.-> np["left out of net reservoir<br/>and net pay, warning<br/>with the thickness removed"]:::skip
```

## Temperature

```{mermaid}
flowchart TB
    tg(["temperature_gradient<br/>or header TGRAD"]):::par
    bht(["bht or header BHT"]):::par
    td(["td, header TD or<br/>deepest log sample"]):::par
    ts(["surface_temp<br/>default 68 degF"]):::par
    tlog(["TEMP log"]):::inp
    g{"Gradient set<br/>by you?"}:::dec
    tg --> g
    g -.->|"yes"| p1["T = Tsurf + G x depth"]:::calc
    g -.->|"no"| b{"BHT?"}:::dec
    bht --> b
    b -.->|"yes"| p2["T = Tsurf + (BHT - Tsurf)<br/>x depth / TD"]:::calc
    td --> p2
    b -.->|"no"| h{"Header TGRAD?"}:::dec
    h -.->|"yes"| p1
    h -.->|"no"| p3["30 degC/km assumed"]:::skip
    ts --> p1
    ts --> p2
    ts --> p3
    p1 --> prof["temperature profile<br/>(measured depth)"]:::calc
    p2 --> prof
    p3 --> prof
    prof --> l{"TEMP log at least<br/>half logged, and no<br/>bht or surface_temp set?"}:::dec
    tlog --> l
    l -.->|"yes"| uselog["TEMP = the log,<br/>gaps filled by<br/>the shifted profile"]:::calc
    l -.->|"no"| useprof["TEMP = the profile"]:::calc
    uselog --> temp[["TEMP (degF)"]]:::out
    useprof --> temp
```

Every resistivity temperature correction downstream (Rmf, Rw, the SP
constant) reads this profile.

## Clay volume

```{mermaid}
flowchart TB
    gr(["GR (else CGR, SGR)"]):::inp
    nd(["NPHI and RHOB"]):::inp
    sp(["SP"]):::inp
    grs(["gr_min, gr_max<br/>yours or header"]):::par
    gq{"GR endpoints<br/>given?"}:::dec
    gr --> gq
    grs --> gq
    gq -.->|"yes"| gset["used as given"]:::calc
    gq -.->|"no"| gpick["P5 and P95 of GR;<br/>clean at most 20 API,<br/>shale at least 100 API"]:::calc
    gset --> igr["IGR, linear by default<br/>(Larionov, Stieber, Clavier<br/>with gr_method)"]:::calc
    gpick --> igr
    igr --> vgr[["VCL_GR"]]:::out
    nd --> cl{"Clay point: nd_clay,<br/>else median of 20 or more<br/>good-hole shale samples"}:::dec
    cl -.->|"found, 0.10 v/v or more<br/>above the clean line"| tri["neutron-density triangle<br/>on the matrix clean line<br/>(sandstone by default)"]:::calc
    cl -.->|"fewer than 20 samples"| def["default clay point<br/>(2.62, 0.38)"]:::calc
    def --> tri
    cl -.->|"picked point closer<br/>than 0.10 v/v to the line"| near["VCL_ND on the default point,<br/>reported but left out of VCL<br/>when GR or SP exists; warning"]:::skip
    tri --> vnd[["VCL_ND"]]:::out
    sp --> kcl{"Clay or KCl<br/>in the mud?"}:::dec
    kcl -.->|"yes"| nosp["SP not used"]:::skip
    kcl -.->|"no"| vspc["(SPclean - SP) /<br/>(SPclean - SPshale)"]:::calc
    vspc --> vsp[["VCL_SP"]]:::out
    vgr --> mn["VCL = the lower of<br/>VCL_GR and VCL_ND<br/>at each depth"]:::calc
    vnd --> mn
    vsp -.->|"fills depths with<br/>neither; joins the minimum<br/>when you set both SP lines"| mn
    mn --> vcl[["VCL"]]:::out
    vcl --> rcl{"Lithology log?"}:::dec
    rcl -.->|"yes"| r1["Rcl = median RDEP<br/>in shale samples"]:::calc
    rcl -.->|"no"| r2["Rcl = median RDEP<br/>where VCL above 0.9"]:::calc
    r1 -.->|"no samples"| r3["Rcl = 5.0 ohm.m"]:::skip
    r2 -.->|"no samples"| r3
```

Taking the lowest clay estimate is the usual guard against radioactive sands
and gas effects, each of which pushes one indicator up. Rcl feeds the shaly-sand
saturation equations; `rtsh` replaces it.

## Mud filtrate and invasion

```{mermaid}
flowchart TB
    obm{"mud_type = OBM?"}:::dec
    obm -.->|"yes"| o["Rmf = 200 ohm.m;<br/>no Sxo, no MHI,<br/>no SP or Rxo/Rt Rw"]:::calc
    obm -.->|"no, water-based"| src{"First source found"}:::dec
    src -.->|"rmf_at_meas_temp"| arps["Arps along the<br/>temperature profile<br/>from its measured temperature"]:::calc
    src -.->|"rmf_salinity_ppm"| sal["Bateman-Konen<br/>salinity to resistivity"]:::calc
    src -.->|"rmf_chlorides_mg_l"| chl["chlorides to NaCl ppm,<br/>then Bateman-Konen"]:::calc
    src -.->|"rm"| rm["Rmf = K x Rm<br/>K 0.75 fresh, 0.85 salt"]:::calc
    src -.->|"header RMF, FLSAL,<br/>CLFL or RM, in that order"| arps
    src -.->|"none"| sk["rmf skipped:<br/>no RMF curve"]:::skip
    sal --> arps
    chl --> arps
    rm --> arps
    o --> rmf[["RMF"]]:::out
    arps --> rmf
    rxo(["RXO, else RSHA, RESS,<br/>else RMED"]):::inp --> ir["Rxo / Rt"]:::calc
    rt(["RDEP"]):::inp --> ir
    ir --> inv[["INVASION_RATIO"]]:::out
    ir -.-> cls["trace: share of samples<br/>below 0.8, 0.8 to 1.2,<br/>above 1.2"]:::calc
```

A measured temperature that is not given defaults to the header RMFT or MFST,
then 75 degF. Settings you give outrank header values.

## Porosity

```{mermaid}
flowchart TB
    hc{"apply_hc_correction<br/>and an SXO curve?"}:::dec
    hc -.->|"yes"| hcc["NPHI_HC, RHOB_HC<br/>hydrogen index: oil 1.0, gas 0.3<br/>density: oil 0.8, gas 0.2"]:::calc
    hc -.->|"no, default"| logs(["NPHI, RHOB, DTC"]):::inp
    hcc --> mat
    logs --> mat{"Matrix at each depth"}:::dec
    mat -.->|"lithology log or intervals"| m1["that rock's endpoints;<br/>evaporites at log density"]:::calc
    mat -.->|"no lithology log"| m2["matrix_type,<br/>sandstone by default"]:::calc
    mat -.->|"halite on the logs"| m3["halite endpoints"]:::calc
    m1 --> comp["PHIN = NPHI - NPHI_ma<br/>PHID = (rho_ma - RHOB) / (rho_ma - rho_fl)<br/>PHIS = Wyllie on DTC"]:::calc
    m2 --> comp
    m3 --> comp
    comp --> w{"Logs at the depth"}:::dec
    w -.->|"PHID and PHIN"| x{"PHID above<br/>PHIN + 0.05?"}:::dec
    x -.->|"no"| avg["PHIT = 0.6 PHID + 0.4 PHIN"]:::calc
    x -.->|"yes, oil"| dd["PHIT = PHID"]:::calc
    x -.->|"yes, hc_type gas"| rms["PHIT = RMS of PHID, PHIN"]:::calc
    w -.->|"one log"| one["PHIT = that log<br/>(neutron only: warning)"]:::calc
    w -.->|"sonic only"| son["PHIT = PHIS"]:::calc
    avg --> phit[["PHIT"]]:::out
    dd --> phit
    rms --> phit
    one --> phit
    son --> phit
    pc{"Clay porosity phi_cl"}:::dec
    pc -.->|"set by you"| pce["as given"]:::calc
    pc -.->|"header PNSH, RBSH"| pch["PHIT of the<br/>header shale point"]:::calc
    pc -.->|"shale samples on the well"| pcs["mean PHIT of<br/>shale samples"]:::calc
    pc -.->|"none"| pcd["0.15"]:::skip
    phit --> eff["PHIE = PHIT - VCL x phi_cl"]:::calc
    pce --> eff
    pcs --> eff
    pch --> eff
    pcd --> eff
    eff --> phie[["PHIE"]]:::out
    comp -.->|"sonic present"| sec[["PHI_SEC = PHIT - PHIS"]]:::out
```

## Lithology and minerals

```{mermaid}
flowchart TB
    dom{"Lithology domain:<br/>yours, header, else clastic"}:::dec
    dom -.->|"carbonate"| carb["calcite and dolomite from<br/>RHOB and closure with<br/>VCL and PHIE"]:::calc
    dom -.->|"clastic or evaporite"| scr["PEF and DTC range screens;<br/>PEF set aside in barite mud"]:::calc
    dom -.->|"auto"| auto["resolved from intervals,<br/>lithology log or core<br/>grain density"]:::calc
    auto -.-> carb
    auto -.-> scr
    scr --> q{"NPHI and PHIE<br/>at the depth?"}:::dec
    q -.->|"yes"| fix["weighted least squares,<br/>VCL and PHIE fixed:<br/>RHOB, NPHI, U = PEF x RHOB,<br/>DT beside PEF"]:::calc
    q -.->|"no"| open["porosity solved with<br/>the minerals (core<br/>porosity fixes it)"]:::calc
    fix --> clo{"Minerals close within<br/>0.05 of 1 - VCL - PHIE?"}:::dec
    open --> clo
    carb --> clo2{"RHOB misfit<br/>within 0.02?"}:::dec
    clo -.->|"no"| un["unsolved: NaN,<br/>QC flag"]:::skip
    clo2 -.->|"no"| un
    clo -.->|"yes"| vol[["VQUAR, VCALC,<br/>VDOLO, VANHY"]]:::out
    clo2 -.->|"yes"| vol
    vol --> lit{"Lithology log<br/>or intervals given?"}:::dec
    lit -.->|"no"| litho[["LITHO<br/>named from the volumes"]]:::out
    lit -.->|"yes"| keep["the given lithology<br/>is kept"]:::calc
```

Anhydrite is kept only where RHOB is above 2.85 g/cm3 and NPHI below 0.12;
elsewhere the sample is solved again without it. A lithology log does not
replace the mineral volumes; it sets the matrix, the Archie parameters and the
cutoffs at each depth.

## Core calibration

```{mermaid}
flowchart TB
    core(["Core porosity PHIC, CPOR<br/>(peer wells with use_peer_core)"]):::inp
    core --> fit["fit core porosity =<br/>A x PHIT + B: by formation,<br/>then peer wells, then whole well"]:::calc
    fit --> gate{"8 or more pairs, A above 0,<br/>r squared 0.5 or more?"}:::dec
    gate -.->|"no"| rej["model rejected:<br/>no PHIE_CC there"]:::skip
    gate -.->|"yes"| pcc[["PHIE_CC = PHIT_CC<br/>- (PHIT - PHIE)"]]:::out
    gate -.->|"core permeability,<br/>3 plugs or more"| kcc[["PERM_CC:<br/>log k = A phi + B<br/>inside the plugs' range"]]:::out
```

Rw, saturation, rock quality and net pay read PHIE_CC first where it exists.

## Formation water resistivity

```{mermaid}
flowchart TB
    r1{"rw set?"}:::dec
    r1 -.->|"yes"| given["Rw corrected from<br/>its measured temperature"]:::calc
    r1 -.->|"no"| r2{"Header RW?"}:::dec
    r2 -.->|"yes"| given
    r2 -.->|"no"| r3{"salinity_ppm?"}:::dec
    r3 -.->|"yes"| salt["Bateman-Konen<br/>at each depth's T"]:::calc
    r3 -.->|"no"| r4{"Water-based mud<br/>and an RMF curve?"}:::dec
    r4 -.->|"yes, SP and no<br/>clay or KCl in mud"| sp["SSP in clean water sand<br/>Rwe = Rmfe / 10^(-SSP/K)<br/>K = 61 + 0.133 T<br/>Rmfe, Rw: Bateman-Konen"]:::calc
    sp -.->|"half or more outside<br/>0.01 to 10 ohm.m"| rxo
    r4 -.->|"yes, no SP"| rxo["Rw = Rmf x Rt / Rxo<br/>in clean water sand"]:::calc
    r4 -.->|"no"| rwa
    rxo -.->|"no samples"| rwa{"Clean porous samples<br/>VCL below 0.3,<br/>PHIE above 0.05?"}:::dec
    rwa -.->|"yes"| p5["Rwa = RDEP x PHIE^m / a<br/>at 75 degF; P5 of the well<br/>gives one water salinity"]:::calc
    rwa -.->|"no"| d["Rw = 0.05 ohm.m assumed"]:::skip
    given --> prof["one salinity, carried along<br/>the temperature profile"]:::calc
    salt --> prof
    sp --> prof
    rxo --> prof
    p5 --> prof
    d --> prof
    prof --> rw[["RW"]]:::out
    p5 -.-> warn["warning: one water<br/>for the whole well"]:::skip
    given -.-> chk["Rwa check: warns when<br/>clean rock disagrees<br/>with the Rw used"]:::skip
```

A given Rw without a temperature is taken at the median formation temperature,
with a warning. The SP relation holds between the equivalent resistivities
Rmfe and Rwe of the two waters (Schlumberger charts SP-1 and SP-2): Rmf is
converted to Rmfe and Rwe to Rw at 75 degF with the fits of Bateman and Konen
(1977), at the median temperature of the clean water sands the SP line is
read in, and the Rw becomes one salinity. The salinity of the Rw used also
chooses the shaly-sand saturation equation.

## Water saturation

```{mermaid}
flowchart TB
    rt(["RDEP (else RT)"]):::inp
    phie(["PHIE_CC, else PHIE"]):::inp
    rw(["RW"]):::inp
    amn(["a, m, n: yours or<br/>header A, M, N"]):::par
    amn --> coef{"Set for this<br/>lithology?"}:::dec
    coef -.->|"no"| amnd["defaults by lithology:<br/>sandstone 0.81, 2, 2<br/>carbonate, shale 1, 2, 2"]:::calc
    coef -.->|"yes"| model
    amnd --> model{"sw_model"}:::dec
    rt --> model
    phie --> model
    rw --> model
    model -.->|"a named model"| named["that equation<br/>at every depth"]:::calc
    model -.->|"auto, default"| v{"VCL below the routing cutoff?<br/>vcl_cutoff, else 0.3<br/>(per depth)"}:::dec
    v -.->|"yes"| archie["Archie on PHIE"]:::calc
    v -.->|"no"| c{"Carbonate<br/>and rwb given?"}:::dec
    c -.->|"yes"| dw["Dual Water on PHIT"]:::calc
    c -.->|"no"| ws{"cec and b_coeff<br/>given?"}:::dec
    ws -.->|"yes"| wxs["Waxman-Smits"]:::calc
    ws -.->|"no"| s{"Water salinity<br/>20,000 ppm or more?"}:::dec
    s -.->|"yes"| sim["Simandoux"]:::calc
    s -.->|"no or unknown"| ind["Indonesia"]:::calc
    named --> sw
    archie --> sw
    dw --> sw
    wxs --> sw
    sim --> sw
    ind --> sw
    sw[["SW<br/>1 where PHIE below 0.01"]]:::out
    sw --> x{"Rxo curve and<br/>an RMF curve?"}:::dec
    x -.->|"yes"| sxa["Sxo = Archie on Rxo, Rmf<br/>at least SW"]:::calc
    x -.->|"no"| sxq["Sxo = SW^(1/5)<br/>quick-look"]:::calc
    sxa --> sxo[["SXO"]]:::out
    sxq --> sxo
    sw --> bvw[["BVW = PHIE x SW"]]:::out
    sxa -.->|"measured Sxo only"| mhi[["MHI = SW / SXO"]]:::out
```

Shaly-sand equations take Rsh from the clay-volume step (`rtsh` replaces it).
No shoulder-bed or invasion correction is applied to Rt.

## Permeability and rock quality

```{mermaid}
flowchart TB
    s1{"Irreducible Sw"}:::dec
    s1 -.->|"swirr set"| sg["as given"]:::calc
    s1 -.->|"SWIRR curve or NMR"| sc["from the curve"]:::calc
    s1 -.->|"neither"| bk["Buckles: BVW of<br/>hydrocarbon-bearing reservoir<br/>(RT above 5 ohm.m) / PHIE"]:::calc
    bk -.->|"10 samples or fewer"| s20["0.20 assumed"]:::skip
    sg --> eq
    sc --> eq
    bk --> eq
    s20 --> eq
    eq{"perm_method"}:::dec
    eq -.->|"auto, default"| coates["Coates-Denoo<br/>k = 10^4 phi^4 ((1 - Swirr)/Swirr)^2<br/>then Timur, then VCL-porosity"]:::calc
    eq -.->|"named"| one["that equation"]:::calc
    coates --> perm[["PERM, at most 10,000 mD"]]:::out
    one --> perm
    cc(["PERM_CC from<br/>core calibration"]):::inp
    perm --> k["k = PERM_CC where it exists,<br/>else PERM"]:::calc
    cc --> k
    k --> rq[["RQI = 0.0314 sqrt(k / phi)<br/>PHI_Z = phi / (1 - phi)<br/>FZI = RQI / PHI_Z"]]:::out
```

PERM is an empirical curve at every depth; core permeability gives the
separate PERM_CC, and a carbonate without it is flagged with a warning.

## Net reservoir and net pay

```{mermaid}
flowchart TB
    cut{"Cutoffs: yours or<br/>header, else by<br/>lithology family"}:::dec
    cut -.->|"clastic"| cl["VCL below 0.40<br/>PHIE above 0.08<br/>SW below 0.60"]:::calc
    cut -.->|"carbonate"| ca["VCL below 0.30<br/>PHIE above 0.045<br/>SW below 0.70"]:::calc
    cut -.->|"given"| gv["your values"]:::calc
    cl --> nr
    ca --> nr
    gv --> nr
    nr[["NET_ROCK: VCL cutoff"]]:::out --> nres[["NET_RES: and PHIE cutoff"]]:::out --> npay[["NET_PAY: and SW cutoff"]]:::out
    ex1["evaporite group or halite<br/>on the logs: out of all three"]:::skip
    ex2["coal (group or logs), igneous<br/>group and BAD_HOLE:<br/>out of reservoir and pay"]:::skip
    ex1 -.-> nr
    ex2 -.-> nres
    npay --> exc[["NET_EXCLUSION, SEALFLAG<br/>(VCL 0.8 or more),<br/>CROSSOVER_FLAG"]]:::out
```

Each sample takes the cutoffs of its own lithology family, so a well with
sandstone and limestone intervals is cut with both sets. `result.formation_summary()`
and `result.zone_summary()` total the flags by interval.

## Outside the default run

These methods are in the library and you call them yourself; `pp.interpret`
does not run them.

| Task | Function |
|---|---|
| Log normalization between wells | `petrophys.preprocessing.normalization.normalize_log` |
| Log-to-log depth matching | `petrophys.preprocessing.quality.depth_match` |
| Core-to-log depth matching | `petrophys.interpretation.core_analysis.find_core_depth_shift` |
| Masking curves in bad hole | `petrophys.preprocessing.quality.mask_bad_hole_curves` |
| Pickett plot for Rw, m and n | `petrophys.interpretation.electrical.cementation.pickett_analysis`, `petrophys.visualization.pickett_plot` |
| Lithology crossplot charts | `petrophys.interpretation.lithology.nd_crossplot_data`, `mn_crossplot_data`, `pef_crossplot_data` |
| Impermeable-rock flag | `petrophys.interpretation.permeability.flag_impermeable` |
| Spectral gamma and elemental spectroscopy | `petrophys.interpretation.geochemistry.interpret_spectral_gamma`, `interpret_elemental_spectroscopy` |

To fix methods and parameters, or add steps of your own, see
[Custom workflows](custom_workflows.md).
