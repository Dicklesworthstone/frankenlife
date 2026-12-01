# FrankenLife Version 3 & V3.1 (`field-ecology-v3`) Emergence & Modular A/B Campaign

> **Date:** 2026-11-30  
> **Hardware:** Remote `trj` (2× NVIDIA GeForce RTX 4090, 24.6 GiB VRAM each, `sm_89` Ada Lovelace, CUDA 12.4) & local Mac Studio (Apple M5 Ultra, 36 CPU cores, 256 GiB unified RAM, Metal)  
> **Non-Affiliation Notice:** Inspired as design evidence by Fraser Price's Neural-Kimchi-4B videos (`video_examples_from_fraser/`, Sep 16–Nov 30 2026). FrankenLife `field-ecology-v3` implements an original, explicit, energy-conserving rule set and claims zero numerical parity or affiliation with Neural-Kimchi-4B.

---

## Executive Summary (Strictly Separated Four Claims + Performance)

Per `AGENTS.md` and plan §15/§21, every result below is separated into its exact claim class and labeled **Observed**, **Derived**, **Target**, or **Hypothesis**:

### 1. Rules Claim (**Observed**)
- Every `field-ecology-v3` / V3.1 run obeys `INV-01`..`INV-15` strictly:
  - `INV-08` (pure-field mediation): zero direct pairwise forces, adhesion, collisions, or predation (`[contact]` is rejected by `flife-core` schema validation).
  - `INV-03` (energy conservation): conserved field energy (`e`) and 8D chemical moments (`m_0..m_7`, `‖m‖₂ ≤ e`) obey exact two-pass demand/grant uptake, clipped toxicity (`C.2`), symplectic waste recycling, non-suicidal lytic recycling (`symplectic` or `forward-kin`), Beer-Lambert optical canopy shading (`Flow::SourcePower`), symmetric doubly-stochastic tight-junction face conductance (`phi(rho) = 0.04 + 0.96 / (1 + kappa * rho)`), and thermodynamically paid morphogen secretion (`Flow::Signaling`). Reference CPU tick residual holds at `< 1e-6` relative (`flife-cli --test v3_cli`, `flife-field --test v3_field`).
  - `INV-12` (capacity transparency): **zero** capacity-refused births (`refused_births = 0`) across all V3.0 (26 runs) and V3.1 (14 calibration, flagship `512×512`, and Gate G9/A-B runs); populations self-regulated solely via conservation of energy.
  - `INV-13` (independent neural controllers): every live organism carries its own heritable F16 skip-recurrent MLP weights (`H=24` → `3,628` params/org; `H=16` → `2,692` params/org); zero shared policies.
  - `INV-09` (pure presentation): Voronoi cellular (`cellular`, with `color_mode = "species" | "epigenetic" | "lineage"`), unclipped `spheres`, `points`, `raw-energy`, `morphogen-0..3`, `pressure`, and `vorticity` views read immutable `.v3epoch` / Checkpoint v4 snapshots without ever altering scientific state.

### 2. Implementation Claim (**Observed**)
- **V3.1 Gate G4 Cross-Backend Parity** verified with **all 6 V3.1 morphogenesis mechanisms active simultaneously** (`sensing_mode = "weber-fechner"`, `canopy_shading = 0.75`, `tight_junction_kappa = 1.5`, `genome_mutation_probability = 0.12`, `chemistry_mutation_probability = 0.04`, `strict_trophics = true`, `lysis_mode = "symplectic"`, `color_mode = "species"`, 40 full ticks with active births):
  - Reference CPU vs **Apple M5 Ultra Metal (`#![forbid(unsafe_code)]`)** (`flife-backend-metal --test v3_metal`): **exact `446 == 446` live organisms**, **exact `190 == 190` births (`pop_rel = 0.000e0`)**, `total_energy_rel_diff = 1.791e-5`.
  - Reference CPU vs **NVIDIA RTX 4090 CUDA** (`cuda/flife_cuda_v3`, 0 compiler warnings, `compute-sanitizer --tool memcheck`: **0 errors**): **exact `257 == 257` live organisms**, `field_energy = 12,178.503767` (CPU) vs `12,178.50382` (CUDA, **`4.3e-9` relative diff**), `rms_vorticity = 0.0106109917` vs `0.0106109898`; CUDA → `.v4` → CPU resume verified clean (`ledger_residual = 1.35e-4`).
- **V3.0 Gate G4 Baseline Parity** (`chambers-v3`, 30 ticks, 512 orgs, 64×64):
  - Reference CPU vs 1× RTX 4090 CUDA: `512==512`, `tot_rel = 3.55e-7`, `fe_rel = 5.51e-6`; 1× vs 2× P2P CUDA matched `352,987 == 352,987` across 250 ticks at 400k scale (`tot_rel = 2.89e-10`).
  - Reference CPU vs Apple M5 Ultra Metal: `512==512`, `tot_rel = 5.81e-7`, `fe_rel = 5.97e-6`, `vort_rel = 1.64e-5`.
- **Unit, Property, & Backward-Compatibility Verification:** All 30/30 V3/V3.1 integration tests pass across all 8 Rust crates (`v3_config`, `v3_field`, `v3_mutation`, `v3_neural`, `v3_world`, `v3_cellular`, `v3_metal`, `v3_cli`); `cargo clippy --workspace --lib --bin flife -- -D warnings` exits with **0 warnings**; all `field-ecology-v1*` and `field-ecology-v2*` configurations stay untouched and byte-identical.

### 3. Ecological Claim (**Observed** — V3.1 Modular A/B Proofs & Gate G9 Controls)

#### A. V3.1 First-Principles Morphogenesis Mechanisms (All Modular Option A vs Option B)
Diagnosing V3.0's failure modes (solid rainbow-confetti droplets, Michaelis gradient collapse, suicidal lysis, and zero compartment sealing) led to 6 purely physical, energy-conserving V3.1 upgrades, every one exposed as a modular `--ab KEY=VALUE` switch:

1. **Weber-Fechner Scale-Invariant 4-Octave Morphogen Sensing (`--ab morph-sense=weber-fechner | michaelis`):** Replaces saturating Michaelis gradients (`s_0 ∇s / (s + s_0)^2`, which collapsed `100–10,000×` on dense colonies and long-range octaves) with fold-change `sn = ln(1 + s/s_0) / (1 + ln(1 + s/s_0))` and SO(2)-clamped `L_k ∇ ln(s_k + s_0)` (`L_k = sqrt(D_k / λ_k)`).
2. **Clonal Somatic Fidelity + Germline Speciation Rate (`--ab fidelity=tight | clonal | drift`):** Decouples per-birth mutation probability (`0.05` genome / `0.01` chemistry under `tight`) via isolated `LaneKind::Attempt` RNG addressing, curing the Eigen error-threshold meltdown that scrambled V3.0 sibling chemistry and behavior on every cell division.
3. **Strict Trophic Specialization & Non-Suicidal Lysis (`--ab trophics=strict | symplectic | forward-kin | legacy`):** Replaces V3.0's suicidal `-a` lysis with `J a` symplectic partner secretion (zero self-toxicity; nutritious to `+J a` symbionts, toxic to `-J a` rivals) and makes polarized symbiotic/corpse chemistry up to `2.86×` richer than raw neutral light (`eff_max * max(0, cos_a)^2` vs `0.35 * eff_max`).
4. **Symmetric Flux-Form Tight-Junction Permeability (`--ab junctions=<kappa> | off`):** Local cell density attenuates conserved-plane `(e, m_0..m_7)` diffusion via symmetric harmonic face conductance `phi(rho) = 0.04 + 0.96 / (1 + kappa * rho)` (exact `INV-01`/`INV-02`/`INV-03`, zero extra CFL substeps) while leaving morphogens free to diffuse across membranes.
5. **Beer-Lambert Optical Canopy Self-Shading (`--ab shading=<alpha> | off`):** Scales ambient inflow by `exp(-alpha * rho)` before recording exact `Flow::SourcePower`. Calibration discovered an important phase transition: strong shading (`alpha = 0.85–1.15`) suppresses monolayer formation and disperses cells into a uniform gas, whereas `alpha = 0.0` (open damped membranes) or gentle `alpha = 0.18–0.25` (incompressible vortex swimmers & chambers) enables dense membranes while preventing thick core stagnation.
6. **Cubic Hard-Core Sterics at Monolayer Contact (`--ab pressure=cubic --ab pressure-rest=1.0 --ab pressure-kappa=2.5 --ab pressure-gain=3.0`):** Zero steric blow-apart at `rho ≤ 1.0` (letting morphogen chemotaxis weld cells shoulder-to-shoulder into thin 1–3 cell filaments and shells) paired with a steep cubic wall above `rho > 1.0` preventing unbounded multi-cell stacking.

#### B. V3.1 Matched Gate G9 & Option A/B Control Suite (`256×256`, `28,000` founders, `seed = 2026`, `t = 60,000`, RTX 4090)

Every row changes **one** switch relative to the V3.1 hollow-membrane treatment (`Round 3B-0`, `fluid=damped`, `weber-fechner`, `fidelity=tight`, `junctions=2.5`, `strict_trophics`, `cubic rest=1.0`, `shading=0.0`, `power=0.95`, `decay=0.06`, `max-eff=0.62`, `symp-waste=0.85`):

| Condition | Switch Changed | Live Pop | Organism E | Field E | `RMS Vort` | `Epi Var` | Observed Causal Effect vs Treatment |
|---|---|---:|---:|---:|---:|---:|---|
| **V3.1 Treatment** | All V3.1 Option A | **43,654** | **156,376** | **203,595** | **0.469** | **0.239** | Branching hollow-lumen membranes & core-shell tissues in ~70% dark ocean |
| **G9 Control 1** | `model=field-ecology-v3-chemistry-only` | 21,634 | 77,697 | 715,004 | **0.000** | **0.000019** | **-50.4% pop**, `3.5×` worse harvesting, zero vortices/membranes (static founder streaks) |
| **G9 Control 2** | `model=field-ecology-v3-fresh-offspring` | **0** | **0** | 1,038,615 | **0.000** | **0.000** | **Total extinction:** neural heredity is strictly required for survival |
| **V3.1 A/B 1** | `morph-sense=michaelis` | 21,463 | 73,516 | 623,909 | 0.275 | 0.181 | **-50.8% pop**, **-53.0% biomass**, `-41%` vorticity; membrane web collapses into small solid dots |
| **V3.1 A/B 2** | `fidelity=drift` (`p=1.0`) | 33,129 | 115,560 | 325,025 | 0.473 | 0.459 | **-24.1% pop**, **-26.1% biomass**; Eigen error-threshold meltdown restores V3.0 rainbow confetti |
| **V3.1 A/B 3** | `junctions=off` | 43,302 | 146,689 | 204,915 | 0.526 | 0.225 | **-6.2% biomass**, lower `Epi Var` (`0.225` vs `0.239`) without compartment sealing |
| **V3.1 A/B 4** | `trophics=legacy` | 64,396 | 221,621 | 26,942 | 0.510 | 0.204 | Raw sunlight too easy to harvest; biome-locked blobs replace core-shell symbiosis & dark ocean |

*(Honest Failure Disclosure, `Round 3A`: Setting `ambient=neutral` + `power=0.38` + `decay=0.14` + `morph-cost=0.020` + `shading=0.85` simultaneously caused generation-0 extinction (`pop = 0`) under `fluid=damped` and dispersed `mosaic_vortex` into a sparse crystal gas (`pop = 2,561`) because heavy monolayer canopy shading penalized touching cells by `5×` relative to isolated cells. Removing monolayer shading (`shading=0.0`) or setting gentle `shading=0.18–0.25` with `cubic rest=1.0` immediately resolved the dispersion.)*

#### C. V3.1 Flagship `512×512` Long-Horizon Campaign (`100,000` Ticks, `H=16`, `2,692` F16 params/org, Dual RTX 4090)

| Flagship Run | Fluid & Layout | Tick | Live Pop | Org E | Field E | `RMS Vort` | `Epi Var` | Throughput (1× 4090) | Observed Emergent Morphology |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`membranes_512`** (`giant-3m-v3` recipe) | `fluid=damped`, `open`, `shading=0.0` | 100,000 | **122,000** | 434,288 | 1,586,964 | **0.445** (peak `0.546`) | **0.271** (peak `0.273`) | `224–328 tps` | Dozens of discrete free-swimming multi-species core-shell organisms (orange/violet, cobalt/green, gold/magenta-cyan) + ~150-cell hollow sac in ~80% dark ocean; 6-frame `100k→101.5k` motion strip confirms swimming, pseudopod extension, and symbiotic merging |
| **`vortex_chambers_512`** (`chambers-v3` recipe) | `fluid=project`, `4×4 grid`, `g=-0.18`, `shading=0.18` | 100,000 | **128,460** | 457,664 | 1,332,569 | **0.476** (peak `0.506`) | **0.269** (peak `0.270`) | `305–350 tps` | 16 distinct allopatric biomes: hollow magenta arch dome, branching mint-green & white coral filaments, swirling cobalt-silver vortex medusae, doorway-slit shear jets |
| **`vortex_project_256`** (`Round 3B-1`) | `fluid=project`, `open`, `shading=0.25` | 60,000 | 20,768 | 74,528 | 661,586 | **0.245** | 0.136 | `621–705 tps` | ~140-cell self-propelled layered macro-swimmer (magenta/white/cobalt/gold) generating a counter-rotating incompressible Kármán vortex dipole wake |

#### D. Earlier V3.0 Modular A/B Matrix & Gate G9 Highlights (`26` Runs, `20k–50k` Ticks)
- **Fluid (`fluid=project` vs `fluid=damped`):** Compressible momentum-damped fluid (`fluid=damped`) unlocked discrete spinning/fissioning multicellular colonies (`DI = 2.52 -> 4.09`, `void = 68%–75%`, `kin_nn = 82%–92%`), whereas incompressible MAC projection (`fluid=project`) preserves exact `div(u) = 0` vortex streets and chamber gyres.
- **Mutations (`mutations=correlated` vs `mutations=isotropic`):** Correlated neuron/channel/skip-reflex mutations accelerated within-lineage epigenetic differentiation by **`2.5×`** (`epi_within_lineage_std = 0.354` vs `0.142` at `t=20k`).
- **Allopatric Chambers (`layout=grid` vs `layout=open`):** 4×4 slit chambers preserved **`5.4×` higher long-horizon biodiversity** (`eff_lineages = 12.9` vs `2.4` at `t=50k`) and reached `epi_within_lineage_std = 0.596`.

### 4. Visual Claim (**Observed** — Honest Visual Audit Against Fraser References, 2026-11-30)
- **What V3.1 genuinely achieved (100% real simulation output, pure `INV-09` Voronoi cellular presentation with jewel-tone `color_mode = "species"`):**
  1. **Coherent monochrome clonal tissues & multi-species core-shell bodies:** Cured V3.0's rainbow-confetti blobs (`membranes_512_zoom4.png`, `membranes_512_sac_macro.png`, `vortex_project_zoom6.png`), yielding clean single-species tissues (emerald, crimson, magenta, cobalt, amber, porcelain-white) arranged in layered core-shell symbiotic bodies floating in ~75–80% pitch-black ocean.
  2. **Branching hollow-lumen membrane webs & 1-cell curved filaments:** `membranes_damped_wide.png` (`256²`, `t=60k`) and `membranes_512_sac_macro.png` (`512²`, `t=100k`) exhibit winding 1–3 cell filaments, budding umbilical tendrils, hollow dark lumens, and crisp Voronoi intercellular membranes.
  3. **Self-propelled macro-swimmers & allopatric biome divergence:** `vortex_project_wide.png` (`fluid=project`) formed a ~140-cell layered macro-swimmer with a real counter-rotating incompressible vortex dipole wake; `vortex_chambers_512_wide.png` evolved 16 visually distinct chamber ecosystems (hollow magenta arch, mint-white coral filaments, cobalt-silver medusae, doorway shear jets); the 6-frame `membranes_512` motion strip (`t=100,000 → 101,500`) verified coherent swimming, amoeboid extension, and multi-species symbiotic fusion.
- **Honest Assessment of Remaining Differences vs Fraser Price's 1M–3M Videos (Not Yet Achieved):**
  1. **Razor-sharp 1-cell-thick multi-ring bullseyes (`sg_1106_ui_gravity.jpg`, `mb_ring_swimmer_42x_b.jpg`):** V3.1 produces core-shell bodies (dense multi-cell shells enclosing distinct nuclei), hollow sacs, and 1-cell tendrils, but does **not** yet routinely self-assemble multi-ring concentric 1-cell-thick circular membranes separated by wide empty circular moats at 10–30 cell diameters.
  2. **Scale & evolutionary horizon:** Our longest V3.1 flagships ran `122k–128k` live organisms on `512×512` for `100,000` ticks (~6 min on RTX 4090), whereas Fraser's latest videos (`product of your environment`, `matchboard and stone`) run `1,000,000–3,000,000` organisms across ~`1024²–2048²` grids for many hours/millions of steps.
  3. **Tight-knot cell overlap:** Inside the very densest core-shell knots (`rho > 1.8`), a small fraction of cells still pack closely enough to show multi-way Voronoi pie-slices under `cubic rest=1.0`, whereas raising pressure repulsion (`rest=0.65`) widens thin filaments back into sheets.
  4. **Interactive Studio wiring:** Real-time 60fps `MetalV3Engine` rendering is not yet wired directly into the `flife-studio` window; V3 Cinema and stills currently render offline from streamed `.v3epoch` and Checkpoint v4 files.

### 5. Performance Claim (**Observed** on Named Hardware, Full `eval_interval = 1`)

| Hardware & Backend | World & Scale | Params / Org | Measured Throughput | Notes |
|---|---|---|---|---|
| **1× NVIDIA RTX 4090** (`cuda/flife_cuda_v3`, Ada `sm_89`) | `256×256`, `~32k–44k` orgs (V3.1 `fluid=damped`/`project`, `H=24`) | `3,628` F16 | **`512–724 ticks/s`** | `60,000` ticks in ~85–115s; `1,966 tps` on `chemistry-only` |
| **1× NVIDIA RTX 4090** (`cuda/flife_cuda_v3`, Ada `sm_89`) | `256×256`, `100,000` orgs (`H=24`) | `3,628` F16 | **`303.4 ticks/s`** | `606+ tps` aggregate running 2 parallel worlds on 2× 4090 |
| **1× NVIDIA RTX 4090** (`cuda/flife_cuda_v3`, Ada `sm_89`) | `512×512`, `~122k–128k` orgs (V3.1 `H=16`, `100k` ticks) | `2,692` F16 | **`305–350 ticks/s`** | `100,000` ticks in ~5.5 min; `~640 tps` aggregate across 2× 4090 |
| **1× NVIDIA RTX 4090** (`cuda/flife_cuda_v3`, Ada `sm_89`) | `512×512`, `400,000` orgs (`H=16`, cap `3M` = 16.15 GB) | `2,692` F16 | **`109.2 ticks/s`** | `22.5 tps` in 2× RTX 4090 P2P single-world mode (48 GB cap) |
| **Apple M5 Ultra Metal** (`flife-backend-metal`, `#![forbid(unsafe_code)]`) | `256×256`, `~42k` orgs (`H=24`) | `3,628` F16 | **`141–166 ticks/s`** | 100% GPU-resident, single command buffer/tick |
| **Apple M5 Ultra Metal** (`flife-backend-metal`, `#![forbid(unsafe_code)]`) | `256×256`, `100,000` orgs (`H=24`) | `3,628` F16 | **`76.4–110.9 ticks/s`** | Exceeds 60 FPS real-time locally |
| **Apple M5 Ultra Metal** (`flife-backend-metal`, `#![forbid(unsafe_code)]`) | `512×512`, `400,000` orgs (`H=16`) | `2,692` F16 | **`22.3 ticks/s`** | 256 GiB unified RAM single-world capacity headroom |

---

## Complete Quantitative Tables (**Observed**)

### Table 1: V3.0 Flagship Long-Horizon Worlds (25k–50k Ticks, Pre-V3.1 Baseline)

| Run | Hardware | Grid | Tick | Pop | Lineages (Eff) | DI (`Var/Mean`) | Void % | Kin NN % | Clonal Seg | `Epi Within` | `RMS Vort` (`Max`) | `Morph0 CV` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `biosphere-v3` (`fluid=project`) | RTX 4090 | 256² | 50,000 | 63,286 | 73 (19.1) | 0.550 | 26.5% | 52.7% | 0.229 | 0.479 | 0.055 (0.30) | 0.34 |
| `chambers-v3` (`fluid=project`) | RTX 4090 | 256² | 50,000 | 64,559 | 42 (22.7) | 0.672 | 25.8% | 55.6% | 0.230 | 0.420 | 0.210 (2.09) | 0.43 |
| `fluid-membranes-v3` (`fluid=project`) | M5 Ultra Metal | 256² | 50,000 | 58,714 | 61 (19.0) | 0.584 | 28.8% | 45.3% | 0.181 | 0.476 | 0.106 (1.00) | 0.38 |
| `giant-3m-v3` (`fluid=project`) | RTX 4090 | 512² | 25,000 | 340,519 | 1,129 (343.2) | 0.556 | 17.2% | 40.0% | 0.240 | 0.381 | 0.071 (0.38) | 0.28 |
| `damped_bio` (`fluid=damped`) | RTX 4090 | 256² | 50,000 | 44,284 | 15 (2.4) | 4.087 | 70.3% | 90.4% | 0.300 | 0.562 | 0.431 (6.92) | 5.53 |
| `damped_chambers` (`fluid=damped`) | RTX 4090 | 256² | 50,000 | 41,402 | 23 (12.9) | 2.897 | 73.5% | 92.4% | 0.299 | 0.596 | 0.509 (6.86) | 4.26 |
| `damped_giant512` (`fluid=damped`) | RTX 4090 | 512² | 30,000 | 225,852 | 99 (38.2) | 3.624 | 67.3% | 81.8% | 0.250 | 0.577 | 0.394 (7.68) | 3.50 |

### Table 2: V3.0 Complete Modular A/B Matrix & Gate G9 Controls (`256×256`, `16,384` founders, `t = 20,000`, RTX 4090)

| Run / Axis | Switch | Pop | Eff Lin | Field E | Org E | DI | Void % | Kin NN % | Clonal Seg | `Epi Within` | `RMS Vort` | `Morph0 CV` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline A (`s42`)** | Full v3.0 Option A | 63,461 | 148.7 | 3,460 | 223,378 | 0.602 | 28.3% | 46.8% | 0.249 | 0.354 | 0.056 | 0.30 | Reference |
| **Held-Out `s108` / `s2026`** | Full v3.0 Option A | 63,940 / 63,606 | 124 / 128 | 3,328 / 3,398 | 222k / 224k | 0.591 / 0.599 | 27.6% / 28.2% | 50.7% / 46.9% | 0.244 / 0.222 | 0.350 / 0.350 | 0.056 / 0.057 | 0.27 / 0.30 | Replicated (3/3 seeds) |
| **Fluid Option B** | `fluid=damped` | 46,336 | 13.0 | 35,735 | 150,156 | **2.517** | **68.1%** | **82.6%** | 0.247 | **0.466** | **0.418** | **2.99** | Option B wins multicellularity (`4.2×` DI) |
| **Morphogens Option C** | `morphogens=off` | 69,474 | 123.0 | 3,556 | 244,991 | 0.616 | 25.9% | 40.6% | 0.212 | **0.261** | 0.062 | 0.00 | Option A wins (`-26%` `Epi Within`) |
| **Controller Option C** | `controller=feedforward-skip` | 64,103 | 170.1 | 3,393 | 224,703 | 0.599 | 27.8% | 46.1% | 0.261 | **0.000** | 0.058 | 0.30 | Option A wins (zero differentiation) |
| **Mutations Option B** | `mutations=isotropic` | 63,141 | 55.0 | **4,263** | 223,948 | 0.628 | 29.6% | 47.2% | 0.224 | **0.142** | 0.062 | 0.30 | Option A wins decisively (`2.5×` `Epi Within`) |
| **Gate G9 Control 1** | `v3-chemistry-only` | 61,923 | 2,857.5 | **6,122** | 215,003 | 0.593 | 29.2% | 84.3% | 0.491 | **0.005** | **0.000** | 0.22 | Zero motility/vorticity/differentiation |
| **Gate G9 Control 2** | `v3-fixed-controller` | 62,745 | 58.7 | **4,870** | 221,634 | 0.651 | 30.6% | 35.5% | 0.210 | **0.073** | 0.078 | 0.27 | `4.9×` lower `Epi Within` & `+41%` unharvested E |
| **Gate G9 Control 3** | `v3-fresh-offspring` | **49,575** | 796.3 | **14,778** | **127,896** | 0.749 | 42.0% | 28.7% | **0.009** | 0.334 | 0.049 | 0.22 | `-43%` biomass, `28×` lower segregation |
| **Damped Control 3** | `damped` + `morphogens=off` | 49,104 | **1.3** | 69,479 | 153,282 | 3.723 | 68.0% | 95.5% | 0.196 | 0.441 | 0.483 | 0.00 | `10×` biodiversity monoculture collapse |

---

## Reproducible Commands

```bash
# Run V3.1 hollow-membrane biosphere or 4x4 allopatric vortex chambers on Apple Silicon Metal:
flife v3 run presets/biosphere-v3.toml --backend metal \
  --ticks 60000 --every 5000 --epoch-dir /tmp/v3_epochs --render-every 2500
flife v3 run presets/chambers-v3.toml --backend metal \
  --ticks 60000 --every 5000 --epoch-dir /tmp/v3_chambers --render-every 2500

# Mix and match any Version 3 / V3.1 Option A vs Option B modules:
flife v3 run presets/biosphere-v3.toml --backend metal \
  --ab fluid=project --ab morph-sense=weber-fechner --ab shading=0.25 \
  --ab junctions=2.5 --ab fidelity=tight --ab trophics=strict --ticks 20000

# Render Voronoi cellular PNGs (species / epigenetic / lineage) or diagnostic vorticity fields:
flife v3 render-epoch /tmp/v3_epochs/epoch_060000.v3epoch \
  --out /tmp/v3_wide.png --size 2048 --zoom 1.0 --style cellular --aura 0.04
flife v3 render-epoch /tmp/v3_epochs/epoch_060000.v3epoch \
  --out /tmp/v3_vort.png --size 1024 --zoom 1.0 --style vorticity

# Run 512x512 100k-tick flagship on NVIDIA RTX 4090 CUDA:
flife v3 init-ckpt presets/giant-3m-v3.toml --out /tmp/init.v4 --seed 2026 --pop 96000 --max-pop 400000
./cuda/flife_cuda_v3 --device 0 --in-ckpt /tmp/init.v4 --ticks 100000 \
  --report-every 10000 --render-dir /tmp/v3_epochs --render-every 25000
```
