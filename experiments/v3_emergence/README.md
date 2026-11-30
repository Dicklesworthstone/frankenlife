# FrankenLife Version 3 (`field-ecology-v3`) Emergence & Modular A/B Campaign

> **Date:** 2026-11-30  
> **Hardware:** Remote `trj` (2× NVIDIA GeForce RTX 4090, 24.6 GiB VRAM each, `sm_89` Ada Lovelace, CUDA 12.4) & local Mac Studio (Apple M5 Ultra, 36 CPU cores, 256 GiB unified RAM, Metal)  
> **Non-Affiliation Notice:** Inspired as design evidence by Fraser Price's Neural-Kimchi-4B videos (`video_examples_from_fraser/`, Sep 16–Nov 30 2026). FrankenLife `field-ecology-v3` implements an original, explicit, energy-conserving rule set and claims zero numerical parity or affiliation with Neural-Kimchi-4B.

---

## Executive Summary (Strictly Separated Four Claims + Performance)

Per `AGENTS.md` and plan §15/§21, every result below is separated into its exact claim class and labeled **Observed**, **Derived**, **Target**, or **Hypothesis**:

### 1. Rules Claim (**Observed**)
- Every `field-ecology-v3` run obeys `INV-01`..`INV-15` strictly:
  - `INV-08` (pure-field mediation): zero direct pairwise forces, adhesion, collisions, or predation (`[contact]` is rejected by `flife-core` schema validation).
  - `INV-03` (energy conservation): conserved field energy (`e`) and 8D chemical moments (`m_0..m_7`, `‖m‖₂ ≤ e`) obey exact two-pass demand/grant uptake, clipped toxicity (`C.2`), symplectic waste recycling, lytic recycling, and thermodynamically paid morphogen secretion (`Flow::Signaling`). Reference CPU tick residual holds at `< 1e-6` relative (`flife-cli --test v3_cli`).
  - `INV-12` (capacity transparency): **zero** capacity-refused births (`refused_births = 0`) across all 26 campaign runs; populations self-regulated solely via conservation of energy.
  - `INV-13` (independent neural controllers): every live organism carries its own heritable F16 skip-recurrent MLP weights (`H=24` → `3,628` params/org; `H=16` → `2,692` params/org); zero shared policies.
  - `INV-09` (pure presentation): Voronoi cellular (`cellular`), unclipped `spheres`, `points`, `raw-energy`, `morphogen-0..3`, `pressure`, and `vorticity` views read immutable `.v3epoch` / Checkpoint v4 snapshots without ever altering scientific state.

### 2. Implementation Claim (**Observed**)
- **Gate G4 Cross-Backend Parity** verified on `chambers-v3` (30 full chaotic ticks, 512 orgs, 64×64):
  - Reference CPU vs **1× RTX 4090 CUDA**: `pop 512==512`, `total_energy_rel_diff = 3.55e-7`, `field_energy_rel_diff = 5.51e-6`, `rms_fluid_diff = 3.23e-5` (`compute-sanitizer --tool memcheck`: **0 errors**).
  - Reference CPU vs **2× RTX 4090 P2P CUDA**: `pop 512==512`, `total_energy_rel_diff = 3.55e-7`, `field_energy_rel_diff = 5.51e-6`; 1× vs 2× RTX 4090 matched `352,987 == 352,987` live organisms across 250 ticks at 400k scale (`total_energy_rel_diff = 2.89e-10`).
  - Reference CPU vs **Apple M5 Ultra Metal (`#![forbid(unsafe_code)]`)**: `pop 512==512`, `total_energy_rel_diff = 5.81e-7`, `field_energy_rel_diff = 5.97e-6`, `vorticity_rel_diff = 1.64e-5`, `morphogen_rel_diff = 7.75e-7`.
  - Reference CPU vs **Apple M5 Ultra Metal under active births + Option B switches** (`fluid=damped`, `controller=pure-recurrent`, `pressure=cubic`, `division=isotropic-bud`, 40 ticks): **exact `206 == 206` births**, **exact `462 == 462` live organisms (`pop_rel = 0.000e0`)**, `total_energy_rel_diff = 2.16e-6`.
- **Backward Compatibility:** All `field-ecology-v1*` and `field-ecology-v2*` configs/tests remain untouched and byte-identical (`v3_config` 5/5 passed, `v3_cli` 3/3 passed, `v3_metal` 2/2 passed).

### 3. Ecological Claim (**Observed** — Gate G9 Controls & Modular A/B Matrix)
Across **26 long-horizon runs (20,000–50,000 ticks each; > 750,000 total simulated ticks)** including 3 held-out seeds (`42`, `108`, `2026`) and 6 matched Gate G9 controls:

1. **Heritable Neural Evolution Causes Living Biomass, Niche Segregation, and Cell-Type Differentiation (Gate G9):**
   - Under `fluid=project` (`biosphere-v3`, `seed 42`, `t = 20,000`):
     - Full evolving `field-ecology-v3` (`ab_base_s42`) achieves **+75% higher organism energy** (`223,378` vs `127,896`), **+28% higher population** (`63,461` vs `49,575`), **4.3× deeper nutrient harvesting** (`field_energy = 3,460` vs `14,778`), and **27.7× higher spatial clonal segregation** (`0.249` vs `0.009`) over `field-ecology-v3-fresh-offspring` (zero neural heredity).
     - Within-lineage epigenetic cell-type differentiation (`epi_within_lineage_std`, standard deviation of `h_0` among clonal descendants sharing the same `lineage_slot`) reaches **`0.354`** (climbing to **`0.479`** at `t=50k`) vs **`0.073`** for `field-ecology-v3-fixed-controller` (**4.9× higher**, proving neural weight evolution drives differentiation, not chemistry alone) and **`0.005`** for `field-ecology-v3-chemistry-only`.
   - Under **Option B `fluid=damped`** (`seed 42`, `t = 20,000`), matched Gate G9 controls prove the discrete multicellular colonies are **not** a passive hydrodynamic artifact:
     - `damped_ctrl_chem` (zero neural control): **zero colonies form** (`dispersion_index = 0.590`, `rms_vorticity = 0.0`, flat uniform carpet).
     - `damped_ctrl_fresh` (random newborn brains): chaotic unstructured dust (`clonal_segregation = 0.008` — **32× lower** than evolved brains' `0.247`; `rms_vorticity = 0.136` — **3.1× lower**; `field_energy = 92,290` — **2.6× worse** harvesting).
     - `damped_no_morph` (evolving brains without morphogens): forms hollow-lumen closed membrane rings and branching vascular tubules (`DI = 3.72`), **but suffers biodiversity monoculture collapse** (`eff_lineages = 1.3` vs **`13.0`** with morphogens — **10× higher biodiversity** under 4-octave morphogen signaling, plus **+138% higher epigenetic variance**).
2. **Modular Option A vs Option B Scientific Discoveries:**
   - **Fluid (`fluid=project` Option A vs `fluid=damped` Option B):** The single largest morphological bifurcation in Version 3. Incompressible MAC projection (`fluid=project`) forbids local hydrodynamic convergence (`div(u) = 0`), yielding dense continuous sheets (`DI = 0.60`) and **chamber-wide chiral fluid gyres** (`chambers-v3`, `rms_vorticity = 0.210`). Compressible momentum-damped viscous fluid (`fluid=damped`, `projection_sweeps = 0`, physically analogous to 2D surface-film / Marangoni flows) unlocks spontaneous pure-field hydrodynamic self-assembly into **discrete, spinning, fissioning, bilayered multicellular Volvox-like colonies** floating in a pitch-black ocean (`DI = 2.52 -> 4.09`, `void_frac = 68%–75%`, `kin_neighbor_frac = 82%–92%`, `epi_within_lineage_std = 0.47 -> 0.60`, `rms_vorticity = 0.42–0.51`, `morph0_cv = 3.0–5.5`) — and runs **~20% faster** (`554 tps`).
   - **Mutations (`mutations=correlated` Option A vs `mutations=isotropic` Option B):** Correlated neuron/channel/skip-reflex mutations **more than double** evolutionary differentiation speed (`epi_within_lineage_std = 0.354` vs `0.142` at `t=20k`, `2.5×` higher; `epigenetic_variance = 0.263` vs `0.125`; `field_energy = 3,460` vs `4,263`).
   - **Allopatric Chambers (`layout=grid` vs `layout=open` under `fluid=damped` at `t=50k`):** 4×4 slit chambers preserve **5.4× higher long-horizon biodiversity** (`eff_lineages = 12.9` vs `2.4`) and achieve the campaign's highest within-lineage epigenetic differentiation (`epi_within_lineage_std = 0.596`, `epi_total_std = 0.831`).
   - **Honest Failure / Calibration Disclosures:** Initial uncalibrated `v3` presets (`secretion_cost_per_unit = 0.035`, `power_per_area = 0.38`) caused generation-0 starvation (`0 births` in 500 ticks) because naive random founders' continuous morphogen leakage exceeded total ambient sunlight (`Derived` & `Observed`). Lowering `secretion_cost_per_unit` to `0.004` (still strictly paid via `Flow::Signaling > 0`) and balancing `power_per_area = 0.50–0.65` resolved starvation without any artificial culling or energy injection.

### 4. Visual Claim (**Observed** — Honest Visual Audit Against Fraser References, 2026-11-30)
- **What Version 3.0 achieved visually (100% real simulation output, pure `INV-09` Voronoi cellular presentation):**
  - **Discrete, motile, fissioning multicellular blobs in a dark ocean** (`multicellular-colonies-v3`, `damped_bio`, `damped_chambers`, `damped_maze`, `damped_giant512`): under `fluid=damped`, colonies condense out of a uniform sheet into solid ~20-cell-wide droplets and wall biofilms with active vorticity; under `damped_no_morph`, nutrient depletion carves a few thick multi-cell loops.
  - **Allopatric chamber flow** (`chambers-v3`, `maze-v3`): chamber-wide fluid gyres (`ch_50k_vort.png`) and corridor flows (`maze_30k_vort.png`).
  - **Visual Style A/B (`--style cellular` vs `--style spheres`):** Voronoi-clipped `cellular` rendering shows sharper intercellular seams than unclipped `spheres` (`fm_50k_zoom8.png` vs `fm_50k_zoom8_spheres.png`).
- **Brutally Honest Assessment of the Remaining Chasm to Fraser's Videos (Not Yet Achieved in V3.0):**
  - Direct side-by-side comparison of V3.0 renders (`ab_fluid_damped_zoom6.png`, `dgiant_30k_wide.png`) against Fraser's references (`sg_1106_ui_gravity.jpg`, `mb_ring_swimmer_42x_b.jpg`, `mb_rosette_44x.jpg`, `1130_product_kf65.jpg`, `1130_butterfly_kf65.jpg`) shows we are **still a very long way** from Fraser-class emergent anatomy:
    1. **Solid polka-dot blobs vs nested multi-shell hollow anatomy:** V3.0 forms filled droplets (`~20` cells wide) rather than razor-thin 1-cell-thick monochrome rings enclosing 30–50 cell empty dark lumens with distinct multi-cell internal organisms/organs, multi-ring concentric bullseyes, or coral-foam vacuole amoebae. Root causes diagnosed in code: (a) Michaelis morphogen gradient `s_0 ∇s / (s + s_0)^2` saturated `100–10,000×` on colonies and long-range octaves; (b) uniform ambient light had zero Beer-Lambert canopy self-shading so solid blob cores faced no starvation pressure to hollow out; (c) tissue walls remained 100% transparent to diffusion (no tight-junction permeability).
    2. **Rainbow confetti vs monochrome clonal species:** Mutating 8D affinity (`std=0.14`) and ~30+ neural weights on 100% of births crossed the Eigen error threshold and scrambled sibling colors, compounded by `±0.65 rad` epigenetic hue rotation in `v3_projection.rs`.
    3. **Suicidal lytic antagonism & weak trophic specialization:** `v3_world.rs` deposited `-org.genome.affinity` on top of the secreting organism (self-toxicity), suppressing predation and symbiotic trophic chains.
    4. **Scale & packing:** `256²` with `cell_radius = 0.55` is only ~230 cell diameters wide (`13×` smaller linearly than Fraser's 1M–3M worlds at ~3,000 cell diameters wide and ~10% global area fill).
  - Real-time interactive 60fps Metal/CUDA viewport inside `flife-studio` is not yet wired to `MetalV3Engine`; Cinema export currently renders offline from streamed `.v3epoch` files.

### 5. Performance Claim (**Observed** on Named Hardware, Full `eval_interval = 1`)

| Hardware & Backend | World & Scale | Params / Org | Measured Throughput | Notes |
|---|---|---|---|---|
| **1× NVIDIA RTX 4090** (`cuda/flife_cuda_v3`, Ada `sm_89`) | `256×256`, `~44k` orgs (`fluid=damped`, `H=24`) | `3,628` F16 | **`475–556 ticks/s`** | `50,000` ticks in ~95s; `901 tps` on `chemistry-only` |
| **1× NVIDIA RTX 4090** (`cuda/flife_cuda_v3`, Ada `sm_89`) | `256×256`, `~64k` orgs (`fluid=project`, `H=24`) | `3,628` F16 | **`402–462 ticks/s`** | `50,000` ticks in ~115s |
| **1× NVIDIA RTX 4090** (`cuda/flife_cuda_v3`, Ada `sm_89`) | `256×256`, `100,000` orgs (`H=24`) | `3,628` F16 | **`303.4 ticks/s`** | `606+ tps` aggregate running 2 parallel worlds on 2× 4090 |
| **1× NVIDIA RTX 4090** (`cuda/flife_cuda_v3`, Ada `sm_89`) | `512×512`, `~226k` orgs (`fluid=damped`, `H=16`, cap `1M`) | `2,692` F16 | **`155–172 ticks/s`** | `30,000` ticks in ~3 min |
| **1× NVIDIA RTX 4090** (`cuda/flife_cuda_v3`, Ada `sm_89`) | `512×512`, `~341k` orgs (`fluid=project`, `H=16`, cap `1M`) | `2,692` F16 | **`114–141 ticks/s`** | `25,000` ticks in ~3.5 min |
| **1× NVIDIA RTX 4090** (`cuda/flife_cuda_v3`, Ada `sm_89`) | `512×512`, `400,000` orgs (`H=16`, cap `3M` = 16.15 GB) | `2,692` F16 | **`109.2 ticks/s`** | `22.5 tps` in 2× RTX 4090 P2P single-world mode (48 GB cap) |
| **Apple M5 Ultra Metal** (`flife-backend-metal`, `#![forbid(unsafe_code)]`) | `256×256`, `~42k` orgs (`archipelago`/`damped_maze`, `H=24`) | `3,628` F16 | **`141–166 ticks/s`** | 100% GPU-resident, single command buffer/tick |
| **Apple M5 Ultra Metal** (`flife-backend-metal`, `#![forbid(unsafe_code)]`) | `256×256`, `~60k` orgs (`fluid-membranes-v3`, `H=24`) | `3,628` F16 | **`130.8 ticks/s`** | `50,000` ticks (>1.03M births) in 6.4 min |
| **Apple M5 Ultra Metal** (`flife-backend-metal`, `#![forbid(unsafe_code)]`) | `256×256`, `100,000` orgs (`H=24`) | `3,628` F16 | **`76.4–110.9 ticks/s`** | Exceeds 60 FPS real-time |
| **Apple M5 Ultra Metal** (`flife-backend-metal`, `#![forbid(unsafe_code)]`) | `512×512`, `400,000` orgs (`H=16`) | `2,692` F16 | **`22.3 ticks/s`** | 256 GiB unified RAM headroom |

---

## Complete Quantitative Results Tables (**Observed**)

### Table 1: Flagship Long-Horizon Worlds (25k–50k Ticks)

| Run | Hardware | Grid | Tick | Pop | Lineages (Eff) | DI (`Var/Mean`) | Void % | Kin NN % | Clonal Seg | `Epi Within` | `RMS Vort` (`Max`) | `Morph0 CV` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `biosphere-v3` (`fluid=project`) | RTX 4090 | 256² | 50,000 | 63,286 | 73 (19.1) | 0.550 | 26.5% | 52.7% | 0.229 | 0.479 | 0.055 (0.30) | 0.34 |
| `chambers-v3` (`fluid=project`) | RTX 4090 | 256² | 50,000 | 64,559 | 42 (22.7) | 0.672 | 25.8% | 55.6% | 0.230 | 0.420 | 0.210 (2.09) | 0.43 |
| `fluid-membranes-v3` (`fluid=project`) | M5 Ultra Metal | 256² | 50,000 | 58,714 | 61 (19.0) | 0.584 | 28.8% | 45.3% | 0.181 | 0.476 | 0.106 (1.00) | 0.38 |
| `maze-v3` (`fluid=project`) | M5 Ultra Metal | 256² | 30,000 | 65,641 | 86 (18.5) | 0.683 | 27.2% | 44.6% | 0.207 | 0.405 | 0.222 (2.63) | 0.35 |
| `archipelago` (oligotrophic) | M5 Ultra Metal | 256² | 40,000 | 41,757 | 62 (18.4) | 0.715 | 46.7% | 60.6% | 0.255 | 0.442 | 0.061 (0.31) | 0.50 |
| `giant-3m-v3` (`fluid=project`) | RTX 4090 | 512² | 25,000 | 340,519 | 1,129 (343.2) | 0.556 | 17.2% | 40.0% | 0.240 | 0.381 | 0.071 (0.38) | 0.28 |
| **`damped_bio`** (`fluid=damped`) | RTX 4090 | 256² | 50,000 | 44,284 | 15 (2.4) | **4.087** | **70.3%** | **90.4%** | **0.300** | **0.562** | **0.431 (6.92)** | **5.53** |
| **`damped_chambers`** (`multicellular-colonies-v3`) | RTX 4090 | 256² | 50,000 | 41,402 | 23 (**12.9**) | **2.897** | **73.5%** | **92.4%** | **0.299** | **0.596** | **0.509 (6.86)** | **4.26** |
| **`damped_maze`** (`layout=maze, fluid=damped`) | M5 Ultra Metal | 256² | 20,000 | 42,997 | 32 (**15.6**) | **3.521** | **74.9%** | **91.6%** | **0.271** | **0.503** | **0.458 (6.33)** | **3.75** |
| **`damped_giant512`** (`512×512, fluid=damped`) | RTX 4090 | 512² | 30,000 | 225,852 | 99 (**38.2**) | **3.624** | **67.3%** | **81.8%** | **0.250** | **0.577** | **0.394 (7.68)** | **3.50** |

### Table 2: Complete Modular Version 3 A/B Matrix & Gate G9 Controls (`biosphere-v3`, `256×256`, `16,384` founders, `t = 20,000`, RTX 4090)

| Run / Axis | Switch | Pop | Eff Lin | Field E | Org E | DI | Void % | Kin NN % | Clonal Seg | `Epi Within` | `RMS Vort` | `Morph0 CV` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline A (`s42`)** | Full v3 Option A | 63,461 | 148.7 | 3,460 | 223,378 | 0.602 | 28.3% | 46.8% | 0.249 | 0.354 | 0.056 | 0.30 | Reference |
| **Held-Out Seed `s108`** | Full v3 Option A | 63,940 | 124.1 | 3,328 | 222,323 | 0.591 | 27.6% | 50.7% | 0.244 | 0.350 | 0.056 | 0.27 | Replicated (3/3 seeds) |
| **Held-Out Seed `s2026`** | Full v3 Option A | 63,606 | 128.0 | 3,398 | 224,028 | 0.599 | 28.2% | 46.9% | 0.222 | 0.350 | 0.057 | 0.30 | Replicated (3/3 seeds) |
| **Fluid Option B** | `fluid=damped` | 46,336 | 13.0 | 35,735 | 150,156 | **2.517** | **68.1%** | **82.6%** | 0.247 | **0.466** | **0.418** | **2.99** | **Option B wins multicellularity (4.2× DI)** |
| **Fluid Option C** | `fluid=off` | 64,431 | 172.4 | 2,923 | 227,741 | 0.588 | 27.2% | 61.7% | 0.279 | 0.353 | 0.000 | 0.31 | Zero hydrodynamic flow |
| **Chemotaxis Option B** | `chemotaxis=direct` | 63,606 | 157.4 | 3,412 | 224,001 | 0.598 | 28.1% | 47.7% | 0.250 | 0.347 | 0.056 | 0.29 | Slightly weaker morphogen contrast |
| **Morphogens Option C** | `morphogens=off` | 69,474 | 123.0 | 3,556 | 244,991 | 0.616 | 25.9% | 40.6% | 0.212 | **0.261** | 0.062 | 0.00 | **Option A wins (-26% `Epi Within`)** |
| **Controller Option B** | `controller=pure-recurrent` | 64,689 | 127.9 | 3,272 | 228,383 | 0.596 | 27.5% | 48.2% | 0.249 | 0.353 | 0.057 | 0.30 | Comparable at 20k; faster (`484 tps`) |
| **Controller Option C** | `controller=feedforward-skip` | 64,103 | 170.1 | 3,393 | 224,703 | 0.599 | 27.8% | 46.1% | 0.261 | **0.000** | 0.058 | 0.30 | **Option A wins (zero differentiation)** |
| **Pressure Option B** | `pressure=cubic` | 63,338 | 149.8 | 3,456 | 223,010 | 0.605 | 28.5% | 46.1% | 0.239 | 0.325 | 0.056 | 0.29 | Slightly lower `Epi Within` vs quadratic |
| **Pressure Option C** | `pressure=off` | 63,578 | 126.7 | 3,273 | 219,401 | 0.603 | 27.4% | 50.7% | 0.241 | 0.345 | 0.049 | 0.26 | Lower vorticity & cell overlap |
| **Mutations Option B** | `mutations=isotropic` | 63,141 | 55.0 | **4,263** | 223,948 | 0.628 | 29.6% | 47.2% | 0.224 | **0.142** | 0.062 | 0.30 | **Option A wins decisively (2.5× `Epi Within`)** |
| **Division Option B** | `division=isotropic-bud` | 64,124 | 140.5 | 3,246 | 225,058 | 0.596 | 27.8% | 47.6% | 0.237 | 0.340 | 0.057 | 0.31 | Slightly lower clonal segregation & `Epi` |
| **Trophics Option B** | `trophics=peaceful` | 63,796 | 150.2 | 3,312 | 225,772 | 0.592 | 27.9% | 45.8% | 0.244 | 0.330 | 0.056 | 0.28 | Slightly lower `Epi Within` & turnover |
| **Gate G9 Control 1** | `v3-chemistry-only` | 61,923 | 2,857.5 | **6,122** | 215,003 | 0.593 | 29.2% | 84.3% | 0.491 | **0.005** | **0.000** | 0.22 | Zero motility/vorticity/differentiation |
| **Gate G9 Control 2** | `v3-fixed-controller` | 62,745 | 58.7 | **4,870** | 221,634 | 0.651 | 30.6% | 35.5% | 0.210 | **0.073** | 0.078 | 0.27 | **4.9× lower `Epi Within` & +41% unharvested E** |
| **Gate G9 Control 3** | `v3-fresh-offspring` | **49,575** | 796.3 | **14,778** | **127,896** | 0.749 | 42.0% | 28.7% | **0.009** | 0.334 | 0.049 | 0.22 | **-43% biomass, 28× lower segregation** |
| **Damped Control 1** | `damped` + `chemistry-only` | 61,812 | 2,845.4 | 6,178 | 214,666 | **0.590** | 29.1% | 85.0% | 0.493 | **0.005** | **0.000** | 0.22 | **Zero colonies without neural control** |
| **Damped Control 2** | `damped` + `fresh-offspring` | 45,024 | 33.0 | **92,290** | **125,556** | 1.243 | 55.6% | 65.6% | **0.008** | 0.342 | **0.136** | 1.05 | **32× lower segregation, 3.1× lower vort** |
| **Damped Control 3** | `damped` + `morphogens=off` | 49,104 | **1.3** | 69,479 | 153,282 | **3.723** | 68.0% | 95.5% | 0.196 | 0.441 | 0.483 | 0.00 | **Hollow rings/tubules, 10× biodiversity drop** |

---

## Reproducible Commands

```bash
# Run the flagship multicellular colonies world directly on Apple Silicon Metal:
flife v3 run presets/multicellular-colonies-v3.toml --backend metal \
  --ticks 50000 --every 5000 --epoch-dir /tmp/v3_epochs --render-every 2500

# Mix and match any Version 3 Option A / Option B modules:
flife v3 run presets/biosphere-v3.toml --backend metal \
  --ab fluid=damped --ab morphogens=off --ab mutations=correlated --ticks 20000

# Render high-res Voronoi cellular PNGs & H.264 MP4s from streamed .v3epoch files:
flife v3 batch-render /tmp/v3_epochs --out-dir /tmp/v3_frames \
  --video /tmp/v3_evolution.mp4 --fps 12 --size 1024 --zoom 1.0 --style cellular

# Run on Dual NVIDIA RTX 4090 CUDA (or single GPU --device 0):
flife v3 init-ckpt presets/multicellular-colonies-v3.toml --out /tmp/init.v4
./cuda/flife_cuda_v3 --device 0 --in-ckpt /tmp/init.v4 --ticks 50000 \
  --report-every 5000 --render-dir /tmp/v3_epochs --render-every 2500
```
