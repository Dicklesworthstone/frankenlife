# FieldEcologyV7 (`field-ecology-v7`) — First-Principles Overdamped Equivariant Particle-NCA & 3D Cellular Microscopy Report

> **Four-Claims Discipline (`AGENTS.md`, plan §15, §21):** This report keeps **Rules**, **Implementation**, **Visual**, and **Ecological** claims strictly separate, reports every neutral or extinct control alongside every positive effect, and separates hardware throughput from scientific claims. Every figure below is **Observed** in logged runs on named hardware (Reference CPU in F64 and Apple M5 Ultra Metal 3.0), with zero target numbers substituted for measurements. No affiliation is implied with Fraser Price's Neural-Kimchi-4B and no numerical parity is claimed.

---

## 1. First-Principles Rebuild: What Failed in the Prototype and What Replaced It

Direct visual inspection of the initial V7 prototype (`860²` world on a `256²` field, `28 → 12 → 12` brains, `k_rep = 560` stiff springs) exposed four structural defects that caused boiling jitter, passive isotropic clumping, and blurred cell-scale chemistry despite passing automated scorecards:
1. **Underdamped stiff springs (`k_rep = 560`):** Exceeded overdamped stability (`k · Δt ≫ 1`), producing 40:1 high-frequency boiling jitter that drowned out neural steering.
2. **Coarse `256²` field on an `860²` arena (`3.36 wu/cell`):** Cells could not resolve cell-scale morphogen gradients or sharp contact boundaries.
3. **Solitary dust immortality & blocked somatic cloning:** Low ambient decay (`0.035/s`) let empty ocean accumulate `E_amb ≈ 6.0` so solitary dust out-earned bonded tissue; gating clonal mitosis behind `cnt.y >= 1` forced isolated cells into germline drift and internal self-cannibalism.
4. **Flat 2D dot rendering & jagged grid-stepped walls:** Needed true directional-lit 3D tactile cellular microscopy and analytical SDF barrier surfaces.

The rebuilt **`field-ecology-v7`** (Checkpoint v10 `FLV7FILE`, strictly preserving `INV-01`–`INV-07`, `INV-09`–`INV-15` under plan §5.4's multicellular contact variant with zero scripted body plans, zero aesthetic fitness functions, zero shared neural weights, and zero hidden culling) replaces every layer from first principles:

- **Cell-Resolution `512 × 512` Field (`1.0 wu/cell`) + Analytical SDF Barriers:** Two-scale diffusing morphogens (`M_0..M_1` short-range, `M_2..M_3` long-range) + center-surround `lap_long`, sparse drifting nutrient currents (`energy_decay = 0.22 / s`), and pixel-exact analytical `v7_barrier_sdf` curved stone arches & doorway chambers with smooth wall sliding and 3D-beveled granite rendering.
- **Independent `32 → 16 → 16` SO(2)-Equivariant Particle-NCA Controllers (`INV-13`):** Every live cell owns an independent `800`-parameter F16 MLP (`32×16 + 16 + 16×16 + 16 = 800` weights/biases) + heritable `4×4` asymmetric Particle-Life couplings `K_i` (`16`) + unit-normalized 4D genetic identity `g_i` (`4`) = **`820` heritable parameters per cell**, plus a live 4D excitable bioelectric state `s_i` (`s_target = 0.72 · s_drive + 0.28 · s_nb`).
- **True Overdamped Stokes-Flow Equilibrium + Cadherin Receptor Saturation:** Steric repulsion (`k_rep = 9.0`, `k·Δt = 0.45 < 0.5`) and pairwise adhesion balance directly in `v_target` (zero spring boiling, zero artificial inward shear). Cadherin receptor saturation (`cad_sat = clamp(1 - 0.14·max(kin - 3, 0), 0, 1) / sqrt(kin_pair_n)`), multiplicative `cos(2φ)` nematic membrane tension, and `rsqrt(mid_pair_n)` Particle-Life normalization prevent solid-marble collapse and yield sweeping brain-coral labyrinths, hollow vacuoles, and gliding segmented worms.
- **Clonal Somatic Mitosis & Junctional-Sealing Thermodynamics:** Somatic mitosis runs clonally from cell #1 (`g_std = 0`, `k_std = 0`). Unsealed lone dust (`kin_cnt == 0`) leaks `2.15×` basal energy and harvests only `0.36×` ambient uptake; sealed membranes/filaments (`kin_cnt ≥ 1`, `tot_cnt ≤ 4`) run at `0.58×` basal and `1.0×` uptake; deeply buried interiors (`tot_cnt ≥ 5`) experience diffusion occlusion.
- **Cyclic Rock-Paper-Scissors Predation on `S³` + Unconditional Donor/Victim Push (`INV-03`, `INV-05`):** Vascular ATP sharing (`share_conductance = 16.0`, `max_share_fraction = 0.45`) and cyclic RPS contact engulfment (`bite_rate = 18.0`, `shield = 0.55`) run over unconditional donor/victim pushes guaranteeing exact `INV-03`/`INV-05` conservation even at `120` cells/bin (`> V7_MAX_SCAN = 80`).
- **True 3D Directional-Lit Specular Beveled-Voronoi Cellular Microscopy (`INV-09` pure):** `V7RenderStyle::Auto` renders silky bioluminescent darkfield at `1.0×` (`r0·px_per_wu < 3.2`) and switches cleanly to glossy directional-lit 3D clipped-sphere / multi-neighbor half-plane beveled-Voronoi microscopy at `≥ 2.0×`, alongside Gate G5 `RawEnergy`/`RawScent` and `Bioelectric`/`Genome`/`Trophic`/`Velocity` diagnostic modes.

All three locked `512 × 512` presets (`110k` founders, `320k` cap, `Δt = 1/20 s`) live under `presets/`:
- [`presets/baffles-ecosystem-v7.toml`](../../presets/baffles-ecosystem-v7.toml) (`512²`, `seed = 77003`, analytical SDF curved stone arches, `16` plumes `r = 36`, `power = 0.25`, `gravity = 0.14`)
- [`presets/neural-kimchi-v7.toml`](../../presets/neural-kimchi-v7.toml) (`512²`, `seed = 77001`, open periodic darkfield ocean, `14` plumes `r = 36`, `power = 0.23`)
- [`presets/sunlight-garden-v7.toml`](../../presets/sunlight-garden-v7.toml) (`512²`, `seed = 77002`, benthic column + Beer-Lambert canopy shading `0.24`, `power = 0.28`, `bg = 0.008`, `gravity = 0.26`)

---

## 2. Claims 1 & 2 — Rules & Implementation (`INV-01`–`INV-15` & Gate G4 Parity)

**Observed (`11/11` V7 test suite PASS on locked rebuild code & presets):**
- Every FrankenLife crate compiles under `#![forbid(unsafe_code)]`, with zero `unwrap`/`expect`/`panic` in production library code.
- **Rules & Known-Answer Unit Suite (`cargo test --release -p flife-engine --test v7_world` — `4/4 PASS`):**
  - Non-reciprocal chaser/runner dynamics from heritable `K_i`.
  - Simultaneous vascular sharing and cyclic RPS predation `INV-03`/`INV-05` single-spend energy closure.
  - `120`-cell single-bin overflow singularity (`> V7_MAX_SCAN = 80`) proving zero energy creation/leakage under unconditional donor/victim push.
  - `INV-03` conservation and bit-exact Checkpoint v10 (`FLV7FILE`) roundtrip across `open`, `benthic`, `chambers`, and `baffles`.
- **Gate G4 Cross-Backend Parity (`cargo test --release -p flife-backend-metal --test v7_metal` — `2/2 PASS`):**
  - Reference CPU (F64) vs. Apple M5 Ultra Metal 3.0 (F32) matches across all four layouts (`open`, `benthic`, `chambers`, `baffles`) plus high-scale throughput and `INV-09` read-only GPU rendering.
- **CLI & Studio Suites (`cargo test --release -p flife-cli --test v7_cli` `1/1 PASS`; `cargo test --release -p flife-studio --test cellular_live` `4/4 PASS`).**

---

## 3. Claim 4 — Ecological & Causal Campaign (`100,000` Ticks, `512 × 512`, `0` Refused Births)

### 3.1 Three 100,000-Tick Flagship Evolutions (`Apple M5 Ultra Metal 3.0`)

| Flagship World | Preset & Seed | Final Pop @ 100k | Total Births (`refused`) | Mean / Max Gen | Scorecard (`M / A / B / E`) | Macro-Bodies (`≥300`) & Largest | Thin Membrane / Lumens / Void | Predation / Sharing |
|---|---|---:|---:|---:|---|---|---:|---:|
| **Organic Flow Baffles** | `baffles-ecosystem-v7` (`77003`) | **`88,178`** | `8,593,266` (`0`) | **`273.4 / 320`** | **`59.1`** (`42.5 / 64.9 / 68.3 / 71.4`) | `7` (`max 6,054`) | `16.7%` · `558` lumens · `50.7%` void | `58.5%` / `44.0%` |
| **Neural Kimchi Ocean** | `neural-kimchi-v7` (`77001`) | **`104,277`** | `8,790,912` (`0`) | **`311.8 / 405`** | **`63.6`** (`78.8 / 89.0 / 20.4 / 46.0`) | `8` (`max 16,323`) | **`41.1%`** · `489` lumens (`13.9%`) · `29.0%` void | `58.5%` / `1.7%` |
| **Sunlight Garden** | `sunlight-garden-v7` (`77002`) | **`113,392`** | `14,241,270` (`0`) | **`485.0 / 517`** | **`53.9`** (`49.9 / 56.1 / 50.5 / 63.1`) | `9` (`max 31,553`) | `11.1%` · `179` lumens · `63.3%` void | **`77.1%`** / **`85.2%`** |

### 3.2 Head-to-Head Darwinian Tournaments (`flife v7 tournament`, `20,000` vs `20,000`, `15,000` Ticks, `0` Refused)

Each tournament samples `20,000` organisms uniformly from each checkpoint, interleaves them into a neutral fresh arena with identical starting energy, and competes them for `15,000` ticks (`0` refused births in every tournament):

| Matchup | Early → Late | Late Biomass Share | Final Live Cells (Late vs Early) | Verdict |
|---|---|---:|---:|---|
| **Full V7 vs Frozen Brains (`neural-kimchi`)** | `fixed-ctrl 100k (202g)` → `full V7 100k (312g)` | **`100.0%`** | **`101,535` vs `0`** | **`DARWINIAN_DOMINANCE`** |
| **Stone Baffles (`t=0` → `100k`)** | `t=0 (0g)` → `t=100k (273g)` | **`100.0%`** | **`110,171` vs `0`** | **`DARWINIAN_DOMINANCE`** |
| **Open Ocean (`t=0` → `100k`)** | `t=0 (0g)` → `t=100k (312g)` | **`100.0%`** | **`104,221` vs `0`** | **`DARWINIAN_DOMINANCE`** |
| **Sunlight Garden (`t=0` → `100k`)** | `t=0 (0g)` → `t=100k (485g)` | **`95.3%`** | **`68,452` vs `3,804`** | **`DARWINIAN_DOMINANCE`** |
| **Open Ocean Mid → Late Climb** | `t=50k (179g)` → `t=100k (312g)` | **`90.6%`** | **`102,476` vs `10,833`** | **`DARWINIAN_DOMINANCE`** |
| **Stone Baffles Mid → Late Climb** | `t=50k (146g)` → `t=100k (273g)` | **`60.9%`** | **`63,596` vs `42,589`** | **`DARWINIAN_ADVANTAGE`** |
| **Sunlight Garden Mid → Late (honest plateau)** | `t=50k (221g)` → `t=100k (485g)` | `49.0%` (`52.5%` pop) | `48,517` vs `43,847` | `NEUTRAL_OR_DRIFT` |

### 3.3 Paired 100,000-Tick Causal Controls (`presets/neural-kimchi-v7.toml`, `seed = 77001`, `512 × 512`, `0` Refused)

All three conditions start from the identical `seed = 77001` founding world and run `100,000` ticks:

| Condition | Model ID | Pop @ 100k | Thin Membrane | Solid Interior | Mean / COM Speed | Food Alignment | Clonal State Std | Morph `M` / Agency `A` | Total Score | Competitive / Survival Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Full V7 Evolution** | `field-ecology-v7` | `104,277` | **`41.1%`** (`6.3×` fixed) | **`44.1%`** | **`1.69 / 0.69 wu/s`** | **`+0.212`** (`4.1×` fixed) | **`0.161`** (`2.2×` fixed) | **`78.8 / 89.0`** | **`63.6`** | **Beats Frozen Brains `100.0%` to `0.0%` (`101,535` vs `0`)**; beats `t=50k` `90.6%` |
| **Frozen Brains Control** | `field-ecology-v7-fixed-controller` | `91,941` | `6.5%` | `88.6%` (jammed blobs) | `0.61 / 0.28 wu/s` | `+0.051` | `0.073` | `14.3 / 40.3` | `31.0` (`-32.6` pts) | `g_i` & `K_i` free for `202` gens, yet **annihilated `0.0%` vs `100.0%`** by Full V7 |
| **Zero Heredity Control** | `field-ecology-v7-fresh-offspring` | **`0`** | `0.0%` | `0.0%` | `0.00` | `0.000` | `0.000` | `0.0 / 0.0` | `0.0` (**`EXTINCT`**) | **Total extinction after `306,485` births (`0` auto-reseed)**; `275,570` field energy untouched |

**Key Ecological Takeaway:**
1. **Heredity is physically required for survival:** Under junctional-sealing thermodynamics, removing genetic heredity (`fresh-offspring`) drives total extinction (`0` alive) — proving solitary non-clonal cells cannot sustain positive energy balance without heritable clonal kin recognition and adhesion.
2. **Neural weight evolution specifically drives morphology, chemotaxis, and 100% competitive dominance:** Freezing only the `800` neural weights (`fixed-controller`) while leaving `g_i` and `K_i` free for `202` generations collapses the ocean into slow (`0.61 wu/s`) solid jammed blobs (`88.6%` solid interior, `6.5%` thin membrane, `+0.051` chemotaxis) that lose **`0.0%` to `100.0%` (`0` vs `101,535`)** head-to-head against Full V7.

---

## 4. Hardware Throughput (Separate from Scientific Claims)

Measured on **Apple M5 Ultra** (36 CPU cores, 256 GB unified RAM, Apple Metal 3.0, macOS 27.0.1), 100% GPU-resident simulation + GPU-native 3D cellular renderer:

| Workload | Measured Throughput | Wall Horizon | Notes |
|---|---:|---:|---|
| `baffles-ecosystem-v7` (`88k–99k` live brains, `512²` 6-plane field, SDF granite arches) | **`174.7 tps`** | `100,000` ticks in `572.5 s` (`9.5 min`) | `8.59M` births, `0` refused |
| `neural-kimchi-v7` (`79k–119k` live brains, `512²` open darkfield ocean) | **`154.0 tps`** | `100,000` ticks in `649.5 s` (`10.8 min`) | `8.79M` births, `0` refused |
| `sunlight-garden-v7` (`80k–114k` live brains, `512²` benthic sunlit column) | **`88.8 tps`** | `100,000` ticks in `1,126.0 s` (`18.8 min`) | `14.24M` births, `0` refused |
| `fixed-controller` control (`77k–94k` live brains, `512²` open ocean) | **`212.9 tps`** | `100,000` ticks in `469.7 s` (`7.8 min`) | `6.44M` births, `0` refused |
| GPU-native `4K60` (`2160²`, `1,500` frames, `every 3` ticks) + 1080p60 + AVIF pipeline | **`~3.0 min / film`** | `25.0 s @ 60 fps` | Zero PNG disk bloat via direct rawvideo pipe |

---

## 5. Claim 3 — Visual & Motion Review (and Honest Residuals)

Direct human/vision audit of 4K posters, 4-act contact sheets, and `12×`–`18×` 60fps microscopy motion strips (with zero spring boiling) confirmed:
- **`v7-baffles` (`t = 100,000..104,497`):** Turquoise-mint branching brain-coral labyrinths hunted along their flanks by crimson segmented predators between smooth 3D-beveled SDF granite arches (`2.8×` hero), colliding turquoise/magenta cellular frontiers with hollow black lumens and budding rosettes at `12×` microscopy, and multi-clade colonies (`H = 0.999`) draped over all five arches at `1.0×`.
- **`v7-neural-kimchi` (`t = 100,000..104,497`):** Tactile 3D multi-colored coral labyrinths at `2.8×`, glossy emerald, royal-violet, magenta, and amber beveled-Voronoi multicellular worms and rosettes actively flexing, swimming, and dividing across pitch-black void in `18×` motion strips, and continent-scale glowing colonies at `1.0×`.
- **`v7-sunlight-garden` (`t = 100,000..104,497`):** Vivid 3D coral-reef canopy (turquoise brain coral, royal-violet vacuole leviathans, emerald kelp) suspended over pitch-black abyssal void at `3.0×`, and waves of glossy cyan/emerald segmented caterpillars and violet multicellular rosettes swimming across `18×` microscopy motion strips.

### Honest Residuals (What Is Not Done Yet)
1. **Single-seed paired causal campaign so far:** The three `100k` flagships and paired controls establish overwhelming single-seed causal effects (`100.0%` neural dominance over frozen brains, `EXTINCT` without heredity, `90.6%` / `60.9%` mid-to-late climb), while a preregistered multi-seed (`8+` held-out seeds) Gate G9 statistical ensemble remains follow-on work.
2. **Sunlight mid-to-late plateau (`50k → 100k`):** Under intense top-down sunlight (`485` mean generations by `100k`), `sunlight-garden-v7` reaches its dominant canopy reef architecture rapidly by tick `50,000` (`221` gens), yielding an honest `49.0%` biomass / `52.5%` population `NEUTRAL_OR_DRIFT` tie from `50k → 100k` after crushing `t=0` founders `95.3%`.
3. **Open-ocean clade coalescence vs. baffle niche balance:** Periodic `neural-kimchi-v7` coalesces to one hyper-competitive lineage (`H = 0.0` at `100k`, though internally differentiated in `g_i` and `s_i` and still winning `90.6%` from `50k → 100k`), whereas curved stone baffles sustain balanced multi-lineage coexistence (`H = 0.999`) through `273` generations.
4. **Explicit lifting of pure-field `INV-08` & Metal-first GPU backend:** V7 operates under plan §5.4's short-range contact variant (`r_int = 4.8 wu`) alongside the conserved `512²` 6-plane field (preserving `INV-01`–`INV-07` and `INV-09`–`INV-15` strictly) and passes Gate G4 parity across Reference CPU (F64) and Apple Metal 3.0 across all four layouts; NVIDIA CUDA kernels remain follow-on work.
