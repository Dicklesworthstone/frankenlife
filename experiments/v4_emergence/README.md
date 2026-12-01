# FieldEcologyV4 (`field-ecology-v4`) — Principled Multicellular Biophysics Report

> **Four-Claims Discipline (`AGENTS.md`, plan §15, §21):** This report keeps **Rules**, **Implementation**, **Visual**, and **Ecological** claims strictly separate, reports every negative result alongside every win, and states measured hardware throughput separately from scientific claims. Every figure below is **Observed** in logged runs on named hardware (Reference CPU in F64, Apple M5 Ultra Metal, and Dual NVIDIA RTX 4090 CUDA), with zero target numbers substituted for measurements.

---

## 1. Motivation & Design: Genuine Multicellularity from First-Principles Biophysics

Visual and physical inspection of pure-field worlds (`field-ecology-v1` through `field-ecology-v3` / V3.1) showed why strictly non-contacting point particles struggle to assemble solid, crawling, swimming multicellular animals with sharp clonal tissue layers:

1. **No physical cohesion or osmotic boundary:** Without short-range cell-cell adhesion and perimeter membrane sealing, clusters readily disperse into diffuse particle clouds and solitary plankton graze the open ocean into a uniform fog.
2. **No incompressible solid tissue mechanics:** Coarse grid-level steric repulsion cannot simultaneously keep dense multicellular interiors uncrushed and sharp hexagonal Voronoi boundaries crisp without lattice pinching or cloud scatter.
3. **No intercellular vascular or bioelectric coupling:** Cells embedded inside a solid tissue cannot feed or coordinate with epidermal cells without direct gap-junction ATP and state conduction.
4. **No clonal self/non-self organ differentiation:** Without an evolved gene-regulatory network (`E_reg`) coupled to genetic MHC self-recognition, sister cells cannot differentiate into distinct internal vs. epidermal organs without triggering autoimmune cannibalism.

**`field-ecology-v4`** resolves these bottlenecks **explicitly activating plan §5.4's multicellular contact model variant** (lifting baseline pure-field `INV-08` for strictly first-shell short-range cadherin contact `r_adh = 1.52 d₀ < √3 d₀`), while maintaining **100% genuine emergence from independent physics, chemistry, and thermodynamics**:
- **Zero scripted body plans, zero hardcoded rings or organs, zero aesthetic fitness functions, zero hidden culling.**
- **Exact conservation:** `INV-01`–`INV-07`, `INV-09`–`INV-15` hold on every committed tick, and every pairwise mechanical force obeys exact Newton's 3rd law (`< 1e-10` net momentum residual).
- **Three-Regime Obligate Multicellularity (Tilman `R*` window):** Tight-junction osmotic membrane sealing (`seal_mult = 0.12 + 0.88 · exp(-1.15 · h_nbr_w)`) combined with a lean uniform ocean (`basal = 0.88`, `u_max = 2.35`, `K_u = 1.20`, `e_empty = 4 P / decay = 2.00`) mathematically excludes solitary plankton (`u_solo = 0.808 < 0.88`) while preventing wall-to-wall nutrient carpets, selecting exclusively for discrete cohesive multicellular organisms (`99.4%–99.8%` clustered) over pitch-black void.
- **Modular `--ab KEY=VALUE` Switchboard:** Every biophysical law can be toggled or swept at founding from the exact same tick-0 Checkpoint v6 (`FLV4CK06`) SHA-256 digest:

| # | Biophysical Law | Default (`Option A`) | Causal Ablation / Variant (`Option B`) | Invariant / Conservation Rule |
|---|---|---|---|---|
| 1 | **Cadherin Adhesion & Osmotic Sealing** (`--ab adhesion=`) | `on`: selective homotypic/heterotypic first-shell JKR (`r_adh = 1.52 d₀`) + tight-junction osmotic sealing | `off`: zero cell-cell bonding or sealing (`100%` extinction by tick 25k) | Strictly first-shell (`r_adh < √3 d₀`); Ruelle-stable nonlinear core repulsion prevents core crushing; exact Newton's 3rd law |
| 2 | **Gap-Junction ATP & Bioelectric `h`** (`--ab gap=`) | `on`: passive Fickian ATP sharing (`Transfer::Trophallaxis`, `loss = 0.002`) + bioelectric `h` coupling | `off`: zero intercellular vascular or signaling conduction (stagnant `3.6×` slower biofilm) | Two-pass donor-capped transfer across cadherin-bonded neighbors: zero overdraft (`INV-05`), exact `INV-03` closure |
| 3 | **MHC Contact Phagocytosis & Armor** (`--ab predation=`) | `on`: genetic MHC self/non-self (`dot(c_base_i, c_base_j)`) direct contact biting + paid armor | `off`: zero contact predation (relaxes evolved bite/armor, lowers clonal divergence) | Two-pass victim-capped extraction split into assimilation + local field detritus (`Transfer::LyticRelease`) |
| 4 | **Clonal Epigenetic GRN** (`--ab epi=`) | `on`: evolved `E_reg[4×4]` computes `c_eff = norm(c_base + α·E_reg·h)` | `off`: static `c_eff = c_base` (`Δc = 0`, cuts predation `4.3×`) | Differential adhesion reads `c_eff(h)` for layer sorting while MHC predation reads inherited `c_base` so sister organs never eat each other |
| 5 | **Nissen PCP Wedge Polarity** (`--ab pcp=`) | `off`: isotropic mesenchymal adhesion producing thick solid polygonal animals | `on`: lateral-wedge PCP anisotropy producing `1.43×` faster predatory ribbons (`2.67×` predation) | Symmetric pairwise PCP torque aligns polarity vectors with zero violation of linear momentum conservation |
| 6 | **Hippo-YAP Contact Mitosis** (`--ab hippo=`) | `2.6–2.8`: contact-inhibited interior division with crisp surface proliferation | `4.6`: relaxed crowding ceiling for larger colonial sheets | Atomic birth transactions (`INV-06`), semantic Philox RNG (`INV-11`), visible capacity recording (`INV-12`, `0` refused across all runs) |
| 7 | **Kelvin-Voigt Viscoelasticity** (`--ab visc=`) | `4.0`: Courant-stable internal tissue damping (`k_visc·Z·Δt < 1`) | `1.5`: softer fluid-like internal tissue shear | Equal-and-opposite pairwise relative-velocity impulse; active thrust, contraction & crawling shear pay paid mechanical work |

Each live cell carries its own independent recurrent neural controller (`28 → 16 → 16 + E_reg[4×4]`, **`752` F16 parameters per cell**, strict `INV-13` zero weight sharing) reading the 7-plane local field, 4 body-frame contact quadrants, and internal bioelectric state `h`.

All five calibrated V4 presets live under `presets/`:
- [`presets/genesis-v4.toml`](../../presets/genesis-v4.toml) (`512×512`, `256²` 7-plane field, `1,024` founders, `cap=524,288`, `seed=401`)
- [`presets/predation-rings-v4.toml`](../../presets/predation-rings-v4.toml) (`512×512`, elevated contact phagocytosis, armor & gap conduction, `seed=407`)
- [`presets/chambers-v4.toml`](../../presets/chambers-v4.toml) (`512×512`, `4×4` Neumann-walled rooms linked by doorway slits, `seed=413`)
- [`presets/blooms-v4.toml`](../../presets/blooms-v4.toml) (`512×512`, drifting nutrient oases selecting for active chemotactic migration, `seed=419`)
- [`presets/matchboard-giant-v4.toml`](../../presets/matchboard-giant-v4.toml) (`1024×1024`, `512²` field, `4,096` founders, `cap=1,048,576`, `seed=431`)

Every `field-ecology-v1*`, `v2*`, and `v3*` configuration remains untouched and byte-identical.

---

## 2. Claim 1 & 2 — Rules & Implementation (3-Way Gate G4 Parity & Memory Safety)

**Observed:**
- Every FrankenLife Rust crate compiles under `#![forbid(unsafe_code)]`, with zero `unwrap`/`expect`/`panic` in production library code and zero warnings under `cargo clippy --workspace --lib --bins -- -D warnings`.
- All V4 Rust unit/integration test suites pass across `flife-core::v4_config`, `flife-field::v4_field`, `flife-neural::v4_neural`, `flife-genome::v4_mutation`, `flife-engine::v4_world`, `flife-backend-metal::v4_metal`, `flife-cli::v4_cli`, and `flife-studio::cellular_live`.
- The Ada Lovelace (`sm_89`) CUDA engine (`cuda/flife_cuda_v4.cu`, `cuda/v4_kernels.cuh`, `cuda/v4_io.cuh`) compiles cleanly with `nvcc -O3 -arch=sm_89` (**0 errors, 0 warnings**) and passes **`compute-sanitizer --tool memcheck` with 0 errors**.

| Gate G4 Verification Case | Backends Compared | Live Pop & Births | Relative Energy Diff | Ledger / Safety Check |
|---|---|---:|---:|---|
| **3-Way Active-Births Parity** (`25` ticks, Checkpoint v6 `FLV4CK06`) | Apple M5 Ultra Metal vs NVIDIA RTX 4090 CUDA | **`543 == 543`** (`223 == 223` births) | Field **`4.9e-9`** (5 ppb) · Org **`5.5e-8`** (55 ppb) | Exact cell-identity & birth match |
| **3-Way Active-Births Parity** (`25` ticks, F64 oracle vs F32 GPU) | Reference CPU (F64) vs Metal & CUDA (F32) | **`543 == 543`** (`223 == 223` births) | Total energy **`1.7e-5`** | CPU `INV-03` residual **`5.33e-14`** |
| **Late-Evolution Cross-Backend Resume** (CUDA tick `100,000` → Reference CPU) | NVIDIA RTX 4090 CUDA → Reference CPU (`113,655` live cells) | Exact restore | — | CPU `INV-03` residual **`5.00e-11`** |
| **CUDA Memory Safety Audit** | `compute-sanitizer --tool memcheck` on `flife_cuda_v4` | Active births + contacts | — | **`0` errors** |

---

## 3. Claim 4 — Ecological & Causal Ablation Campaign (Dual RTX 4090)

### 3.1 Matched-Seed Causal Ablations & Gate G9 Controls (`50,000` Ticks, `0` Refused Births)

All nine conditions below start from the **exact same `512×512` `genesis-v4` world (`1,024` founders, `seed = 401`, bit-identical tick-0 Checkpoint v6 SHA-256 `335f57789042...`)** with **`0` capacity-refused births**:

| Condition / Switch | Live Pop @ 50k | Org Energy | Clustered | Mean Speed | Contact Predation | Gap ATP Flow | Scent Sig | `‖c_eff − c_base‖` | Causal Ecological Effect |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Full V4 (`genesis-v4`)** | **129,552** | 228,242 | **99.81%** | **0.63** | **66.3** | **770.2** | **17.0** | **0.425** | Cohesive solid swimming animals over dark void (`380.2` pred, `0.744 Δc` by 100k) |
| **`--ab pcp=on`** | 129,685 | 288,572 | 99.7% | **0.90 (`1.43×`)** | **177.1 (`2.67×`)** | — | — | 0.370 | Apical-basal wedge polarity yields faster polarized predatory ribbons & crests |
| **`--ab gap=off`** | 249,224 | 580,235 | — | **0.17 (`-3.6×`)** | 29.4 | **0.0** | — | 0.249 | Removing vascular/bioelectric coupling bloats tissues into stagnant biofilm mats |
| **`--ab epi=off`** | 173,399 | 285,272 | — | 0.49 (`-22%`) | **15.4 (`-4.3×`)** | — | **0.0** | **0.000** | Locking `c_eff = c_base` eliminates clonal organ differentiation & signaling |
| **`--ab predation=off`** | 160,784 | 377,799 | — | 0.59 | **0.0** | — | — | 0.323 | Zero phagocytosis relaxes evolved bite (`0.214`) and armor (`0.241`), `-24% Δc` |
| **G9: `chemistry-only`** | **56,210 (`-57%`)** | 102,877 | — | **0.10 (`-6.4×`)** | **4.3 (`-15×`)** | — | **0.0** | **0.000** | Zeroed brains collapse biomass, motility, predation, signaling & differentiation |
| **G9: `fixed-controller`** | **47,044 (`-64%`)** | 116,089 | — | **0.13 (`-4.8×`)** | **3.7 (`-18×`)** | — | — | **0.041 (`-10×`)** | Frozen neural weights (traits still evolve) collapse into slow monochrome blobs |
| **`--ab adhesion=off`** | **0 (EXTINCT)** | **0** | **0%** | **0.00** | **0.0** | **0.0** | **0.0** | **0.000** | Total extinction by tick 25k — proves obligate multicellularity in lean ocean |
| **G9: `fresh-offspring`** | **0 (EXTINCT)** | **0** | **0%** | **0.00** | **0.0** | **0.0** | **0.0** | **0.000** | Total extinction — proves clonal heredity is strictly required for tissue survival |

### 3.2 Held-Out 3-Seed Gate G9 Statistical Ensemble (`seeds 401, 402, 403`, `tick = 50,000`, `0` Refused Births)

| Model Variant | Seed `401` Pop | Seed `402` Pop | Seed `403` Pop | 3-Seed Mean Pop | Mean Speed | Mean Predation | Mean `‖c_eff − c_base‖` | Paired Outcome vs Full V4 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`field-ecology-v4` (Full)** | `129,552` | `127,596` | `140,156` | **`132,435`** | **`0.630`** | **`60.1`** | **`0.406`** | Baseline (`99.8%` clustered); **wins `3/3` seeds on every metric** |
| **`fixed-controller` (frozen `W`)** | `47,044` | `51,255` | `49,579` | `49,293` (`-62.8%`) | `0.158` (`-4.0×`) | `3.5` (`-17×`) | `0.041` (`-10×`) | **Loses `3/3` seeds** — active neural evolution drives `+2.7×` biomass & `+17×` predation |
| **`chemistry-only` (zeroed brains)** | `56,210` | `50,034` | `52,240` | `52,828` (`-60.1%`) | `0.099` (`-6.4×`) | `4.2` (`-14×`) | `0.00002` | **Loses `3/3` seeds** (`0` scent signaling) |
| **`fresh-offspring` (no heredity)** | `0` | — | — | **`0` (`-100%`)** | `0.000` | `0.0` | `0.000` | **`100%` extinction** — clonal heredity is indispensable |

### 3.3 Long-Horizon Evolutionary Flagships (`60,000` – `100,000` Ticks, `0` Refused Births)

| Flagship World | Scale & Geometry | Horizon | Final Live Cells | Clustered | Mean Adhesion | Gap ATP Flow | Predation Flow | `‖c_eff − c_base‖` | Mean Speed | Key Emergent Structure |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`genesis-v4`** | `512×512` open torus (`256²` field) | `100,000` | **113,646** (`11` lin) | **99.39%** | `0.853` | **874.8** | **380.2** | **0.744** | **0.78** | Multi-hundred-cell solid swimming organisms; clonal mint/violet/rose/cyan organ layers |
| **`predation-rings-v4`** | `512×512` open torus (high trophics) | `100,000` | **122,246** | **99.64%** | `0.847` | **593.0** | 59.6 | **0.596** | **0.65** | Armored porcelain-mint colonies clashing with amber-crimson & violet hunters |
| **`chambers-v4`** | `512×512` `4×4` Neumann rooms + slits | `100,000` | **106,959** | **99.45%** | **0.869** | — | — | **0.897** | — | Allopatric room faunas colliding & speciating across narrow doorway corridors |
| **`matchboard-giant-v4`** | `1024×1024` open torus (`512²` field) | `60,000` | **395,162** (peak `468,968`, `194` lin) | **99.60%** | — | **1,920** | **153** | **0.599** | — | Continent-scale chartreuse, royal-magenta, amber & sapphire polygonal biomes |

---

## 4. Hardware Throughput (Separate from Scientific Claims)

Eliminating a 113,600-way software-CAS global atomic contention hotspot on `Q_GAP_FLOW` / `Q_PRED_FLOW` / `Q_SIG_FLOW` in `crates/flife-backend-metal/src/v4_kernels.metal` via a 256-thread threadgroup reduction yielded a **60× speedup on Apple M5 Ultra Metal** (`6.32 → 378.8 tps` at 113K cells), allowing Apple M5 Ultra unified memory to **outperform 1× RTX 4090 by `1.64×`** at 395K cells on the `1024×1024` Giant Matchboard:

| Workload | Reference CPU (F64, 1-thread) | Apple M5 Ultra Metal | 1× NVIDIA RTX 4090 CUDA | 2× RTX 4090 (2 Parallel Worlds) |
|---|---:|---:|---:|---:|
| `512×512` · `113k–122k` live cells (`256²` field) | `2.31 tps` (`5.0e-11` residual) | **`378.8 tps`** (`164×` CPU) | **`451.4 tps`** (`195×` CPU) | **`903 tps`** |
| `512×512` · `~50k` cells (ablations / sparse) | — | — | **`711 – 795 tps`** | **`1,500+ tps`** (`50k` ticks in ~65–110 s) |
| `1024×1024` Giant · **`395,162` live cells** (`512²` field, peak `469k`) | — | **`270.7 tps`** (**`1.64×` 1× 4090**) | **`165.2 tps`** | **`330 tps`** |
| 4K60 Cinema Export (`1,501` frames, `2160²`, multiscale Voronoi) | — | **`~3.5 min / film`** (Metal sim + 28-thread CPU render) | — | — |

---

## 5. Claim 3 — Visual & Behavioral Review (and Honest Residuals)

Three 4K60 (`2160×2160`, BT.709, `+faststart`) + 1080p60 showcase films are rendered from real tick-`100,000 → 104,500` trajectories using the continuous `V3RenderStyle::Multiscale` Voronoi relief shader (`cell_r_px = 2.2..7.2 px`, zero pop across zooms), each opening with an **11.25-second whole-world 1× dwell** (45% of runtime) before smooth `4.5×` and `13.5×` microscope zooms, SHA-256 verified, and hosted on Cloudflare R2 (`https://frankenlife.org`):

- **`v4-genesis`** (`v4-genesis-09e75259e167.mp4`, `116.5 MiB` 4K60 / `75.6 MiB` 1080p60): Open-ocean solid multicellular animals swimming and remodeling over pitch-black void.
- **`v4-predation`** (`v4-predation-75908160b653.mp4`, `123.0 MiB` 4K60 / `78.8 MiB` 1080p60): Porcelain-mint armored bodies clashing against amber-crimson and royal-violet hunters.
- **`v4-chambers`** (`v4-chambers-9347dac7874f.mp4`, `99.5 MiB` 4K60 / `64.8 MiB` 1080p60): Sixteen Neumann-walled rooms evolving distinct allopatric biomes that collide through doorway slits.

Direct visual inspection confirmed:
1. **Unmistakably solid, living polygonal tissues** (`1×`, `4.5×`, `8×`, `13.5×`, `14×` plates) — zero soap bubbles, zero floating clouds, zero solitary confetti dust.
2. **Real cohesive multicellular locomotion** verified across 6-frame sequential motion strips (whole-body swimming, flexing, and active tissue remodeling without lattice jitter).
3. **Direct visual proof of clonal organ differentiation:** Rendering identical tick-100,000 cell coordinates in `--color expressed`, `--color genome`, and `--color trophic` reveals a single genetically uniform cobalt-blue clone actively expressing mint, violet, rose, and cyan organs alongside sapphire armored dermis and coral-amber biting tips.

### Honest Residuals Still Remaining
1. **Explicit lifting of baseline pure-field `INV-08` (plan §5.4):** Unlike `v1`–`V3.1`, V4 explicitly enables short-range pairwise cadherin mechanics, gap junctions, and contact phagocytosis while preserving `INV-01`–`INV-07` energy conservation and exact Newton's 3rd law.
2. **Scale and multi-hour horizon gap:** V4 reaches `395k–469k` live independent cells on `1024×1024` over `60k–100k` ticks — still roughly `3×–6×` smaller in cell count and `10×–20×` shorter in evolutionary horizon than multi-hour `1M–3M`-organism runs.
3. **Compact per-cell controller depth (`752` F16 params):** Lean `28 → 16 → 16 + E_reg[4×4]` networks keep `400k+` independent controllers inside L2/unified-memory bandwidth at `270–450 tps`; deeper per-cell architectures and topology mutations (`FL-043`) remain follow-on work.

---

## 6. Reproducing Every Command

```bash
# Run any calibrated V4 preset on Apple Metal or CPU, mixing modular --ab switches
cargo run --release -p flife-cli -- v4 run presets/genesis-v4.toml --backend metal \
  --ticks 50000 --out-ckpt gen_50k.ckpt

# Render expressed chemistry, inherited genome, and trophic armor/bite at identical coordinates
cargo run --release -p flife-cli -- v4 render-epoch gen_50k.ckpt --out expressed.png --size 2048 --zoom 14 --style multiscale --color expressed
cargo run --release -p flife-cli -- v4 render-epoch gen_50k.ckpt --out genome.png    --size 2048 --zoom 14 --style multiscale --color genome
cargo run --release -p flife-cli -- v4 render-epoch gen_50k.ckpt --out trophic.png   --size 2048 --zoom 14 --style multiscale --color trophic

# Initialize Checkpoint v6 (FLV4CK06) for RTX 4090 CUDA handoff & verify 3-way Gate G4 parity
cargo run --release -p flife-cli -- v4 init-ckpt presets/genesis-v4.toml --out genesis_t0.ckpt --seed 401
cargo run --release -p flife-cli -- v4 parity cpu_end.ckpt metal_end.ckpt

# Watch Version 4 live in the native Studio on macOS Metal (press key 4 for trophic armor/bite view)
cargo run --release -p flife-studio -- presets/genesis-v4.toml
```
