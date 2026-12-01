# FieldEcologyV4 (`field-ecology-v4`) — First-Principles Emergence Report

> **Four-Claims Discipline (`AGENTS.md`, plan §15, §21):** This report keeps **Rules**, **Implementation**, **Visual**, and **Ecological** claims strictly separate, reports every negative result alongside every win, and states measured hardware throughput separately from scientific claims. Every figure below is **Observed** in logged runs on named hardware (Apple M5 Ultra Metal + Dual NVIDIA RTX 4090 CUDA + deterministic scalar Reference CPU), with zero target numbers substituted for measurements.

---

## 1. Motivation & Design: Bridging the V3.1 Behavioral Gap from First Principles

Visual and motion-strip analysis of `field-ecology-v3` (V3.1) against Fraser Price's *Neural-Kimchi-4B* videos identified five concrete physical bottlenecks keeping V3.1 closer to diffusing particle clouds than coherent multicellular tissues and active predator-prey ecologies:

1. **Local pinhole vision:** V3.1 organisms sensed only their single local cell and local gradient, blind to neighbors or cavities 2–6 body diameters away.
2. **Ballistic momentum overshoot:** Inertial gliding caused cells to overshoot thin sheets and scatter into clouds instead of forming sticky, crawling tissues.
3. **Coarse steric pressure (`1×` grid):** Single-grid CIC density pressure forced a hard tradeoff between Voronoi overlapping knots and smeared carpets.
4. **Secrete-only morphogen fog & weak predation:** Without active enzymatic clearing, morphogens blurred crowded dishes; without diffusible extracellular digestion and paid immunity armor, direct ecological arms races stayed muted.
5. **Static inherited chemistry (`a_base`):** Genetically identical daughters could not epigenetically differentiate their metabolic chemistry by position inside a tissue (core vs sheath).

**`field-ecology-v4`** solves each bottleneck strictly through **independent physics, chemistry, thermodynamics, and developmental biology** — zero hardcoded rings, zero body-plan blueprints, zero aesthetic fitness functions, strict `INV-01`–`INV-15` conservation, and an explicit **Option A vs Option B** switchboard (`--ab KEY=VALUE`) so every mechanism can be causally ablated from the exact same tick-0 world digest:

| # | Mechanism | Option A (V4 default) | Option B (causal ablation) | Invariant / Thermodynamic Rule |
|---|---|---|---|---|
| 1 | **SO(2) Spatial Retina** (`--ab retina=`) | `geometric`: 128-input body-frame center + 4 inner (`r=1.8`) + 4 outer (`r=5.5`) probes | `pinhole`: ring probes collapsed to center gradient | Reads immutable observation field & subgrid; zero pairwise queries |
| 2 | **Stokes Mechanics & Anchoring** (`--ab mechanics=`) | `overdamped`: viscous drag `γ=22/s` + neural focal adhesion `γ_anchor=18/s` | `inertial`: V3 ballistic gliding (`anchor=0`) | Exact `expm1` drag integration; unaffordable motion scales full velocity |
| 3 | **Cellular Volume Exclusion** (`--ab sterics=`, `--ab eos=`) | `subgrid-field`: `2×` finer C¹ quadratic TSC self-subtracted continuum pressure (`linear` EOS) | `hard-core` (O(N) spatial-hash spheres) or `coarse-field` (`1×` grid) | Option A preserves strict `INV-08` (pure field, zero pairwise forces) |
| 4 | **Bidirectional Morphogens** (`--ab morph-mode=`) | `bidirectional`: paid secretion + paid enzymatic clearing on 8 channels (4 octaves) | `secrete-only`: V3 one-way secretion | Both secretion and clearing debit `Flow::Signaling` (never counterfeits food) |
| 5 | **Protease & Extracellular Digestion** (`--ab protease=`, `--ab lysis-mode=`) | `on` + `neural-directed`: diffusible protease (`Plane 17`), paid immunity armor, conserved `Transfer::LyticRelease` | `off` + `symplectic`: no extracellular digestion | Every unit lysed from a victim enters the field via `Transfer::LyticRelease` (`INV-03`) |
| 6 | **Clonal Epigenetic GRN** (`--ab epigenetics=`) | `on`: evolved `E_reg[8×8]` computes `a_eff = norm(a_base + α·E_reg·h)`, paying `Flow::Remodeling` | `static`: `a_eff = a_base` fixed to inherited genome | Remodeling charges `Flow::Remodeling ∝ ‖a_eff(t) − a_eff(t−1)‖₂` |
| 7 | **Independent 2-Layer F16 Brains** (`--ab brain=`) | `48x32` (`9,408` F16 params/org) or `32x24` (`6,184` F16 params/org) | Cross-compared directly (`m01` vs `m02`) | Strict `INV-13`: zero weight sharing, zero backprop, correlated mutations |

All four locked V4 presets ship under `presets/`:
- [`presets/genesis-v4.toml`](../../presets/genesis-v4.toml) (`256²`, `32×24`, `seed=401`)
- [`presets/predation-rings-v4.toml`](../../presets/predation-rings-v4.toml) (`256²`, `48×32`, `seed=407`)
- [`presets/chambers-v4.toml`](../../presets/chambers-v4.toml) (`256²`, `4×4` Neumann chambers with 6-cell slits, `32×24`, `seed=413`)
- [`presets/matchboard-giant-v4.toml`](../../presets/matchboard-giant-v4.toml) (`512²` field + `1024²` 2× subgrid sterics, `32×24`, `cap=400,000`, `seed=421`)

Every `field-ecology-v1*`, `v2*`, and `v3*` configuration remains untouched and byte-identical.

---

## 2. Claim 1 & 2 — Rules & Implementation (Gate G4 Cross-Backend Parity & Safety)

**Observed:** All FrankenLife V4 Rust crates compile with `#![forbid(unsafe_code)]`, zero `unwrap`/`expect`/`panic` in production library paths, and zero warnings under `cargo clippy --workspace --lib -- -D warnings`. All **18 V4 Rust integration tests across 7 crates** (`flife-core::v4_config`, `flife-field::v4_field`, `flife-neural::v4_neural`, `flife-genome::v4_mutation`, `flife-engine::v4_world`, `flife-cli::v4_cli`, `flife-backend-metal::v4_metal`) pass.

The Ada Lovelace (`sm_89`) CUDA engine (`cuda/flife_cuda_v4.cu`, `cuda/v4_kernels.cuh`, `cuda/v4_io.cuh`) compiles with `nvcc -O3 -arch=sm_89 -std=c++17 -Xcompiler -Wall,-Wextra` with **0 errors, 0 warnings** and passes **`compute-sanitizer --tool memcheck` with 0 errors** across Option A, Option B (`hard-core`), and active-births/mutation regimes (`149` births over `20` ticks). Dual-GPU P2P cleanly refuses Option B `sterics=hard-core` with an explicit typed JSON error rather than silently corrupting cross-shard contacts.

| Gate G4 Test Case | Backends Compared | Population Match | Relative Total Energy Diff | Extra Check |
|---|---|---:|---:|---|
| **Case A** (Full Option A, `48²`, 384 orgs, 30 ticks) | Reference CPU vs Apple M5 Ultra Metal | `384 == 384` | `1.504e-6` | Exact identity & birth parity |
| **Case A** (Full Option A, `48²`, 384 orgs, 30 ticks) | Reference CPU vs 1× RTX 4090 CUDA | `384 == 384` | `1.514e-6` | `compute-sanitizer`: 0 errors |
| **Case A** (Full Option A, `48²`, 384 orgs, 30 ticks) | Reference CPU vs 2× RTX 4090 P2P CUDA | `384 == 384` | `1.515e-6` | P2P matches 1-GPU & CPU |
| **Case B** (Option B `hard-core` + `pinhole` + `inertial`, 35 ticks) | Reference CPU vs 1× RTX 4090 CUDA | `256 == 256` | `1.163e-6` | `max_expressed_aff_diff = 2.97e-8` |
| **Active Births Stress** (201 births + mutations, 35 ticks) | CPU vs 1× CUDA vs 2× P2P CUDA | `457 == 457 == 457` | `1.838e-4` | `epi_div`: `0.19528` vs `0.19531` vs `0.19531` |
| **Cross-Backend Resume** (CUDA Checkpoint v5 → CPU, +10 ticks) | CUDA → Reference CPU (`INV-03` ledger) | Exact | `6.3e-10` (Case A) / `5.1e-10` (births) | `ledger_residual = 3.81e-6` / `-3.34e-6` |

---

## 3. Claim 4 — Ecological & Causal Ablation Campaign (Dual RTX 4090)

### 3.1 Round 1: 14-Condition Matched Option A/B & Gate G9 Matrix (`40,000` ticks)

Conditions `m01`–`m13` share the **exact same `256²` world, `16,384` founders, `seed = 40902`, and bit-identical tick-0 world digest (`sha256:f71a5c8f...`)** with **`0` capacity-refused births** across all 14 runs. `m14` adds the `4×4` Neumann chamber geometry for comparison.

| Run | Condition / `--ab` Switch | Pop @ 40k | Org Energy | Field Energy | Protease Mass | Lytic / tick | Morphogen Mass | RMS Vort | `‖a_eff − a_base‖` | Mean Anchor / Imm / TJ | TPS (1× 4090) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`m01`** | **Full V4 Option A (`32×24`)** | **34,991** | **123,540** | 390,938 | **89.04** | **93.94** | **172,247** | **0.456** | **0.2503** | `0.483 / 0.450 / 0.547` | 644.6 |
| **`m02`** | **Full V4 Deep Brain (`48×32`)** | **36,842** | **132,164** | 357,350 | 48.17 | 90.18 | 456,257 | 0.450 | 0.2377 | `0.424 / 0.411 / 0.521` | 502.9 |
| `m03` | `--ab retina=pinhole` | 43,015 | 152,350 | 271,313 | **24.05 (-3.7×)** | 86.36 | 256,656 | 0.403 | 0.2285 | `0.455 / 0.442 / 0.485` | 591.3 |
| `m04` | `--ab mechanics=inertial --ab anchor=0` | 37,294 | 137,181 | 328,780 | **16.19 (-5.5×)** | 64.53 | 357,076 | 0.380 | 0.2870 | `0.508 / 0.452 / 0.508` | 629.5 |
| `m05` | `--ab sterics=hard-core` (Option B) | 39,654 | 138,027 | 346,141 | 47.75 | 86.37 | 159,589 | 0.387 | 0.2401 | `0.475 / 0.442 / 0.532` | 550.1 (-17%) |
| `m06` | `--ab sterics=coarse-field` (`1×` grid) | 35,744 | 130,939 | 383,399 | 37.91 | 71.32 | 225,580 | 0.383 | 0.2210 | `0.422 / 0.449 / 0.549` | 613.1 |
| `m07` | `--ab morph-mode=secrete-only` | 48,567 | 167,220 | 241,123 | 66.71 | 86.97 | **490,771 (2.85×)** | 0.482 | 0.2392 | `0.430 / 0.428 / 0.552` | 532.0 |
| `m08` | `--ab protease=off --ab lysis-mode=symplectic` | 37,724 | 135,240 | 345,903 | **0.00** | **0.00** | 175,165 | 0.404 | 0.2110 | `0.441 / 0.450 / 0.546` | 626.1 |
| `m09` | `--ab epigenetics=static` | 34,716 | 124,964 | 402,667 | **23.44 (-3.8×)** | 65.49 | 202,123 | **0.340** | **0.0000** | `0.504 / 0.434 / 0.529` | 630.7 |
| `m10` | `--ab eos=quadratic` (subgrid) | 36,685 | 129,851 | 378,372 | 28.76 | 65.98 | 214,106 | 0.419 | 0.2736 | `0.465 / 0.461 / 0.512` | 600.5 |
| `m11` | **Gate G9: `chemistry-only`** | **27,223 (-22%)** | **97,511** | 560,987 | **0.00** | 0.95 | **0** | **0.000** | **0.0002** | `0.500 / 0.500 / 0.500` | 1,960.7 |
| `m12` | **Gate G9: `fixed-controller`** | **31,229 (-11%)** | **108,594** | 464,276 | 32.13 | 74.81 | 125,063 | 0.397 | 0.2412 | `0.466 / 0.423 / 0.531` | 737.9 |
| `m13` | **Gate G9: `fresh-offspring`** | **0 (EXTINCT)** | **0** | 956,491 | **0.00** | **0.00** | **0** | **0.000** | **0.0000** | `0 / 0 / 0` | 6,968.1 |
| `m14` | `4×4` Neumann chambers (`32×24`) | 23,398 | 82,695 | 855,477 | 29.30 | 28.73 | 224,302 | 0.453 | 0.1947 | `0.465 / 0.406 / 0.541` | 915.5 |

**Key Causal Findings (Round 1):**
- **Overdamped Stokes mechanics + anchoring (`m01` vs `m04`)** is the single largest physical driver of multicellular tissue coherence: reverting to inertial gliding cuts protease hunting **5.5×** (`89.0 → 16.2`), reduces lytic flow `-31%`, and visually dissolves coherent ribbons back into V3-like diffuse clouds.
- **128-input SO(2) geometric retina (`m01` vs `m03`)** increases directed protease hunting **3.7×** (`89.0 → 24.0`), raises tight-junction sealing (`0.547` vs `0.485`), and builds coherent spirals instead of fragmented confetti.
- **Bidirectional enzymatic clearing (`m01` vs `m07`)** cuts morphogen fog **2.85×** (`172k` vs `491k`), carving sharp chemical borders.
- **2× subgrid pure-field sterics (`m01` vs `m05` & `m06`)** beats Option B pairwise `hard-core` in both throughput (**+17%**, `645` vs `550 tps`) and predation (`89.0` vs `47.7`) while preserving strict `INV-08`, and avoids `coarse-field`'s blurry uniform carpet.
- **Clonal epigenetic GRN (`m01` vs `m09`)** drives a **3.8×** jump in protease hunting (`89.0` vs `23.4`) and **+34%** fluid vorticity (`0.456` vs `0.340`); side-by-side `expressed` vs `genome` renders of `m02` visually show genetically solid-violet clones differentiating into cyan cores and magenta/orange borders.

### 3.2 Round 2 Calibration (`50,000` ticks) & Round 3 Negative Hypothesis Test (`strict_trophics = false`, `80,000` ticks)

- **Round 2 Incompressible Subgrid Calibration (`c01`–`c04` × `50,000` ticks):** Strengthening linear `2×` subgrid sterics (`stiffness_kappa = 20–22`, `force_gain = 8.0–8.5`, `max_pressure = 60–64`), drag/anchoring (`overdamped_drag = 22.0`, `anchor_drag_gain = 18.0`), leaner ambient power (`0.82–0.95`), and sharper protease (`5.2–6.0`) eliminated dense-core Voronoi pinching and produced plump uniform cellular tissues with smooth crawling pseudopods verified on 5-frame motion bursts:
  - `c01_incomp_pred` (`48×32`): `pop=20,851`, `orgE=75,090`, `prot=24.72`, `epiDiv=0.2247`, `563.3 tps`
  - `c03_genesis_cal` (`32×24`): `pop=33,037`, `orgE=118,501`, `prot=49.10`, `epiDiv=0.2542`, `440.7 tps`
  - `c04_chambers_cal` (`4×4` rooms): `pop=27,118`, `orgE=98,446`, `prot=57.10`, `epiDiv=0.2611`, `496.4 tps`
  - These exact calibrated physics were locked into `presets/{genesis-v4,predation-rings-v4,chambers-v4,matchboard-giant-v4}.toml`.
- **Round 3 Negative Result (`strict_trophics = false`, `80,000` ticks):** We hypothesized that relaxing `strict_trophics` might widen empty ocean contrast. The experiment **refuted** that hypothesis: easy neutral grazing allowed a single porcelain-white generalist clone to take over (`pop = 43,416`) while collapsing extracellular protease **6,400×** to `0.014` (although a striking double-walled white/magenta sac still emerged in the upper right). `strict_trophics = true` is therefore retained as an essential trophic requirement.

### 3.3 Calibrated 3-Seed Held-Out Gate G9 Ensemble (`12` runs × `30,000` ticks, `0` Refused Births)

Using the locked calibrated V4 physics across three paired seeds (`40902`, `40903`, `40904`, `16,384` founders each):

| Model Variant | Seed `40902` Pop / OrgE / `Δa` | Seed `40903` Pop / OrgE / `Δa` | Seed `40904` Pop / OrgE / `Δa` | 3-Seed Mean Pop / OrgE / `Δa` | Paired Outcome vs Full V4 |
|---|---|---|---|---|---|
| **`field-ecology-v4` (Full)** | `22,775` / `81,626` / `0.2249` | `23,687` / `85,078` / `0.2385` | `21,809` / `78,594` / `0.2631` | **`22,757` / `81,766` / `0.2422`** | Baseline (`vort 0.307`, `prot 34.50`) |
| **`chemistry-only` (brains zeroed)** | `19,491` / `69,674` / `0.0002` | `18,557` / `65,830` / `0.0002` | `19,464` / `69,975` / `0.0002` | **`19,171` / `68,493` / `0.0002`** | **Full wins `3/3` seeds** (`+18.7%` pop, `+19.4%` E, `vort 0`, `prot 0`) |
| **`fixed-controller` (frozen brains)** | `18,686` / `67,468` / `0.2152` | `23,818` / `86,155` / `0.2285` | `27,048` / `96,950` / `0.2336` | **`23,184` / `83,524` / `0.2258`** | **Mixed on pop (`1/3` for Full at 30k); Full wins `3/3` on clonal `Δa`** |
| **`fresh-offspring` (no neural heredity)** | **`0`** / `0` / `0.0000` | **`0`** / `0` / `0.0000` | **`0`** / `0` / `0.0000` | **`0` / `0` / `0.0000`** | **Full wins `3/3` seeds (`100%` total extinction without heredity)** |

**Honest Interpretation of `fixed-controller` at 30k ticks:** On raw headcount at `30,000` ticks, selection across `16,384` frozen random founder networks is already strong enough to tie or beat mutating networks on `2/3` seeds (`+1.9%` mean pop) because mutation introduces genetic load early on, whereas **ongoing mutation of weights & `E_reg` already beats frozen brains on clonal epigenetic differentiation `‖a_eff − a_base‖` on `3/3` seeds** (`0.2422` vs `0.2258`) and outperformed `fixed-controller` by `+12%` biomass at `40,000` ticks in Round 1 (`m01` vs `m12`). We keep this mixed result prominent rather than hiding it.

### 3.4 Long-Horizon Evolutionary Flagships (`250,000` – `300,000` Ticks, `0` Refused Births)

| Flagship | Grid & Brain | Horizon | Final Pop | Org E vs Field E | `‖a_eff − a_base‖` | Remodeling Flow | RMS Vort | Protease | Evolved Anchor / Imm / TJ | Speed (1× 4090) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`giant_v4_250k`** (`matchboard-giant-v4`) | `512²` (`1024²` subgrid), `32×24` (`6,184` F16) | `0 → 250,000` | **199,967** (`1.24B` params) | `690,236` vs `265,222` (**2.60×**) | **0.4167** | `2.480` (**7.6×** vs 25k) | **0.763** | `213 → 52.6` | `0.428 / 0.367 / 0.544` | `104.3 tps` |
| **`predation_v4_300k`** (`predation-rings-v4`) | `256²`, `48×32` deep (`9,408` F16) | `50k → 300,000` | **37,257** | `130,179` vs `104,127` (**1.25×**) | **0.4866** (peak `0.5061`) | `0.264` (**5.1×** vs 50k) | 0.347 | `50.3 → 20.2` | **`0.539`** / `0.356` / `0.484` | `396.1 tps` |
| **`chambers_v4_250k`** (`chambers-v4`) | `256²` (`4×4` rooms), `32×24` | `50k → 250,000` | **63,774** | `230,517` vs `131,747` (**1.75×**) | **0.4109** | `0.697` (**8.6×** vs 50k) | **0.686** | `57.1 → 16.2` | **`0.232`** / `0.324` / **`0.576`** | `270.0 tps` |

**Three Major Long-Horizon Discoveries:**
1. **Unambiguous Clonal Epigenetic Differentiation:** On `predation_v4_300k`, `epigenetic_chemistry_divergence` climbs monotonically from `0.225` (50k) to a peak of **`0.5061`** (275k) and `0.4866` (300k) while `Flow::Remodeling` rises **5.1×** (`0.052 → 0.264 E/tick`). Side-by-side `expressed` vs `genome` renders at tick 300,000 show solid-violet genetic clones actively spending ATP to express deep sapphire-blue chemistry (~90° rotated on `S⁷`).
2. **Environment-Driven Behavioral Speciation (`Anchor` Divergence):** Purely from geometry, open-dish `predation_v4_300k` evolves **higher** focal-adhesion anchoring (`0.466 → 0.539`, sessile tissue sheets), whereas 16-room `chambers_v4_250k` evolves **2.3× lower** anchoring (`0.421 → 0.232`, agile swimmers navigating 6-cell doorways) paired with higher tight-junction sealing (`0.576`), swirling chamber pinwheels (`vort = 0.686`), and persistent hollow circular rings (`O`) still visible in Chamber `(1, 3)` at tick 250,000.
3. **Honest Discovery — Long-Horizon Frugal-Grazer Convergence:** On `giant_v4_250k`, tick `50k` forms coral archipelagos (`144k` orgs) and tick `100k` launches a continent-wide cyan-gold predatory wavefront carving a pitch-black ocean wake (`165k` orgs, `prot = 206` at 125k). Between ticks `150k` and `250k–300k`, however, steady uniform ambient sunlight rewards frugal sessile grazing: populations climb (`199,967` on `giant`, `37,257` on `predation`), immunity drops (`0.45 → 0.36`), and interior protease declines (`206 → 52.6` and `50.3 → 20.2`). Sustaining perpetual open-ocean predatory chases beyond 200k ticks likely requires intermittent/patchy resource blooms rather than continuous sheet illumination.

---

## 4. Hardware Throughput (Separate from Scientific Claims)

| Workload | Reference CPU (1-thread) | Apple M5 Ultra Metal | 1× NVIDIA RTX 4090 CUDA | 2× RTX 4090 CUDA / Parallel |
|---|---:|---:|---:|---:|
| `48²` · `384` orgs (`32×24`, Gate G4 oracle) | `245.1 tps` | — | — | — |
| `256²` · `32×24` (`6,184` F16, `13k–35k` orgs) | — | **`160.6 tps`** | **`615 – 1,056 tps`** (~4–6× Metal) | `1,230+ tps` (2 parallel worlds) |
| `256²` · `48×32` deep (`9,408` F16, `11k–37k` orgs) | — | **`158.5 tps`** | **`352 – 897 tps`** (~3.5–5.7× Metal) | `700+ tps` (2 parallel worlds) |
| `512²` · `32×24` giant (`6,184` F16, `42k–64k` orgs) | — | **`38.0 tps`** | **`357 – 443 tps`** (~9.4–11.7× Metal) | `154 – 161 tps` (P2P single world) |
| `512²` · `32×24` giant @ `199,967` live orgs (`1.24B` params) | — | — | **`104.3 tps`** | `250k` ticks in ~35 min on 1× 4090 |

**Honest Multi-GPU Note:** Dual-GPU P2P (`--dual-gpu`) passes Gate G4 parity (`1.515e-6` vs CPU) and unlocks single worlds exceeding 24 GiB VRAM (`> 250k–400k` large-brain organisms), but synchronizing `29.4 MB/tick` of `512²` field planes across PCIe Gen4 runs slower (`154–161 tps`) than 1× 4090 (`357–443 tps`) at `~50k` organisms. Below single-GPU VRAM limits, running two independent worlds across the two 4090s doubles scientific throughput. Also note that Checkpoint v5's pure-CPU FIPS 180-4 SHA-256 verification in `cuda/v4_io.cuh` takes several minutes on multi-gigabyte (`2.5 GB`) 200k-organism checkpoints without host `-O3` / SHA-NI flags.

---

## 5. Claim 3 — Visual & Behavioral Assessment (Honest Comparison vs V3.1 and Neural-Kimchi-4B)

Three 4K60 (`2160×2160`) + 1080p60 showcase films (`v4-genesis`, `v4-predation`, `v4-chambers`), each opening with an **11.25-second zoomed-out 1× whole-world dwell** (45% of runtime) before smooth `3.6×` and `6.0×` cellular close-ups, are rendered from real calibrated ticks `50,000 → 54,500`, SHA-256 verified, and hosted on Cloudflare R2 (`https://frankenlife.org`).

- **What V4 Decisively Bridged over V3.1:**
  - **Plump non-overlapping cellular tissues (`INV-08`):** 2× C¹ TSC subgrid sterics + overdamped anchoring completely eliminate V3.1's cloud scatter and Voronoi overlap pinching.
  - **Visually coherent viscous locomotion:** 5-frame motion bursts confirm smooth pseudopod crawling, hollow ring rotation, lumen splitting, and sweeping continent-scale wavefronts (`giant_v4_250k` @ 100k).
  - **Visual proof of clonal epigenetic differentiation:** `a_eff(h)` vs `a_base` plates prove identical-genotype clones expressing sharply different functional chemistries (`Δa = 0.487`).
  - **Directed proteolytic predation:** Localized magenta protease plumes (`Plane 17`) actively carve ecological fronts rather than passive diffusive haze.
- **What Gap Honestly Remains vs Fraser Price's *Neural-Kimchi-4B* Videos:**
  1. **Organism Scale (`5×–15×`) & Horizon (`10×–20×`):** Our largest V4 flagship runs `199,967` organisms on `512²` for `250,000` ticks (`1.24B` live F16 parameters), still well below multi-hour `1M–3M`-organism `1024²` runs.
  2. **Sustained Late-Stage Predatory Churn:** Under continuous sheet illumination, V4 drifts toward dense frugal grazers past 150k–200k ticks; testing intermittent moving blooms / seasonal scarcity is the natural next ecological hypothesis.
  3. **Live Studio Interactive V4 Viewport:** V4 currently executes end-to-end on Reference CPU, Apple Metal, and RTX 4090 CUDA with Checkpoint v5 and offline 4K60 FrankenManim rendering, while `flife-studio`'s live interactive window still binds `v1`/`v2`.

---

## 6. Reproducing Every Command

```bash
# Run any calibrated V4 preset on Apple Metal or CPU, mixing Option A / B switches
cargo run --release -p flife-cli -- v4 run presets/predation-rings-v4.toml --backend metal \
  --ticks 40000 --every 5000 --epoch-dir v4_out --render-every 5000

# Render expressed chemistry, genome chemistry, and protease diagnostic views
cargo run --release -p flife-cli -- v4 render-epoch v4_out/epoch_0040000.v4epoch --out expressed.png --size 2048 --style cellular
cargo run --release -p flife-cli -- v4 render-epoch v4_out/epoch_0040000.v4epoch --out protease.png  --size 1024 --style protease

# Initialize Checkpoint v5 for Dual RTX 4090 CUDA handoff & verify Gate G4 parity
cargo run --release -p flife-cli -- v4 init-ckpt presets/genesis-v4.toml --out genesis_t0.ckpt --seed 40902
cargo run --release -p flife-cli -- v4 parity cpu_end.ckpt metal_end.ckpt
```
