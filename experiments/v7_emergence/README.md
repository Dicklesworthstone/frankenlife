# FieldEcologyV7 (`field-ecology-v7`) — Excitable Neural Particle-Tissue Report

> **Four-Claims Discipline (`AGENTS.md`, plan §15, §21):** This report keeps **Rules**, **Implementation**, **Visual**, and **Ecological** claims strictly separate, reports every neutral or nuanced result alongside every positive effect, and separates hardware throughput from scientific claims. Every figure below is **Observed** in logged runs on named hardware (Reference CPU in F64 and Apple M5 Ultra Metal 3.0), with zero target numbers substituted for measurements. No affiliation is implied with Fraser Price's Neural-Kimchi-4B and no numerical parity is claimed.

---

## 1. Motivation & Design: Excitable Neural Particle-Tissue at 130k–400k Scale

Inspection of Version 6 (`field-ecology-v6`) revealed why dense 50k viscoelastic carpets still differed structurally from vast living ecosystems:
1. **Population ceiling vs. spacious scale:** Running 39k–50k cells on `640²` left modest scale for continent-size colonies, multi-zone trophic food webs, and free-floating multi-species reefs.
2. **Short-range symmetric cohesion without asymmetric motility or bioelectric waves:** Symmetric adhesion + uniform background rain drives evolution toward static polka-dot droplets or uniform carpets rather than motile chaser/runner tissue fronts and propagating bioelectric organs.
3. **Need for direct Darwinian fitness proof:** Static morphology metrics alone cannot prove that late-generation brains genuinely outperform ancestral genomes in open competition.

**`field-ecology-v7`** addresses all three under plan §5.4's explicit multicellular contact variant (lifting pure-field `INV-08` for short-range particle-life mechanics `r_int = 3.8 wu`) while preserving strict `INV-01`–`INV-07`, `INV-09`–`INV-15` conservation and 100% genuine emergence (zero scripted body plans, zero aesthetic fitness functions, zero shared neural weights, zero hidden culling):

- **Independent Excitable Neural Controllers (`INV-13`):** Every live organism owns an independent `28 → 12 → 12` F16 MLP (`504` F16 weights + `16` heritable `4×4` Particle-Life couplings `K_i` + `4` unit-normalized genetic identity coordinates `g_i` = `524` heritable parameters per cell) plus a live 4D excitable bioelectric state `s_i`.
- **Scale-Free Asymmetric Particle-Life + Bioelectric Gap-Junction Coupling:** Short-range contact forces pair hard steric repulsion (`k_rep = 560`) with heritable non-reciprocal asymmetric interactions (`K_i · s_j`), kin cohesion bias (`5.5`), polarity alignment (`6.5`), and gap-junction bioelectric blending (`0.55 · s_drive + 0.45 · s_nb`) producing coherent multi-cell organs and traveling bioelectric waves instead of pixel-level flicker.
- **6-Plane Conserved Energy & Morphogen Field (`256²` on `860 × 860`):** Ambient energy `E_amb`, corpse-recycled organic detritus `E_org` (`2.6×` uptake multiplier), 4D diffusing chemical morphogens `C_0..C_3`, and 3-octave macro-field sensing (`1.5, 6.0, 18.0` grid cells) fed alongside local `C_0..C_3` directly into each organism's 28-input brain.
- **Unconditional Donor/Victim Push Conservation (`INV-03`, `INV-05`):** Vascular ATP sharing (`share_conductance = 10.0`, `max_share_fraction = 0.45`) and Kill-the-Winner MHC contact predation (`bite_rate = 11.5`, `shield = 0.76`) execute via an unconditional two-pass donor/victim push (`v7_phase3b_push`) over the exact same neighbor scan list, guaranteeing exact `INV-03`/`INV-05` conservation even when a spatial hash bin exceeds `V7_MAX_SCAN = 80` cells.
- **Multi-Scale GPU-Native Renderer (`INV-09` pure):** `V7RenderStyle::Auto` renders crisp darkfield bioluminescence at `1×–3.5×` and transitions smoothly into exact perpendicular-bisector stained-glass `OrganicVoronoi` cellular microscopy at `≥ 3.7×` (zero mitotic cleavage bowties, zero ball-and-stick lines), plus Gate G5 raw `RawEnergy` and `RawScent` diagnostic views and `Bioelectric`, `Genome`, `Trophic`, and `Velocity` color modes.

All three locked V7 presets live under `presets/`:
- [`presets/baffles-ecosystem-v7.toml`](../../presets/baffles-ecosystem-v7.toml) (`860²`, `256²` field, curved impermeable Neumann stone baffles + 8 shifting chemically-typed oases + gentle gravity `0.24`, `180k` founders, `cap = 520k`, `seed = 77003`)
- [`presets/neural-kimchi-v7.toml`](../../presets/neural-kimchi-v7.toml) (`860²`, `256²` field, open periodic darkfield ocean + 8 shifting chemically-typed oases, `180k` founders, `cap = 520k`, `seed = 77001`)
- [`presets/sunlight-garden-v7.toml`](../../presets/sunlight-garden-v7.toml) (`860²`, `256²` field, benthic column + top-down Beer-Lambert canopy shading + 3-band depth chemistry + gravity `0.12`, `180k` founders, `cap = 520k`, `seed = 77002`)

---

## 2. Claims 1 & 2 — Rules & Implementation (`INV-01`–`INV-15` & Gate G4 Parity)

**Observed:**
- Every FrankenLife crate compiles under `#![forbid(unsafe_code)]`, with zero `unwrap`/`expect`/`panic` in production library code and zero warnings under `cargo clippy --workspace --lib --bins -- -D warnings`.
- **Rules & Known-Answer Unit Suite (`cargo test --release -p flife-engine --test v7_world` — `4/4 PASS` in `0.08 s`):**
  - `v7_asymmetric_particle_life_drives_non_reciprocal_chaser_runner_motion`: proves non-reciprocal chaser/runner dynamics from heritable `K_i`.
  - `v7_inv05_simultaneous_sharing_and_directional_predation_conserves_energy`: verifies strict `INV-05` single-spend and `INV-03` ledger closure under simultaneous sharing and predation.
  - `v7_inv03_conserves_energy_when_bin_exceeds_max_scan_singularity`: stacks `120` cells into a single spatial hash bin (`> V7_MAX_SCAN = 80`) and proves zero energy creation/leakage under unconditional donor/victim push.
  - `v7_inv03_conservation_and_ckpt_v9_roundtrip_across_layouts`: verifies `INV-03` conservation and bit-exact Checkpoint v9 (`FLV7FILE`) save/load across `open`, `benthic`, `chambers`, and `baffles`.
- **Gate G4 Cross-Backend Parity (`cargo test --release -p flife-backend-metal --test v7_metal v7_gate_g4` — `PASS` in `1.04 s`):**
  - Reference CPU (F64) vs. Apple M5 Ultra Metal 3.0 (F32) matches across all four layouts (`open`, `benthic`, `chambers`, `baffles`) with exact population/birth accounting and tight energy parity.
- **CLI End-to-End Integration (`cargo test --release -p flife-cli --test v7_cli`):** verifies `init-ckpt`, `run`, `score`, `tournament`, `render-epoch`, `batch-render`, and `INV-14` refusal of founding `--ab` overrides when resuming a sealed Checkpoint v9.

---

## 3. Claim 4 — Ecological & Causal Campaign (`120,000` Ticks, `0` Refused Births)

### 3.1 Three 120,000-Tick Flagship Evolutions (`Apple M5 Ultra Metal 3.0`)

| Flagship World | Preset & Seed | Final Pop @ 120k | Total Births (`refused`) | Mean / Max Gen | Scorecard (`M / A / B / E`) | Verdict | Macro-Bodies (`≥300`) & Lumens | Predation / Sharing |
|---|---|---:|---:|---:|---|---|---:|---:|
| **Organic Flow Baffles** | `baffles-ecosystem-v7` (`77003`) | **`185,832`** | `20,586,380` (`0`) | **`221.9 / 293`** | **`71.1`** (`90.1 / 64.9 / 49.6 / 71.4`) | **`PASS_FRASER_LIFELIKE`** | `33` (`max 20,940`) · `183` lumens | `42.3%` / `45.7%` |
| **Sunlight Garden** | `sunlight-garden-v7` (`77002`) | **`133,275`** | `9,597,584` (`0`) | **`210.4 / 283`** | `61.7` (`43.7 / 72.4 / 61.1 / 82.3`) | `DEVELOPING_TISSUE` | `16` (`max 3,001`) · **`807` lumens** | **`68.7%`** / `26.3%` |
| **Neural Kimchi Ocean** | `neural-kimchi-v7` (`77001`) | **`226,040`** | `19,356,780` (`0`) | **`186.1 / 218`** | `61.4` (`74.0 / 61.4 / 60.9 / 35.3`) | `DEVELOPING_TISSUE` | `31` (`max 132,775`) · `220` lumens | `0.1%` / **`87.8%`** |

*(At tick `40,000`, `neural-kimchi-v7` holds `273,754` live cells across `5` coexisting lineages [`H = 1.24`], `73.6` mean / `100` max generations, `10.3%` predation, `37.4%` sharing, `48.7%` black ocean, and `97.2%` tournament dominance over `t=0` before coalescing to a single hyper-sharing clade by `t=60,000`.)*

### 3.2 Longitudinal Head-to-Head Darwinian Tournaments (`flife v7 tournament`)

Each tournament samples `8,000` organisms uniformly from an early checkpoint and `8,000` from a late checkpoint, interleaves them into a neutral fresh arena with identical starting energy, and competes them for `6,000` ticks (`0` refused births in every tournament):

| Flagship World | `t=0` vs `40k` | `t=0` vs `80k` | `t=0` vs `120k` | **`40k` vs `120k` (Mid → Late Climb)** |
|---|---:|---:|---:|---:|
| **`v7-baffles`** | **`99.0%`** (`261,802 vs 3,654`) `DOMINANCE` | **`97.5%`** (`223,835 vs 6,426`) `DOMINANCE` | **`95.4%`** (`225,789 vs 11,207`) `DOMINANCE` | **`97.8%`** (`197,908 vs 3,768`) **`DARWINIAN_DOMINANCE`** |
| **`v7-sunlight-garden`** | **`91.9%`** (`118,058 vs 12,189`) `DOMINANCE` | **`95.2%`** (`134,844 vs 6,950`) `DOMINANCE` | **`97.4%`** (`140,328 vs 4,040`) `DOMINANCE` | **`98.4%`** (`132,155 vs 2,358`) **`DARWINIAN_DOMINANCE`** |
| **`v7-neural-kimchi`** | **`97.2%`** (`228,254 vs 7,771`) `DOMINANCE` | **`99.8%`** (`251,813 vs 650`) `DOMINANCE` | **`89.4%`** (`223,673 vs 27,268`) `DOMINANCE` | `47.5%` (`95,677 vs 148,423`) `NEUTRAL_OR_DRIFT` *(honest: 40k holds 5 clades vs 1 clade at 120k)* |

### 3.3 Paired 120,000-Tick Causal Controls (`presets/neural-kimchi-v7.toml`, `seed = 77001`, `0` Refused Births)

All three conditions start from the identical `seed = 77001` founding layout and evolve `120,000` ticks (`~179–186` mean generations):

| Condition | Model ID | Pop @ 120k | `body_com_speed` | `clonal_state_std` | `body_gene_coherence` | Vascular Sharing | Bioelectric `B` | Unharvested Field `E` | Total Score & Verdict | Tournament Result (`0` refused) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Full V7 Evolution** | `field-ecology-v7` | `226,040` | **`0.644 wu/s`** (`2.48×` fixed) | **`0.244`** (`2.76×` fixed) | **`0.920`** (`3.55×` fresh) | **`87.8%`** (`12.3×` fixed) | **`60.9`** (`3.66×` fresh) | **`32,209`** | **`61.4`** (`DEVELOPING_TISSUE`) | **`89.4%–99.8%`** vs `t=0` (`DOMINANCE`) |
| **Frozen Brains Control** | `field-ecology-v7-fixed-controller` | `265,679` | `0.260 wu/s` | `0.088` | `0.937` | `7.1%` (`-12.3×`) | `32.2` | `64,337` (`2.0×`) | `45.6` (`-15.8` pts) | Self `t0→120k`: `99.1%` (`g_i`/`K_i` tuning); **vs Full V7: LOSES `1.0%` vs `99.0%` (`2,534 vs 305,633`, `DARWINIAN_DOMINANCE` for Full V7!)** |
| **Zero Heredity Control** | `field-ecology-v7-fresh-offspring` | `181,625` | `0.361 wu/s` | `0.168` | **`0.260`** (TV static) | `27.8%` | **`16.6`** | **`1,094,061`** (`34×` wasted) | `58.6` (**`CONFETTI_FOAM`**) | Self `t0→120k`: **`46.2%` (`NEUTRAL_OR_DRIFT`)** — proves zero evolution without heredity; vs single-clade 120k V7 in 4-niche arena: `48.2%` *(honest nuance: diverse `g_i` pool starts evolving inside the `field-ecology-v7` arena)* |

**Key Ecological Takeaway:** Freezing only the `504` neural weights (`fixed-controller`) while leaving `g_i` chemical niche and `K_i` particle-life couplings completely free to evolve still yields a `99.1%` win over naive `t=0` founders — yet **Full Evolved V7 crushes `fixed-controller` `99.0%` to `1.0%` biomass (`305,633` vs `2,534`) head-to-head**, proving that open-ended neural weight evolution (not merely chemical or physical parameter drift) drives vascular ATP transport (`12.3×`), bioelectric organ waves (`2.76×`), cohesive body locomotion (`2.48×`), and overwhelming competitive fitness.

---

## 4. Hardware Throughput (Separate from Scientific Claims)

Measured on **Apple M5 Ultra** (36 CPU cores, 256 GB unified RAM, Apple Metal 3.0, macOS 27.0.1), 100% GPU-resident simulation + GPU-native renderer:

| Workload | Measured Throughput | Wall Horizon | Notes |
|---|---:|---:|---|
| `v7-sunlight-garden` (`133k–147k` live brains, `256²` 6-plane field) | **`367.2 tps`** | `120,000` ticks in `326.8 s` (`5.4 min`) | `9.6M` births, `0` refused |
| `v7-baffles` (`186k–303k` live brains, curved stone baffles) | **`142.7 tps`** | `120,000` ticks in `840.9 s` (`14.0 min`) | `20.6M` births, `0` refused |
| `v7-neural-kimchi` (`226k–287k` live brains, open darkfield ocean) | **`129.5 tps`** | `120,000` ticks in `926.7 s` (`15.4 min`) | `19.4M` births, `0` refused |
| `v7` `400,000`-organism Metal stress scale (Round 12 benchmark) | **`154.3 tps`** | — | `400k` independent `504`-param F16 brains (`~403 MB` weights) |
| GPU-native `4K60` (`2160²`, `1,500` frames) batch-render | **`~1.5 min / film`** | `25.0 s @ 60 fps` | Zero PNG disk bloat via direct rawvideo pipe |

---

## 5. Claim 3 — Visual & Behavioral Review (and Honest Residuals)

Direct visual inspection of `1×`, `3.0×–3.5×`, `10×`, and `22×–36×` stills plus 60fps 4-act preview contact sheets and 4-frame microscopy motion strips confirmed:
- **`v7-baffles` (`t = 120,000`):** Multicolor colonies draped over curved Neumann stone arches — electric-cyan colony nestled in the upper-left stone bowl, emerald coral spires, burning tangerine/crimson organisms stalked by cobalt-blue hunters under the lower-left arch, golden crescent colonies, Turing-like magenta labyrinthine ridges at `3.5×`, and crisp stained-glass organic Voronoi rosettes at `22×–36×`.
- **`v7-neural-kimchi` (`t = 40,000`):** Molten amber-gold, crimson, and royal-magenta living continents colliding across `48.7%` pitch-black ocean, glowing chartreuse invader frontiers, magma-colored Voronoi cellular tissue at `26×`, and **concentric rippling bioelectric target waves** propagating across living tissues at `3.0×`.
- **`v7-sunlight-garden` (`t = 120,000`):** Spontaneous 3-zone vertical biome stratification (electric-cyan/jade/violet canopy reefs, chartreuse-gold twilight swimmers, ruby-crimson benthic detritus recyclers) and actively swimming, ring-forming stained-glass Voronoi organisms in `24×–36×` motion strips.

### Honest Residuals (What Is Not Done Yet)
1. **Single-seed paired causal campaign so far:** The three 120k flagships and paired `fresh-offspring`/`fixed-controller` controls demonstrate huge effect sizes (`99.0%` neural dominance over frozen brains, `97.8%–98.4%` mid-to-late climb), while a preregistered multi-seed (`8+` held-out seeds) Gate G9 ensemble remains follow-on work.
2. **Coalescence vs. sustained multi-clade diversity in open oceans:** In uniform open periodic `neural-kimchi-v7`, founder lineages coalesce from `5` clades at `t=40k` to `1` hyper-sharing clade by `t=60k–120k` (explaining the honest `47.5%` `40k→120k` and `48.2%` generalist-control results), whereas spatial barriers (`v7-baffles`, `H=0.99`) and vertical gradients (`v7-sunlight-garden`, `8` lineages, `H=1.95`) sustain multi-clade speciation past `220` generations.
3. **Explicit lifting of pure-field `INV-08`:** V7 activates plan §5.4's short-range particle-life contact model (`r_int = 3.8 wu`) alongside the conserved 6-plane field, preserving `INV-01`–`INV-07` and `INV-09`–`INV-15` strictly.
4. **Apple Silicon Metal 3.0 primary GPU backend:** V7 passes Gate G4 parity across Reference CPU (F64) and Apple Metal 3.0 across all four layouts; NVIDIA CUDA kernels remain follow-on work.
