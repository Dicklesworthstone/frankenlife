# FieldEcologyV2 Multi-Trophic Living Ecosystem & Causal Ablations (`flife-f04`)

> **Status:** **Observed (`8f798cb` + `living-ecosystem-v2` ablation suite, 2026-11-29)** — full 24-run causal ablation campaign (`6` conditions × `4` seeds: Discovery `[42, 43]` + unseen Held-Out `[101, 102]`, unmodified `320×320×34`, `2,048` ticks = `64.0 s` simulated time), extended `4,096`-tick (`128.0 s`) checkpointed live trajectory (`seed = 42`), `1440×1440` paired raw + aesthetic Gate G5 renders, and automated CPU / FrankenTorch / Apple M5 Ultra Metal bit-exact parity tests. All 24 runs are retained and reported under the Four Claims (`AGENTS.md`). No large media or checkpoint artifacts are committed to git.

---

## Executive Summary (Four-Claims Verdict)

| Claim | Status | Observed Evidence (`2026-11-29`) |
|---|---|---|
| **1. Rules (`INV-01`–`INV-15`)** | **PASS (Observed)** | `24 / 24` ablation runs (`49,152` committed ticks) plus the `4,096`-tick extended live run (`seed = 42`) reached their target horizons with **`0` faults, `0` extinctions, `0` pauses, `0` refused births (`INV-12`), max `|INV-03| = 8.16e-9`** (`treatment` max `2.67e-9`, `3,700×` inside `1e-5` tolerance). Strictly **`inv08_pure_field = true`** (zero direct pairwise forces; every interaction is mediated solely through the 34-plane field and Murray vascular conductances). |
| **2. Implementation (`G1`, `G4`)** | **PASS (Observed)** | Conserved Stage-1 toxicity lysis (`v2.metabolism.lysis.toxicity_lysis_fraction`, `toxicity_lysis_direction`) and free-space 2D steering + Carrier-1 trail gradient steering (`v2.motor.free_steering_fraction`, `free_chemotaxis_floor`, `trail_gradient_gain`) maintain exact `0-ULP` backward compatibility on all existing `field-ecology-v1*` and `v2` presets (conditional schema emission; `v1_canonical_toml_and_config_hash_unchanged` passes). `crates/flife-cli/tests/v2_presets.rs::living_ecosystem_v2_preset_validates_round_trips_and_matches_backends` verifies `112/40/48/34` Metal-F16-aligned ABI, checkpoint v3 round-trip, `--disable dual-carrier-trails`, `INV-09`/`C.7` render invariance, `w=1` vs `w=4` (`INV-11`), and **bit-exact `cpu == torch == metal` digests with `0` Metal alignment deferrals**; `crates/flife-backend-metal/tests/motion.rs` verifies `SO(2)` equivariance and bit-exact Metal softfloat64 parity for all three motor terms. |
| **3. Visual (`Gate G5`)** | **OBSERVED (Inspection 2026-11-29)** | Seven `1440×1440` renders generated from checkpoints at ticks `2,048` and `4,096` (`seed = 42`) inspected across `founder-lineage-energy-v1` + glow, `affinity-projection-v1` + composition field, `cell-state-v1` + `trail-carrier`, `affinity-projection-v1` + `vascular-conductance`, and paired unmodified linear-grey `raw` frames (`t2048_raw`, `t4096_raw`). Every macroscopic morphology (curved predatory arcs enclosing dark cleared cavities, braided contested lineage fronts, bright high-energy leading rims, cross-corridor migration, fiery Carrier-1 pheromone wakes, and branching Murray vascular channels) is directly verified in the paired raw particle/field state with zero overlay illusion. |
| **4. Ecological (`Gate G9` Causal Ablations)** | **MAJOR POSITIVE WITH HONEST RESIDUALS** | **1. Neural agency causally beats `chemistry-only` (`4/4` seeds = `2/2` discovery + `2/2` held-out):** `treatment` achieves **`1.83×` standing live biomass** (`26,535` vs `14,535`, `4/4`), **`+37.0%` births** (`471k` vs `344k`, `4/4`), **`3.88×` mean speed** (`0.466` vs `0.120`, `4/4`), **`254.5k E` vs `0 E` active emission** (`4/4`), and **`+17.1%` lytic recycling** (`738k` vs `630k`, `4/4`) — reversing the passive-chemistry biomass advantage seen in earlier `V2-17` bundles. **2. Conserved lytic toxicity predation drives top-down trophic control (`treatment` vs `no-lytic-predation`, `4/4` seeds):** **`15.4×` nutrient recycling** (`738.0k` vs `48.0k`), **`76.8×` chemistry-stage kills** (`47,572` vs `619`), **`+66.8%` spatial clustering** (`Morisita 5.62` vs `3.37`), **`+35.5%` faster motility** (`0.466` vs `0.344`), and **`+23.2%` faster generational evolution** (`mean_gen 20.80` vs `16.89`), regulating the `73.5k` overcrowded lawn down to a dynamic `26.5k` multi-trophic ecosystem. **3. Heritable evolution (`treatment` vs `fresh-offspring`, `4/4` seeds):** **`16.6×` live** (`26,535` vs `1,595`), **`8.1×` births**, **`4.2×` generations**, **`3.1×` speed**, **`4` vs `1` topologies**. **4. Honest residual (`treatment` vs `no-free-swim`):** Free-space steering (`free_steering_fraction`, `free_chemotaxis_floor`, `trail_gradient_gain`) shows modest positive direction on `mean_gen` (`3/4`, `+0.78`) and `lineage_entropy` (`3/4`, `+0.095`), but is **not** a `4/4` biomass (`2/4`, `+823`) or scalar-speed (`1/4`, `-0.034`) driver over `2,048` ticks in this oasis-rich regime. |

---

## 1. Mechanism Design & Preset Provenance

[`presets/living-ecosystem-v2.toml`](../../presets/living-ecosystem-v2.toml) (`config_hash: 413e547a1b0eb69abcb382d873abcba86b140a4e484f5687e63bb1ed51d54748`, `inv08_pure_field = true`, `112/40/48/34` Metal-F16-aligned ABI, `320×320×34` on an `80×80` torus, `32,768` founders, `131,072` cap, `20` oases, `13` active model V2 features + `v2-visual-mappings`) combines two new pure-field mechanisms introduced in `flife-f04` (`commit:8f798cb`):

1. **Conserved Lytic Toxicity Predation (`v2.metabolism.lysis.toxicity_lysis_fraction = 0.80`, `toxicity_lysis_direction = "negated-affinity"`, `toxicity_sensitivity = 1.65`):**
   - When an organism pays toxicity damage `paid = min(requested, E + G)` in Stage 1 (`INV-01`–`INV-05`), `lysed = min(λ · paid, paid)` (with `λ ∈ [0.0, 0.90]` strictly preserving thermodynamic dissipation) is deposited at the organism's post-motion position in Phase 8 along `-a_victim` (matching the attacker's emitted chemical signature), while `paid - lysed` is recorded to `Flow::Toxicity`.
   - Combined with obligate orthogonal `symplectic-waste` (`0.38` along `J a`), this closes an energetically viable multi-trophic loop (autotrophs → lytic chemical predators → orthogonal scavengers) strictly through the shared field (`INV-08`).
2. **Free-Space 2D Neural Steering & Carrier-1 Trail Gradient Steering (`v2.motor.free_steering_fraction = 0.50`, `free_chemotaxis_floor = 0.35`, `trail_gradient_gain = 2.0`):**
   - Raises the chemotactic motor gate to `max(uptake_ratio, floor · energy_gate)`, adds an energy-gated perpendicular rudder (`free_steering_fraction · a_max · tanh(motor.chiral_contour) · (-h_y, h_x)`), and adds an `SO(2)`-covariant Carrier-1 pheromone gradient force (`trail_gradient_gain · motor.chemical_gradient · energy_gate · ∇q_1`). All three default to `0.0` (exact 0-ULP identity for existing presets) and pay full kinetic motion costs.

---

## 2. Rules & Provenance (`24 / 24` Ablation Runs + Extended `4,096`-Tick Run)

- **Host:** Apple M5 Ultra (`36` logical cores, `256 GiB` unified memory, Metal `Apple M5 Ultra`, macOS `27.0.1`).
- **Experiment spec:** [`experiments/v2-ecosystem/spec.toml`](spec.toml) (`experiment_id: 1007abb6d4b38612d04ae37fbf6d6e82c93f682faf7f138955797a8a69278e60`).
- **Command:** `flife experiment experiments/v2-ecosystem/spec.toml --out /Volumes/SANDISK_SSD/build/v2-ecosystem-ablation-out --controllers metal --cpu-workers 6 --parallel 6`
- **Every run kept:** `24 / 24` reached tick `2,048`; `0` extinct, `0` paused, `0` failed, `0` refused births (`INV-12`), max `|INV-03| = 8.16e-9`.

### 2.1 Condition Means (`n = 4`: Discovery `[42, 43]` + Held-Out `[101, 102]`, Tick `2,048`)

| Condition (`n = 4`) | Mean `Live` | Mean `Births` | Mean `Gen` | `Lineages` | `Lin Ent` | `Topos` | `Mean Speed` | `Emit Paid` | `Recycled E` | `Chem Kills` | `Field Gini` | `Morisita` | Max `|INV-03|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`treatment`** | **`26,535`** | `471,097` | `20.80` | `20.8` | `2.38` | `4.0` | **`0.466`** | `254,539` | **`737,992`** | **`47,572`** | `0.601` | **`5.62`** | `2.67e-09` |
| `no-lytic-predation` | `73,491` | `764,420` | `16.89` | `53.5` | `2.78` | `4.0` | `0.344` | `574,002` | `48,013` | `619` | `0.878` | `3.37` | `1.87e-09` |
| `no-free-swim` | `25,713` | `478,341` | `20.02` | `20.5` | `2.28` | `4.0` | `0.500` | `263,095` | `755,308` | `49,390` | `0.607` | `5.88` | `2.03e-09` |
| `chemistry-only` | `14,535` | `343,784` | `30.40` | `31.3` | `2.89` | `4.0` | `0.120` | `0` | `630,395` | `31,900` | `0.589` | `5.60` | `4.52e-09` |
| `fresh-offspring` | `1,595` | `57,942` | `4.98` | `145.0` | `4.38` | `1.0` | `0.150` | `21,184` | `99,942` | `6,863` | `0.516` | `5.42` | `8.16e-09` |
| `v1-compat` | `60,879` | `442,632` | `15.04` | `97.5` | `3.48` | `5.0` | `0.138` | `1,931,602` | `0` | `53,274` | `0.828` | `3.24` | `3.85e-10` |

### 2.2 Paired Seed Effects (`treatment` vs Each Ablation across Discovery `[42, 43]` + Held-Out `[101, 102]`)

| Comparison | `final_live` | `births` | `mean_gen` | `mean_speed` | `emission_paid` | `recycled_E` | `Morisita` |
|---|---|---|---|---|---|---|---|
| **`treatment` vs `chemistry-only`** | **`+12,000` (`1.83×`, `4/4`: `2/2` D, `2/2` H)** | **`+127,313` (`+37%`, `4/4`)** | `-9.61` (`0/4`) | **`+0.346` (`3.88×`, `4/4`)** | **`+254,539` (`4/4`)** | **`+107,598` (`4/4`)** | `+0.013` (`3/4`) |
| **`treatment` vs `no-lytic-predation`** | `-46,956` (`0/4`, top-down regulation) | `-293,324` (`0/4`) | **`+3.91` (`+23%`, `4/4`)** | **`+0.122` (`+36%`, `4/4`)** | `-319,463` (`0/4`) | **`+689,980` (`15.4×`, `4/4`)** | **`+2.25` (`+67%`, `4/4`)** |
| **`treatment` vs `fresh-offspring`** | **`+24,941` (`16.6×`, `4/4`)** | **`+413,155` (`8.1×`, `4/4`)** | **`+15.82` (`4.2×`, `4/4`)** | **`+0.316` (`3.1×`, `4/4`)** | **`+233,355` (`12.0×`, `4/4`)** | **`+638,051` (`7.4×`, `4/4`)** | `+0.20` (`2/4`, `2/2` H) |
| **`treatment` vs `v1-compat`** | `-34,344` (`0/4`, regulated vs blob) | **`+28,465` (`4/4`)** | **`+5.75` (`+38%`, `4/4`)** | **`+0.328` (`3.38×`, `4/4`)** | `-1,677,062` (`0/4`, `7.6×` less waste) | **`+737,992` (`4/4`)** | **`+2.38` (`+74%`, `4/4`)** |
| **`treatment` vs `no-free-swim`** *(honest residual)* | `+823` (`2/4`: `1/2` D, `1/2` H) | `-7,245` (`2/4`) | `+0.78` (`3/4`: `2/2` D, `1/2` H) | `-0.034` (`1/4`) | `-8,555` (`1/4`) | `-17,315` (`2/4`) | `-0.26` (`1/4`) |

### 2.3 Complete 24-Run Ledger (All Discovery & Held-Out Seeds Retained)

| Condition | Split | Seed | Status | `Live` | `Births` | `Mean Gen` | `Lineages` | `Topos` | `Mean Speed` | `Emit Paid` | `Recycled E` | `|INV-03|` | Refused | Digest (12 hex) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `treatment` | discovery | `42` | reached | `25,016` | `423,639` | `22.2` | `20` | `4` | `0.379` | `232,182` | `636,972` | `2.67e-09` | `0` | `9157301630ca` |
| `treatment` | discovery | `43` | reached | `23,409` | `494,814` | `21.1` | `21` | `4` | `0.461` | `260,864` | `783,524` | `8.46e-10` | `0` | `88738fa92eb9` |
| `treatment` | held-out | `101` | reached | `25,077` | `483,823` | `20.7` | `19` | `4` | `0.555` | `263,007` | `770,007` | `1.02e-10` | `0` | `a6cc42d5dab8` |
| `treatment` | held-out | `102` | reached | `32,638` | `482,110` | `19.2` | `23` | `4` | `0.468` | `262,105` | `761,467` | `2.33e-09` | `0` | `0890d860e1f4` |
| `no-lytic-predation` | discovery | `42` | reached | `67,389` | `672,146` | `17.4` | `54` | `4` | `0.321` | `485,337` | `41,263` | `1.87e-09` | `0` | `89ede759cc0a` |
| `no-lytic-predation` | discovery | `43` | reached | `82,279` | `775,842` | `17.7` | `66` | `4` | `0.306` | `568,204` | `48,007` | `4.78e-10` | `0` | `6fa5d8b9fc50` |
| `no-lytic-predation` | held-out | `101` | reached | `64,018` | `806,024` | `16.3` | `45` | `4` | `0.347` | `636,902` | `52,336` | `9.38e-11` | `0` | `719f9f8012a5` |
| `no-lytic-predation` | held-out | `102` | reached | `80,276` | `803,669` | `16.2` | `49` | `4` | `0.402` | `605,565` | `50,446` | `5.52e-10` | `0` | `860eef45d24f` |
| `no-free-swim` | discovery | `42` | reached | `23,694` | `439,691` | `18.7` | `18` | `4` | `0.500` | `259,025` | `689,375` | `2.03e-09` | `0` | `38c0856c135c` |
| `no-free-swim` | discovery | `43` | reached | `30,201` | `489,390` | `20.9` | `21` | `4` | `0.471` | `263,896` | `758,505` | `1.39e-09` | `0` | `7422aef452dd` |
| `no-free-swim` | held-out | `101` | reached | `26,662` | `476,151` | `21.6` | `21` | `4` | `0.511` | `256,503` | `760,681` | `3.41e-10` | `0` | `135a7e4d1918` |
| `no-free-swim` | held-out | `102` | reached | `22,293` | `508,132` | `18.9` | `22` | `4` | `0.518` | `272,954` | `812,669` | `2.02e-09` | `0` | `80741da2f207` |
| `chemistry-only` | discovery | `42` | reached | `13,039` | `286,873` | `29.0` | `26` | `4` | `0.122` | `0` | `517,420` | `4.52e-09` | `0` | `e4550c67e8e1` |
| `chemistry-only` | discovery | `43` | reached | `13,787` | `365,833` | `29.3` | `35` | `4` | `0.086` | `0` | `662,230` | `5.35e-10` | `0` | `7b28d5543738` |
| `chemistry-only` | held-out | `101` | reached | `12,579` | `350,102` | `31.2` | `32` | `4` | `0.164` | `0` | `664,734` | `1.32e-09` | `0` | `5dfba9d79b4d` |
| `chemistry-only` | held-out | `102` | reached | `18,735` | `372,327` | `32.1` | `32` | `4` | `0.109` | `0` | `677,194` | `1.51e-09` | `0` | `bb0e9b34445a` |
| `fresh-offspring` | discovery | `42` | reached | `766` | `37,669` | `4.5` | `98` | `1` | `0.150` | `13,133` | `81,124` | `8.16e-09` | `0` | `f7b516388afd` |
| `fresh-offspring` | discovery | `43` | reached | `1,116` | `62,704` | `4.7` | `142` | `1` | `0.153` | `23,332` | `105,078` | `1.35e-09` | `0` | `0a084415d565` |
| `fresh-offspring` | held-out | `101` | reached | `1,942` | `67,430` | `5.4` | `155` | `1` | `0.152` | `24,971` | `108,334` | `1.54e-09` | `0` | `0e6a968c611b` |
| `fresh-offspring` | held-out | `102` | reached | `2,554` | `63,965` | `5.3` | `185` | `1` | `0.145` | `23,301` | `105,231` | `4.67e-09` | `0` | `541b7d9308d9` |
| `v1-compat` | discovery | `42` | reached | `50,941` | `390,526` | `15.6` | `85` | `5` | `0.133` | `1,658,004` | `0` | `4.72e-11` | `0` | `099a01fc95ea` |
| `v1-compat` | discovery | `43` | reached | `59,588` | `431,349` | `15.1` | `95` | `5` | `0.136` | `1,974,676` | `0` | `3.85e-10` | `0` | `222eb4851cfb` |
| `v1-compat` | held-out | `101` | reached | `64,932` | `477,897` | `13.9` | `104` | `5` | `0.152` | `2,082,321` | `0` | `3.52e-11` | `0` | `05dd549a6685` |
| `v1-compat` | held-out | `102` | reached | `68,054` | `470,755` | `15.6` | `106` | `5` | `0.132` | `2,011,406` | `0` | `1.70e-10` | `0` | `32e1abaed70e` |

---

## 3. Extended `4,096`-Tick Trajectory & Visual Review (`Gate G5`, `seed = 42`)

- **Extended run (`seed = 42`, `4,096` ticks = `128.0 s` simulated time):** Reached tick `4,096` with `0` faults, `0` refused births, `|INV-03| = 1.89e-09`, **`953,546` births**, **mean generation `44.1`**, sustained **`14,558–25,016` live** organisms across boom-bust trophic cycles, **`9–20` coexisting lineages**, **`3.1×` evolved speed** (`0.171 → 0.534`, top `3.04`), all `4` topologies coexisting (`0: 1664, 1: 1044, 2: 9840, 3: 2010`), and `83.04M` Metal batched evaluations (`99.994%` GPU, `4.94 s` total GPU compute time).
- **Paired `1440×1440` Gate G5 renders (checkpoints at ticks `2,048` and `4,096`):**
  - `founder-lineage-energy-v1` + glow (`t2048_lin_glow`) paired with unmodified linear-grey `raw` (`t2048_raw`, `t4096_raw`): confirms giant curved multi-lineage arcs enclosing dark cleared cavities, braided contested fronts with bright high-energy leading rims, and dynamic cross-corridor migration across oases are physically present in the raw state.
  - `cell-state-v1` + `trail-carrier` (`t4096_cell_trail`): shows crisp amber Carrier-1 pheromone highways and plumes behind migrating epigenetic cohorts.
  - `affinity-projection-v1` + `vascular-conductance` (`t4096_aff_vasc`): shows branching Murray vascular channels and dark watershed clefts sculpted directly into field diffusivity.

---

## 4. Honest Limits & Next Steps

1. **Free-space steering residual:** Over `2,048` ticks in `living-ecosystem-v2`'s 20-oasis world, `no-free-swim` produces comparable standing biomass (`25,713` vs `26,535`) and slightly higher scalar speed (`0.500` vs `0.466`), because abundant lytic recycling (`~740k E`) already supports active `so2-motor` propulsion while perpendicular rudder turning trades straight-line sprint speed for curved trajectories. A sparse-oasis dark-void navigation assay is needed to isolate whether `free_steering_fraction` / `trail_gradient_gain` confers a `4/4` fitness advantage under long inter-oasis crossings.
2. **Long-horizon evolutionary stability:** The 24-run ablation horizon is `2,048` ticks (`64 s` simulated) and the extended check is `4,096` ticks (`128 s`) on one seed; multi-seed `8,192+`-tick endurance remains future laboratory work.
3. **Human visual sign-off:** Visual inspection here was performed by the agent against the paired raw/aesthetic frames; final Gate G5 human aesthetic review against the external reference screenshots rests with the project owner.
