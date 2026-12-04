# FL-045: Full-Evaluation 400k Screenshot-Scale Operating Profile (`presets/screenshot-world.toml`)

> **Status:** **Observed (`5ee847f` baseline 2026-11-27; updated with GPU-resident fused Phase-3 sensing + Phase-4 controller chaining and 8,192-tick ecological carrying-capacity proof on `flife-ksj`, Wave-26 non-GPU wall elimination + GPU chemistry dots on `flife-y6x`, 2026-11-30, and Waves 27–28 L1D-striped Stage 1–5 + split fusion and single-pool overlapped 17-buffer Metal field upload on `flife-5ux`, 2026-12-04)** — complete energy/environment preset (`presets/screenshot-world.toml`), preflight memory admission, compact CPU/Metal parity tests (`crates/flife-cli/tests/screenshot_preset.rs`), real Apple M5 Ultra Metal full-evaluation 400k measurements, and 8,192-tick evolved-ecology stability check with explicit capacity-limit accounting per M4's exit decision (*"Publish full-profile measurements or a precise capacity limit"*, plan §22.1).
>
> **Four-Claims discipline:** Performance measurements on named hardware establish none of the four scientific claims (Rules, Implementation, Visual, Ecological). Ledger residual `|INV-03|`, bit-exact 0-ULP digests, genome distinctness, and multi-generation lineage/topology diversity are reported alongside distinct simulation, wall, and GPU clocks.

---

## 1. Preset Specification & Scale Derivation

`presets/screenshot-world.toml` is `presets/desktop-world.toml` scaled cleanly by `4×` area (`512² → 1024²`) with exactly 11 declared changes verified by `crates/flife-cli/tests/screenshot_preset.rs`:
- **World:** `1024.0 × 1024.0` torus, `1024 × 1024 × 33` F32 field (`Δt = 1/128 s`).
- **Population:** `400,000` founders (`640,000` ceiling, `1.6×` headroom so capacity does not silently bind inside Gate G7's `≥ 380,000` band; `capacity_policy = "pause-before-commit"`, `automatic_reseed = false`).
- **Energy Budget:** `512` moving Gaussian sources × `1,248.0` power = `638,976` energy/s (`0.609` energy/unit²/s, matching `interactive-world` E1 and `desktop-world` E2).
- **Neural Controllers (Full Evaluation `K = 1`):** `400,000` independent `F16` MLPs (`[64, 32]`, `9,988` parameters/organism — inside Gate G7's `9,000–11,000` band; `3,995,200,000` active independent parameters = `7.990 GB` canonical weights read every single tick).
- **Memory Quotas:** `16 GiB` logical genome quota, `18 GiB` allocated genome quota, `64 GiB` total admitted budget (`pause-and-stream` checkpoints admitted cleanly).

---

## 2. Observed 400k Full-Evaluation Measurement (Apple M5 Ultra Metal)

| Field | Observed Value |
|---|---|
| Host Hardware | Apple M5 Ultra (`36` logical cores, `256 GiB` unified memory, Metal `Apple M5 Ultra`, macOS `27.0.1`) |
| Commit / Binary | `5ee847f` (`release` `flife`, `sha256: a0ed3bfa2982…`) |
| Preset SHA-256 | `a19a0ae86eb2647fe3cd3fd405baf0f35d6c48f500c26fea38ff3d1fdc9c7079` (`config_hash: 56b1aa3ec825…`) |
| Host Load During Run | Shared workstation (`vm.loadavg = 110.57 / 107.32 / 156.51`) |
| Command | `flife run presets/screenshot-world.toml --ticks 64 --every 16 --metrics-every 16 --controllers metal --cpu-workers 32` |
| Live Population (ticks `0..=64`) | `400,000` constant (`distinct_genomes = 400,000`, `distinct_parameter_sets = 400,000`, `0` refused births) |
| Total Controller Evaluations | `25,600,000` batched on Metal, **`0` deferred**, `0` reference fallback ticks |
| Metal GPU Compute Time | `930.7 ms` across 64 ticks = **`14.54 ms/tick`** (`68.8 full-population sweeps/s` GPU-only; **`549.4 GB/s`** sustained unique-weight bandwidth) |
| Steady-State Tick Rate (ticks `16 → 64`) | **`6.46 ticks/s`** (`48` ticks in `7.4345 s`: `6.83`, `6.40`, `6.17 t/s` per 16-tick block; **`25.81 Gparam-evals/s`** end-to-end) |
| Distinct Clocks (`Δt = 1/128 s`) | `64` ticks = `0.500` simulated seconds in `17.06 s` stepping wall time (`17.69 s` incl. `Survey::of`; `0.050×` real-time steady) |
| Memory Footprint | Peak RSS `19.71 GiB` (`21,160,935,424` bytes), Metal resident weight shards peak `7.80 GiB` (`8,379,187,408` bytes), admitted ceiling `64 GiB` |
| Energy Conservation (`|INV-03|`) | `1.772 × 10⁻¹²` normalized residual at tick `64` |
| Committed World Digest (tick `64`) | `27bb8907c3efb08ed5ed340f54afccdd81dda2cc654535911446d04d677f492a` |

---

## 3. Observed GPU-Resident Fused Sensing + Controllers Breakthrough (`flife-ksj`, 2026-11-30)

Moving plain-V1 Phase-3 sensor pyramid construction, bilinear sampling, F32 controller-input encoding, and exact F64 `motion_response · gradients` reduction onto Apple Metal (`crates/flife-backend-metal/src/sensors_fused.{metal,rs}` chained into the same single Metal command buffer ahead of `controller_forward_half`, overlapped with read-only CPU Phases 5–6, skipping CPU `pyramid.build_on` and 166 MB `flat_inputs_f32` staging completely) more than **doubled** full-evaluation 400k throughput with **0-ULP bit-exact digest parity** and **zero deferrals**:

| Configuration (Apple M5 Ultra, `release`, shared host `loadavg 36–49`) | Steady Throughput (`t/s`) | Steady Latency (`ms/tick`) | Combined Phase 3+4 GPU (`ms/tick`) | CPU `user` / `sys` (`time -l`) | Metal Resident Peak / RSS | Deferrals | 0-ULP Digest |
|---|---|---|---|---|---|---|---|
| `screenshot-world` 400k, `64t`, `--every 4`, `w=16` (`flife-ksj`) | **`13.18` median (`13.64` peak)** | **`75.9` median (`73.3` min)** | **`23.07`** (`43.3` sweeps/s) | `79.65s` / `15.25s` (`real 12.83s`) | `8.65 GiB` / `20.4 GiB` | `0 / 25,600,000` | `27bb8907…` (exact) |
| `screenshot-world` 400k, `64t`, `--every 4`, `w=32` (`flife-ksj`) | **`11.32` median (`11.65` peak, `10.78` mean)** | **`88.3` median (`85.8` min)** | **`23.34`** | `85.93s` / `38.93s` (`real 16.44s`) | `8.65 GiB` / `20.40 GiB` | `0 / 25,600,000` | `27bb8907…` (exact) |
| `screenshot-world` 400k, `96t`, `--every 16`, `w=32` (`flife-ksj`) | `8.58` median (`10.48` peak, `8.10` mean) | `116.5` median (`95.5` min) | `24.99` | `105.37s` / `31.59s` (`real 25.03s`) | `8.68 GiB` / `20.40 GiB` | `0 / 38,400,180` | `fec952fa…` (exact) |
| `desktop-world` 100k, `128t`, `--every 64`, `w=16` (`flife-ksj`) | **`27.68` mean** (ticks `64..128`) | **`36.1`** | **`11.45`** | `real 8.51s` | `2.20 GiB` | `0 / 12,800,521` | `9584bef6…` (exact) |
| `desktop-world` 100k, `128t`, `--every 16`, `w=32` (`flife-ksj`) | `21.22` mean (`22.75` peak) | `47.1` median (`44.0` min) | `11.62` | `31.91s` / `16.65s` (`real 9.29s`) | `2.20 GiB` / `5.18 GiB` | `0 / 12,800,521` | `9584bef6…` (exact) |
| **Same-process `tick_throughput`** 400k `w=32` (`torch` vs `metal`, `8×4+8t`) | `5.362` vs **`10.851`** (**`2.024×`**) | `186.5` vs **`92.2`** | `27.58` | — | — | `0 / 16,000,000` | `digests_equal: true` |
| **Same-process `tick_throughput`** 100k `w=32` (`torch` vs `metal`, `16×4+16t`) | `16.263` vs **`24.587`** (**`1.512×`**, `CV 4.66%`) | `61.5` vs **`40.7`** | `11.57` | — | — | `0 / 8,000,000` | `digests_equal: true` |

Standalone 5-stage GPU sensor timing on `400,000` organisms × `1024² × 33` with all 32 moment planes nonzero (`crates/flife-backend-metal/tests/sensors_fused.rs`): `transpose = 0.27 ms`, `pyramid = 0.80 ms`, `prep_energy = 0.88 ms`, `moments = 8.66 ms`, `reduce_accel = 0.68 ms` (**`11.30 ms` summed GPU compute**, `0 / 400,000` deferrals, 0-ULP exact).

- **Speedup vs prior baselines (`screenshot-world` 400k):** **`2.04×`** vs FL-045 (`5ee847f`, `6.46 t/s`), **`2.01×`** vs Wave-24 median (`152.4 ms/tick` → `75.9 ms/tick` at `w=16`; `1.73×` at `w=32`), delivering **`52.65 Gparam-evals/s`** median (**`54.49 Gparam-evals/s`** peak) end-to-end.

### Wave-26 Non-GPU Wall Elimination & GPU Chemistry Dots (`flife-y6x`, 2026-11-30)

Eliminating the top host-CPU bottlenecks outside Phase 3+4 without changing a single output bit (**0-ULP bit-exact digests on all presets, zero deferrals**):
- Safe guided dynamic work-stealing pool (`crates/flife-core/src/pool.rs`, replacing static head splits and `LanePool`), cutting `sys` kernel contention by `-66%` at `w=32` and raising main-thread active time (`51.8% → 85.1%`).
- Compact `'static` `SensedControllerKey` steady-state staging + pre-uploaded `field_f32` overlap (Overlap #1) ahead of Metal fused sensing.
- Zero-SRAM, 100%-SIMD-occupancy GPU `chemistry_dots_v1` (`crates/flife-backend-metal/src/sensors_fused.{metal,rs}`, `+1.8 ms/tick` net GPU time, zero extra per-row device buffers) overlapped with Phase-9 `apply_grants_on` (Overlap #3), paired with inline hardware-F64 NEON `tanh_4` settlement (`Chemistry::settle_from_dots_4`).
- Phase-2 Wave-A energy transport/sum overlap + 4-plane lockstep L1D-sub-banded source moment deposition (`flife-field/{step,sources,transport}.rs`), Phase-9b 4-plane deposit batch flush + 4-way single-packet `directions` MLP batching + fused 2-packet path (`flife-field/deposit.rs`), 4-organism gather staging in Stage 1–3 and Phase-8 survivor construction (`flife-engine/world.rs`), and 10-lane disjoint `TickLedger::replay_logs_with_on` (`flife-core/ledger.rs`).

| Configuration (Apple M5 Ultra, `release`, shared host `loadavg 26–33`) | Steady Throughput (`t/s`) | Steady Latency (`ms/tick`) | Combined Phase 3+4+6 GPU (`ms/tick`) | CPU `user` / `sys` (`time -p`) | Metal Resident Peak | Deferrals | 0-ULP Digest |
|---|---|---|---|---|---|---|---|
| `screenshot-world` 400k, `64t`, `--every 1`, `w=16` (`flife-y6x`) | **`16.24` median (`17.20` peak)** | **`61.56` median (`58.14` min)** | **`25.37`** | **`65.69s` / `14.25s`** (`real 12.43s`) | `8.75 GiB` | `0 / 25,600,000` | `27bb8907…` (exact) |
| `screenshot-world` 400k, `64t`, `--every 1`, `w=24` (`flife-y6x`) | **`17.23` median (`18.58` peak)** | **`58.03` median (`53.81` min)** | **`25.42`** | **`69.92s` / `24.07s`** (`real 11.40s`) | `8.75 GiB` | `0 / 25,600,000` | `27bb8907…` (exact) |
| `screenshot-world` 400k, `64t`, `--every 1`, `w=32` (`flife-y6x`) | **`17.06` median (`18.43` peak)** | **`58.61` median (`54.25` min)** | **`25.28`** | **`71.41s` / `38.59s`** (`real 11.91s`) | `8.75 GiB` | `0 / 25,600,000` | `27bb8907…` (exact) |
| `screenshot-world` 400k, `96t`, `--every 1`, `w=24` (`flife-y6x`, 27 births) | **`17.27` median (`18.51` peak)** | **`57.92` median (`54.02` min)** | **`24.74`** | **`85.16s` / `26.25s`** (`real 13.19s`) | `8.78 GiB` | `0 / 38,400,180` | `fec952fa…` (exact) |
| `desktop-world` 100k, `128t`, `--every 1`, `w=16` (`flife-y6x`, 32 births) | **`39.59` median (`42.94` peak)** | **`25.26` median (`23.29` min)** | **`12.99`** | **`23.71s` / `8.16s`** (`real 5.33s`) | `2.22 GiB` | `0 / 12,800,521` | `9584bef6…` (exact) |

- **Speedup vs prior baselines (`screenshot-world` 400k):** **`2.67×`** median (**`2.88×`** peak) vs FL-045 (`5ee847f`, `6.46 t/s`), **`1.31×`** median (**`1.36×`** peak) vs `flife-ksj` (`13.18 t/s`), cutting `w=16` total `user` CPU from `79.65s → 65.69s` (`-17.5%` total, `~-32.5%` steady CPU/tick) and delivering **`68.8–69.0 Gparam-evals/s`** median (**`74.2 Gparam-evals/s`** peak) end-to-end; `desktop-world` (100k, `1.00B` params/tick) crossed **`40 t/s` (`39.59–40.04` median, `43.46` peak)**.

### Wave-27 L1D-Striped Stage 1–5 + Phase-8 Split Fusion (`flife-5ux`, 2026-12-04)

Fusing plain-V1 GPU-dots `Working` gather, Stages 1–3, Stages 4–5 (emission + birth intents), and Phase-8 `SplitTile` pre-check into one parallel pass via 64-organism (`~15 KiB`) L1D stripes (`gather_and_settle_stage1to5_split_gpu_dots_fused` → `gather_and_pre_settle_gpu_dots_accel_tile` + out-of-line zero-copy `settle_stage45_and_split_chunk`, storing `PrecomputedSplitFates` on `OverlapPhase56`, `crates/flife-engine/src/world.rs`), alongside `#[inline]` on `Organism::check` and `Organism::lineage_key` (`crates/flife-engine/src/population.rs`), removes two full `~100 MB` `Working` DRAM sweeps and two Rayon worker barriers per tick (`0 B` scratch growth, `#![forbid(unsafe_code)]`, canonical lowest-identity finiteness error precedence preserved):

| Interleaved ABBA (`Wave 26` `0ebc92f` → `Wave 27`, Apple M5 Ultra, `release`, `loadavg 39.0–42.5`) | Steady Latency (`ms/tick`) | Steady Throughput (`t/s`) | CPU `user` / `sys` (`time -p`) | Deferrals | 0-ULP Digest |
|---|---|---|---|---|---|
| `desktop-world` 100k, `128t`, `w=16` (A/B/B/A mean) | `28.12 →` **`26.48`** (**`-5.8%`**, every W27 round faster: `26.55/26.42` vs `28.38/27.86`) | `35.56 →` **`37.76`** (peak `39.37`) | `23.99→23.84s` / `9.04→` **`8.35s`** (`-7.6%`) | `0 / 12,800,521` | `9584bef6…` (exact, `\|INV-03\| 7.37e-11`) |
| `screenshot-world` 400k, `64t`, `w=24` (A/B/B/A mean) | `61.50 →` **`59.02`** (**`-4.0%`**, best W27 median `57.83 ms` / `17.29 t/s` at load `40–42`) | `16.26 →` **`16.94`** (peak `17.58`) | `69.63→70.20s` / `28.56→30.01s` | `0 / 25,600,000` | `27bb8907…` (exact, `\|INV-03\| 1.77e-12`) |

Lifecycle 0-ULP parity checks (`0` deferrals, `0` reference fallback ticks):
- `screenshot-world` 400k `96t` (`27` births): exact digest `fec952fa569c72042e6b02ac5c9f5600a57be67fb7eb6d627cadde083da06fc0` (`|INV-03| = 3.271e-11`).
- `desktop-world` seed `2022` `512t` (`87,500` deaths across chemistry/maintenance/motion, `2,766` births, `24` topology mutations across all 5 topologies): exact digest `5bcd030ff29c6a87564a62028789873ad4c14614f17d552699bc5d1376762318` matching Wave-26 `0ebc92f` bit-for-bit (`12.97 s` vs `13.77 s`, `-5.8%`, `|INV-03| = 1.245e-10`).
- Independent scalar-oracle unit regressions: `test:flife-engine::src/world.rs::fused_gpu_dots_stage1to5_split_matches_reference_and_enforces_finiteness` (births, deaths, emissions, `0 B` steady scratch growth, multi-tile NaN fault refusal) and `test:flife-field::src/deposit.rs::reduce_run_const_multiplicity_1_2_3_4_plus_matches_scalar_oracle_bit_exact`.

### Wave-28 Single-Pool Overlapped 17-Buffer Metal Field Upload & Batch Writer (`flife-5ux`, 2026-12-04)

Splitting the fused Metal field buffer into 17 disjoint device buffers (`field_energy` + 16 × 2-plane `field_moments` bands, `0 B` VRAM delta, `field_transpose_moments_aos` unchanged at `0.27 ms` GPU compute), introducing `DeviceOwner::write_disjoint_batch` / `write_disjoint_batch_overlapping` (single table-lock acquire/release with all-or-none duplicate-handle refusal) and `flife_core::pool::overlap_tasks_and_cpu` (zero nested pools), overlapping multi-threaded field upload (`4` threads on 400k, `2` on 100k) with CPU `partition_spatial_tiles` + `pack_fused_sensed_inputs` inside Overlap #1, fixing a pre-existing cold-pool leak in `try_stage_fused_keys_steady_fast` Pass C (which previously keyed `FAST_POOLS` by `workers.min(uploads.len())` instead of reusing the world's `workers` pool), and adding compact-dense slice validation to `Population::check_whole_tick_on`:

| Interleaved ABBA (`Wave 27` `ccaeccf` → `Wave 28`, Apple M5 Ultra, `release`, `loadavg 23.5–29.3`) | Steady Latency (`ms/tick`) | Steady Throughput (`t/s`) | CPU `user` / `sys` (`time -p`) | Metal Resident Peak (`0 B` delta) | 0-ULP Digest |
|---|---|---|---|---|---|
| `desktop-world` 100k, `128t`, `w=16` (A/B/B/A mean) | `25.16 →` **`23.71`** (**`-5.7%`**, every W28 round faster: `23.07/24.36` vs `25.04/25.28`) | `39.75 →` **`42.17`** (peak **`46.26`**) | `23.05→23.05s` / `7.49→7.61s` | `2,388,498,632 B` (`0 B` delta) | `9584bef6…` (exact, `0` deferred) |
| `screenshot-world` 400k, `64t`, `w=24` (A/B/B/A mean) | `56.81 →` **`55.78`** (**`-1.8%`**, every W28 round faster: `56.56/54.99` vs `56.59/57.02`) | `17.60 →` **`17.93`** (best `18.19`, peak **`18.75`**) | `69.28→69.32s` / `26.50→` **`24.29s`** (`-8.4%`) | `9,390,785,204 B` (`0 B` delta) | `27bb8907…` (exact, `0` deferred) |

Lifecycle 0-ULP parity checks (`0` deferrals, `0` reference fallback ticks):
- `screenshot-world` 400k `96t` (`27` births): exact digest `fec952fa569c72042e6b02ac5c9f5600a57be67fb7eb6d627cadde083da06fc0` (`9.65 s` stepping, `|INV-03| = 3.271e-11`).
- `desktop-world` seed `2022` `512t` (`87,500` deaths, `2,766` births, `24` topology changes across all 5 topologies): exact digest `5bcd030ff29c6a87564a62028789873ad4c14614f17d552699bc5d1376762318` (`11.96 s` stepping vs `12.97 s` W27 / `13.77 s` W26, `-7.8%` vs W27, `|INV-03| = 1.245e-10`).
- New unit regressions: `flife_core::pool::tests::overlap_tasks_and_cpu_runs_parallel_copies_and_cpu_within_single_budget` and `flife-backend-metal::tests/owner.rs::write_disjoint_batch_writes_mixed_buffers_in_parallel_and_refuses_duplicates`.

---

## 4. Observed 8,192-Tick Ecological Carrying-Capacity Verification (`flife-ksj`, 2026-11-30)

To verify that `presets/screenshot-world.toml` sustains Gate G7's ecological carrying-capacity band (`≥ 380,000` live organisms) past the founding bottleneck without capacity clipping or artificial reseeding, a full `8,192`-tick run (`64.0` simulated seconds, seed `42`, `--controllers metal --cpu-workers 16`, `wall = 2,751.83 s` on the prior Wave-24 binary) completed to horizon:

| Metric | Observed (`t = 8,192`, seed `42`) |
|---|---|
| Committed Digest (`t = 8,192`) | `4f0864cfc71fd75caaeac73625580a2c46199be8b15e2df07cfe2c601a937327` |
| Population Trajectory | `400,000` (`t=0`) → bottleneck `61,285` (`t≈512`) → rebound `424,078` (`t=2,048`) → peak `484,985` (`t≈2,560`) → damped trough `377,086` (`t=4,096`) → **settled `386,694` (`381,111–390,350` across `t = 4,864..8,192`)** |
| Gate G7 Band (`≥ 380,000` live) | **Sustained** (`386,694` at `t=8,192`, zero capacity clipping: `0` refused births, `0` rejected births) |
| Evolutionary Turnover | `1,548,088` births, `1,561,394` deaths, `max_generation = 21` (`265` founders + `386,429` descendants alive) |
| Genetic & Structural Diversity | `3,514` alive lineages (`1,188.8` effective lineages), `386,694` distinct genomes (`386,278` distinct parameter sets), `15,546` topology mutations, **all `5` topologies active** (`0: 6,866`, `1: 6,745`, `2: 360,836`, `3: 6,228`, `4: 6,019`) |
| Controller Reliability | **`2,892,334,845` Metal evaluations, `0` deferred, `0` reference fallback ticks**, `failure = null`, `resident_peak = 10.48 GB` (`10,480,537,448 B`) |
| Energy Conservation (`|INV-03|`) | **`1.498 × 10⁻⁹`** normalized residual across all `8,192` ticks |

---

## 5. Honest Capacity Limit vs Gate G7 Target (M4 Exit Decision)

Per plan §21.3 and §22.1, FrankenLife states the precise measured capacity limit without lowering cadence, enlarging `Δt`, or sharing weights:
- **What passes today:**
  - `presets/screenshot-world.toml` validates, admits within `64 GiB`, runs `400,000` independent `9,988`-parameter `F16` controllers on `1024² × 33` with `0` deferrals across `2.89B` evaluations, `|INV-03| = 1.50e-9`, and **sustains `~387k` live organisms (`386,694` at `t=8,192`, `max_gen = 21`, `3,514` lineages, all 5 topologies)** without capacity clipping.
  - **Combined Phase-3 GPU sensing + Phase-4 neural inference + Phase-6 chemistry dots runs at `24.7–25.4 ms/tick` (`39.3–40.4 full sweeps/s` — `1.3×` faster than Gate G7's `30 t/s` threshold)** on Metal (`0` deferrals, 0-ULP bit-exact).
- **Where the remaining honest wall sits:** End-to-end full-evaluation throughput reached **`17.93` mean / `18.19` best steady median ticks/s (`18.75 t/s` peak, `55.78 / 53.34 ms/tick`, `71.6–74.9 Gparam-evals/s`)** on a 36-core M5 Ultra (`loadavg ~25–29`), up **`2.78×`** median (**`2.90×`** peak) from `6.46 t/s`, still below Gate G7's `30 t/s` (`33.3 ms/tick`) sustained 10-minute target (`desktop-world` 100k reached **`42.17` steady median / `46.26` peak `t/s`**). With Phase 3+4+6 GPU at `~25–28 ms/tick`, the remaining `~28 ms/tick` non-GPU wall sits in host CPU Phase 2 transport/sources, Phase 7–8 settle/survivor construction, Phase 9b field deposits, and Phase 10 checks; reaching `≥ 30 t/s` end-to-end on 400k requires keeping the field resident on GPU across Phases 2, 5, 9, and 10 (eliminating the remaining host↔device field copy and host Phase 2/9 work).
