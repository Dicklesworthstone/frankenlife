# flife-core — contract

**Purpose.** FL-002 (`flife-jb0`): the shared vocabulary every FrankenLife crate builds on (plan §18.1, §18.3). That
covers identities, integer clocks, units, failure classes, the named-algorithm registry, the
`frankenlife.config.v1` configuration with its A.2 validator, canonical serialization, and the model descriptor.
FL-005 (`flife-f6x`) adds the global energy ledger (§4.4, §8.2, §21.4, INV-03 and INV-05). FL-006 (`flife-h6c`)
adds the host-independent elementary functions of the reference numerical profile (A.1, C.11). FL-010
(`flife-rf8`) adds `fnp-philox-semantic-v1`, the semantically addressed random source every model draw comes from
(§16.2, A.3 item 3, INV-11), with the `exp`, `ln` and turn-angle sine and cosine its distributions need.
FL-011 (`flife-t24`) adds the `birthing` stream and the `attempt` lane kind for reproduction (A.3 item 10), and
`EnergyBudget::retain` for the share a parent keeps (§7.4). FL-016 (`flife-gh0`) adds Appendix B.2's checkpoint
container: a sealed header and manifest over typed, versioned, hashed chunks, and the bounded little-endian
codec the chunks are written in (§16.3, INV-14).

**Inputs.** Configuration TOML (Appendix A's schema). Every key is required and unknown keys are refused, so there
are no hidden defaults.

**Outputs.**
- `ValidatedConfig`. It carries a `ValidationReport` with the timestep, cell size, pyramid levels, cooldown,
  source-segment and checkpoint ticks, the default parameter count, and the logical genome bytes at the initial
  population, at the ceiling and at the parameter cap. It also produces the canonical TOML and the
  configuration hash (SHA-256).
- `ModelDescriptor`. Canonical tab-separated text plus its SHA-256. It holds the schema and unit of every model
  and numerics parameter, and the named component for each role. It excludes values, run identity, execution
  resources and presentation.
- Identities (`OrganismId`, `LineageId`, `GenomeId`, `CommandId`, `SessionId`, `RenderEpoch`, `ResourceEpoch`,
  `SourceId`, `Generation`) and `IdSequence`.
- `Tick`, `TickSpan`, `TimeStep`, `age_seconds` and `stable_phase`.
- `CoreError` and the `REGISTRY`.
- The ledger (FL-005):
  - `Flow`: 15 named kinds, each in one `FlowClass`.
  - `Transfer`: uptake, emission, child endowment and recycling, each with a named loss flow.
  - `Holdings`, and `TickLedger` with its `TickClosure`.
  - The `Ledger` trait (`record`, `transfer`), which `TickLedger` and `LedgerLog` implement. A `LedgerLog` keeps
    flows and transfers apart, accepting or refusing each exactly as `TickLedger` would, and `replay` records them
    into a `TickLedger` in order, so split work sums the same terms in the same order
    (`a_replayed_log_sums_the_same_bits_as_recording_directly`, with a constructed tie whose compensated sum
    changes when the order does). `fit` reserves its room; `allocated_bytes` reports it.
  - The run's `EnergyLedger` with its `LedgerReport`, and `ResidualBudget`.
  - The per-organism `EnergyBudget`, with `Payment`, `pay` and (FL-011) `retain`.
  - `CompensatedSum`, and the round-down helpers `add_down` and `sub_down`.
- Numerics (FL-006, FL-007, FL-010): `exp_neg`, `expm1_neg`, `tanh`, `sigmoid`, `log2`, `ln`, `exp` and
  `sin_cos_turns`; `tanh_f32` (FL-034), the controllers' activation.
- Random addressing (FL-010): `SemanticRng`, `Address`, `Stream`, `Lane`, `LaneKind`, `Block`, and the draw
  conventions `half_open_unit`, `open_unit`, `bernoulli`, `choose` and `box_muller`.
- Checkpoints (FL-016): `checkpoint::{CheckpointWriter, CheckpointReader, Chunk, ChunkFamily, ByteWriter,
  ByteReader}` and the format constants. `LedgerState`, `EnergyLedger::state` and `EnergyLedger::restore` carry
  every bit of a ledger; `CompensatedSum::{from_parts, parts}` and `Sha256Digest::from_bytes` support them.
  `ChunkFamily::Ancestry` is an optional observer chunk; the required scientific world and session family lists
  remain unchanged. Untraced worlds retain their existing checkpoint representation.
  FL-035 adds `CheckpointManifest` and `ManifestEntry`, which verify a container's sealed prefix without its
  payload, so `flife-store` can keep the prefix as a manifest and the chunks by digest. `CheckpointReader::parse`
  is that check plus the chunk hashes and the payload's exact coverage. `SEALED_PREFIX_MAX_BYTES` (65,843: the
  header with the longest model identifier and manifest, and the seal) is the longest prefix the format admits, so
  a single-file container's first that many bytes hold its prefix: `flife-cli`'s `read_package` finds its chunks
  that way (FL-043).
- Streamed checkpoints (FL-038): `checkpoint::ChunkSink` (`begin`, `page`, `end`), `CHECKPOINT_PAGE_BYTES` (1 MiB),
  `CheckpointWriter::streaming(model, sink)` with `chunk_with` (a chunk written through a `ChunkWriter`), `seal`
  (the sealed prefix) and `payload_length`, and `canonical::Sha256Stream`. A streaming writer hands each chunk to
  its sink a page at a time and keeps only the manifest; `seal` returns the prefix the in-memory container would
  start with. `finish` (in memory) now reserves the container's exact length once.
- FL-043: `memory::{capacity_bytes, bytes_for, total}`, the one rule every footprint term is counted by: a buffer is
  charged its capacity times its element size, saturating. `memory::MemoryAdmission` (serializable, with
  `fixed_bytes()`, every term but the backend's) and `memory::RESERVE_BYTES` (64 MiB) are the preflight's decision
  and declared reserve, shared by the command line and the Studio; the engine's `World::admit_memory` makes it.
- FL-043, the restore's phase: `MemoryAdmission::restore`, a restored world's container, is not among
  `fixed_bytes()`; `restoring_bytes()` is the restore's phase, the genome quota, `state`, `field`, `scratch`,
  `restore` and `reserve`, and `peak_bytes` the larger phase. `CheckpointReader::held_bytes()` is the length of
  the bytes it was given to hold (it replaced `container_length()`).
- `CheckpointReader::parse_with_sources` accepts a reader for each omitted chunk family. Each reader can be
  consumed once. Consumers authenticate each stream with `finish` and can release its window before reading
  another family.
- FL-043, a streamed restore: `CheckpointReader::parse_streamed(held, required, streamed, source)` verifies `held`,
  the sealed prefix and every chunk but `streamed`'s in manifest order, as `parse` does (each held chunk's hash,
  the held payload's exact coverage, the required families, the streamed one counted). That chunk's bytes come from
  `source`, a `Box<dyn Read>`, through `CheckpointReader::stream(family, version)`, once: a `ChunkStream`. A held
  chunk streams too, from its bytes. `chunk` and `versioned` refuse the streamed family. `ChunkStream` reads into
  one buffer, grown to the larger of what a `fill` asks and `CHECKPOINT_PAGE_BYTES`, no more than the chunk
  holds, and reused: `window`, `fill(at_least)`, `advance(used)`, `remaining`, `u64`, `count(maximum, width)`
  (bounded by the chunk's remaining bytes, as `ByteReader::count` by its own), `items`, `version`, `held_bytes`
  (the buffer's capacity; 0 for a held chunk) and `finish`. Every byte read is hashed, and `finish` refuses
  unread bytes and a digest other than the manifest's. A source that fails is `storage-failed` ("read chunk");
  one that ends early, `incompatible-checkpoint`.

**Invariants.**
- An identity is never a storage slot and is never reissued. Exhausting a sequence is `Overflow`, never a wrap.
- Time is an integer tick and a rational `Δt`. Seconds are derived from ticks; no float accumulates time.
  Seconds-to-ticks conversion is exact arithmetic on the f64's binary value. A duration that is not a whole number
  of ticks, but lies within f64 rounding of one, is refused rather than rounded up a tick.
- Each key's unit, bound and registry role is declared once in `schema::fields`. The validator, the canonical
  writer and the descriptor all read it, and the round-trip test catches a key missing from the table.
- Equal configurations serialize to equal bytes, and the canonical TOML parses back to an equal configuration.
  Floats use shortest round-trip form with `-0.0` written as `0.0`.
- `branch_config_changes(parent, child)` admits `BRANCH_PARAMETER_KEYS`: paid-emission rate and transfer
  efficiency, architecture-mutation enablement and probability, the five weight/trait mutation rates, and basal,
  sensor, controller, motion and birth costs. It separately admits model-identity changes within five explicit,
  symmetric scientific-control groups:
  - `field-ecology-v1` and its `-chemistry-only`, `-fresh-offspring`, `-frozen-decisions`,
    `-shuffled-decisions` and `-shuffled-inheritance` controls;
  - `field-ecology-v1-contact` and its `-chemistry-only` and `-fresh-offspring` controls;
  - `field-ecology-v1-contact-inhibition` and its two corresponding controls;
  - `field-ecology-v1-contact-sorting` and its two corresponding controls;
  - `field-ecology-v2` and its `-chemistry-only`, `-fresh-offspring`, `-fixed-controller`,
    `-frozen-decisions`, `-shuffled-decisions` and `-shuffled-inheritance` controls.
  Membership names every registered constant; sharing a prefix never admits a new model. No transition between
  these groups is allowed. `field-ecology-v1-ungated-motion` may only keep its identity. Both effective
  configurations must already validate. Complete typed configurations are compared after substituting only
  the admitted rates and a model change within its group, so every other or future field is refused; the schema
  table only supplies the sorted changed-key report, including `model` when it changes. Seed, controller ABI
  and cadence, topology catalog, contact settings, V2 feature declarations, initialization, storage dtypes,
  capacities and execution/presentation settings remain fixed. Equal ABIs alone do not permit a feature change.
  Every changed rate or control has a new canonical configuration hash; state transformation is not part of
  this policy. `tests/branching.rs::model_controls_are_symmetric_only_within_the_five_explicit_state_families`
  covers every admitted pair, cross-family refusals and ungated-motion's unchanged-identity case.
- Every named algorithm resolves to exactly one registry entry for its key. An unknown name, or a known name under
  the wrong key, is refused.
- Ledger (INV-03).
  - A tick closes with `ε = (𝓔_close − 𝓔_open) − (I − O − D)`, measured from holdings and never inferred from
    flows.
  - `|ε|` must be at most `absolute + per_tick × (𝓔_open + turnover)`.
  - The cumulative `|Σε|` must be at most `absolute + cumulative × (𝓔_initial + Σ turnover)`.
  - A breach is an error in every build profile. Every closure records the budget it was checked against.
  - A transfer debits one holding, credits another, and charges the difference to its named loss. It can never
    credit more than it debits.
  - The run ledger refuses a tick that is out of order, or that does not open exactly where the previous tick
    closed. Energy that changes between ticks without a flow is therefore caught.
  - The report gives `|Σε|` against `𝓔_initial + turnover`, which is the gated measure. It also gives `|Σε|`
    against initial energy alone and against current energy alone, the largest single-tick residual, and the
    drift slope (§21.4).
  - Sums are Neumaier-compensated and run in a fixed order.
- Budgets (INV-05, §8.2).
  - The balance is rounded down after every credit and payment, so in exact arithmetic
    `Σ paid ≤ available + Σ credited`.
  - A payment reports the requested and paid amounts separately.
  - A budget that a payment empties stays exhausted. Later payments get nothing and credits are refused.
- Numerics (A.1).
  - Only IEEE-754 `+ − × ÷`, exact rounding to an integer and exact power-of-two scaling, in a fixed order with
    no fused multiply-add. Every conforming host computes the same bits; tests pin them.
  - `exp_neg` reduces Cody–Waite style to `n ln 2 + r`. `expm1_neg` uses `1 − exp_neg` where `e^(−x) ≤ 1/2` and a
    series with exact halving and the doubling identity below that, so it does not cancel near zero.
  - Measured against correctly rounded values (Python `Decimal`) over 1,296 arguments from `1e-9` to `745`:
    `exp_neg` within 1 ulp; `expm1_neg`, `tanh` and `sigmoid` within 2 ulp.
  - `tanh_f32(z)` is `tanh(f64::from(z))` rounded once to F32, bit for bit, for every one of the 2^32 F32 bit
    patterns: a test checks all of them. It reaches those bits by a cheaper route, a single division where
    `tanh` takes fourteen to seventeen. For `2|z| < 1/16` it takes `m = 1 − e^(−2|z|)` from Taylor's degree-8
    polynomial and returns `m/(2 − m)`; otherwise it reduces `2|z|` Cody–Waite style, takes `e^(−r)` from
    Taylor's degree-11 polynomial and returns `(1 − d)/(1 + d)`. Both polynomials are evaluated by Estrin's
    scheme. Its F64 value can differ from `tanh`'s in the last bits; the F32 rounding cannot. It is the hidden
    activation of `flife-neural`'s reference controller and of `flife-backend-cpu`. FL-034: in a 10 s profile
    of the evolved Interactive world (16 workers, CPU controllers), `tanh`'s calls held about 39% of every
    thread's busy samples. Measured on that world, resuming from tick 8,192 for 256 ticks (6 alternating
    pairs, every end digest one value):
    - on the Apple M5 Ultra, 27.06 → 30.05 ticks/s (paired median 1.104, 6 of 6 faster, cv ≤ 3.5%);
    - on a two-socket EPYC 7282 host, 10.14 → 10.38 (median 1.012, 4 of 6). There the tick is bound
      elsewhere.
  - `sigmoid` takes the sign-stable branch: a large negative logit decays to zero instead of dividing by
    infinity.
  - `log2` reads the exponent from the bits (scaling a subnormal by `2^54` first, exactly), reduces the mantissa
    to `[√2/2, √2]` and sums the `atanh` series of `(m − 1)/(m + 1)`. It is exact at every power of two from
    `2^-1074` to `2^1023` and measured within 2 ulp of the correctly rounded value elsewhere.
  - `ln` shares that reduction and adds `n ln 2` split Cody–Waite style. `exp` is `exp_neg(−x)` for `x ≤ 0` and
    the same reduction otherwise. `sin_cos_turns(u)` returns `(sin 2πu, cos 2πu)` for `u ∈ [0, 1)`. Its quadrant
    and its fold to `[0, π/4]` are exact, so quarter turns are exact; nested Taylor series do the rest. Measured
    against correctly rounded values: `ln` within 2 ulp over 12,387 arguments, `exp` within 1 ulp over 3,292,
    and the sine and cosine within 2 ulp over 4,096 turns each.
- Random addressing (`fnp-philox-semantic-v1`, §16.2, INV-11).
  - An address is `(stream, entity, ordinal, lane, draw)`. Its block is the first four outputs of NumPy's
    `Philox(key=[world_seed, stream code], counter=[entity, ordinal, lane, draw])` through FrankenNumPy's
    NumPy-exact `PhiloxRng`, which is Philox4x64-10 of `counter + 1`.
  - Stream codes are frozen eight-byte ASCII tags: `founders`, `mutation`, `srcchems`, `srcpaths`, `srcplace`
    and (FL-011) `birthing`.
  - A lane packs `candidate << 56 | kind << 48 | index` with frozen kind codes 1–13, and a neuron index
    `layer << 32 | output << 16 | input`. A value out of range is refused (`Overflow`), never wrapped. Codes 11–13
    (`Step`, `Channel`, `GeneGroup`) belong to `field-ecology-v8` (`flife-uew`). Two of them have a second
    owner, frozen on a separate line of work before the two were merged: `InheritanceShuffle` is also 11 and
    `DecisionShuffle` also 12 (FL-041). Moving either would change recorded worlds, so both stay. No world draws
    from both owners of a code, because V8 has no shuffled control. A new kind takes an unused code, 14 or above.
  - Distinct addresses never share a block, because the counter map is injective and Philox is a bijection for
    a fixed key.
  - Nothing is stateful. A block depends on the seed and its address, never on worker, task order, storage slot,
    wall time or frame.
  - Draws:
    - the half-open uniform `k 2^-52` and the open uniform `(k + ½) 2^-52` from a word's leading 52 bits `k`,
      both exact;
    - `choose` as `⌊k n / 2^52⌋` in integer arithmetic;
    - Box–Muller `[ρ cos 2πu₂, ρ sin 2πu₂]` with `ρ = √(−2 ln u₁)`, an open `u₁` from the first word, a
      half-open `u₂` from the second, and no cached spare.

**Invariants — the checkpoint container (FL-016, B.2).**
- A streaming writer (FL-038) and an in-memory one write the same bytes: the same chunks, digests and sealed
  prefix. A streaming writer's chunk holds at most one page before it is handed to the sink, and a sink's
  refusal is kept and returned when the chunk ends. `finish` refuses a streaming writer.
- Layout, little-endian: magic `FLIFECKP`, format 1, hash algorithm 1 (SHA-256), the model identifier (UTF-8, at
  most 256 bytes), the manifest's length (at most 64 KiB), the manifest, a SHA-256 seal over every byte before it,
  then the payload.
- The manifest lists each chunk once: its family (one of the eleven `ChunkFamily` codes), codec (0, raw), version,
  item count, payload offset, encoded and decoded lengths, the SHA-256 of its bytes, and at most 16 families it
  depends on. Chunks are contiguous and in manifest order, and every dependency is an earlier chunk, so the
  manifest order is a valid decoding order.
- The writer refuses a family written twice, a dependency not yet written and more than 16 dependencies.
- The reader checks everything before any chunk is decoded, in this order: magic, format, hash algorithm, model
  identifier, manifest bound and seal; then each entry's family, uniqueness, codec, dependencies, lengths,
  contiguity, bounds and hash; then that the chunks cover the payload exactly and that every family the caller
  requires is present. A chunk is handed out only at the version its decoder asks for.
- `ByteReader::count` checks a declared count against its cap and against the bytes left before anything is
  allocated, and `finish` refuses unread bytes. Floats travel as their bit patterns.
- A streamed reader (FL-043) checks the held bytes as the reader checks a whole container, and its streamed chunk
  as it is read: a chunk's bytes decoded before its stream finishes are not yet verified, so whatever is built
  from them is kept only when `finish` succeeds. A streamed chunk is read once and never past its declared
  length, and its window never holds more than the larger of one page and the largest `fill` asked of it.
- `EnergyLedger::restore` takes only finite state whose next tick is present exactly when a tick has been
  checked, and whose cumulative residual is inside the budget's INV-03 allowance. The restored ledger checks
  later ticks as the original would.

**Refusal cases (A.2).**
- Nonfinite numbers and negative costs.
- Efficiency outside (0, 1]. Nonpositive discrimination, toxicity or saturation scales.
- A moment-channel count other than 32. A sensor width other than 104 or an action width other than 36.
- More than two hidden layers, or a default network above the parameter cap.
- An unsupported dtype, or an unknown or misplaced algorithm.
- No viable child fraction at the minimum attempt energy, or child-fraction bounds out of order.
- Strict no-op rejection with every mutation source at zero, a perturbation with a zero deviation counting as
  none (§7.3).
- More than eight candidate proposals per attempted birth (§7.3).
- A sensing scale below the finest pyramid level, or a grid not divisible by `2^levels`.
- A source kernel that can miss every cell center.
- A source segment that is not tick-aligned.
- Memory quotas out of order, or an initial population above the logical genome quota.
- Gradient training, mutation-rate evolution or automatic reseeding (none is part of `field-ecology-v1`).
- `[presentation] trails_enabled = true` (FL-019): no renderer draws trails yet, so the key is refused rather than
  silently ignored. Appendix A and the preset set it false.
- `[recording] enabled = true` or `include_provenance = false`: nothing records from the configuration (the
  Studio records a session when asked, `flife-studio --timeline`, FL-023), and every recording carries its
  provenance (§2.4), so neither value could take effect. Appendix A and every preset set `enabled = false`
  and `include_provenance = true`.
- An initial population above the ceiling.
- A malformed name, background or schema string.

Every issue is reported, not just the first.

**Refusal cases (ledger).**
- A negative or nonfinite holding, flow, transfer, budget or payment.
- A transfer that credits more than it debits.
- A residual outside the per-tick or the cumulative allowance.
- A tick that is out of order, does not open where the last one closed, or was checked against another budget.
- A credit to an exhausted budget.
- Retaining more than a budget holds, or retaining from an exhausted budget.

**Not refused here (by design).**
- The worst admitted allocation exceeding the logical quota. It is reported in `worst_case_fits_logical_quota`,
  and §7.5 admission enforces it at run time.
- Host capability checks and backend/renderer combinations. Only one backend and one renderer are registered today.
- Topology-catalog membership beyond depth and parameter cap (FL-009).
- `[persistence] metrics_interval_ticks`, which nothing reads yet: a run's metrics interval is `flife run`'s
  `--metrics-every` (default none), and an experiment's its specification's `metrics_every`. Appendix A's 128
  must stay valid, so the key cannot be refused the way `trails_enabled` is. The memory preflight now charges
  the metrics tracker (FL-043), so making the key the default is no longer blocked; it is a change to every
  run's output and cost, not yet made.

**Registry status.**
- Implemented here with fixtures: `field-ecology-v1` and the `stable-identity` phase policy.
- Implemented in `flife-field`:
  - FL-003: the `periodic` boundary, the `f32` field dtype and the `zero` field composition.
  - FL-004: `positive-five-point-v1`, `subcycle`, `fixed-total-power`,
    `normalized-truncated-minimum-image-gaussian-v1` and `fixed-per-source`; `flife-ze4` adds
    `normalized-truncated-minimum-image-gaussian-fused-v1`, which the presets do not use.
  - FL-005: `grid-cic-v1`.
- Implemented in `flife-engine` (FL-006): `bounded-affinity-v1` and `per-granted-cell-packet`. The heritable
  traits `affinity_direction` and `motion_response` have their representation, bound and use there.
- FL-007: `positive-box-v1` and `log-linear-v1` in `flife-field`; `energy-moment-gradient-104-v1` and
  `fixed-local-scales-v1` in `flife-neural`. The heritable `sensing_scale` is sampled at any admitted scale
  there.
- FL-008, in `flife-neural`: `independent-dense-mlp-v1`, the `tanh` hidden activation, the `linear` output
  activation and `f32` accumulation.
- FL-009, in `flife-genome`: the `f32` weight dtype of the canonical genotype, `dense-104-36-catalog-v1`,
  `overlap-plus-zero-output-v1` and `prefix-and-identity-bridge-v1`.
- FL-010:
  - `fnp-philox-semantic-v1`, here.
  - In `flife-genome`: `fan-in-scaled-symmetric-v1` with the founders' semantic words, `uniform-other-catalog-member`
    and `reject-birth-no-charge`, plus the mutation of the heritable traits `affinity_direction`,
    `motion_response` and `sensing_scale`, which completes them.
  - In `flife-field`: the seeded draws of FL-004's `seeded-unit-vectors` and `seeded-smooth-torus-v1`, which
    completes those too.
- FL-011, in `flife-engine`: `no-emission-no-charge`, the `post-motion` emission position, `next-tick` emission
  visibility and `next-tick` newborn activation. `reject-birth-no-charge` now also cites the birth transaction's
  test. `pause-before-commit` stays `Specified` under FL-013, which owns pausing the tick. FL-011 supplies the
  `CapacityShortfall` it pauses on.
- FL-012, in `flife-engine`: the tiny-energy policy `dissipate-and-record`, the last budget stage (§8.2), recorded
  as the ledger's `tiny-reservoir` flow, and the `genetic-affinity` corpse direction. `stop-and-preserve` stays
  `Specified` and moves to FL-013, which owns stopping the run. FL-012 supplies the refusal of a numerical fault
  by identity.
- FL-013, in `flife-engine`'s `world`: the backend `cpu-reference`, the determinism class `qualified-reference`,
  the capacity policy `pause-before-commit` (the whole tick pauses), the fault policy `stop-and-preserve` (the run
  stops on the committed state), and the founders' `uniform` initial positions and `zero` initial velocity, moved
  from FL-015. Founder positions draw words 0 and 1 of `(founders, organism, 0, lane (0, position, 0), 0)`.
- FL-014, in `flife-runtime`: the command durability `volatile-in-memory`, §12.3's labelled best-effort mode.
  Acceptance is held by the session owner and lost if the process ends.
- FL-036, in `flife-runtime` and `flife-store`: Appendix A's command durability `write-ahead-before-apply`. A
  session opened with `open_journaled` relies on an acceptance, cancellation or outcome only once its FrankenSQLite
  command journal has made it durable; the evidence is C.14's crash at each point of an energy brush.
- FL-037, in `flife-cli`: Appendix A's checkpoint mode `pause-and-stream`. `flife run --run-dir` takes no step
  while a checkpoint is taken and published, and a run stopped by a damaged newest checkpoint or by SIGKILL
  resumes with `flife resume` to the uninterrupted run's digest and final checkpoint bytes. Since FL-038 the
  checkpoint streams into the store a page at a time from the borrowed world.
- FL-038, in `flife-cli`: the checkpoint mode `bounded-background`. A writer thread drains the checkpoint's pages
  through a queue of at most `checkpoint_retained_bytes` while the run steps on; its checkpoints are
  byte-identical to `pause-and-stream`'s.
- FL-017, in `flife-render` and `flife-runtime`: the observer pressure policy
  `drop-observer-or-pause-unchanged-world`.
  - The render feed takes its drop arm: a busy feed skips the boundary and keeps the last displayable epoch, and
    the world is never touched.
  - Its pause arm belongs to observers whose retention competes with the world's resources (FL-021, FL-038).
  - `execution.render_queue_capacity` must be at least 2 (`IntBound::AtLeastTwo`): one displayable epoch and one
    being written.
- FL-041, in `flife-engine`: two more `Role::Model` entries, `field-ecology-v1-chemistry-only` and
  `field-ecology-v1-fresh-offspring` (`model::FIELD_ECOLOGY_V1_CHEMISTRY_ONLY` and
  `FIELD_ECOLOGY_V1_FRESH_OFFSPRING`), each `field-ecology-v1` with one rule changed for §15.3's controls, cited to
  `flife-engine`'s `tests/ablation.rs`. A third, `field-ecology-v1-ungated-motion`
  (`model::FIELD_ECOLOGY_V1_UNGATED_MOTION`, §5.4), sets the motion response's gain to 1 instead of the uptake
  ratio, cited to the same file.
  A configuration naming one validates like `field-ecology-v1` and has its own configuration hash and model
  descriptor.
- FL-041 also registers `field-ecology-v1-shuffled-inheritance` and
  `field-ecology-v2-shuffled-inheritance`: normally mutated genomes are permuted within each tick's admitted
  newborn cohort. `LaneKind::InheritanceShuffle` adds code 11 on the birth stream; every existing lane code
  and baseline address stays unchanged. The v2 identity keeps the configured modular features. Full semantics
  and direct cohort, budget, worker/layout and checkpoint regressions belong to `flife-engine`.
- FL-041's `field-ecology-v1-shuffled-decisions` and `field-ecology-v2-shuffled-decisions` permute only
  the raw action vectors of each tick's due-evaluation cohort, in stable identity order. Controllers still
  evaluate on their own inputs, update their own recurrent state, and pay normal costs; non-due and singleton
  cohorts are unchanged. `Stream::Controls` adds the frozen tag `controls` and `LaneKind::DecisionShuffle`
  adds code 12, leaving every previous code and draw unchanged. The model identity records the control;
  existing held actions and recurrent state suffice for exact checkpoint continuation.
- Every other entry is `Specified`: defined in the plan and owned by the named FL item, with no known-answer
  vectors yet. A run naming one cannot pass G1 or G3 until its owner implements it.
- An `Implemented` entry cites a `test:<crate>::<path>::<fn>`, and the registry test checks that the cited
  function exists.

**Error classes.**
- `LayoutMismatch` covers a buffer whose declared layout is impossible or is not the one its reader requires.
  Such a buffer is refused, never reinterpreted.
- `AllocationFailed` covers a host that refuses an allocation every checked limit admitted.
- `StateConflict` covers work prepared against one state and then offered to another state, or offered twice.
  Examples are uptake grants applied to a changed field, a ledger tick that does not continue the last one, and
  a credit to an exhausted budget. Nothing is changed.
- `IncompatibleCheckpoint` (FL-016) covers a checkpoint that fails any container or chunk check. The reason
  names the check. A damaged checkpoint and one of another format share this class.
- `StorageFailed` (FL-035) covers a storage operation the host refuses: a full disk, a device or permission
  failure, or a path in the way. It names the operation and the path.
- `CoreError::kind` (FL-015) names each class for machine output (§14.6), such as `missing-capability` or
  `numerical-invalid`. Every name is stable, kebab-case and distinct. `flife-cli`'s error records carry it, and
  `errors_name_their_class` pins all fourteen.

**Determinism.** Pure functions of their inputs. No hash-map iteration and no floating clocks. The canonical forms
and both digests are pinned by tests. Ledger sums run in a fixed order.

**Independent tests.**
- `tests/ledger.rs`:
  - C.1's accounting, checked exactly.
  - Round-down and the INV-05 bound, checked against exact `i128` arithmetic on dyadic values.
  - The cumulative gate tripping at a computed tick, and every reported normalization checked exactly.
  - `retain` keeps exactly what it is asked to and pays the difference, over 2,000 random cases and C.5's 10 to 6.
    Keeping zero exhausts the budget. It refuses an exhausted budget and invalid amounts.
- `tests/numerics.rs`:
  - 24 pinned bit patterns, each within 1 ulp of its correctly rounded value.
  - Agreement with the platform `libm` over a log-spaced and dense sweep, within bounds that hold on any
    conforming host.
  - Domains, saturation, odd symmetry, `σ(x) + σ(−x) = 1`, and monotonicity.
  - C.11: the drag coefficient, the F32 cancellation, and `sigmoid(8)` against `sigmoid(tanh(8))`.
  - `tanh_f32` against `tanh` rounded to F32 on all 2^32 F32 bit patterns, split across the cores (about 2 s
    optimized), with the count of patterns on each route asserted exactly. Planted defects (FL-034): each
    polynomial without its last term, the series threshold moved to `1/4` and to `2^-10`, the reduction without
    `ln 2`'s low part, a zero's sign, the negation, and the nonfinite refusal are all caught: 8 of 10. The two
    survivors are equivalent. One saturates from `> 20` instead of `≥ 20`, where the polynomial also rounds to 1.
    The other returns `1 − 2d/(1 + d)`, another exact form whose F32 rounding is the same everywhere.
  - `log2`: every power of two exact, seven pinned bit patterns, agreement with `std` over a sweep, and refusal
    of nonpositive and nonfinite arguments.
  - `ln` and `exp`: 19 pinned bit patterns with their correctly rounded values, agreement with `std`, exactness at
    `ln 1` and `exp 0`, `exp(−x) = exp_neg(x)`, and their domains.
  - Turn angles: nine pinned pairs, exact quarter turns, agreement with `std` and `sin² + cos² = 1` over 4,096
    turns, and the domain.
- `tests/rng.rs`:
  - Philox blocks equal NumPy 2.5.4's at zero, all-ones and carrying counters, and at seven semantic addresses.
    FL-011 adds two pins on the `birthing` stream. Every expected word comes from NumPy itself, through an oracle script that imports neither FrankenLife nor
    FrankenNumPy.
  - Frozen stream codes and injective lane packing, with out-of-range refusals.
  - Blocks are the same in forward, reverse and four-worker order. No two of 576 addresses share a block, and
    another seed moves all of them.
  - Exact uniform and choice conventions.
  - Box–Muller pairs, pinned and within 4 ulp of correctly rounded, with the exact quarter turn.
  - Moments over 200,000 normals.
  - The family and seed read from Appendix A, and another family refused.
- `tests/checkpoint.rs` (FL-016):
  - A written container parses back to the same chunks, versions and item counts. Another version, an absent
    family and a missing required family are refused.
  - The writer's three refusals, and an over-long model identifier.
  - Thirteen container defects, each refused by its own check: seven in the header, the seal or a chunk's bytes,
    and six manifest defects re-sealed so that only the defect can be the reason. A trailing byte and every
    truncation are refused too.
  - Counts bounded by their cap and by the bytes left, a flag byte of 2, and unread bytes.
  - FL-043, `a_streamed_chunk_reads_as_the_held_one_from_one_window`: a 2.5 MiB chunk of 40 records, streamed
    from a source that gives at most 1,000 bytes a read and is interrupted every other read, decodes byte for byte
    from one page-sized window; the held chunks read as before. The streamed chunk is not held, another version
    and a second stream are refused, and a held chunk streams from its bytes, holding nothing.
  - FL-043, `a_streamed_chunk_is_verified_at_its_end_and_refused_by_name`: a changed byte decodes and is refused
    at the stream's end by the chunk's hash; a short source, a failing one (`storage-failed`, "read chunk"), a
    count the chunk cannot hold, a streamed chunk without a source, a held payload longer than its chunks, a
    damaged held chunk and a missing required family are each refused by name.

**Validity domain.** `frankenlife.config.v1`, `field-ecology-v1` (and FL-041's two ablation models) and
`frankenlife.model-descriptor.v1`. FL-016:
checkpoint format 1 with SHA-256 and raw chunks.
