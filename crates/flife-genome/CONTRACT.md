# flife-genome — contract

**Purpose.** FL-009 (`flife-4wf`) covers immutable genomes and the topology catalog (plan §6.4, §6.5, §7.1, §7.2, §7.5,
§9.2, A.2, A.3 items 2, 5 and 6, Appendix C.16):
- `dense-104-36-catalog-v1`, the five dense topologies a controller may take, under the run's parameter cap;
- immutable genomes, each holding one organism's own controller parameters and heritable traits;
- the fixed logical genome quota and the allocated quota, with checked, fallible allocation;
- the deterministic part of `fan-in-scaled-symmetric-v1`, from raw words to founders' parameters;
- the transition maps `overlap-plus-zero-output-v1` and `prefix-and-identity-bridge-v1`.

FL-010 (`flife-rf8`) adds founders and mutation (plan §7.2, §7.3, §16.2, A.3 items 1–4, C.16, INV-11):
- founders' genomes from `fnp-philox-semantic-v1`, by stable organism identity;
- bounded mutation proposals: at most eight candidates per attempted birth, each with its own semantic lanes,
  topology change first (`uniform-other-catalog-member`), then parameters, then traits;
- `reject-birth-no-charge` when every candidate is invalid or an effective no-op.

Births and deaths are FL-011 and FL-012. FL-026 (`flife-fsy`) adds `GenomeArena`, the allocator of arena slots
(§9.2): per topology, the lowest free slot first, each reuse at the next generation, so a dead genome's name is
stale. A slot whose generation reaches `u32::MAX` is retired, not reused. `reserve` before a commit makes the
commit's inserts and releases allocation-free. The slots are physical, not scientific state.

**Inputs.**
- A `ValidatedConfig` (`[architecture_mutation]`, `[controller]`, `[chemistry]`, `[sensors]`, `[execution]`), or
  the constants directly.
- Raw 64-bit words, one per `WeightAddress` (layer, receiving neuron, sending neuron), for `initialize` and
  `map_parameters` called directly.
- A parent's parameters and topology, for a transition.
- A `SemanticRng` (FL-010), and a `BirthAttempt` (parent organism, event tick) for each proposal.

**Outputs.**
- `TopologyCatalog`: members in catalog order with stable `TopologyId`s, `find`, `admits`, the founders' default
  topology and `transition_targets` (the other admitted members).
- `GenomeQuota::allocate` returns a charged, zeroed `ParameterBuffer`. `Genome::seal` turns a filled buffer into a
  `Genome` or returns it as `Unsealed` with the reason. `abandon` and `retire` return charges, and `capacity_for`
  reports how many more genomes of a topology fit. `stage_retirements` credits a candidate's known deaths for
  logical admission while preserving their physical charges; `try_clone` copies candidate charges and retirement
  metadata fallibly for an all-or-none trial.
- `Genome`: identity, topology, parameters (with a `SharedParameters` read-only handle), `Traits` (affinity
  direction, 33-term motion response, sensing scale), parent identity, logical and allocated bytes, and its
  `ReferenceController`.
- `initialize` fills founders' parameters. `fan_in_weight` gives one weight from a word.
- `map_parameters` writes a child's parameters from a parent's and reports the `Transition` kind.
- `founder` and `founder_traits` (FL-010): a founder's charged, sealed genome and its traits. FL-034 splits
  `founder` at its allocation: `founder_topology` (the catalog's default member) and `grow_founder` (the weights
  drawn into a buffer a quota allocated, sealed with the traits; an `Unsealed` with the buffer on failure), so a
  world can allocate founders' buffers in identity order and grow them on several workers.
- `V2-08` (`pcp-polarity`, additive) and `V2-13` (`cadherin-4d`, additive):
  - `PolarityTraits` (`polarity_strength: f64 ∈ [0, 1]`, `wedge_curvature: f64 ∈ [-β_max, β_max]` with
    `β_max <= MAXIMUM_WEDGE_CURVATURE_CAP = 0.4`, `hash_into`, and 16-byte checkpoint encode/decode);
  - `CadherinTraits` (`tag: [f64; 4]` with `0 < left_fold_sq(tag) <= 1.0` via `shrink_to_left_fold_norm_limit`,
    `cohesiveness: f64 ∈ [0, 1]`, symmetric `pair_adhesion_weight`, `hash_into`, and 40-byte checkpoint encode/decode);
  - optional v2 fields on `Traits` (`polarity_strength`, `wedge_curvature`, `polarity_traits`, `has_polarity`,
    `with_polarity`, `with_polarity_traits`, `cadherin`, `cohesiveness`, `cadherin_traits`, `has_cadherin`,
    `with_cadherin`, `with_cadherin_traits`, `with_v2_traits`, `reseal` preservation of both,
    `write_checkpoint_fields[_v2]`, `write_bytes[_v2]`, `read_checkpoint_fields[_v2]`);
  - dynamic `genome_header_bytes_v2(polarity_enabled, cadherin_enabled)` / `TraitLimits::genome_header_bytes`
    (`553` bytes baseline, `+16` with `pcp-polarity`, `+40` with `cadherin-4d`, `609` with both; `0` extra
    checkpoint bytes for any disabled feature);
  - `TraitLimits::from_config`, `with_polarity`, and `with_cadherin` carrying enablement, bounds, and mutation
    standard deviations;
  - semantic Philox initialization (`founder_polarity_traits`, `founder_cadherin_traits`, `founder_traits_v2`,
    `founder_v2`) and mutation (`mutate_polarity_traits`, `mutate_cadherin_traits`, `reflect_interval`,
    `reflect_unit_interval`) on `LaneKind::Direction` indices `0x0800..0x0801` (polarity strength & wedge curvature)
    and `0x1300..0x1301`, `0x1310` (cadherin tag & cohesiveness), with zero draws and bit-exact baseline behavior
    when disabled or when `mutation_std == 0`.
- FL-043: `GenomeArena::allocated_bytes` (its buckets' capacities) and `GenomeArena::bound_bytes(topologies,
  live)`, the most it holds for `live` genomes over at most `topologies` topologies: three slots' records for each
  genome in each topology, since a bucket grown by pushing holds at most twice its length and three times while it
  moves.
- `MutationParameters` (from `[mutation]` and `[architecture_mutation]`) and `Mutator::propose`, which returns
  either `Proposal::Child` with its `MutationRecord` or `Proposal::Rejected` with every candidate's
  `RejectionReason`. Also `perturb` and `reflect_log_scale`.
- FL-032, mutation on another engine:
  - `Mutator::unmutated(parent, attempt, values)` appends the first candidate's parameters before step 2 to
    `values` (`ParameterValues`, the parent's dtype): the parent copied, or mapped onto the member step 1 chooses.
    It returns that member, and leaves `values` unchanged on an error.
  - `Mutator::propose_prepared(parent, attempt, child, quota, first)` is `propose`, with candidate 0's step 2
    taken from `first` (`Prepared`: the member, the mutated values, and the replaced and perturbed counts). The
    values and counts are taken as given; the traits, the no-op check, the seal and every later candidate are
    the mutator's own.

**Invariants.**
- The catalog is exactly §6.4's five rows, in order: `104 → 8 → 36` (1,164 parameters), `104 → 32 → 36` (4,548),
  `104 → 64 → 32 → 36` (9,988), `104 → 96 → 64 → 36` (18,628) and `104 → 128 → 96 → 36` (29,316). §6.4 calls them
  examples; this catalog version fixes them, and another membership is another catalog name. A member above the
  parameter cap stays listed, so identities never shift, but no genome may take it and no transition may target it.
- A genome is validated once, when sealed: the parameter count matches its member, every parameter is finite and
  within `±maximum_absolute_parameter`, `||a||₂ ≤ affinity_norm_limit`, `||χ||₂ ≤ motion_response_norm_limit`
  (both in F64, as `flife-engine` checks them), and the sensing scale lies in the admitted range. After that it
  never changes. `Genome` is not `Clone`; it is the live record whose charge is returned exactly once.
- Independence (§6.5, INV-13). Every genome has its own buffer, even when two have identical content. Readers hold
  `SharedParameters`, so a retired genome's parameters stay readable without a copy, and they count against
  observer budgets rather than the genome quota (§7.5).
- Weight dtype (§10.3, FL-030). `controller.canonical_weight_dtype` is `f32` (the reference profile) or `f16`
  (compact F16, "a distinct quantized evolutionary model"). The quota, its buffers and every genome of a run hold
  that one dtype; `Genome::parameters` gives them as `Weights` (`F32` or `F16` slices of `flife_core::binary16::F16`),
  and the controller widens each binary16 exactly to F32 and accumulates in F32 as for `f32`.
- Logical quota (§7.5, A.2). Every live genome is charged `P × b` bytes, its full canonical size at the run's
  weight dtype (`b` = 4 for `f32`, 2 for `f16`). Deduplication never lowers that charge. Candidate admission uses
  the logical size after its known deaths, tracked by exact genome identity. The charged byte and live counters
  retain those genomes until actual retirement; the allocated quota still covers old and new buffers together.
  Rolling back a newborn or an unsealed proposal cannot consume an old genome's credit. Publication consumes
  every staged retirement once and leaves no retirement metadata in the committed quota. Duplicate identities,
  wrong dtypes and retirement totals exceeding held charges are refused without changing charges. Both quotas
  are checked before allocation, a refusal changes nothing, and charged logical bytes never exceed allocated.
- Allocation is fallible. An unrepresentable or refused buffer is `AllocationFailed`, never an abort (INV-15).
- `fan-in-scaled-symmetric-v1`. A weight of fan-in `I` is `(2u − 1) √(3/I)` with `u = k 2^-52`, where `k` is the
  word's leading 52 bits. That is computed in F64 (`2u − 1` exact; `3/I` and `√` correctly rounded) and rounded
  once to the weight dtype (an F16 founder is never its F32 founder rounded again). Biases are zero. Each weight
  depends only on its own address's word.
- `overlap-plus-zero-output-v1` (same depth). The leading overlapping subnetwork is copied, biases and output biases
  included. An added neuron gets fan-in-scaled incoming weights from inherited inputs and a zero bias, and its
  outgoing weights are zero, so widening preserves the parent's function exactly. Shrinking keeps the leading
  neurons; it equals the parent with the dropped neurons' outgoing weights zeroed.
- `prefix-and-identity-bridge-v1` (depth change). The overlapping first affine map is copied, added first-layer
  neurons are initialized as above, and output biases are copied.
  - Deepening `h → (a, b)` inserts a rectangular identity bridge with zero bias. It joins first-layer neuron `j`
    to final neuron `j` only when `j` was inherited (`j < h`), and the old output weights from neuron `j` become
    those from final neuron `j`.
  - Flattening `(a, b) → h` discards the middle layer. The old output weights from final neuron `j` become those
    from neuron `j` when `j < min(a, b)`.
  - Every other output weight is zero. Neither map preserves the function, since `tanh` is not an identity.
- Zeroing an added neuron's outgoing influence takes precedence over every other entry, the bridge included.
  This reading of A.3 item 6 ("initialize missing first-layer neurons as above") is a decision of this crate.
- A map writes every child value explicitly, and requests words only for added neurons' incoming weights from
  inherited inputs, in ascending address order.
- Founders (FL-010).
  - The default member.
  - Weight `(layer, output, input)` from word 0 of `(founders, organism, 0, lane (0, weight, neuron), 0)`;
    zero biases.
  - An affinity normalized from 32 Box–Muller normals to the sphere of radius `min(1, affinity_norm_limit)`.
  - A motion response normalized from 33 normals to radius `motion_response_norm_limit`.
  - The configured initial sensing scale.
  - Pair `j` of lane `(0, kind, j)` gives components `2j` and `2j + 1`.
- Mutation (FL-010). Every word of candidate `c` is addressed `(mutation, parent organism, tick, lane (c, kind,
  index), draw)`. An operational retry of a tick repeats its proposals, a later tick draws fresh ones, and no two
  candidates share a word. Within a candidate, in A.3 item 4's order:
  1. Topology. Word 0 of lane `(c, topology, 0)` decides against `probability_per_birth` (zero when architecture
     mutation is disabled), and word 1 chooses uniformly among the other admitted members. The map's added
     weights take lane `(c, map weight, neuron)`.
  2. Parameters, named by their neuron in the child's topology. Draw 0 of lane `(c, weight or bias, neuron)`
     works as follows:
     - word 0 against `replacement_probability` replaces the value with the initializer of word 1, at the
       layer's fan-in;
     - otherwise word 2 against `weight_probability` perturbs it by `weight_standard_deviation` times the
       Box–Muller cosine of draw 1.
     The arithmetic is F64 from the parent widened exactly, rounded once to the weight dtype with ties to even.
     Biases follow the same rule.
  3. Traits.
     - The affinity adds `chemistry_standard_deviation` normals and renormalizes.
     - The motion response adds the same deviation and projects radially into its ball when outside it.
     - The sensing scale adds `sensing_log_scale_standard_deviation` times a normal to its natural log, reflects
       at the log bounds, and is kept within the range against the last bit of `exp`.
     - An operator whose rate or deviation is zero changes nothing, bit for bit.
  - A candidate with a nonfinite, out-of-bound or zero-norm value (any `NumericalInvalid`) is rejected, never
    reinterpreted. Under `reject_effective_noop`, a candidate equal to its parent bit for bit is rejected too.
  - Each rejected candidate's buffer is abandoned at once. A birth whose candidates are all rejected leaves the
    quota exactly as it was.
  - A quota or allocation refusal is returned as an error, not as a mutation outcome.
  - Only the controller (topology, weights, biases), the affinity, the motion response and the sensing scale are
    heritable. Every fixed coefficient lives in the configuration, not in the genome (§7.1).

**Refusal cases.**
- A default topology that is not a member, or is above the cap. Another catalog, inheritance map or depth-change
  map (`UnknownAlgorithm`).
- A member above the parameter cap, or a quota that cannot cover a genome (`BudgetExhausted`, with what was
  required and what was available). Quotas out of order. The budget is named by `LOGICAL_GENOME_BYTES` or
  `ALLOCATED_GENOME_BYTES`, so the birth transaction can tell a fixed logical shortfall (a pause) from a host
  allocation limit (an error).
- An unrepresentable or host-refused buffer (`AllocationFailed`).
- A parameter or trait outside its bound, a nonfinite value, or a sensing scale out of range. Nonpositive or
  nonfinite bounds.
- Releasing a charge the quota does not hold (`StateConflict`).
- A buffer of the wrong length, a zero fan-in, or a depth change other than one-to-two or two-to-one.
- Mutation parameters with a probability outside `[0, 1]`, a negative or nonfinite deviation, a candidate count
  outside `1..=8`, or a strict no-op rule with no operator able to change a genome. Another target selection or
  exhausted-proposals policy (`UnknownAlgorithm`).
- A log-scale step that cannot be reflected into range, or a nonpositive scale.
- A prepared first candidate of another member than step 1 chooses (`StateConflict`), or whose values are not that
  member's in the parent's dtype (`LayoutMismatch`), with nothing charged. Values of another dtype than the
  parent's for `unmutated` (`LayoutMismatch`).

**Determinism.** Pure functions of their inputs, in fixed (layer, output, input) order, using only IEEE-754
arithmetic, the correctly rounded `sqrt` and `flife_core::numerics`. No hash maps. Every draw is a semantic block,
so results never depend on evaluation order, worker or quota state.

**Independent tests.** `tests/genomes.rs`. Each directed transition is checked against an expectation the map does
not compute:
- The catalog: §6.4's counts in order, `find`, the default, four targets per member, and a cap that lists but does
  not admit the largest member.
- Logical quota:
  - members' charges of 4,656 to 117,264 bytes;
  - A.2's arithmetic: 16,384 genomes of 29,316 parameters need 1,832.25 MiB, above the 1 GiB quota; 9,156 fit,
    and 26,875 of the default;
  - a quota one byte short of a fourth large genome, which refuses it with the exact shortfall and changes
    nothing, still admits a small one, and readmits after a release.
- Allocation refusals: the allocated quota binding alone, the parameter cap refused before allocating, an
  unrepresentable buffer as `AllocationFailed`, and a foreign charge refused.
- The initializer: edge words against independently computed F32 bits; one word per weight (9,856 for the default)
  in ascending address order; zero biases; the bound; variance `1/I` to within sampling error; order independence.
- All 20 directed transitions, classified as 4 widenings, 4 shrinkings, 6 deepenings and 6 flattenings, each mapped
  into a child buffer prefilled with NaN:
  - widenings reproduce the parent's outputs exactly over 16 inputs, and draw exactly `added × inherited` words;
  - shrinkings match the parent by index and equal the pruned parent exactly, but not the parent;
  - deepenings and flattenings match the declared map entry by entry and an F64 evaluation of it within `1e-5`;
  - C.16 through the map: `tanh(1) = 0x3f42f7d6` becomes `tanh(tanh(1)) = 0x3f245b18`.
- Sealing: an out-of-bound parameter returned unsealed and its charge abandoned; identical founders as two buffers
  and two charges; a mapped child recording its parent and reproducing the parent's outputs; readers keeping a
  retired genome's parameters; and every charge returned.
- Trait bounds and limit validation.

A manual mutation check during FL-009 planted two map bugs: a bridge that also joins added neurons, and added
neurons that keep their outgoing weights. These tests caught each of them.

`tests/mutation.rs` (FL-010). The full-path fixtures take their expected bits from an oracle that uses NumPy
2.5.4's `Philox`, Python `Decimal` and `numpy.float32`, and imports no FrankenLife or FrankenNumPy code.
- Founders:
  - the same content in forward and reverse order;
  - a founder weight pinned to the oracle's `0xbb83c278`;
  - zero biases, distinct organisms and seeds, and unit or limit norms;
  - isotropic affinity moments over 512 founders.
- Zero rates give a bit-identical child that records its parent in a new buffer.
- Each operator alone changes only its own heritable component:
  - perturbation changes every parameter;
  - replacement equals the initializer of each parameter's own word 1;
  - chemistry changes affinity and motion response within their norms;
  - sensing changes only the scale, within range;
  - a topology change equals the declared map with its own lanes.
- The same children in forward, reverse, interleaved and four-worker order. A retry of a tick repeats its child,
  and a later tick or another seed changes it.
- C.16: a parent whose every perturbation rounds back to it in F32. Exactly 8, 3 or 1 candidates are tried, all
  rejected as effective no-ops in order, and the quota is unchanged. Without the strict rule the same proposal is
  an exact clone.
- Out-of-bound candidates are rejected with `NumericalInvalid` and nothing is charged. A child accepted after
  earlier rejections records them in order, and a retry repeats it.
- Canonical rounding:
  - ties to even;
  - a replaced weight `0xbe2c8834`, a replaced bias `0xbd3628c2` and a perturbed weight `0x3e81b044`, all from the
    oracle.
- Compact F16 (FL-030):
  - binary16 ties to even at 1 and 1 + 2^-10, and a subnormal result;
  - the same full paths in F16 give `0xb164`, `0xa9b1` and `0x340e`, `numpy.float16` of the same F64 values;
  - C.16 in F16: a step of 1e-6 × N changes an F32 parent of 0.5 but rounds back to an F16 one, so all eight
    F16 candidates are effective no-ops and nothing is charged.
  - §24.2's mutation fidelity, `f16_mutation_fidelity_under_appendix_a_rates`. Appendix A's rates apply, with
    topology changes off. 256 founders are each drawn once and rounded to F32 and to binary16, and each has 32
    children by the same attempts. Both dtypes draw the same selections and steps. The 3,050 children with no
    replaced parameter carry 61,067 perturbations:
    - F16 changes no parameter that F32 leaves.
    - F16 loses 77 of the perturbations (0.126%) whose step rounds back to the binary16 parent. A N(0, 0.02) step
      within half a binary16 step of each parent value predicts 84.8, and the count must lie within five
      standard deviations of that.
    - The kept steps differ from F32's by 1.236e-3 of the deviation (rms), and round-to-nearest predicts 1.232e-3.
      The test requires agreement within 5%.
    - Every candidate's traits change (the affinity and motion response are perturbed on every birth), so the
      strict no-op rule rejects no candidate in either dtype.

    Planted mutants: rounding the steps toward zero (the rms doubles) and a binary16 grid one bit coarser (the
    losses double) are each caught.
- Topology targets are uniform among the other admitted members (400 attempts, five standard deviations), with a
  capped member never chosen.
- Perturbation and replacement counts over 200 children of Appendix A's rates lie within five standard
  deviations of their binomial means, and the perturbations have unit variance in units of 0.02.
- Log-scale reflection at both bounds, repeated reflection, a one-scale range, and refusals.
- Rates read from Appendix A, every invalid rate refused, and architecture mutation switched off.
- FL-032, in F32 and F16:
  - with every parameter operator off and topology changes at 0.5, `unmutated` is the reference child (member
    and bits) of 160 attempts per dtype, both copied and mapped, and a second call appends after the first;
  - `propose_prepared` with the reference's own candidate 0 gives the reference's child, record and quota for
    every attempt whose candidate 0 was accepted (more than 90 per dtype, some mapped);
  - a prepared value one ulp off and counts of 7 and 9 are taken as given;
  - another member, and for an F32 and an F16 parent one value short and the other dtype, are refused with
    nothing charged;
  - an unmutated candidate 0 under the strict no-op rule is rejected, and candidate 1 is the mutator's own.

Five planted mutation bugs were each caught by these tests:
- the candidate index left out of parameter lanes;
- Box–Muller from the wrong draw;
- a no-op buffer not abandoned;
- the sine component taken instead of the cosine;
- the wrong stream.

**Validity domain.** `dense-104-36-catalog-v1` with `overlap-plus-zero-output-v1`, `prefix-and-identity-bridge-v1`,
F32 or binary16 canonical weights and `independent-dense-mlp-v1` controllers, with traits for the 32-channel field
of `field-ecology-v1`.

**Known gaps.**
- The birth transaction is FL-011. It owns energy and cooldown preservation on a rejected birth, the identity of
  the child, and storing the `MutationRecord` with the child's provenance.
- The strict-distinct profile's choice of a representable neighbouring value (C.16) is not implemented in either
  dtype. In F16 it matters more: a step below half a binary16 step is a no-op far more often than in F32. Under
  Appendix A's rates that is 0.13% of perturbations, and no whole candidate (see the tests above). §24.2's long-run
  ecological comparison of F16 and F32 runs is not made.
- A strict globally unique benchmark's content-hash check at birth (§7.3) is not implemented. Parent-relative
  nonidentity is.
- `MAXIMUM_CANDIDATES` is §7.3's eight. Device paths must reuse the same addresses (FL-032).
- Genomes are separate immutable heap buffers, the canonical genotype. §9.2 asks for the weights in packed slabs
  by topology; FL-026 gives each genome a generation-tagged arena slot, and the packed slabs are the backends'
  execution copies in per-topology shards (`flife-backend-cpu`, `flife-backend-metal`), not the host's canonical
  store. A store with an identity map, epoch-aware reclamation and checkpointed genome identity belongs to the tick
  and the store (FL-013, FL-014).
- Pausing on quota pressure (§7.5) belongs to the birth transaction. FL-011's `flife_engine::resolve_births`
  turns a logical refusal into a `CapacityShortfall` and rolls back; FL-013 pauses the tick on it. Exhibition-mode
  birth rejection has no registered name yet. This crate reports the refusal.
- A backend-compatible materialization of each transition (C.16) is FL-025 and FL-030.
