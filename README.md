# FrankenLife

<div align="center">

[![Status](https://img.shields.io/badge/status-headless%20world%20%2B%20session%20%2B%20CLI%20%2B%20live%20native%20Studio-orange)](#honest-status)
[![Runtime](https://img.shields.io/badge/runtime-asupersync-6f42c1)](#the-stack)
[![Core](https://img.shields.io/badge/core-Rust%202024%20%C2%B7%20forbid%28unsafe%29-b7410e)](#architecture)
[![Animation](https://img.shields.io/badge/animation-FrankenManim-1f6feb)](#the-stack)
[![Plan](https://img.shields.io/badge/plan-58%20work%20items%20%C2%B7%2011%20gates-2ea44f)](COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md)
[![License](https://img.shields.io/badge/license-MIT%20%2B%20AI%20rider-yellow)](LICENSE)

</div>

**FrankenLife is a real-time artificial-life laboratory in memory-safe Rust. Hundreds of thousands of organisms,
each carrying its own heritable neural network and chemistry, feed, signal, move, split and die through one shared
energy field. You can watch, pause, inspect, perturb, branch and record them while they evolve.**

The intended look is a dark microscope: luminous particles, filaments, hollow boundaries, dense colonies, vortices
and shifting ecological fronts. None of those shapes is painted. They have to come out of an ecology with finite
energy, genuine inheritance and an energy ledger that balances on every tick. The live world, its scientific
history and its animation are three views of the same committed state.

- **Every organism has its own weights.** Organisms with the same topology share a kernel and a memory layout,
  never a parameter.
- **Organisms interact only through the field.** There are no pairwise attraction tables, collision forces or
  global reward functions in the baseline.
- **Signals cannot counterfeit food.** A field cell holds spendable energy `e` and a 32-component signed chemical
  signature `m` with `‖m‖₂ ≤ e`. Opposite signals can cancel each other's chemistry without destroying or
  creating energy.
- **Nothing is trained by gradient.** Weights start random and change only through inherited mutation.
- **FrankenManim is the animation system.** It owns the camera, overlays, timeline and export. The world enters
  the scene as a few bulk primitives, not as 400,000 scene objects.

> **Inspiration, not a port.** The visual and mechanical target comes from screenshots of Fraser Price's
> Neural-Kimchi-4B and its description: about 400,000 particles, each with a distinct untrained, randomly mutated
> network of roughly 10,000 parameters, interacting only through a 1,000 × 1,000 × 32 field. The screenshots do
> not give the equations. FrankenLife is therefore an original, explicit rule set (**FieldEcologyV1**, extended
> modularly by **FieldEcologyV2**, **FieldEcologyV3** and **FieldEcologyV4**) built from the described primitives. It is not affiliated with that project
> and claims no numerical parity with it.

---

## Honest status

**The design is written down and has been through an independent mathematical, systems and integration audit
(plan v0.2). The code so far is foundations: the FL-001 stack probes, the FL-002 core contracts, the FL-003
field buffers, the FL-004 field transport and sources, the FL-005 uptake and energy ledger, the FL-006
organism-phase operators (chemistry, maintenance and motion), the FL-007 sensor/action ABI with its density
pyramid, the FL-008 scalar reference controller, the FL-009 immutable genomes and topology catalog, the
FL-010 semantic random addressing with founders and bounded mutation, the FL-011 paid emission and birth
transaction, the FL-012 death, recycling and live organism store, and the FL-013 ordered candidate tick with
epoch publication. A small headless ecology now runs, breeds, mutates, emits and dies with its energy ledger
closed every tick. FL-014 puts it behind an Asupersync session owner that admits commands with idempotent
identities and exact effective ticks. FL-015 adds the first real preset: a 4,096-organism, 128 × 128 reference
world, and a `flife run` smoke run through the session. Within 1,024 ticks it reads births, deaths, paid emission
and heritable variation from raw state. FL-017 adds immutable compact render epochs, which the session publishes
at every committed boundary. A viewer that retains them skips frames, never ticks or births. FL-018 draws the
live world on screen: `flife-studio` shows the 4,096-organism preset in a native Metal window as one FrankenManim
particle cloud. Its real pointer, key, scroll, focus and resize events run, pause and step the session, and a closed
Studio's world is bit-identical to the same world stepped directly. FL-030's first part evaluates every due
controller on the Mac's GPU in one fused Metal dispatch, bit for bit the CPU reference's, and `run`, `render` and the
Studio use it by default (`--controllers auto`). FL-028 puts every device buffer under one Metal owner: typed
buffers, read and write leases that exclude each other, commands that hold what they bind until the GPU reports
completion, and retirement that frees nothing still in use. FL-029 lets the owner submit several ordered kernels as
one command: one command buffer, checked and held as a unit, whose receipt gives the epochs written, the kernels run
and the GPU time. FL-031's first part runs phase 2 (transport, decay and the external sources) on Metal in software
binary64, bit for bit the CPU reference's, through a field backend port in the engine. Its second part does the
same for phase 3: the sensor pyramid and every organism's sample, value and gradients at its sensing scale, through
a sensor backend port. Its last part does it for phase 5: every organism's demand, and every cell's grants under
`cell-quantum-largest-remainder-v1`, contended cells included, through an uptake backend port. At the preset's scale
none is faster than the CPU yet (the sampler is 0.98× on one worker and 0.80× beside the Metal controllers on
sixteen; uptake 0.95× and 0.90×), so none is on by default: the measured frontier is in the Metal crate's contract. FL-027 groups uptake, deposit and per-organism packets with a bounded stable counting sort, not a
comparison sort: linear however organisms crowd, with scratch declared from the population maximum, in the same
cell-then-identity order, so the world is bit-identical. FL-019 adds seven colour mappings (lineage, energy, generation,
motion, topology, chemical affinity, lineage lit by energy), a raw look and density rendering, switched live in the Studio and chosen for `flife render`; the Studio's overlay
draws the shown mapping's colour key, each swatch in the colour its label maps to.
FL-016 encodes a whole session, world and command book, as one sealed, chunked checkpoint (Appendix B.2). A
world restored off phase, with newborns or after deaths publishes every later tick exactly as the uninterrupted
one, pending commands apply once, and damaged checkpoints are refused by name. FL-035's `flife-store` publishes
checkpoints atomically, storing each distinct chunk once by its SHA-256. A process killed after any step of a
publication, a cancellation, a refused write and damaged bytes all leave the last valid checkpoint recoverable,
and retention keeps the newest valid ones. FL-036 adds the run catalog and command journal, one FrankenSQLite
database. A `write-ahead-before-apply` session answers an acceptance or cancellation only once the journal holds
it, and holds a boundary until the records due there are durable while its control lane stays live. A process
killed at each point of an energy brush's life recovers from the journal and applies the brush exactly once.
FL-037 keeps a run in a directory: `flife run --run-dir DIR` writes its configuration, journals its commands
(`--inject TICK:X,Y:AMOUNT`), and checkpoints at the configured interval, without changing the run. `flife resume
DIR --until T` continues it from its newest checkpoint that restores. A run SIGKILLed part way, or whose newest
checkpoint is damaged, resumes to exactly the uninterrupted run's world and final checkpoint bytes, across
controller phases, cooldowns, newborns and commands still in the future.
FL-038 bounds a checkpoint's memory. `pause-and-stream` streams the committed world into the store a 1 MiB page at
a time: the preset's 160.7 MiB checkpoint peaks at about 1 MiB of heap, where encoding it whole peaked at 421.5 MiB.
`bounded-background` lets the run step on while a writer drains at most `checkpoint_retained_bytes` of pages. Both
store byte-identical checkpoints, and a run whose memory cannot hold a checkpoint is refused before it starts.
FL-043 (first slice) admits a run's peak memory before it starts. `flife run`, `resume` and `render` add up the
genome quota, the world's state, fields and tick scratch (reserved for the population's capacity, so they never
grow while it steps), a step's births, observers, checkpoints and a declared reserve against
`maximum_total_bytes`, and refuse the run before creating anything if those do not fit. The preset admits at
1,375.7 MiB of its 2,048. What is left is the controller backend's budget: a parameter shard that would not fit is
not made and its organisms are evaluated on the reference, so a small budget slows a run and never changes its
digest. The second slice admits observers: `flife render` charges its feed, its view's buffers, one frame's
FrankenManim job (compiled within a preparation limit) and the frames being encoded, and encodes fewer frames at
once before it refuses a render. The Studio is admitted before its controller backend is installed, with its feed,
view, frame upload and device surfaces, and its backend gets the bounded remainder instead of an unbounded budget.
FL-039 branches a run: `flife branch PARENT DIR --at T` starts a new session from the parent's checkpoint at
tick T, a control branch, or an intervention branch with `--inject` brushes or `--remove` removals of its own
(`--remove TICK:X,Y:RADIUS:DISPOSITION` takes out every organism in a disk, its energy removed, dissipated or
recycled; `flife run` takes it too). `--inject-material TICK:X,Y:AMOUNT:K=V,…` is the material brush: declared
energy into one cell carrying a signed chemical composition, a direction of norm at most one, so it can never
write composition the cell's energy cannot hold. `--introduce TICK:X,Y:COUNT:ENERGY` is seeded introduction: COUNT
new organisms, each endowed with ENERGY, enter one cell at the end of the tick, each drawn exactly as a founder
with its identity would be and founding its own lineage, all or none under the population cap. The branch links
the parent's verified chunk files instead of copying them and writes only its command closure. Its journal
starts with the history it inherited. A control branch resumes to exactly the parent's uninterrupted world,
while its intervention sibling matches it until its brush applies and differs after.
`--clone TICK:DONOR:X,Y:COUNT:ENERGY` introduces exact copies of a chosen organism's immutable genome.
It is available on `run`, `branch`, `resume`, and `step`. DONOR is a stable organism identity resolved
at the requested boundary; each copy gets independently charged genome storage, a new founder lineage,
fresh controller state, and the declared external energy endowment. If the donor is already absent or
the complete batch cannot fit, the command introduces nothing and reports zero applied energy. The
donor may die during the target tick because its committed boundary genome is the template. The command
journal, checkpoints, command listings, and recorded timelines preserve the donor identity and exact payload.
In the Studio, select an organism, press **K**, and click a destination cell to schedule clones at the
next open boundary. The preview shows the donor, destination, clone count and external energy.
Use **-** and **=** to halve or double the cloning count from 1 to 64 (initially 8); it is independent
of the seeded-introduction brush. Each click retains the donor and count chosen then. Without a
selection the preview asks for a donor and no command is submitted. Press K again to return to selection;
dragging still pans, and a paused world applies the command when stepped or resumed.
FL-040 adds metrics to `flife run` and `flife resume`: `--metrics-every M` folds every published tick's report
into a tracker that checks every identity as it goes, and prints a record every M ticks. The complete figures are
births, deaths, lifespans, mutation acceptance, energy flows, uptake contention, the architecture distribution and
lineage diversity. Motility, clustering and resource concentration are sampled from the render epoch, and the
start record declares which figures are which.
FL-041 runs experiments: `flife experiment SPEC --out DIR` runs a control and its conditions (eight named ablations,
overrides, a parameter sweep) over discovery and held-out seeds. It catalogs every run in FrankenSQLite whether it
reached its tick, died out, paused or was refused, keeps each run's records and Appendix B.1 manifest, and reports
each condition against the control as an effect over k of n paired seeds with an exact sign-flip p-value. A
selection rule sees only the discovery runs. The report is the same bytes at any worker count, and after a kill and
a continuation. Run records stream through a fixed 64 KiB buffer with incremental SHA-256, so the
recording buffer does not grow with simulation duration. A complete file is synced and published before
its catalog row; serialization or storage errors stop the job without cataloging a false result.
For endpoint comparisons, a specification can declare `extra_measures = ["nutrient_energy", "trail_energy"]`
at its top level. Those complete final-world observations also support discovery selection and `flife analyze`,
including experiments with `metrics_every = 0`. The existing default measure list and experiment identities
remain unchanged when the option is omitted.

Experiment conditions can also start from a discovered colony. Add a
`[conditions.transplant]` table to each transplanted condition; its package path is relative
to the experiment specification. For example, these conditions compare a whole colony with
the same organisms in the host's unchanged field:

```toml
[[conditions]]
name = "whole-colony"
[conditions.transplant]
package = "../discovery/package"
at = [16.0, 16.0]
contents = "whole"

[[conditions]]
name = "organisms-only"
[conditions.transplant]
package = "../discovery/package"
at = [16.0, 16.0]
contents = "organisms"
```

Set the specification's `control = "whole-colony"`, and provide the usual base configuration,
ticks, discovery seeds and held-out seeds. Use `contents = "field"` for an environment-only
condition, or omit the transplant table for a fresh-host control. Configuration overrides,
ablations and scheduled interventions still apply to each condition.
Each host uses its assigned seed while the evolved donor package stays fixed. Package contents,
crop geometry, placement and component selection enter the experiment identity; moving a package
does not change that identity. Every job authenticates its donor again, and a changed or incompatible
package is recorded as a failed run rather than silently substituting fresh founders. The ordinary
paired reports, trajectory comparisons, shard imports and discovery/held-out selection apply.
Choose concurrency with `--parallel`. The aggregate `--memory-budget-bytes` option is currently
refused for pending transplanted jobs because a host reservation cannot bound donor restoration;
the ordinary per-world and transplant admission still applies.

Add `--retain-worlds` to keep each completed experiment population as an ordinary saved run for
`inspect`, `resume`, `branch`, `render` and `discover`. The command emits an `experiment-world` record with its
relative run directory and exact final checkpoint. That checkpoint is pinned so continuing the population does
not replace the experiment's original result. Retention is opt-in and requires
`persistence.preserve_pinned_discoveries = true`; default reports and records-only storage are unchanged.
Interrupted jobs restart from founding in a new attempt directory, preserving partial attempts. Import a
completed set of shards with the same specification to keep their records and independently writable
worlds. The destination restores each pinned experiment ending and its command history, even if the
shard has since advanced. For example, for a first-attempt run whose reported ending was tick 512, run

```sh
flife experiment experiments/perturbation-recovery/spec.toml --out collected --import shard-a --import shard-b --report-only
flife branch collected/runs/world-000001-000001 follow-up --at 512
```

Use the run directory and tick from the chosen `experiment-world` record for other endings.
Retained transplanted runs include a founding checkpoint after their scheduled commands are
admitted, even with final-only checkpointing. They resume from their own colony state without
the original donor package; loss of every usable checkpoint is an explicit refusal.

`frozen-decisions` tests responses to changing inputs: each organism keeps the raw action outputs from its
first evaluation for its lifetime. Controllers still evaluate and pay their normal costs; recurrent state keeps
evolving, and every newborn gets its own first evaluation. Use `ablation = "frozen-decisions"` on a condition
with a `field-ecology-v1` or `field-ecology-v2` base. This differs from `fixed-controller`, which keeps inherited
weights fixed while decisions continue to respond. Contact, inhibition and sorting models retain their
mechanics when selecting the existing `chemistry-only` or `fresh-offspring` controls. Unsupported combinations
are refused explicitly, including fixed inheritance on models that draw fresh founder genomes for offspring.
`shuffled-inheritance` tests genomic inheritance while preserving each tick's newborn genome distribution:
normal births and mutations run first, then the admitted newborns exchange complete genomes in a deterministic
single-cycle permutation. Each cohort keeps exactly the same genomes, topology counts and birth costs. Genetic
donors are recorded separately from reproductive parents; lineage and non-genetic newborn state stay with the
reproductive parent. A tick with one newborn leaves its genome unchanged. The `shuffled_births` tally and result
measure count actual cross-parent assignments (omitted zeros mean zero), so an inactive control stays visible.
Use `ablation = "shuffled-inheritance"` with a `field-ecology-v1` or `field-ecology-v2` base.
Conditions can also declare ordered `[[conditions.interventions]]` tables to schedule injuries, field energy or
material, source chemistry changes, founder introductions, and chosen-genome clones. Each table names `kind`,
`tick` and its payload. Protocols run through the same session commands as the CLI, are validated before any
job starts, and are part of experiment identity and pooled-analysis compatibility. Manifests retain both the
declared schedule and actual command outcomes, including applied-zero introductions.
[`experiments/perturbation-recovery/spec.toml`](experiments/perturbation-recovery/spec.toml) is a complete
four-arm injury-and-rescue design; its [guide](experiments/perturbation-recovery/README.md) explains the controls
and how to run it. It contains no claimed experimental results.
`flife trajectories DIR` reads those experiments' recorded metrics to compare recovery over time:
population, field and organism energy, live lineages and lineage entropy at the committed ticks actually
observed. It streams paired differences with missing and undefined seeds explicitly listed, keeps earlier
observations from runs that later stopped, and verifies record hashes and schemas before output.
Select `--measure mean_speed,organism_morisita,field_gini` to follow motility, clustering and resource
concentration through the same interventions; each diagnostic declares its sampled basis.
Select `--measure nutrient_energy,trail_energy` for complete carrier holdings through depletion and recovery.
An unavailable trail carrier is undefined; an enabled empty carrier is a measured zero.
FL-042 saves discoveries: `flife discover DIR BUNDLE --at T --region X,Y,R --description TEXT` (or `--lineage L`)
writes a bundle with the run/checkpoint reference, the selection measured in the committed world, a thumbnail framed
on the region, the presentation settings and the description. It also writes the full-world export `world/`, a
control branch of the checkpoint that `flife resume` continues to exactly the source run's state. The run's store
pins the checkpoint, so its retention keeps it while `preserve_pinned_discoveries` holds. A region discovery also
writes §14.5's second export, the local transplant package `package/`: the disk's organisms and field cells and
nothing else, its declared boundary (`exterior = "host"`) and its energy endowment, verified before use. It is not a
run. `flife transplant PACKAGE DIR --config HOST --at X,Y` grafts it into a host founded from another
configuration (moved by whole cells; the host's founders under it displaced; the package's organisms entering as
founders, kin kept as kin) and makes the grafted world a new run's founding checkpoint, which `flife resume`
continues. Its memory is admitted as a run's is, with the package's world and the graft's working copy charged
beside the host's. Grafting into a running world is not built.

Use `--contents organisms` to transfer only the colony's organisms while preserving the host field,
or `--contents field` to transfer only its local field while preserving every host organism and genome.
The default, `--contents whole`, transfers both. These controls let an experiment distinguish the
contribution of evolved organisms from the contribution of their surrounding chemical environment.
Only selected components are displaced or added, and the record reports their actual energy endowment.
The chosen contents are bound to the transplant's session identity and retained in provenance after resume.
Field-only transfers require compatible field layouts and cell sizes but do not consume organism or genome
quota; organism-only transfers require compatible genomes and controllers and use the host's cell size
for placement. Both modes retain the ordinary package verification and memory admission.

`flife capabilities` reports what this machine and build can run by running it. Each controller route (`cpu`,
`torch`, `metal`) steps the reference preset and is compared with the world every qualified host reaches. A route
that deferred all its work to the reference is reported idle, not verified. The report also gives the memory
admission, the host, and whether `flife render --video`'s encoder (ffmpeg with libx264) is there, each with its
reason when refused. `flife render --video` now checks that encoder before its first frame. Its video is
converted to BT.709 limited range, as the Studio export's is, and tagged as such. Before, ffmpeg's default
converted it with BT.601 and tagged no matrix, so players showed it in shifted colours.
`flife render --run-dir DIR` renders a run directory (a run, a branch or a transplant) from where `flife resume`
would continue it: the newest checkpoint that restores, with a write-ahead run's journal replayed past it. The run's
pending commands apply at their ticks, and the saved checkpoints and logical catalog contents are unchanged.
Add `--at TICK` to render an exact historical tick and the interval after it. Recovery starts at the newest
restorable checkpoint at or before that tick, then replays the complete known command history; commands accepted
later than that checkpoint and recorded cancellations retain their original timing. Write-ahead runs use their
journal; volatile runs use the newest restorable checkpoint's book. An ordinary founded run can reconstruct from
tick 0 if earlier checkpoints were retained away, but a branch or transplant requires a suitable saved state.
An evolved world can therefore be watched from an earlier interval without changing where its next resume starts.
To share a playable recording, add `--recording` and use a new output directory. For example,
`flife render --run-dir DIR --at 120 --ticks 128 --every 4 --out clip --recording` writes the sampled PNGs
and a manifest with their SHA-256 digests, absolute ticks, camera settings and checkpoint provenance.
The manifest also lists commands whose results were published during the clip, including between sampled frames.
Each entry records the original intervention, command ID, energy moved, application tick and publication tick.
Open the offline package’s `recording.html` and select `clip` to play or inspect the frames.
FL-020 gives the Studio a camera (zoom about the pointer, pan across the seams, reset) and selection by stable
identity. FL-021 reads a selected organism back from the session as a bounded snapshot at its committed boundary,
printed as an `inspected` record and drawn under the overlay's lines (its energy, age, motion, controller and held
output), read again once a second while the world runs. Once the world has stepped while it is selected, the
snapshot also carries what the organism sensed, exactly as its controller read it, and the hidden activations
that produced the output it holds, recomputed on the reference and checked against it bit for bit. FL-022 gives it energy, removal, material
and introduction brushes: a click becomes a world-space command the session applies at its next open boundary, reported with
the tick it applied at and the energy it moved; the host's brush path has not been run in a window here.**

**Modular `field-ecology-v2` (M6 extension) & Cinema export:** `V2-01`–`V2-17` are implemented and verified end-to-end: a 21-slug modular feature registry (`flife --list-features`), two default-on `320×320` F16 showcase presets (`presets/morphogenesis-tissue-v2.toml` Bundle A, `inv08_pure_field = false`, `108/40/44/33`; `presets/supercolony-v2.toml` Bundle B, `inv08_pure_field = true`, `108/40/40/34`) with founding-only CLI overrides (`--disable`, `--enable`, `--v1-compat`, refused on `resume`, `step`, and `render --run-dir` per `INV-14`), four pure read-only (`INV-09`) `V2-16` visual mappings (`cell-state-v1`, `polarity-v1`, `trail-carrier`, `vascular-conductance`; Studio keys `8`, `9`, `C`), and 1080p/4K Cinema export options (`FL-050`: `--export-size`, `--export-every-ticks`, `--export-camera`). Every `field-ecology-v1*` configuration leaves `[v2]` absent so v1 hashes and checkpoints remain byte-identical. **Observed (`V2-17`, 2026-11-24):** All 4 E2E suites in `crates/flife-cli/tests/v2_presets.rs` pass (including all 21 features composed simultaneously at `112/44/48/34`, Reference/Torch/Apple M5 Ultra Metal F16 bit-exact with `0` alignment deferrals, and leave-one-out toggles across all 21 slugs), and `104 / 104` full `320×320` 2,048-tick Stage-2 runs (Discovery `[42, 43]` + Held-Out `[101, 102]`) completed with `0` faults, `0` extinctions, `0` refused births, and max `|INV-03| = 7.17e-9`. Full Four-Claims findings (wins and honest residuals) are published in [`experiments/v2-emergence/README.md`](experiments/v2-emergence/README.md) alongside Stage-1 quickies in [`experiments/v2-quickies/README.md`](experiments/v2-quickies/README.md).

| Question | Answer |
|---|---|
| Is there a design? | **Yes.** [`COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md`](COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md) (about 2,400 lines, §1–§28 plus Appendices A–E) covers the equations, the tick, data layout, accelerator design, the runtime protocol, rendering, checkpoints, 15 invariants, 11 gates, a complete starter configuration and 17 hand-computable fixtures. Its statements are labelled **Observed**, **Derived**, **Target** or **Hypothesis**; anything unlabelled is a proposed design |
| Is there code? | **Foundations and a headless tick.** `crates/flife-probes` (FL-001) qualifies the pinned dependency closure. `crates/flife-core` (FL-002) defines identities, integer clocks, units, errors, the named-algorithm registry, the validated Appendix A configuration and its canonical hashes. `crates/flife-field` (FL-003, FL-004) holds the field as 33 typed F32 planes on a periodic grid, with a FrankenNumPy-checked layout descriptor, checked buffer limits, the configured initial field and the INV-01/INV-02 checks. It also runs phase 2 of the tick: positive five-point transport with CFL subcycling, exponential decay and normalized Gaussian source deposits, reporting the field's ledger terms. FL-005 adds local uptake: a two-pass demand/grant resolver that grants whole F32 quanta of each cell, so no cell is ever overdrawn and the field loses exactly what is granted. It also adds the energy ledger in `flife-core`, which closes every tick against a declared residual budget and refuses unrecorded changes between ticks. `crates/flife-engine` (FL-006) settles one organism's tick: bounded-affinity chemistry evaluated on each granted cell packet with toxicity clipped to what the organism holds, maintenance from canonical model work, and affordable motion with drag integrated through a stable `expm1`. Its elementary functions (`exp`, `expm1`, `tanh`, sigmoid, `log2`) are host-independent and within 1–2 ulp of correctly rounded. `crates/flife-neural` (FL-007) turns a sample of the field's density pyramid into the controller's 104 inputs (energy and composition, their saturated gradients, and five intrinsic inputs), and decodes 36 linear outputs into a reproduction probability, a child share and an emission proposal, applying sigmoid exactly once. A uniform field reads identically at every scale. Between the two, FL-008's scalar reference controller evaluates each organism's own dense `tanh` network with a linear output layer, accumulating in F32 in a declared order; hand-set networks pin its outputs bit for bit. `crates/flife-genome` (FL-009) holds each organism's own immutable genome: its catalog topology (the five §6.4 dense networks, under the parameter cap), its F32 parameters and its bounded traits. Every genome is charged its full logical size against a fixed quota, allocation is checked before anything is reserved and refused rather than aborted, and topology changes go through the declared width and depth maps, so a widened child computes exactly what its parent did. FL-010 names every random word by what it is for: a NumPy-exact Philox block keyed by the world seed and a stream, at a counter of stable entity, tick or ordinal, lane and draw, so no result depends on worker or evaluation order. Founders, mutation proposals and source chemistry, centers and paths all draw that way. Mutation tries at most eight candidates per birth, topology first, then parameters (perturbed in F64 and rounded once to F32), then traits. It rejects invalid and no-op candidates rather than reinterpreting them, and leaves nothing charged when every candidate fails. FL-011 adds paid emission and births. An organism pays its decoded fraction of what it holds after motion, and the field receives at most the efficiency times that on the next tick, never more than was paid. A birth costs a fixed amount and splits the rest exactly between parent and child. It reserves a population slot and the child's full genome size before allocating, takes identities in stable parent order, and rolls back completely on any shortfall, so a rejected birth costs nothing. FL-012 adds death and the live organism store. Exhaustion is rechecked after every budget stage, a reservoir below the tiny-energy threshold is dissipated and recorded, and a death is collected once, at its resulting position. The store keeps organisms as columns behind a stable-identity index, admits identities once and in order so a dead one never returns, and commits each tick's deaths and births together or not at all. Two slot layouts, compacting and free-list, hold the same world bit for bit. FL-013 strings these into the ordered tick: each tick is prepared as a candidate against the committed world, writing only the spare field buffer and its own copies, checked against INV-01–INV-07, and published whole (population, field, ledger, identities, quota, source paths, tick and epoch together) or not at all. A capacity shortfall pauses the tick and a numerical fault stops the run, both leaving the last published epoch untouched. A 48-founder, 32×32 headless ecology pins its world digest over 384 ticks, identical on macOS arm64 and Linux x86_64. `crates/flife-runtime` (FL-014) is the session owner: one Asupersync task holds the world and is its only commit authority. Its control lane (pause, resume, step, inspect, cancel, close) answers at a committed boundary while paused and is never blocked by a full command queue. Commands carry a client identity, so a retry returns the first outcome and reuse with other content is refused. Each command applies at exactly its effective tick, and a cancellation racing publication either discards the candidate or is reported too late, never both. The only command so far is a declared single-cell energy injection, and acceptance is in memory, or write-ahead through FL-036's journal. `presets/reference-small-world.toml` (FL-015) is Appendix A at the Reference profile's scale with five declared viability values and one motility value. Appendix A as written has no birth or death in its first 8 simulated seconds, and its motility gain leaves organisms at a mean 0.01 world units per second, visibly frozen; the preset's moves them at about 0.6. `crates/flife-cli` is the `flife` command line, printing versioned NDJSON; FL-015 began it with `validate` and `run`, and every command it has now is listed under [Planned command surface](#planned-command-surface). Its smoke run drives the preset through the session for 1,024 ticks and reads the committed world directly. Unfed founders starve and fed lineages breed, giving 507 births, 3,775 deaths and 1,009 energy paid as emission. Live children keep 99.8% of their parent's parameters bit for bit, while unrelated founders share 1.3%. Grandchildren carry 99.7% of their parent's mutations, and the digest is pinned on both hosts. `crates/flife-render` (FL-017) holds the render epochs.
- An epoch is exactly one committed world: compact views in stable identity order, a bounded block-mean field texture and a metric summary.
- Epochs live in preallocated slots. A leased or displayable slot cannot be written.
- When every slot is busy the boundary is skipped and the last displayable epoch stays.
- Viewers hold a bounded number of leases each and read the feed directly, never through the session's lanes.

Tests compare every committed world with one stepped directly. Under retained, slow and cross-thread readers, the trajectory and a near-capacity admission decision are unchanged. `crates/flife-manim` (FL-018) is the FrankenManim adapter: an exact viewport from world units to drawable pixels and logical window points, and one bounded particle cloud lowered from each epoch onto FrankenManim's 3D camera route (checked against FrankenManim's own CPU renderer to 0.05 px). `crates/flife-studio` (FL-018) is the native host. The window, typed input and Metal presentation stay on the main thread, and the session owner runs on its own Asupersync thread behind a bounded intent lane. A harness-free live test drives the real preset entirely with real AppKit events. The view draws the energy field under glowing lineage-coloured organisms, and `flife render` writes the same view to PNG frames and MP4. FL-020 adds camera control and selection, and FL-021 a bounded organism snapshot on selection (a record and an on-screen panel) |
| Does the stack compose? | **Yes (FL-001, FL-018).** One `Cargo.lock` resolves a single Asupersync v0.6.2 package, which took upstream repins in FrankenManim and others (§12.8). Every probe matches its independent oracle: NumPy-exact RNG and array layout, an exact FrankenTorch matmul, Asupersync lab replay, a byte-identical certified FrankenManim frame and an exact Metal kernel. The native presenter now delivers typed pointer, button, scroll, key, modifier, focus, capture-loss and resize events (FL-018 added the bridge upstream in FrankenTorch), and a real window probe qualifies it. Linux x86_64 also qualifies, with Metal reported unavailable, and its certified frame is byte-identical to the Mac's |
| Has the screenshot behaviour been reproduced? | **No.** The visual gate (G5) and the ecological gate (G9) are separate. G5 was decided on the owner's delegation by Claude's review (FL-024, 2026-11-25) of Studio frames of the small profile and the 262,144-organism confluent world against the plan's account of the references (§1.1, §2.3): a pass with one limit, raw density bins that do not refine with zoom. No human has yet compared the Studio with the screenshots, and a visual pass shows only that the images have the intended character. G9 has not run |
| Has anything been benchmarked? | **Measured; one gate qualified at the small profile.** Tick rates, frame times and memory peaks below were measured on named hosts (an M5 Ultra; x86-64 Linux) under the conditions stated with each. G6 has passed at the small profile only, in a real window on a 2× Retina display during live inference (FL-024, commit 576b51c): 30 fps, with a p95 camera-latency bound of 43 to 49 ms at 1080p and 4K. G6 at the 25k and 100k profiles (FL-034), G7 and G8 have not run. The profile table and the scale arithmetic are **Targets** and **Derived** estimates |
| Is there a work plan? | **Yes.** 58 numbered plan items (FL-001 … FL-058) with dependencies and completion evidence, seven milestones (M0–M6) and 14 architecture decisions (§22–§26). They are instantiated in `.beads/` for `br` (84 beads: FL-001 … FL-058 plus V2 and follow-on items) |

---

## TL;DR

**The problem.** Artificial-life imagery is easy to make beautiful and hard to make honest. A shared-weight
network, an unaccounted energy source, a cull that keeps the screen attractive, or a renderer benchmarked with
inference switched off can each produce a gorgeous video of nothing evolving. Rigorous artificial-life systems,
meanwhile, tend to be small, offline and hard to look inside.

**What already exists.** Neural cellular automata learn one shared local rule. Lenia, Flow-Lenia and Particle
Lenia show what continuous local rules, mass conservation and interactive exploration can do. ScriptBots-style
simulators give agents direct interactions and pluggable brains. Neural-Kimchi-4B shows the target look at the
target scale.

**What FrankenLife composes.**
- an independent heritable neural controller for every organism;
- field-only interaction under an explicit energy ledger;
- a deterministic, checkpointable tick that survives cancellation and crashes;
- live, inspectable, recordable animation of that same committed state;

all at a scale (about four billion independent parameters) where memory bandwidth, not arithmetic, is the limit.

---

## The four claims

The plan keeps four claims apart and never lets one stand in for another (Executive design, §15, §21):

| Claim | Meaning | What establishes it |
|---|---|---|
| **Rules** | The simulation obeys its own rules | Invariants INV-01–INV-15 and the energy ledger, checked on every committed tick |
| **Implementation** | The code reproduces those rules | Independent hand-computed fixtures, a separate scalar oracle, CPU/Metal parity tests |
| **Visual** | The images have the intended character | Human review against the references, with raw diagnostic views beside the aesthetic ones (G5) |
| **Ecological** | Populations show measurable evolutionary phenomena | Ablations, seed ensembles and held-out seeds, with failed and extinct runs kept (G9) |

A beautiful image establishes only the third. A speed measured on named hardware is a separate kind of result
and is evidence for none of the four.

---

## How the world works

**FieldEcologyV1**, the first model (plan §4–§8):

- **World.** A two-dimensional periodic torus. Organisms have continuous positions; the field is a regular grid
  (1024 × 1024 at target scale).
- **Field.** Each cell holds energy `e ≥ 0` and a 32-component signed moment `m` with `‖m‖₂ ≤ e`; composition is
  `z = m / e`. Diffusion applies the same positive five-point stencil to `e` and to every component of `m`. That
  preserves the cone `‖m‖ ≤ e` and conserves energy before declared decay (Appendix D).
- **Sources.** Seeded Gaussian patches drift across the torus on smooth paths. Each injects a fixed total power
  with a fixed chemical direction, per simulation-second and never per display frame.
- **Sensing.** Each organism reads energy, 32 composition values and their x and y gradients at a heritable
  sensing scale through a density pyramid, plus its own energy, age, velocity and recent energy change: 104
  inputs.
- **Brain.** The default network is `104 → 64 → 32 → 36` (9,988 parameters), `tanh` hidden layers and a linear
  output layer. A topology catalog lets offspring move between networks of 1,164 and 29,316 parameters.
- **Decisions.** The 36 baseline outputs are a reproduction hazard, a child energy share, an emission gate, a
  32-dimensional emission direction and an emission spending rate. There is no motor output in baseline
  FieldEcologyV1: motion comes from chemistry.
- **Uptake.** Organisms request energy from the cells under them, and a contended cell grants proportionally in a
  two-pass demand/grant step. No cell is overdrawn, and thread order cannot decide who eats.
- **Chemistry.** Each granted packet is evaluated separately. A heritable affinity direction `a` decides whether
  that packet feeds or poisons: `η = η_max · tanh(k · a·z − b)`. Toxicity is clipped to the energy the organism
  actually has.
- **Motion.** Heritable responses to energy and composition gradients produce an acceleration. Drag is integrated
  analytically. Movement costs energy in proportion to speed squared and is scaled down when unaffordable.
- **Emission.** An organism can spend energy to deposit chemical material at efficiency `ρ ≤ 1`. Deposits become
  visible on the next tick, so a closed self-feeding loop cannot amplify energy.
- **Reproduction.** A split creates a mutated child holding a share of the parent's energy minus a birth cost. The
  identity, genome, slot and energy transfer commit together, or nothing happens.
- **Death.** Zero energy after any stage is death, checked after every stage. Part of the residue returns to the
  field.

**The ledger.** With `𝓔 = Σ organism energy + Σ cell energy`, every committed tick satisfies
`𝓔ₙ₊₁ − 𝓔ₙ = injection − removal − dissipation + numerical residual`. Emission, absorption and child transfer are
internal moves. No correction may silently add energy to make the equation balance.

### One tick

| Phase | Action |
|---:|---|
| 1 | Admit commands at their recorded tick boundary |
| 2 | Transport the field and inject sources, producing one immutable observation field |
| 3 | Build the sensing pyramid and spatial bins |
| 4 | Sense and evaluate due controllers, all from the same epoch |
| 5 | Resolve uptake demand into cell grants |
| 6 | Settle useful gain, toxicity and maintenance |
| 7 | Propose affordable motion, then emission, then reproduction |
| 8 | Resolve capacity, construct births and collect deaths, transactionally and in stable-identity order |
| 9 | Reduce deposits and recycling into the next field, first sensed on the next tick |
| 10 | Validate the invariants and publish state, event cursor and accounting together |

Cancellation before phase 10 discards the candidate tick; the last committed world stays authoritative.

### Modular extension: FieldEcologyV2

`field-ecology-v2` layers 21 individually toggleable mechanisms onto the same ten-phase tick and energy ledger
(`crates/flife-core/src/v2.rs`, `flife --list-features`). Every `field-ecology-v1*` configuration omits `[v2]`
and stays byte-identical. On `field-ecology-v2`, overrides materialize into explicit `enabled = true/false`
fields before hashing and are locked at founding time (`INV-14`): `validate`, `capabilities --config`, `run`,
`render CONFIG`, `experiment` and `transplant` accept ordered `--disable`, `--enable` and `--v1-compat`
(with convenience aliases `all-v2`, `bundle-a`, `bundle-b`), while `resume`, `step` and `render --run-dir`
refuse them.

| Group | Slugs (`flife --list-features`) | Boundary |
|---|---|---|
| Shared defaults (Bundles A + B) | `senescence`, `surplus-emission`, `wake-offset`, `so2-motor`, `tight-junctions`, `lysis-recycling`, `v2-visual-mappings` | `INV-08` pure-field (`v2-visual-mappings` is `INV-09` display-only) |
| Bundle A (`tissue`, 14 defaults) | Shared + `hippo-crowding`, `pcp-polarity`, `symplectic-waste`, `epigenetic-recurrence`, `notch-delta`, `trophallaxis`, `cadherin-4d` | Uses `[contact]` (`inv08_pure_field = false`; `hippo-crowding` is mode-dependent) |
| Bundle B (`supercolony`, 13 defaults) | Shared + `oases`, `excitable-relay`, `so2-budding`, `vascular-field`, `dual-carrier-trails` | Strictly `INV-08` pure-field (no `[contact]`, 34 field planes with dual-carrier trails) |
| Opt-in (disabled by default) | `emt-gate`, `velocity-alignment` | Uses `[contact]` |

`v2-visual-mappings` (`V2-16`) exposes four pure read-only (`INV-09`) projections with zero overhead on v1:
`cell-state-v1` (`--color cell-state`, key `8`), `polarity-v1` (`--color polarity`, key `9`, plus bulk apical
orientation ticks in sphere mode), `trail-carrier` (`--field-mapping trail-carrier`, key `C`) and
`vascular-conductance` (`--field-mapping vascular-conductance`, key `C`).

Two default-on modular showcase presets ship under `presets/` and can be customized at founding time via CLI or
TOML toggles (`--disable vascular-field`, `--disable pcp-polarity`, `--disable epigenetic-recurrence,notch-delta`,
`--enable velocity-alignment`, `--v1-compat`):

- `presets/morphogenesis-tissue-v2.toml` (**Bundle A**, `inv08_pure_field = false`, `320×320×33`, `108/40/44` ABI)
- `presets/supercolony-v2.toml` (**Bundle B**, `inv08_pure_field = true`, `320×320×34`, `108/40/40` ABI)
- `presets/living-ecosystem-v2.toml` (**Pure-Field Multi-Trophic Flagship**, `inv08_pure_field = true`, `320×320×34`, `112/40/48` ABI — conserved lytic toxicity predation + free-space 2D neural steering + Carrier-1 trail steering + 4D epigenetic memory)

Stage-1 (`V2-10`), Stage-2 (`V2-17`, `104 / 104` multi-seed `320×320` runs), and `living-ecosystem-v2` (`24 / 24` causal ablation runs where independent neural controllers outperform `chemistry-only` by `1.83×` biomass and `3.88×` speed across `4/4` seeds) empirical results and honest Four-Claims evaluations live in [`experiments/v2-quickies/README.md`](experiments/v2-quickies/README.md), [`experiments/v2-emergence/README.md`](experiments/v2-emergence/README.md), and [`experiments/v2-ecosystem/README.md`](experiments/v2-ecosystem/README.md).

### Modular extension: FieldEcologyV3 (and V3.1)

`field-ecology-v3` is a strictly pure-field (`INV-08`, zero pairwise contact forces) morphogenesis engine built for long-horizon GPU evolution on **Apple Silicon Metal** (`crates/flife-backend-metal/src/v3.rs`, `#![forbid(unsafe_code)]`) and **NVIDIA RTX 4090 CUDA** (`cuda/flife_cuda_v3.cu`, single- and dual-GPU P2P), with a deterministic scalar Reference CPU oracle (`crates/flife-engine/src/v3_world.rs`) and Gate G4 cross-backend parity verified across all three backends (`pop` exact match, `4.3e-9`–`1.8e-5` relative energy parity). Every `field-ecology-v1*` and `field-ecology-v2*` config stays untouched and byte-identical.

- **21-plane pure field:** conserved energy `e`, 8D chemical moments `m_0..m_7` (`‖m‖₂ ≤ e`), 8 dissipative 4-octave morphogens `s_0..s_7` (thermodynamically paid via `Flow::Signaling`), 2D viscous fluid `(u_x, u_y)` with Newton's 3rd-law propulsion recoil, static impermeable Neumann barriers, and `O(N)` CIC steric density.
- **4-aligned independent skip-recurrent brains (`INV-13`):** 64-input SO(2) body-frame multi-scale observation + 8D recurrent epigenetic state `h` → 52 linear F32 outputs (`H=24` → `3,628` F16 params/org; `H=16` → `2,692` F16 params/org) with correlated neuron/channel/skip-reflex mutations and oriented asymmetric stem-cell budding.
- **Modular Option A vs Option B physics (`--ab KEY=VALUE`):** Every physical mechanism — fluid (`project` vs `damped` vs `off`), morphogen sensing (`weber-fechner` vs `michaelis`), clonal somatic fidelity (`tight` vs `clonal` vs `drift`), strict symplectic trophics & non-suicidal lysis (`strict` vs `symplectic` vs `forward-kin` vs `legacy`), symmetric flux-form tight-junction permeability (`junctions=<kappa>|off`), Beer-Lambert canopy shading (`shading=<alpha>|off`), steric EOS (`cubic` vs `quadratic` vs `linear`), ambient habitat (`biome-mosaic` vs `bands` vs `neutral`), and chamber geometry (`open` vs `border` vs `grid` vs `maze`) — is independently toggleable at founding time for controlled experiments.
- **Five V3.1 presets under `presets/`:**
  - `presets/biosphere-v3.toml` (`256×256`, open-ocean hollow-membrane & core-shell symbiotic biosphere, `fluid=damped`)
  - `presets/chambers-v3.toml` (`256×256`, 4×4 slit-chamber allopatric incompressible vortex swimmers, `fluid=project`)
  - `presets/multicellular-colonies-v3.toml` (`256×256`, 4×4 slit-chamber damped hollow-membrane colonies)
  - `presets/fluid-membranes-v3.toml` (`256×256`, walled dish high-coupling incompressible vortex macro-swimmers)
  - `presets/giant-3m-v3.toml` (`512×512`, `H=16` GPU-scale core-shell biosphere, cap `2M` organisms)
- **Measured V3.1 campaign & honest visual assessment:** Full Gate G4 parity, 512×512 100k-tick flagship runs (`122k–128k` live organisms at `305–350 tps` on 1× RTX 4090; `22.3–166 tps` on M5 Ultra Metal), 6-run Gate G9 & Option A/B controls (`fresh-offspring` goes extinct `0` alive; `chemistry-only` loses `-50%` pop and drops vorticity to `0.000`; `michaelis` loses `-53%` biomass vs `weber-fechner`; `drift` loses `-26%` biomass and reintroduces rainbow confetti), and honest visual residuals against Fraser's 1M–3M runs live in [`experiments/v3_emergence/README.md`](experiments/v3_emergence/README.md).

### Modular extension: FieldEcologyV4

`field-ecology-v4` achieves genuine, cohesive, swimming multicellular organisms with sharp polygonal Voronoi tissues and clonal organ differentiation by **explicitly activating plan §5.4's multicellular contact model variant** (lifting baseline pure-field `INV-08` for strictly first-shell short-range cadherin contact `r_adh = 1.52 d₀ < √3 d₀`), while maintaining **100% emergence from independent physics, chemistry, and thermodynamics** — zero scripted body plans, zero hardcoded rings/organs, exact `INV-01`–`INV-07` energy conservation, exact Newton's 3rd law (`< 1e-10`), and a modular `--ab KEY=VALUE` switchboard across **Reference CPU (F64)** (`crates/flife-engine/src/v4_world.rs`), **Apple Silicon Metal** (`crates/flife-backend-metal/src/v4.rs`, `#![forbid(unsafe_code)]`), and **NVIDIA RTX 4090 CUDA** (`cuda/flife_cuda_v4.cu`). Every `field-ecology-v1*`, `v2*`, and `v3*` configuration stays untouched and byte-identical.

- **Selective cadherin adhesion & tight-junction osmotic membrane sealing (`--ab adhesion=on|off`):** Homotypic + symmetric heterotypic first-shell JKR adhesion (`r_adh = 1.52 d₀`) coupled with perimeter membrane sealing (`seal_mult = 0.12 + 0.88·exp(-1.15·h_nbr_w)`) in a lean neutral ocean produces a strict three-regime Tilman `R*` obligate multicellularity window (`99.4%–99.8%` clustered over pitch-black void; removing adhesion causes `100%` extinction by tick 25k).
- **Ruelle-stable incompressibility & Courant-stable Kelvin-Voigt viscoelasticity (`--ab visc=4.0|1.5`, `--ab pcp=off|on`):** Nonlinear hard-core repulsion prevents second-shell core crushing, explicit-Euler-stable internal viscosity eliminates lattice jitter, and optional Nissen PCP wedge polarity (`--ab pcp=on`) shifts solid tissues into `1.43×` faster predatory ribbons (`2.67×` predation).
- **Two-pass conservative gap-junction ATP & bioelectric `h` conduction (`--ab gap=on|off`):** Passive Fickian energy sharing (`Transfer::Trophallaxis`, `loss = 0.002`) and bioelectric coupling sustain coordinated tissue swimming (removing gap junctions collapses motility `3.6×` into stagnant biofilm mats).
- **Genetic MHC contact phagocytosis & costly armor (`--ab predation=on|off`):** Two-pass victim-capped extraction (`Transfer::LyticRelease`) reads inherited `c_base` for self/non-self recognition so sister organs never eat each other while driving active predator-prey arms races (`380 E/tick` @ 100k).
- **Clonal epigenetic GRN & Hippo-YAP contact mitosis (`--ab epi=on|off`, `--ab hippo=2.8|4.6`):** Each cell carries its own independent `28 → 16 → 16 + E_reg[4×4]` recurrent controller (`752` F16 params/cell, strict `INV-13`) mapping `c_eff = norm(c_base + α·E_reg·h)` so one uniform genetic clone expresses distinct mint, violet, rose, and cyan organs (`‖c_eff − c_base‖ = 0.744–0.897`).
- **Five calibrated V4 presets under `presets/`:**
  - `presets/genesis-v4.toml` (`512×512`, `256²` field, open-ocean obligate multicellular biosphere — `113,646` live cells, `99.39%` clustered at 100k)
  - `presets/predation-rings-v4.toml` (`512×512`, high-stakes armored dermis vs active hunters — `122,246` live cells, `99.64%` clustered at 100k)
  - `presets/chambers-v4.toml` (`512×512`, `4×4` Neumann chambers linked by doorway slits — `106,959` live cells, `0.897` clonal divergence at 100k)
  - `presets/blooms-v4.toml` (`512×512`, drifting nutrient oases selecting for active whole-body migration)
  - `presets/matchboard-giant-v4.toml` (`1024×1024`, `512²` field, `cap = 1,048,576` — `395,162` live cells, peak `468,968`, `194` lineages, `0` refused births; `270.7 tps` on Apple M5 Ultra Metal vs `165.2 tps` on 1× RTX 4090)
- **Measured V4 Gate G4 parity, matched-seed causal ablations, 3-seed Gate G9 ensemble & honest residuals:** Full results — including `5–55 ppb` Metal↔CUDA relative energy parity, `1.7e-5` CPU↔GPU parity, `5.00e-11` CPU-resume `INV-03` closure at `113,655` cells, `0` `compute-sanitizer --tool memcheck` errors, Full V4 winning `3/3` held-out seeds against `fixed-controller` (`+2.7×` pop, `+4.0×` speed, `+17×` predation, `+10×` clonal divergence), `chemistry-only`, and `fresh-offspring` (`0` alive), and live interactive macOS Metal rendering in `flife-studio` — live in [`experiments/v4_emergence/README.md`](experiments/v4_emergence/README.md).

### Modular extension: FieldEcologyV8

`field-ecology-v8` goes back to a strictly pure field (`INV-08`): no rule lets one organism push, bite or stick to another.
They meet only through 32 separate kinds of energy, each spreading and fading at its own rate. Every organism inherits
which kinds it eats and which pull or push it, plus its own 104 → 16 recurrent → 68 controller (3,192 F16 values). Energy
is scarce and organisms return part of what they spend, so neighbours live on each other's leavings.

```bash
flife v8 run presets/bodies-patches-v8.toml --backend metal --ticks 3000 --every 500 \
  --frame-every 1000 --pictures out/v8            # counts as NDJSON, pictures as PNG
flife v8 run presets/bodies-patches-v8.toml --backend metal --ticks 6000 --frame-every 5 --video out/v8.mp4
flife v8 run presets/foam-uniform-v8.toml --backend metal --ticks 8000 --frame-every 5 --video out/even.mp4
flife v8 run presets/lace-lamps-v8.toml --backend metal --ticks 8000 --width 1800 --height 1800 \
  --frame-every 500 --pictures out/lace            # the newest world, finer strands; 21 GB of memory, about 4 minutes
flife v8 run presets/joined-lamps-v8.toml --backend metal --ticks 8000 --width 1800 --height 1800 \
  --frame-every 500 --pictures out/joined          # the world it was searched from, large joined bodies; the same cost
flife v8 run presets/anatomy-lamps-v8.toml --backend metal --ticks 24000 --width 1800 --height 1800 \
  --frame-every 4000 --pictures out/anatomy        # the world it was searched from; 10 GB of memory, about 8 minutes
flife v8 run presets/organs-lamps-v8.toml --backend metal --ticks 24000 --width 1800 --height 1800 \
  --frame-every 4000 --pictures out/organs         # the settings that one was searched from; about 5 minutes
flife v8 run presets/honeycomb-lamps-v8.toml --backend metal --ticks 16000 --width 1080 --height 1080 \
  --zoom 3 --center 392,188 --pictures out/honeycomb    # a small world that builds walled chambers; about a minute
flife v8 run presets/mosaic-lamps-v8.toml --backend metal --ticks 40000 --width 1800 --height 1800 \
  --frame-every 4000 --pictures out/lamps          # and the settings before those; about 10 minutes
flife v8 run presets/mosaic-uniform-v8.toml --backend metal --ticks 48000 --width 1800 --height 1800 \
  --frame-every 4000 --pictures out/slow           # the same slow lives under even light
flife v8 run presets/tissue-lamps-v8.toml --backend metal --ticks 3000 --width 1800 --height 1800 \
  --pictures out/tissue                            # joined tissues under broad lamps; takes 20 GB of memory
flife v8 search presets/foam-uniform-v8.toml --out out/search --draws 16    # random sets of constants, judged by eye
flife v8 search presets/mosaic-lamps-v8.toml --out out/wide --draws 16 --wide --share 0.45 --spread 3 --one-light \
  --ticks 16000 --frame-every 4000 --size 1024     # also moves the lamps, turnover and mutation; one world at a time
scripts/studio.sh presets/bodies-patches-v8.toml                            # live window
flife v8 run presets/mosaic-uniform-v8.toml --backend metal --ticks 40000 --checkpoint out/slow.flv8
scripts/studio.sh out/slow.flv8                  # live window on the grown world, from the repository root
```

The slow world starts almost empty and fills by about tick 20,000, so grow it first and open the saved world. Opening
one needs about 31 GB of memory for a moment.

**Observed** on an Apple M5 Ultra (Metal), `bodies-patches-v8` at tick 3,000, seeds 9775 / 22 / 33, no birth refused:

| Rules | Organisms | Empty cells | By eye, in all three seeds |
|---|---|---|---|
| Full | 289k / 306k / 363k | 73 / 69 / 65% | separate bodies with cages, shells, nuclei and tails |
| Offspring get random genomes | 30k / 42k / 50k | 92 / 89 / 87% | faint speckled smudges |
| No push | 20k / 43k / 44k | 96 / 92 / 92% | tiny one-coloured specks |
| Every kind of energy spreads alike | 313k / 327k / 326k | 70 / 68 / 68% | bodies as rich as under full rules |
| Light patches held still | 279k / 301k / 333k | 71 / 69 / 69% | round, still bodies with nuclei and rings, no tails |
| Even light, same mean | 412k / 510k / 521k | 15 / 11 / 11% | continuous foam, no separate bodies |

So heredity and the push are both needed. The drifting light patches separate the bodies, and their motion draws the
tails; the cages, rings and nuclei come from the organisms, since they also form under still, smooth patches.

`foam-uniform-v8` asks the harder question: what do organisms draw when light falls on every cell alike? Its constants
are one of 16 random draws from `flife v8 search`. At tick 4,000, seeds 22 / 33 / 44, no birth refused:

| Rules, even light | Organisms | Empty cells | By eye, in all three seeds |
|---|---|---|---|
| Full | 378k / 379k / 339k | 23 / 22 / 29% | rimmed bodies, nested chambers, scrolls and nets with holes, packed side by side |
| Offspring get random genomes | 22k / 25k / 23k | 93 / 92 / 93% | a thin dust of newcomers |
| No push | 173k / 227k / 202k | 66 / 57 / 61% | small solid lumps of one colour, no rims or chambers |
| Every kind of energy spreads alike | 419k / 415k / 422k | 17 / 21 / 20% | as rich as under full rules |

Seeds 44, 55 and 66 were first run after the constants were chosen, and all three show such outlines; how crisp they are
varies with the seed and the tick. Seed 33 ran on to tick 20,000 (434k organisms) and grew spirals. In the largest, over
its last 800 ticks, orange gave way to maroon, maroon to blue and blue to orange: a one-way loop, as in
rock-paper-scissors. That is one spiral in one run, and a colour shows where an organism returns its energy, not its
family.

The same even-light rules on 1,024 × 1,024 cells, seed 33 alone, held 1,688,394 organisms at tick 8,000: a patchwork of
tissues with different textures, 17% of cells empty, no family above 11%, at 31 ticks a second beside other work.

`tissue-lamps-v8` sits between the two: the even-light rules on 1,024 × 1,024 cells under 96 broad lamps that stand
still, with 16 lit kinds of energy and stronger cooperative feeding. At tick 3,000:

| Rules, broad lamps | Seed | Organisms | Empty cells | Largest family | By eye |
|---|---:|---:|---:|---:|---|
| Full | 22 | 1,509,819 | 39% | 18% | joined tissues of uneven shape, cores with membranes, vein nets, holes, black gaps |
| Full | 55 | 1,322,932 | 43% | 7% | the same kinds of tissue |
| Full | 71 | 1,410,063 | 45% | 9% | the same kinds of tissue |
| Offspring get random genomes | 55 | 145,274 | 89% | 0.2% | grey dust, thicker under the lamps |
| No push | 55 | 689,368 | 73% | 2% | small solid lumps of one colour |

The settings were chosen by eye on seeds 22, 33 and 44; seeds 55 and 71 first ran afterwards. The lamps decide where a
tissue can live and why its outer edge fades; the walls, veins and holes are much finer than any lamp, and the controls
grow none of them under the same lamps. Seed 22 ran on to tick 9,000: 2.06 million organisms, growth slowing, 26% of
cells empty, the largest family at 14%, structures still changing but broader and closer together.

`mosaic-uniform-v8` slows life down. Everything an organism spends, eats and gives back runs 16 times slower than under
the broad lamps, as do ageing, chance death and the fading of the field, and division waits 16 times longer; motion,
diffusion and the mutation per birth keep their speed. Organisms then have time to sort themselves before they starve or
divide. The light is even and dim, they steer by fainter energy, eating many kinds costs more, the push is twice as
strong and the noise a quarter. All of that is configuration; the rules are the same. On 1,024 × 1,024 cells, no birth
refused:

| Rules, slow lives and even light | Seed | Tick | Organisms | Empty cells | Largest family | By eye |
|---|---:|---:|---:|---:|---:|---|
| Full | 107 | 48,000 | 487,202 | 66% | 38% | a coiled body with a rim, pocketed tissue, a bright sheet full of holes |
| Full | 107 | 56,000 | 896,517 | 45% | 69% | broad plain sheets around one net |
| Full | 112 | 28,000 | 1,263,979 | 36% | 62% | a large folded body with thin membranes and nested bodies |
| Full | 112 | 56,000 | 801,676 | 48% | 34% | a large walled body with a core, wrapped in fine nets |
| Offspring get random genomes | 112 | 28,000 | 23,664 | 98% | 0.02% | an even dust |
| No push | 112 | 28,000 | 26,218 | 98% | 0.2% | dust and a few tiny clumps, still growing slowly at tick 32,000 |

Three more things to know:

- The world is almost empty until about tick 20,000.
- It never settles. After tick 32,000 seed 112 held from 226,865 to 1,168,692 organisms, and one family at times holds up
  to 72% of them.
- The settings were chosen by eye on seeds 102, 104, 107, 108 and 110. Seed 112 first ran afterwards, and its two controls
  are the only ones run.

`mosaic-lamps-v8` puts the slow world under moving light: 96 soft lamps, each drifting about 0.4 of the world's width in
40,000 ticks, replace the even light, with half as many founders. Everything else is the same. The world then fills with
separate bodies of many colours on black, with walls, layers, cores and vein nets. No birth refused:

| Rules, slow lives and drifting lamps | Seed | Tick | Organisms | Empty cells | Largest family | By eye |
|---|---:|---:|---:|---:|---:|---|
| Full | 112 | 40,000 | 1,055,615 | 50% | 31% | dozens of bodies with walls, cores and chambers |
| Full | 201 | 40,000 | 806,614 | 60% | 63% | the same kinds of body, crowded by one spreading magenta family |
| Full | 202 | 40,000 | 509,821 | 66% | 37% | separate layered and rimmed bodies |
| Full | 203 | 40,000 | 912,558 | 52% | 29% | dozens of layered bodies and vein nets |
| Full | 201 | 24,000 | 466,659 | 75% | 46% | separate bodies, as the magenta family starts to spread |
| Offspring get random genomes | 201 | 24,000 | 58,175 | 95% | 0.1% | faint dust |
| No push | 201 | 24,000 | 83,954 | 95% | 1% | tiny clumps of one colour along the lamps |

The lamps were chosen by eye on seeds 22, 101, 102, 105 and 112. A pass mark was then written down (no birth refused
after tick 8,000, the largest family below 50%, and at least ten separate bodies in four colours with inner parts in at
least two, each missed at two checks at most), and seeds 201, 202 and 203 ran for the first time. 202 and 203 passed.
201 failed: one family held more than half of all organisms from tick 32,000.

`organs-lamps-v8` is what an automatic search found around those settings. Fifteen random sets of constants ran on
512 × 512 cells, and Claude picked one before opening its settings. It moves twelve constants at once: fewer and slower
lamps, children nearer their parents, fewer newcomers, more energy needed to divide, less damping and smaller mutations.
At full size it then met `mosaic-lamps-v8` on four seeds neither had run, for 24,000 ticks:

| Seed | Organisms, new and old | Empty cells, new and old | Largest family from tick 12,000, new and old |
|---:|---:|---:|---:|
| 204 | 291,258 and 490,278 | 81% and 70% | 13% and 44% |
| 205 | 540,755 and 464,571 | 72% and 69% | 24% and 12% |
| 206 | 402,101 and 433,960 | 73% and 72% | 22% and 17% |
| 207 | 547,446 and 780,805 | 70% and 58% | 29% and 25% |

Two Claude judges, who did not know which world was which, ranked all eight pictures by how much they look like tissue
under a microscope. The new settings won all 16 pairs, as they had on four other unseen seeds at 512 × 512. No person has
judged them. No birth was refused after tick 8,000 in any of the eight. On seed 207 random genomes give faint dust
(41,502 organisms) and no push gives tiny one-colour clumps (85,491).

These counts include organisms no picture can show. Nothing in V8 limits how many stand on one grid cell, and a family can
collapse onto the scent of its own leavings. On seed 207 at tick 24,000, 11% of all organisms stood ten or more to a cell,
and one cell held 9,243 of them. The five other V8 worlds measured had 1% to 34% in such piles.

`anatomy-lamps-v8` comes from a search around `organs-lamps-v8`. A first one, on 512 × 512 cells, had found settings that won
there and then lost at full size, 4 of 16 pairs, so this one ran at full size throughout. Twenty-two wide random changes of the
constants ran for 16,000 ticks, each on its own seed, with the old settings hidden among them twice. Two Claude judges ranked
the 24 pictures without knowing which was which. Their three favourites then met the old settings on five new seeds, 215 to
219, for 24,000 ticks. To pass, one had to win 23 of its 25 pairs and stay healthy (no birth refused after tick 8,000, the
largest family below 50% from tick 12,000) on four seeds of five; both were fixed before any of these worlds ran. This one won
24.5 pairs and was healthy on all five. The other two failed: one won 13 and refused births on every seed, and one won 3.5.

| Seed | Organisms, new and old | Empty cells, new and old | Largest family from tick 12,000, new and old |
|---:|---:|---:|---:|
| 215 | 1,530,161 and 422,456 | 58% and 76% | 18% and 11% |
| 216 | 1,056,312 and 308,480 | 69% and 80% | 13% and 22% |
| 217 | 1,398,249 and 355,829 | 62% and 76% | 15% and 9% |
| 218 | 1,233,307 and 344,389 | 66% and 79% | 17% and 14% |
| 219 | 1,401,626 and 420,859 | 59% and 73% | 25% and 40% |

It moves 21 constants at once. The 44 lamps are less than half as wide and nearly five times as bright, which is about the same
light in all, and drift 0.6 of the world's width in 40,000 ticks instead of a tenth. Organisms eat almost three times as fast,
pay half as much to live and age almost four times as fast. Children settle five times nearer their parents, almost five times
as many newcomers arrive, and 9% of births mutate instead of 25%. More of the bodies then hold a core in a cavity, shells
inside shells, and thin crescents. No person has judged the pictures.

On seed 216, under the same lamps, random genomes give round clouds of mixed dust (262,704 organisms) and no push gives dust
and tiny one-colour clumps (197,878). The lamps are an input, not something the world grew, and they decide where the bodies
stand and roughly how round they are. In ten worlds with these lamps, five of them under an added pressure rule, organisms
covered 73% of a lamp's disc at tick 24,000 (the median of 440 lamps) and 14% of the same disc put down at random. What
emerges is what is inside a body: its parts need both heredity and the push.

All five worlds were still growing at tick 24,000. Two worlds of this preset have been run to tick 48,000, and only one stayed
healthy:

- Seed 216 held 1,418,355 organisms at tick 48,000, with new bodies forming and no birth refused, and no family passed 16% on
  the way.
- Seed 221, from a later test, was healthy for its first 24,000 ticks. It reached the ceiling of 1,572,864 before tick 28,000
  and stayed there, with births refused to the end. One family grew from 14% of the world at tick 24,000 to 28% at tick 27,000,
  before any birth was refused, and held 48% to 55% from tick 30,000 on. In the pictures it is a plain haze over much of the
  world, and fewer bodies show inner structure.

Three more seeds (250 to 252) ran to tick 72,000 with the ceiling raised to 2,621,440. No birth was refused, no family held
more than 13% at the end, and each world ended with 1.66 to 1.94 million organisms, more than the preset's own ceiling would
have let in. Blind judges ranked every one of them below its own state at tick 24,000.

So the preset is tested for 24,000 ticks. Past that, a world can fill up, and from then on the ceiling decides who is born.

Its best moment comes earlier still. On ten seeds (601 to 610) two blind Claude judges ranked each world at tick 8,000
against the same world at tick 24,000, by closeness to Price's frames, and the younger one won on 9 of 10, the 9 the test
asked for. The judges name sharp edges and clean black at tick 8,000, plain glowing balls and haze at 24,000. A young world
is also an emptier one (16% of the picture is lit, against 25%), and much of the difference is that: shown only the
surroundings of a random organism, two from each world, the judges chose tick 8,000 on 13 and 12 of 20, short of the 15 that
test asked for. To see the preset at its sharpest, stop near tick 8,000.

The seed matters more than any small change of these settings. Of 30 worlds at tick 8,000 (seeds 701 to 715, each with the
preset and with a small random change of it) both judges put the unchanged preset at seed 709 first and at seed 705 second,
and both picked out the same body in each. In seed 709 a plain yellow body with a few holes at tick 4,000 is, by tick 8,000, a
comb of thin yellow walls round closed chambers (8 counted at tick 9,000); by tick 12,000 it is coming apart. These are the
best two of 30, not typical:

```bash
flife v8 run presets/anatomy-lamps-v8.toml --seed 709 --backend metal --ticks 12000 --frame-every 1000 \
  --width 1080 --height 1080 --zoom 6 --center 715,150 --pictures out/comb
```

That body is not one lucky history. The world saved at tick 4,000 was run on to tick 9,000 six more times, each time with
new random draws for every organism (movement noise, divisions, mutations) and everything else the same. The yellow family,
which has 1 chamber at tick 4,000, had 8, 4, 8, 6, 10 and 9 by `flife v8 chambers`, against 8 in the original run; the rule
set beforehand asked for 4 or more in 5 of 6. What stands in the world at tick 4,000 thus decides much of the body, and luck
how neat it is: some of the six look ragged, the one with 10 chambers among them. Having 4 chambers is no rare thing either:
3 of the 8 larger families in the original world do. A guess about the cause failed: with the 217 organisms taken out
whose descendants fill the chambers (`flife v8 knockout`), there were still 7, 1, 4 and 7 chambers, now with other families
in them. That is fewer than in both twin worlds (nothing taken out, 217 others taken out) in 2 of 4 rounds, where the rule
asked for 5 of 6, so the last two rounds of that part were not run.

Thirty more seeds of the unchanged preset (721 to 750) were searched for bodies, not to test anything. Two blind Claude
judges each named the best six worlds at tick 8,000. Four were on both lists (728, 746, 723 and 739), and in each of the
four both had marked the same body. In seed 728 a thin skin runs most of the way round a wide body that holds a second walled
organ; by tick 12,000 it is gone. Best of 45 seeds, then, picked by Claude:

```bash
flife v8 run presets/anatomy-lamps-v8.toml --seed 728 --backend metal --ticks 8000 --frame-every 1000 \
  --width 1080 --height 1080 --zoom 5 --center 790,206 --pictures out/skin
```

The fine dust in the black between bodies is made by the preset itself. In seed 709 at tick 4,800, 42% of the organisms out
there are random newcomers (`spawns_per_tick` adds 19 a tick) and another 49% come from families of fewer than 100. A world
can do without them: with `--set v8.spawns_per_tick=0` all ten new seeds (751 to 760) reached tick 8,000 with no birth
refused, every kind after the founders coming from inheritance and mutation, and on two earlier seeds the black held 4.9 and
4.2 dots per 1,000 cells instead of 33.5 and 32.2. But such worlds are not better. Of ten pairs of whole worlds, one blind
Claude judge chose the one without newcomers 7 times and the other never, where the rule asked for 8 from each: the first
paid for the clean black, the second for ragged strands and holes, and saw more of them on the dusty side. Shown only pieces
of bodies, with the black painted out, they chose it on 12 and 11 of 20. So newcomers leave the bodies about as they are,
clean black alone brings no one nearer to Fraser's frames, and the preset stays as it is.

A second test asked only about the best bodies, because a search of those 20 worlds had found most of them where there were no
newcomers. It failed too, narrowly. Out of 40 new worlds (seeds 761 to 780, with and without newcomers, the dust in the black
painted out) two blind Claude judges each named the ten with the best bodies: 9 and 7 of them had no newcomers, where the rule
asked for 8 from each. Both could also tell two sorts of picture apart by the stray dots inside the bodies.

Both searches still found good bodies. Six were drawn as true close-ups and marked blind for walls, layers and kinds of
body beside those chosen earlier; to join them a body had to be above their average with each of two Claude judges. Two were:
seed 755, where a thin pale line outlines a violet and blue body, and seed 753, with two islands in a green one. The marks
are noisy: in a second round seed 755 came first of our bodies with both judges, and seed 753 fell below the average.

```bash
flife v8 run presets/anatomy-lamps-v8.toml --seed 755 --set v8.spawns_per_tick=0 --backend metal --ticks 8000 \
  --frame-every 1000 --width 1080 --height 1080 --zoom 4.7 --center 906,215 --pictures out/outline
```

A small program now does the looking. It takes 47 measurements of a place 130 cells wide (how dense the dots are, how pure
their colours, how thin the crowds) and was fitted to the grades two blind Claude judges had given 96 such places. On worlds it
had not seen, its grades correlate with the judges' at 0.86. It went through 308 saved pictures of 96 worlds, 4,096 places in
each. Two new judges gave its 24 best places 7.6 and 5.9 on average, and 12 random places inside bodies 4.3 and 3.2. Eight of
the 24 were above the average of four bodies on the website with each judge, and were drawn as true close-ups. In the last blind
round, beside the website's six, one of the eight was above their average with both judges, and came first with both: seed
778, where a green and magenta core lies in a blue crescent with several coats around it.

```bash
flife v8 run presets/anatomy-lamps-v8.toml --seed 778 --set v8.spawns_per_tick=0 --backend metal --ticks 6000 \
  --frame-every 1000 --width 1440 --height 1440 --zoom 5 --center 318,10 --pictures out/whorl
```

The same program then steered a search over the settings themselves. All 45 free settings moved at once, a little at a time,
through 32 rounds of 16 worlds to tick 6,000, each round on seeds nobody had used, with the light for upkeep held. Up to round
15 the worlds got better by the steering score and by a second one that never steered. After that only the first kept rising,
and the worlds turned to coloured speckle: the search was pleasing its grader. The rule had named the last settings as the
candidate, and that counts as failed. The settings of round 14, where the lower of the two scores stood highest, were named
instead before any of the test's seeds was grown.

- On ten new seeds (3001 to 3010) at tick 8,000 two blind Claude judges preferred round 14's settings to `anatomy-lamps-v8`
  on 8 and 10 of 10, where 8 from each were needed. Both said that neither side matches Price's frames closely.
- They won as whole pictures, with larger bodies joined together. By a program fitted again with new blind grades, their best
  small pieces are no better than the preset's.
- Under the preset's ceiling they do not stay healthy: on seed 3001 the world was full (1,572,864 organisms) by tick 9,000 and
  refused births from then on. With twice the ceiling, seeds 3001 to 3003 reached tick 24,000 with 1.91 to 2.16 million
  organisms, no birth refused and no family above 32%. By eye they are at their best before tick 10,000; later, plain domes
  and fog cover more. With that ceiling they are the preset `joined-lamps-v8`, at seed 3006, which Claude picked from the ten.
- On seed 3006 at tick 8,000, under the same lamps, the full rules hold 1,232,899 organisms in large bodies. With random genomes
  for offspring there are 118,991 in thin dust, and without the push 274,309 in scattered specks. Neither grows a body.
- Ten of the search's best places were drawn as close-ups and marked blind beside the website's six bodies. Three were above
  the six's average with each of two judges, and took the place of the weakest three there.

The largest changes: 32 lamps instead of 44, each 2.6 times wider and a quarter as bright at any one place; light in 6 kinds
of energy instead of 16; 6 newcomers a tick instead of 19; and a top speed less than half as high, at a thirtieth of the cost.
`experiments/v8-settings-search` has the procedure, the scores and the settings of the three worlds:

```bash
flife v8 run experiments/v8-settings-search/plates.toml --backend metal --ticks 4000 --width 1440 --height 1440 \
  --zoom 4.6 --center 472,792 --pictures out/plates
```

A second search moved the settings on from there, steered by blind judges, and failed by its own rule (see the table of
failed attempts below). The best-marked world of its third round was tested by itself, always at tick 8,000 against
`joined-lamps-v8` and with the same two blind Claude judges. It is now the preset `lace-lamps-v8`, at seed 5424, which Claude
picked from the twenty of the second test:

- **First test, ten new seeds (5401 to 5410): failed.** It was preferred on 7 and 8 of 10; 8 from each judge were needed.
- **Second and last test, twenty new seeds (5411 to 5430): passed.** It was decided on after the first had failed, with its
  rule published before its first world. Whole worlds: 19 and 18 of 20, with 15 needed from each.
- **Nothing shows that its bodies are better.** In close-ups where both sides were equally full it was preferred on 14 and 12
  of 20; 15 from each were needed to say so. Its worlds fill less of the picture on all 30 seeds, and these judges lean to
  darker pictures, so part of the win may be that. Both judges say that no side reaches the crisp closed walls of Price's frames.
- **One family can take over.** On seed 5418 one family held 69% of all organisms at tick 8,000; on the other nineteen the
  largest held at most 27%. Seeds 5411 to 5413 reached tick 24,000 with 1.41, 1.93 and 1.63 million organisms and no birth
  refused. Their largest families held 42%, 49.6% and 16%, where half was the limit, so this passed narrowly.
- **Controls, seed 5411 at tick 8,000:** 646,120 organisms under the full rules, 24,688 with random genomes for offspring and
  72,811 without the push. Neither control grows a body.

45 constants differ from `joined-lamps-v8`, so no single one explains it. The largest changes: 26 lamps instead of 32, each
almost twice as bright at any one place and drifting 1.9 times as fast; light in 4 kinds of energy instead of 6; the slowest
kind of energy spreads half as fast; the strongest push is 1.4 times as strong; and network weights mutate half as often. The
light per unit of upkeep is the same.

Layered bodies and plain balls stand side by side at every age. Two blind Claude judges graded 128 bodies of one world
(seed 602, at several ages and in several branches) and agreed closely (rank correlation 0.92). High grades went with much
energy in the field where the organisms stand, and, apart from that, with many families that each keep to a place of their
own instead of mixing. That is one seed and a correlation, and four attempts to cause it in that world failed. The same lamps
were compared with and without each change, and each judge had to prefer the change on 21 of 31 (16 of 22 for the founders):

| Change | Preferred by the two judges |
|---|---|
| 57% more light | 19 and 18 of 31 |
| organisms eat more where they smell their own waste (a scratch copy of the engine) | 17 and 16 of 31 |
| organisms made to follow the smell of their own waste, which 72% flee; most fled it again 8,000 ticks later | 17 and 15 of 31 |
| 1,590 varied organisms sown under each of 22 moved lamps | 12 and 11 of 22 |

The larger counts flatter it. On seed 216 at tick 24,000, 37.5% of the organisms stood ten or more to a cell, the most in any
V8 world measured, and one cell held 15,639. The cells with anyone in them are 31% of the world, against 20% for the old
settings on that seed.

This is the nearest V8 has come to frames of Fraser Price's published films, and gaps remain. His organisms crowd into
thin dense walls with clean black between them, while ours sit evenly spaced inside a body, so most edges here are soft;
his bodies stack many narrow layers where ours have two or three broad ones; and his parts are packed solid in one colour
where families here often mix.

Thin walls do form, but rarely and not for good. In the three small worlds watched closely, a broad body of one family came
first. Holes opened inside it and grew until the crowd left between them was a wall a few organisms wide. The clearest is
`honeycomb-lamps-v8`: the settings of `organs-lamps-v8` on a quarter of the area, at a seed that two blind Claude judges both
ranked first of 16 worlds. By tick 16,000 it holds about a dozen walled chambers. They break, merge and form again until about
tick 28,000, and by tick 36,000 they are gone.

In that world and one of the others, the genes and the field show a food chain behind the walls. The wall family gives back
energy that no lamp feeds. The family inside the chambers gets 62% of its food from it (52% in the other world) and is drawn to
the wall family, whose own genes push it away.

In `honeycomb-lamps-v8` that second family causes the walls. At tick 12,000 it is nine organisms out of 65,364, all descended
from one random newcomer. With those nine taken out of the saved world, the wall family had one large gap with a green core at tick
16,000, and no honeycomb.
With nine random neighbours taken out instead, six times, a honeycomb formed every time:

| Taken out at tick 12,000 | Chambers of 40 cells or more at tick 16,000 |
|---|---:|
| nothing | 11 |
| the nine | 1 |
| nine random neighbours | 8, 4, 9, 9, 7 and 7 |

The pictures agree with these counts, which matters, because pinholes in a broad body count as chambers too. The one
without the nine is the large gap, 3,492 cells. The last three controls are `--control` 1, 2 and 3 below. To repeat it:

```bash
flife v8 run presets/honeycomb-lamps-v8.toml --ticks 12000 --checkpoint out/saved.flv8
flife v8 families out/saved.flv8 --center 392,188 --within 14 --limit 5      # who lives there; the nine are lineage 529404
flife v8 knockout out/saved.flv8 --lineage 529404 --checkpoint out/without.flv8
flife v8 knockout out/saved.flv8 --lineage 529404 --control 1 --center 392,188 --within 85 \
  --checkpoint out/control.flv8                                              # nine others from the same place
flife v8 run out/without.flv8 --ticks 4000 --zoom 3 --center 392,188 --pictures out --checkpoint out/without-16000.flv8
flife v8 chambers out/without-16000.flv8 --lineage 371893                    # the wall family's chambers: 1
```

Run and count `out/control.flv8` in the same way: 9.

The pair does not carry its walls with it. Two hundred of the wall family and one hundred of the other, put into four new
worlds at tick 8,000, built one walled body between them by tick 16,000, in the only world where the second family lived.

These are two pairs in two picked worlds, and one of them tested. Across six other worlds, thin families were not in general
the ones being followed, and feeding the lamps' light into 8 kinds of energy instead of 16, to make more families live on
leavings, gave no more walls on eight seeds.

Mutation takes thin walls down. An experiment with two hand-written families (256 × 256 cells, one lamp standing still, no
newcomers) shows it. One family forms a round body. The other lives on what the body gives back, is drawn to one kind of it and
driven off by another, and settles in a ring a cell or two wide. With the preset's `mutating_birth_probability` of 0.092 the
ring blurs away; with 0.015 it lasts. On three new starts, each checked six times, a thin wall with gaps of at most eight cells
stood at 15 of 18 checks against 8. This is an experiment on written families, not a wall that evolved.

In worlds grown from random genomes the gain is too small to change the preset. At full size, with the mark set beforehand at 9
of 10 seeds, two blind Claude judges preferred 0.015 on 7, one was a tie and two went to 0.092 (seeds 601 to 610, all 20 worlds
healthy). Rarer mutation keeps a wall that stands; it does not make walls form. To try it:

```bash
flife v8 run presets/anatomy-lamps-v8.toml --seed 601 --set v8.heredity.mutating_birth_probability=0.015 \
  --backend metal --ticks 24000 --width 1800 --height 1800 --frame-every 4000 --pictures out/rarer
```

Three added rules exist as models of their own, so plain V8 stays what it was. Each met `anatomy-lamps-v8` on five new seeds,
judged by two blind Claude judges, with 23 of 25 pairs needed to pass. None passed:

| Model | What it adds | Result |
|---|---|---|
| `field-ecology-v8-pressure` | above a set crowding, organisms are pushed towards emptier cells | 13 of 25 pairs |
| `field-ecology-v8-range` | each organism inherits how far it smells, from 1 to `maximum_range` cells, and pays for the distance | 16, 13.5 and 17.5 of 25 pairs at three settings |
| `field-ecology-v8-crossfeed` | food feeds an organism less, the more of its own waste it puts into the same kind of energy | 10 of 25 pairs; 18 of 25 with 1.5 times the light, where three of five worlds hit the population ceiling. The largest family stayed smaller than in plain V8 on all five seeds, in both settings |

The last one goes after a habit of plain V8: in `anatomy-lamps-v8` (seed 216, tick 24,000) 20.5% of all food energy came
from the kind of energy the eater was putting its own waste into. It needs one option. The other two also need their own
values, which `--set` adds to the preset:

```bash
flife v8 run presets/anatomy-lamps-v8.toml --set 'model="field-ecology-v8-crossfeed"' --backend metal --ticks 24000 \
  --width 1800 --height 1800 --frame-every 4000 --pictures out/crossfeed
flife v8 run presets/anatomy-lamps-v8.toml --set 'model="field-ecology-v8-range"' --set v8.range.maximum_range=24.0 \
  --set v8.range.far_strength=1.0 --set v8.range.range_cost=2.5e-6 --backend metal --ticks 24000 \
  --width 1800 --height 1800 --frame-every 4000 --pictures out/range
```

`maximum_range` is in cells, `range_cost` in upkeep per cell of range and tick. `field-ecology-v8-pressure` takes
`v8.pressure.rest_density` and `v8.pressure.pressure_strength`, 20 and 4 in the test above.

Fifteen later attempts failed as well. Any new code they needed is not in the program. All but the second and the second
search were compared on the same seeds by two blind Claude judges, with `anatomy-lamps-v8` or, for travelling lamps, slower
life and the found world, with `joined-lamps-v8`:

| Attempt | What it changes | Result |
|---|---|---|
| Slowed spread | an organism slows the energy that passes through its own cell, as a membrane would | better on 3 of 7 seeds, 6 needed |
| A liked level | a smell attracts up to an inherited level and repels above it | rings in a small world set up by hand, no effect in grown worlds: organisms eat their food down below the level they like |
| Reversible push | the network may turn an inherited push round, not only weaken it | better on 2 of 4 seeds at half strength and 0 of 4 at full strength, 3 needed |
| Finer grain | every length twice and every time four times as long, so that a body holds about four times as many organisms | better on 0 of 3 seeds; bodies are twice as wide, but by eye their walls widen with them |
| Wider lamps | 20 or 11 wider lamps instead of 44, with the same light in all | better on 1 and 0 of 3 seeds, 2 needed; with 11 lamps the bodies are, by eye, about twice as wide and full of fine nets, but some become plain clouds |
| Wide search | 25 random recipes, up to 27 of 47 settings changed at once | the three finalists that stayed below the population ceiling were better on 0 of 3 seeds each |
| More time | the same three worlds at ticks 48,000 and 72,000 instead of 24,000, with a ceiling of 2,621,440 | better on 0 of 3 seeds at either age; the worlds stay healthy, but by eye layered bodies give way to plain balls of one colour and haze |
| Faster fading | the kinds of energy fade three times faster and 1.5% of births mutate instead of 9% | better on 2 of 10 seeds, 9 needed; all ten worlds are healthy. The judges split: one saw cleaner, crisper worlds on 9 seeds, the other missed the lace and the large bodies on all 10 |
| Further the same way | all 21 settings that separate this preset from `organs-lamps-v8` moved on by another 30% or 60%, light for upkeep held | better on 1 and 0 of 3 seeds, 3 needed; the preset is about the best point on that line |
| Small random moves | the same 21 settings each multiplied by a random factor near 1 (25% spread), another draw on each of 15 seeds, tick 8,000 | better on 1 of 15 seeds; the three best draws were to run on new seeds, but the test was stopped here |
| Breeding | new worlds founded with the genomes of the eight best bodies found so far, one body's families together under each lamp | no better: 16 windows a kind of world, graded 0 to 10, gave 6.1 and 4.8 (tick 4,000) against 6.2 and 4.8 for plain worlds, where a gain of 1.0 with each judge was needed. Genomes from other bodies of the same worlds did no better either, so a good body is an arrangement that formed once, not a plan its families carry |
| Travelling lamps | the lamps of `joined-lamps-v8` drift five times faster, so that each follows a path about five times its own radius in 8,000 ticks | better on 6 of 10 seeds for one judge and 4 of 10 for the other, 8 needed with each; all worlds are healthy. By eye some bodies grow longer, but no closer to thin walls with clean black between them |
| Slower life | in `joined-lamps-v8` everything about living (light, eating, upkeep, ageing, fading, newcomers, lamp drift) six times slower, moving and spreading as before, tick 48,000 instead of 8,000 | better on 3 of 5 seeds for one judge and 2 of 5 for the other, 8 of 10 needed with each, so it was stopped there. Both judges see the same trade: larger bodies with layers and clear borders, but broad evenly speckled areas instead of fine bright strands |
| A second search | all 45 settings moved on from `joined-lamps-v8`, steered by the marks one blind judge gave to 16 whole worlds a round, two models taking turns, tick 6,000 | stopped after 6 rounds and 96 worlds: over the last three the search's settings averaged 5.2 of 10, the unchanged start 6.6 and random moves 4.9 (one world of the search's settings and one of the start a round) |
| One found world | the 46 settings of the best-marked world of that search's third round, on ten new seeds | better on 7 of 10 seeds for one judge and 8 of 10 for the other, 8 needed with each, so it failed by one pair. Judges liked crisper strands and real black gaps, but its worlds also fill less of the picture on all ten seeds, and these judges lean to darker pictures (see below). A second test on twenty other seeds passed: `lace-lamps-v8`, above |

Drawing the organisms larger did not help either. With discs of radius 0.7 instead of 0.42 grid cells (`cell_radius`, display
only), the same ten worlds of `joined-lamps-v8` were preferred on 0 of 10 seeds by both judges, and in 4 and 9 of 20
close-ups. This also shows a limit of all these comparisons: the two sides were the same world, so the judges react to how
fine and dark a picture is drawn, and not only to its structure. A liking for dark pictures does not explain why
`joined-lamps-v8` beat `anatomy-lamps-v8`, because it was the brighter and fuller side on all ten seeds, with about twice
the lit area. For the same reason that test cannot tell better structure from a fuller picture.

A film of `joined-lamps-v8` (seed 3006, ticks 2,400 to 9,600) opens [frankenlife.org](https://frankenlife.org), followed
by one of `anatomy-lamps-v8` (seed 216, ticks 24,000 to 36,000), two close-ups of that preset with picked seeds (778,
without newcomers, bodies wrapped round bodies; and 709, a plain body filling with chambers), and films of
`organs-lamps-v8` (seed 207), `honeycomb-lamps-v8` (its chambers forming, three times closer), `mosaic-lamps-v8` (seed
203), `mosaic-uniform-v8` (seed 107) and `tissue-lamps-v8` (seed 55). The Version 8 chapter there shows close-ups and
controls. `web/scripts/media-v8.ts` makes the films from the presets.

Longer and larger runs of the patchy world, no birth refused:

- `bodies-patches-v8` for 100,000 ticks, seed 9775 alone: 341k organisms at tick 5,000, 684k at 50,000 and 710k at
  100,000, with 58 to 64% of cells empty from tick 25,000 on. Shelled and caged bodies last the whole run, but colours
  narrow: the largest family holds 26 to 32% from tick 15,000 on.
- `bodies-patches-large-v8` (1,024 × 1,024 cells), seeds 9775 / 22 / 33: 1.26 / 1.23 / 1.33 million organisms at tick
  3,000 with about 70% of cells empty, the same kinds of body in each. Seed 9775 reached 1,705,147 at tick 6,000, still
  growing, with 14,836 families, at 19 ticks a second beside other work.

Limits: the constants were picked by eye from random draws, and "by eye" above is Claude's reading of the pictures, not a
human review. The CPU reference and Metal agree bit for bit on the small worlds the tests run; the large worlds ran on
Metal alone.

---

## Why the scale is hard

**Derived.** 400,000 organisms × 9,988 parameters ≈ 4.0 billion independent parameters: 7.45 GiB of F16 weights,
or 14.90 GiB in F32, before any other state. No two organisms share weights, so there is almost no weight reuse,
and every full neural sweep has to stream the whole bank from memory:

| Full-population sweeps/s | Multiply-accumulates/s | F16 weight stream | F32 weight stream |
|---:|---:|---:|---:|
| 15 | 60 billion | 120 GB/s | 240 GB/s |
| 30 | 120 billion | 240 GB/s | 480 GB/s |
| 60 | 240 billion | 480 GB/s | 960 GB/s |
| 128 | 512 billion | 1.024 TB/s | 2.048 TB/s |

These are arithmetic, not benchmarks. A headline GPU FLOP/s figure cannot justify a real-time claim for this
workload; only sustained bandwidth with the real independent-weight layout can.

Energy does not scale by copying numbers either. The starter profile's eight sources supply 640 energy units per
simulation-second, enough to sustain at most about 74,800 default organisms even with perfect uptake. 400,000 of
them need about 3,423 units per second for mandatory costs alone. Each operating profile therefore declares its
own environment (§19.5).

### Operating profiles

**Target.** These are workload definitions, not measured capabilities.

| Profile | Population | Field | Canonical weights | Neural schedule | Purpose |
|---|---:|---|---|---|---|
| Reference | 4,096 | 128² × 33 | F32 | Every tick | Independent correctness and a small live world |
| Interactive | 25,000 | 256² × 33 | F32, or a separately named F16 | Every tick | First polished live viewer |
| Desktop ecology | 100,000 | 512² × 33 | F16 | Every tick; an every-fourth-tick profile available | Everyday exploration |
| Target full | 400,000 | 1024² × 33 | F16, mean near 10k parameters | Every tick | The screenshot scale |
| Target multi-rate | 400,000 | 1024² × 33 | F16, mean near 10k parameters | Every fourth tick | A separately named, bandwidth-conscious ecology |

The full-scale gate (G7) asks for at least 30 achieved full-evaluation ticks per second and 30 fps at 1080p on a
named machine, for at least ten minutes, with at least 380,000 live organisms averaging 9,000–11,000 parameters.
The screenshots' 65–82 steps/s comes next; 128 steps/s is a stretch target.

**Honest clocks.** The HUD reports achieved scientific steps per second and the simulation-time/wall-time ratio
separately from display fps. At 30 steps/s with `Δt = 1/128`, the world advances 0.234 simulated seconds per wall
second. The engine never skips ticks, enlarges `Δt` or lowers neural cadence under load while keeping the same
model name.

---

## Three modes, one engine

| Mode | Purpose | What it does |
|---|---|---|
| **Studio** | Watch, inspect, intervene, discover | Responsive camera, honest clocks, an organism inspector, intervention brushes, presets and recordings |
| **Laboratory** | Reproduce and compare | Headless runs, seed ensembles, controlled branches, metrics and checkpoints |
| **Cinema** | Explanatory or artistic output | FrankenManim camera tracks, captions, diagrams and precisely timed export, with recorded provenance |

Cinema never invents simulation events, and Studio never runs its own physics in a frame callback.

The intended Studio flow: launch a validated preset and see the world at once. Zoom from the whole ecosystem to a
single organism without changing the simulation. Click an organism to see its energy, ancestry, chemistry, network
architecture, current inputs and decoded actions. Pause, erase part of a colony, resume, and compare the result
with a control branch from the exact pre-intervention checkpoint. Record the sequence with the same camera moves.

---

## The stack

| Component | Role in FrankenLife |
|---|---|
| [Asupersync](https://github.com/Dicklesworthstone/asupersync) | Owns the session, cancellation, bounded queues, control channels, checkpoint and export workers, and deterministic Lab tests. No detached tasks; 400,000 organisms never become 400,000 tasks |
| [FrankenTorch](https://github.com/Dicklesworthstone/frankentorch) | Typed tensor storage, CPU reference inference, independent-network population execution and the Metal compute gateway |
| [FrankenNumPy](https://github.com/Dicklesworthstone/franken_numpy) | Truly typed host arrays, layout, deterministic Philox RNG and reference numerics |
| [FrankenManim](https://github.com/Dicklesworthstone/franken_manim) | Scene composition, cameras, bulk particle and field primitives, overlays, timeline and export |
| [FrankenSQLite](https://github.com/Dicklesworthstone/frankensqlite) | Run catalog, command journal, checkpoint index, lineage summaries; never per-particle rows |
| [FrankenPandas](https://github.com/Dicklesworthstone/frankenpandas), [FrankenNetworkX](https://github.com/Dicklesworthstone/franken_networkx) | Optional offline analysis of sampled summaries and lineage graphs |
| [FrankenSim](https://github.com/Dicklesworthstone/frankensim), [FrankenThreeD](https://github.com/Dicklesworthstone/franken_threed) | Optional later physical extensions and volumetric presentation |

The first four are foundational. Some of the required work belongs upstream and is planned as deliverables there
(§22.4): population inference kernels, batched command submission and resource leases in FrankenTorch; bulk
`ParticleCloud` and `FieldTexture` primitives, a resident resource bridge and a native input bridge in
FrankenManim; borrowed typed-array kernels in FrankenNumPy.

---

## Architecture

```mermaid
flowchart TD
    A["Studio and CLI"] --> B["Asupersync runtime"]
    A --> C["FrankenManim adapter"]
    B --> D["Simulation engine"]
    B --> E["Checkpoints and analysis"]
    C --> F["Read only render epochs"]
    D --> F
    D --> G["Core ports and model contracts"]
    H["CPU and Metal backends"] --> G
    A --> H
    H --> I["FrankenTorch and FrankenNumPy"]
    D --> J["Field and genome rules"]
    J --> G
```

The composition root injects a backend through the core ports. The engine never depends on a concrete backend,
and the renderer reads immutable epochs; it does not own the engine.

The proposed workspace (§18.1). A crate is created only when a milestone needs it:

| Crate | Responsibility |
|---|---|
| `flife-core` | IDs, units, schemas, errors, epochs, model descriptors, kernel-port contracts |
| `flife-field` | Field semantics, exchange and transport reference operators, layout contracts |
| `flife-genome` | Chemistry and controller genomes, mutation, topology catalog, ancestry |
| `flife-neural` | Sensor/action ABI, scalar oracle, FrankenTorch population adapter |
| `flife-engine` | The tick state machine, budgets and lifecycle transactions |
| `flife-backend-cpu`, `flife-backend-metal` | Qualified phase execution; device owner, kernels and resource leases |
| `flife-runtime` | Asupersync session ownership, commands, supervision, queue policies |
| `flife-render`, `flife-manim` | Compact render projections and colour semantics; the bulk FrankenManim adapter |
| `flife-store` | Chunk store and atomic checkpoint manifests (FL-035); run catalog, command journal and checkpoint index (FL-036); lineage later |
| `flife-analysis`, `flife-experiments` | Metrics, controlled comparisons, seed ensembles, sweeps and branches (currently consolidated in `flife-cli` and `flife-store`, keeping the workspace lean per §17.6) |
| `flife-cli`, `flife-studio` | The `flife` command line and the interactive application |

Every FrankenLife crate uses `#![forbid(unsafe_code)]`. The dependency graph is not unsafe-free (CPU SIMD and Metal
FFI sit in reviewed upstream boundary crates), and the project does not claim it is (§3.3).

---

## Milestones and gates

| Milestone | Deliverable | Gates |
|---|---|---|
| **M0** Compatible foundation | One native program runs an Asupersync session, a typed array operation, an independent-network batch and a FrankenManim frame | G0 |
| **M1** First living world | A 4,096-organism field ecology with independent genomes, the energy ledger, reproduction, mutation and death, viewed live in FrankenManim | G1, G2 |
| **M2** Usable laboratory | A polished 25k profile, inspector, interventions, checkpoint/resume, branches and basic recording | G3, G5, G6 |
| **M3** Qualified acceleration | CPU/Metal parity, persistent buffers, fused population inference, variable topology and births | G4 |
| **M4** Screenshot-scale world | 400k independent networks near 10k parameters on a 1024² field, rendered interactively with honest clocks | G7, G8 |
| **M5** Scientific and visual release | A seed gallery, ablations, experiment reports, reliable Cinema export, extension examples | G9, G10 |
| **M6** Additional model families | Modular `field-ecology-v2` (21 switches, `104/104` Stage-2 runs in `experiments/v2-emergence/README.md`), `field-ecology-v3` / V3.1 (`experiments/v3_emergence/README.md`), and `field-ecology-v4` (7 first-principles Option A/B modules, Gate G4 CPU/Metal/CUDA parity, 14-run A/B matrix, 3-seed G9 ensemble, and 250k–300k flagships in `experiments/v4_emergence/README.md`) | Per extension |

The gates: **G0** stack compiles at one lockset and its probes pass · **G1** hand fixtures and arithmetic ·
**G2** a first world that lives, renders and pauses · **G3** checkpoint replay and crash/retry recovery ·
**G4** CPU/Metal parity · **G5** visual review · **G6** 30 fps with p95 input latency ≤ 100 ms ·
**G7** the 400k scale interval · **G8** eight-hour endurance · **G9** research claims · **G10** export alignment.

The first useful slice is a complete cycle. Source energy enters the field; organisms sense it; independent
networks decide; chemistry causes gain, loss and motion; paid emission changes the field; reproduction produces a
mutated child; death releases resources; and the result appears live through FrankenManim. A small authentic
ecology comes before any broad infrastructure.

---

## Planned command surface

**Partly built** (§14.6). The commands marked "(exists)" below exist, as does `flife-studio` (FL-018, macOS); the
rest are later work items. See what this machine can run, then try the real preset headlessly, as frames and video,
then live:

```bash
cargo run --release -p flife-cli -- capabilities
cargo run --release -p flife-cli -- --list-features
cargo run --release -p flife-cli -- validate presets/reference-small-world.toml
cargo run --release -p flife-cli -- validate presets/supercolony-v2.toml
cargo run --release -p flife-cli -- run presets/reference-small-world.toml --ticks 1024 --every 128 \
    --metrics-every 128
cargo run --release -p flife-cli -- run presets/supercolony-v2.toml --ticks 1024 --disable vascular-field
cargo run --release -p flife-cli -- run presets/morphogenesis-tissue-v2.toml --ticks 1024 --v1-compat
cargo run --release -p flife-cli -- render presets/reference-small-world.toml --ticks 2560 --every 4 \
    --width 1080 --height 1080 --out frames --video world.mp4
cargo run --release -p flife-cli -- render presets/reference-small-world.toml --ticks 1200 --every 1200 \
    --color energy --density --out frames-energy
cargo run --release -p flife-studio -- presets/reference-small-world.toml --width 960 --height 540
cargo run --release -p flife-studio -- presets/reference-small-world.toml --offscreen 20 --offscreen-zooms
cargo run --release -p flife-studio -- presets/reference-small-world.toml --timeline session.ndjson
cargo run --release -p flife-studio -- presets/reference-small-world.toml --export session.ndjson --out export \
    --export-size 4k --export-fps 60 --export-mp4
cargo run --release -p flife-studio -- presets/reference-small-world.toml --run studio-run
cargo run --release -p flife-cli -- resume studio-run --until 20000
cargo run --release -p flife-cli -- render --run-dir studio-run --ticks 1200 --every 4 \
    --width 2160 --height 2160 --fps 60 --out frames-run --video run-4k60.mp4
cargo run --release -p flife-cli -- render --run-dir studio-run --at 1000 --ticks 512 --every 4 \
    --width 1080 --height 1080 --out frames-history
```

Run these from the repository root. The Studio draws through Metal into an AppKit window, so it must be built
and run on the Mac itself. On a machine with the `rch` cargo shim, `cargo run -p flife-studio` is sent to a Linux
build worker instead, and from outside the repository it fails with `RCH-E415 ... manifest does not exist`.
`scripts/studio.sh` takes the same arguments, works from any directory and keeps the build local:
`scripts/studio.sh presets/confluent-world.toml --color lineage-energy --look sphere --no-field`.

`presets/interactive-world.toml` is the Interactive profile's world (§19.5): 25,000 founders on 256 × 256 × 33,
its source power chosen by FL-034's declared experiment E1 (`experiments/fl034/README.md`). Its populations
settle at about 22,000 to 25,000 after an early bottleneck. Open it the same way:
`cargo run --release -p flife-studio -- presets/interactive-world.toml`.
`presets/desktop-world.toml` is the Desktop ecology profile's: 100,000 founders on 512 × 512 × 33 with F16
weights, at the Interactive preset's energy per area, which FL-034's experiment E2 tested and adopted. All 8
of E2's runs at its power settled at 91,664 to 99,361 live by tick 8,192. With all 100,000 founders alive, on
16 workers of an M5 Ultra, it stepped at 9.8–10.2 ticks per second on `torch`, which `auto` took there until
`024cd5d`, against 8.9–9.0 on the CPU reference (`tick_throughput`, ticks 32–160). Three rounds of host-side work
(commits cb48588, 31ea27b and c1ab2f8, each reaching the same tick-160 digest) then took it to 23.3–24.2 ticks per
second with `--controllers metal` on 16 workers, over the same ticks on a shared host (bead flife-2je), from 8.7
before them. Since `024cd5d` that is `auto`'s choice on 16 workers of a Mac.
That is still short of 30, so it is a world to study, not yet one to watch at frame rate.

Beside the Desktop profile sit two additional scale presets: `presets/desktop-multirate-4t.toml` (`FL-046`, the separately named 4-tick multi-rate profile, `experiments/fl046/README.md`) and `presets/screenshot-world.toml` (`FL-045`, 400,000 founders with 9,988 independent F16 parameters each = 4.00 billion parameters on a 1024 × 1024 × 33 field, `experiments/fl044/README.md`, `experiments/fl045/README.md`). On Apple M5 Ultra, the fused Metal controller kernel sweeps all 400,000 independent networks in 14.54 ms/tick (68.8 sweeps/s, 549.4 GB/s), while full-tick 400k throughput remains host-CPU-bound below Gate G7's 30 ticks/s target (`flife-5ux`).

`presets/confluent-world.toml` is the world the website's film shows: the contact model, below, at a finer
scale than `contact-world`. Its field cells are a quarter of `contact-world`'s width (320 × 320 on an 80-unit
torus), so each holds about 2.6 organisms where `contact-world`'s hold about ten, and every speed,
acceleration and sensing scale is divided by four with them. Its bodies are 0.25 units across, one field
cell. Food is plentiful, so its 262,144 organisms sit at the ceiling, and children land up to 2.5 units from
their parent, so colonies fill the torus. Coloured by founder lineage, its tissue falls into saturated
domains of one colour, each with its own labyrinth, foam or packed spheres; the film lights each organism's
lineage colour by its own energy (`--color lineage-energy`), so well-fed patches show pale and starving ones
dark. Against the corrected image statistic of the reference screenshots it scores 0.74 on seed 42 and 0.81–1.57 on three seeds the search
never saw. Scored the same way, `tissue-world` scores 1.03 and 1.82–2.25, and `contact-world` 1.93 and
1.92–2.68. `experiments/showcase/README.md` (stage E) has every trial and what the choice does not show.
The Studio opens it from its 10,954 founders, drawn as the film draws it (keys 1 to 7, plus 8 and 9 on v2, R and F change that):
`cargo run --release -p flife-studio -- presets/confluent-world.toml --color lineage-energy --look sphere --no-field`.

`presets/contact-world.toml` is `tissue-world`, below, under a different model, `field-ecology-v1-contact`.
Plan §5.4 gives the contact model one added rule: every organism is a body 0.45 world units across. After each
tick, overlapping bodies push apart, and bodies within 1.5 diameters pull together by the square of how alike
their heritable chemical affinities are. The rule moves positions only, never energy, and its numbers sit in
the preset's `[contact]` table.

Lineages sort by their chemistry, as tissues sort by adhesion. The world grows tissue with single-file
membranes, rings and foam, and domains of one colour with dark gaps between unlike neighbours. Drawn with
`--look sphere` at the body's radius, it looks like the reference screenshots' close-ups. Its bodies stack
about three deep rather than pack, because the summed pull outweighs the soft push. A second variant,
`field-ecology-v1-contact-inhibition` (plan §5.4), resolves overlap in extra push-only sweeps and packs them,
but so far grows coarser structure; stage D of the same notes has the trials. A third,
`field-ecology-v1-contact-sorting`, also pushes unlike chemistry apart; on the film's world it grows no frame
nearer the references (stage E's further trials). `experiments/showcase/README.md`
(stage C) states how the table's numbers were chosen. It also says what the choice does not show: its image
statistic rates `tissue-world` closer, and held-out seeds merge less.

`presets/tissue-world.toml` is the ecology both are built on, without bodies: 10,954 founders on
128 × 128 × 33 at Δt = 1/32 s, whose population grows to 110,000–170,000 under a ceiling of 177,536. Organisms
return about half of what they eat to the field as emission, in a chemical composition their networks choose
and kin choose alike. Each lineage paints its surroundings with its own chemistry and grows into a
single-colour colony. At this density the colonies merge into a nearly continuous tissue with membranes, voids
and mesh walls.

Unlike the profile presets, its parameters were chosen by an outer search, stage W. Stage W ran 233 small
worlds and scored each that lived by its distance from 14 image statistics of the reference screenshots, and
then a person chose by eye. The organisms have no aesthetic fitness; the search only picked the constants.
Seeds the search never saw grow the same colonies, though they merge less.

Two controls show where the structure comes from. With the controllers' decisions zeroed, nothing is emitted
and the world fills with a featureless haze. With fresh offspring instead of inherited genomes, the
population dies out.

`presets/colony-world.toml` is stage W's sparser world: discrete colonies on a black field, held at a
binding ceiling by `refuse-excess-births-v1`, plan §7.5's exhibition policy. `presets/showcase-world.toml` is
the search's first choice: membranes, rings and crescents, which inherited chemistry makes without the
networks. `experiments/showcase/README.md` states every selection, every sample's score and the held-out
seeds.

Two authored `field-ecology-v2` presets (`V2-17` Stage-2 bundles; **Observed** 104/104 Stage-2 runs and honest Four-Claims results + residuals in `experiments/v2-emergence/README.md`) sit beside them:
- `presets/morphogenesis-tissue-v2.toml` (Bundle A, `tissue`, `[contact]`): 10,954 founders, ceiling 262,144,
  320 × 320 × 33 field on an 80-unit torus, 14 active features (108 inputs, 40 actions, 44 raw outputs), drawn in
  `cell-state-v1`.
- `presets/supercolony-v2.toml` (Bundle B, `supercolony`, strictly `INV-08` pure-field, no `[contact]`):
  16,384 founders, ceiling 262,144, 320 × 320 × 34 dual-carrier field with Murray vascular conductances,
  11 active showcase features (108 inputs, 40 actions).
- `presets/living-ecosystem-v2.toml` (pure-field multi-trophic flagship, strictly `INV-08` pure-field, no `[contact]`, `experiments/v2-ecosystem/README.md`):
  32,768 founders, ceiling 131,072, 320 × 320 × 34 dual-carrier field with conserved lytic toxicity predation (`0.80` recycled to `-a_victim` lysate), free-space 2D neural steering, Carrier-1 trail steering, 4D epigenetic memory, and pure-field Hippo crowding (112 inputs, 40 actions, 48 raw outputs, drawn in `founder-lineage-energy-v1`).

The Studio opens running (`--paused` to start paused). Space runs or pauses, → or `.` steps one tick while paused,
and Esc or ⌘W closes. It prints `frankenlife.studio.v1` NDJSON (status changes, a per-second frame summary, a `view`
record per style change and the closing world digest). With `[presentation] show_clock_telemetry` set, as in the
preset, a per-second `clock` record gives the honest clocks: the ticks committed per wall second, simulated seconds
per wall second and frames drawn per second (FL-024). The window draws the same in its top-left corner, as
text over a dark plate: running or paused at the shown tick, those clocks, plan §14.1's persistent telemetry (the
live population and its parameters, the controller cadence and full evaluations a second, genome memory and
headroom, births, deaths, capacity pauses and faults, the energy injected, taken up and dissipated with the
ledger's residual, the model, seed and checkpoint; a `telemetry` record a second carries the same), the colour
mapping's key (such as `energy ■ 0 ■ 1 ■ 2 ■ 4 ■ 8 ■ 16`, each square in its colour), the armed brush and the
selected organism. Drawn offscreen through the Metal
route, the key's squares are their colours exactly without the bloom; the preset's bloom moves them by up to 16
levels. The organisms glow over the energy field they feed on, in
the configuration's colour mapping (`[presentation] color_mapping`, lineage in the preset). The style keys work
while running or paused, and change only the picture:

| Key | View |
|---|---|
| 1 to 7 | colour by lineage, energy (dark to bright), generation (logarithmic), motion (hue for heading, strength for speed), topology (catalog member), chemical affinity (grey for none; like chemistry, like colour) or lineage lit by energy (the lineage's colour, black with no energy, white with about 1.8 times what a birth needs) |
| 8, 9 | on `field-ecology-v2` with `v2-visual-mappings` enabled: colour by recurrent cell state (`cell-state-v1`) or apical-basal polarity (`polarity-v1`, plus apical ticks in sphere mode); no-op on v1 or when disabled |
| R | the next look: glow, then raw (no halos, linear grey field), then sphere (raw, each dot shaded as a sphere) |
| D | density per screen bin instead of dots |
| F | show or hide the field |
| C | cycle the field overlay: energy, chemical composition (hue for chemistry, brightness for energy), then chosen component; on `field-ecology-v2` with `v2-visual-mappings` enabled, also cycles `trail-carrier` (Carrier-1 pheromones) and `vascular-conductance` (Murray vessels) |
| `[` or `]` | the field's chosen component: one moment channel per unit energy, blue (against) through pale to red (along), brightness for energy; again, the previous or next of its 32 channels |

E arms the energy brush, X the removal brush, M the material brush and I the introduction brush (the same key
again disarms). With one armed, a click adds 64 units of declared energy to the field cell under it; removes the
organisms within 12 points of it on screen, their energy recycled as a death's; adds 64 units of material whose
composition is the selected organism's affinity direction, the material it converts best; or introduces 8
founder-drawn organisms there. With E, M or X armed, a drag draws a disk instead of panning: press at its centre,
drag out its radius, and release to add energy or material across the disk, or remove the organisms in it.
Energy and material amounts are totals across the disk's cells, including across the torus seams; a disk too
small to contain a cell centre uses the cell under the press. Material requires a selected organism.
`-` and `=` halve and double the armed
brush's amount (1 to 4,096 energy) or count (1 to 64 organisms), and with the removal brush armed `/` sends the
removed energy elsewhere in turn: recycled as a death's, dissipated, or taken out of the modeled world. While one
is armed, the overlay says what a click at the pointer would do, or the release of the disk being drawn: the
energy it adds, in the model's units, and the cell or disk it lands in, in world units; or for removal, the radius about
the pointer (or the press) and where the removed energy goes. The world shows where: the cell is outlined in
amber, an energy or material disk in amber, or the removal's disc in red. Each click or drawn disk is one command,
with the amount captured at release: a `submitted` record names the
boundary it will apply at, with its amount, count or disposition, and a `finished` record the tick it applied at
and the energy it moved.

Headless `flife run` and `flife branch` accept area brushes as
`--inject-region TICK:X,Y:RADIUS:AMOUNT` and
`--inject-material-region TICK:X,Y:RADIUS:AMOUNT:K=V,...`. For resource perturbation experiments,
`--edit-source TICK:SOURCE:POWER:K=V,...` replaces an existing zero-based source's power and chemistry at a
chosen boundary. For example, `--edit-source 100:0:0:0=0` disables source 0; a later
`--edit-source 200:0:64:0=0.5` restores supply at 64 energy per simulated second with the stated composition.
Unspecified chemistry channels are zero. Source paths and support remain fixed, edits survive checkpoints and
branches, and explicit power overrides that source's oasis schedule. Both changes are ordinary recorded commands.

Use `--shift-source TICK:SOURCE:DX,DY` to move a source's current and future trajectory by signed world units.
For example, `flife branch runs/colony runs/moved-food --at 400 --shift-source '400:0:32,-16'` starts a
resource-location experiment from the exact saved population. The source wraps around the world and keeps its
seeded speed, motion phase, power, chemistry and oasis schedule. Its first shifted deposit occurs during the
step from tick 400 to 401; existing field material stays where it was. Shifts compose in command order and
survive checkpoint, branch and journal replay. The flag works on `run`, `branch`, `resume` and `step`;
experiment protocols accept `kind = "shift-source"`, `tick`, `source` and `displacement = [dx, dy]`.

V2 worlds with the trail carrier enabled also accept
`--inject-trail-region 'TICK:X,Y:RADIUS:AMOUNT:K=V,...'` on `run`, `branch`, `resume` and `step`.
For example, `--inject-trail-region '400:64,64:8:10:0=1'` adds a total of ten units of external energy
with channel-zero composition to an eight-world-unit-radius periodic disk. Channels run from 0 through 7,
and the composition's norm cannot exceed one; `0=0` requests energy without a directional moment.
This changes the trail carrier while leaving nutrient material alone. The exact command survives checkpoint,
journal, branch and timeline replay. Experiment schedules use `kind = "inject-trail-region"` with
`tick`, `center`, `radius`, `amount` and an eight-element `direction` array.

To deplete existing material, use
`--remove-field-region 'TICK:CARRIER:X,Y:RADIUS:FRACTION'`, where `CARRIER` is
`nutrient` or `trail`. This enables local resource-depletion and signal-erasure experiments
while preserving the organisms in the region. For example:

```bash
flife branch runs/colony runs/trail-erased --at 400 \
  --remove-field-region '400:trail:64,64:8:1'
flife compare runs/colony runs/trail-erased --at 400 --until 512 --every 16
```

A fraction of `1` clears that carrier's energy and signed moments in the periodic disk;
`0.5` removes half, subject to F32 rounding, and `0` leaves every field bit unchanged.
Fractions must be finite and between zero and one. The command uses cell centres and the same
containing-cell fallback as injection brushes. It runs after transport and source deposits, before
organisms sense and consume the field. Field injections and removals at that phase follow their
sealed command order. Future sources, emissions and transport can replenish the cleared region.
The actual energy removed is recorded as `command-removal`; the other carrier is unchanged.
Nutrient depletion works in both model families, while trail erasure requires `dual-carrier-trails`.

The flag works on `run`, `branch`, `resume` and `step`; retries retain their command identity.
Experiment schedules use the same operation:

```toml
[[conditions.interventions]]
kind = "remove-field-region"
tick = 128
carrier = "nutrient"
center = [16.0, 16.0]
radius = 6.0
fraction = 0.5
```

Command outcomes report the energy actually removed. Pair treated runs with their controls using
`flife trajectories` to inspect subsequent population, energy and spatial recovery.

In the Studio, **Shift+M** arms the trail brush when the world has the trail carrier enabled.
Select an organism, then click for a disk of radius 12 screen points or drag its radius. The brush uses
the normalized eight trail-channel components of the inspected organism's affinity as its composition
template; this is separate from the direction that its controller chooses to emit. The preview names
Carrier 1, the total external energy, radius and all eight signed composition values. `-` and `=` adjust
its own amount from 1 to 4,096 energy units, initially 64. A missing or zero trail-channel affinity
produces an explanation and no injection. Unsupported worlds report that the trail brush is unavailable.
Plain M retains the nutrient-material brush, and T retains camera tracking. Trail interaction is independent
of the optional `v2-visual-mappings` feature; with those mappings enabled, C can display `trail-carrier`.

**Shift+E** arms nutrient-field depletion. **Shift+R** arms trail-field depletion when its carrier is
enabled. Click for a 12-point-radius disk or drag to draw the radius; these tools require no selected
organism. `[` and `]` choose 25%, 50%, 75% or 100% removal, initially 100%, with a separate remembered
setting for each carrier. The preview shows the carrier, fraction and world-space radius, and the disk
uses the removal outline. Each release submits one recorded field-removal command with those settings.
Changing tools or losing pointer capture cancels an unfinished gesture.

S opens the source editor. `[` and `]` select an existing source; its cyan ring marks the sampled
one-sigma radius of the next deposit, with the observation tick and power shown in the overlay.
`-` and `=` change a local power draft, bounded to eight halvings/doublings of the inspected power;
one further downstep turns the source off. A source already off can be turned on again.
Select an organism before opening the editor, then `/` copies its inspected affinity into the chemistry
draft. A click over the world applies the displayed power and chemistry at the next open tick boundary.
This sets an absolute power, including for a time-varying oasis. A drag instead shifts the selected source's
entire path by the previewed world displacement, retaining its power, chemistry, speed and motion phase.
Changing sources or tools discards an unfinished drag. Draft keys alone never change the world.
The editor refreshes one bounded source snapshot after a step and once a second while running;
refreshing the observation preserves the explicit draft. S again closes it. Both applied operations use
the normal command journal, checkpoints and Cinema timeline replay.

G arms the measuring tool instead (plan §14.3's temporary measurement region; G again, or a brush key, puts it
away). A click places the disk a removal click there would take, and a drag draws one, outlined in cyan. Nothing
changes: the session reports what the disk holds at its committed tick, exactly the organisms a removal of it
would take, their energy and their lineages, and the nutrient and trail energy in the cells under it. The
two-line overlay reads, for example, `r 4.56 world units  tick 5,120  3 lineages  1,064 cells` and
`energy: 17 organisms = 41.2  nutrient 700.2  trail 112.2`. Here `r` is the radius; `trail off` means the
carrier is unavailable, while `trail 0.0` means enabled and empty. The `measured` record retains the
aggregate `field_energy` and adds `field_carriers: { nutrient, trail }`, with an unavailable trail recorded
as `null`. Both readings refresh once a second while the world runs and after each step. Paused, measure
a colony before erasing it with the same disk: the removal applies at the tick measured, and its `finished`
record moves exactly the organism energy measured. Studio `telemetry` records also carry whole-world
`organism_energy`, `field_energy` and `field_carriers` at their stated `shown_tick`.

T tracks the selected organism: the camera keeps it at the centre while the world runs. A click also follows its
line of descent (plan §2.2), and while tracking, when the organism dies, the selection and the camera move on to
its heir, the descendant then alive fewest generations below it and then the eldest. A `following` record names
the line when the click is answered and a `handed` record each hand-off. Following is observer state, outside
every digest and checkpoint, and so far it has run only offscreen.

`--offscreen SECONDS` runs the same Studio for that long with no window (FL-024). It renders each frame through
the same Metal route at `--scale` pixels a point (2 by default), reads it back and closes. Its `end` record gives
the frames' work times and, with `--offscreen-zooms`, a camera move's latency from its arrival at a random moment
of every third frame interval to the end of the frame that drew it. On the preset (1920×1080 points, its
controllers on the CPU reference with 16 workers) on a shared M5 Ultra it drew 30.00 frames a second at 1x
(latency p95 51.6 ms) and 29.79 at 2x (3840×2160, p95 59.9 ms). That is G6 offscreen. In a window, with AppKit's
delivery and the present, it is not yet measured. The Studio's frames start on a fixed schedule. Each frame used to
wait a period from its own start, so every timer oversleep delayed all later frames: in the same runs that drew
27.9 and 28.3 frames a second.

`--timeline FILE` records what the Studio presented (FL-023, live capture), one `frankenlife.timeline.v1` record a
line. That is every change a frame makes to the view (drawable, density, overlay, style, camera, selection, the
epochs shown and how far the display is between them) and every frame drawn with its tick and wall time, the
commands as the session accepts and applies them, and on a clean close the world it closed on. `--export FILE --out
DIR` opens no Studio and no window. It founds the world again (or restores the checkpoint a resumed Studio started
from), steps it with those commands at those ticks, and
redraws every frame through the same Metal route. Each frame lands in DIR as a PNG, byte for byte the frame the
Studio rendered. The frames on a constant clock (`--export-fps`, the preset's 30 by default) become
`capture.y4m` (BT.709 limited 4:2:0), its repeated and dropped frames declared. With `--export-mp4`, the ffmpeg
on the `PATH` also encodes that video as H.264 into `capture.mp4`, which plays where y4m does not. The samples are
tagged with what they hold, not converted, and an ffmpeg without libx264 is refused before anything is written. A
`manifest.json` gives the timeline's and configuration's hashes, the ticks shown, the closing digest, the ffmpeg
that encoded the MP4 and each file's SHA-256. An export that reaches another world than the Studio's is refused,
and neither command writes over a file. FL-050 adds Cinema export controls directly onto `--export`:
`--export-size 1080p|4k|WxH` (admitted up front against `maximum_total_bytes` per FL-043/INV-15),
`--export-every-ticks N` (exact simulation-time sampling with zero dropped or repeated slots), and
`--export-camera FILE` (smooth torus-seam JSON keyframe path). Plan §13.8's other export modes are the command
line's: `flife render` draws a configuration on simulation time, and `flife render --run-dir` draws a kept run from
where it would resume, or from an exact earlier tick with `--at TICK`. `--ticks N` advances N ticks from that
starting state; camera keyframes remain on the run's absolute tick clock. Historical start records identify
the requested tick, the state checkpoint, and, for volatile runs, the checkpoint supplying the newer command
history. Gate G10 remains open until central verification closes FL-050.

New timelines recorded while resuming a saved run include the restored checkpoint's SHA-256.
After moving or copying the run, rerender from its new location with `--export-source-run`:

```sh
flife-studio archived-run/config.toml --export recorded.ndjson --out rerendered \
  --export-source-run archived-run --export-every-ticks 4 --export-size 1080p
```

Replay checks the checkpoint contents before creating the export directory. The original timeline
and its recorded source remain intact, and the export separately identifies the source it used.
Copy the complete run, including its checkpoint store; a configuration file alone does not contain
the saved population. Older timelines without a checkpoint hash still replay at their recorded
location, but cannot use the source override. Timelines that began from fresh founders do not need
a saved source and refuse that option.

`--run DIR` keeps the Studio's session in a new run directory (FL-024), as `flife run --run-dir` keeps a run: the
configuration, the command journal (every brush applied is a journaled command under `write-ahead-before-apply`)
and checkpoints at the configured interval. The founding one comes first; while the world runs, the Studio holds
the session at each multiple of the interval, takes the checkpoint there and lets it run on, so its checkpoints land
on exactly the ticks `flife run`'s would. A brush stroke made while the world is paused first checkpoints the
boundary it will apply at, unless that boundary already has one, so `flife branch DIR CONTROL --at T` makes a
control from the exact pre-intervention world, holding every command before the stroke and none made at T.
Closing publishes the closing boundary and suspends the session, so a stroke still pending applies when the run is
resumed. The window's telemetry names the newest checkpoint's tick, and the NDJSON carries a `checkpoint` record
each. `flife resume`, `flife branch` and `flife inspect` (`--weights` included) take the directory: resuming it
reaches exactly the world an uninterrupted session would. `flife-studio --resume DIR` opens it in the Studio again
where it closed. With `--timeline`, the timeline names the checkpoint it resumed from, which stays pinned in DIR,
and `--export` (given `DIR/config.toml`) replays it from there.

`render` and `flife-studio` take the same choices as `--color` (v1's seven mappings plus `cell-state` and
`polarity` on v2), `--look glow|raw|sphere`, `--density`, `--no-field` and `--field-mapping`
(`energy`, `composition`, `component-C` for C from 0 to 31, plus `trail-carrier` and `vascular-conductance` on v2).
Every style renders the same world: nine styles of one 1,200-tick render all end at the same digest.

`--controllers metal` evaluates the organisms' controllers on the Mac's GPU, `torch` on FrankenTorch's serial CPU
population kernel on the world's own workers (FL-025, any host), and `cpu` keeps them on the CPU reference; `metal`
refuses to run without a Metal device. `auto` (the default) takes Metal where the host has it and the world uses at
most 16 CPU workers. With the F16 weights packed for the GPU (`6980c2f`) and the CPU's Phase 5 and fused chemistry
running while the GPU evaluates (`99962d9`), Metal measured 1.04–1.77× `torch` on 16 workers across seven presets,
and 1.27× (Desktop ecology) and 1.65× (Interactive) on eight (M5 Ultra under other load, 2026-11-26, not held to
the 5% cv bar). Otherwise `auto` takes `torch` at up to 64 workers on Apple silicon, where it measured faster than
the reference on 8, 12 and 16 workers, and at up to 4 elsewhere, where Linux x86-64 measured it faster only on one
and four (below). On Apple silicon it also takes `torch` on any number of workers for a world of at least 25,000
organisms, where the controllers are most of the tick: on 16 workers of an M5 Ultra it measured 1.02–1.03× the
reference at 25,000 and 1.09–1.15× at 100,000 (`flife-backend-metal`'s contract has the runs). Whatever the
choice and the `--cpu-workers` count, the world is the same bit for bit; the run's `start` record names the
backend and `end` counts what it evaluated. Before `99962d9`, measured over 512 ticks of the preset on an M5 Ultra
under other load (median of three interleaved runs, cv ≤ 2.5%), with all 4,096 founders alive:

| `--cpu-workers` | `--controllers cpu` | `--controllers metal` |
|---|---|---|
| 1 | 41 ms per tick | 18 ms per tick |
| 16 | 12.9 ms per tick | 13.7 ms per tick |

On one worker the controllers are about three quarters of a tick, and the GPU halves it. On 16 workers they were
already spread thin, and the tick was bound by its serial phases (chemistry, uptake, deposits, invariant checks).
There the GPU freed CPU cores but did not shorten the tick until `99962d9` ran Phase 5 and the chemistry during
its evaluation. The Studio, whose presentation uses the same GPU, measured slower with Metal under FrankenManim
`dfdc7d18` (72 against 119 ticks per second). With `f401a947`'s lighter Metal frames it is level: 132 against 120
at 960×540 and 152 against 161 at 1,920×1,080, four interleaved runs each.

Before the packed weights and the overlap, `torch` measured in one process next to the reference and Metal
(`flife-backend-metal`'s `tick_throughput` example: eight 20-tick blocks per world in rotating order after 40
warm-up ticks, the digests equal after every block, nothing deferred; M5 Ultra under other load). Whole ticks
against the reference:

| `--cpu-workers` | `torch` | `metal` |
|---|---|---|
| 1 | 1.62× | 2.22× |
| 4 | 1.26× | 1.32× |
| 8 | 1.10× | 1.04× |
| 16 | 1.01× | 0.94× |

At 8 and 16 workers the samples varied by more than 5%, so those rows show no admissible difference. On one
worker Metal is clearly faster than `torch`. On four it led by 5% while its own samples varied by 5.1%. So `auto`
keeps Metal where the host has it. On Linux x86-64 (one invocation per worker count, every row's cv at most 4.5%)
`torch` was 1.41× on one worker, 1.11× on four and 0.91× on eight. On 16 workers of a Threadripper PRO 5975WX at
`f938485` (2026-11-26) it was 0.86× and 0.84× on the Desktop ecology preset's 100,089 organisms, with no block
faster and every cv at most 2.9%, and no run on 16 or 8 workers there or on an EPYC 7282 showed it admissibly
faster. So off Apple silicon `auto` takes `torch` at up to four workers (`flife-backend-cpu`'s and
`flife-backend-metal`'s contracts have the rows).

`flife render` encodes each frame's PNG on its own thread (up to four at once) while the world steps and the next
frame draws. The files are byte-identical to encoding them one by one, and 128 ticks at every second tick, 1,280²,
took 6.3 s instead of 12.8 s (median of four interleaved runs each; all eight runs wrote the same frames and world).
FrankenManim `dfdc7d18` then skips its polygon clipper for triangles wholly inside the view, most of the energy
field's mesh, with the clipper's exact bytes. That halves the CPU frame (45 to 21.5 ms at 1,280² with 4,096 alive)
and takes the same render to 3.95 s from 5.42 s, with the same PNG bytes. It also lifts the Studio from 14.8 to 19.6
presented frames per second at 960×540.
FrankenManim `f401a947` gives its Metal 3D kernel per-tile triangle lists, so a pixel no longer walks every triangle
of the field's full-screen mesh. The Metal frame went from 166 to 28 ms at 1,280² (median of four interleaved runs,
the same CPU and Metal frame bytes as before in every run). The Studio, which draws through that route, now presents
29.0 frames per second at 960×540 against its 30 fps pacing, up from 20.4, with about 10% fewer ticks per second
(141 against 160), since it lowers and presents 42% more frames.
For `flife render` the Metal route is measured and not adopted. It is now level with the CPU route (28 against 23 ms
at 1,280², 32–34 against 30–41 ms at 2,160²), and its frame differs from the CPU frame by one in about 0.02% of the
bytes, so it would change the written frames (`cargo run --release -p flife-cli --example frame_routes`). The full surface, as planned:

```bash
flife --list-features       # print all 21 field-ecology-v2 feature slugs, bundle defaults, INV-08 status and ABI impact (exists)
flife validate <config>     # range-check a config (with optional founding V2 toggles); report memory admission (exists)
flife capabilities          # what this machine and build can run, each route run against the reference, with explicit refusals (exists)
flife run <config>          # a headless run; accepts founding --disable/--enable/--v1-compat (exists)
flife step <run-dir>        # advance a run N ticks (default 1) past its newest durable tick, its journal replayed first (exists; refuses V2 toggles, INV-14)
flife inspect               # a saved run's exact tick, replayed when needed; every organism and cell (exists)
flife commands <run-dir>    # inspect accepted interventions, payloads, pending work and terminal outcomes (exists)
flife run --run-dir | resume  # durable, verified world state and exact resumption (exists; resume refuses V2 toggles, INV-14)
flife branch                # control and intervention branches from one checkpoint (exists)
flife compare <control> <treatment> # aligned branch trajectories and treatment-minus-control differences (exists)
flife experiment            # seed ensembles, sweeps and ablations against a control, every run cataloged (exists)
flife discover              # a pinned discovery bundle: reference, selection, thumbnail, full-world export, local package (exists)
flife transplant            # a local package grafted into a founded host, as a run that resumes (exists)
flife analyze <dir> <dir>…  # experiments' cataloged effects pooled by condition, refused unless comparable (exists)
flife v8 run | search       # field-ecology-v8 worlds: counts, pictures, films and checkpoints; random draws of its constants (exists)
flife render                # simulation-time frames and video through FrankenManim (including 4K60 and V2 overlays); render --run-dir continues from checkpoint (exists)
flife trajectories <dir>   # paired metric curves from one experiment's verified recorded observations (exists)
flife-studio <preset>       # the interactive microscope + headless 1080p/4K Cinema --export (exists, macOS)
```

Saved runs accept new interventions through `resume` and `step`, using the same energy, material, removal,
introduction, region and source-edit flags as `run`. Each target is an absolute committed boundary; a brush
targeting tick 256 applies during the step from 256 to 257. New IDs follow the recovered command history.
Use `--command-id-start` to choose IDs that can be retried with identical payloads after a lost response;
the emitted `command-accepted` records report each ID, effective boundary, retry flag and current status.

```bash
flife run presets/reference-small-world.toml --ticks 256 --run-dir runs/colony --checkpoint-every 64
flife resume runs/colony --until 384 --inject-region '256:64,64:8:10' --command-id-start 100
flife step runs/colony --ticks 16 --edit-source '384:0:0:0=0'
flife inspect runs/colony --at 300 --field
```

For a wall-clock endurance run, `flife run presets/screenshot-world.toml --run-dir runs/soak --wall-seconds 28800`
drives the saved world for eight hours. `flife resume runs/soak --wall-seconds 3600` observes another hour
starting from the recovered boundary. The clock starts after command admission and the opening checkpoint.
Subsequent checkpoints and metrics count toward the interval. An in-flight tick finishes before the owner
saves the final checkpoint. The end record and saved manifest identify the opening tick, requested seconds
and elapsed milliseconds. Each interval also records process resident-memory samples, the longest gap
across samples and the observed trend. A capacity pause, fault or operator interrupt saves its partial
interval with its own outcome. The run directory keeps a full manifest for each distinct observation in
`intervals/<opening-tick>-<closing-tick>-<sha256>.json`. The hash covers the file's exact bytes.
These observations survive later resumes, including a zero-tick resume that replaces the latest
`manifest.json`.

Use `commands` to reconcile an uncertain response or inspect future interventions. Cancel pending work with
`--cancel-command ID` on `resume` or `step`; a zero-tick step saves the cancellation without advancing the world.
Cancellations and additions are checked together, and cancelling a queued command can free capacity for its
replacement. Repeating a requested cancellation returns its original outcome without applying or recording it again.

```bash
flife step runs/colony --ticks 0 --inject '500:20,20:4' --command-id-start 200
flife commands runs/colony --pending
flife step runs/colony --ticks 0 --cancel-command 200
flife commands runs/colony --id 200
```

`inspect --at` reconstructs the requested tick using checkpoints and recorded commands, including cancellations.
Its header reports the actual inspected `tick` separately from the source `checkpoint`; reconstruction from a
founded run's initial state reports `checkpoint: null`. Inspection does not change the saved run. Without
`--at`, it reads the newest valid checkpoint.

For a large world, `flife inspect runs/colony --summary` prints the whole-world header.
Add `--field`, `--weights ID`, `--ancestry ID` or `--diagnostics` to request those records.
Use `--organism ID` instead of `--summary` to load detailed organism rows for selected live IDs.
Repeat the option for several IDs. Each appears once, in ascending order. The population count,
energy totals and digest always describe the entire world at the inspected tick.
The header's `field_carriers` object separates `nutrient` and `trail` energy while `field_energy` retains
the aggregate. Trail is `null` when the world has no trail carrier and `0.0` when that carrier is enabled
but empty. Run metrics expose the same split at `window.holdings.field_carriers`, including samples
taken before any new tick after founding or recovery.

Keep descendant counts and retained ancestor paths across checkpoints with `--trace-ancestry`. Studio traces
automatically; headless runs opt in before their memory admission. Once saved, the index continues through
`resume`, `step`, and branches even when the flag is omitted. It never changes the world's scientific digest.

```bash
flife run presets/reference-small-world.toml --ticks 256 --run-dir runs/traced --trace-ancestry
flife resume runs/traced --until 512
flife inspect runs/traced --ancestry 42
flife inspect runs/traced --at 500 --ancestry 42 --ancestry 43
# Begin tracing an existing untraced world without advancing it:
flife step runs/colony --ticks 0 --trace-ancestry
```

Use live organism IDs from `inspect` in place of 42 and 43. Each `ancestry` record reports the inspected tick,
the original trace start (`since`), children and descendants born and still living, up to eight retained
ancestors, and the count beyond that path. A dead ancestor is retained where surviving lines meet; single-line
dead ancestors may be pruned. Enabling tracing later cannot recover earlier births or already-lost ancestry.
An older checkpoint without a trace, including reconstruction from founding when no traced checkpoint remains,
reports ancestry as unavailable. Missing organisms are refused before output. At most 256 selected ancestry
queries are admitted at once; inspection never begins a trace or changes the saved run.

Compare a saved run with its intervention descendant, or compare sibling or cousin branches, at matching
committed ticks, including their recorded interventions and cancellations.
The comparison can privately continue both branches beyond their last saved state; it changes no saved
checkpoint, command outcome or manifest. Counts and energy flows are reported for both sides, with exact signed
count differences and treatment-minus-control energy differences. The JSON also identifies the shared fork,
reconstruction checkpoints and start/end scientific digests.
Each side's `energy.field_carriers` and the paired `energy_difference.field_carriers` separate nutrient
and trail changes, so replacing removed trail energy with food cannot hide both changes in a total.

```bash
# Continue the saved-run example above, whose latest checkpoint is at tick 400.
flife branch runs/colony runs/treatment --at 400 --name treatment --inject-region '400:64,64:8:10'
flife compare runs/colony runs/treatment --at 400 --until 512 --every 16
# Track the colony inside the intervention disk alongside the whole-world totals.
flife compare runs/colony runs/treatment --at 400 --until 512 --every 16 --region 64,64,8
```

With `--region X,Y,R`, `region.samples` reports both sides and their signed differences at the same ticks
as the whole-world series. Each sample counts live organisms, distinct live founder lineages and field cells
inside the disk, and measures organism, field, nutrient and optional trail energy. The disk wraps across
world edges. Organisms are selected by position and field cells by their centres, using the Studio measurement
tool's rules. This lets you distinguish a local response to an intervention from an ecosystem-wide change.
To inspect those measurements during recorded playback, save the comparison as JSON, open both
simulation-time exports in `recording.html`, and load it under **Paired measurements**. The comparison and
recordings must end at the same tick and scientific digests. At each sampled tick, the player shows the
whole-world measurements and a separate table for the periodic disk, including its centre, radius,
counts and carrier energy. It preserves control/treatment roles even when the export folders are opened
in reverse order. Ticks absent from the comparison have no displayed measurements.
To measure one saved world at the same boundary, use
`flife inspect runs/treatment --at 512 --summary --region 64,64,8`. The single header includes
both global holdings and the selected disk's counts and energy. Omit `--at` for the latest checkpoint.

Both runs must have identical or compatible branch parameters and verified checkpoint ancestry. A parent must retain the exact
checkpoint its descendant names; siblings and cousins carry their common fork in their recorded lineage.
Start at or after both selected sessions' own forks. The final tick is always sampled;
increase `--every` for trajectories that would exceed 4,096 samples. A paired trajectory describes this
branch experiment; seed-ensemble effect estimates remain the job of `experiment` and `analyze`.

To test an evolved population under changed ecological parameters, copy its saved `config.toml`, edit the desired
rates, and supply the complete file to `branch --config`:

```bash
# In no-emission.toml, set [emission] maximum_fractional_rate_per_second = 0.0.
flife branch runs/colony runs/no-emission --at 400 --name no-emission --config no-emission.toml
flife compare runs/colony runs/no-emission --at 400 --until 512 --every 16
flife resume runs/no-emission --until 1024
```

The branch keeps the exact genomes, identities, held controller decisions, recurrent state, field and energy
ledger at the fork. Allowed changes cover emission rate and transfer efficiency; architecture mutation enablement
and probability; weight mutation, replacement, chemistry and sensing mutation rates; and basal, sensing, neural,
motion and birth energy costs. This supports controls such as no emission, fixed topology and no controller
complexity cost on an existing population. All other configuration fields must match, including the seed, model,
controller ABI, timestep, cadence, V2 features and capacity limits. The child stores its own configuration and
revision; inherited commands retain their original payloads and still apply at their recorded boundaries.
Comparisons report each side's configuration hash and the changed keys, and replay each side under its own rules.

Experiment worlds can run concurrently with `--parallel N`. When `--cpu-workers` is omitted and
`N > 1`, they share one automatic CPU budget: one worker per available core, up to 16. Each stage
admits at most that many concurrent worlds, also limited by the requested parallelism and its pending
jobs, then divides the worker budget across the admitted worlds. The operational `experiment-workers`
record reports the requested and admitted parallelism, pending jobs, and per-world worker allowance.
These scheduling choices do not enter job identities or the scientific `report.json`.

An explicitly sequential `--parallel 1` keeps each condition's configured worker count when
`--cpu-workers` is omitted. An explicit `--cpu-workers COUNT` or `--cpu-workers auto` instead assigns
that allowance separately to every concurrent world; choose the parallelism accordingly. Continuing a
fully cataloged stage starts no workers.

Add `--memory-budget-bytes BYTES` to limit the concurrent worlds' combined memory allowances.
Each admitted slot reserves the largest `[execution] maximum_total_bytes` among the stage's
pending conditions, after shard filtering and skipping completed jobs. For example, an 8 GiB
allowance (`--memory-budget-bytes 8589934592`) admits at most four worlds whose individual
allowances are 2 GiB. A world that cannot fit is refused before any job in that stage starts;
rerun with a larger budget to continue the same experiment. The `experiment-workers` record
also reports the aggregate budget, the per-world reservation and the admitted total.

This conservative reservation covers each world's full configured allowance, including room for
growth, and does not change its configuration. It bounds declared world reservations rather than
total process resident memory; leave room for the supervisor, catalogs and allocator overhead.
Omitting the option preserves the existing per-world memory admission. Reporting or continuing a
fully cataloged experiment does not require a new world reservation.

For recovery curves across an experiment's seeds, use its existing recorded observations:

```bash
flife experiment experiments/perturbation-recovery/spec.toml --out runs/repair --controllers cpu --parallel 8
flife trajectories runs/repair > repair-trajectories.ndjson
flife trajectories runs/repair --measure population,mean_speed,organism_morisita,field_gini > recovery-diagnostics.ndjson
flife trajectories runs/repair --measure nutrient_energy,trail_energy > carrier-recovery.ndjson
flife trajectories runs/repair --measure region_live,region_lineages_alive,region_total_energy > regional-recovery.ndjson
flife trajectories runs/repair --measure cumulative_births,cumulative_deaths,cumulative_uptake_granted,cumulative_refused_births > recovery-processes.ndjson
flife trajectories runs/repair --per-seed --measure population,cumulative_births,cumulative_deaths > seed-recovery.ndjson
```

Open [the local experiment viewer](web/public/trajectories.html), also shipped as `trajectories.html`
in the offline package, and choose the resulting NDJSON file. Select a treatment, discovery or held-out
split, and measurement to inspect recorded control/treatment means or paired differences over time.
Each selected tick shows its exact aggregates and paired, missing and undefined seeds; the run table
retains failed and paused endings. Difference bars show the observed range across usable seed pairs,
not a confidence interval. The file stays in the browser, and no values are filled between observations.

The trajectory command reads the experiment catalog and run records without rerunning worlds or changing the
experiment directory. Its `frankenlife.trajectories.v1` NDJSON stream contains:

| Record | Contents |
|---|---|
| `start` | Experiment provenance, design, discovery and held-out seeds, measure declarations and, when recorded, the measurement disk |
| `run` | Every cataloged run's ending status and tick, records hash, metrics count, and first/last observed tick |
| `point` | One condition versus its control, split, committed tick and measure, with paired means and differences |
| `end` | The numbers of comparisons and points emitted |

The five default measures are `population`, `field_energy`, `organism_energy`, `live_lineages` and
`lineage_entropy`. Repeatable, comma-delimited `--measure` selects the measures to emit, in the requested
order; repeated names appear once. Every measure's `definitions` entry gives its basis and units, and
each point repeats that basis. `nutrient_energy` and `trail_energy` add complete per-carrier holdings
in ecological energy units. An unavailable trail is an undefined observation, and its seed appears in
`undefined_seeds`; an enabled empty trail contributes a valid zero. Carrier measures use committed
holdings independently of render samples. Older archives that recorded only aggregate energy still
support their existing selections; requesting an unrecorded breakdown is refused before output.

To compare the processes behind recovery, select `cumulative_births`, `cumulative_deaths`,
`cumulative_attempted_births`, `cumulative_refused_births`, `cumulative_emission_paid`,
`cumulative_uptake_granted`, `cumulative_injected`, `cumulative_removed` or `cumulative_dissipated`.
These sum each run's recorded contiguous windows from tick zero through the observed tick. They show
turnover, viable reproduction attempts, capacity pressure and energy transfers as accumulated totals,
not instantaneous values or rates. Exact-tick pairs can therefore compare different window boundaries
without subtracting totals for unequal intervals. Missing observations are still unpaired; historical
observations before a run failed remain usable. The default measures and old archives remain supported;
selecting an unrecorded cumulative field refuses the export before output.

Experiments recorded with `regional_metrics = true` also support `region_live`,
`region_lineages_alive`, `region_cells`, `region_organism_energy`, `region_field_energy`,
`region_nutrient_energy`, `region_trail_energy` and `region_total_energy`. These are complete raw-world
observations inside the declared periodic disk, using the same geometry as regional interventions.
The stream's `start.measurement_region` identifies that disk. Counts and energy are paired at exact
recorded ticks, with the same missing-seed and unavailable-carrier handling as whole-world measures.
The reader checks the disk and sampling declaration against the design and every run manifest,
validates regional coverage and energy, and checks the final sample against its recorded endpoint.
Endpoint-only archives remain usable for whole-world trajectories; selecting regional histories that
were never recorded is refused before output. The perturbation-recovery example enables this recording.

The following sampled diagnostics are also available:

| Measure | Recorded observation |
|---|---|
| `mean_speed`, `moving_fraction` | Mean speed and moving fraction from F32 render-epoch velocities |
| `occupied_fraction`, `organism_morisita`, `organism_morans_i` | Occupancy and clustering of F32 positions on the recorded periodic bin grid |
| `field_gini`, `field_morans_i`, `field_top_decile_share` | Inequality, spatial correlation and concentration of field densities averaged into render texels |

These spatial and motion diagnostics are sampled observations. They are kept distinct from complete
population and energy accounting. A selected diagnostic must come from the exact metric tick with zero
lag, and source epoch identities must increase; missing selected fields or inconsistent source metadata
are refused before output. A recorded undefined value remains undefined, including an extinct world's
mean speed. The `run` records identify the first and last verified source epochs when these diagnostics
are selected. Speed uses world length per simulation-second; the other sampled measures are dimensionless.
Signed correlations and finite Gini roundoff are preserved as recorded.

Each point carries `n`, `control_mean`, `condition_mean`, `delta_mean`,
`delta_min` and `delta_max`; differences are condition minus control. `paired_seeds`,
`unpaired_seeds` and `undefined_seeds` expose coverage against the full declared seed split.
When no usable pair exists, `n` is zero and all aggregates are `null`.

Add `--per-seed` to retain the individual observations behind those aggregates. The start record then
declares `per_seed: true`, and every point includes `seed_values` in the declared seed order. Each row
contains the exact `seed`, `control_observed` and `condition_observed` flags, nullable `control` and
`condition` values, and a nullable `delta` (condition minus control). A false observation flag means
that run has no recorded sample at this tick; a true flag with a null value means the recorded measure
is undefined. The other side's measured value remains available in either case. Zero is a value,
and `delta` is present only when both sides have defined values. The aggregate cohort and statistics
are unchanged. Without `--per-seed`, the added fields are omitted and the existing output is unchanged.

Individual histories help distinguish recovery within a seed from a change in which seeds contribute
to the mean. For example, a pooled cumulative-birth mean can fall when a high-birth run stops contributing,
even though every surviving run's own total continues to rise. These details are read from the same
verified metric records and require no simulation replay; larger exports can be limited to the measures
needed for the comparison.

Ticks are the union of the actual recorded metric ticks; a seed contributes a pair only where both runs
were observed at that same committed tick. No interpolation or carried-forward values fill gaps. Earlier
samples from a run that later failed, went extinct or stopped remain available, while its `run` record
retains that ending. Discovery and held-out splits stay separate. These are descriptive trajectories of
the complete condition, including its declared interventions; the command reports no significance test
or p-value.

The same command reads experiments made with `--retain-worlds`. Their checkpoint records are validated
but do not become observations; their additional saved-world artifact does not prevent analysis. A catalog
and its exact run records suffice for a separate analysis archive without copying the larger world stores.

Before the first record, the reader verifies finalized records, SHA-256 hashes and schemas. It refuses
metrics-disabled experiments or experiments with no observations. A comparison admits at most 256 actual
control/treatment record files (128 fully present pairs), and each NDJSON record is bounded to 8 MiB.
The reader keeps current observations and catalog metadata, so memory does not grow with trajectory length.
Malformed or oversized inputs and stdout write failures return an error; consumers should require the final
`end` record and a successful exit before treating a stream as complete.

To use final carrier holdings in an experiment's report and discovery selection, add these declarations
to the specification (place `extra_measures` before any TOML table):

```toml
extra_measures = ["nutrient_energy", "trail_energy"]

[select]
measure = "trail_energy"
rule = "max"
```

The selection rule uses only complete discovery runs; the chosen condition and control then run on the
held-out seeds. Omit `[select]` to compare every condition. The endpoint values come directly from the
final committed world, so periodic metrics can be disabled. Their result payload is
`measures.field_carriers`, with explicit `trail: null` for an unavailable carrier. That unavailable
observation is excluded from the carrier's usable pairs and listed in `undefined_seeds`; a measured zero
remains a valid observation. Old results without this optional payload remain valid under their original
declarations. `flife analyze` pools experiments with the same ordered measure declarations and refuses
an opted-in completed result that never recorded its declared endpoints.

To ask whether an intervention repairs a particular area, declare a measurement disk and regional
endpoint measures. Place both top-level declarations before any TOML table:

```toml
extra_measures = ["region_live", "region_nutrient_energy", "region_trail_energy",
                  "region_total_energy"]
measurement_region = { center = [0.0, 8.0], radius = 4.0 }

[select]
measure = "region_total_energy"
rule = "max"
```

The disk uses periodic distance, so this example includes both sides of the x seam. Its centre must lie
inside every condition's world, and its positive finite radius may be at most half the shorter world
side. At least one regional extra is required when a disk is declared. Available extras are
`region_live`, `region_lineages_alive`, `region_cells`, `region_organism_energy`, `region_field_energy`,
`region_nutrient_energy`, `region_trail_energy`, and `region_total_energy`. The field measurement includes
whole cells whose centres lie inside the disk; organism counts and energy use the same membership rule
as a regional removal.

Every completed opted-in result records the complete endpoint in `measures.region`, including live organisms,
live lineages, cell count and energy holdings. These observations work with metrics disabled and leave
the simulated world unchanged. An unavailable trail carrier is explicit `null` and excluded from usable
pairs; an enabled empty carrier is a measured zero. Regional selection still uses discovery seeds only.
The exact disk is recorded in the report and run manifest and contributes to the experiment and job
identities. Shard import refuses a different disk, and `flife analyze` only pools matching regional
declarations. Specifications without regional measures retain their existing result format and identity.

The observer's lineage scratch is admitted under each world's memory budget before its controller
backend is installed, including when periodic metrics are disabled. The
[perturbation-recovery example](experiments/perturbation-recovery/README.md) measures local organisms,
lineages and energy in the injured disk; changing that disk requires a fresh experiment output directory.
To retain recovery observations in the same disk, explicitly enable regional sampling in the
experiment specification, before any TOML table:

```toml
metrics_every = 64
regional_metrics = true
```

This records complete regional counts and energy at every metrics boundary and at the final partial
window. The run's `start.metrics.measurement_region` names the disk; each `metrics.region` describes
that record's exact committed tick. These values come from the raw world, independently of the
render-epoch spatial diagnostics. The observer reuses one bounded lineage buffer and does no regional
scan on intervening ticks. Endpoint and periodic observation share the admitted scratch allowance.

Regional sampling requires both a measurement disk and a nonzero metrics interval. It is part of the
experiment identity and run provenance, so enabling it requires a fresh output directory. Omitted or
false `regional_metrics` preserves existing endpoint-only identities, reports and record shapes;
metrics-disabled experiments still support regional endpoints.

For offline packaging and fresh-install capability verification (plan §20.5, FL-051), `scripts/package-offline.sh`
stages a self-contained offline bundle (CLI, macOS `FrankenLife Studio.app` bundle, validated presets, license and
stack notices, live `capabilities.json` and `features.json`, and SHA-256 `MANIFEST.json`) and verifies it in a
sanitized `env -i` fresh-install environment, including explicit missing-encoder and typed-error refusals.

For the website's 60 fps 4K video pipeline (`web/`), `bun run media:4k60` renders square (`2160 × 2160`) or
widescreen (`3840 × 2160`) 60 fps films, 1,601 frames opening on the whole torus for 35% of their length, each
one MP4 served from Cloudflare R2 with byte ranges, plus a 1080 encode of the same frames that phones play,
and optionally writes one archival master outside `public/media/` (`web/README.md`).

Machine output is versioned JSON or NDJSON with stable identifiers and typed errors. Missing accelerator capability,
budget exhaustion, schema mismatch, incompatible checkpoints, numerical invalidity and cancellation are distinct
error classes. A missing GPU yields a smaller CPU route when selected, or an explicit refusal; it never silently
substitutes a different neural model.

---

## Pins

| Item | Pin |
|---|---|
| Rust toolchain | `nightly-2026-08-31` (`rust-toolchain.toml`), shared with the FrankenSuite siblings; Rust 2024 edition |
| Asupersync | v0.6.2 (`a5d23e8d`), one package id across the closure; the root `[patch.crates-io]` maps FrankenTorch's crates.io edge onto the same commit |
| FrankenManim, FrankenTorch, FrankenNumPy | `eeb40faf`, `37e0d05e`, `6492ff31`; the full qualified set and its probe results are in [`franken-stack.lock`](franken-stack.lock) |
| `rust-block` override | Reviewed revision `b39ae859…`, carried at this workspace root because Cargo ignores a dependency's own `[patch]` (§12.8) |

---

## What FrankenLife is not

- Not a reproduction or port of Neural-Kimchi-4B, and not a claim of numerical parity with it.
- Not a decorative particle animation: no shapes are painted in, there is no hidden culling to keep the display
  attractive, and extinct worlds are not silently reseeded.
- Not a shared-policy, distilled or low-rank shortcut presented as independent networks.
- Not trained by gradient in the baseline, and not scored by any aesthetic fitness function inside the world.
- Not a three-dimensional ecology, a distributed single world or a full-scale browser application in the initial
  release. A browser timeline player for recorded runs comes first.
- Not a claim about "life". "Species", "colony" and "cooperation" are analysis labels with explicit operational
  criteria.

---

## Repository layout

```text
COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md   the design specification and implementation plan
AGENTS.md                                             the operating contract for coding agents
README.md                                             this file
LICENSE                                               MIT with the OpenAI/Anthropic rider
rust-toolchain.toml, .rustfmt.toml, clippy.toml       toolchain pin and lint settings
Cargo.toml, Cargo.lock                                the workspace, its pins and its root patches
franken-stack.lock                                    the qualified dependency closure and its probe results
crates/flife-core/                                    FL-002 IDs, clocks, units, errors, registry, config validation and hashes
crates/flife-field/                                   FL-003–FL-005, FL-007, FL-011, FL-027 F32 field buffers and layout, transport, decay, sources, uptake, sensor pyramid, emission deposits, bounded cell bins
crates/flife-engine/                                  FL-006 per-packet chemistry, toxicity, maintenance, affordable motion; FL-011 emission and the birth transaction; FL-012 death, recycling, live organism store; FL-013 the ordered candidate tick and epoch publication
crates/flife-runtime/                                 FL-014 Asupersync session owner, command admission, sealed boundaries and cancellation
crates/flife-render/                                  FL-017 immutable compact render epochs, bounded slots, per-viewer leases, identity matching
crates/flife-cli/                                     FL-015, FL-037–FL-042 the flife binary (validate, run, resume, step, branch, experiment, analyze, render, inspect, discover, transplant, capabilities)
crates/flife-store/                                   FL-035, FL-036, FL-038, FL-039, FL-041 chunk store, atomic checkpoint manifests, FrankenSQLite run/command/experiment catalogs
crates/flife-manim/                                   FL-018 FrankenManim adapter: exact viewport and camera, one bounded particle cloud per epoch
crates/flife-studio/                                  FL-018 native Studio: typed input controls, session thread, Metal presentation, live e2e test
crates/flife-backend-cpu/                             FL-025 FrankenTorch CPU controller route: the serial population kernel on the world's lanes, bit-identical to the reference; FL-026 per-topology packed shards
crates/flife-backend-metal/                           FL-030 fused Metal controller kernel, bit-identical to the reference; FL-026 per-topology parameter shards, each genome uploaded once, behind the engine's controller port; FL-031–FL-032 field step, sensor pyramid, uptake and settle phases behind the engine's ports
presets/                                              FL-015 reference-small-world, FL-034 Interactive and Desktop worlds, FL-045 screenshot-world (400k), FL-046 desktop-multirate-4t, showcase worlds (experiments/showcase), V2-17 presets (morphogenesis-tissue-v2, supercolony-v2, living-ecosystem-v2), and V3/V3.1 presets (biosphere-v3, chambers-v3, multicellular-colonies-v3, fluid-membranes-v3, giant-3m-v3)
cuda/                                                 NVIDIA RTX 4090 single- & dual-GPU P2P CUDA backend for field-ecology-v3 (Gate G4 parity verified)
experiments/                                          declared experiment specs and records (fl034, fl044, fl045, fl046, fl047, fl048, fl058, showcase, v2-quickies, v2-emergence, v2-ecosystem, v3_emergence)
gallery/                                              FL-049 provenance-backed visual gallery manifest and documentation (gallery/manifest.json)
ios/                                                  companion native iOS / iPadOS SwiftUI app (recorded playback + viewer)
scripts/                                              local macOS Studio launcher (studio.sh) and FL-051 offline app/CLI packager & capability smoke verifier (package-offline.sh)
crates/flife-genome/                                  FL-009 topology catalog, immutable genomes, genome quotas, width/depth transition maps; FL-010 founders and mutation; FL-026 arena slots
crates/flife-neural/                                  FL-007 104-input sensor encoding and 36-output action decoding; FL-008 reference controller; FL-030 controller backend port
crates/flife-probes/                                  FL-001 capability probes and the flife-probe binary
web/                                                  the project's website (Next.js, Cloudflare), showing films flife render drew, each one 4K60 MP4 served from Cloudflare R2 (web/README.md)
.beads/                                               the work graph: 84 beads (FL-001 … FL-058 plus V2 and follow-on items; JSONL is truth)
```

Code, small independent fixtures, presets, benchmark definitions and compact gallery manifests will live here.
Large recordings and run histories belong in artifact storage, not in git (§18.5).

---

## Reading paths

- **What and why:** this README, then plan §1–§3 and §26.
- **The model:** §4–§8, then Appendix D (why the field invariant holds) and Appendix C (the fixtures).
- **Performance:** §9–§11 and §19.
- **Runtime, rendering and Studio:** §12–§14.
- **Science:** §15, §21.6 and §24.
- **Implementing:** [`AGENTS.md`](AGENTS.md), §18, §21–§23, then Appendix A (the starter configuration).

---

## FAQ

**Why not share weights across organisms and batch them like a normal network?** Because then they would not be
independent organisms. A common weight matrix turns hundreds of thousands of evolving brains into one policy.
FrankenLife batches by topology so that each organism keeps its own weights, mutations and ancestry, and pays the
bandwidth cost that implies.

**Why a separate energy plane next to the 32 chemical channels?** With signed channels alone, two opposite signals
cancel. If those channels were also the food, mixing would destroy or create energy. A nonnegative energy amount
plus a bounded signed signature lets chemistry cancel while energy is conserved.

**Will a random start produce the screenshots?** Not necessarily. A random start may go extinct. Presets come in
three declared kinds: random research starts, viability-calibrated starts and saved evolved populations. A curated
seed bank is never presented as the unconditional result of arbitrary random initialization.

**Does a beautiful video show that something is evolving?** No. That is the visual claim only. Ecological claims
need ablations: frozen or shuffled controllers, emission switched off, fixed topology, altered sources, multiple
seeds, and the failed runs kept.

**Will it run in a browser?** Not at full scale. Four billion parameters exceed conventional 32-bit WebAssembly
memory even in F16. A browser player for recorded native runs is planned first.

**Why Rust and a custom runtime?** The tick has to be cancellable without half-applied energy transfers, resumable
from checkpoints with off-phase controller state intact, and testable under adversarial schedules. Structured
concurrency with region-owned tasks and a deterministic Lab runtime make those properties testable, and
`forbid(unsafe_code)` keeps FrankenLife's own crates memory-safe.

---

## License

MIT with the OpenAI/Anthropic rider. See [LICENSE](LICENSE).

