# flife-cli contract

**Purpose.** FL-015 (`flife-iw0`) adds the first real small-world preset and a smoke run that observes births,
deaths, emissions and heritable variation in raw state (plan §7.2, §15.1, §15.2, §19.5, §22.2, Appendix A). The
preset is `presets/reference-small-world.toml`. The crate is the `flife` command line's first two commands,
`validate` and `run`, and the library behind them:
- `run` is a headless run through the FL-014 session owner;
- `observe` holds a tally of the published reports and a survey of a committed world's raw state.

FL-037 (`flife-e5u`) adds run directories and `flife resume` (plan G3, §12.3, §16.3–§16.7, C.13, C.14), in
`persist`: a run kept in one publishes checkpoints to FL-035's chunk store, indexes them in FL-036's run catalog,
journals its commands there under `write-ahead-before-apply`, and resumes from its newest restorable checkpoint to
exactly the state of the uninterrupted run.

FL-039 (`flife-05q`) adds `flife branch` (plan §14.4, §15.3, §16.3, §16.7, B.1), in `branch`. It makes a new run
directory that starts from a durable checkpoint of another run directory, as a new session. A control branch has no
commands of its own; an intervention branch schedules its own. Each branch shares the parent's immutable chunk files
and keeps its own command history, and runs on with `flife resume` independently of its parent and its siblings.
`flife compare`, in `compare`, reconstructs related runs at aligned committed boundaries and reports paired
population, controller and energy measurements without changing their saved scientific state or command histories.

FL-040 (`flife-aex`) adds incremental metrics and lineage summaries (plan §15.2, §7.7, §16.8), in `metrics`. A run
given `--metrics-every M` folds every published report into a `Tracker` and emits a `metrics` record at every
multiple of M and at the end. Each record separates what is complete, folded from every tick, from what is sampled
from the render epoch at the record's tick, and the start record declares both rules.

FL-041 (`flife-rln`) adds `flife experiment` (plan §15.3–§15.5, §21.6, Appendix B.1), in `experiment`. An
experiment specification names a base configuration, a control, conditions (named ablations, overrides, ordered
intervention protocols, a sweep),
discovery and held-out seeds and the selection procedure in words. `flife experiment` runs every condition on every
seed it plans, catalogs every run however it ended in FrankenSQLite (`flife-store`'s experiment catalog), keeps each
run's records and Appendix B.1 manifest, and writes a report computed from the catalog alone. A report is the same
bytes at any worker count and backend, and after a kill and a continuation.
`flife trajectories DIR`, in `trajectories`, adds paired curves from the experiment's recorded metric
observations: actual committed-tick alignment, explicit missing/undefined coverage, and retained historical
samples from runs that later stopped, without rerunning a simulation or changing the source artifacts.

FL-042 (`flife-gfl`), first slice, adds `flife discover` (plan §14.5, §16.7), in `discovery`. It saves a discovery of
a run directory's durable checkpoint into a new bundle directory: the run/checkpoint reference, the selected region
(measured in the committed world) or lineage, a thumbnail drawn from that checkpoint, the presentation settings and
a description, in `discovery.json`. It also writes the full-world export, a complete reproducible world checkpoint:
`world/`, a control branch of the run at that checkpoint that `flife resume` continues. The run's store pins the
checkpoint for the discovery, so the run's own retention keeps it while `[persistence] preserve_pinned_discoveries`
holds, which until now nothing read.

The second slice adds §14.5's second export, the local transplant package, in `package`. A region discovery also
writes `BUNDLE/package/`: one disk of the checkpoint (`flife_engine::World::cropped`: the organisms in it and the field
cells whose centres lie in it, every plane; everything else zero), its declared boundary condition (`exterior =
"host"`: whatever receives it supplies everything outside the crop) and its energy endowment (the crop's holdings), as
a world-only checkpoint container and a manifest. Full-world and local-package semantics are distinguished: the full
world resumes as a run; the package is not a run, does not resume alone, and is verified (`read_package`) before
anything uses it.

The third slice adds `flife transplant`, in `transplant`, which uses a package: it founds a host from its own
configuration, grafts the package's disk into it at a requested position (`flife_engine::World::graft`, moved by whole
cells) and writes the grafted world as the founding checkpoint of a new run directory that `flife resume` continues.

FL-043 (`flife-8gy`), first slice, adds the peak-memory preflight (plan §7.5, §19.3, §19.4, INV-12, INV-15), in
`memory`. Before a run, resume or render steps, `memory::admit` adds up §19.4's terms against `[execution]
maximum_total_bytes` and refuses the run when the terms other than the backend's do not fit. The remainder goes to
the controller backend as its `BackendBudget`. A backend never holds more than its budget: a parameter shard that
would not fit is not made, and its jobs go to the reference, which gives the same bits. So a small budget slows a
run and never changes it.

The second slice moves the sum into `flife_engine::World::admit_memory` (`memory::admit` wraps it) and charges
observers. `flife render` builds its view before admission and charges its feed's slots, the view's own buffers,
one frame's FrankenManim job, the CPU route's frame buffers and, while a bloom is configured, its row sums
(`WorldView::{reserved_bytes, frame_bytes, offline_bytes}`) and its frames being encoded, `encoding_bytes(size, encoders)`: per pixel
`ENCODING_BYTES_PER_PIXEL` (the frame's 4 bytes and 48 for the PNG encoder's working set) and
`ENCODING_BYTES_FIXED` (2 MiB) per frame. `ENCODERS` (4) frames encode at once, or as many as the budget has room
for, one at least, before a render is refused. Its first record is `start`, with `memory` and `encoders`.
When `--metrics-every` is nonzero on `flife run`, `flife resume`, `flife step` or `flife experiment`, `run_with` and
`resume` also charge `Tracker::bound_bytes(&world, extra_lineages)` (the half-full `BTreeMap` node bound for live
organisms, lineages including scheduled introductions, generations and topologies, plus `Tracker::sample`'s row and
texel scratch) into `MemoryAdmission::render` before creating a run directory or installing the controller backend.

**Inputs.**
- A configuration or preset as TOML, validated by `flife_core::ValidatedConfig`.
- `flife validate <config>`.
- `flife run <config> --ticks N --every K --cpu-workers W --controllers C`, with N = 1,024, K = 128, W from the
  configuration and C = `auto` by default. C is `cpu` (the reference alone), `torch` (FrankenTorch's CPU kernel on
  the world's workers, `flife-backend-cpu`), `metal` (refused without a Metal device) or `auto` (Metal where the host has it and W ≤ `AUTO_METAL_MAX_WORKERS` = 16,
  otherwise `torch` at W ≤ `AUTO_TORCH_MAX_WORKERS` = 64 on Apple silicon (`TORCH_AT_SCALE`) and W ≤
  `AUTO_TORCH_MAX_WORKERS_ELSEWHERE` = 4 on other hosts, or, on Apple silicon, for a world of at least
  `AUTO_TORCH_MIN_ORGANISMS` = 25,000 organisms when its controllers are chosen, otherwise the reference). `flife
  render` takes the same `--controllers`. The founders are made on the W workers (FL-034, `found_on`, through
  `flife_engine::World::found_on`), the same world as on one.
- In the library, `run(config, RunOptions { ticks, every, cpu_workers, controllers }, emit)`. `emit` receives every
  record in order.
- FL-037, on `flife run`:
  - `--run-dir DIR`: a new or empty directory to keep the run in;
  - `--checkpoint-every T`: a checkpoint at every multiple of tick T, the starting tick included, and at the
    end; 0 for the end alone. The default is `[persistence] checkpoint_interval_simulation_seconds` in ticks,
    rounded up;
  - `--checkpoint-durability power-loss|process-crash`: FL-035's profiles, `power-loss` by default;
  - `--inject TICK:X,Y:AMOUNT`, repeatable: an `InjectEnergy` command at exactly that committed tick, as commands
    1, 2, … in order, each required to be admitted afresh.
  - FL-022: `--remove TICK:X,Y:RADIUS:DISPOSITION`, repeatable: a `RemoveOrganisms` command, every organism
    within RADIUS world units of (X, Y) removed at that committed tick with the disposition `remove`, `dissipate`
    or `recycle`, numbered after the `--inject` and `--inject-material` commands.
  - FL-022: `--inject-material TICK:X,Y:AMOUNT:K=V,…`, repeatable: an `InjectMaterial` command, AMOUNT energy
    into cell (X, Y) with the signed composition whose channel K is V for each named K (each below 32, at most
    once) and zero elsewhere, numbered after the `--inject` commands. A direction with norm above one is refused
    at admission: exit 2 before any tick, naming `material direction`.
  - FL-022: `--introduce TICK:X,Y:COUNT:ENERGY`, repeatable: an `IntroduceOrganisms` command, COUNT founder-drawn
    organisms, each endowed with ENERGY, entering cell (X, Y) at the end of that committed tick, all or none under
    the population cap and genome quota, numbered after the `--inject`, `--inject-material` and `--remove`
    commands. A count of 0 or above 4096, or an endowment that is not a finite positive energy at most `f32::MAX`,
    is refused at admission: exit 2 before any tick.
  - FL-022: `--clone TICK:DONOR:X,Y:COUNT:ENERGY`, repeatable on `run`, `branch`, `resume` and `step`:
    an `IntroduceClones` command. DONOR is a stable organism identity resolved from the committed input
    population at the effective boundary. Its complete immutable genotype is copied exactly, with independent
    genome allocation and full quota charging for every clone; mutable controller state, age, cooldowns and
    ancestry are initialized as for externally introduced founders. Endowments are `command-injection`.
    A donor absent at the boundary or a batch exceeding population/genome capacity introduces nothing, consumes
    no identities and applies zero energy. A donor dying during the tick is still available; a donor introduced
    during that tick is first available at the next boundary. Clones are numbered after source edits, preserving
    every older command identity. Canonical commands retain the donor, destination, count and energy through
    idempotent retries, checkpoints, journal replay, branch histories and `flife commands` listings. Observer
    admission counts their possible new lineages on founding and resumed runs, including pending journal tails.
  - FL-022: `--inject-region TICK:X,Y:RADIUS:AMOUNT` and
    `--inject-material-region TICK:X,Y:RADIUS:AMOUNT:K=V,…`, repeatable on `run` and `branch`.
    X, Y and RADIUS are world units. Each brush shares one total AMOUNT of ecological energy uniformly
    among cell centres in its minimum-image torus disk, visiting each cell once in row-major order. If no
    centre is covered, the disk's containing cell receives the request. Actual representable deposits are
    charged conservatively and reported as `command-injection`, never more than AMOUNT; material carries
    chemistry only for that actual gain. The radius is positive and at most half the shorter world side.
    Region-energy commands are numbered after the existing four command groups, then region-material
    commands, preserving legacy identities. Checkpoints, journal replay and branch command histories retain
    the complete world-space payload. `tests/resume.rs::region_brushes_are_journaled_checkpointed_and_replayed`
    compares final checkpoint bytes after damaged-checkpoint recovery; `tests/branch.rs` checks exact
    control agreement before, and divergence after, the target boundary.
  - FL-022: `--edit-source TICK:SOURCE:POWER:K=V,…`, repeatable on `run` and `branch`. SOURCE is the stable
    zero-based index of an existing source. POWER replaces its energy per second and must be finite and
    nonnegative; zero disables its deposition. The explicitly supplied composition replaces all channels:
    each named K is below 32 and appears at most once, unspecified channels become zero, and the direction
    must be finite with norm at most one. The composition argument is required even when disabling a source;
    `0=0` explicitly selects zero composition. The edit keeps the source's path and identity. It applies at
    the requested boundary and reports zero energy moved itself; ordinary deposition from that boundary
    uses the replacement and remains `source-power` in the ledger. Source edits are numbered after both
    region command groups, preserving all earlier command identities. Source identity and replacement
    values are validated against the world before creating a run or branch directory. A branch accepts
    edits at its founding checkpoint's boundary or later, and changes only its own source state. Applied
    controls and pending edits survive checkpoints and journal replay. `tests/resume.rs` exercises both a
    held applied control and damaged-checkpoint replay; `tests/branch.rs` checks exact boundary timing,
    isolation, and refusal without creating an output directory.
  - `--shift-source TICK:SOURCE:DX,DY`, repeatable on `run`, `branch`, `resume` and `step`, translates a source's
    current and future seeded path by signed world units on the torus. The first affected deposition is the
    midpoint of the step beginning at TICK. Shifts compose in command order, preserve source power/chemistry,
    moving-path phase and V2 oasis schedules, and report zero energy moved themselves. The command group is
    appended after clones, preserving every earlier CLI identity. Unknown sources and nonfinite displacements
    are refused before creating a run/branch or accepting a resume batch. Applied offsets and future commands
    survive checkpoint recovery, historical inspection and branching (`tests/resume.rs`, `tests/history.rs`,
    `tests/branch.rs`).
  - `--inject-trail-region TICK:X,Y:RADIUS:AMOUNT:K=V,…`, repeatable on `run`, `branch`, `resume` and
    `step`, injects external energy and an optional signed eight-channel composition into a periodic
    world-space disk of the V2 trail carrier. It requires `field-ecology-v2` with the trail-carrier feature
    enabled. AMOUNT is the total ecological energy, not a per-cell amount. Sparse channel indices are
    0 through 7, each at most once; the direction must be finite with norm at most one. `0=0` explicitly
    injects trail energy with zero moment. The nutrient carrier is unchanged. Commands follow all older
    CLI command groups and retain their exact payload through journal, checkpoint, branch, command-history
    and timeline replay. Experiment protocols use `kind = "inject-trail-region"`, `tick`, `center`,
    `radius`, `amount` and an eight-element `direction`.
  - `--remove-field-region TICK:CARRIER:X,Y:RADIUS:FRACTION`, repeatable on `run`, `branch`,
    `resume` and `step`, depletes the `nutrient` or `trail` carrier inside a periodic world-space disk.
    FRACTION is finite in `0..=1`: zero is an exact no-op and one erases the selected carrier.
    Energy and every local moment scale together; organisms and the other carrier are unchanged by the
    intervention. It runs after transport and source deposition, in sealed command order with field
    injections, before organisms sense the field. The ledger records the actual external energy removed
    as `command-removal`. This supports local starvation and trail-erasure/recovery experiments without
    removing organisms. Trail removal requires `dual-carrier-trails`, including for a zero fraction.
    A disk with no cell centre uses its containing cell, as the region injection brushes do. Commands
    are numbered after all older CLI groups, preserving their identities. Experiment tables use
    `kind = "remove-field-region"`, `tick`, `carrier = "nutrient"` or `"trail"`, `center`, `radius`
    and `fraction`; invalid fractions and missing trail capability refuse before jobs are created.
    Checkpoints, journals, retries and `flife commands` retain the exact carrier and fractional payload.
- `flife resume DIR --until T --every K --cpu-workers W --controllers C`, with the same two checkpoint flags.
  It also accepts the founding command's intervention flags: `--inject`, `--inject-material`, `--remove`,
  `--introduce`, `--inject-region`, `--inject-material-region`, `--edit-source`, `--clone`, `--shift-source`,
  `--inject-trail-region` and `--remove-field-region`. Targets are absolute
  committed boundaries. A new command may target the current boundary when it is still open, or a future one.
  The complete requested batch is validated against the journal-replayed world before accepting any new command
  or cancellation. Invalid invocations suspend the saved owner before releasing its final client handle, so a
  refused batch cannot implicitly close the session and cancel unrelated pending work.
  IDs append after every recovered command, including journal-only acceptances after the restored checkpoint.
  `--command-id-start ID` chooses the first ID explicitly; repeating that ID and the same payloads is an
  idempotent retry even after application. A reused ID with different content refuses the batch. Record the
  explicit first ID before submission when a lost response must be retried safely. A storage failure can retain
  a durable prefix, which the same IDs resume without applying accepted commands twice.
  Repeatable `--cancel-command ID` cancels accepted unfinished commands before additions are admitted, so a full
  queue can be replaced in the same invocation. Unknown IDs and commands already applied, failed or cancelled by
  session close refuse the whole validation batch. Repeating a requested cancellation is an idempotent retry,
  retaining its original boundary and outcome cursor. A cancelled identity cannot be reused with another payload.
  New admissions or cancellations without advancing the world still publish a checkpoint, so volatile pending
  state and outcomes survive reopening. A batch containing only matching retries forces no unchanged checkpoint.
- `flife step DIR --ticks N` (plan §12.3, §14.6; default 1) is `flife resume` to N ticks past the tick the run
  resumes at, once its journal is replayed: the newest
  durable tick, which only the session knows. Its start record's `ticks` is that resolved tick. `--every`
  defaults to 1, so a progress record reports each committed tick, and the end record whether the last one did
  (exit 0 reached, 1 stopped early, 2 refused, as resume). It takes resume's other flags. Zero ticks are accepted
  for saving interventions or cancellations without scientific advancement.
- In the library: `run_with(config, options, scheduled, persistence, emit)` and `resume(dir, ResumeOptions,
  emit)`, where `ResumeOptions::until` is an `Until`: `Tick(t)`, `Past(n)` for positive `flife step --ticks n`, or `Current` for a zero-tick step at the replayed committed boundary.
  `resume_with(dir, options, &ResumeCommands { first_id, cancellations, commands }, emit)` changes recorded
  interventions; `resume` remains the same operation with an empty batch.
  `Persistence::new(dir, config)` gives the configured defaults. `scheduled` is a list of `ScheduledCommand`s (`Inject(Injection)`, `Material(Material)`, `Remove(Removal)` or
  `Introduce(Introduction)`, FL-022); `ScheduledCommand::listed(injections, materials, removals, introductions)`
  numbers the legacy groups. `listed_with_regions` appends `InjectRegion(RegionInjection)` and
  `MaterialRegion(RegionMaterial)` in the command line's order. `listed_with_sources` takes those groups
  followed by `SourceEdit`s, appending `EditSource(SourceEdit)` commands without changing existing identities.
  `ShiftSource(SourceShift)` carries `tick`, `source` and `displacement = [dx, dy]`; its text parser accepts
  `TICK:SOURCE:DX,DY` and its serialized kind is `shift-source`.
- `flife commands DIR [--id ID ...] [--pending]` reports `frankenlife.commands.v1` from the same recovered state
  a resume opens, verifying recorded journal outcomes without opening a session or publishing new history.
  The header identifies the current session, configuration, replayed tick, source checkpoint, skipped checkpoints,
  durability and acceptance/outcome/pending counts. Rows follow admission order and include the original admitting
  session, ID, content hash, boundary request, payload, effective tick and pending/sealed/applied/cancelled/failed
  status. Unknown requested IDs are refused; repeated IDs appear once; `--pending` includes sealed unfinished work.
  Reading keeps the source store locked while it restores the world and reads/replays history, as inspection does.
  It can clear a crashed writer's temporary files but changes no saved checkpoint, command outcome or manifest.
- FL-040: `--metrics-every M` on `flife run` and `flife resume`, 0 (none) by default; `RunOptions::metrics_every`
  and `ResumeOptions::metrics_every` in the library. `Tracker::new(world, M)`, `Tracker::record(report)` and
  `Tracker::sample(epoch)` are public, so a client that steps a world itself can use them.
- FL-039: `flife branch PARENT DIR --at T --name NAME --inject TICK:X,Y:AMOUNT --checkpoint-durability D`.
  - `PARENT` is a run directory that no process holds; `DIR` is new or empty.
  - `--at` is the committed tick of a parent checkpoint. By default it is the newest one that restores.
  - `--name` is 1 to 256 bytes, `DIR`'s name by default.
  - `--config FILE` supplies a complete validated child configuration. The 14 explicit
    `flife_core::BRANCH_PARAMETER_KEYS` may differ: architecture mutation enable/probability, five trait/weight
    mutation rates, five energy cost coefficients, and emission rate/transfer efficiency. The model may also
    change between registered scientific controls within the same declared mechanism family. V1 field-only,
    contact, contact-inhibition, contact-sorting and V2 are separate compatibility groups; ungated-motion cannot
    switch groups. This is an explicit identity allowlist, not a model-name prefix rule. Every other field
    stays fixed, including seed, controller ABI/cadence, V2 features, sources and execution limits.
    Validation precedes destination creation. The exact evolved state and inherited command bytes survive;
    changed rules apply on the next tick. A changed configuration hash participates in the child's session ID.
    Entering frozen-decisions holds the raw outputs stored at the fork; it does not recover the organism's first
    lifetime output. Unevaluated newborns still obtain their own first actions. Leaving a frozen or shuffled
    control preserves held outputs until the next normal evaluation; chemistry-only still decodes zero actions.
  - `--inject` gives the branch's own brushes, at or after T, numbered after every inherited command, then
    `--inject-material` (FL-022) its own material brushes, `--remove` (FL-022) its own removals, and
    `--introduce` (FL-022) its own introductions, then the region energy and region material groups, followed
    by `--edit-source` replacements, in that order.
  - In the library: `branch(parent, dir, &BranchOptions { at, name, commands, durability })`.
    `branch_with_config(parent, dir, &options, Some(&config))` selects compatible rates or model controls; `None`
    preserves the existing branch operation. Its record reports child/parent configuration hashes and changed keys.

- FL-039: `flife compare CONTROL TREATMENT --at T [--until U] [--every K]` emits one
  `frankenlife.branch-comparison.v1` JSON record. In the library:
  `compare(control, treatment, &CompareOptions { at, until, every })`.
  `compare_with_region(control, treatment, &options, Some(disk))` or `--region X,Y,R` additionally
  measures a fixed periodic disk on both branches at each comparison tick. The optional `region`
  object records the centre, radius and aligned samples. Each sample reports the control, treatment
  and signed treatment-minus-control difference for organism, distinct lineage and selected cell
  counts, organism and field energy, nutrient and optional trail holdings, and total local energy.
  Field cells are included by their centres and live organisms by their positions. Region observations
  reuse the population lineage buffer and copy no genomes. Without a region the original record
  shape and sample storage are preserved.
  A single run can be sampled with `inspect --region X,Y,R`. Its optional header field `region`
  carries the geometry and the same unsigned local observation at the requested tick, including
  under `--summary`. The measurement admits temporary lineage storage for at most the live population.
  - The directories must identify distinct sessions with identical or branch-compatible configurations and verified common
    checkpoint ancestry. Siblings and cousins need an exact shared fork record in their lineage prefix. An
    ancestor/descendant pair needs the ancestor's full lineage as a prefix plus its session at the next fork,
    and that fork's exact checkpoint must remain indexed and verify in the ancestor's store. Session IDs alone
    are insufficient: independent roots reuse the same ID. The deepest verified common checkpoint is reported;
    a cousin pair's selected sessions may have forked later at different ticks. Different root checkpoints with
    only a matching parent ID, the same session twice, and reversed intervals are refused.
  - `--at` is required; omitting `--until` compares that one boundary. `--every` is positive and defaults to 1.
    T must be at or after both selected sessions' own forks, even when their common ancestor is older.
    Samples start at T, then advance by K ticks, and always include U. No scientific tick is skipped during replay.
    Overflow and more than 4,096 samples are refused before opening a run.
  - Each branch uses exact historical recovery, preserving recorded interventions, cancellations, damaged-checkpoint
    fallback and private continuation of known pending commands beyond saved outcomes. A failure to reach a target,
    including capacity pause or numerical fault, refuses the entire comparison rather than emitting a partial pair.
  - Each sample holds both branches' live/founder/descendant/lineage counts, highest generation, logical controller
    parameter count, field and organism energy, total holdings, and cumulative injected/removed/dissipated/residual
    energy. Differences are treatment minus control; count differences use signed 128-bit integers, never floats.
    `energy.field_carriers` separates complete `nutrient` and optional `trail` holdings; the same object in
    `energy_difference` holds signed carrier differences. Trail is null when unavailable and numeric zero when
    enabled but empty. Existing aggregate energy remains ledger-derived, with its original numerical order.
  - The header records the exact rational timestep, common fork and sampling interval. A common `model` is
    present only when both sides use the same registered model identity. A common
    `config_hash` is present only when the configurations are identical; `parameter_changes` lists differing
    admitted keys otherwise, including `model` for different scientific controls. Each source identifies its own
    model, configuration hash, session, verified state checkpoint, command-history checkpoint or journal watermarks,
    skipped checkpoints, and scientific digests at the first and last sample. It contains no path, host or wall time.
  - The control world is dropped before loading the treatment world. Compact measurement rows and a reusable
    population-sized lineage buffer enter memory admission; no second live genome bank or per-sample genome copy
    is needed. Start/end digests are computed once each, not for every sampled boundary.
  - A run held by an active writer is refused. Store opening can clean a crashed writer's temporary files, as
    inspection does; comparison publishes no checkpoint, acceptance, outcome or manifest.
  - No organisms are paired across branches by numeric identity, and no shared random-number coupling or
    statistical significance is inferred after birth histories diverge.

- FL-041: `flife experiment SPEC --out DIR --cpu-workers W --controllers C`. `DIR` is new, empty, or holds this
  experiment's catalog; W and C are as for `run` and change no reported byte. `SPEC` is TOML
  (`frankenlife.experiment.v1`, unknown keys refused):
  - `name`, `hypothesis`, `selection` (the procedure in words, §15.5), `control` (a condition's name), `ticks`,
    `metrics_every` (0 by default), and `base`, a configuration file relative to the specification;
  - optional `extra_measures = ["nutrient_energy", "trail_energy"]`: either or both complete endpoint
    holdings, appended in declared order to the existing 33 measures. Default is empty. Unknown or repeated
    names, including redeclaring a baseline measure, are refused. The resolved list enters the existing
    canonical design's `measures`; specifications without extras retain their original designs and identities;
  - regional endpoint extras: `region_live`, `region_lineages_alive`, `region_cells`,
    `region_organism_energy`, `region_field_energy`, `region_nutrient_energy`, `region_trail_energy`,
    and `region_total_energy`. Any requires `measurement_region = { center = [X, Y], radius = R }`;
    a region without regional extras is refused. Coordinates must be finite wrapped world positions,
    and R finite, positive and at most half the shorter world side, for every resolved condition.
    Membership uses minimum-image distance on the torus, including the disk boundary. Cells count
    whole when their centres lie inside; the organism count and energy match a removal of the same disk;
  - the final committed world supplies `measures.region` even with `metrics_every = 0`: live organism,
    live lineage and cell counts, organism and field energies, per-carrier holdings and their combined
    organism-plus-field total. A missing regional payload is unrecorded evidence and refuses a completed
    declared result. Explicit `field_carriers.trail: null` means unavailable, whereas `0.0` is observed zero.
    Whole-world carrier extras remain separately opt-in. The disk enters the canonical experiment/job
    identity, report and manifest provenance; shard import requires the exact declared disk. `analyze`
    pools only matching ordered measures and regional declarations. Omitted disks add no field to legacy
    designs, reports or results and preserve their identities;
  - `[seeds] discovery = [...]`, `held_out = [...]`: distinct, at least one discovery seed, each a TOML integer;
  - `[set]`: dotted overrides of keys the base already has, shared by every condition;
  - `[[conditions]]`: `name`, optional `ablation` (one of `ABLATIONS`), optional `[conditions.set]`, which replaces
    `[set]` key by key;
  - optional `[conditions.transplant]`: `package` (relative to the specification's directory), `at = [X,Y]`
    and `contents = "whole" | "organisms" | "field"` (default whole). The condition's seeded host is founded,
    the verified package components are grafted, and the ordinary session owner executes its interventions
    and ticks. The donor stays fixed across host seeds. A condition without the table, including a sweep-generated
    condition, keeps its original founding behavior and canonical bytes. `Experiment::new` resolves supplied
    package paths from the current directory; `Experiment::load` resolves them beside its specification.
    The design pins the world-container SHA-256 and digest, exact crop and destination bits, selection and
    canonical manifest identity. Informational source and input paths do not enter that identity. Every job
    checks the pinned declaration again and fully verifies/restores the package before grafting. Changed
    or incompatible donors remain cataloged error jobs, with no invented ending or retained world.
  - package-founded start records carry the actual initial population and `transplant`: the definition,
    verified package, original host, selected displacement/endowment, session and startup memory admission.
    Manifests distinguish `provenance.transplant` (declared) from `provenance.founding_transplant` (observed).
    The package and graft scratch are dropped before backend admission. A distinct session binds the entire
    founding definition and host configuration; it cannot fall back to random refounding. Retained runs
    checkpoint the founding state and all accepted future commands before the first scientific step, regardless
    of periodic checkpoint cadence. Their durable `transplant.json` preserves origin across resume and shard import.
    Import compares the observed founding record with the hashed first native record and the pinned definition;
    pooled analyses and trajectories distinguish packages, crops, destinations and selected components.
    Pending transplanted jobs refuse the optional ensemble `--memory-budget-bytes` cap before workers
    or run records are created: a host reservation cannot bound donor restoration. Explicit parallelism
    and ordinary per-world/transplant admission remain available. Completed-job reuse and report-only
    collection do not require a donor reservation.
  - ordered `[[conditions.interventions]]` tables: `kind`, `tick` and the existing scheduled-command payload.
    Kinds are `inject-energy`, `inject-material`, `inject-energy-region`, `inject-material-region`, `edit-source`, `shift-source`,
    `remove-organisms`, `introduce-organisms`, and `introduce-clones`. Cell payloads use `cell = [x, y]`;
    regions use `center = [x, y]` and `radius` in world units; material and source `direction` arrays name all
    32 channels; source translations use `source` and signed `displacement = [dx, dy]`. Removal uses
    `disposition = "remove" | "dissipate" | "recycle"`; introductions use `count` and
    per-organism `energy`, with a stable integer `donor` for clones. Declaration order assigns command identities
    1, 2, ... and orders commands sharing a boundary; the list need not be chronological. Boundary `t` changes
    publication `t + 1`, so each tick is below the experiment horizon. Missing lists mean no interventions;
    sweep-generated conditions have no intervention protocol;
  - `[sweep] "key" = [values]`: one more condition per combination, named `key=value;…`;
  - `[select] measure = M, rule = "max"|"min"`: optional; picks one non-control condition from the discovery runs.
    M must be in that experiment's declared list, so carrier or regional selection requires the
    corresponding extra.
  - The named ablations (`ABLATIONS`, each a fixed set of validated keys): `no-emission` (emission rate 0),
    `fixed-topology` (architecture mutation off), `no-complexity-cost` (neural cost per parameter evaluation 0),
    `fixed-controller` (weight and replacement probabilities 0 and architecture mutation off; traits still mutate),
    `chemistry-only` (zero selected actions), `fresh-offspring` (founder-drawn newborn genomes), and
    `frozen-decisions` (each organism's first evaluated raw actions held for life, with normal evaluations,
    modeled costs, recurrent updates and newborn first evaluations), `shuffled-decisions` (a deterministic
    single-cycle permutation of raw action vectors among the due controllers, preserving each organism's own
    recurrent state, gradients, evaluation cadence and controller cost), plus `shuffled-inheritance` (a single-cycle
    permutation of normally mutated genomes among each tick's admitted newborns; zero/one births are unchanged).
    Shuffling keeps the cohort's genome/topology multiset, mutation work, admission and birth costs, while
    reproductive lineage, energy, position and non-genetic newborn state stay with the reproductive parent.
    Metrics use each child's actual genome topology and genetic donor, independently of reproductive ancestry.
    Tally and experiment results include `shuffled_births`, the count of cross-parent genome assignments;
    omitted zero values read as zero. This exposes how much the control actually shuffled.
    Model-changing controls use registered
    `flife-engine` identities. Chemistry-only and fresh-offspring preserve the v1 contact, inhibition and
    sorting families; frozen-decisions, shuffled-decisions and shuffled-inheritance support v1 and v2. Unsupported combinations
    are refused before any run,
    including fixed-controller on fresh-offspring even when selected through a model override. Configuration-only
    controls retain other existing model rules. The declaration and configuration hash record every override.
  - In the library: `Experiment::load(path)` or `Experiment::new(spec, base_text)`, then `experiment(&experiment,
    dir, ExperimentOptions { cpu_workers, controllers }, emit)`. `Experiment::configuration(condition, seed)` gives
    any planned run's validated configuration; `Experiment::measures()` gives the resolved measure definitions.
  - Execution, shard import and report assembly take one nonblocking OS writer lease on `experiment.lock`
    before opening the catalog or writing run artifacts. A competing process or library caller receives
    `state-conflict` before doing scientific work. The lease lasts through final report publication and is
    released on success, error, cancellation or process exit; an unlocked marker left by a crash does not block
    continuation. Read-only catalog observers stay available. `tests/experiment.rs` covers competing writers,
    import/report refusal, error release, unchanged records and SIGKILL/resume; the library's
    `writer_lease_recovers_unfinished_initialization_and_unlocks_shared_descriptors` covers an interrupted
    initialization and inherited file descriptions.
- Ensemble resource admission (FL-057, plan §20.4): `--parallel` is a maximum. With no explicit
  `--cpu-workers` and a parallel request, concurrent worlds share `auto_workers()` (available cores,
  capped at 16). An explicitly sequential request keeps each condition's configured worker count;
  explicit per-world worker counts retain their meaning.
  - Optional `--memory-budget-bytes` (`EnsembleOptions.memory_budget_bytes`) caps concurrency by the
    largest `execution.maximum_total_bytes` among this stage's pending conditions. Shard exclusions,
    cataloged jobs, cancellation and empty stages are handled before admission. No world is founded
    to calculate a reservation. A budget below one pending world's allowance returns `budget-exhausted`
    for `ensemble memory` before any job in that stage starts; the directory remains resumable.
  - CPU workers are divided after memory admission using the original parallel request. A parallel
    request reduced to one world still uses the automatic host allowance.
  - The operational `experiment-workers` record reports pending jobs, requested/admitted concurrency,
    per-world CPU workers and optional aggregate/per-world/reserved memory bytes. None of these choices
    enters a scientific job identity or `report.json`. Memory bounds declared world reservations, not
    total process RSS. Each world's existing peak-memory admission remains in force.
  - A worker-local failure cancels remaining work and returns the first failure, while already
    completed sibling jobs are still cataloged and emitted as their messages arrive. If catalog
    publication itself fails, the supervisor stops further catalog writes. A retry can therefore
    reuse successfully published siblings without masking the original execution failure.
  - `tests/distributed_ensemble.rs` covers serial report parity, actual worker counts, heterogeneous
    memory allowances, refusal/retry, shard/catalog filtering, report-only behavior and CLI parsing;
    `memory::tests` covers division boundaries, typed refusal and integer conversion/overflow limits.
- Retained experiment worlds (plan §14.5, §15.5, §20.4): `flife experiment SPEC --out DIR --retain-worlds`
  (`EnsembleOptions.retain_worlds`) keeps each completed job as a normal saved run under
  `DIR/runs/world-NNNNNN-AAAAAA/`: the job ordinal and a fresh attempt number. The default is false;
  ordinary ensembles keep their existing records-only storage and scientific reports.
  - Every effective condition must set `persistence.preserve_pinned_discoveries = true`. The runner checks
    all conditions before opening the output directory or starting jobs. It refuses an incompatible
    policy explicitly and never silently changes a configuration or its identity.
  - Each retained job uses the existing run-directory persistence path, memory admission, durable command
    journal and final pause-and-stream checkpoint. There are no periodic experiment checkpoints by
    default. Publication uses the normal power-loss durability mode. Reached and capacity-paused endings
    suspend an open command book, preserving pending future interventions in both command durability
    modes. Write-ahead-before-apply conditions therefore have the required storage with this option.
  - `inspect`, `resume`, `branch`, `render` and `discover` accept the emitted run directory. The exact
    final checkpoint is pinned by the experiment job identity; continuing the run cannot change which
    original checkpoint the experiment result names. Faults whose stop-and-preserve policy skips a final
    checkpoint, and errors while computing final scientific measures, claim no retained ending.
  - Each completed catalog manifest adds a `kind: "world"` artifact with the relative `path`, exact
    `checkpoint` sequence, `tick`, `checkpoint_sha256` and `world_digest`. An `experiment-world` output
    record exposes the same reference and job `ordinal` after the job is cataloged. Repeated invocations
    and `--report-only` emit the verified references again, making worlds directly discoverable without
    parsing the catalog. The scientific report and experiment identity are unchanged.
  - Before skipping a retained result or assembling its report, the runner checks the saved configuration,
    the exact original checkpoint's content hash, its tick and the run catalog's checkpoint index. It never
    substitutes a later resumed tip. Missing or changed original artifacts are errors; the existing report
    is not replaced. Normal retention preserves the job pin even with a one-checkpoint recent window.
  - Cancellation does not publish a completed world reference or catalog row for an interrupted job. A
    crash or retry preserves any old attempt directory and starts the entire uncataloged job from founding
    in a new attempt. Mid-job resumption of the full metrics history is not implemented. Already completed
    records-only jobs cannot be retrofitted by adding the flag; use a new experiment output directory.
  - `--import DIR` transfers a retained world's exact experiment ending into its own writable run
    directory. It streams the selected checkpoint under its original sequence, verifies its container,
    scientific digest, tick, epoch and configuration, pins it, and rebuilds that boundary's command
    journal, including pending scheduled commands. Each admitted command's canonical payload,
    order, effective boundary and durability must match the condition's protocol. Reported
    intervention receipts must match the checkpoint's command outcomes. The coordinator reads the donor catalog and
    checkpoint through its existing lock on read-only storage. Later continuations on the shard are independent.
    The imported run can replay earlier ticks from founding and command history, branch at the
    retained checkpoint, and continue with the shard offline. An import stages every requested
    result before publishing any catalog rows. An identical retry preserves local continuation.
  - `tests/retained_worlds.rs` exercises real inspect/branch/continuation, original-checkpoint retention,
    parallel/default report parity, capacity-paused pending commands in both durability modes, preserved
    interrupted attempts, cancellation, corrupt references, pin policy and portable shard results.
- `flife analyze DIR DIR...` (plan §14.6, §15.2–§15.5; bead flife-t9t) reads two or more experiment directories'
  catalogs (`ExperimentCatalog::read`, FrankenSQLite's read-only open: nothing is created or written, nothing
  runs) and prints one
  `frankenlife.analysis.v1` record (`analyze::Analysis`; `analyze(&[dir, ...])` in the library):
  - the shared base configuration hash, ticks, metrics interval and control;
  - each experiment's identity (the SHA-256 of its cataloged design), name, seeds and run count, in the order
    given;
  - every condition any of them defines, once, and the measures with their bases;
  - for every split (discovery first) and non-control condition, a `Pooled` comparison:
    - the experiments that ran it there, with their paired and unpaired seeds;
    - each measure's effect over all their pairs, in that order, from the report's own code (`paired`, `effects`:
      mean difference, rise/fall/tie counts, exact sign-flip p up to 20 pairs, undefined seeds);
    - each experiment's own `n` and mean difference (`parts`), as its report has them.
  - It is refused (exit 2, `state-conflict`, the difference named) for:
    - fewer than two directories, or one experiment given twice;
    - designs with another base configuration, ticks, metrics interval, control or measure list;
    - a condition name defined with another ablation, keys, feature overrides, or intervention protocol;
    - a seed held out in one experiment and a discovery seed of another (every experiment runs its control on
      every seed, so that control run would be in both splits, and the held-out comparison would not be held
      out);
    - a seed that would enter one condition and split twice (under one base configuration it is the same run).
  - A directory without a catalog, or with a file in its place that is not one, is `storage-failed` (the file is
    left as it was, with nothing created beside it), and another catalog or design format version
    `schema-mismatch`.
  - The record depends on the catalogs alone (no path, host or time): the same catalogs print the same bytes.

- `flife trajectories DIR [--measure NAME,...] [--per-seed]` (plan §14.4, §14.6, §15.2–§15.5) reads one experiment
  directory's catalog and finalized run records, then streams `frankenlife.trajectories.v1` NDJSON:
  - `start` declares experiment provenance/design, seed splits, selected measure names and a matching
    `definitions` list declaring each measure's complete or sampled basis and units.
  - `run` retains every cataloged run's final status/tick and records hash, its metrics count and its first/last
    observed tick, including runs that did not reach their intended horizon. Selected sampled diagnostics
    additionally report the first and last verified source epoch.
  - `point` names `condition`, `control`, `split`, `tick`, `measure` and its `basis`. It carries `n`,
    `control_mean`, `condition_mean`, `delta_mean`, `delta_min`, `delta_max`, `paired_seeds`,
    `unpaired_seeds` and `undefined_seeds`. Deltas are condition minus control, with mean and range over
    the usable seed pairs. All five aggregates are nullable and are null when `n = 0`.
  - Opt-in `--per-seed` adds `start.per_seed = true` and a `seed_values` list to every point, with one
    row per declared seed in the split's declaration order. Each row has the exact `seed`, boolean
    `control_observed` and `condition_observed`, nullable `control` and `condition`, and nullable
    `delta` (condition minus control). An absent observation has a false flag and null value; an
    observed but undefined measure has a true flag and null value. One-sided defined values survive,
    including history from failed runs, but enter no paired aggregate. `delta` exists only when both
    values are defined. Rows come from the active cursors' exact samples and cumulative prefixes,
    with no additional history retained. The default stream omits both added fields, preserving its
    existing bytes and aggregate calculations.
  - `end` reports comparison and point counts. A failed callback or output write does not report successful
    completion.
  - The default complete-state measures remain `population`, `field_energy`, `organism_energy`,
    `live_lineages` and `lineage_entropy`. Repeatable, comma-delimited `--measure` selects an ordered
    subset; duplicates appear once and unknown names refuse before reading any source.
  - `nutrient_energy` and `trail_energy` select complete per-carrier holdings in ecological energy units from
    `window.holdings.field_carriers`. A null trail means unavailable and puts that seed in `undefined_seeds`;
    an enabled empty trail's zero remains a usable observation. Selecting either carrier requires the recorded
    breakdown with nonnegative finite numbers or explicit trail null, before output. Older aggregate-only
    records remain readable with the original selections; missing breakdowns are never inferred from totals.
    Carrier-only selections require no render epoch, sampled fields or lag metadata.
  - Experiments that recorded `regional_metrics = true` additionally support `region_live`,
    `region_lineages_alive`, `region_cells`, `region_organism_energy`, `region_field_energy`,
    `region_nutrient_energy`, `region_trail_energy` and `region_total_energy`. These are complete
    raw-world observations in `start.measurement_region`, independent of render samples. An unavailable
    regional trail is undefined; an enabled empty trail is zero. Endpoint-only archives retain their
    legacy whole-world selections and omit the trajectory start's disk; regional selections refuse.
  - Regional sampling is bound across the canonical design, every manifest and the run's metrics
    declaration. Declared regional payloads are validated even for whole-world selections: nonnegative
    finite holdings, consistent counts and sums, coverage within the recorded grid, constant disk-cell
    coverage and carrier availability, and agreement with the final endpoint for non-error runs.
    Native carrier summation roundoff is bounded by the number of recorded cells, not clipped away.
    Invalid declarations or samples refuse before any output; valid history before a later error remains usable.
  - Additional measures are `mean_speed`, `moving_fraction`, `occupied_fraction`,
    `organism_morisita`, `organism_morans_i`, `field_gini`, `field_morans_i` and
    `field_top_decile_share`. Motility uses recorded F32 velocities; dispersion uses recorded F32
    positions on the periodic bin grid; resource diagnostics use field densities averaged into render
    texels. They are sampled diagnostics, not exact full-state spatial statistics. Speed uses world
    length per simulation-second; the other sampled measures are dimensionless. Signed correlations and
    finite Gini roundoff are preserved as recorded rather than clipped.
  - Each consumed sampled observation must have `source_tick == tick`, `lag == 0` and an unsigned epoch
    strictly later than that run's previous sampled epoch. Missing or invalid selected fields refuse
    before output; a legitimately undefined value remains null and its pair goes in `undefined_seeds`.
    Complete-state selections do not require sampled fields they do not consume.
  - `cumulative_births`, `cumulative_deaths`, `cumulative_attempted_births` and
    `cumulative_refused_births` report checked cumulative counts from tick zero.
    `cumulative_emission_paid`, `cumulative_uptake_granted`, `cumulative_injected`,
    `cumulative_removed` and `cumulative_dissipated` report cumulative ecological-energy totals.
    Each prefix folds the run's recorded contiguous windows in order, so exact-tick pairs cover the
    same full interval even when their individual window boundaries differ. These totals are not
    instantaneous values or rates. Missing selected fields, negative or nonfinite energy and prefix
    overflow refuse before output; unselected legacy fields are not required. Defined zero remains
    a usable observation, and missing exact-tick observations remain unpaired.
  - A comparison exists only when its non-control condition has a cataloged row in that split; its coverage
    still uses the full declared discovery or held-out seed list. Splits remain separate.
  - Alignment uses the exact union of committed metric ticks. Both members of a seed pair must have an actual
    observation at that tick; there is no interpolation or carried-forward value. Earlier samples from a run
    that later failed, stopped or went extinct are retained. Undefined values are named by seed. The output
    is descriptive and includes no significance test or p-value.
  - Every cataloged records artifact's SHA-256/schema and record framing are verified before the first callback.
    Metrics disabled for the experiment, or no metric observations, is an error before any output. The reader
    admits at most 256 actual control/treatment record files per comparison (128 fully present pairs) and
    bounds each NDJSON record to 8 MiB before output. Working memory depends on active runs and catalog
    metadata, not the number of historical ticks.
  - In the library: `trajectories(directory: &Path, emit: impl FnMut(&trajectories::Record) ->
    Result<(), CoreError>) -> Result<(), CoreError>`; the root re-exports `TrajectoryRecord`,
    `TRAJECTORY_SCHEMA` and `trajectories`. `trajectories::trajectories_with_measures(directory,
    measures: &[String], emit)` selects diagnostics; an empty list retains the defaults.
    `trajectories::trajectories_with_options(directory, &TrajectoryOptions { measures, per_seed }, emit)`
    additionally selects individual observations. Both existing entry points keep aggregate-only output.
    The callback is fallible. The CLI writes JSON and its newline
    through a checked writer and propagates final stdout flush errors as `state-conflict` with operation
    `write trajectory output`, exit 2. It creates no output file and changes no source artifact; shell
    redirection may save its stdout.
  - Experiments created with `--retain-worlds` are supported. Their extra world artifact does not replace
    the single canonical records artifact. Checkpoint records are checked for declared persistence,
    ordered ticks/sequences, valid digests and supported checkpoint modes; they are not metric samples.
    Trajectories need no retained world files, so a catalog plus its exact recorded NDJSON can be archived
    independently for analysis.
- FL-042: `flife discover DIR BUNDLE --at T --name NAME --description TEXT (--region X,Y,R | --lineage L) --width W
  --height H --no-world --no-package --render-threads N --color C --look L --density --no-field --field-mapping F
  --checkpoint-durability D`.
  - `DIR` is a run directory no process holds. `BUNDLE` is new or empty.
  - `--at` is the committed tick of one of its checkpoints, the newest that restores by default. `--name` is 1 to
    256 bytes, `BUNDLE`'s name by default. `--description` is at most 4,096 bytes.
  - `--region` selects a disk of radius R world units about (X, Y), as a measurement region (§14.3); `--lineage`
    selects one founder lineage's live organisms; neither selects the whole world.
  - The thumbnail is W × H pixels (640 × 360 by default, each side 1 to 4,096), drawn with `flife render`'s style
    flags. `--no-world` leaves the full-world export out; `--no-package` leaves a region's package out (a lineage or
    whole-world discovery has none).
  - In the library: `discover(dir, bundle, &DiscoverOptions { at, name, description, selection, size, style,
    render_threads, full_world, package, durability })` returns the `Discovery`. `write_package(dir, world, disk,
    source, durability)` cuts a package from any committed world; `read_package(dir, profile)` verifies one and
    returns its manifest and world.
- FL-042: `flife transplant PACKAGE DIR --config HOST --at X,Y --contents whole|organisms|field --name NAME --checkpoint-durability D`.
  - `PACKAGE` is a package directory (a bundle's `package/`). `DIR` is new or empty. `HOST` is the host's
    configuration, the run's. Whole-colony transfers require the package's cell size, field layout,
    topology catalog, parameter type and controller ABI, with trait and parameter limits that admit its organisms.
  - `--contents whole` is the default and preserves the original full-colony behavior.
    `--contents organisms` replaces only host organisms in the disk with package organisms entering as founders,
    preserving every host field plane and vascular edge. `--contents field` replaces only the selected field cells,
    preserving all host organisms, genomes, identity cursors and controller residency. Field-only transfers check
    cell geometry and field layout, without requiring compatible unused package genomes or population quota.
    Organism-only transfers check the genome/controller contracts without requiring matching cell sizes or
    vascular layouts. Package restoration is still verified and included in memory admission in every mode.
  - `graft.contents` identifies the selected components. Displaced counts and energies, transferred organisms,
    replaced cells and endowment describe only those components; excluded components report zero. The initial
    and resumed run manifests retain `identity.parent.contents`. Legacy records without a selection mean `whole`.
    Whole-colony sessions retain their original identity; selective sessions use a separate hash domain that
    includes the selection. The same package, host, position and name therefore produce distinct experiment
    identities for the three controls.
  - `--at` is where the disk's centre goes, a world position in the host (`0 ≤ X < width`, `0 ≤ Y < height`). The
    disk moves by `offset = round((at − centre) / cell size)` whole cells per axis, so cells land on cells; its
    centre in the host is the package's centre plus `offset` cells, wrapped. `--name` is 1 to 256 bytes, `DIR`'s name
    by default.
  - In the library: `transplant(package, &host, dir, &TransplantOptions { at, contents, name, durability })`
    returns the `Record::Transplant`, with `GraftContents::{Whole, Organisms, Field}` selecting the contents.
    `transplant_session` remains the whole-colony helper; `transplant_session_with_contents` binds an explicit choice.
- `flife inspect DIR --at T --field --weights ID… --diagnostics [--diameter D]` (plan §14.6; FL-048's raw state; FL-021's on-demand weight
  dump, §14.2; `V2-10` / `V2-17` diagnostics). `DIR` is a run directory no process holds; `--at` reconstructs an exact tick
  from the latest suitable checkpoint and recorded commands, including later acceptances and cancellations.
  Without `--at`, inspection reads the newest checkpoint that restores. Founded runs can reconstruct retired
  ticks from their configuration; branches and transplants require a retained checkpoint at or before the target.
  As with `render --at`, a tick beyond saved history continues known pending commands. No new checkpoint or command
  is written. `--weights` (repeatable) names organisms whose whole controller to print; `--diagnostics` computes read-only periodic tissue geometry (using `[contact] diameter`, or `--diameter D` when supplied) and `so2-motor` neural-agency correlations directly from the inspected committed world (including persisted `energy_change_rate`). In the
  library: `inspect(dir, InspectOptions { at, field, weights, diagnostics, diameter })` returns an `Inspection`.
- `flife capabilities --config C --ticks N --cpu-workers W` (plan §14.6, §20.5), every flag optional. C is a
  configuration to run instead of the compiled-in reference preset; N (at least 1) the ticks each route runs,
  `PROBE_TICKS` = 8 by default; W the world's workers, the configuration's by default. In the library:
  `capabilities(config, &CapabilitiesOptions { ticks, cpu_workers })` returns the `Capabilities` record, and
  `video_encoder()` checks `flife render --video`'s encoder. `encode_y4m(source, video)` encodes a y4m into a
  new H.264 MP4 with that encoder (`Y4M_TO_H264`: the frames tagged BT.709 primaries, sRGB transfer, BT.709
  matrix and limited range, without converting a sample; libx264 CRF 18, 4:2:0, left chroma siting). It is the
  Studio export's `--export-mp4` (FL-023), whose tests run it.

**Outputs.** Every line on standard output is one JSON record.
- `frankenlife.validate.v1`: name, model, configuration hash, seed, Δt, grid, founders, population ceiling, default
  parameters, the founders' and the worst admitted genome bytes, whether the worst case fits the logical quota,
  the cooldown in ticks, and the command durability.
- `frankenlife.run.v1` records, in order:
  - `start`: name, hash, seed, founders, grid, Δt and the requested ticks;
  - one `progress` every K published ticks: tick, live count and the tally so far;
    `tally.controller_evaluations` counts individual decisions and `tally.parameter_evaluations` sums
    the actual controller sizes for those decisions. Forced first evaluations count, held actions do not,
    and retries contribute once at publication. Each counter is a JSON integer through `u64::MAX`
    and an exact decimal string above it.
  - `end`: why the run stopped (`reached`, `capacity-paused` or `failed` with the error's kind), the committed tick
    and world digest, the whole tally, and the survey of the committed world.
  - FL-037, for a run kept in a run directory:
    - `checkpoint`: the committed tick and epoch, the chunk-store sequence, the container's SHA-256 and size,
      chunks written and shared, and the sequences retired under `retain_recent_checkpoints`;
    - `resume` (after `start`, from `flife resume`): the checkpoint recovered (sequence and tick, or null for the
      founding world), every newer one passed over with its error kind and reason, the committed tick and digest
      after replaying the journal, and the journal's durable watermarks;
    - `command-accepted`: each resumed command's session, ID, admission order, effective boundary, durability,
      `retry` flag and current status. Write-ahead acceptances are emitted only after their journal receipts;
    - `command-cancelled`: current session, command ID, original cancellation boundary and outcome cursor,
      `retry`, whether this request invalidated a sealed candidate, and durability. A write-ahead cancellation
      is emitted only after the owner acknowledges its journal receipt;
    - `end.persisted`: the run directory, the command durability, the newest checkpoint, and the journal's final
      durable watermarks.
  - FL-039, `branch` (the only record of `flife branch`):
    - the branch's name and session;
    - the parent: run directory, session, and the checkpoint's sequence, tick and SHA-256;
    - the lineage, one fork per ancestor, oldest first: the session forked from, the admissions it had made, the
      tick, and the checkpoint's SHA-256;
    - what was inherited: admissions, outcomes, and commands still pending;
    - the branch's own command identities;
    - its founding checkpoint: sequence and tick, SHA-256 and size, and the chunks written and linked;
    - the world's digest, which is the parent's at that tick.
  - FL-042, `discovery` (the only record of `flife discover`): the bundle's `discovery.json`
    (`frankenlife.discovery.v1`), tagged. It holds:
    - `id`, `discovery_id(checkpoint SHA-256, name)`: SHA-256 of `frankenlife.discovery.v1`, a zero byte, the
      checkpoint container's SHA-256 and the name. It is the pin's holder;
    - `name` and `description`;
    - `source`: the run directory, session, checkpoint sequence, tick and container SHA-256, the restored world's
      digest, the configuration hash, `pinned` and `pins_preserved` (the run's `preserve_pinned_discoveries`);
    - `selection`: `world` (live organisms), `region` (centre, radius, organisms, their energy summed in identity
      order, distinct lineages, field cells and their energy: `World::measure_region`), or `lineage` (the lineage,
      its live organisms and lowest and highest generation);
    - `presentation`: the colour mapping and its meaning, look, particles, field and field mapping, the fixed
      projection (as `flife render`'s end record), the camera (centre and zoom), background, bloom and dot radius;
    - `thumbnail`: path, size and the PNG's SHA-256;
    - `exports`: `full_world` (path `world`, its session, its founding checkpoint's SHA-256, and the chunks written
      and linked) or `null` under `--no-world`, and `local_package` (path `package`, its manifest and `memory`, the
      crop's FL-043 admission) for a region, `null` for a lineage, the whole world or `--no-package`;
    - `memory`: the thumbnail's FL-043 admission.
  - FL-042, the package's manifest `package/package.json` (`frankenlife.package.v1`, unknown keys refused): `source`
    (run directory, session, checkpoint sequence, tick and container SHA-256, configuration hash), `crop` (centre,
    radius and their IEEE-754 bits, which are the disk; the field cells in it; the source grid and cell size),
    `boundary` (`exterior = "host"`), `endowment` (field, organisms, total: the crop's holdings), `organisms`,
    `lineages`, and `world` (`world.ckpt`, its size, SHA-256 and the cropped world's digest).
  - FL-042, `transplant` (the only record of `flife transplant`; `DIR/transplant.json` holds the same):
    - `name` and `session`, `transplant_session(package SHA-256, host configuration hash, offset, name)`: the first
      eight bytes, little-endian, of SHA-256 of `frankenlife.transplant-session.v1`, a zero byte, the package
      container's SHA-256 (hex), the configuration hash, the offset's two little-endian `i64`s and the name. It is
      never `RUN_SESSION`;
    - `package`: its directory, container SHA-256, the cropped world's digest and its `source`;
    - `host`: the configuration hash, its founders and the founded host's digest before the graft;
    - `graft`: `at`, `center` (where the disk went), `radius`, `offset`, host cells replaced and their energy, host
      founders displaced and their energy, organisms grafted, the new lineages they form, and the holdings
      `before`, `endowment` and `after` (field, organisms, total);
    - the founding checkpoint (sequence, tick 0), its SHA-256 and size, and the grafted world's digest;
    - `memory`, its FL-043 admission, as a run's `start.memory`, with `package` set and `backend` 0.
  - FL-040, with `--metrics-every M`:
    - `start.metrics` declares `frankenlife.metrics.v1`: M, the complete and sampled rules in words, the bin grid
      (16 a side) and the lineages listed (8);
    - one `metrics` record at every multiple of M and, when ticks remain, at the end (a capacity pause or a failed
      tick included), so the windows partition the run. Each holds:
      - `window`, complete, the ticks since the previous record: a `Tally` of their reports (births, deaths by
        stage, mutation acceptance, emission, the live range), viable attempts, every flow and every transfer's
        credited total by canonical name, `I`, `O` and `D`, the holdings when it closed, uptake (energy requested and
        granted, contended and drained cell-ticks, the most packets on one cell), lifespans of the organisms that
        died (count, total, shortest, longest, and a histogram by power of two), and lineages that went extinct;
        `holdings.field_carriers = { nutrient, trail }` gives complete carrier holdings from the committed tick's
        invariant reduction, independently of render mappings or sample lag. Unavailable trail is null; an enabled
        empty trail is zero. Founding, refounding and repeated samples without new ticks retain current holdings
        while resetting flows and events. The existing `holdings.field` aggregate retains its ledger value;
      - `population`, complete, at the record's tick: live, the capacity and occupancy, the next identity, the
        highest and mean generation, and live counts by topology (the architecture distribution);
      - `lineages`, complete: lineages alive and extinct, the Shannon entropy of the live lineage shares (nats) and
        its exponential, the inverse Simpson index, the largest share, and the 8 largest lineages with their live
        count, births, deaths and deepest generation;
      - `sampled`, from the render epoch (the epoch's identity and tick, and the lag behind the record's tick):
        motility (mean and top speed, the speed limit, the moving fraction), dispersion of organisms over a 16 × 16
        torus grid (occupied fraction, variance-to-mean ratio, Morisita's index, Moran's I with rook neighbours), and
        the energy-density texture (texels and block, mean and top density, Gini, top-decile share, Moran's I).

  `progress` and `end` also carry `wall_seconds`, which is not scientific state. `start` carries `cpu_workers` and
  `controllers` (the backend and device, or `cpu-reference`), which no result depends on. `end` carries
  `controllers`: the backend, the evaluations it returned and deferred, the ticks the reference redid whole, and why
  the backend failed if it did. Those say where the arithmetic ran, so a record shows whether the GPU did the work.
  `metrics` carries `window.record_seconds` and `sample_seconds`, the tracker's own wall-clock cost, which are not
  scientific state either.
- FL-043: `start.memory` is the admission: `budget_bytes`, the fixed logical quota (`logical_parameters`,
  `logical_genome_bytes`), and the terms in bytes: `genomes` (the allocated genome quota), `state`, `field`,
  `scratch`, `births`, `render`, `checkpoint`, `package` (0 but for a transplant), `restore`, `reserve` and
  `backend`. `restore` is what a resumed world's restore held beside it (0 for a world founded): the checkpoint
  with its field and genome payloads omitted, plus the larger of their two read windows. Field planes and vascular
  edges decode directly into the world. The field window is released before reading genome records. It is the restore's own phase: `genomes`,
  `state`, `field`, `scratch`, `restore` and `reserve`, before the run's, which is every other term. `peak_bytes` is the larger phase, at most `budget_bytes`; a run that was not
  restored peaks at its run's phase. `end.controllers`
  carries `resident_peak_bytes`, the most the backend held after any batch, and `device_nanoseconds` (FL-029), the
  device's time on the backend's commands summed over the run: 0 for `cpu` and `torch`, which run on the host. A
  run admitted on the reference alone has `backend` 0. None of these is scientific state. `flife capabilities`'
  routes carry the same summary; `tests/capabilities.rs` checks `metal`'s device time is above 0 and `torch`'s is 0.
- `flife render` (`frankenlife.render.v1`): a `frame` record per PNG written (frame index, tick, live count, path,
  render seconds) at the founding tick and every `--every` ticks, then `end` (frames, tick, the committed digest,
  the video path if encoded, the controller summary, wall seconds, and the style: `mapping`, its `meaning`, `look`,
  `particles`, `field` and `field_mapping`; and the `projection` the affinity and composition colours are drawn
  through, plan §13.4's recorded matrix and scaling, `RenderProjection`: `flife-render`'s
  `AffinityProjection::fixed()` rows, its 3 × 32 `matrix` of ±1 and its `divisor` √32, with the configuration's
  `affinity_limit`). FL-019's style flags choose what is drawn: `--color M` (`lineage`,
  `energy`, `generation`, `motion`, `topology`, `affinity` or `lineage-energy`, or a registered name such as
  `founder-lineage-v1`; by default the configuration's `[presentation] color_mapping`), `--look glow|raw|sphere`, `--density`, `--no-field` and
  `--field-mapping energy|composition|component-C` (the field's energy, its chemical composition lit by its
  energy, or moment channel C, 0 to 31, per unit energy from blue at −1 to red at +1, lit the same way; a channel
  past 31 is a usage error, exit 2). No style
  changes the world. `--camera FILE` (`camera::CameraPath`, JSON `{"keys": [{"tick", "center": [x, y],
  "zoom"}]}`, ticks strictly increasing, zoom in `[1, MAXIMUM_ZOOM]`) pans and zooms through FL-020's
  `Viewport::with_view`: held before the first key and after the last, eased between keys with smoothstep, the
  zoom geometrically and the center the shorter way round the torus. Each `frame` record carries its `view`
  (center and zoom; the whole torus at zoom 1 without a camera) and `end` the `camera` path. It changes no result:
  `tests/render.rs` renders with and without a path to the same digest, the same pixels while it holds the
  whole torus, and other pixels once it has zoomed. Frames are the Studio's `WorldView` rendered on FrankenManim's CPU 3D
  route, with the configuration's bloom (`[presentation] bloom_enabled`, `bloom_strength`) on glowing frames and
  none on raw ones (FL-019); `tests/render.rs` renders the preset with `bloom_enabled = false` too: the glow frame
  differs and the raw frame is the same. Dots are at least `[presentation] point_radius_pixels` on screen
  (FL-019); at the test's 96 x 64, where that floor binds, the preset's 0.8 and the old fixed 1.5 draw
  different glow and raw frames and the same density frame. Each frame's PNG is encoded on its own thread, at most four at once, while the world steps and the next
  frame draws; the bytes are those of encoding them in order, and a failed encode or write fails the render with
  its error. `--video` encodes `frame-%06d.png` to H.264 with `ffmpeg` after the last frame is written
  (`PNG_TO_H264`). The sRGB frames are converted to BT.709 limited range 4:2:0 with left chroma siting, as the
  Studio export's y4m is, and tagged so (BT.709 primaries and matrix, sRGB transfer, limited range, left siting).
  Before, ffmpeg converted them with its default, BT.601, and tagged no matrix, which players read as BT.709 at HD
  sizes.
- `flife render --run-dir DIR` (`render_run`; plan §13.8's checkpoint replay export, FL-023): the same records and
  frames, for a run directory instead of a configuration (the two conflict; one is required). The run is recovered
  as `flife resume` recovers it (`persist::recover`): the newest checkpoint that restores to its configuration and
  session, or a founded run's founding world if none does; a `write-ahead-before-apply` run's journal is then
  replayed past it (`flife_runtime::replay_journal`, the replay `open_journaled` runs, now public). The `start`
  record's `run` says where: `run_dir`, the `checkpoint` (sequence and tick), newer checkpoints `skipped`, the
  `journal` watermarks (write-ahead only), the committed `tick` and `digest` the first frame shows, and the commands
  still `pending`. `run` is `null` for a configuration. The render steps `--ticks` past that tick as a session owner
  does: each tick, the commands due are sealed, applied in order and recorded as applied, so a branch's brush and
  its inherited injections apply at their ticks. The default colour mapping is the run's configuration's. No
  session is opened and nothing is written to the run: no checkpoint, journal record or catalog row. The store is
  locked only while the checkpoint is restored, and released before the first frame. Opening the catalog, as
  every reader of a run does, lets FrankenSQLite rewrite its log files (`catalog.db-wal`, `-shm`, `-wal-cert`); what
  the catalog holds does not change.
- `flife render --run-dir DIR --at TICK` (`render_run_at`): the first frame shows exactly the requested
  committed tick, reconstructed by `persist::recover_at` from the newest valid checkpoint at or before it.
  The full command history comes from the write-ahead journal, or from the newest valid checkpoint book for a
  volatile run, even when that checkpoint is later than the requested state. `JournalReplay` advances only to
  the requested boundary and stays with the renderer: subsequent commands and cancellations take effect at their
  recorded boundaries as frames advance. It does not replay the whole durable tail before the first frame.
  `--ticks` remains the length after that first frame, `--every` is relative to the interval start, and
  camera keys remain absolute world ticks. For example, `--at 24 --ticks 16 --every 8` draws ticks 24, 32
  and 40. `--video` uses the same PNG and MP4 route. Historical `start.run` adds `requested_at` and,
  for volatile history, `history_checkpoint` (the checkpoint whose book supplies that history);
  `checkpoint` still identifies the state restored, and `tick`/`digest` identify the first frame.
  These optional fields are absent from ordinary latest-render records. A founded run with complete recorded
  history can reconstruct from its founding state if an earlier checkpoint was pruned; a branch or transplant
  needs an actual valid state checkpoint at or before the target. Missing usable history, invalid command
  closure, or a target before that state is a typed refusal before any frame. Reads release the store before
  drawing and leave checkpoint bytes, command history and catalog contents unchanged.
- `Tally`:
  - published ticks;
  - births, rejected births, and deaths by the budget stage that exhausted them;
  - emitter-ticks, emission energy paid and deposited, child endowment and recycled energy, from each tick's closed
    ledger;
  - the births' perturbed and replaced parameters, topology changes and rejected candidates;
  - the peak and least live counts, and the run ledger's gated residual.
- `Survey`, read from the committed world alone:
  - live founders and descendants, live counts by generation, and surviving founder lineages;
  - organism identities issued, live counts by topology, and distinct genomes: whole contents, `(topology,
    parameters)` sets and trait vectors, each counted separately;
  - `Heredity`. Live parent–child pairs are compared bit for bit over parameters and by distance over the trait
    vector (affinity over `affinity_norm_limit`, motion response over `motion_response_norm_limit`, ln sensing
    scale, and when enabled on `field-ecology-v2`, `pcp-polarity` strength over 1 and wedge curvature over
    `maximum_wedge_curvature` plus `cadherin-4d` unit tag and cohesiveness over 1: dimensionless, so it compares
    across motility gains), against consecutive live founders as the unrelated
    baseline. Live grandparent–parent–child triples report how many of the parent's parameter variants the child
    carries, and the child's trait distance to its parent and to its grandparent.
- `flife experiment` (`frankenlife.experiment.v1`): `experiment-start` (name, identity, conditions, and how many
  runs the catalog already holds), one `experiment-run` per run as it is cataloged (ordinal, condition, split,
  seed, result, wall seconds), `experiment-select` when a rule picked, and `experiment-end` (runs, complete, extinct,
  the report path and its SHA-256). Its directory holds:
  - `experiment.sqlite`: the identity, the canonical design, and one row per run (ordinal, condition, split, seed,
    configuration hash, status, result, manifest, the records file's SHA-256);
  - `runs/run-NNNNNN.ndjson`: the run's `flife run` records (with `metrics` records when `metrics_every` is set),
    or the `frankenlife.error.v1` record of a run that was refused;
  - `report.json` (`frankenlife.experiment-report.v1`): the design as resolved (conditions with every override
    their ablation and overrides set, ordered intervention protocols, the seeds, the control, the base configuration's
    hash), the selection (the
    procedure in words, the rule, each candidate's mean over its complete discovery runs, the pick), run counts by
    condition and split (reached, extinct, capacity-paused, failed, error), every comparison with the control, and
    every cataloged run with its result.
  - A result is `reached`, `capacity-paused`, `failed` or `error` (refused before or broken during the run, with
    its `CoreError` kind), the committed tick and digest, whether it is extinct, and its measures. `MEASURES`
    compares 33 measures (24 baseline FL-048 measures plus 9 `V2-10` / `V2-17` end-state measures), each with its
    basis (§15.2), which the report lists (`measures`):
    - complete over the run (the tally): peak and least live, births, deaths, emitter-ticks, emission paid,
      topology changes, mutated parameters;
    - complete at the end (the survey, the last metrics record's complete figures, and `V2Measures` from the committed
      world): survived, final live, deepest generation, lineages and distinct genomes alive, live topologies, lineage
      entropy, the dominant lineage's share, mean generation; plus periodic tissue geometry (`median_d1_over_d`,
      `mean_overlaps_within_1d`, `chain_fraction_z1_z2`, `mean_abs_psi6`, `global_abs_mean_psi6`, undefined without
      `[contact]` or when extinct) and `so2-motor` agency (`mean_me`, `std_me`, `corr_me_dedt`, `corr_me_energy`,
      undefined when disabled, unevaluated or zero-variance);
    - sampled from the render epoch at the last metrics record: occupied fraction, Morisita's index and Moran's I
      of the organisms over 16 × 16 bins, the field's Gini and Moran's I, mean speed and moving fraction.
    The last-record measures (`LastRecord`) need `metrics_every` > 0 and a metrics record at the run's last tick;
    otherwise they are undefined. Conditions in a `field-ecology-v2*` specification may also declare per-condition
    feature toggles (`v1_compat`, `disable`, `enable`, applied in that order via `ValidatedConfig::from_toml_with_overrides`),
    recorded in the canonical design and verified identically by `flife analyze`.
    With carrier extras, `Measures.field_carriers` records `{ nutrient, trail }` directly from the final committed
    world, even with `metrics_every = 0`. Both extras have `END_STATE` basis and ecological energy units.
    The payload is omitted for default results and defaults to absent when reading legacy catalogs; its absence
    means unrecorded. Inside a recorded payload, the `trail` key is required: null means unavailable, and numeric
    zero means enabled and empty. A completed opted-in result missing its payload, or holding negative/nonfinite
    carrier energy, is refused before selection, report assembly, pooling or shard artifact publication.
    Default report measures, result bytes and canonical experiment identities remain unchanged. Pooled analysis
    resolves each catalog's stored declaration and requires the same ordered list across inputs; archived
    default catalogs still pool, while differing declarations are explicitly incomparable.
    With regional extras, `Measures.region` holds the periodic disk's final committed organism count,
    distinct lineage count, included field-cell count, organism energy, field energy, total energy and
    `{ nutrient, trail }` carrier holdings. The counts and energy endpoints have `END_STATE` basis, and
    are recorded even with metrics disabled. Region-only declarations do not require the separate global
    `Measures.field_carriers` payload. A completed regional result must retain its declared observation;
    counts, finite nonnegative energy, total energy and explicit carrier availability are validated before
    selection, report assembly, analysis or shard import. The aggregate field energy and the sum of its
    carrier subtotals may differ by floating-point accumulation order. Null regional trail is undefined;
    a measured zero remains eligible for paired effects and selection. Endpoints remain independent of
    periodic sampling. With explicit `regional_metrics = true`, the same disk is also measured directly from
    the committed world at every metrics boundary and final partial window. This requires a nonzero
    `metrics_every`; the start's metrics declaration names `measurement_region`, and each optional
    `Metrics.region` has the same complete holdings shape as an endpoint. Its tick must equal the metric
    tick before emission. No render texture, interpolation or previous regional observation supplies a
    value. The new flag is omitted when false in design, report and manifest, preserving legacy bytes;
    when true it enters the canonical identity and manifests must agree during shard import.
  - A comparison, per split and condition: the paired seeds (both runs reached their tick), the unpaired ones, and
    per measure n, both means, the mean difference, seeds higher, lower and equal, the differences in seed order,
    and the exact two-sided sign-flip p-value over all 2^n sign assignments (up to `EXACT_TEST_MAX_SEEDS` = 20).
    A measure undefined in either run of a pair (a sampled statistic of an extinct or uniform world) leaves that
    pair out of its effect, and the effect names the seed (`undefined_seeds`).
    That is the "effect e over k of n seeds versus control" a claim is worded in.
  - A run manifest (`frankenlife.run-manifest.v1`) in each catalog row, grouped as Appendix B.1: identity
    (experiment, ordinal, condition, ablation, split, seed, parent, creation time), model (model, descriptor
    digest, configuration hash, version), source (FrankenLife revision, the FrankenSuite commits `Cargo.lock`
    resolves, rustc, target, profile), numerics, clocks, hardware (CPU, cores, memory, OS, CPU workers, controller
    backend), capacity, provenance (seed, founders, initializer, RNG, durability, interventions), results (the
    result, wall seconds, ticks per second) and artifacts (the records file and its SHA-256).
    For nonempty protocols, `provenance.scheduled_interventions` keeps the full ordered declaration, `interventions`
    is the actual admitted count, and `intervention_outcomes` lists `id`, `effective_tick` and the existing
    command `status` (including exact applied energy, publication and outcome cursor), in admission order. These
    remain available with metrics disabled and distinguish a requested clone from a missing-donor or capacity
    refusal that applies zero. When an error prevents observing the finished command book, admitted count and
    outcomes are `null`, not invented; the requested protocol remains recorded.
  - Exit status 0 once the report is written, whatever the runs' endings; 2 for a refused specification or
    directory.
- Errors: one `frankenlife.error.v1` record on standard error. Its `kind` is `CoreError::kind`, or `io` for an
  unreadable file. Exit status is 0 on success, 1 when a run stops early (a capacity pause or a failed tick), and 2
  for an unreadable or invalid configuration, a refused session or a refused run directory.
- A run directory (FL-037) holds `config.toml` (the configuration's canonical TOML, written, flushed and renamed
  into place), `catalog.db` (the run catalog and command journal), `store/` (the chunk store), and `manifest.json`
  (`frankenlife.run-manifest.v1`, Appendix B.1: identity, model, source pins, numerics, clocks, hardware, capacity,
  provenance with actual admitted intervention count, results, and artifacts including `config.toml` and the newest
  checkpoint's verified SHA-256, updated atomically on `flife run --run-dir`, `flife resume`, `flife step`,
  `flife branch`, and `flife transplant`). A branch's catalog also records
  its lineage and its origin: the name, the parent run, the parent checkpoint's sequence and the creation time.
- In `flife-core`, FL-015 adds `CoreError::kind`, a stable kebab-case class name, distinct for every variant.
- `frankenlife.inspect.v1` (`flife inspect`): an `inspect` record (the actual inspected `tick`, the source
  checkpoint's sequence, tick and SHA-256, or `checkpoint: null` for founding reconstruction, the
  world's digest, model, size and grid, the live count, and the energy the field and the organisms hold;
  `field_carriers = { nutrient, trail }` gives complete carrier holdings, with trail null when unavailable), one
  `organism` record per live organism in identity order (identity, genome, lineage, generation, parent, birth
  tick, position, velocity, energy, topology index, parameter count, affinity, the 33 motion-response
  coefficients, the sensing scale, and the held controller outputs with the tick they were evaluated at (plus
  `recurrent_state`, as stored, for `independent-recurrent-mlp-v1` worlds; omitted for stateless controllers), or
  `null` for a newborn not yet evaluated), and with `--field` one `field`
  record: every cell's energy, row-major (`y · cells_x + x`), each `f32` widened exactly; then one `weights` record
  per organism `--weights` names, in the order named (its identity, genome, topology index, parameter count and
  weight `dtype` (`f32` or `f16`), and its `layers` in evaluation order: `inputs`, `outputs`, `weights[out][in]`
  and `biases[out]`, each the stored value as an `f32`, a binary16 widened exactly, 104 inputs into the first and
  36 raw outputs from the last, or `104 + S` and `36 + 2S` for recurrent worlds); an organism the restored world does not hold is
  refused (`state-conflict`). `InspectedWeights::of(dump)` lays a `ControllerWeights` out as that record; the
  Studio's weight dump (FL-021) writes its layers through it. Every number is the stored value. The directory's configuration and catalog are checked before its store is opened, so a directory that
  holds no run is refused untouched; the store is opened as `resume` and `branch` open it.
- Ancestry (FL-021): `run --trace-ancestry` reserves the bounded observer at founding before memory admission;
  `resume` and `step` can enable it on an untraced recovered checkpoint before journal replay. An existing saved
  index always continues, so omitting the flag never drops history. Enabling it with `step --ticks 0` saves a new
  checkpoint at the same scientific tick; repeating that operation on an already traced checkpoint is a no-op.
  `inspect --ancestry ID` is repeatable, at most 256 requests, and produces `ancestry` records in request order
  after weight records. Each names `id`, `tick`, `since`, `children_born`, `children_living`, `born`, `living`,
  `path` (at most eight retained ancestors) and `beyond`. The inspection header includes `ancestry_since` when an
  index exists. Untraced history is `missing-capability`, an absent live identity is `state-conflict`, and an
  oversized query is refused before opening the run. Inspection never constructs a trace from surviving rows;
  historical replay continues only the trace actually present in its source checkpoint. Ancestry is optional
  observer state, excluded from scientific digests, and its reserved memory is charged before running.
- `frankenlife.capabilities.v1` (`flife capabilities`), one record:
  - `build`: version, target OS and architecture, `release` or `debug`.
  - `host`: `experiment::Host::current`, the CPU, logical cores, physical memory and OS. An entry the host does
    not give is left out.
  - `world`: `source` (`preset` or `config`), name, configuration hash, founders, workers and ticks.
    - `pinned_digest`: `PRESET_DIGEST`, given for the preset at 8 ticks only.
    - `memory`: `admitted` with the `MemoryAdmission` `flife run` makes with `auto` controllers and no run
      directory, or `refused` with its kind and detail.
    - `budget_within_physical_memory`: left out when the host's memory is unknown.
  - `controllers`: `cpu`, `torch` and `metal`, in that order. Each has a `status`: `reference`, `verified`,
    `idle`, `unavailable`, `refused`, `disagrees` or `failed`.
    - A `detail` for every status but `verified` and `reference`.
    - A `kind` for a refusal or error.
    - For a route that ran: its `tick`, its `digest`, and `controllers` (the end record's `ControllerSummary`).
  - `auto`: workers, `metal_device`, and the route `--controllers auto` `takes`. `metal_device` is left out when
    the Metal route was refused before it was opened.
  - `video`: `ffmpeg libx264`, either `available` with ffmpeg's version line or `unavailable` with the reason.

  Exit status:
  - 0 normally;
  - 1 when a route disagrees or fails;
  - 2 when the reference is refused, with the record still printed;
  - 2 for an unreadable or invalid configuration, or a world that cannot be founded: an error record, with
    nothing on standard output.

**Invariants.**
- The run is a client of the session. The owner task holds the world and is the only commit authority. The client
  steps it one tick at a time over the control lane, closes it, and surveys the world the owner returns. Nothing
  reads or writes the world outside the session.
- A run's scientific content (every field but `wall_seconds`) depends only on the configuration and the tick count.
  The preset's committed world after 1,024 ticks has one digest. It is the same in optimized test builds with debug
  assertions and in release builds, and is pinned by the smoke test.
- The survey agrees with the reports:
  - identities issued = founders + births;
  - live = founders + births − deaths;
  - re-surveying the returned world gives the same survey.
- The session's limits are checked before the world is founded. An unadmitted durability is refused without
  founding the population or emitting a `start` record.
- FL-043, the preflight's terms:
  - `genomes` is `maximum_allocated_genome_bytes`, which the genome quota already enforces. The logical quota stays
    the fixed scientific one: the preflight never changes which birth is accepted (§7.5).
  - `state`, `field`, `scratch` and `births` are the founded world's `World::footprint`, after its workers are set,
    plus `World::batched_bytes` for a run with a controller backend. The engine reserves the fields and the tick's
    scratch for `population.maximum_count` when the world is founded, its workers are set or a backend is
    installed, so they do not grow while the run steps.
  - `render` is what the observers hold (`flife render`: as above; a headless run has none). `checkpoint` is FL-038's admitted peak, or 0 without a run directory. `reserve` is
    `RESERVE_BYTES` (64 MiB), a declared allowance for the runtime, the session, the store and the device driver.
  - `backend` is `budget_bytes` minus the other terms, or 0 for `--controllers cpu`.
- FL-043: the admission comes before anything is created. A refused run makes no run directory and prints nothing.
  `flife resume` admits the resumed world under the same rule, and `flife transplant` its host (below).
- The preset is Appendix A with exactly its declared changes. Its header declares each one, and the smoke test
  refuses any other difference.
- FL-037:
  - Checkpoints are taken in the admitted mode (FL-038, below). The session encodes one only once every journal
    record has its receipt and takes no step meanwhile; the catalog's index is written while the journal is
    idle. Keeping a run changes nothing in it: a `volatile-in-memory` run ends at the same digest with or
    without a run directory (tested), and a `write-ahead-before-apply` one at the same digest with checkpoints
    every 7 ticks or only at the end (observed when FL-037 was written).
  - Commands are admitted before the founding checkpoint is taken, so it holds them: a `volatile-in-memory`
    run's scheduled commands survive a crash through its checkpoints.
  - A kept run suspends its session at the end instead of closing it: commands still pending stay pending in the
    final checkpoint and the journal alike, and apply when the run is resumed past their ticks.
  - Resume takes the newest checkpoint that loads and restores to a world of the run's configuration hash, falling
    back to the founding world, and reports every newer one it passed over. `write-ahead-before-apply` then
    replays every journaled outcome past it, each reproduced exactly (FL-036). The resumed run's committed digest
    and final checkpoint bytes (world and command closure) equal the uninterrupted run's.
  - After each publication the store keeps the newest `retain_recent_checkpoints` that verify (FL-038: seal,
    lengths and hashes, never decoded); the catalog's index keeps every row, and only a manifest makes a
    checkpoint resumable (§16.6). Resume still restores.
  - A resumed run's tally covers the ticks that call published.
- FL-024: `persist::Checkpoints` is public (`open`, `take`, `drain`, `every`, `last`, `last_tick`,
  `admission`, `pin`), with `vacant` (whether a directory can become a run directory: absent or empty; `create` asks it
  first), `create` and `open_session`, so the Studio's `--run` keeps a run directory with this library. A run
  directory the Studio kept is a run: `resume`, `branch` and `inspect` take it (tested in `flife-studio`'s
  `tests/kept.rs`). `recover(dir, adjust)` is the first half of `resume`, public so the Studio's `--resume`
  opens a run the same way: the configuration `read_config` gives, the session the catalog records, its
  checkpoints opened under `Persistence::new` as `adjust` leaves it, and the newest that loads and restores (the
  founding world when none does, refused for a branch), returned unopened as `Recovered` (configuration,
  limits, checkpoints, world, book, the checkpoint recovered and those passed over). `resume` is `recover`, then
  configure, `open_session` (which replays the journal) and drive; `tests/resume.rs` runs through it.
- FL-023 with FL-024, for a resumed Studio's timeline: `Checkpoints::pin(sequence, holder)` pins a checkpoint
  through the store the session holds (`ChunkStore::pin`), so the Studio pins the one it resumed from without
  opening the store again. `restore_checkpoint(dir, config, sequence)` restores one checkpoint as `recover` would:
  the directory's configuration must be `config` and the run's catalog its session's; the store is opened
  (locked), the checkpoint loaded and the store released; `restorable` checks the world's configuration and the
  book's session. It writes nothing but what opening the catalog rewrites (FrankenSQLite's log files). Tested in
  `flife-studio`'s `tests/resumed_timeline.rs` and `tests/kept_binary.rs`; no test in this crate.
- FL-038 (§16.5, §19.4, A.2), `checkpointing`:
  - `pause-and-stream` (the preset's): `SessionHandle::checkpoint_with` hands the borrowed committed world to
    `flife_runtime::checkpoint_into`, which streams it into a `flife_store::Stream` a 1 MiB page at a time; the
    store commits, verifies (the container's SHA-256, read back), and the checkpoint is indexed and retained. All
    of it runs on the session's task, inside the take: the session takes no step and sends its journal nothing
    until it returns, so a checkpoint may be taken while the session runs (FL-024's Studio). The store passes
    through a slot, so it comes back whether or not the take ran.
  - Writable recovery hashes the streamed container and checks its restored tick, epoch and SHA-256 against
    the catalog. It repairs a missing row when a process stopped between manifest publication and indexing.
    A conflicting row refuses recovery. Future checkpoints advance past every indexed sequence, even when the
    corresponding manifest has disappeared. Read-only command and render queries leave catalog rows unchanged.
  - `bounded-background`: the encoder's pages go through a `Queue` to a writer thread that stores, commits and
    verifies them. The queue holds at most `[execution] checkpoint_retained_bytes` of pages, counting the one
    being written, and the encoder waits while it is full; the session resumes once the last page is queued.
    One checkpoint is in flight: the next one and the run's end wait for it, and a branch publication is refused
    meanwhile (`state-conflict`). Its catalog
    row is written on the paused session (`checkpoint_with`), where the journal is idle, then it is retained and
    its record emitted, with the wait counted in `paused_seconds`.
  - `admit` (the checkpoint term of §19.4's preflight): headroom = `maximum_total_bytes` −
    `maximum_allocated_genome_bytes`. `pause-and-stream` peaks at `CHECKPOINT_FIXED_BYTES` (two pages, the
    largest manifest and 1 MiB of handles, 3.06 MiB); `bounded-background` at that plus its budget. A
    background budget under one page, or a peak over the headroom, falls back to `pause-and-stream` and the
    start record says why; a headroom under `CHECKPOINT_FIXED_BYTES` is refused (`budget-exhausted`, budget
    `checkpoint memory`) before the run directory is created or the world founded.
  - `--checkpoint-mode` and `--checkpoint-retained-bytes` on `run` and `resume` override the configuration. No
    result depends on the mode: the checkpoints are byte-identical (tested).
  - Records: the start record's `checkpoints` (declared and admitted mode, retained bytes, peak, headroom,
    fallback); each checkpoint record's `mode`, `retained_peak` (zero for `pause-and-stream`) and
    `paused_seconds` (wall clock, not scientific state).
  - A metrics tracker re-founded on resume reads the committed world through `checkpoint_with`, without a copy.
- FL-039:
  - Every restore from a run's store (`resume`, `render --run-dir`, `branch`, `discover`, `inspect`) streams the
    field and genome chunks through `ChunkStore::load_streams`. The decoder checks each chunk's SHA-256 as it
    finishes reading it. A branch, discovery or inspection hashes the sealed
    prefix and the held and streamed bytes in manifest order to recover the exact container SHA-256. Canonically
    ordered checkpoints produce this hash during restore.
    When choosing a tick it first verifies the environment chunk of each candidate. Historical replay of a
    volatile run also restores the newest valid command book, even when that checkpoint is later than the target.
  - A branch is a new session, `branch_session(SHA-256 of the parent checkpoint, name)`. Making the same branch again
    gives the same session and the same founding checkpoint bytes; siblings with different names differ (tested).
    A session already in the lineage is refused.
  - The founding checkpoint is the parent checkpoint's world with the branch's command book: every inherited command
    and outcome, the lineage, and the branch's own commands. Its ten world chunks are byte-identical to the
    parent's. It is streamed a page at a time (FL-043, `ChunkStore::stream_sharing`), never held whole, so a
    branch holds no more heap than its restore of the parent's checkpoint. The branch's store links the parent's
    verified chunk files in place of the pages written (FL-035's sharing), and keeps only the command closure as
    written. A parent chunk that does not verify is kept as written. Each chunk's pages are written once to the
    branch store's `tmp/` before its link replaces them.
  - Command histories are independent. A branch admits only its own session's commands. Its
    `write-ahead-before-apply` journal starts with the history it inherited and then holds its own commands. The
    parent's journal never holds a branch's command, and a branch's never holds a later command of its parent.
  - A control branch continues exactly as its parent would have: the same world digests and the same outcomes. An
    intervention branch matches its control until its first command applies.
  - Resuming a branch takes the newest checkpoint of its own session that restores. Checkpoints of another session
    are passed over, and a branch has no founding world to fall back to.
- FL-042, discoveries:
  - A bundle is `thumbnail.png`, `package/` (a region's, unless `--no-package`), `world/` (unless `--no-world`) and
    `discovery.json`, written in that order.
    `discovery.json` is written to `discovery.json.partial` and renamed into place: it is the bundle's commit
    point, and a bundle without it is incomplete. Under `power-loss` each file and the directory are flushed.
  - Full-world semantics: `world/` is `branch(DIR, BUNDLE/world, at = the checkpoint's tick, name = the
    discovery's name, no commands)`. It is a complete world: its own session, every inherited command and outcome,
    its founding checkpoint byte-identical to the source's in every world chunk and linking the source's chunk
    files. Resumed alone, it reaches the state the source run reaches from that checkpoint. A source checkpoint
    that changed between the read and the export (another sequence or SHA-256) refuses the discovery.
  - The thumbnail is drawn as `flife render` draws a frame (CPU reference route, the configuration's background,
    bloom and dot radius), from a standalone epoch of the restored world. A region is framed: the camera is centred
    on it and zoomed so its diameter fills `REGION_FILL` (0.75) of the shorter side, within the viewport's zoom
    range, and its measurement outline is drawn. Its memory is admitted (FL-043) as a render's with one frame
    encoding.
  - A package's crop is admitted after the thumbnail, as a phase of its own and before the crop is made: the
    restored world's terms with `package` the crop's bound (`World::crop_bytes`), `checkpoint` a stream's
    `CHECKPOINT_FIXED_BYTES` and `render` 0. Over the budget it is `budget-exhausted`, "peak memory
    (maximum_total_bytes)", before the pin and the bundle directory. The admission is `local_package.memory`.
  - The pin is made while the run's store is still held as it was when the checkpoint was chosen, so no other
    process's retention can take the checkpoint between the choice and the pin. It comes after the thumbnail is drawn
    and admitted and before anything is written. The full-world export then opens the store again. While the run's
    configuration preserves pins, the run's retention keeps the checkpoint and every chunk it names (`flife-store`'s
    pins); `Checkpoints::open` sets the store from `[persistence] preserve_pinned_discoveries`.
  - Local-package semantics: `package/world.ckpt` is `World::cropped(disk)` as a world checkpoint container (world
    chunks, no command chunk). It keeps the source's configuration, tick, epoch and identity allocators; it holds the
    organisms a removal of the disk would take (rows, held state and genomes) and the cells whose centres lie in it,
    and nothing else; its ledger opens at exactly its own holdings, the endowment. It is not a run: `flife resume
    BUNDLE/package` is refused.
  - `write_package` streams the container to `world.ckpt` a page at a time (FL-043), holding the crop and no copy
    of its encoding. The sealed prefix names every chunk's length and digest and comes first, so the crop is encoded
    twice: once to learn the prefix, then again behind it into the file, counted and hashed for the manifest as it
    is written. The second encoding must seal to the same prefix (`state-conflict`, operation `write package`,
    otherwise). The file is byte for byte the crop's checkpoint encoded whole.
  - `read_package` accepts a package only when the manifest has the schema, `exterior = "host"` and `world.ckpt`;
    the container has the manifest's size and SHA-256 and restores (its restore checks the ledger against the state
    bit for bit); and the restored world agrees with the manifest on the crop (decimals and bits, cells,
    organisms, lineages, grid and cell size, measured again), the digest, the tick, the configuration hash, the
    organism count and the endowment (to 4 units in the last place: JSON carries it as decimal text).
- FL-042, transplants:
  - A transplant is a founding-world operation: the host is founded from its configuration and the graft applies
    before any tick is published, so everything the run then holds is its founding endowment and no flow accounts
    for it. The grafted world's ledger opens at its holdings: the host's, less the displaced cells' and founders'
    energy, plus the package's endowment.
  - The graft (`World::graft`): each package cell in the disk replaces the host cell at the host centre plus its
    minimum-image displacement from the package's centre, every plane; the host's founders in the host's disk are
    displaced; the package's organisms enter after the host's survivors, in identity order, with the host's next
    organism and genome identities, as founders (no parent, generation 0, born at tick 0, invalid held output, the
    stable phase of their new identity, the founders' cooldown deadline), keeping velocity, energy, topology, traits
    and parameters; the package's organisms of one lineage form one new lineage named by its first member's
    identity. Everything outside the disk is the host's. A graft is all or none.
  - `DIR` is `config.toml` (the host's), `catalog.db` recording the transplant session under the host's
    configuration hash, `store/` holding the founding checkpoint (the grafted world, an empty command book of that
    session), and `transplant.json`, written in that order; `transplant.json` goes to `transplant.json.partial`
    and is renamed into place. `flife resume DIR` continues it as its own session. Stopped part way (a write the
    host refuses), `DIR` never refounds silently: before `catalog.db` it is not a run directory; after it, with no
    checkpoint, `flife resume` refuses it (below); after the checkpoint it is a run that resumes, lacking only
    `transplant.json`.
  - Only a run of `RUN_SESSION` falls back to the world its configuration founds. A transplant none of whose
    checkpoints restores is refused (`persist::recover`): its world is not its configuration's.
  - Memory (FL-043) is admitted as a run's is, against the host's `maximum_total_bytes`, after the host is founded
    and before the graft and `DIR`. The terms are:
    - the host's: genomes, state, field, scratch, births, reserve;
    - the founding checkpoint's, which is streamed `pause-and-stream` whatever the configured mode
      (`CHECKPOINT_FIXED_BYTES`; `Checkpoints::stream_from`), never encoded whole;
    - `package`, from `World::admit_memory_beside`. It is the package's restored world (`World::held_bytes`: its
      allocations now with its genomes' parameters), what its restore held (the retained chunks and the larger
      read window, reported by `World::restored_bytes`), and the graft's own parts (`World::graft_bytes`). The graft is all or
      none, so it makes a second field pair, a population at the host's bound and both worlds' genomes before it
      releases the host's: about a second host world.

    Reading holds the package's world and what its restore held; the graft holds the package's world, the host's
    and its parts. The sum bounds both phases. `read_package` never holds the container whole (FL-043): it hashes
    `world.ckpt` a page at a time against the manifest's size and SHA-256 and keeps the prefix from that pass.
    The decoder then reads the field and genome ranges using `CheckpointReader::parse_with_sources`. It checks
    every range against the authenticated prefix before returning the package world.
- FL-040:
  - The tracker never reads the world after its start. It starts from the committed population (each organism's
    identity, genome, lineage, generation, birth tick and topology) and then folds each published report: births
    first (a child takes its parent's lineage, the next generation, and its parent's topology or the one its
    mutation changed to), then deaths. Per tick its work is proportional to that tick's births and deaths, plus a
    constant for the window's sums.
  - Identities are checked as they are folded. A report must advance from the tracker's tick. A child's parent must
    be alive, and its identity must be above every one issued before it. A topology change must start at the
    parent's topology. A death must be of a live organism with the genome, lineage and generation the tracker holds,
    and the live count must equal the report's. The first disagreement stops the run with `state-conflict`; nothing
    wrong is summarized.
  - A sample is checked against its epoch. At the tracker's tick the epoch must list the same identities in order,
    with the same lineages, generations and topologies. An epoch ahead of the tracker is refused. One behind it is
    summarized with its lag, unchecked. A session publishes each tick's epoch before the client hears of the tick,
    so in a run the lag is 0 unless every render slot is leased.
  - The sample costs O(live + 16² + texels · log texels), at most once per M ticks, and is timed in the record. It
    runs on the client between steps, so it delays the next step by that much and no more.
  - Sums run in tick, identity, lineage or cell order, and the entropy uses `flife_core::numerics`, so the records'
    scientific content is identical on every qualified host. Tracking changes nothing in the world: a run with
    metrics ends at the digest of one without (tested).
  - A resumed `write-ahead-before-apply` session replays its journal before the client sees a tick. When the
    tracker is behind the session's starting tick, it starts again from a checkpoint the session takes there.
    Lineage births and deaths count from the tracker's start, so they cover the ticks this call publishes, like the
    tally.
  - The parent's chunk store is opened as its writer for the whole branch operation, so nothing moves under the
    checkpoint while it is read and linked.
- FL-041:
  - Runs are planned in order: every condition on every discovery seed, then the held-out seeds, ordinals from 1.
    With a `[select]` rule only the control and the pick run on the held-out seeds; without one, every condition.
  - The rule reads only complete discovery runs, so the held-out runs cannot influence the pick, and picks again
    the same way when the experiment is continued after its held-out runs are cataloged. A tie goes to the
    condition listed first; when no candidate has a complete discovery run, nothing is picked and only the control
    runs on the held-out seeds.
  - A run's records stream through a fixed 64 KiB buffer with incremental SHA-256, retaining only the latest
    metrics sample rather than the complete NDJSON history. The complete file is flushed, synced and renamed
    into place before its catalog row is committed. The first serialization or recording error stops execution
    at a committed boundary and is returned without cataloging a false scientific result. Graceful cancellation
    discards the job's temporary output, while retry replaces a crash-left temporary deterministically. A continued
    experiment skips every cataloged ordinal and runs the rest; a run killed before its row commits runs again.
    Cataloging an ordinal again with another row is refused.
  - The report is computed from the catalog and the specification alone: no wall time, host, build or worker count
    enters it (those are in the manifests). Runs execute one at a time, and each run's result is the same at any
    worker count and backend (`flife-engine`'s determinism), so the report's bytes are too.
  - An experiment's identity is the SHA-256 of its canonical design: the base configuration's hash, every resolved
    condition, the seeds, ticks, metrics interval, control, selection words and rule, and (FL-048) the names of the
    measures compared, plus the optional measurement disk. A directory cataloging one identity refuses
    another, so a catalog is never continued by a build that measures runs differently.
  - Every planned run is cataloged and listed, whatever its ending. Extinct runs that reached their tick are
    compared like any other; runs that paused, failed or were refused are counted and named as unpaired seeds.
    Nothing is dropped from the report.
  - Every condition's configuration is validated at the first discovery seed before anything runs. Nonempty
    protocols additionally validate each payload against that condition's grid, source indices, boundary horizon,
    and command queue capacity. The entire schedule is admitted before stepping through the ordinary session
    command path. Donor existence is intentionally resolved only at the application boundary.
  - Regional endpoints reserve a checked `population.maximum_count * size_of::<LineageId>()` allowance
    for the distinct-lineage observer. This is added to any metrics observer reservation before backend
    installation, including when periodic metrics are disabled. With regional sampling enabled, a single
    population-bounded lineage vector is allocated after admission and lent to the session owner through
    `checkpoint_with` at each metrics boundary. The vector returns with the observation for reuse, without
    copying a world or genome. It is dropped before endpoint measurement, so both observations share the
    same reservation. No regional scan occurs on intervening ticks. The regional sample's elapsed time is
    included in `Metrics.sample_seconds`; a closing observer failure follows the existing save/drain/error
    path rather than abandoning a committed saved world.
  - Protocol ticks, payload bits and declaration order are part of the canonical design and job identity;
    continuation and shard imports cannot substitute another protocol. Imported manifests must declare the same
    protocol as their condition. Empty protocols are omitted from serialized designs, preserving existing design
    identities and report shapes. Pooled analysis compares canonical condition encodings, including signed zero;
    JSON decoding enables `float_roundtrip` so finite F64 command bits survive a report/catalog round trip.
  - `experiments/perturbation-recovery/spec.toml` is an executable four-arm design: control, disk injury, injury
    with field-energy rescue, and injury with externally endowed founders. Its guide separates seeded rescue
    from spontaneous regrowth. The example is a protocol, not observed evidence for H4.
- `flife capabilities` reports what a route did when it ran, never what it claims to support:
  - Each route founds its own world and sets the workers. It is then configured as `flife run` configures it
    (`configure`: the admission, then the backend within its admitted budget). It steps directly, without a
    session, until its tick or a pause. It is compared with the reference by committed tick and world digest.
  - The reference is `verified` only against `PRESET_DIGEST`. That is the preset's world at 8 ticks, which a
    session run of the preset reaches (tested). For any other world or tick it is `reference`.
  - Another route is `verified` only when three things hold: its world equals the reference's, its backend
    evaluated at least one controller itself, and the backend never stopped serving.
    - A route that deferred every evaluation is `idle`: its agreement shows nothing about it (plan §18.1).
    - A backend that stopped serving is `failed`, even though the reference, redoing its ticks, reached the same
      world.
  - `refused` is a memory admission's refusal (`budget-exhausted`) on that route. `unavailable` is
    `missing-capability` from opening it. Any other error opening or stepping it is `failed`.
  - It writes nothing to disk and opens no window.
  - `flife render --video` runs the same encoder check (`video_encoder`) before founding anything.

**The preset.** `reference-small-world` is a viability-calibrated start with declared parameter tuning (§7.2) at
the Reference profile's scale (§19.5):
- 4,096 founders on a 128 × 128 periodic field, with a population ceiling of 16,384;
- F32 controllers evaluated every tick at Δt = 1/128 s;
- seed 42.

Versus Appendix A it changes:

| Key | Appendix A | Preset |
|---|---|---|
| `chemistry.uptake_capacity_per_second` | 0.4 | 6.0 |
| `sources.power_per_source` | 80 | 960 |
| `costs.basal_energy_per_second` | 0.005 | 0.8 |
| `reproduction.minimum_parent_energy_before_attempt` | 4.0 | 3.0 |
| `reproduction.cooldown_seconds` | 1.0 | 0.5 |

It also changes the name, and `command_durability` from `write-ahead-before-apply` to `volatile-in-memory`. The
durability change is a capability: `flife run` without a run directory opens no command journal, so it refuses
`write-ahead-before-apply`; with `--run-dir` it opens FL-036's journal there (FL-037).

Appendix A as written has no birth and no death in its first 1,024 ticks. Its founders start at 2.0, below the 4.0
threshold, take at most 0.4 energy per second, and emit from the first tick. The preset keeps their 2.0 start, so
every birth comes from an organism that fed.

Over 8,192 ticks, with seeds 42, 7, 99 and 1234:
- unfed founders starved, and the population fell to 470–596 within 1,024 ticks;
- it recovered to 1,430–1,669, then ended at 857–1,142 live;
- there were 3,122–3,431 births;
- 184–200 lineages survived, at most 13–16 generations deep, and the four other catalog topologies arose;
- no run paused, and every ledger closed within 6e-7.

These figures come from `flife run` in release builds when the preset was introduced. They are a record, not a
test.

**Refusal cases.**
- An unreadable file: `io`.
- An invalid configuration, such as an unknown key: `invalid-config`.
- `write-ahead-before-apply` without a run directory: `missing-capability`, before anything is founded.
- FL-037, each before anything runs or is printed on standard output: `--run-dir` naming a directory that already
  holds a run, or any other files: `state-conflict`; `flife resume` of a directory without `config.toml` and
  `catalog.db`, of a run whose `config.toml` no longer hashes to the catalog's configuration, of a run already past
  `--until`, or of a run another process holds (the chunk store's writer lock): `state-conflict`; a journal that
  disagrees with the checkpoint: FL-036's `state-conflict` refusals.
- FL-039, `flife branch`, all `state-conflict` with nothing printed on standard output:
  - a parent that is not a run directory, or that another process holds;
  - a parent with no checkpoint that restores (at `--at`, when given);
  - a name that is empty or longer than 256 bytes;
  - a command due before the checkpoint's tick;
  - a target that holds a run or any other files.

  The first four are refused before the branch directory is made. `flife resume` of a branch none of whose
  checkpoints restores is also refused.
- FL-042, `flife discover`, with nothing printed on standard output and no `discovery.json` written:
  - `state-conflict`: a name that is empty or longer than 256 bytes, a description longer than 4,096 bytes, a
    thumbnail side of 0 or above 4,096, a bundle directory that holds anything, a directory that is not a run or
    that another process holds, no checkpoint that restores (at `--at`, when given), or a lineage with no live
    organism at the checkpoint;
  - `numerical-invalid`: a region a measurement refuses (a centre outside the world, a radius that is not finite
    and positive or is above half the shorter world side);
  - `budget-exhausted`: a thumbnail that does not fit `maximum_total_bytes`.

  All of these are refused before the bundle directory is made or anything is pinned. A failure after the pin (a
  write the host refuses, the package's or the full-world export's refusals, a source checkpoint that changed
  before the export) leaves the pin and whatever of the bundle was written, without `discovery.json`. `--region` with `--lineage` is a usage error.
  `read_package` refuses a directory without `package.json` and `world.ckpt` ("not a package directory") and a
  package that disagrees with itself (see the invariants) with `state-conflict` (operation `read package`).
- FL-042, `flife transplant`, with nothing printed on standard output and nothing written:
  - `state-conflict`: a name that is empty or longer than 256 bytes; a position outside the host; a target
    directory that holds a run or other files; a directory that is not a package, or a package that does not
    verify; a host of another cell size, topology catalog or parameter type; a disk that would land two of its
    cells on one host cell (a host narrower than the disk);
  - `numerical-invalid`: a disk the host's measurement refuses (a radius above half the host's shorter side); a
    package organism whose traits or parameters the host's limits refuse (each genome is sealed again under them);
  - `budget-exhausted`: a host whose population or genome quota cannot take the organisms that arrive; a host whose
    memory budget cannot take its founding checkpoint, or its terms with the package's (`peak memory
    (maximum_total_bytes)`).

  The name, the position and the target directory are checked first, then the founding checkpoint's admission (the
  configuration alone), before the package is read or the host founded. The memory admission follows the founding
  and precedes the graft. Each is refused before `DIR` is made. A refused graft leaves the host world as it was (`World::graft`
  assigns nothing until every check and allocation has passed).
- FL-040: a report or an epoch that disagrees with the tracker stops the run with `state-conflict` (operation
  `track run metrics`), exit status 2. The records before it are still emitted.
- FL-041, before anything runs: a specification with an unknown key, another schema, an empty name, hypothesis or
  selection, zero ticks, no discovery seed, a repeated seed (a held-out seed equal to a discovery seed included), a
  seed beyond a TOML integer, an override of a key the base lacks or of `seed` or `schema`, a condition or `[set]`
  that sets a key its ablation sets, an unknown ablation, an empty or repeated condition name, a control that names
  no condition, fewer than two conditions, an empty sweep, an unknown measure or rule, or a condition whose
  configuration does not validate (`invalid-config` or `unknown-algorithm`); a directory holding files but no
  catalog, or another experiment's catalog (`state-conflict`). A run's own refusal (for example
  `write-ahead-before-apply` without a run directory) is cataloged as an `error` run, not returned.
- FL-043: a run whose terms other than the backend's exceed `maximum_total_bytes`: `budget-exhausted` (budget
  `peak memory (maximum_total_bytes)`), before a run directory is made or a record is printed.
- `flife render --video` is refused as `missing-capability` before anything is founded, printed or written (exit
  status 1, as for any render error) in three cases: no `ffmpeg` on the `PATH`; an `ffmpeg` that exits with an
  error; or one that lists no `libx264` encoder. Until this change the frames were drawn and written first, and the
  refusal came only at the end. With `--run-dir`, the check comes before the run is read.
- `flife render --run-dir DIR`, before any frame or record:
  - a directory holding no run: its configuration's read error, exit 2;
  - a configuration and `--run-dir` together, or `--at` without `--run-dir`: clap's usage error, exit 2;
  - `--at` before any usable branch or transplant state, or without complete recoverable command history:
    a typed recovery refusal, exit 1;
  - a run another process holds (`state-conflict`, "another writer holds"), and recovery's refusals (a branch or
    transplant none of whose checkpoints restores; a journal that disagrees with the checkpoint), exit 1, as for any
    render error.
- `flife capabilities`:
  - `--ticks 0` is a usage error.
  - A route's refusal or absence is reported in its entry, not raised.
  - A refused reference prints the report and exits 2.
- Any other refusal from founding or the session, by its `CoreError` kind.
- A run that pauses on capacity or fails a tick ends with that `stop` and exit status 1. Its records up to that
  point are still emitted.

**`flife v8` (`v8_cli`; `flife-uew`).** Headless `field-ecology-v8` worlds, outside sessions, run directories and the
journal.
- `run INPUT` takes a preset or a sealed V8 checkpoint and prints one `frankenlife.v8.report.v1` record per
  `--every` ticks: population, ceiling, births, random newcomers, deaths and refused births counted from this run's
  start, surviving lineages, the largest one's share, the share of empty grid cells, and `piled_share`, the share of
  the organisms that stand ten or more to a grid cell. Nothing in the model limits how many share a cell and a picture
  draws a pile as one dot, so a population with a large `piled_share` looks smaller than it is.
  `--set SECTION.KEY=VALUE` replaces a preset's value and `--seed` its seed. It also fills `[v8.range]` or
  `[v8.pressure]` where the preset has no such table; every value of the table and the matching `model` must be given.
- Metal is the default backend. `--backend cpu` runs the reference on the same bits and adds `worst_residual`, the
  largest energy residual of any tick as a share of the energy held; Metal does not measure it.
- `--pictures` and `--video` draw between ticks and never change the world. `--checkpoint` seals it.
- `search INPUT` runs random draws of the preset's constants and appends one `frankenlife.v8.draw.v1` record each,
  with the exact `--set` values that repeat it. A draw that ends in a numerical fault is recorded and the search goes
  on. It ranks nothing: choosing among the pictures is a person's or an agent's judgment, to be stated as such.
- `search --wide` also moves the lamps, turnover and mutation, and keeps the light a world gets when the lamps' number
  or size changes. `--share P` moves each constant with chance `P`, by the factor it would have had anyway.
  `--one-light` skips the run of each lamp-lit draw under even light. Without these a draw number names the world it
  always did.
- `families CHECKPOINT` prints a saved world's largest families as `frankenlife.v8.family.v1` records. A family is every
  living descendant of one founder or newcomer, and that ancestor's identity (`lineage`) names it.
- `knockout CHECKPOINT --lineage ID --checkpoint OUT` writes a copy of a saved world without those families, and prints
  one `frankenlife.v8.knockout.v1` record: how many left, the energy that left the world with them, and the digests
  before and after. The field and every other organism stay as they were. `--control NUMBER` takes out as many *other*
  organisms instead, picked by SHA-256 of that number and each identity, so slot order and random streams play no part.
  `--center X,Y --within R` limits both commands to a disc of the wrapped world. The copy is an intervention: nothing in
  the file marks it, so keep the record, and never present it as a world that grew from its founders.
- `chambers CHECKPOINT --lineage ID` counts the rooms those families' crowd walls off, as one
  `frankenlife.v8.chambers.v1` record with each room's area. Members per cell (at most 3) are blurred by a Gaussian of
  1.5 cells; above 0.05 a cell is wall. A chamber is a region of 40 to 6,000 other cells, joined edge to edge on the
  torus, that is not the largest region of all. A pinhole in a broad body counts too, so the count goes with a picture.
- Refusals: a `--seed` or `--set` on a checkpoint, a search from a checkpoint, a `--spread` below 1, a `--share` outside
  `(0, 1]`, an unknown key or invalid value, a damaged checkpoint, and a missing Metal device; for `families` and
  `knockout` also a preset, a region without a finite centre and a positive radius, families with no living member there,
  too few others for a control, and an output that is the input; for `chambers` a preset and families with no living
  member.
- A full pool refuses births and counts them; it neither pauses nor fails the run.
- Tests: `tests/v8.rs`, and `v8_cli`'s unit tests for the draws, the region and the chambers.

**Independent tests.** `tests/smoke.rs` (5 tests):
- `the_preset_is_appendix_a_with_exactly_its_declared_changes`. It parses both TOML documents leaf by leaf, from
  the plan's own Appendix A. It refuses any difference except the eight declared, and checks that the header
  declares each one.
- `the_preset_validates_at_the_reference_scale_and_its_session_admits_it`. Appendix A as written validates, and
  `flife run` without a run directory refuses it as `missing-capability`, naming the command journal it needs.
- `the_smoke_run_shows_births_deaths_emissions_and_heritable_variation_in_raw_state`. It runs 1,024 ticks of the
  preset through the session on the native runtime.
  - The records: one start, progress at 256, 512, 768 and 1,024, and one end carrying the returned tally and
    survey.
  - Births, deaths and emissions occurred. The deposits are at most 0.9 of the payments, and the endowment is
    positive. Every death is exhaustion, which recycles nothing.
  - The survey agrees with the reports, and at least three generations are alive. Every live genome is distinct,
    in its parameters and in its traits separately. The ledger closes below 1e-5.
  - At least 100 live pairs: every child differs from its parent and keeps over 99% of its parameters, while
    founders share under 5%. A child's trait distance to its parent is under a tenth of the founders'.
  - At least 20 live triples: the child carries over 99% of its parent's variants, and is closer to its parent
    than to its grandparent.
  - The digest is pinned, and so are the whole tally and survey, every float included. The survey uses
    `flife_core::numerics::ln`, so it is identical on every host.

  Observed at seed 42: 507 births and 3,775 deaths (3,613 starved in maintenance, 159 poisoned in chemistry, 3
  exhausted by motion). Paid 1,009 energy and deposited 908. Kept 99.79% of parameters, while founders share
  1.3%. Trait distance 0.058 to the parent, 1.99 between founders. 219 triples carried 99.72% of their parents'
  variants. Trait distance 0.058 to the parent and 0.081 to the grandparent, a ratio near √2, as accumulated
  heritable perturbations predict. (Before the motility change, Appendix A's gain gave 359 births and 3,753
  deaths, and 0.081 and 0.113.)
- `the_flife_binary_validates_runs_and_refuses_with_typed_errors`. It runs the built `flife`:
  - `validate` prints the preset's hash;
  - `run --ticks 2 --every 1` prints start, progress, progress, end;
  - an unreadable file is `io` and an unknown key is `invalid-config`, each with exit status 2;
  - Appendix A validates, and `run` refuses it as `missing-capability` with no output.
- `a_capacity_pause_ends_the_run_with_its_stop_and_status_one`. With the population ceiling at the founders' 4,096,
  the first viable birth has no slot under `pause-before-commit`. This needs the first birth before the first
  death, so the test keeps Appendix A's motility gain: at the preset's, a poisoning death comes first and frees a
  slot. The run ends `capacity-paused` before tick 1,024,
  with no birth published, and `flife` exits with status 1.

`tests/render.rs` (3 tests):
- `a_video_holds_the_frames_in_bt709_limited_range_and_says_so`, where ffmpeg lists libx264 (here 8.1.2; elsewhere
  it prints that it skipped). `render` of the preset, six ticks every three at 192 x 128 with a video at 30 fps.
  ffprobe reads H.264 `yuv420p` at 192 x 128 and 30/1, three frames, tagged `tv`, `bt709` matrix and primaries,
  `iec61966-2-1` and `left`. Each decoded frame is compared with fmn-frame's `rgba_to_nv12` of its PNG (limited,
  left), the Studio export's conversion: luma at least 36 dB and chroma at least 31 dB (in one run, worst 37.8 and
  34.1). Compression masks which matrix and siting converted the frames, so departures are projected. The decoded
  luma's departure from that conversion is projected onto how BT.601's luma departs from BT.709's: within 0.25 of
  0 (0.016 here). The old command made it 1.004 on these frames. The chroma's is projected onto how
  `rgba_to_nv12`'s centre-sited chroma departs from its left-sited: at most 0.85 (0.725 here). ffmpeg's left-sited
  filter is wider than `rgba_to_nv12`'s two-tap one, so it reads 0.70 unencoded, and centre-sited 0.999. The MP4
  shares the y4m's matrix, range and siting, not its chroma filter.
  Planted bugs, 7, in `PNG_TO_H264` and `encode`:
  - Caught by the decoded frames' PSNR: no explicit conversion (ffmpeg's own, the frames tagged), BT.601
    conversion tagged BT.709, and full range tagged limited.
  - Caught by the siting projection: centre-sited chroma tagged left. It survived the first version of the test,
    which compared chroma only by PSNR.
  - Caught by ffprobe's reading: the encode at twice the rate, and render ignoring `PNG_TO_H264` (the old
    command).
  - Survives: the frames' `setparams` tags dropped. Here the conversion sets the matrix and range, and the PNGs'
    sRGB chunk sets the primaries and transfer, so the stream reads the same. The tags are kept so that it does
    not depend on either.
- `rendering_writes_png_frames_and_leaves_the_world_as_a_plain_run_leaves_it`. Six ticks at three world threads
  write PNG frames at ticks 0, 3 and 6 with the requested size in their headers, and the end digest is a plain
  one-thread run's. The same run rendered by energy, raw, as density, with the field's composition and with
  components 0 and 13 ends at the same digest, names that style in its `end`, and writes a different frame; the
  two components' frames differ from each other too. The `end` record's projection is rows 7, 14 and 25, the
  epochs' own matrix, √32 and the preset's limit 1; `RenderProjection::of` a world at half the limit records 0.5.
- `the_render_colour_is_the_configured_mapping_unless_the_flag_overrides_it`. The `flife` binary renders a preset
  configured for `energy-lightness-v1` by energy; `--color motion` and `--color motion-heading-v1` both override it;
  its field shows energy, `--field-mapping composition` its composition and `--field-mapping component-31` that
  channel (FL-019), each named in the `end` record; `component-32` exits 2 with clap's usage error naming it and
  prints nothing; a configuration naming an unregistered mapping is refused as `invalid-config` before anything
  renders.

`tests/render_run.rs` (6 tests), on FL-037's 32 × 32 ecology. "Left as it was" means every file but the catalog's
is byte-identical, and the catalog holds the same run, journal, lineage and checkpoint index.
- `a_branch_renders_to_the_world_its_resume_reaches_and_is_left_as_it_was`. A volatile parent is run to tick 120.
  A control branch and an intervention branch (brush at tick 130) are made at 112. Each is rendered with
  `flife render --run-dir` to tick 240, 48 × 48 every 32 ticks, and left as it was. Its frames are PNGs at ticks
  112, 144, 176, 208 and 240. `start.run` names the branch's checkpoint at 112, nothing skipped, no journal, and
  the same digest for both branches. 2 commands are pending in the control (the parent's injections at 150 and 230)
  and 3 in the intervention. The two end digests differ. Each equals what `flife resume` of that branch reaches at
  240, and the control's equals the parent's resumed. After the resume, a render with `--ticks 0` starts at 240
  with nothing pending, and draws one frame of the same world.
- `a_write_ahead_run_renders_past_its_checkpoint_through_its_journal`. A write-ahead run to 152 has its newest
  checkpoint's manifest damaged. `render_run` restores tick 147, skipping that checkpoint, with journal watermarks
  4 admitted and 3 outcomes. It replays command 3's outcome (tick 150) past it, starting beyond tick 150 with
  command 4 pending. Rendered to tick 240, it ends at the uninterrupted write-ahead run's digest, and the run is
  left as it was.
- `what_cannot_be_rendered_is_refused_before_the_first_frame`. With the run's store held in-process, the binary
  exits 1, `state-conflict` "another writer holds". With no ffmpeg on the `PATH`, `--video` exits 1,
  `missing-capability`. An empty directory exits 2. A configuration with `--run-dir` exits 2 with clap's
  "cannot be used with". None prints a record or makes the frame directory, and the run is left as it was. Once the
  store is released, the same render draws ticks 10 to 14.
- `a_restored_world_draws_the_frame_its_uninterrupted_render_draws`. A run of the ecology without commands is taken
  to tick 40. Rendered from its run directory, its one frame (tick 40) is byte for byte the tick-40 frame of
  `flife render` of the configuration, whose view was built at the founding. The end digests are equal. Compared
  with that render's tick-0 frame instead, the test fails (planted). The same holds at the preset's scale, checked
  once by hand (not a test): 512 × 512 at tick 1,536, digest 47066678….

- `an_earlier_interval_draws_the_same_frames_at_the_same_absolute_camera_ticks`. A run kept to tick 40
  renders from checkpoint 21 to the requested tick 24, using the tick-40 book for volatile history. Its frames at
  24, 32 and 40 have the same PNG bytes and camera views as an uninterrupted configuration render at those ticks,
  with a moving and zooming camera. Both reach the headless run's tick-40 digest and leave the run unchanged.
- `historical_intervals_replay_recorded_region_and_source_edits_in_both_durability_modes`. A kept run
  has an energy disk at 24, material disk at 28 and source disable at 32. Historical export starts at 24 with all
  three pending, even though the WAL or newest checkpoint records their later completion, then reaches the kept
  run's tick-40 digest in both durability modes. A writer can open the store during the first frame, and all
  files and catalog contents remain unchanged.
- The branch-render test also re-renders the already-resumed intervention branch from its fork at 112, using its
  tick-240 book, and reaches the same digest at 240. A request for tick 111 is refused before output is created.
  Default latest renders omit the new historical metadata fields. A CLI parser test requires `--run-dir`
  for `--at`, accepts zero, and preserves latest recovery when `--at` is omitted.

Planted bugs: 13, all caught, by these tests, `flife-runtime`'s
`a_journal_replays_only_onto_a_book_of_the_worlds_configuration` (in `tests/checkpoint.rs`) and `tests/resume.rs`.
The bugs: the run's commands never applied; the journal not replayed; the journal read for a volatile run instead;
the store held through the render; the start record without the run; pending commands not counted; applied commands
not recorded; due commands sealed but not applied; the run's world refounded; a run's video not checked first; the
binary ignoring `--run-dir`; `replay_journal` taking a book of any configuration; `open_journaled` no longer
replaying.

The test profile is optimized (`[profile.test] opt-level = 3`, with debug assertions and overflow checks on), so
the smoke run takes about 30 s. Rust floating point has no fast-math and no implicit contraction, so optimization
changes no result. FL-013's digest, pinned before the change, still holds under it.

Twenty-two planted bugs were each caught by at least one of these tests or `flife-core`'s `errors_name_their_class`
(listed in the FL-015 commit).

`tests/capabilities.rs` (6 tests, about 10 s), and two unit tests in `capabilities.rs`:
- `the_preset_reaches_its_pinned_world_on_every_route_this_host_opens`:
  - A session run of the preset reaches `PRESET_DIGEST` at 8 ticks, and the report's reference is `verified`
    there.
  - `torch` is `verified`, with all 4,096 × 8 evaluations batched and none deferred.
  - `metal` is `verified` where `MetalControllers::open` opens a device, and `unavailable`
    (`missing-capability`) where it does not.
  - `auto` takes what `ControllerChoice::auto_for` gives for the device the test opened.
  - The memory is admitted with a backend, and the video entry agrees with `video_encoder`.
- `a_route_left_no_budget_defers_everything_and_is_idle_not_verified`: the preset's budget is set to exactly its
  batched terms, so the backend is granted nothing. `torch` (and `metal`, where there is one) defers all 32,768
  evaluations, reaches the preset's world, and is `idle`.
- `a_budget_with_no_room_for_batching_refuses_the_backends_and_auto_but_not_the_reference`: the preset's budget is
  set to exactly its reference terms.
  - The reference runs.
  - `torch`, `metal` and `auto`'s admission are each refused (`budget-exhausted`).
  - `auto` reports neither a device nor a route.
- `the_binary_reports_exits_by_what_it_found_and_refuses_explicitly`:
  - With the preset, exit status 0.
  - With a budget one byte short of the reference's terms, every route is `refused`, the report is printed, and the
    exit status is 2.
  - An unreadable configuration gives an `io` error record and no report.
  - `--ticks 0` is refused.
- `video_encoding_is_reported_as_the_path_offers_it` (Unix). Each case runs with an otherwise empty `PATH`:
  - a stand-in `ffmpeg` listing `libx264` is `available`, with its version line;
  - one listing only `libx265` is `unavailable`;
  - one exiting 1 is `unavailable`;
  - no `ffmpeg` at all is `unavailable`.

  Each `unavailable` entry says why.
- `a_video_render_is_refused_before_its_first_frame_without_an_encoder`:
  - With no `ffmpeg` on the `PATH`, `flife render --video` exits 1 with `missing-capability`. Nothing is on
    standard output, and there is no frame directory and no video.
  - Where the host has ffmpeg with libx264, the same render writes an MP4, checked by its `ftyp` box. On this Mac
    (ffmpeg 8.1.2), `ffprobe` found three 32 × 32 H.264 frames. This is the first test of `--video` that encodes.
- The unit tests classify runs:
  - a route with batched evaluations and the reference's world is `verified`;
  - one with no batched evaluations is `idle`;
  - another digest, or the same digest at another tick, `disagrees`;
  - a backend failure is `failed`, even when its world agrees;
  - a route compared with a reference that did not run is `failed`;
  - the reference is `verified` only against its pinned digest.

Eleven planted bugs were run against these tests, and every one was caught:
- a disagreeing route not noticed;
- an idle route counted as verified;
- a failed backend counted as verified;
- a disagreement not counted as a defect;
- the reference never pinned;
- each route stepped once;
- the world's memory admitted as the reference's rather than `auto`'s;
- a refused Metal route read as a device;
- render's encoder check removed;
- libx264 not required;
- a refused reference exiting 0.

`tests/resume.rs` (FL-037, about 14 s), each on a 32 × 32 Appendix A ecology of 48 founders that breeds,
controllers every 4 ticks in per-organism phases, checkpoints every 7 ticks, energy brushes at ticks 3, 66, 150
and 230 on cells whose X and Y differ, and a 240-tick horizon whose uninterrupted run is the reference (it
publishes the founding checkpoint, every multiple of 7 and 240, keeps 4, journals 4 acceptances and 4 outcomes,
and its catalog indexes exactly the checkpoints it published). Each write-ahead resume (this test's first two,
and FL-038's after a kill) given `--checkpoint-every 7` publishes nothing before the tick it resumed at and,
past it, exactly the reference's checkpoints, byte for byte: every multiple of 7, not of the configured 3,840
ticks (`recover` applies the caller's persistence), and 240:
- `a_run_resumes_from_its_newest_restorable_checkpoint_to_the_uninterrupted_state`. A run to tick 152 journals 3
  outcomes and no cancellation. Its checkpoint at 147 holds controller outputs evaluated before 147, a cooldown
  running past it, newborn genomes, command 2 applied and commands 3 and 4 pending. With the 152 manifest damaged,
  `flife resume --until 240` reports 152 passed over, recovers 147, replays command 3's outcome to tick 150 or
  later, and ends at the reference digest and final checkpoint SHA-256, with 4 outcomes journaled.
- `a_killed_write_ahead_run_resumes_to_the_uninterrupted_state`. A run with no horizon is SIGKILLed after
  reporting tick 70 (exit by signal 9, no `end`); resume recovers a checkpoint at 63 or later, publishes nothing
  at or before it, and reaches the reference. Over 10 consecutive runs of the final binary it always recovered
  63; 6 times the journal held command 2's outcome (replayed to 67), 4 times only its acceptance (applied again
  at 66), so both recovery paths ran.
- `a_killed_volatile_run_resumes_to_the_uninterrupted_state`. The same at `volatile-in-memory` under `power-loss`
  publication: no journal, and the end digest equals the same configuration run without a run directory.
- `checkpoints_of_another_configuration_are_passed_over`. With another configuration's store moved in, resume
  passes over all three of its checkpoints by name and replays the journal from the founding world to the digest
  of the same run made directly.
- `a_step_advances_from_the_newest_durable_tick`. A run to tick 152 with its 152 manifest damaged: `flife step
  --ticks 2` recovers 147, replays command 3's outcome to tick 150 or later (T), starts with `ticks` T + 2,
  reports T + 1 and T + 2 in a progress record each, and ends there with its checkpoint. A second step of
  240 - (T + 2) resumes from that checkpoint, with no replay, and reaches the reference digest and final checkpoint
  SHA-256. `--ticks 0` exits 2 with nothing on standard output. Three planted defects were all caught: a step
  target taken as an absolute tick, a start record left without the resolved tick, and `--every` defaulting to 128.
- `run_directories_refuse_what_they_cannot_continue`: an existing run, a non-empty directory, a non-run
  directory, an edited `config.toml`, a tick already passed, and a run directory another live process holds; and
  the configured interval (3,840 ticks), giving only the founding and final checkpoints of a 10-tick run.

FL-022: `removals_are_journaled_checkpointed_and_replayed_like_any_command` (in `tests/resume.rs`) runs the
ecology with two removals (tick 100 at the centre, recycled; tick 160 across both seams, dissipated): it journals
six commands, removes organisms and ends elsewhere than the run without them. Stopped at 102 with its newest
checkpoint damaged, it resumes from 98 with both removals pending, replays the first's outcome and reaches the
uninterrupted world and final checkpoint bytes; SIGKILLed after tick 130 it does too.
`a_removal_branch_matches_its_control_until_the_removal_and_differs_after` (in `tests/branch.rs`) branches at
tick 112 with `--remove` at 125: the removal is command 5, the branches match at 125 and differ at 126, where only
the treated branch has removed organisms. A `persist` unit test pins `--remove` parsing.

FL-022's material brush: `materials_are_journaled_checkpointed_and_replayed_like_any_command` (in
`tests/resume.rs`) runs the ecology with two materials (tick 100 at the centre, `0=0.6,1=-0.8`; tick 160 at a
corner cell, `5=1`): it journals six commands and ends elsewhere than the run without them, and elsewhere than a
run with the same energies as plain `--inject`s, so the composition reached the field. Stopped at 102 with its
newest checkpoint damaged, it resumes from 98 with both materials pending, replays the first's outcome and reaches
the uninterrupted world and final checkpoint bytes. A direction of norm √2 is refused with exit 2 and no end
record. `a_material_branch_matches_its_control_until_the_material_and_differs_after` (in `tests/branch.rs`):
command 5, the same world at 125, another at 126. `persist` unit tests pin `--inject-material` parsing (named
channels, each once, below 32) and `listed`'s order (injections, materials, removals).
Thirteen planted mutants across the material brush (engine, codec, CLI) each ran against suites that first passed
unmutated: the moment written from the declared rather than the applied energy, the norm bound exclusive, no norm
check, zero components written, the channel off by one, a material removing organisms, a material skipping the
cell and amount check, the direction encoded backwards, the amount decoded after the direction, a repeated channel
accepted, removals listed before materials, a scheduled material sent as an energy injection, and the last channel
entry dropped. Twelve were caught on their first run. The survivor, `removes_at` answering true for a material,
is unreachable from the world (phase 1 asks only removals) and was caught once the engine test asked the public
`removes_at` directly.

FL-022's seeded introduction: `introductions_are_journaled_checkpointed_and_replayed_like_any_command` (in
`tests/resume.rs`) runs the ecology with two introductions (six organisms at the centre at tick 100, three at a
corner cell at 160): it journals six commands and ends elsewhere than the run without them. Stopped at 102 with its
newest checkpoint damaged, it resumes from 98 with both pending, replays the first's outcome and reaches the
uninterrupted world and final checkpoint bytes, so the introduced organisms, genomes and identities come back from
checkpoint and journal alike. An introduction of no organisms is refused with exit 2, no end record and
`introduction count` named. `an_introduction_branch_matches_its_control_until_the_introduction_and_differs_after`
(in `tests/branch.rs`): command 5, the same world at 125, another at 126. `persist` unit tests pin `--introduce`
parsing and `listed`'s order (injections, materials, removals, introductions). The metrics tracker admits each
report's introductions as founders of their own lineages (generation zero, born at the tick, above every earlier
identity): `the_tracker_follows_introduced_organisms_until_they_die` (in `tests/metrics.rs`) introduces six
organisms at ticks 0 and 40 and checks at every one of 600 ticks that the tracker holds exactly the committed world,
through the introduced organisms' deaths. A tracker that ignores the introductions refuses the introduction's own
tick, its live count short of the report's (planted mutant M20).
Twenty planted mutants across the introduction (engine, codec, CLI, metrics) each ran against suites that first
passed unmutated: the cap exclusive, the cap ignoring the tick's earlier entrants, a quota shortfall keeping the organisms
staged so far, a refused introduction still spending identities, the x and y cells swapped, every organism in
lineage 0, no cooldown, phase zero, the endowments unrecorded, a refused introduction reporting its declared
energy, no lower bound on the count, the limit itself refused, the introduced energy left out of the holdings,
the report not resorted, the count not encoded, the energy decoded before the count, introductions listed before
removals, a scheduled introduction sent as an energy injection, the report listing no introductions, and the
metrics tracker ignoring them. Seventeen were caught on their first run. Phase
zero survived because the ecology evaluates every tick (every phase is zero), and the unsorted report survived
because no test mixed an introduction with an earlier-phase intervention; both were caught once a test ran a
controller interval of 4 and one sealed an introduction before an injection and a removal. The energy-injection
mutant first failed to compile (`intervention` is `const`) and was caught once rewritten.

A `persist` unit test pins `--inject` parsing. Twenty-four planted mutants in the run directories, the driver,
suspension, `open_restored` and the CLI guard were each caught. One, `flife run` without its own write-ahead
guard, was caught only after the smoke test checked that the refusal names `--run-dir`: the session refuses in
the same words, but after founding the world.

`tests/branch.rs` (3 tests, FL-039, about 11 s) uses FL-037's ecology, injections and horizon. A
`write-ahead-before-apply` parent runs to tick 120 and is branched at its checkpoint at 112, which holds commands 1
and 2 applied and 3 and 4 pending:
- `a_control_branch_continues_as_its_parent_while_an_intervention_branch_diverges`.
  - Branching: a control branch and an intervention branch with a brush at tick 130 (its command 5). Each
    inherits 4 admissions, 2 outcomes and 2 pending commands, writes 1 chunk and links 10, which are the same
    inodes as the parent's files. Their founding SHA-256 differs from the parent checkpoint's.
  - The parent alone: it resumes to 240 at the uninterrupted run's digest and journal. Its retention removes its
    own names for chunks the branches share, and the control's founding checkpoint still loads.
  - Paired runs: the control and the intervention are identical at 129. A branch of the control at 129 carries
    both forks and links the control's 10 chunks.
  - At 240: the control and its branch reach the uninterrupted digest, and the intervention differs. The control's
    journal equals the uninterrupted run's. The intervention's holds the same four inherited acceptances, then its
    brush (order 4, effective at 130) and its outcome.
  - The catalog: the nested branch records both forks and its origin.
  - Admission after a restore: the intervention's checkpoint holds its brush accepted write-ahead. It refuses a
    control-session command (`WrongSession`) and a reuse of identity 3 (`ConflictingReuse`), and admits its own
    command 6.
- `a_volatile_branch_shares_its_parents_chunks_and_journals_nothing`. The same sharing and control trajectory at
  `volatile-in-memory`. The branch is named after its directory, its session is `branch_session` of the parent
  checkpoint and that name, and its catalog holds the lineage but no journal.
- `branching_refuses_what_it_cannot_branch`, covering:
  - every refusal above, each with exit status 2 and nothing made;
  - the same branch made twice, and a sibling with another name;
  - the default `--at`;
  - a branch whose only manifest is damaged, which refuses to resume while its parent still resumes;
  - another session's checkpoint copied into a branch's store as sequence 9, which resume passes over, naming the
    session.

`flife-runtime` and `flife-store` each have their own `tests/branch.rs`, for the command book's lineage and for the
linked publication and branch catalog. Thirty-four planted mutants were run against the three `tests/branch.rs`
and `tests/resume.rs`: in the book's lineage, its encoding and checks, chunk linking, the branch catalog, and
`flife branch` and resume. A first pass caught 30. The four survivors (a repeated session, a fork past the
admissions, and forks out of order, each accepted on restore, and a restored record's session left unchecked) are
reachable only through a crafted checkpoint. `flife-runtime`'s `a_crafted_lineage_is_refused_on_restore` now
catches each of them.

`tests/discovery.rs` (5 tests, FL-042, about 4 s), on FL-037's 32 × 32 ecology run to tick 120 with checkpoints
every 7 ticks, the newest 4 retained, and two energy brushes (one before and one after the discovered tick):
- `a_region_discovery_is_a_pinned_reference_and_a_reproducible_world`. A region discovery at tick 112:
  - the record equals `discovery.json`;
  - its source equals that checkpoint's record, and its identity is recomputed from its definition;
  - its organisms, their energy and its lineages equal a count over `flife inspect`'s rows by the minimum-image
    distance, and its world digest equals `inspect`'s;
  - the camera is centred on the disk and zoomed in, and the thumbnail's SHA-256 is its bytes';
  - the outline is drawn: over 150 pale pixels, at a mean distance from the centre within 2 pixels of 0.75 × 90 / 2;
  - `world/` resumed to tick 161 reaches the digest the source reaches from the same checkpoint;
  - the source store holds exactly one pin, the discovery's. The run continued to tick 161 still restores tick 112,
    while its other old checkpoints are gone;
  - the package: its manifest equals the record's and `package.json`; its schema and boundary; its source is the
    discovery's; its crop (centre, radius, centre bits) and its cells, organisms and lineages are the selection's;
    its endowment's organism energy equals a sum over `inspect`'s rows in the disk and its field energy the
    selection's; `world.ckpt` has the manifest's size and SHA-256; `read_package` verifies it; its organisms'
    identities are exactly `inspect`'s rows in the disk; its digest is the manifest's and not the source world's;
    and `flife resume BUNDLE/package` exits 2.
- `lineage_and_whole_world_discoveries_record_what_the_checkpoint_holds`. A lineage discovery with `--no-world`
  under `power-loss` has the live count and generations `inspect` shows, and only `discovery.json` and
  `thumbnail.png`. A whole-world discovery at the newest tick (120) has `inspect`'s live count and digest at zoom 1.
  Neither thumbnail has an outline, neither has a package, and the store holds both pins.
- `a_package_that_disagrees_with_itself_is_refused`. A region package at tick 112, then copies with one change
  each: a flipped container byte, `exterior = "isolated"`, an unknown crop key, the centre's bits moved, one more
  organism, schema v2, the endowment's total 1% higher, the tick one later, another configuration hash, another
  digest. `read_package` refuses each with `state-conflict`. Three more damage the container and make the
  manifest's size and SHA-256 match it, so only the streamed restore can refuse them: the genome chunk's last byte
  flipped (`incompatible-checkpoint`, "chunk genomes hash mismatch", found at the stream's end), the field chunk's
  last byte flipped ("chunk field hash mismatch", a held chunk) and a byte appended (`state-conflict`: the prefix
  declares less). `--no-package` writes none.
- `refused_discoveries_write_nothing`. A tick with no checkpoint, an absent lineage, a region of radius 0 and one
  above half the world, a thumbnail side of 0, and a non-empty bundle directory: each exits 2 with one error record
  of its kind, makes no bundle directory, leaves the non-empty one as it was, and pins nothing. `--region` with
  `--lineage` is clap's usage error. The name, description and held-run refusals are not tested here.
- `a_thumbnail_over_the_memory_budget_is_refused_before_the_bundle_exists`. A run whose budget is its own fixed
  terms and 8 MiB refuses a 4,096 × 4,096 thumbnail with `budget-exhausted`, makes no directory and pins nothing,
  and then admits the usual 160 × 90 one.
- `a_package_over_the_memory_budget_is_refused_before_the_bundle_exists` (FL-043). The crop's phase is read from
  a region discovery under the run's own budget: its peak is its fixed terms, with the render's restored-world
  terms, `render` 0 and a package term, and it is larger than the run's and the render's. The same run under a
  budget one byte below it refuses the package with exactly that phase required, makes no directory and pins
  nothing, and saves the discovery under `--no-package`. A budget of exactly the phase admits the package with the
  same package term.

Twenty-five planted mutants were run against these tests and `flife-store`'s retention tests, and all were caught:
eight in the store's pins and retention (pins ignored, preserved whatever the setting, a pin of an absent checkpoint,
an unpin that removes nothing, a misread sequence, a repeated pin reported new, pins not preserved by default, the
run ignoring `preserve_pinned_discoveries`) and seventeen in `discover` (nothing pinned, the previous checkpoint
pinned, the region not framed, not outlined or framed at twice the zoom, a lineage's organisms inverted or its
generations reversed, the checkpoint's hash as the world digest, the export from the newest checkpoint, a non-empty
bundle accepted, the description dropped, the region measured at half its radius, the identity without the name,
the export left out, an absent lineage accepted, the bundle made before the thumbnail's admission, and an admission
without the thumbnail's bytes). The last two were planted after a reading of `discover` showed that a budget
refusal made the bundle directory, which no test then checked; `discover` now makes it only after the thumbnail is
drawn, and the budget test was added for it.

`tests/transplant.rs` (5 tests, FL-042, about 4 s). A source run of FL-037's 32 × 32 ecology to tick 60 and a
region discovery of (16, 16) radius 6 there (`--no-world`) make the package; the host is the ecology founded from
seed 7:
- `a_transplant_is_a_run_that_resumes_from_the_grafted_world`, at (8.3, 24.6):
  - the record equals `transplant.json`; its offset is (−8, 9) and its centre (8, 25), recomputed here; its session
    is `transplant_session` of its inputs and not `RUN_SESSION`; its package, source and host hash are the
    manifest's and the configuration's; its organisms, lineages and endowment are the manifest's; the holdings
    identity holds;
  - the same graft made here from `read_package` and a host founded alike has the record's host digest, founders
    and grafted digest; the run's store holds exactly one checkpoint, the record's sequence and SHA-256;
  - `flife inspect --at 0` reads the record's digest and checkpoint, the host's survivors (all outside the disk)
    then the newcomers with the host's next identities, generation 0, no parent, birth tick 0, the package's
    energies bit for bit, at the oracle's positions;
  - resumed to 30 it starts from checkpoint 0 at the record's digest; resumed to 13 and then 30 it reaches the same
    digest; the host run alone to 30 does not.
- `a_transplant_without_a_checkpoint_that_restores_is_refused`: its checkpoint manifest damaged, `flife resume`
  exits 2 with `state-conflict` and "no founding world to fall back to".
- `refused_transplants_write_nothing`: a position on the host's edge, an empty name, a host of half-unit cells, a
  host capped at its founders (`budget-exhausted` of the live population, more organisms arriving than leaving,
  checked here), a host whose motion-response norm limit is a hundredth of the source's (`numerical-invalid`,
  motion response), a package with a flipped container byte (its SHA-256) and the bundle directory given as the
  package ("not a package directory") each exit 2 with one error record of its kind whose detail names its reason,
  and leave no run directory. A second transplant, of the damaged package, into a run directory is refused as one
  that "already holds a run" (so before the package is read), and leaves the first's `transplant.json` byte for
  byte, with no `.partial` beside it.
- `a_transplant_session_names_its_inputs`: changing the package, the host, the offset or the name changes it.
- `a_transplant_is_admitted_with_its_package_or_refused` (FL-043). The test adds up the host's terms itself:
  quotas, footprint, `CHECKPOINT_FIXED_BYTES` and `RESERVE_BYTES`. The package's are its restored world, what its
  restore held (checked against the container length, both chunk lengths and the larger read window)
  and the graft's parts, which exceed both worlds' genomes. A host whose budget is exactly their sum is
  admitted: `memory.package`, `checkpoint`, `render` 0, `backend` 0, and `peak_bytes` equal to the budget. One
  byte fewer is refused with `budget-exhausted`, "peak memory (maximum_total_bytes)", and no `DIR`, though that
  budget holds the host alone.

Planted bugs, 11, run with `tests/discovery.rs`, each caught: `read_package` not checking the container's SHA-256,
the boundary, the schema, the endowment's total, the source tick or the digest (the last three caught by variants
added to `a_package_that_disagrees_with_itself_is_refused` for them); the offset floored instead of rounded; the
session ignoring the name; a position on the host's far edge accepted; the founding checkpoint carrying a founded
run's command book; and `recover` falling back to a transplant's configuration's founding world. Three more, run
with `tests/transplant.rs`, each caught by `refused_transplants_write_nothing`: the early vacancy check removed (an
occupied directory is then refused only after the package is read, for the damaged package's SHA-256), the
not-a-package check removed (a missing manifest is then `storage-failed`), and `reseal` without its trait re-check
(the motion-response host then takes the package). No test covers, and none was planted for: the pin taken under
the hold that chose the checkpoint (a pin after the export would need a concurrent retention to tell apart), and
`transplant.json`'s rename into place (writing it in place would need a crash to tell apart).

The transplant's memory admission: 9 planted bugs, run with `tests/transplant.rs` and the two transplant tests of
`tests/memory_admission.rs`; 8 caught:
- `fixed_bytes` leaving out the package term, `admit_memory_beside` recording none, and the transplant charging no
  graft, no container or no checkpoint: the exact-budget test;
- `held_bytes` without the genomes, and the package read into a buffer grown by doubling: the package's heap test;
- `graft_bytes` without the host's genomes: both.

One survives: the founding checkpoint encoded whole (`flife_runtime::checkpoint` and `publish_from`, which a
branch no longer uses and is gone) instead of streamed. It is encoded after the graft has released its parts, so its peak stays within the slack the whole
transplant's bound keeps (the births term, the container and the reserve, none of them live then). A host whose
genomes outweigh the package's world and that slack, the preset at its 16,384 ceiling (about 2 GiB in one test),
would show it; none is run.

The package's streamed container: 5 planted bugs, run with `tests/discovery.rs` and the two package tests of
`tests/memory_admission.rs`; all caught. The first encoding held whole: the package's heap test. The prefix, or the
pages, written but not counted or hashed, and each write counted a byte short: the manifest's size and SHA-256 in
the heap test, and `read_package` in the discovery tests. The second encoding sent nowhere: the byte-for-byte check
and `read_package`. None was planted for the check that the second encoding seals to the first's prefix (the
encoding is deterministic, so no test can make them differ) or for the flush under power loss (a crash would be
needed to tell it apart).

The restore's admission: 6 planted bugs, run with that test (`a_resume_admits_its_restore_or_is_refused`, since
replaced by the streamed restore's) and flife-core's memory unit tests; all caught. The restored world forgetting
its container, the restore's phase never checked, the peak without it, the phase without the container or also
charging births, and the container's length as the payload's alone.

`tests/metrics.rs` (6 tests, FL-040, about 14 s):
- `the_tracker_holds_the_committed_world_at_every_tick`. FL-037's 48-founder ecology with architecture mutation at
  a quarter of births, stepped directly for 1,200 ticks, and the preset's first 320 ticks. The tracker is fed only
  the reports and sampled every tick.
  - At every tick its organisms (identity, genome, lineage, generation, birth tick, topology) equal the committed
    world's, and so do its population figures and its lineage figures. The lineages' births, deaths and deepest
    generation are recounted from the world and the reports' identities.
  - Each one-tick window equals that report: tally, flows, transfers, `I`/`O`/`D`, holdings and uptake. Its lifespans
    equal the deaths' ticks minus the birth ticks the world held before the step.
  - A second tracker sampled every 64 ticks has windows equal to sums over those reports in tick order, and the same
    population, lineage and sampled figures.
  - Every 160 ticks the sampled figures equal brute-force ones: speeds by `sqrt`, bins counted naively, Gini by the
    Lorenz curve, and Moran's I from an explicit list of neighbour pairs.
  - In the ecology, children change topology (16 times), organisms born in the run die (30) and lineages go extinct
    (39). In the preset, founders die by the thousand.
- `the_spatial_statistics_are_the_textbook_ones`. A checkerboard's Moran's I is −1, stripes' 0 and a constant's
  undefined. One unit among 50 has Gini 49/50 and all of the top decile. Gini and Moran's I equal the
  mean-absolute-difference and neighbour-pair formulas on pseudo-random grids. A clump in one bin has Morisita Q and
  an even spread 0, and a position at the extent wraps to the first bin.
- `a_run_declares_its_metrics_and_its_windows_partition_it`. 400 ticks with M = 96 give records at 96, 192, 288, 384
  and 400. The windows abut, their births, deaths, rejected births and lifespans add up to the end tally, every
  sample's lag is 0, and the last record agrees with the end survey. Without metrics the start record has no
  `metrics` key, no metrics records are emitted, and the digest is the same.
- `a_resumed_run_tracks_from_the_state_its_journal_replayed_to`. FL-037's damaged-newest case: resumed from tick
  147, the journal replays to 150. The tracker starts there, and every record after it agrees with an uninterrupted
  run's: population, lineage shares, sampled figures, and every window that starts after the resume.
- `the_tracker_refuses_reports_that_break_identity`. Real reports tampered one field at a time: a report from
  another tick, an unknown parent, a child given the identity of a live organism or of a dead one, a topology change
  from another topology, an unknown death, a death under another genome, lineage or generation, and another live
  count. Each is refused by the check meant for it, named in the error; the untampered report is then followed.
- `a_sample_refuses_an_epoch_of_another_world`. Refused: the preset's founders against the ecology's (by count); a
  seed-7 world at the first tick where it holds as many organisms as seed 42's but not the same ones (row by row);
  and an epoch one tick ahead, each by the check meant for it. An epoch behind is summarized with its lag.

Twenty-six planted mutants were run against `tests/metrics.rs`: in the tracker's births, deaths, identity checks,
lineage and window sums, lifespan buckets, the epoch check, the statistics, and the run's re-founding and final
window. A first pass caught 25. The survivor (the check that a child's identity is above every one issued, disabled)
was not equivalent: the test had reused a live organism's identity, which the live count also refuses. The test now
also reuses a dead organism's identity, which only that check refuses, and requires each refusal to name its check.
The survivor and the five other mutants the refusal tests catch were run again, and all six were caught.

`tests/experiment.rs` (8 tests: FL-041's six, one of FL-048's and `flife analyze`'s, about 9 s in release), on
FL-037's 32 × 32 ecology from the plan's own Appendix A:
- `repeated_experiments_report_byte_identically_at_any_worker_count_and_across_a_kill`. Control, `no-emission` and
  `chemistry-only` over three discovery and two held-out seeds (15 runs). One CPU worker on the reference and three
  on `auto` write byte-identical reports. The `flife` binary is killed with SIGKILL after its fourth
  `experiment-run` record, then continued with another worker count: the start record counts what was cataloged,
  only the rest run, and the report is byte-identical to the uninterrupted one; the end record's hash is the
  report's. Another experiment is refused in that directory. Every comparison is recomputed by the test's own code
  (pairs, means, counts, and the p-value by recursive enumeration of sign assignments).
- `the_catalog_keeps_every_run_whatever_its_ending`. Four conditions over two discovery and one held-out seed: a
  control, `starved` (extinct by tick 120), `crowded` (paused at the population ceiling) and `journaled` (refused:
  `write-ahead-before-apply` without a run directory). All 12 are cataloged and listed in order with their status,
  extinction, tick and detail. Each records file hashes to its row; its last line is the end record (same digest
  and tick) or the error. Each manifest names its experiment, condition, split, seed, ordinal, configuration hash,
  result, records file and hash, a host with cores, and the asupersync commit `Cargo.lock` resolves. Counts match
  per condition and split; the extinct runs are compared (survival difference −1 on every seed); the paused and
  refused ones are unpaired.
- `a_selection_rule_sees_only_discovery_runs_and_holds_out_the_rest`. A basal-cost sweep (0.3 and 1.2) with `max
  final_live`. The pick is the condition with the higher discovery mean, the candidates' means and run counts are
  the discovery runs', and only the control and the pick run on the held-out seeds, with one held-out comparison.
  Continuing the finished experiment runs nothing and gives the same selection and the same report bytes.
- `every_named_ablation_changes_what_it_names`. All named ablations against a control with architecture mutation at
  half of births, 240 ticks, from each run's own records: no emission paid; no topology change but parameters
  still mutated; a controller-cost flow under 1e-9 of the control's (rounding residue, below); no mutated
  parameter or topology change, births still happen and live parent–child pairs are bit-identical; no emitter-tick
  but births; under fresh offspring under a quarter of parent–child parameters identical against over 90% in the
  control.
- `specifications_that_would_hide_a_choice_are_refused`. A good specification resolves, with each condition's
  ablation keys and shared overrides recorded. Thirteen one-change variants are refused (overlapping seeds, no
  discovery seed, no control, a blank selection, an override of a key the base lacks, the seed, an ablation's key,
  an unknown ablation, a repeated name, an invalid value, an empty sweep, an unknown measure, an unknown field), and
  so is a directory holding other files.
- `the_sign_flip_test_by_hand`: [1, 2, 3] → 1/4, [3, 1] → 1/2, [1, −1] and zeros → 1, twenty ones → 2/2^20, and no
  value for no seeds or more than twenty.
- FL-048 extends three of them. The endings test reads each run's last `metrics` line from its records file and
  requires the last-record measures to equal it field by field, and the live-topology count to equal the end
  survey's. An extinct run's clumping, speed and lineage entropy are undefined, and its comparison's
  `organism_morisita` effect has n = 0 and names every paired seed, while `field_gini` keeps every pair. The
  report declares all 24 measures with the right basis. The refusals test requires the design to list the
  measures and the identity to hash the design. Every comparison check now pairs per measure.
- `a_run_is_measured_by_its_last_metrics_record_only_at_its_end` (FL-048): a 120-tick run with a metrics record
  every 50 ticks has records at 50, 100 and 120. `Measures::of` takes `LastRecord::of` the tick-120 record, and
  none from the tick-100 record or from no record.
- `analysis_pools_experiments_into_the_pairs_their_reports_compare` (`flife analyze`). The emission experiment above
  and the same design on disjoint seeds (4 and 5; 13) pool. For every condition, split and measure, the pooled
  differences are the two reports' differences concatenated, with summed counts and undefined seeds, the mean of
  the concatenation and `sign_flip_p` of it. Each part is its report's `n` and mean difference, and some measure
  differs. Analyzing leaves both catalogs' files, and their database and log bytes, as they were. The binary
  prints one line equal to the library's record, byte-identical twice. Refused, each naming the difference: one
  directory, one experiment twice, 60 ticks, a metrics interval of 40, another control, a condition redefined
  with another ablation, seed 3 held out after the first experiment's discovery (in either order), and seed 2
  pooled again. A directory without a catalog is `storage-failed`, with nothing created in it, and so is a file
  in the catalog's place that is not a database, left byte-identical with nothing created beside it. Eight planted
  defects were all caught: no duplicate-seed check, the pooled effect from the last experiment only, the metrics
  interval unchecked, the control unchecked, the condition definitions unchecked, a part's mean difference negated,
  no cross-split check, and the catalog opened read-write (which leaves FrankenSQLite's two lock files beside a
  file that is not a catalog).

Seven planted mutants in FL-048's measures were each caught: undefined seeds not named, an undefined measure
counted as zero, organism Moran's I read from the field, the identity without the measures, topologies counted
with none alive, a sampled measure declared complete, and a last record of another tick used. The last survived
its first run, since a run always ends with a metrics record at its last tick; the direct test above was added
and catches it.

Eleven planted mutants were run against `tests/experiment.rs` (the two model mutants also against `flife-engine`'s
`tests/ablation.rs`), and every one was caught:
- a continuation that reruns cataloged runs (the kill test and the selection test's continuation);
- a selection rule that also counts held-out runs (the selection test's continuation);
- incomplete runs paired, the report leaving out runs that did not reach their tick, and only complete runs
  cataloged (the endings test);
- the sign-flip test counting only strictly more extreme sums, and its denominator off by one (the test by hand
  and the recomputed comparisons);
- a condition allowed to set its ablation's key, and held-out seeds allowed to repeat discovery seeds (the
  refusals test);
- `chemistry-only` decoding the controller's output and `fresh-offspring` inheriting the parent's genome (the
  ablation test here, and each model's own evidence test in `tests/ablation.rs`).

`tests/inspect.rs`: `inspection_reports_the_committed_world_as_a_direct_world_holds_it` runs the
48-founder ecology to tick 30 with checkpoints every 7 ticks; the newest inspection is tick 30 with the run's last
digest, and inspections at checkpoint ticks 28 and 21, replayed ticks 29 and 31, and reconstructed founding
ticks 0 and 7 equal a world founded and stepped directly in the test, organism by organism, every field cell,
the digest and both energy totals. Source checkpoint provenance is kept distinct from the inspected tick.
`tests/history.rs::inspection_replays_late_commands_and_cancellations_without_changing_saved_run` checks both
durability modes against directly recorded worlds, including commands admitted after the source checkpoint,
cancelled commands, and pending commands beyond the saved end. The saved checkpoints and command catalog stay
unchanged. The history tests also cover damaged checkpoint fallback, founding reconstruction, branch boundaries
and refusal while another writer holds the store.
`a_directory_without_a_run_is_refused_untouched`. Six planted mutants (the tick ignored, velocity for
position, the field plane reversed, affinity left out, a founder its own parent, organism energy doubled) were each
caught. `a_weight_dump_prints_an_organisms_whole_controller`: a run like the first, inspected at replayed tick 29 with
`--weights` for its newest and oldest organisms, prints two `weights` records after every other record, in that
order; each
one's identity, genome, topology and parameter count, and its layers' rows of weights then biases, read back as
`f32`, are its genome's parameters in a world stepped directly to tick 29, bit for bit, 104 inputs into the first
layer, each fan-in the last fan-out and 36 outputs from the last; an organism the world does not hold is refused
(`state-conflict`, exit 2). Planted bugs, each caught: the rows cut at the fan-out, the dumps in reverse order,
the biases left out, the parameter count the layer count, an unknown organism skipped, the dumps not printed, and
the genome's identity off by one. A genome named by the organism's own identity survived, as it must: every
founder, birth and introduction issues one organism and one genome identity together, so the two are equal in
every run.

`tests/memory_admission.rs` (20 tests, FL-043, about 50 s in a workspace run; a counting global allocator,
`peak_alloc`, test only). The figures below were recorded with genome-only streaming. Current tests derive the expected
restore term from the lengths of both streamed chunks and the maximum window.

- `a_resume_streams_its_genomes_and_admits_what_it_held`: the preset's run, checkpointed at tick 8 with
  `pause-and-stream`, resumed under its own budget. `start.memory.restore` is the checkpoint the store loads
  without its genome chunk (3.08 MiB) and one 1 MiB window, of a 161.30 MiB container. The restore's phase,
  1,343.16 MiB, is below the run's 1,396.14, which is the peak; holding the container, it was 1,500.38. At a
  budget of exactly the run's phase, which that restore exceeded, the run and its resume are admitted. (The
  refusal of a restore's phase over the budget is now the engine's `tests/restore.rs`: on the preset, a streamed
  restore's phase is never the larger.)
- `a_restore_holds_its_world_and_one_window_not_its_container`: restoring the branch test's tick-8 checkpoint
  (below) peaks at 280.36 MiB: the world's 274.05, the 4.08 MiB it held of the checkpoint (`restored_bytes`) and
  2.23 MiB of temporaries, within `RESTORE_ALLOWANCE` and `RESTORED_ORGANISM_BYTES` (640 bytes) for each of its
  4,096 organisms (fitted to this restore and the package's below: about 538 bytes an organism and 0.13 MiB
  besides). Holding its container, it peaked at 438.58 MiB.
- `a_package_holds_no_more_heap_than_its_crop` (FL-042): the world of the branch test's tick-8 checkpoint (below),
  cropped to radius 64 about its centre (3,223 organisms), is written as a package. Cropping alone peaks at 243.22
  MiB (the crop holds 240.67), within `World::crop_bytes`'s 248.54, which bounds the crop too. (Its entrants grew by
  doubling until they were reserved at the measurement's count: 243.94.) `write_package` peaks at 243.41, at most
  cropping's peak and `CHECKPOINT_FIXED_BYTES`, for a container of 127.36 MiB. The file equals the crop's checkpoint encoded whole, and the manifest names its size and SHA-256.
  Before the container was streamed it was held twice beside the crop (each chunk in its own buffer, then all of
  them copied into the container): `flife discover` of that disk with its package peaked at 775.26 MiB, and now
  peaks at 518.01 (the world and the crop).
- `a_branch_holds_no_more_heap_than_its_restore` (FL-039): the preset run to tick 8, checkpointed at 0 and 8, is
  branched at 8. Restoring that checkpoint peaks at 280.36 MiB (the world's 274.05 and 4.08 of its 161.30 MiB
  container). The branch, from opening the parent to its record, peaks at the same 280.36: at most the restore's
  peak and `CHECKPOINT_FIXED_BYTES`. 10 chunks are linked and 1 (the command closure) written. Before the founding
  checkpoint was streamed, the branch peaked at 696.7 MiB: a second container, beside the encoder's genome chunk
  buffer grown by doubling; before the restore streamed its genome chunk, both peaked at 438.58.
- `a_package_is_read_within_its_term_and_keeps_its_held_bytes` (FL-042): the preset 8 ticks on, cropped to radius
  24 about its centre (469 organisms) and written as a package, is read back. Its restore held exactly the 20.30
  MiB container but its genome chunk, and one page-sized window: 3.18 MiB. The reading's peak, 137.94 MiB, is
  within its term (138.57: the world's 135.39 and the restore's 3.18) and `RESTORE_ALLOWANCE` (1 MiB, for the
  restore's own configuration parse and entrant lists). The restored world keeps 135.37 MiB, within 1% of its
  `held_bytes`. Holding the container whole, it peaked at 156.06 MiB (167.76 before that buffer was reserved for
  the file's length).
- `a_transplant_holds_no_more_heap_than_its_terms` (FL-042): that package into the preset's host of 4,096
  founders. The heap from reading the package to the published record peaks at 591.2 MiB, in the graft. The bound
  is 761.9 MiB (779.0 while the container was held whole): the admitted terms, with the host's genome term at its
  founders' and the package's actual parameters, not the quota. Without the graft's parts (205.2 MiB of the
  package term) the bound was 573.8 MiB with the container held whole, and the heap exceeded it.
- `the_preset_is_admitted_term_by_term`: on the preset each term is its source (the configuration's quotas, the
  world's footprint, `RESERVE_BYTES`) and the peak is their sum: 1,375.7 MiB on the reference (genomes 1,152.0,
  state 19.63, field 6.95, scratch 79.25, births 53.88, reserve 64.0). With `torch` the scratch adds the batched
  lists (105.13 MiB) and the backend is granted the remaining 646.4 MiB of the 2,048.
- `a_budget_below_the_terms_is_refused_before_anything_is_created`: a budget of the genome quota plus 8 MiB, with
  `pause-and-stream` checkpoints, is refused with `budget-exhausted`, and the run directory does not exist.
- `a_small_backend_budget_defers_and_never_changes_the_run`: a 48 MiB backend grant on `torch` for 24 ticks ends
  at the reference's digest, with both batched and deferred evaluations, and the backend's resident peak at most
  the grant (40.9 MB of 50.3 MB).
- `a_full_population_holds_no_more_heap_than_its_terms`: `population.maximum_count` 4,096, the founders' count, on
  `torch` for 48 ticks, the population full throughout. The allocated fields and scratch never change, and the
  process's heap peak from founding (356.5 MiB) is
  at most the admitted terms with the genome term at the arena's actual peak and the backend at its resident peak
  (370.8 MiB).
- `a_filling_introduction_stays_within_the_staging_term`: 512 founders of a capacity of 4,096, and at tick 0 an
  introduction of the other 3,584. The step holds 142.60 MiB above the world before it: within the staging term
  (13.47 MiB), the introduced genomes' parameters (136.55 MiB) and the state's room to its bound (1.34 MiB).
- `a_tick_of_births_stays_within_the_staging_term`: 2,048 founders of a capacity of 4,096, each with 64 energy, no
  cooldown and an attempt rate whose probability rounds to one, so every founder attempts in one tick. With the
  preset's mutation all 2,048 are born, and the step holds 82.03 MiB above the world: within the staging term
  (13.50 MiB), the children's genomes' parameters (78.32 MiB) and the state's room (1.14 MiB). With mutation all
  but off every candidate is an effective no-op, so each attempt tries all 8 and all 2,048 are rejected: 3.45 MiB.
- `a_render_holds_no_more_heap_than_a_plain_run_and_its_render_term`: the preset rendered at 1280 x 720 for 8 ticks
  every 2, in points and in density, holds at most the heap of the same world stepped without observers plus the
  admitted render term (observers held 52.7 MiB above the plain run, against a term of 302.5 MiB, which charges
  incompressible frames and the full ceiling).
- `a_runs_own_heap_beyond_its_world_is_within_the_reserve`: the preset run headless on the CPU reference for 8 and
  for 64 ticks, its records kept, ends on the digest of the same world founded, admitted and stepped directly. At
  both lengths it holds 5.66 MiB more heap than that world (289.70 against 284.03 MiB), within the 64 MiB reserve:
  the runtime's, the session's and the records'.
- `a_renders_term_is_its_observers_and_a_short_budget_encodes_fewer_frames`: at 320 x 180 the term is exactly the
  feed, the view's buffers, the frame's job, the CPU route's buffers and four encodings. A budget with room for two
  encodings gets two; one byte short of room for one is refused.
- `a_frames_encoding_holds_no_more_than_its_allowance`: one PNG encoding of noise (no matches) and of a flat frame
  at 96 x 64 to 1920 x 1080 holds, with the frame, at most 47.8 bytes a pixel (noise at 640 x 360), within the
  allowance.
- `a_views_own_buffers_hold_no_more_heap_than_its_reserved_bytes`: a view of the preset at its 16,384 ceiling, shown
  twice in points and twice in density, holds 9.40 of its 9.68 MiB at 1280 x 720 and 16.00 of 16.27 at 4K (FL-033's
  textures and the field's values copy; the vertex grids held 14.49 of 16.41 and 45.56 of 47.82).
- `a_pan_or_zoom_allocates_no_layer_texture` (FL-033): that world's 4K view, in points and in density, through a zoom
  of 3, a pan and a zoom of 16, allocates at most 440 bytes a placement (the quads), less than the field's 256 KiB
  texture: both layers keep their textures. A layer that rebuilds on a pan fails it (the field's 262,584 bytes, the
  density's 2,074,040).
- `a_cpu_frame_holds_no_more_heap_than_the_views_frame_terms`: a 4K CPU frame of that world holds its draw list
  within what `frame_bytes` adds to the preparation limit (7.75 MiB in points), its job within `frame_bytes`
  (72.1 MiB of 88.8 in points, 0.01 in density) and, above the job, within `offline_bytes` (55.6 of 95.5 MiB;
  with the preset's bloom 63.65 of 114.24 MiB, 8.08 MiB more: the bloom's ring of 138 rows of row sums at sigma
  1.5 (8.09 MiB), within the 18.75 MiB charged for the widest bloom's 320; the whole frame's took 126.56 MiB
  before FrankenManim `c6ad9c5b`).
  FL-033 found the job's heap above FrankenManim's accounting once the grids' triangle allowance was gone (72.1 MiB
  against a `frame_bytes` of 56.8); `JOB_BYTES_PER_DRAW` now charges it.

Eleven planted mutants were run against these tests and `flife-engine`'s, `flife-backend-cpu`'s and
`flife-backend-metal`'s FL-043 tests, and every one was caught: the source supports, the lanes at a new worker
count and the batched lanes left unreserved (the footprint and installation tests); the CPU backend making a shard
whatever its budget, the Metal backend skipping its shard check, and its owner unbounded (the budget world tests);
the admission never refusing, the births term left out of the sum, and the run directory created before the
admission (the tests here); and the staging term set to zero (the filling introduction). Two were first missed:
the unbounded owner, until the Metal test asserted the owner's limit, and the zero staging term, until the
filling introduction was added. The full-population heap test alone has too little margin to see it.

Second slice: 24 planted bugs, 22 caught. Caught: the admission's render term, batched lists, backend grant and
refusal; render's view buffers, frame job, CPU frame buffers, fewer encoders and `start` record; the view's dot
and triangle charges, its field once shown and once made, the grid's quad count, the grids counted once, the float
frame, the density bins and the draw list; the Studio's upload, device and feed-slot terms; and an unprojected
standalone epoch. The triangle charge (640 cut to 400) and the draw list survived the first run and were caught
after a grid-dominated world (a ceiling of 64) joined the frame sweep and the draw list was measured on its own.
Two survive. The encoding loop ignoring the admitted count (`>= ENCODERS`) is unseen: the number of frames
encoding at once is not observable from outside, and the render term's slack hides it on the heap. A job compiled
without the limit is unseen because a correct limit is never reached; FrankenManim's refusal past it was seen only
when the triangle charge was planted short.

**Validity domain.** The `reference-small-world` preset and the configurations `flife-engine` founds, at
`volatile-in-memory`, on the native current-thread runtime with one owner and one client. FL-037's run directories
also at `write-ahead-before-apply`, one process per run directory, on local file systems (APFS tested here).
The driver future is heap-pinned before `block_on`, and the client task heap-pins its command/checkpoint/metrics
future once when it starts. This keeps their state out of executor and task-registration copies, with two
allocations per run and no additional task or per-tick allocation. The checkpoint writer lock remains held
through client error suspension and journal drain. The experiment and trajectory regressions exercise this path.

**Known gaps.**
- FL-043 gaps (first slice):
  - The Studio is admitted (second slice), but only `flife-studio`'s headless tests check it: see its contract.
  - The encoding allowance and the preparation coefficients are measured on the pinned FrankenManim, not derived
    from it. The preparation limit is enforced by FrankenManim; the encoder's working set is not, and is charged
    at its worst measured case (noise).
  - `reserve` is a declared allowance. Its host part is measured on the preset only: a headless run holds
    5.66 MiB beyond its world (`a_runs_own_heap_beyond_its_world_is_within_the_reserve`), and a run directory's
    catalog and store stay within their own 8 MiB allowance (`tests/checkpoint_memory.rs`). A Metal driver's own
    host heap is not measured: it allocates outside Rust's allocator. Its device side is measured, by
    flife-backend-metal's `tests/device_memory.rs`:
    - the controller kernels hold 0.36 MiB on the device;
    - beyond what the owner counts, the device holds 0.10% more for the backend's buffers;
    - the owner admits no more than the device's headroom, and the backend's budget is cut to it.
    That measurement is of the controller backend alone. flife-studio's `tests/frame_device.rs` measures what
    FrankenManim's renderer holds on the device for offscreen frames, against the Studio's render term. The
    other Metal stages' owners and a window's drawables are not measured.
  - The births term is an analytic worst case. The filling introduction tests its entrant and event part, and a
    tick in which every live organism of half the capacity attempts (all born, or all rejected after every
    candidate) its birth part.
  - Shards are never freed before `forget`, so a backend stays at its peak (FL-026); the budget bounds that peak.
- Only `validate`, `capabilities`, `run`, `resume`, `step`, `commands`, `render`, `branch`, `compare`, `experiment`, `analyze`, `inspect`,
  `discover` and `transplant`. A separate `export` is a later item (§14.6): frames come from `render`, a world from
  `discover`'s full-world export and the Studio's timeline export.
- `flife render --run-dir` gaps:
  - Historical `--at` recovery needs complete surviving command history. A branch or transplant cannot render
    before its earliest valid state checkpoint; a volatile run whose command history has no valid checkpoint
    cannot reconstruct an earlier interval.
  - Its restore is admitted with the render, as its own phase (`start.memory.restore`, FL-043), but only once it
    has happened: a budget it exceeded is refused before the first frame, not before the restore.
  - It is the CLI's. The Studio's `--export` still replays a timeline from the founding world (its contract).
  - The frames show the committed world only: no clock, camera keyframes, captions or provenance overlay
    (§13.8's timeline).
- `flife capabilities` gaps:
  - Not probed: the Studio's window, which is its own probe (no window test runs on this Mac), FrankenManim's
    Metal frame route and its CPU renderer.
  - No real host has shown a route that disagrees with the reference. The classification is unit-tested, but the
    binary's exit status 1 is never exercised.
  - Only the preset at 8 ticks is pinned. With `--config`, or at other ticks, the reference is reported, not
    verified.
  - Eight ticks of the preset have no births, so the routes are compared on controller evaluation alone. On every
    route, births, mutation and the field run on the CPU reference.
  - No timings: one unrepeated run per route would be noise, not a measurement.
  - The video check runs `ffmpeg -encoders` and does not encode a test video. An ffmpeg whose libx264 fails when
    encoding is found only by the render.
  - It is not FL-051: there is no packaged application and no fresh-install test.
- FL-042 gaps:
  - FL-042 is formally blocked by FL-020 (the Studio window); the bead stays open whatever these slices satisfy.
  - The Studio has no discover or transplant action; a run the Studio (or any process) holds is refused, as for
    `branch`.
  - `flife branch` and `flife inspect` now admit their restored worlds against `[execution] maximum_total_bytes`
    (FL-043; `branch` also charges `CHECKPOINT_FIXED_BYTES` and refuses before creating its run directory;
    `tests/memory_admission.rs::branch_and_inspect_refuse_over_budget_without_creating_files`). As with `resume` and
    `discover`, the admission runs once the world is restored (because the world's terms are known only after
    restoring it). `discover`'s crop is admitted before it is made; `flife transplant` is admitted (above).
  - `discover`'s crop term counts the population's genome arena and index entries at its capacity, as a world's
    footprint does, though a crop holds only the disk's organisms: 248.54 MiB against the 240.67 the crop holds at
    radius 64 on the preset.
  - The transplant's package term over-counts in three ways:
    - it adds the reading phase (the package world and what its restore held) to the graft phase, though they are
      not live at once;
    - its `births` term is charged, though it takes no step;
    - a restore's own temporaries (the configuration parse and the entrant lists: 0.39 MiB for 469 organisms) are
      the reserve's, as they are for every restore.
  - The graft holds about a second host world because it is all or none and rebuilds the survivors' genomes in a
    fresh quota. Moving the survivors instead would halve that; it is not done.
  - A package is one disk with one boundary condition, `exterior = "host"`. Other shapes, and other boundary
    conditions (an isolated or periodic exterior), are not built. Nothing outside the disk travels: not the
    surrounding field, the sources or the neighbours, which §14.5 warns a colony may depend on. Whether a
    transplanted colony survives is an experiment's question, not a guarantee.
  - A transplant is made only at founding. Grafting into a running world (an intervention with ledger flows at a
    committed boundary) is not built, and neither is a rotation or a move by less than a cell.
  - Whole-colony transfers require the package's cell size, topology catalog and parameter type; selective
    transfers enforce only the contracts of the selected components. Grafted organisms become
    founders: their parentage, generation, birth tick, held output and cooldown are reset, and their ancestry is
    not carried into the host's lineage records.
  - `read_package` reads the container's file twice (to hash it, then to restore it; at most 16 GiB), and checks
    the decimal endowment to 4 units in the last place, not bit for bit (the bits are checked through the restored
    ledger).
  - `transplant.json` records provenance; no code reads it. The catalog records only the transplant's session,
    from which the package and host are not recoverable without it.
  - `numerical-invalid` for a host disk a measurement refuses is in `World::graft`'s contract but not exercised
    through `flife transplant`.
  - A crash between the pin and the commit point leaves a pin that no `discovery.json` names. It keeps its
    checkpoint until unpinned; nothing lists or removes such pins yet.
  - Nothing unpins: deleting a bundle leaves its pin in the source store.
  - A lineage selection is recorded, not drawn: its thumbnail is the whole world, unframed and unhighlighted.
- FL-039 gaps:
  - §14.4's aligned paired measurements are available through `flife compare`; synchronized side-by-side Studio
    views are not implemented here. Parent/descendant comparison needs the exact parent checkpoint still intact;
    cousins need a shared exact fork record. Two forks at different checkpoints of one root do not establish
    that ancestry from session IDs alone. Experiment reports (FL-041) provide seed-ensemble statistics for runs
    founded afresh per seed.
    Nothing assumes common random numbers stay coupled after the branches' births differ.
  - Changes at a fork are limited to the explicit compatible rates and model-control groups above. Controller
    ABI, feature toggles, timestep, source declarations and quotas cannot change through `--config`.
  - Sharing is hard links, so the parent and the branch must be on one file system. Across file systems the
    store falls back to writing each chunk. That path is shared with damaged parent chunks, which are tested, but a
    cross-file-system branch is not.
  - A linked chunk is one file under several names. Damage in place, such as a bit flip, therefore reaches every
    store that links it. Each store verifies a chunk's SHA-256 on load, so the damage is detected but not repaired.
    Retention removes only a store's own names.
  - A branch needs its own founding checkpoint, or a later one, to resume. If none restores, it is refused rather
    than re-derived from the parent.
  - The parent must not be running while it is branched (its store's writer lock refuses it). Branching a live
    session at a checkpoint taken by its owner is not supported.
  - `run_identity`'s refusal of a catalog recording more than one run is not tested.
- FL-037 gaps:
  - Checkpoints of the 48-founder test ecology are about 2 MB each.
  - Power loss is FL-035's protocol (flush order), exercised by publishing under `power-loss`, never by cutting
    power. Kills are tested at whatever point the process reached, not at every step of a checkpoint (FL-035 and
    FL-036 test those).
  - Intervention batches are accepted before a run, branch, resume or step begins stepping. Interactive
    submission during an active CLI run is not exposed; Studio uses the session command port for live controls.
  - Retention is by count. Pinned discoveries and journal compaction (§16.7) are later, and the catalog's
    checkpoint index keeps rows for retired manifests.
- FL-038 evidence (`tests/checkpoint_memory.rs`, a counting global allocator, `peak_alloc`, test only; and
  `tests/resume.rs`):
  - A `pause-and-stream` checkpoint of the preset (160.7 MiB) streamed, committed, verified and retained peaks at
    1.02 MiB of heap beyond the live world, within `CHECKPOINT_FIXED_BYTES` (3.06 MiB). The same checkpoint
    encoded whole in memory, the negative control, peaks at 421.5 MiB.
  - Runs of the preset to tick 64, checkpointing every 32 ticks, in `pause-and-stream` and in
    `bounded-background` with four pages and with one: the same checkpoints (ticks 0, 32, 64) byte for byte, the
    same digest as a run without checkpoints, and the newest restoring to it. Background pages retained:
    2,162,700, 4,194,304 and 4,194,304 bytes against four pages; exactly one page against one. Heap peaks (one
    run each, M5 Ultra): the run without a run directory 226.3 MiB; `pause-and-stream` and one page the same;
    four pages 1.95 MiB above it.
    The bound asserted is the admitted peak plus an 8 MiB run-directory allowance.
  - Admission by the numbers on the preset, the fallbacks and their reasons, the refusal before anything is
    created, and the configuration naming the mode.
  - The journaled ecology with four brushes, its checkpoints taken `bounded-background` with one page: the same
    checkpoints as `pause-and-stream` at every multiple of 7, each indexed in the catalog, the same final world;
    SIGKILLed once it had reported tick 70 (its checkpoint at 63 not yet committed), it resumed from 56 to the
    uninterrupted state.
  - The queue's own tests: a full queue holds the encoder at its budget; a stopped writer releases every queued
    page and refuses more; an abandoned encoder ends the queue without a seal.
  - 14 planted mutants in the queue, admission, the run's checkpoint path and its records, each caught; one
    (`Producer`'s drop not ending the queue) by hanging the queue test until the harness's 600 s timeout.
    Restoring the whole in-memory encoding in `pause-and-stream` peaked 419.8 MiB above the run without
    checkpoints and failed the run-level bound. With `flife-store`'s 16, 30 in all; 29 caught on their first
    run.
  - Cost (the `flife` binary, the preset for 256 ticks on 16 CPU workers, checkpoints at 0, 128 and 256 under
    `power-loss`; one run each on an M5 Ultra at host load about 25, so no speed claim): without checkpoints RSS
    243–245 MiB and 3.3–3.4 s. `pause-and-stream` RSS 265.4 MiB, 6.23 s, each checkpoint pausing the run 0.9–1.0 s
    (before FL-038: RSS 1,621 MiB, 6.87 s). `bounded-background` with the preset's 128 MiB: RSS 328.9 MiB, 5.00 s,
    28–45 MiB retained, pauses 0.37–0.78 s (the last includes the wait at the run's end); with 4 MiB: RSS
    274.5 MiB, 5.06 s, 4 MiB retained. The checkpoints are 152–169 MB; the digest is the same in every run.
- FL-038 gaps:
  - No incremental mode: every checkpoint is written in full and a single birth rewrites the genome chunk; there
    is no copy-on-write paged genome bank (§16.5, A.2). A 4,096-organism checkpoint is about 161 MiB.
  - `bounded-background` needs a budget of at least one page, or it streams instead.
  - The admission covers the checkpoint's own heap only. §19.4's other terms (state, scratch, render, births,
    backend) and the whole M_peak preflight are FL-043.
  - The heap is measured by the test allocator, not RSS; file-system caches and FrankenSQLite's own pages are
    outside it. The 400k profile is not measured.
  - Retention verifies hashes without decoding (see `flife-store`'s gaps).
- `render` draws on FrankenManim's CPU reference 3D route, a tick per frame at most, at the epoch's texel resolution
  for the field. There is no Metal or CUDA offline route, no motion interpolation between ticks, and no audio.
  FrankenManim's Metal 3D route was measured on these frames (`examples/frame_routes.rs`, M5 Ultra, GPU shared
  with other work): 189 ms per 1,280² frame against 48 ms on the CPU route with 36 threads, and 445 against 57 ms at
  2,160²; about 70% of its time is the wait for the GPU. With FrankenManim `dfdc7d18`'s unclipped-triangle path
  both routes prepare faster (CPU 21.5 ms, Metal 163 ms at 1,280², same bytes on each). FrankenManim `f401a947`'s
  per-tile triangle lists then take the Metal route to 28 ms at 1,280² (from 166) and 32–34 ms at 2,160², level with
  the CPU route (23 and 30–41 ms), with the same bytes as before. Its RGBA8 frame differs from the CPU's by one in 0.02% of
  the bytes (332 of 1.6 M pixels at tick 64), so it would also change the written frames. The
  MP4 encoder is an external `ffmpeg` on `PATH`; without it `--video` is a typed `missing-capability` refusal after
  the frames are written.
- The CLI schedules cell and region energy/material brushes, disk removals, seeded introductions and source
  power/composition replacements at fixed ticks. Introductions still seed fresh genomes; choosing an existing
  genome for introduction remains unbuilt.
- The survey sees only live organisms. Pairs and triples need their relatives alive. FL-040's records carry each
  lineage's births, deaths, deepest generation and extinction, but no ancestry tree.
- The survey compares whole genomes and hashes every live genome, which is cheap at this scale.
- FL-040 gaps:
  - Metrics are NDJSON records only. §16.6 puts lineage summaries and sampled metrics in the run catalog; no catalog
    table holds them yet. FL-041's experiment catalog hashes each run's records file, metrics included, but does
    not index the metrics themselves.
  - No genome-content diversity per window. The client sees genome identities, not contents. Every birth perturbs
    the traits, so distinct contents would equal the live count. Sampled trait distances need genome access, which
    only the end survey has (exact, once).
  - The sample runs on the client between steps. It is bounded and timed, but not in the background: a sampler that
    holds the epoch's lease while the session steps on is not built.
  - The sampled figures are of the F32 epoch: positions, velocities, and the field averaged over texel blocks (at
    most 512 a side). They are not the F64 committed state.
  - Measured at 48 and 4,096 organisms (the preset for 1,024 ticks on 16 CPU workers with a record every 128
    ticks: folding took 4 ms in all and a sample 0.7 ms median, 3.2 ms at most; the digest is the pinned one with
    and without metrics; whole runs took 9.15 s against 8.86 s (medians of three interleaved runs each), inside the
    spread of the runs without metrics (8.85–9.78 s) at host load 55–65). 400k is not measured.
  - A resumed run's lineage counts start at its tracker's start. Lineages extinct before it are not reported.
- The preset is calibrated for viability, not studied. It is not an evolved population, a selected seed or a claim
  of indefinite persistence. Ecological parameters are refined through declared experiments in FL-048.
- Deaths recycle energy only on explicit removal, which is not a command yet (FL-022). In the preset every death is
  exhaustion.
- FL-041 gaps:
  - By default jobs have no run directory or checkpoints, so `write-ahead-before-apply` conditions are refused
    and cataloged as such. `--retain-worlds` supplies normal persistence and retains final worlds for follow-up.
    An interrupted uncataloged job still restarts from founding; mid-job resumption of its complete metrics is
    not implemented. Imports retain the exact completed endpoint and its command history for follow-up.
  - `shuffled-decisions` implements §15.3's action-shuffling control within each tick's due cohort. It preserves
    that cohort's exact raw-action multiset and evaluates each controller against its own sensors and recurrent
    state before reassigning actions. Non-due and singleton cohorts are unchanged. Actions are held until the
    recipient's next evaluation; controller weights and physiological state stay with their original organism.
    `shuffled-inheritance` permutes complete genomes
    within a tick's admitted birth cohort; it does not change singleton births or inherited non-genetic state.
    `frozen-decisions`
    freezes action outputs within each lifetime; it does not freeze recurrent physiology, inherited weights, or
    chemistry-driven motion. `chemistry-only` decodes every action from zero (σ(0) everywhere), and
    `fresh-offspring` gives each newborn its founder genome.
  - `no-emission` sets the emission rate to 0, so gates still open (emitter-ticks are counted) but nothing is paid
    or deposited. A gate threshold of 1.0 passes configuration validation but `ActionDecoding::new` refuses it at
    founding ("out of range"); that inconsistency predates FL-041 and is why the ablation uses the rate.
  - `no-complexity-cost` leaves a controller-cost flow of a few ulps per tick: `MaintenanceBill::settle` attributes
    the rounded payment's remainder after basal and sensor to the controller term. Removing it would change the
    model's arithmetic (a new model identity); the test bounds it instead.
  - The measures are end-of-run scalars: tally totals, the end state, and one render-epoch sample at the last
    metrics record (FL-048). Time series, trait distributions and lineage shapes stay in the records files; the
    report does not compare them. The sampled figures are of the F32 epoch at 16 × 16 bins, not of the F64
    committed state.
  - The sign-flip test is exact up to 20 paired seeds and absent beyond; no multiple-comparison correction is
    applied, so a claim names its measure in advance (§15.5) and the report lists every comparison.
  - The source revision is `git rev-parse HEAD` when the build script last ran (uncommitted edits are not
    detected; `unavailable` outside a checkout). The hardware group reads `sysctl`/`sw_vers` on macOS and
    `/proc` and `/etc/os-release` elsewhere; a fact a host does not expose is absent.

