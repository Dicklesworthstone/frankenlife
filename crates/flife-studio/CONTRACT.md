# flife-studio contract

**Purpose.** FL-018 (`flife-jdf`) covers FrankenLife's safe native input host and first interactive Studio
(plan §13.1, §13.6). FL-019 (`flife-g90`) adds live switching between its colour mappings, raw views and density
rendering (§13.4), the configured bloom on glowing frames (§2.3), the shown mapping's colour key in the overlay
(§13.4's legend: `legends`, `flife_manim::ColorMapping::legend`), and the field's chemical composition and its
chosen moment channel beside its energy (§13.4's "Local field": keys C, `[` and `]`, `--field-mapping`,
`flife_manim::FieldMapping`), keyed after the colour key. FL-020 (`flife-err`, part) adds the camera (zoom about the pointer, drag pan across the seams,
reset), selection by displayed stable identity (§13.6), and the display one committed state late, organisms moving
between epochs by identity (§13.5). FL-021 (`flife-zyc`, part) reads a selected organism back from the session as a
bounded snapshot at its committed boundary (§14.2), with what the committed field offers it where it stands, its
children's and descendants' counts and the ancestors its line passes through (the world traces its ancestry from
the founding), and what it sensed, its controller's activations and what its budget stages paid and received once
the session has stepped while watching it, and draws it as a panel in the
overlay, read again once a second while the world runs. FL-022 (`flife-2jj`, part) adds energy, removal, material,
seeded-introduction and selected-genome cloning brushes: a click becomes a world-space command that the session applies at its next open boundary, the region a click would act on is outlined on the world, and the Studio reports the tick it applied
at and the energy it moved (§14.3, §12.3); T has the camera track the selected organism (§14.3's camera-follow
target). FL-024 (`flife-xut`, part) reports its clocks honestly (§12.2): the
scientific ticks committed per wall second and the simulation-time to wall-time ratio, beside the frames presented.
They are drawn as text in the window's top-left corner, with what the session is doing and what a click will do.
The overlay's lines are `overlay_text`'s: the run and its tick, the clocks, plan §14.1's persistent telemetry
(`telemetry_lines`), the shown mapping's key (each swatch in the colour that mapping gives its label; the topology
key labels the run's catalog members by their hidden widths), the field's key while the field shows its
composition, the armed brush and the selection, the armed
brush's preview (`preview_line`, §14.3), then the inspector panel. A count of a trillion or more, and a magnitude of 100,000 or more, is written in scientific
notation, so no line grows without bound. The telemetry is the shown epoch's (`flife_render::Metrics`): the live
population and its logical parameters; the neural cadence and the full-population evaluations a wall second; the
genomes' allocated bytes against their quota and the memory budget's headroom above the admitted peak; the
births, introductions and deaths since founding, the capacity pauses and whether a fault stopped the run; the
ledger's injection, removal and dissipation, the organisms' uptake and the residual; and the model, seed and
durable checkpoint. The binary prints the same quantities as a `telemetry` record a second.
It closes the G0 native-input gap: the presenter's real AppKit events reach FrankenLife as typed
input. The live world is shown in a native window, through FrankenManim's Metal 3D route and the `flife-manim`
adapter. For FL-024's frame study (G6, §13.7) the same Studio runs with no window (`Surface::Offscreen`): typed
input is posted to it, each frame is rendered through the same Metal route and read back, and the binary's
`--offscreen` runs its own loop that way and reports its frames' times and its camera moves' latency.
FL-023 (`flife-w5q`, part) records the Studio's presentation timeline (§13.8, live capture). A recording Studio
(`StudioOptions::record`, the binary's `--timeline FILE`) notes every change a frame makes to its view, every
frame drawn with the tick shown and its wall time, and the commands the session applied. `replay` founds the
world again and steps it with those commands at their ticks, and redraws each frame through the same Metal route,
byte for byte, closing on the Studio's world or refusing. The timeline's header records the fixed projection the
affinity and composition colours were drawn through (`TimelineProjection`, plan §13.4's recorded matrix and
scaling: its rows, its matrix and its divisor's bits), and `replay` refuses one drawn through another (a header
from before projections were recorded has none and is taken). `export` (the binary's `--export FILE --out DIR`)
writes that replay through FrankenManim's frame and encoding paths: a PNG a frame, a y4m video on a constant
clock with its repeats and drops declared, and a manifest of the provenance (G10), the projection among it. Asked
(`ExportOptions::mp4`, `--export-mp4`), it also encodes that y4m as H.264 MP4 with the ffmpeg on the `PATH`
(`flife_cli::encode_y4m`): the samples tagged with what they hold, not converted, and the manifest names the
ffmpeg, its arguments and the MP4's SHA-256. For long exports, `--export-stream-mp4` sends the same fixed-rate
Y4M samples directly to ffmpeg during replay. The output directory contains the lossless PNG sequence, the
finished `capture.mp4` and the manifest. `encoded.source_sha256` identifies the exact raw stream, so it can
be compared with the `video.sha256` of a Y4M export. The MP4 is published after successful replay and encoding.
The direct encoder uses one decoding, filter and encoding thread each, one reference frame, zero B frames and
zero lookahead. `encoded.settings` records the ffmpeg arguments through the output format. The final argument
is a temporary filename. `concurrent_encoder_reservation_bytes` is included in `admitted_peak_bytes` before
the output directory is created. It allows 128 MiB for the process, 48 bytes per padded pixel for image planes
and encoder workspace, and 256 bytes per output slot for MP4 indexing. Each dimension rounds up to 64 pixels
and adds a 64-pixel margin on each edge. Actual process RSS depends on the ffmpeg build, allocator and OS.
The reservation is a planning estimate. The OS does not enforce it.
A resumed Studio records too: its header names where the session started (`TimelineStart`: the run directory's
absolute path, the checkpoint restored and the tick opened at), the Studio pins that checkpoint for the timeline,
and `replay` restores it (`flife_cli::restore_checkpoint`) instead of founding, then steps it to the tick opened
at with the commands the book applied.
`TimelineIntervention::ShiftSource` records the stable source identity and both signed displacement components
as exact hexadecimal F64 bits, so source relocation supplied through the command API or a resumed run replays
at the same boundary (`tests/timeline.rs::source_shift_timeline_preserves_signed_displacement_bits`). Source
relocation has no dedicated Studio gesture; the existing CLI and session command APIs supply it.
FL-024 (`flife-xut`, part) keeps a session in a run directory (`StudioOptions::run`, the binary's `--run DIR`;
`Keeping`, §14.1's durable checkpoint tick, §16.3): the configuration, the command journal and checkpoints, kept by
`flife-cli`'s own run-directory library, so `flife resume`, `flife branch` and `flife inspect` take it, and the
telemetry line names the newest checkpoint's tick. It also reopens such a directory (`Studio::resume`, the
binary's `--resume DIR`): the run goes on from its newest valid checkpoint and the journal past it, in the same
directory, with its pending commands and its checkpoint chain.

**Inputs.**
- A `ValidatedConfig`. `[presentation]` gives the window size, the background, the frame rate, the colour
  mapping, the bloom (`bloom_enabled`, `bloom_strength`: `WorldView::set_bloom`, FL-019) and the dots'
  smallest radius on screen (`point_radius_pixels`, in points: `WorldView::set_point_radius`, FL-019; a radius
  above 24 points refuses the start).
  `StudioOptions` can override the size, make the window fixed and set the starting `Style`.
  The Studio's view compiles a frame's dots on up to 8 threads, or this host's cores when fewer
  (`WorldView::set_preparation_threads`, FL-033; 8 measured 0.742x the time of one on a 25,000-organism-sized job).
  The dots compiled on those threads keep their rows in shared blocks, one allocation for about 128 dots
  (FrankenManim `d670e74e`; no speed is claimed for that step). The Metal route flattens and checks the frame's triangle rows on as many (FrankenManim `d87fd3f3`; no speed
  is claimed for that step), and builds its per-tile triangle lists on as many (`3a8d8de8`; 8 measured 0.506x
  the time of one on a 25,000-organism-sized frame). It keeps the frame's tables in device buffers between
  frames, writing each over the last frame's when it fits (`9b116eee`; no speed is claimed for that step). No
  frame depends on the count or on the kept buffers.
- With `StudioOptions::run` (`--run DIR`): a directory that is absent or empty, and a configuration whose
  `maximum_total_bytes` less `maximum_allocated_genome_bytes` holds a checkpoint (`flife_cli::admit`). Its
  `[persistence]` gives the interval, mode and retention, and `[execution] command_durability` the journal.
- With `Studio::resume(dir, options)` (`--resume DIR`, no configuration argument): a run directory `flife run`, the
  Studio or `flife resume` kept. Its own configuration is the run's; `flife_cli::recover` reads it, checks the
  run identity, restores the newest checkpoint that verifies (skipping and naming any that do not; with none, the
  founding world, which a branch does not have, so a branch with none is refused), and `flife_cli::open_session`
  replays the journal past it. `options.run` (the run stays in its own directory) is refused before anything
  opens, as is a directory that holds no run. With `options.record`, the timeline's header names the start
  (`TimelineStart { run_dir, checkpoint, tick }`, `checkpoint` `None` for the founding world), and once the
  session opens the checkpoint is pinned (`Checkpoints::pin`) under a holder of the timeline's own, which the
  header names (`TimelineCheckpoint::pin`), so retention keeps it while `persistence.preserve_pinned_discoveries`
  holds (the default).
- For a window: the process main thread, macOS, Metal and a window server. Offscreen
  (`StudioOptions::surface = Surface::Offscreen { scale }`): any thread and a Metal device; the content area is
  `size` points at `scale` pixels a point, and `title` and `resizable` are unused.
- The presenter's typed input and its pixel density. They come from frankentorch `ft-kernel-metal` at rev
  `37e0d05e`, through FrankenManim `fmn-render` at rev `eeb40faf`.
  - The kinds are pointer moved, button, scroll, key, modifiers changed, focus gained, focus lost, pointer capture
    lost and resized (with logical size, backing scale and drawable size).
  - The presenter queues at most `INPUT_QUEUE_CAPACITY` = 1024 events between polls. It coalesces motion, scroll and
    resize, and counts every drop.

**Outputs.**
- Source editing (FL-022, plan §14.3): the host retains one fixed-size `SourceSnapshot` and an explicit
  `SourceDraft`, with at most one bounded inspection outstanding. `S` opens the editor, brackets cycle stable
  zero-based source identities, `-`/`=` adjust power within eight steps of the inspected value (one lower step
  is off), and `/` copies the selected organism's inspected affinity. A click applies absolute power and
  composition; a drag submits a signed world-unit path translation, preserving power, chemistry and phase.
  Neither draft changes nor selection change science. Source changes, tool switches and lost capture cancel
  unfinished drags. The latest snapshot's tick labels its predicted next deposit, and its one-sigma ring is
  drawn through the existing region/timeline path. Observation refresh after steps and once per second while
  running does not overwrite a draft; old replies cannot seed a newly selected source, even after cycling back.
  Source edits use `Intent::Intervene`, so admission, application ticks, journal, checkpoint and replay are the
  same as other brushes. Source records keep the stable identity, exact power/direction or displacement, and
  seen/application ticks. The source overlay replaces organism detail while armed to stay within its existing
  text budget. Pure state tests are in `src/sources.rs`, input/session regressions in `tests/controls.rs` and
  `tests/brush.rs`; `tests/offscreen.rs::source_tool_applies_the_displayed_draft_and_drag_through_the_session`
  covers the native host on a Metal device. A Linux run does not qualify that native test.

- `Controls`: a pure state machine from `InputEvent`s to `Intent`s and presentation state. It holds the pointer, the
  held buttons, focus, the surface metrics and a tally by kind. `follow(status)` tracks the session's current run,
  and `refused(intent)` handles an intent the lane refused.
  - Keys go by virtual key code, so they do not depend on layout:

    | Key | Intent |
    |---|---|
    | Space (not auto-repeat) | `Resume` or `Pause` |
    | → or `.` (auto-repeat steps again), while paused | `Step` |
    | Esc, or ⌘W | `Close` (once) |
    | 1 to 7 | colour by lineage, energy, generation, motion, topology, chemical affinity, or lineage lit by energy |
    | R | the next look: glow, raw, then sphere |
    | D | switch dots and density |
    | F | show or hide the field |
    | C | show the field's energy, its chemical composition or its chosen component, in turn (FL-019) |
    | `[` or `]` | show the field's chosen component, then choose the previous or next of its 32 channels, wrapping (FL-019) |
    | 0 | the whole torus again (a `CameraMove::Reset`) |
    | E | arm the energy brush, or disarm it (FL-022) |
    | Shift+E | arm nutrient-field depletion |
    | Shift+R | arm trail-field depletion when `dual-carrier-trails` is enabled |
    | X | arm the removal brush, or disarm it (FL-022) |
    | M | arm the material brush, or disarm it (FL-022) |
    | Shift+M | arm the trail brush when `dual-carrier-trails` is enabled; otherwise explain its unavailability |
    | I | arm the introduction brush, or disarm it (FL-022) |
    | K | arm the selected-genome cloning brush, or disarm it (FL-022) |
    | S | arm the source editor; brackets choose a source, minus/equal edit draft power, slash copies inspected affinity; click applies the draft, drag shifts the selected path |
    | `[` or `]` with a depletion brush | decrease or increase the removed fraction through 25%, 50%, 75%, 100% |
    | W (without ⌘) | dump the selected organism's whole controller (a `CameraMove::Weights`, FL-021) |
    | T | track the selected organism, or stop (a `CameraMove::Track`, plan §14.3) |
    | G | arm the measuring tool, or put it and its disk away (plan §14.3's temporary measurement region) |

    The style keys, 0, W, T, G and the brush keys ignore auto-repeat and ⌘ (⌘W closes), and produce no intent. A
    brush key with another brush armed switches to its brush. `brush()` is the armed brush. G arms the measuring
    tool and puts any brush away; a brush key puts the tool away. `measuring()` says whether it is armed: never
    with a brush.
  - Pointer gestures become `CameraMove`s, in logical points, kept in order until `take_moves()` (reserved once
    for a poll's events):
    - a primary press that moves more than `CLICK_SLOP_POINTS = 4` is a drag: `Pan` by the whole motion since the
      press, then by each move, so the pans sum to the pointer's motion;
    - with the energy, material or removal brush armed as the press leaves the slop, the drag draws that brush's disk instead and pans
      nothing (FL-022, plan §2.2's "draw an intervention region"): `drawing()` is its centre, the press, while it is
      held and the same brush still armed. Removal releases `Drawn { center, edge, disposition }`; energy and
      material release `DrawnRegion { center, edge, brush, settings }`, with the total amount captured at release.
      Each gesture submits one command, regardless of how many pointer events it received. A
      release with the brush disarmed or switched makes no move; a drag that left the slop panning keeps panning;
    - with the measuring tool armed as the press leaves the slop, the drag draws its disk the same way, and the
      release is `Measure { center, edge: Some(edge) }`. A drag draws for whichever tool was armed as it
      left the slop, and only a release with that one still armed takes the disk: the removal brush armed during
      a measuring drag removes nothing, and the tool armed during a removal's drag measures nothing;
    - a primary press released within the slop is a click: `Select { at }` at the press, or with a brush armed at
      the release, `Brush { at, brush }` (FL-022), or with the measuring tool armed, `Measure { center: at, edge:
      None }`;
    - capture loss ends a press: no click, no more panning;
    - a vertical scroll is `Zoom { anchor, factor }` about the pointer, `factor = scroll_zoom(dy, unit) =
      exp(rate · dy)` with `ZOOM_PER_POINT = 0.01` (trackpad points) or `ZOOM_PER_LINE = 0.1` (wheel lines), the
      exponent limited to ±`ZOOM_STEP_LIMIT = 8`; up zooms in.
  - `drawable_size` is the content area at the screen's density (`SurfaceMetrics::backing_size`: the logical size
    times the backing scale, rounded on each axis). `hover` is the world point under the pointer.
- `SessionThread`: the FL-014 session owner and one controller task on an Asupersync current-thread runtime, on its
  own thread.
  - Intents arrive on a bounded lane of `INTENT_CAPACITY` = 16. The main thread only `try_send`s.
  - Every intent gets exactly one `Status`, on a standard channel the main thread drains without blocking.
  - A resume uses `SessionHandle::start`, added to `flife-runtime` by FL-018. It reports `Running { run, from }` at
    once. A watcher task, owned by the controller and joined at close, reports the run's end as `Ended { run, at,
    why }`, and run numbers keep a late end from touching a newer run.
  - A pause reports `Paused { at }`. A step reports `Stepped { tick }` or `StepHeld { at, why }`. A refusal reports
    `Refused`, and close reports `Closed { at }`.
  - FL-021: `Intent::Inspect { organism, seen }` asks `SessionHandle::inspect_organism` and reports
    `Inspected { organism, seen, snapshot }`: `seen` is the source tick of the epoch it was selected on, unchanged,
    and the snapshot is the organism at the session's committed boundary, which its `tick` names, or `None` when
    the committed world no longer holds it.
  - FL-021: `Intent::DumpWeights { organism, seen }` asks `SessionHandle::organism_weights` and reports `Weights {
    organism, seen, weights }`: `seen` unchanged, and the organism's whole controller (`ControllerWeights`) at the
    session's committed boundary, which its `tick` names, or `None` when the committed world no longer holds it.
  - FL-022: `Intent::Intervene { stroke, seen }` submits the stroke's intervention as a `Command` for
    `Target::NextAdmissible`, stating the session's configuration hash, with identities counting on from the
    session's last command (`CommandBook::last_command`, read once as the session thread starts: 0 for a fresh
    session, the earlier sessions' last for a resumed run, so an identity is never reused). Commands a resumed run
    left unfinished get a watcher each as the thread starts, so their outcomes are reported as the session's own
    are. An acceptance reports `Submitted { command, stroke, seen, effective }`,
    `effective` being the committed tick whose boundary it applies at; a rejection reports `Refused` with the
    engine's error class for an invalid payload, or `wrong-session`, `revision-mismatch`, `late`, `queue-full`,
    `conflicting-reuse`, `stopped` or `closed`, and takes no identity. A watcher task, owned by the controller and
    joined at close, asks `SessionHandle::status` every `OUTCOME_POLL` = 20 ms and reports
    `Finished { command, outcome }` once the command is terminal: for `Applied`, the tick it applied at, the tick
    that published it and the energy it moved. A paused session holds the command until a step or a run reaches
    its boundary. At close, a pending command's watcher stops when the session refuses its status.
  - Plan §14.3's temporary measurement region: `Intent::Measure { center, radius, seen }` asks
    `SessionHandle::measure_region` and reports `Measured { seen, measurement }`: `seen` unchanged, and what the
    disk holds at the session's committed boundary, which the measurement's `tick` names
    (`flife_engine::RegionMeasurement`: exactly the organisms a removal of that disk there would take, their
    energy summed as the removal sums it and their distinct lineages, and the field cells whose centres the disk
    holds and their energy). A disk the world cannot measure (a centre off the world, a radius not finite and
    positive or wider than half the shorter side) reports `Refused` with `numerical-invalid`. Nothing is
    submitted and the world is unchanged.
  - Plan §2.2's "Follow descendants of a selected organism": `Intent::Follow { organism, seen }` asks
    `SessionHandle::follow` and reports `Following { seen, line }`: `seen` unchanged, and the line of descent the
    session's world now follows from that organism, begun at the committed boundary (`line.since`). An organism
    the world does not hold alive, or a world that does not trace its ancestry, reports `Refused` with
    `state-conflict`, and the line followed before is kept. From then on every epoch the session publishes
    carries the line (`Epoch::followed`): in the tick its organism dies the line passes to its heir, the
    descendant then alive fewest generations below it and then the eldest, or ends with none alive. Following
    is observer state: nothing the session commits holds it, so it changes no digest, and a checkpoint does not
    keep it.
  - FL-024: `SessionThread::spawn_kept(owner, handle, Some(checkpoints))` keeps the session's run directory
    (`keep`). It publishes the founding checkpoint before it takes any intent (when the interval is not zero),
    and then, also before any intent, holds the session (`SessionHandle::hold`) at the next multiple of the
    interval after the committed tick. A checkpointer task, owned by the controller, waits for the hold to be
    reached, takes a checkpoint there (`flife_cli::Checkpoints::take`) and moves the hold to the next multiple, so
    every checkpoint a running session takes is at a multiple and each multiple it reaches has one, as `flife
    run`'s do. A run waits at a multiple only while its checkpoint is taken, a step there waits with it, and the
    session commits the same worlds. Plan §2.2's pre-intervention checkpoint: an `Intervene` intent while the
    session is paused (`inspect` says not running) first publishes a checkpoint of the committed boundary, where
    the stroke will apply, unless the chain's newest is already at that tick (another stroke's there, or the
    checkpointer's at a multiple), so `flife branch --at` that tick makes a control holding every command before
    the stroke and none made there. A stroke while running takes none. The checkpointer and the session thread
    share the chain behind an `asupersync` mutex (`OwnedMutexGuard`, so the checkpointer's future is `Send`),
    and the chain remembers the tick and the newest command its newest checkpoint holds. Closing pauses the
    session, releases the hold (which ends the checkpointer's wait), publishes the closing boundary unless a fault
    stopped the world or the newest is at that tick and holds every command the session does (always, under
    `write-ahead-before-apply`, whose journal replays them; under `volatile-in-memory`, only when no command was
    accepted after it), publishes a background checkpoint in flight, and suspends the session rather than closing
    it. Each checkpoint reports
    `Checkpointed { tick, epoch, sequence, sha256, bytes, retired, mode, paused_seconds }`; a failed one, or a hold
    refused, reports `Unkept { kind, detail }`: the hold is released and no more are taken while the session runs
    on.
  - `close_reporting()` is `close()` that also returns every status not yet taken, those reported while it
    closed last (a run's end, a kept session's last checkpoints, the close); `Studio::close` puts them in
    `StudioClosed::statuses`.
- `Keeping` (FL-024): `Keeping::new(dir, config)` refuses a directory that holds anything (`flife_cli::vacant`) and
  admits the checkpoint (`flife_cli::admit`), creating nothing; `checkpoint_bytes()` is the checkpoint term the
  Studio's memory admission charges (`memory::admit_kept`); `open(world, config, session)` writes the
  configuration, opens the chunk store and catalog, and opens the session through `flife_cli::open_session`
  (journaled under `write-ahead-before-apply`). `Studio::open` asks `Keeping::new` before any surface opens.
  `Studio::kept()` names the directory and the admission. `Keeping::recovered(dir, config, admission)` keeps a
  directory `flife_cli::recover` reopened, with the admission its `Checkpoints` made; `Studio::resume` opens the
  session over the recovered world and command book through `flife_cli::open_session`, charges the same
  checkpoint term, and keeps the reopened `Checkpoints`, so the chain's sequences go on from the newest.
  `Studio::resumed()` is `Some(Resumed { checkpoint, skipped, tick })` for a resumed Studio: the checkpoint it
  restored (`None` when only the founding world and journal were there), the checkpoints skipped as invalid, and
  the tick it opened at.
- `brush` (FL-022): `Brush::{Energy, Removal, Material, Trail, DepleteNutrient, DepleteTrail, Introduction, Cloning, Source}` and `Stroke`, a click's world-space payload.
  `preview(brush, viewport, logical, cells, pointer, supplies)` is plan §14.3's preview: `Preview::Stroke` with
  exactly the stroke `stroke` makes for a click at the pointer and, for a cell, that cell's world rectangle
  (`cell_region`), or `OffWorld` (no pointer or content area, or the margin), or `NoMaterial` (the material brush
  over the world with no material). `overlay::preview_line` says it: what a click adds or removes, in the model's
  energy units, and its region in world units, such as `a click adds 64.0 energy to cell 12, 30 (x 12.00 to
  13.00, y 30.00 to 31.00 world units)`, or for a removal `a click removes the organisms within 1.23 world units
  of the pointer: 50% of their energy to the field, the rest dissipated, none out of the world`
  (`[death] residual_energy_recycle_fraction`); figures carry three significant digits of the cell width or the
  radius. The removal preview names the pointer, not its coordinates, so moving within a cell, or with the removal
  brush, does not change the overlay's text and lay it out again. `preview_region(preview)` is the region the
  frame outlines on the world (`flife_manim::Region`): the cell's rectangle, or the removal's disc, and whether
  the stroke removes energy (a removal does: the share not recycled to the field is dissipated); none without a
  stroke. `drawn(viewport, logical, center, edge)` is the removal a drag draws: centred on the world point under
  the press `center`, its radius the drag's length on screen at the drawable's density and the view's zoom, at
  most half the shorter world side (a drag of 12 points is a click's disk exactly); `None` with the press in the
  margin, an empty content area, or a drag of no length or a nonfinite one (`min` would otherwise take a NaN
  radius to the cap); the release may be anywhere. While a disk is drawn the preview is `drawing(viewport,
  logical, center, pointer)`: `Preview::Drawn { stroke }`, exactly what `drawn` makes for a release at the
  pointer, `None` when the press was off the world, sent to the disposition the keys set (`drawing(viewport,
  logical, center, pointer, disposition)`); `preview_region` outlines it as a click's disc, and the line is `a
  release removes the organisms within 4.57 world units of the press: …`, or `a release does nothing: the press
  was off the world`.
  `drawn_brush(brush, viewport, logical, center, edge, supplies)` shares that disk geometry for energy and material:
  `Stroke::EnergyRegion` and `Stroke::MaterialRegion` become `InjectEnergyRegion` and `InjectMaterialRegion`.
  Their amount is the total energy shared across cell centres in the periodic disk, with the containing cell
  as fallback if none are covered. The material direction is captured from `Supplies::material`; no material
  means no stroke. `drawing_brush` previews exactly that release, `preview_region` outlines its disk in the
  adding colour, and the line names the total energy and radius. `DrawnNoMaterial` explains that the release
  needs a selected organism. Clicks retain their single-cell payloads; introduction and cloning drags still pan.
  `Brush::Trail` makes a `Stroke::TrailRegion` on both click and drag, mapped directly to
  `InjectTrailRegion` with eight local Carrier-1 components. A click shares removal's 12-screen-point disk;
  a drag shares `drawn`'s geometry. Its independent amount step uses the same 1–4,096 energy range, initially
  64, and is a total across the disk. `trail_for` extracts components 24–31 of the already inspected
  effective-affinity template in `Supplies::material`, normalizes them independently through the existing
  conservative unit-direction routine, and returns no direction for a zero or invalid tail. This is an
  affinity-based composition template, not a claim to copy the organism's controller-chosen emission.
  Nutrient channels do not enter that normalization. No additional genome readback or simulation path is added.
  `NoTrailMaterial` and `DrawnNoTrailMaterial` explain a missing direction; their previews never outline an
  injection. A valid preview names the total energy, world radius and Carrier 1, with the eight signed local
  components displayed in two bounded rows. The disk has the existing adding colour.
  The host enables Shift+M from `V2Feature::DualCarrierTrails`, independently of `V2VisualMappings`.
  Without that capability, the key cancels a held gesture, disarms the previous tool, and displays
  `Preview::TrailUnavailable`; it never falls back to nutrient injection. Choosing another tool clears that
  notice. Switching into or out of the trail brush, disabling its capability, or losing focus/capture discards
  its held gesture. One release queues one stroke with the amount captured at release, through the existing
  `Intent::Intervene` owner path and its durable command/timeline payload. Plain M and T retain their meanings.
  `DepleteNutrient` (Shift+E) and `DepleteTrail` (Shift+R) make `Stroke::DepleteField` on click and drag,
  with the same periodic disk geometry and a separately remembered fraction per carrier. Brackets choose
  25%, 50%, 75% or 100%, initially 100%; they resume their field-channel function with another brush armed.
  Depletion needs no selected organism or composition. Its preview states the chosen carrier, percentage and
  radius, and that organisms remain; its disk uses the removal colour. The command is `RemoveFieldRegion`,
  removing that fraction of the chosen field reservoir and proportionally scaling its moments at the sealed
  boundary. It does not delete organisms or disable sources. Actual removed energy is returned by the session.
  Nutrient depletion is available on both models. Trail depletion uses the same scientific capability gate
  as trail injection and explains `TrailDepletionUnavailable` when absent, with the previous tool disarmed.
  Tool changes, focus/capture loss and loss of the trail capability cancel held gestures. Each release submits
  one exact carrier/fraction payload; JSON records include both fields, and the timeline preserves geometry
  and fraction bits while refusing unknown or missing carrier names. Plain E and R keep their original behavior.
  `stroke(brush, viewport, logical, cells, at, supplies)` maps the logical point `at` through the viewport to the
  world point under it, `None` in the letterbox margin or while the content area is empty. `Supplies::settings`
  is a `BrushSettings` (FL-022's amount, count and disposition): each energy brush's amount and separate counts
  for founder introduction (`count()`) and cloning (`clone_count()`), each a power of two of its default, `BRUSH_ENERGY × 2^k` for `k` in `ENERGY_STEPS` = −6 to 6 (1 to 4,096
  energy) and `BRUSH_INTRODUCTION × 2^k` for `k` in `INTRODUCTION_STEPS` = −3 to 3 (1 to 64 organisms), and the
  removal's `Disposition`; `BrushSettings::DEFAULT` is 64, 8 and `Recycle`. `scaled(brush, up)` doubles or halves
  that brush's own amount or count, unchanged at the end of its range and for the removal;
  `next_disposition()` goes `recycle`, `dissipate`, `remove`, then `recycle` again:
  - energy: `Stroke::Energy { cell, amount }` (by default `BRUSH_ENERGY`, 64, 32 founders' endowments), the field
    cell whose square holds the world point, `⌊x / (L / cells)⌋` on each axis; `Intervention::InjectEnergy`;
  - removal: `Stroke::Removal { center, radius, disposition }`, centred on the world point,
    `BRUSH_RADIUS_POINTS` = 12 points on screen at the drawable's density and the view's zoom, at most half the
    shorter world side; `Intervention::RemoveOrganisms` with that disposition: by default `Disposition::Recycle`,
    so removed energy goes where a death's does; `Dissipate` (`unrecycled-death`, none to the field) or `Remove`
    (`command-removal`, out of the modeled world, the ledger's removed term). `Stroke::disposed(disposition)` sends
    a removal elsewhere and leaves any other stroke; `clicked` and `drawn` make the disk recycled, the geometry
    the measuring tool shares, and the host disposes it as the keys set;
  - material: `Stroke::Material { cell, amount, direction }` in the same cell, `direction` being
    `Supplies::material`, or no stroke without one; `Intervention::InjectMaterial`. The Studio supplies the selected
    organism's `material_for(affinity)` (using `snapshot.effective_affinity` when `V2-12` affinity rotation is
    active, otherwise `snapshot.traits.affinity()`): the unit direction `a / ‖a‖₂`, shrunk as source directions are
    until `‖·‖₂² ≤ 1` holds as the engine sums it (`flife_field::sources::unit_direction`). Under `bounded-affinity-v1` a
    packet of composition `z` converts at `η_max tanh(k a·z − b)`, which over `‖z‖₂ ≤ 1` is largest along `a`, so
    the brush adds the material that organism converts best; the cell's composition moves towards it;
  - introduction: `Stroke::Introduction { cell, count, energy }` in the same cell, `count` organisms (by default
    `BRUSH_INTRODUCTION`, 8) drawn as founders, each with `Supplies::founder_energy` (`population.initial_energy`);
    `Intervention::IntroduceOrganisms`;
  - cloning: `Stroke::Cloning { donor, cell, count, energy }` in the same cell, carrying
    `Supplies::donor`, the selected stable `OrganismId`. K arms it; `-` and `=` halve and double
    its own count from 1 to 64, initially 8. Each clone receives `Supplies::founder_energy` as declared
    external energy; `Intervention::IntroduceClones` copies the donor's immutable genome with fresh
    founder state. Selection and cloning clicks drained in one input batch retain their order: a stroke
    keeps the donor and count at its click, even if a later click selects another organism. No inspection
    or full-genome readback is needed to make the stroke.
    Without a selection, no stroke is submitted and `Preview::NoDonor` explains why. With a donor,
    the preview outlines the destination cell in the adding colour and names the full donor identity,
    count, per-clone endowment, total external energy and cell index, for example
    `clone #42: 8 x 2.00 = +16.0 energy; cell [10, 13]`.
    The session resolves that exact donor at its next admissible boundary. An absent donor, or insufficient
    capacity for the whole introduction, yields zero introduced organisms and zero applied energy under
    the engine's existing all-or-none introduction semantics. The `submitted` record includes `donor`
    as a full `u64`; its absence leaves other brushes' record shapes unchanged.
    K toggles the tool only. Already submitted strokes follow the existing command lifecycle:
    closing an unkept paused session cancels pending strokes, while kept sessions suspend them for recovery.

  The removal's preview line says where its energy goes: recycled, `…: 50% of their energy to the field, the rest
  dissipated, none out of the world`; dissipated, `…: all their energy dissipated, none to the field, none out of
  the world`; taken out, `…: all their energy out of the world, none to the field, none dissipated`. `drawing`
  takes the disposition too, so a drawn disk's preview is what its release applies.
- `measure` (plan §14.3's temporary measurement region): `Disk { center, radius }` in world units, `Disk::of`
  the disk of a removal (none for another stroke) and `Disk::region()` its disc outlined in the measurement
  colour (`flife_manim::RegionEffect::Measures`). `measure::clicked(viewport, logical, at)` is the disk a click
  measures, exactly the removal brush's click disk there (`brush::clicked`, `stroke`'s for `Brush::Removal`);
  `measure::drawn(viewport, logical, center, edge)` the disk a drag draws, exactly `brush::drawn`'s; each `None`
  where those make no stroke. `measure::preview(viewport, logical, pointer, drawing, placed)` is what the armed
  tool shows: while a drag pressed at `drawing` is held, `MeasurePreview::Release` of what its release at the
  pointer would measure; otherwise the disk `placed`, `Placed`; or with none, `Click` of what a click at the
  pointer would measure (`None` off the world). `overlay::measuring_lines` says it: `a click measures within 1.23
  world units of the pointer; a drag draws the disk`, `a release measures within 4.56 world units of the press`
  (or that it measures nothing off the world), and for the disk placed, `radius 4.56 world units: measuring`
  until the measurement of that disk (its centre and radius equal) is in, then `r 4.56 world units  tick 5,120
  3 lineages  1,064 cells` and `energy: 17 organisms = 41.2  nutrient 700.2  trail 112.2`. Here `r` is the radius,
  and the energy line gives the organisms' total energy and each field carrier's energy, with double spaces
  separating the readings to fit the existing HUD budget. Trail energy reads `off` without that carrier and
  `0.0` when enabled but empty. The aggregate field energy remains in the `measured` record; the two-line HUD
  shows the carrier breakdown instead. The lines leave
  the centre out, as a brush's preview does: the outline shows where, and the record says it exactly. In
  the overlay `measuring` joins the line naming the brush and the selection, and the lines follow it where a
  brush's preview would.
- `Studio` is the main-thread host. It opens the window at `PixelDensity::Backing`: the window keeps its size in
  points, and each frame fills its device pixels (FL-020). Each `frame()`:
  1. drains typed input through `Controls` and offers the resulting intents;
  2. drains statuses;
  3. refits the `WorldView` when the content area or the screen's density changed. The view's pixels per point is
     the backing scale, so sizes given in points (dot floor and ceiling, the selection ring, density bins, the pick
     radius) look the same on any screen;
  4. takes the controls' style if it changed;
  5. applies the frame's camera moves in order to a copy of the viewport: a zoom about the pointer's drawable
     position, a pan by the drag times drawable pixels per point, a reset to the fit; a click picks among the shown
     epoch's organisms through the view as it stood at that click, within `PICK_RADIUS_POINTS = 8` logical points
     (scaled to drawable pixels) or within a dot as drawn, whichever is wider (`WorldView::pick_in`); then takes
     the view and the selection. A click that selects an organism offers
     `Intent::Inspect` for it with the shown epoch's tick as `seen` (FL-021), counted with the frame's intents or
     refusals, and then `Intent::Follow` for it (plan §2.2), likewise counted; the host follows the line from
     that organism once the offer is taken, and a click that selects nothing, or whose follow is refused,
     follows none. After the frame's moves and strokes, a `CameraMove::Weights` offers `Intent::DumpWeights` for
     whatever is then selected, with the shown epoch's tick as `seen` (FL-021), and nothing when nothing is
     selected. A brush click makes its stroke through the view as it stood at that click, over the shown epoch's
     field grid, and is offered as `Intent::Intervene` with the shown epoch's tick as `seen` (FL-022), counted in
     `FrameTally::strokes` and with the intents or refusals; a drawn disk (`CameraMove::Drawn` or `DrawnRegion`) likewise, as
     `drawn` or `drawn_brush` makes it through the view as it stood at the release. A brush click or drawn disk that makes no
     stroke (the margin, or the material brush with no material) is counted in `FrameTally::unstroked`. While a
     disk is drawn, the frame's preview is `drawing_brush`'s, centred on the press. The material is the one the last
     `Inspected` snapshot gives, while that organism is still selected. A `CameraMove::Track` starts tracking or
     stops it; a pan or a reset stops it. A `CameraMove::Measure` makes its disk through the view as it stood at
     the click or the release (`measure::clicked`, or `measure::drawn` for a drag), places it (`Studio::measured`)
     and offers `Intent::Measure` for it with the shown epoch's tick as `seen`, counted in
     `FrameTally::measures` and with the intents or refusals; one that makes no disk is counted in
     `FrameTally::unmeasured`. With the tool put away the placed disk goes. `Studio::measure_again()` offers the
     placed disk's measurement again (false with none placed, or refused);
  6. if the feed's latest epoch is newer than the one shown, releases the prior lease, leases the newer epoch and
     makes the shown one its prior: the display then moves from the prior to it (`WorldView::show_between`), at the
     fraction the `Pacer` gives, and the selection stays only if the newer epoch has its identity drawn; after a
     style change it shows the pair again, after a camera move it places it, and otherwise, while the display
     moves, it advances it. While tracking, when the newest epoch leased carries the line the host follows
     (its `origin` the organism last clicked), still alive, and naming an organism other than the selected one
     (the selected one died and the line passed to its heir), the host selects that heir (plan §2.2's "Follow
     descendants of a selected organism"; the timeline records a `Select`), offers `Intent::Inspect` for it
     with the shown epoch's tick as `seen`, names the line in the frame (`Frame::handed`) and counts it in
     `FrameTally::handoffs`; untracked, the selection goes with the organism, as before. While tracking (plan
     §14.3's camera-follow target), it then centres the view on where this frame draws the selected organism (`WorldView::selected_position`), at the zoom it has, and places the
     pair again there (`place_between`; the timeline records a `View` and a `Place`), counted in
     `FrameTally::tracked`: a tracked frame lowers its organisms twice. Nothing selected (a click on nothing, or
     an epoch that no longer draws the organism) stops tracking. Once the display rests the prior lease is
     released;
  7. renders one `ThreeDJob` with `render_three_d` straight into the window's drawable, with no pixel readback.
     Offscreen, it renders the job with `MetalRenderer::render_three_d_rgba8`, which runs the same dispatch to
     the route's RGBA8 surface and reads it back (`Studio::last_frame`, tight RGBA8 at the drawable's size; the
     last frame is dropped before the next is read), counted in `FrameTally::rendered`.

  Pipelined (FL-034, `Studio::set_pipelined(true)`, which the binary sets unless `--serial-frames`), step 7
  prepares the job's tables (FrankenManim's `PreparedThreeDFrame`) while FrankenManim's renderer draws the frame
  the call before submitted on a thread of its own (`ThreeDPipeline`). The step then completes that frame:
  `present_three_d` on the main thread, or, offscreen, its readback, which replaces `Studio::last_frame`, so two
  frames are held at most. Then it uploads and submits its own. A frame is therefore shown one call later, and
  takes about the longer of the host's work and the device's rather than both. `Frame::outcome`, `drawn`,
  `prepare` and `device` are the frame the call completed. Its `Draw` record goes where that frame's records
  ended, its frame index and tick its own, so the timeline replays as an unpipelined one does. A closed window's
  frame in flight is dropped. `Studio::drain` completes the frame in flight, and `set_pipelined` is a
  `StateConflict` while one is in flight. A Studio opens unpipelined.

  Offscreen, step 1 drains what `Studio::post_input` posted since the last frame: the first frame drains the
  surface's `Resized` geometry and `FocusGained`, as a key window's first poll does, and a posted `Resized`
  becomes the surface's geometry. Past `INPUT_QUEUE_CAPACITY` undrained events a post is dropped and counted, as
  the native queue drops events. `post_input` on a window, and `post` (AppKit's synthetic input) offscreen, are
  `StateConflict`.

  It returns a `Frame` (state, events, intents, refusals, statuses, refit, restyled, moved, tracked, tracking, the
  line `handed` to an heir in the frame, new epoch, shown
  `Prior`, the `Motion` or `None` at rest, selected organism, hover, armed brush, the armed brush's `preview`
  (`brush::preview` at the pointer through the view as the frame left it, with the supplies a click there would
  use, its `preview_region` outlined in that frame's drawing), while the measuring tool is armed what it shows
  (`measuring`: `measure::preview` through the view as the frame left it, its disk outlined in the measurement
  colour; a brush and the tool are never armed together, so one region is outlined), outcome, and `drawn`: presented
  or rendered offscreen; the outcome is `None` offscreen). `FrameTally::drawn()` is the frames presented or
  rendered. `display_pair()` is the epochs it
  holds and `pacer()` the pacer.
- `Pacer` times the display's motion (§13.5, one-state display latency): `arrive(now)` for an epoch of a running
  stream moves the smoothed interval between arrivals by `ARRIVAL_SMOOTHING = 0.25` of the difference, and a wait
  of `MOTION_MAX = 100 ms` or more restarts it at `MOTION_MAX`; `arrive_alone(now)`, for an epoch that arrives
  while the controls are not running (a step), sets it to `MOTION_MAX`; `fraction(now)` is the time since the last
  arrival over the interval, at most 1, and 1 before an interval is known. So a running world is drawn about one
  arrival interval late, and a step is seen moving within 100 ms. `close()` closes the window and the session and returns the committed world (`StudioClosed`).
- `flife-studio <config> [--width W --height H] [--fixed] [--cpu-workers W] [--controllers C] [--color M]
  [--look glow|raw] [--density] [--no-field] [--field-mapping energy|composition|component-C] [--offscreen SECONDS [--scale N]
  [--offscreen-zooms]] [--run DIR]`, or `flife-studio --resume DIR [those options but --run]`: the
  binary. `--resume` takes the run's own configuration from DIR, so it takes no `<config>`, and it conflicts with
  `--run` and `--export`; a configuration given with it exits 2 (usage) and prints nothing. With `--timeline`
  it records as above; `flife-studio DIR/config.toml --export T --out D` replays such a timeline from its
  checkpoint. With `--offscreen` it opens no window: it runs its loop offscreen for SECONDS wall seconds at N pixels
  a point (2 by default) and closes, and nothing posts input but `--offscreen-zooms`' camera moves: in every
  third frame interval, at a moment drawn uniformly over it (a fixed seed), a 4-point scroll at the content's
  centre, zooming in and out in turn; a move arriving during a frame's work waits for the next frame, as the
  native queue holds it. Frames start on a fixed schedule `1 / frames_per_second` apart: a wait that overshoots
  (macOS adds slack to a sleeping thread's timer) shortens the next, and a frame that runs past its slot starts
  the schedule again from its end. M is `lineage`, `energy`, `generation`, `motion` or
  `topology` (or a registered name such as `founder-lineage-v1`); the default is the configuration's
  `[presentation] color_mapping`. C is
  `cpu`, `torch`, `metal` or `auto` (the default), as for `flife run`: `auto` takes the Metal controllers at W ≤ 16, and
  otherwise `torch` at W ≤ 64 on Apple silicon and W ≤ 4 elsewhere, or, on Apple silicon, for a world of at least
  25,000 organisms. The Studio's default W is one per core up to 16, so on a Mac every world's controllers run on
  Metal by default; on Linux with more than 4 workers every world's controllers run on the reference. Before the
  Phase 5–6 overlap (`99962d9`), with 16 workers Metal measured slower in the Studio under FrankenManim `dfdc7d18`
  (72 against 119 ticks per second, one 12 s run each), with presentation on the same GPU, and level under
  `f401a947` (132 against 120 at 960×540, 152 against 161 at 1,920×1,080, four interleaved 10 s runs each). It
  paces frames to `[presentation] frames_per_second` and prints `frankenlife.studio.v1` NDJSON records:
  - `open`, naming the window, the CPU workers, the controller backend, the style (`mapping`, its `meaning`,
    `look`, `particles`, `field` and `field_mapping`), the `projection` its affinity and composition colours are
    drawn through (plan §13.4's recorded matrix and scaling: `rows`, the 3 × 32 `matrix` of ±1, the `divisor`
    √32 and the `affinity_limit`, display axis `k` of a 32-channel vector being `matrix[k]` dotted with it over
    the divisor times its unit, the limit for an organism's affinity and a block's energy for the field's
    composition), `clock_telemetry`, the configuration's `[presentation] show_clock_telemetry`, the `surface`, `window` or `offscreen`, and with `--run` the `run_dir` and its
    `checkpoints` admission (declared and admitted mode, retained bytes, peak, headroom, fallback), the peak
    charged as the memory admission's `checkpoint`; with `--resume` the same, and `resumed` (`checkpoint` with its
    `sequence` and `tick`, or null; `skipped`; the `tick` it opened at), null otherwise;
  - FL-024, with `--run` or `--resume`: one `checkpoint` per checkpoint published (`tick`, `epoch`, `sequence`, `sha256`,
    `bytes`, `retired`, `mode`, `paused_seconds`), and a `status` `unkept` if one fails;
  - one `status` per status;
  - one `view` per style change, with the same style fields;
  - one `selection` each time the selected organism changes (a click, the organism gone from a newer epoch, or a
    tracked line handed to its heir):
    its identity or null, its position and the shown tick;
  - one `inspected` per inspection answered (FL-021), on a click's selection and about once a second while it
    stays selected and the world runs (`Studio::inspect_selected`): the organism, `seen_tick`, the committed `tick` it was read
    at (null when the world no longer holds it) and a `snapshot`: genome, parent, lineage, generation, birth tick,
    age, position, velocity, energy and its change rate, phase, cooldown, topology, hidden widths, parameter count,
    sensing scale, motion response, affinity, `local` (what the committed field offers it where it stands: its
    exchange footprint's `cells`, each with its `cell` index, `weight`, `energy` and `efficiency`; the footprint's
    `density`, A.1's `request` there, and the `gain` and `toxicity` per unit taken), and the decoded held output
    (attempt rate and probability, child
    fraction, emission gate, emission direction and spend fraction, plus optional `field-ecology-v2` `motor`,
    `budding`, `emt_gate` and `wake_pump` when active) or null; optional active `field-ecology-v2` organism state
    fields (`recurrent_state`, `secretory_readiness`, `effective_affinity`, `last_neighbor_h0`, `polarity`,
    `polarity_strength`, `wedge_curvature`, `cadherin_tag` and `cohesiveness`, each omitted when inactive); `sensed` (its step's start `tick`,
    `scale`, `evaluated`, `raw` as the three planes `R, M_0, …, M_31`, x and y derivatives, the 104 `inputs` and
    the 33 `gradients`) and `activations` (the output's `tick` and each `hidden` layer's values) or null; and
    `transactions`, what its recorded steps add up to as the panel sums them (`flife_studio::recent`): `steps`, the
    first and newest steps' `ticks`, chemistry's net `uptake`, the `maintenance`, `motion` and `emission` paid,
    `births` and what their splits debited (`endowed`), optional non-zero `field-ecology-v2` `byproduct_staged` and
    signed `trophallaxis`, the `net` change, and the newest step's `reproduction`
    (`cooling-down`, `no-attempt`, `unviable`, `born` or `rejected`), or null; and `descendants`: the tick its
    counts run `since`, its `children_born` and `children_living`, its descendants `born` and `living`, the
    `ancestors` its line passes through, nearest first and at most `flife_engine::ANCESTRY_PATH` (8), each with
    its `organism`, `generation`, `birth_tick`, whether it is `alive`, and its descendants `born` and `living`, and
    how many more lie `beyond` them, or null when the world traces no ancestry;
  - one `weights` per weight dump answered (FL-021, plan §14.2's on-demand weight dump, on W): the `organism`,
    `seen_tick`, the committed `tick` it was read at and its `controller` (null, with the tick, when the world no
    longer holds it): `genome`, `topology`, `parameters` and its `layers` as `flife inspect --weights` writes them
    (`flife_cli::InspectedWeights::of`): `inputs`, `outputs`, `weights[out][in]` and `biases[out]`, each `f32` as
    stored. The preset's largest controller writes out as a few hundred kilobytes on one line;
  - FL-022: one `brush` each time the armed brush changes (`energy`, `removal` or null); one `submitted` per
    accepted stroke: its `command`, `brush`, its payload (the `cell` and `amount`, with the material's 32-component
    `direction`; the `center`, `radius` and `disposition`, `recycle`, `dissipate` or `remove`; or the `cell`,
    `count` and each one's `endowment`; the fields a brush has not, null), `seen_tick` and
    `effective_tick`; and one `finished` per command: `outcome` `applied` with its `tick`, `published_tick` and
    `energy`, or `cancelled` or `failed` with a `detail`;
  - plan §14.3: one `measured` per measurement answered, on a disk's placing, about once a second while it stays
    placed and the world runs, and after each `stepped` or `finished` status (`Studio::measure_again`): the
    `seen_tick`, the committed `tick` it was read at, the disk's `center` and `radius`, and what it holds:
    `organisms`, `organism_energy`, `lineages`, `cells`, `field_energy`, and `field_carriers` with exact `nutrient`
    and `trail` energy holdings. `trail` is null when unavailable and numeric zero when enabled but empty; it is
    never inferred from a sampled render image. The original aggregate `field_energy` retains its original
    reduction order. The overlay shows the newest while it is of the disk placed;
  - plan §2.2: one `following` per follow answered, on a click's selection: the `origin` the line is followed
    from, the `seen_tick` and the committed `tick` it was begun at; and one `handed` per frame that hands the
    selection to an heir: the line's `origin`, the `organism` that has it now, the tick it has had it `since`,
    the line's `handoffs` and the `shown_tick` (null with nothing shown), printed before that frame's
    `selection` record;
  - a `frame` summary about once a second, with the frames `presented` and `rendered` offscreen, the camera's
    center and zoom, and the bytes the Metal route has copied so far: to the device (`upload_bytes`, and the
    most in one frame, `peak_upload_bytes`) and back to the host (`readback_bytes`, none for frames presented to
    the window);
  - `--live-seconds N` runs a real native window for a bounded observation, with an optional
    `--live-warmup-seconds W` before it. For example, `flife-studio presets/screenshot-world.toml
    --controllers metal --live-warmup-seconds 30 --live-seconds 600` measures ten minutes while
    the window and its input remain active. The `live-interval` record uses the same half-open
    host-clock interval for successful native presentations and every tick report the owner counted,
    including ticks with no projected render epoch. Both rates include pacing and time spent occluded.
    Closing early gives the actual measured duration. Closing during warmup gives zero duration
    and null rates. The `inter_present` percentiles are gaps between successful presentations.
    `longest_without_present_ms` also covers the leading and trailing gaps. Camera distributions
    cover moves observed and drawn during the window. `camera_changing_polls` counts camera-changing
    input polls. `camera_polls_awaiting_presentation` counts those whose view had not reached a
    successful presentation by the end, including occluded and in-flight changes.
    Population extrema include every input and
    output population. Mean parameter extrema describe nonempty input populations. `contiguous_reports`
    indicates whether the owner delivered an unbroken report sequence. These observations run
    independently of the HUD setting. The record and the opening profile and closing backend
    diagnostics together describe the native run. Device and host measurements remain necessary
    to qualify a profile.
  - FL-024, while `show_clock_telemetry` is set: a `clock` record after each `frame` summary but the first, over
    the wall time since the previous one (`wall_seconds`): the `ticks` the session committed in it and
    `ticks_per_second`; `simulation_rate`, simulated seconds per wall second (the ticks times `Δt`, 1 being real
    time, 0 while paused); the `frames` drawn (presented, or rendered offscreen) and `frames_per_second`; and the
    newest `committed_tick`, the
    `shown_tick` and how far the shown epoch is behind it (`behind_ticks`). The committed tick is the newest epoch
    in the render feed (`Studio::committed`), so a slow world reads slow. It also carries the controller
    `evaluations` the shown epoch's tally gained over the window and `evaluations_per_second`;
  - FL-024, plan §14.1: a `telemetry` record after each `frame` summary (and its `clock`), from the shown epoch:
    `shown_tick`, `live`, `organism_energy`, aggregate `field_energy`, the exact `field_carriers` object (the same
    nutrient/trail and null/zero semantics as `measured`), `parameters`, `genome_logical_bytes`,
    `genome_allocated_bytes`, `headroom_bytes` (the
    budget less the admitted peak), the tally's `counted_from_tick`, `births`, `introductions`, `deaths`,
    `evaluations`, `rejected_births` and `uptake` (null without a tally), the ledger's `injected`, `removed`,
    `dissipated` and `residual`, `faulted`, the `capacity_pauses` reported, and `full_evaluations_per_second`, the
    clock's evaluations per second divided by the mean input population over the counted ticks.
    The clock's `controller_work` gives the start and end tick, measured parameter evaluations and
    their wall rate, both tick-mean input banks, and both equivalent sweep rates. Empty banks
    and windows with zero scientific ticks have null normalized rates.
    The added holdings are recorded from that shown epoch without adding persistent HUD lines;
  - the statuses reported while the Studio closes (a run's end, with `--run` the closing checkpoint, the close),
    then `end`, with the committed tick, the world digest, the newest checkpoint's tick (`checkpoint_tick`, with
    `--run`), the strokes offered and the brush clicks that made none
    (`unstroked`), the controller evaluations the backend
    returned and deferred, and its failure if it failed, and the same copy totals; `frame_times` (FL-024's G6
    evidence: `FrameTimes`' median, 95th and 99th percentiles and longest, in milliseconds, of each frame's work
    from draining input to the overlay set, without the wait for the next frame); `frame_prepare` and
    `frame_device` (FL-034), the same percentiles over each rendered frame of two parts of its work, as
    FrankenManim's Metal report gives them: the host's time deriving the route's tables from the view's job
    (`MetalReport::prepare`), and the device's own time for the 3D raster kernel and the bloom, from the GPU's
    start of each command buffer to its end (`MetalReport::device_seconds`), each absent before a frame is
    rendered; and with `--offscreen-zooms` the `camera_moves` posted, those whose frame did not move the view
    (`camera_moves_unmoved`), and `camera_latency`, each move's time from its arrival to the end of the frame
    that drew it, as the same percentiles; and in a window or offscreen, `camera_latency_bound`, each drawn
    move's `MoveLatencyBound` (from the poll before the one that drained it to the end of the frame that drew
    it), as the same percentiles, absent before a move is drawn. Both the live `frame` and closing `end`
    records include that bound and `camera_response`: cumulative host time from draining input that changed
    the camera to the renderer returning a successful presentation or offscreen readback. Clock telemetry
    shows the response p95 and sample count in the HUD. Pipelined measurements follow the submitted frame;
    an occluded camera change is counted on its next successful draw. OS queueing before the drain and
    monitor scan-out are outside the response measurement.
- `FrameTimes` counts frame times in 0.1 ms buckets (`FRAME_TIME_BUCKET`) up to one second
  (`FRAME_TIME_RANGE`), longer frames above it, and keeps the longest exactly: fixed memory for a run of any
  length. `percentile(p)` is the upper edge of the bucket holding the `⌈p · frames⌉`-th shortest frame (at most
  the longest), and the longest when that frame took the range or more.
- `MoveLatencyBound` bounds a camera move's latency from above where input carries no event time, as in a window
  (frankentorch's typed `InputEvent` has none). `poll_input` pumps every pending AppKit event and drains the
  whole typed queue, so an event a frame drains reached the Studio after the previous frame's poll began. A move
  took at most from that poll to the end of the frame that drew it. A frame that moved but was not drawn hands
  its bound to the next drawn frame, several moves drawn by one frame give one bound (the earliest's), and a move
  in the first frame, which no earlier poll bounds, gives none. It leaves out the window server's delivery before
  the Studio's queue and the display's present and scan-out after the frame's work.

  Errors are `frankenlife.error.v1` on standard error. The exit code is 0 after a clean close, 2 when the
  configuration or window fails, and 1 after a later failure.

**Invariants.**
- *Main-thread presentation (§13.6).* Window creation, event polling, presentation and close happen on the process
  main thread. Nothing on it waits for a tick, a command or the session's lanes: intents use `try_send`, statuses
  use `try_iter`, and epochs come from the lock-free feed.
- *Observation neutrality.* The main thread reads the world only through render epochs. It holds at most
  `DISPLAY_PAIR` = 2 leases: the shown epoch, and while the display moves, its prior; at rest, one. Input reaches the
  world only as session intents: camera moves, selection and the display's motion never do, and a brush click
  reaches it only as a command the session admits and applies at a committed boundary (FL-022).
- *Committed states only (§13.5).* The display is drawn only between two committed epochs of one world, by
  identity: a birth appears with the first epoch that has it, a death fades and is never picked, an ambiguous gap
  snaps, and a prior that is not an earlier state of the same world is not drawn between.
- *Selection by identity (§13.6).* A click picks the displayed epoch's stable identity; each newer epoch shown
  revalidates it by identity and drops it when absent, never reinterpreting a stale hit as its slot's new
  occupant.
- *Bounded everything.* The presenter queue holds 1024 events, the intent lane 16, the viewer two leases (below the
  reference preset's three render slots, so the publisher always has one), the cloud its ceiling, and the main
  thread's event buffer is reserved once at 1024 events. An intent refused because the lane
  is full is counted, and a refused resume leaves the controls paused.
- *Capture safety.* Losing focus with buttons held delivers `PointerCaptureLost` before `FocusLost`, and the controls
  clear the held buttons. Either event alone drops a held press: no click, no rest of a drag, no drawn disk.
- *Same science.* A live session's committed world equals the same configuration stepped directly to the same tick,
  with the same interventions at the same ticks.
- *No unsafe.* The crate is `forbid(unsafe_code)`. All AppKit and Core Graphics FFI is in frankentorch's reviewed
  presenter.

**Refusal cases.**
- `Studio::open` for a window off the main thread, without Metal or without a window server, or offscreen without
  a Metal device: `MissingCapability`. A background that is not `#rrggbb`, or an offscreen drawable past
  `u32::MAX` pixels a side: `NumericalInvalid`. The founding and session errors of `World::found` and
  `flife_runtime::open`.
- A window that cannot be polled, rendered, presented or closed, or an offscreen frame that cannot be rendered or
  read back: `StateConflict`, carrying the presenter's or the renderer's error.
- The binary refuses (exit 2, before anything opens) an `--offscreen` that is not a positive, finite number of
  seconds, a `--scale` of 0, and `--scale` or `--offscreen-zooms` without `--offscreen`.
- `SessionThread::send` on a full lane: `BudgetExhausted`. On a gone thread: `QueueClosed`.
- The session's own refusals arrive as `Status::Refused` with their error class, a rejected stroke's included.
  The Studio does not check a stroke itself: the engine's validation refuses a cell off the grid or a disk wider
  than half the world (`numerical-invalid`).

**Determinism.** The session's science is the owner's (FL-014): deterministic for its configuration and the ticks it
commits, whatever the frame rate, focus or window size. Frame timing, coalescing and pointer positions are
presentation state, not scientific state.

**Independent tests.**
- `tests/controls.rs` (22 tests):
  - Space toggling and ignoring repeat; stepping only while paused, with repeat stepping; Esc and ⌘W closing once.
  - Buttons through presses, motion and capture loss.
  - Focus, geometry rounding, hover through a non-integral logical size, and the tally.
  - The style keys (FL-019): 1 to 7 choose the seven mappings in order, R cycles the look (glow, raw, sphere),
    D and F switch particles and field, C the field's mapping (energy, composition, then the chosen component,
    its code pinned to `kVK_ANSI_C`), and auto-repeat or ⌘ with a digit chooses nothing.
  - The bracket keys (FL-019, codes pinned to `kVK_ANSI_LeftBracket` and `kVK_ANSI_RightBracket`): `]` first shows
    component 0, then steps to 1 and 2, `[` back through 0 to 31; C cycles energy, composition and component 31;
    from energy `[` shows 31 again without stepping; repeat and ⌘ step nothing; only the field's mapping changed;
    a Studio opened showing component 9 cycles back to it with C, and `]` steps to 10.
  - Following the session: a late end of run 1 does not stop run 2, and run 2 stopping on its own does.
  - A resume refused at the lane or by the session leaves the controls paused.
  - FL-020: a drag pans by the pointer's whole motion (worked deltas) and selects nothing; a click within the slop
    selects at the press, while secondary presses, lost presses and buttonless motion make no move, and a drag
    lost to capture loss pans no further; scrolls zoom by `exp(rate · dy)` in both units, limited, with no move for
    a zero or non-finite delta; 0 resets once (not on repeat or with ⌘) and is no style key; 256 moves wait in
    order until taken.
  - FL-022: E, X, M and I arm, switch and disarm the brushes (their codes pinned to `kVK_ANSI_E`, `kVK_ANSI_X`,
    `kVK_ANSI_M` and `kVK_ANSI_I`), not on repeat or with ⌘, with no move, intent or style change; an armed click
    brushes at the press with the brush armed at the release, a drag with the introduction brush armed still pans, and
    once disarmed a click selects. With energy, material or removal armed a drag draws its disk: no pan, `drawing()` the
    press once beyond the slop (none within it), and one `Drawn` or `DrawnRegion` of the press and the release; disarming or
    switching the brush while held, or capture loss, applies nothing; a pan the brush is armed during keeps
    panning; a click with it armed is still a `Brush` move.
  - FL-022's amount, count and disposition: `-` and `=` (pinned to `kVK_ANSI_Minus` and `kVK_ANSI_Equal`) halve
    and double the armed brush's own amount or count: the energy brush to 128 and back, 1 and 4,096 at the ends
    of its range, the material brush's apart from it, the introduction's count 16, then 64 and 1 at its ends; the
    removal has none. `/` (`kVK_ANSI_Slash`) with the removal armed goes recycle, dissipate, remove and round
    again; with another brush armed it does nothing. None of them does anything with no brush armed, on repeat or
    with ⌘, and none is an intent or a style key; the settings are kept while disarmed. A click's `Brush` move
    carries the settings in force at its click (a key after it, in the same poll, changes nothing), and a drawn
    disk's `Drawn` the disposition at its release, not at its press.
  - FL-021: W makes one `CameraMove::Weights` and no intent, not on repeat; ⌘W closes and makes no move; it is no
    style key.
  - Plan §14.3: each press of T makes one `CameraMove::Track` and no intent (its code pinned to `kVK_ANSI_T`), not
    on repeat or with ⌘; it is no style key.
  - Plan §14.3's measurement region: G (its code pinned to `kVK_ANSI_G`) arms the measuring tool and G again puts
    it away, not on repeat or with ⌘, with no move, intent or style change; with each of the four brushes armed G
    puts it away, and its key puts the tool away. With the tool armed a click is `Measure { center: press, edge:
    None }` and a drag, no pan, `drawing()` the press once beyond the slop (none within it), then `Measure` of the
    press and the release; putting it away while held, the removal brush armed during a measuring drag, the tool
    armed during a removal's drag, and capture loss each take nothing; a pan the tool is armed during keeps
    panning; put away, a click selects.
- `tests/pacing.rs` (5 tests, FL-020): at rest before an interval is known; the display moves over the interval
  between arrivals (worked fractions, capped at 1, a frame before the arrival at 0) and later intervals smooth by a
  quarter; a five-second wait counts as `MOTION_MAX`, as does a wait of exactly `MOTION_MAX`, after a fast stream
  too; a step alone moves over `MOTION_MAX` whatever came before and smooths down once epochs flow; arrivals with
  no time between leave the display at rest.
- `tests/live.rs` (harness-free, 31 checks when last run, before FL-022 added three; `--features synthetic-input`):
  the real 4,096-organism reference preset in a real 640 × 400 window. Every input is a real NSEvent or Core Graphics event posted to the application queue
  and delivered through the presenter's typed bridge:
  - the first poll's real `Resized` (640 × 400 points), and a real `FocusGained` (made key by a real key-window
    change if another application holds the keyboard);
  - FL-020: frames drawn at the screen's density (1280 × 800 pixels on a 2× display), the window kept at 640 × 400
    points, the view at the backing scale in pixels per point, and logical points mapped to the drawable at that
    ratio. Every later position is a drawable one, posted at its logical point;
  - the founding epoch on screen as 4,096 dots in one cloud, reserved for the 16,384 ceiling, in four scene
    objects (the field, the cloud, the density layer and the selection ring);
  - Space runs, and live epochs reach the screen;
  - Space pauses at a reported boundary, where the display comes to rest holding only that epoch's lease, and no
    epoch arrives while paused;
  - → and `.` each step one tick; FL-020: steps are shown one committed state late. Each arrival frame draws every
    organism at its previous committed position, and every moving frame draws exactly what `interpolate` places
    between the two epochs the Studio holds, at the frame's own fraction (part-way frames required). The `.` is
    pressed as soon as the → step is on screen, so it arrives while the display still moves, and is paced over
    `MOTION_MAX` all the same (a running-stream pacing would give less); the display rests on the `.` step with the
    prior lease released;
  - while paused: 2 recolours the shown dots by energy; R drops the halos; D draws density on the Metal route, its
    bins counting every organism; 1, R, D and F restore the lineage colours bit for bit, and no restyle steps the
    world or changes the shown tick;
  - a real resize to 800 × 450 points refits the viewport at the screen's density (1600 × 900 pixels and 7.03125 px
    per world unit on a 2× display) without new draw storage, and the next frame is presented at the new drawable
    size with the window at 800 × 450 points;
  - real pointer motion hovers the right world point within a pixel, and a real scroll arrives;
  - focus loss with a button held loses the capture and clears the drag, and focus regain arrives;
  - FL-020, all real events: a scroll up zooms (e^0.5 for 50 precise points) about the pointer, which stays over
    its world point within 1e-9, and the paused epoch is placed again, every dot at its scene point in the new
    view; a primary drag of (40, 25) points keeps the grabbed world point under the pointer and selects nothing; a
    click selects the organism drawn under it, by identity (the oracle is `pick` over the shown rows), with the
    ring as the last draw; a step keeps the selection exactly when the new epoch has the organism; a click on an
    empty spot deselects; 0 restores the fitted viewport bit for bit;
  - no intent refused and no input dropped;
  - FL-022 (added with the brushes, compiled but not run here, so not yet evidence): E arms the energy brush; a
    real click is `Submitted` as command 1 with the stroke `brush::stroke` makes for that point through the fitted
    view, for the boundary of the paused tick, and selects nothing; a step reports it `Applied` there, published at
    the next tick; E disarms;
  - Esc closes at the last stepped tick (four steps after the pause);
  - the committed world's digest equals the directly stepped world's, given the stroke at its tick, which moves
    the same energy bit for bit.
  - Off macOS it reports itself skipped.
- In `flife-runtime`, `tests/session.rs` checks `SessionHandle::start` across six Lab seeds: the start comes back at
  once, and the end comes back for a pause, a reached tick and a close.
- `tests/inspect.rs` (3 tests, FL-021, no window): a `SessionThread` over a 32 x 32 preset world, driven through
  its intent lane on the native runtime:
  - paused after four steps: eight organisms and an unknown identity inspected, each answer in order, `seen`
    unchanged (3), the snapshots the direct world's at tick 4, none for the unknown one; the closed world the
    direct one;
  - while running: 48 inspections, then a pause; every snapshot the direct world's at its own tick, every
    organism answered with none dead at the close, and the closed world the direct one. Which ticks the answers
    land on depends on thread timing; the Lab test in `flife-runtime` is the one that requires answers mid-run;
  - paused after four steps: six organisms' and an unknown identity's weight dumps, each answer in order, `seen`
    unchanged (3), each the direct world's dump at tick 4, none for the unknown one; the closed world the direct
    one.
- `tests/brush.rs` (12 tests, FL-022, no window):
  - Trail-brush regressions cover signed affinity-tail normalization, Carrier-0 exclusion, periodic click/drag
    geometry, independent amount settings, exact canonical payloads, and applying the stroke to a real V2 world.
  - Field-depletion regressions cover independent quarter-step settings, periodic click/drag geometry and
    removal outlines without a selected organism, real V1 nutrient and V2 trail session applications matching
    hand-specified direct-world commands, exact returned energy, and refusal of trail depletion on V1.
  - the preview at every point of the lattice, for every brush with and without a material, at fit, zoomed 2.75
    and across the seams, is `Preview::Stroke` of exactly `stroke`'s stroke there, a cell's region holding the
    world point, outlined (`preview_region`) as that cell, or the removal's disc, adding energy except for a
    removal; the material brush over the world without a material is `NoMaterial`, and the margin, a missing
    pointer and a missing content area are `OffWorld`, neither outlined;
  - an energy click names the cell whose square holds the world point under it (the oracle is the cell's bounds,
    on a 64 x 16 grid of non-square cells over a lattice of clicks), at fit, zoomed 2.75 and centred on the seams
    at zoom 2; both ends of both axes are reached, either side of the seams gives the last cells and the first,
    and the margin, an empty content area and an empty grid make none;
  - a removal click is centred on the world point under it with the world distance to the point 12 points to its
    right as its radius (within 1e-12) at zooms 1, 4 and 13.5, a quarter at zoom 4 of zoom 1's, held to 16 in a
    16-point window over 32 world units, and none in the margin;
  - a drawn removal is centred on the world point under the press with the world distance to the point the drag's
    length to its right as its radius (within 1e-12), for drags of 30, 57.5 and 5 points in three directions at
    zooms 1, 4 and 13.5, and a 12-point drag is a click's disk exactly, both recycled; its `drawing` preview with
    each disposition is `Drawn` of it sent there, outlined as its disc, removing energy; a 12-point drag in a
    16-point window over 32 world units, released off
    the window, is held to 16; a press in the margin, a drag of no length and a NaN or infinite one draw nothing,
    and the margin, a missing content area or pointer preview `Drawn { stroke: None }`, outlined as nothing;
  - the material and introduction brushes name the energy brush's cell under every click of a lattice at zoom 1.7;
    the material brush carries the supplied composition and makes nothing without one, and the introduction brush 8
    organisms at the supplied endowment;
  - FL-022's settings: the energy and material brushes' amounts are exactly 64 × 2^k for k from −6 to 6 (1 to
    4,096), the introduction's counts 1, 2, 4, 8, 16, 32 and 64, the removal has no amount, and the dispositions
    go recycle, dissipate, remove and round again; doubling one brush moves no other. Under every seventh click of
    the lattice (thousands of cells, both seams), each of those settings makes the default stroke's cell, material
    and endowment at its own amount or count, and each disposition the default click's disk sent there, its payload
    `RemoveOrganisms` with that disposition;
  - 24 founders' materials are within the unit ball as the engine checks it, unit to within 1e-14, parallel to
    their affinities (so the unit composition with the largest `a·z`); a zero or nonfinite affinity has none;
  - the payloads are exactly `InjectEnergy`, `RemoveOrganisms` with the stroke's disposition (`Recycle` by
    default; `disposed` sends a removal to each and leaves an energy stroke), `InjectMaterial` and
    `IntroduceOrganisms`;
  - a `SessionThread` over a 32 x 32 preset world paused at tick 2: an energy stroke (seen at 1) and a removal
    about a living organism are `Submitted` as commands 1 and 2 for the boundary of tick 2 and wait there through
    ten polls; the next step reports both `Applied` at tick 2, published at 3, with the energy a direct world
    stepped with both interventions at tick 2 reports, bit for bit; the organism is gone, and the closed world is
    the direct one;
  - while running: 16 strokes (energy of 16 to 512, removals sent to each disposition), then a pause; every stroke
    applied at the tick it was submitted for and published
    at the next, over more than one boundary; a direct world stepped with each tick's strokes in command order
    reports every energy bit for bit and ends on the closed world's digest. Which ticks they land on depends on
    thread timing;
  - a cell off the grid and a disk wider than half the world (taken out of the world) are refused as
    `numerical-invalid` and take no
    identity; a stroke still pending at close never applies, and the close returns with the founding world;
  - paused at tick 3: a material stroke of a living organism's affinity direction and an introduction apply at the
    next step, each moving what the direct world stepped with both reports, bit for bit (the introduction 8 organisms
    at 2 energy each, 16), and the closed world is the direct one.
- `tests/measure.rs` (3 tests, plan §14.3, no window):
  - at zooms 1, 4 and 13.5, a click's disk is exactly the removal brush's click stroke there (`brush::clicked`
    too), and a drag's at two edges exactly `brush::drawn`'s; only a removal is a disk; its outline is the disc
    in the measurement colour; the margin, a drag pressed there and a drag of no length make none;
  - the preview: while a drag is held, the release's disk (none without a content area or a pointer) whether or
    not one is placed; otherwise the placed disk, even off the world; with none placed, the click's disk at the
    pointer, none off the world;
  - a `SessionThread` on the preset paused at tick 3 answers three measurements seen at 2 (a 3-unit disk on an
    organism, one at the corner across the seams, one of 0.001) at tick 3, each bit for bit what the world stepped
    directly measures there, with the organism counted and field energy in it; refuses a centre off the world on
    each axis, a radius wider than half the world, NaN and 0 as `numerical-invalid`; after a step answers at tick
    4 as the direct world does; and closes on the direct world's digest.
- `tests/follow.rs` (2 tests, plan §2.2, no window), a `SessionThread` driven through its intent lane as the host
  drives it after a selection. In the reference world's first 400 ticks no founder dies with a child alive, so the
  death is a removal brush's:
  - the preset's traced world, stepped directly to the first tick at which an organism with a child alive stands
    alone within 0.01 (in one run organism 504 at tick 172), and a session stepped there. Its newest epoch
    carries no line; a follow of an identity the world does not hold is refused as `state-conflict`, and the
    organism's is answered `Following` with the line begun there (itself, since that tick, no hand-offs, alive).
    A removal of that disk, submitted effective at the tick, and the step: the direct world, following the same
    organism and stepping with the same intervention, removes exactly it, and its line passes to the organism's
    eldest child alive at the step's tick with one hand-off. The session's newest epoch is of that tick and
    carries exactly that line; the session closes on the direct world's digest with the same line;
  - a world that does not trace its ancestry: a follow of a founder is refused as `state-conflict` ("does not
    trace its ancestry"), and after a step the newest epoch carries no line.
- `tests/clock.rs` (8 tests, FL-024, no window), the `ClockMeter` the binary reads:
  - evaluations (plan §14.1): from 1,000 to 5,096 over 2 s read 4,096 and 2,048 a second; a window with no count at
    either end reads none; a still count reads 0;
  - the first read opens a window and gives nothing; 128 ticks in one second at `Δt = 1/128` read 128 ticks/s,
    rate 1 and the frames' 60 fps, 8 ticks behind;
  - each window starts where the last ended (64 ticks/s and rate 0.5, then 1,024 and 8); the ratio uses the world's
    own timestep (40 ticks of 3/40 s in 2 s are 1.5); a paused world reads 0 ticks and rate 0 with its frames
    still counted; a window of no wall time, or a read before it opened, gives nothing and keeps its start;
  - against a running `SessionThread`'s render feed: over 300 ms the ticks read are exactly what the feed's newest
    epoch advanced, at that over the window's wall seconds and `Δt` times it, and the evaluations what its tally
    advanced (at least one a tick, as the preset evaluates every organism every tick); once paused a window reads
    0 ticks and 0 evaluations.
- `tests/overlay.rs` (10 tests, FL-024, FL-022, FL-021, FL-019 and plan §14.3, no window):
  - Trail previews identify Carrier 1, total external energy, world radius and the captured signed template;
    unavailable capability and missing direction have explicit messages. The bounded-font test includes every
    trail energy setting and its two composition rows. These are added regression targets, not a claim that
    native-window or GPU qualification was performed in this change.
  - Depletion previews state the carrier and removed percentage; all four fractions of both brushes join the
    existing longest-overlay budget check. `tests/controls.rs` covers captured fractions, unchanged ordinary
    shortcuts, capability refusals and gesture cancellation. The timeline's exact-bit format is covered by
    `tests/timeline.rs::field_depletion_timeline_preserves_exact_fraction_geometry_and_carrier`.
  - each preview's line exactly: the energy, material and introduction brushes' cell and bounds, the removal's
    radius and recycled share, three significant digits of a fine grid's cell (`250.000 to 250.250`) and of a deep
    zoom's radius (`0.000123`), `1.23e5` from 100,000, 100% and 0% recycled, a removal dissipated and one taken
    out of the world (FL-022), off the world and no material; a drawn disk's release about the press, recycled and
    taken out, and one pressed off the world; in `overlay_text`, after the brush and the selection; the longest
    overlay's layout also takes the widest drawn disk's line at each disposition;
  - the measuring tool's lines exactly: a click's and a release's disk, each off the world, the placed disk
    `measuring` until its measurement is in, and then what it holds; a measurement of another centre or radius
    is not shown, nor one while a disk is drawn; three significant figures of a fine radius, `1.23e5` from
    100,000; in `overlay_text`, `measuring` before the selection and the lines after; put away, nothing. The
    longest overlay's layout also takes the measuring tool's widest click and its widest placed disk measured,
    26 lines, with unavailable, enabled-empty and populated trail carriers. It asserts the same vertex and
    triangle caps and quarter of headroom; no display cap is raised for the carrier readout;
  - plan §14.1's telemetry exactly, for chosen metrics: `4,608 live · 9,124,000 parameters`, `controllers every
    tick · 128.0 full evaluations/s`, `genomes 38.2 MiB of 1.00 GiB · 412 MiB headroom`, `18,586 births · 18,255
    deaths · no capacity pause · no fault`, `injected 1234.5 · uptake 456.7 · dissipated 789.1 · residual
    1.2e-12`, `field-ecology-v1 · seed 42 · no checkpoint`, between the clocks and the key in `overlay_text`; a
    cadence of 4 ticks, no rate without a counted work interval; bytes from `512 B` to `16.0 EiB`
    and no headroom below `0 B`; introductions and removal shown only when present, a negative residual; a tally
    from tick 512 says so on both its lines, and none says `births and deaths not counted` and leaves uptake out;
    one and 2,345 capacity pauses, a fault, scientific notation from 100,000 and a zero residual; a checkpoint's
    tick;
  - `overlay_text` exactly: `opening` before the session reports; `running · tick 1,024`, then `128 ticks/s ·
    1.00× real time · 60 fps`, then the key; one decimal below 100 ticks/s; the brush and the organism on one line,
    grouped in thousands; `999,999,999,999`, then `1.00e12` and `1.84e19` from a trillion, and a clock of
    `1.23e8 ticks/s · 2.50e5× real time`;
  - `legends` of the preset gives each of the seven mappings once, in `ColorMapping::ALL`'s order; each key's text
    starts with its mapping's name and has one swatch for each `■`, and at 2x it is set whole, every glyph drawn
    and every `■` coloured by its swatch in order; the topology key names the preset's five members (`8`, `32`,
    `64, 32`, `96, 64`, `128, 96`);
  - the field's key (plan §13.4's "Local field"): the energy field has none; the composition's is exactly `field
    composition ■ none ■■■■■■ as affinity, darker is less energy`, its swatches the affinity key's colours; in
    `overlay_text` it is the line after the colour key's, before the brush, and at 2x it is set whole with its
    swatches coloured after the colour key's; `field_key` (the binary's choice) gives it for a drawn, composed
    field in either look and either particles, and nothing while the field is hidden or under raw density; a
    chosen component's key likewise, for channels 0, 17 and 31;
  - a component's key (FL-019) is exactly `field channel 7 / energy ■ -1 ■ ■ 0 ■ ■ +1, darker is less energy`,
    its swatches `COMPONENT_PALETTE`, one per `■`; channel 31's names it;
  - the inspector panel exactly, from a real snapshot of the preset three ticks in, its organism watched from the
    start, with every printed value set: its thirteen lines under the selection's, `not in the committed world` for
    a gone organism, nothing without a selection; headings of 0°, 90°, 180° and 270° counter-clockwise on screen
    from east (a heading a hair below east reads 0°, not 360°, and one of -0 reads 0°), `still` at rest;
    scientific notation from 100,000 with a sign on every rate; what the field offers it where it stands (`here:
    η -0.120 to +0.450 · gain 0.225 · toxicity 0.012 a unit · asks 0.0123 a tick`, and `η +0.450` alone when the
    footprint's cells agree); `no controller output held`; what it sensed
    (`sensed at tick 5,119 · scale 1.50 · field 0.412`, `gradient 0.031 toward 45° · affinity·Z +0.112`, the
    composition inputs set along its own affinity so the dot product is known) and its activations
    (`activations at tick 5,120 · max |a| 0.98, 0.97 · mean |a| 0.40, 0.53`), then its transactions over the
    snapshot's three recorded steps (`last 3 steps: uptake +0.570 · maintenance -0.012 · motion -0.003`, `emission
    -0.120 · 1 birth -1.050 · net +1.214 · cooling to tick 5,200`: each stage's sum, signed by whether it adds or
    removes energy); a gradient toward 180° with a negative alignment, `no gradient`; one step (`last step`, `no
    births`), two births, and each other reproduction outcome (`bore organism 4,321`, `attempt unviable`, `3
    candidates rejected`, `no reproduction stage`); `sensed from its next tick`, `activations at its next
    evaluation` and `transactions from its next tick` before anything is recorded; and its descendants (`children
    3 born, 2 alive · descendants 41 born, 17 alive`, then `ancestors 455 (gen 41, 204 alive) ← 301 (gen 38,
    dead, 1,022 alive) ← 5 more`: the panel's two nearest, each with how many of its descendants live, and the
    path's other two with the three beyond it), counted `since tick 1,024` with two ancestors and nothing more,
    one ancestor, `ancestors: none alive or where lines meet`, and `descendants not traced`;
  - the longest overlay (every key with every brush, every count one short of a trillion, the panel with every
    value one short of scientific notation and the catalog's largest controller, and the telemetry at its widest:
    four-digit byte counts, energies one short of scientific notation, the widest residual, a tally from a later
    tick, a fault, the largest seed and cadence, and each brush's widest preview: its own amount and count, the
    largest cell indices, bounds and a founder's endowment one short of scientific notation at nine places, and
    the finest radius, the composition's field key, what the field offers the organism where it stands with its
    efficiencies at the width of their bounds and its toxicity and request one short of scientific notation, what
    it sensed and its activations, each decimal one short of scientific notation and negative, a three-digit
    direction and two layers at the largest magnitude, and 128 steps' transactions, each sum one short of
    scientific notation and negative, 127 births and the newest cooling down to the largest tick written in full,
    and its descendants: every count one short of a trillion, counted since the largest tick written in full,
    two dead ancestors at the largest generation, and one short of a trillion more past them), 25 lines laid out
    with its keys' swatches, at 2x: every glyph is drawn, none refused or left out, within four fifths of the
    overlay's budget; at 3x, all of it is still drawn. Each brush's preview is laid out at every amount, count
    and disposition its keys set (FL-022: 13 amounts of each energy brush, 7 counts, 3 dispositions clicked and 3
    drawn), with the measuring tool's two, 41 tools under each of the six keys, 246 layouts: the most triangles
    are the motion key's with the introduction brush at its default count, 52,402, and the most vertices the same
    at 64 organisms, 54,113.
  - Planted bugs in the transactions' panel and record (FL-021), each caught: the uptake summing the gain alone,
    births charging only the child's endowment, the net change the newest step's, the first step's reproduction
    shown, maintenance shown as a gain, the record's uptake including maintenance, and its ticks one late.
  - Planted bugs in the local chemistry's line and record (FL-021), each caught: the efficiencies written high to
    low, a range for agreeing cells, the request at three places, the gain shown as the toxicity, the line after
    the controller's, the record's gain the toxicity, a cell's weight recorded as its efficiency, the record's
    request the density, and one cell recorded.
  - Planted bugs in the descendants (FL-021), each caught: the host tracing no ancestry (`tests/offscreen.rs`); a
    dead ancestor not written dead, the panel's count of more leaving out those beyond the path, and three
    ancestors named (`tests/overlay.rs`); and the record dropping `beyond` or naming the path farthest first
    (`src/main.rs`). With the engine's, 23 of 23.
  - Planted bugs in the weight dump (FL-021), each caught: W making no move (`tests/controls.rs`,
    `tests/offscreen.rs`), the host never offering the dump (`tests/offscreen.rs`), the session thread answering
    no controller or dropping the shown tick (`tests/inspect.rs`), the record's tick the shown one and its layers
    reversed (`src/main.rs`), and the CLI's layout naming fan-in as fan-out (`flife-cli`'s `tests/inspect.rs` and
    `src/main.rs`). With the runtime's, 10 of 10.
  - Planted bugs in camera tracking (plan §14.3), each caught: T making no move (`tests/controls.rs`); T never
    stopping it, a pan, a reset or losing the selection not stopping it, tracking at zoom 1, the frame never
    reporting a tracked move, and centring on where the previous frame drew the organism (`tests/offscreen.rs`);
    and the pair not placed again once centred, the tracked move or its placing not recorded, and no tracked
    frame counted (`tests/timeline.rs`, whose replay then draws other pixels or counts). 12 of 12.
- `tests/admission.rs` builds its views as `Studio::open` does, with the overlay. The overlay adds exactly its view
  terms to the observers: 139.4 MiB at 3840 x 2160, which leaves the backend 112.8 MiB of the 2 GiB budget (94.0
  with the preset's bloom). Most of it is the frame preparation each of the HUD's triangles is charged, twice: the
  overlay was 32.5 MiB (backend 222.1 MiB) at caps of 15,360, 71.5 MiB (183.1) at 33,792 with the persistent
  telemetry, 82.6 MiB (172.1) at 39,936 vertices and 38,912 triangles with the brush preview, 86.9 MiB (166.8) at
  41,984 and 40,960 with the field's key, 99.9 MiB (153.8) at 48,128 and 47,104 with the inspector's sensed and
  activation lines, 111.0 MiB (142.7) at 54,272 and 52,224 with its two transaction lines, 117.5 MiB (136.2) at
  57,344 and 55,296 with the line for what the field offers the organism where it stands, and is 139.4 MiB at
  68,608 and 65,536 with its two lines of descendants and ancestors (FL-021). Each line the HUD can show costs
  the backend about 11 MiB. The field's compositions (12 bytes a texel in the feed's slots and the
  view's copy, FL-019) add 0.8 MiB to the rest of the observers, and its components (32 bytes a texel in each of
  the feed's three slots, FL-019's chosen components) 1.5 MiB more (backend 114.3 MiB before them, 95.5 with
  bloom).
- `tests/frame_times.rs` (8 tests, FL-024): `FrameTimes` against a sorted list of the same times: none before a
  frame; 1 to 100 ms give the 50.1, 95.1 and 99.1 ms bucket edges, the longest at 1, the next rank between
  ranks, and none outside (0, 1]; frames at and past the range are counted and the longest stands for them, a
  frame a nanosecond under it in the last bucket; on 20,000 seeded times (5 to 30 ms, a few long, some past the
  range) every percentile from 0.001 to 1 is within one bucket above its order statistic, or the longest.
  `MoveLatencyBound` on hand-worked frames (a drawn move, a first-frame move, undrawn moves handed on), and over
  5,000 seeded frames of varying work and idle, with moves arriving at known moments and some frames undrawn:
  a bound exactly when a move is drawn, never below its true latency from the arrival alone, and reached within
  1 ms. Planted bugs 2 of 2 caught.
- `tests/offscreen.rs` (11 tests, FL-024, FL-022, plan §14.3 and §2.2, Metal compute, no window), `Studio::open` offscreen on
  the preset at
  320 x 200 points and 2 pixels a point:
  - the first frame drains the geometry and the focus, refits to 640 x 400 and is rendered, not presented, with
    the readback counted; the frame read back is byte for byte what a second `MetalRenderer` renders from the
    view's job, and not blank;
  - posted input as a window's: key 2 restyles to the energy mapping; a scroll zooms by exactly `scroll_zoom`'s
    factor about the pointer, its world point held within 1e-9; a click on the shown organism nearest the
    centre selects it (`flife_manim::pick`'s choice) and its inspection answers; a posted `Resized` becomes the
    surface's geometry and refits the view to 800 x 500, its frame that size; Space runs the world on to a shown
    tick of 8, lowering newer epochs (latest-value publication: under load a late frame lowers only the newest,
    so not one a tick); every frame was rendered;
  - FL-019's key on the Metal route: the generation and affinity keys' swatch interiors (2 px inside each square,
    over 1,100 pixels a key) are their sRGB colours exactly with the bloom off; with the preset's bloom (0.15)
    they were within 8 and 16 levels (printed);
  - a running world with a camera move arriving at a random moment of every third frame interval of a 60 Hz
    loop: every move reaches the next frame; frame work and arrival-to-drawn latency are printed, not asserted;
  - the queue keeps at most `INPUT_QUEUE_CAPACITY` events between frames and counts the rest as dropped;
  - FL-022's host brush path: a click selects the organism nearest the centre and its inspection answers; E and M
    arm the energy and material brushes (the frame names the armed one), `=` twice doubles the energy brush's
    amount to 256 and `-` twice halves the material's to 16, and a click with each is the stroke `stroke` makes at
    that point through the frame's view with those settings, the material one of the selected organism's affinity
    direction; both are submitted as commands 1 and 2 for tick 0, seen at tick 0; a step applies both at tick 0,
    published at 1, each moving the energy, bit for bit, that a world stepped directly with the same two strokes
    reports; and the Studio closes on that world's digest, with two strokes and none unstroked. Before each click,
    with the pointer there, the frame's preview is that stroke, the material one's composition included;
  - FL-022's preview through the host: none before a brush is armed; off the world when armed before the pointer
    has moved; with the energy, removal and introduction brushes armed by key and the pointer moved over the
    world, the frame's preview is exactly the stroke `stroke` makes there through the view, a cell's region
    holding the world point under the pointer; the view outlines `preview_region` of it, and on the Metal route
    the pixel just outside the energy brush's cell is amber; a click there then submits that stroke (all three,
    in order); the material brush with no organism selected is `NoMaterial`, the margin `OffWorld`, and disarmed
    there is no preview; none of the three is outlined.
  - FL-022's drawn removal disk (plan §2.2: "draw an intervention region, remove part of a colony"): with X armed
    and `/` pressed twice, sending it out of the world (`remove`), a drag pressed in the margin previews `Drawn {
    stroke: None }`, outlines nothing and its release makes no stroke (one unstroked); a drag pressed on the shown
    organism nearest the centre previews, at each of two edges, exactly `drawn`'s disk through the frame's view,
    taken out of the world, outlined as it, removing energy, with the view unpanned; the release submits that disk
    with that disposition as command 1 for tick 0, seen at 0; a step applies it at tick 0, published at 1,
    removing the energy, bit for bit, that a world stepped directly with the same removal reports, all of it the
    direct world's ledger's removed term (bit for bit), and a number of organisms between the shown organisms
    strictly inside the disk and those within it or on its edge (radius ± 1e-4 relative, on the torus); in one
    run a disk of 13.8 world units removed 152 organisms, 152 shown in it, 304 energy; the Studio closes on that
    world's digest, with one stroke and one unstroked.
  - Plan §14.3's temporary measurement region: four steps in, with G armed and no brush, the pointer in the margin
    previews `Click(None)` and outlines nothing, and a click there places nothing (one unmeasured); over the shown
    organism nearest the centre the frame previews exactly `measure::clicked`'s disk, outlined in the measurement
    colour, and a click places it and is answered, seen at tick 4, bit for bit as the world stepped directly
    measures it there. A drag from the same press previews at each of two edges exactly `measure::drawn`'s disk,
    outlined, with the view unpanned and the click's disk still placed; its release places it, and it and
    `measure_again` are both answered as the direct world measures it, with energy in the field (in one run: a
    disk of 13.8 world units, 152 organisms of 299.83 energy in 152 lineages, 16.52 energy in 603 cells). X
    puts the tool and its disk away (`measure_again` then offers nothing); the same drag with the removal brush
    submits exactly that disk, and a step removes exactly the organisms it counted, moving exactly its organism
    energy, bit for bit; two measures, one unmeasured, one stroke, and the Studio closes on the direct world's
    digest: measuring changed nothing.
  - Plan §14.3's camera tracking: T with nothing selected tracks nothing; zoomed in, a click on an organism away
    from the centre with T centres the view on it at once at the same zoom (bit for bit), and at rest the view
    stays. While the world runs, every frame draws the tracked organism at the drawable's centre (within 1e-6 px)
    at that zoom, and only losing the selection stops tracking (the test then tracks the organism nearest the
    centre); 40 frames move the view, those between epochs among them (in one run, 40 of 40, none lost). Paused:
    a zoom about another point keeps it centred, at exactly the scroll's factor; T stops and starts it again; a
    drag stops it and leaves the organism where the pan took it (the drag's offset from the centre, in drawable
    pixels); T centres it again; 0 refits to zoom 1 and stops it; and a click where nothing is picked selects
    nothing and stops it.
  - Plan §2.2's "Follow descendants of a selected organism": a world stepped directly, tracing its ancestry as
    the Studio's does, to the first tick at which two organisms with a child alive each stand alone within 0.5
    world units (in one run organisms 504 and 746 at tick 270), and the Studio stepped there. For each, a click
    selects it (its inspection and its follow answered, the follow with the line begun at that tick), X arms the
    removal brush, the view zooms about it until the preview's disk measures that organism alone, and a click
    submits the disk, effective at the tick; a step removes it, the direct world, following the same organism and
    stepping with the same removal, passing its line to its eldest child alive. The first untracked: the
    selection goes with the organism, no frame hands it on, no hand-off is counted, and the newest epoch carries
    the direct world's line. The second tracked (0 then T): exactly one frame hands the selection on, naming
    exactly the direct world's line; the heir is selected and tracking stays on, the frame shows the removal's
    tick, draws the heir at the drawable's centre (within 1e-6 px) and counts one hand-off, and the heir's
    inspection is answered. The Studio records its timeline: that frame's records hold the heir's `Select`, so
    a replay draws it, and the untracked phase's frames hold no `Select` (a newer epoch ends a selection in the
    replay's view as in the host's). The Studio closes on the direct world's digest.
  - Planted bugs in the region outline (FL-022), each caught: the host outlining nothing or not recording the
    region (this file, `tests/timeline.rs`), a removal outlined as adding energy or with half its radius
    (`tests/brush.rs`), the replay outlining nothing, and a recorded rectangle doubled (`tests/timeline.rs`).
  - Planted bugs in the preview, each run against the tests that should catch it: the preview made with another
    brush, a cell's region one cell on, no-material never said, the region left out (`tests/brush.rs`); the host
    previewing without the pointer, while disarmed, or without the selected organism's material (this file);
    the line left out of the overlay, the recycled share not a percentage, the introduction's total one
    organism's, figures one short of their scale (`tests/overlay.rs`): eleven caught, each by its own assertion.
    The binary's recycled share set to zero survives: no offscreen binary run arms a brush (its run failed once,
    on `tests/offscreen_binary.rs`'s floor of 10 frames in 2.5 s at a load average of 86, not on the mutant).
  - Planted bugs in drawn removal disks, 14, each run against the tests that should catch it: a removal drag
    panning, a disarmed drawing still applying, a press keeping an old drawing, `drawing()` ignoring the brush, a
    drawing panning as it goes (`tests/controls.rs`); the disk a click's radius, centred on the release, and a
    nonfinite drag drawing the widest disk, a drawn disk outlined as nothing (`tests/brush.rs`); the host applying
    a fixed disk for a drawing, previewing as if nothing were drawn, and centring the preview on the pointer (this
    file); the line saying a click about the pointer (`tests/overlay.rs`): thirteen caught. Capture loss keeping
    the drawing flag survives, as an equivalent: `drawing()` reads the press, which capture loss clears, and every
    press and release resets the flag.
  - Planted bugs in FL-022's amounts, counts and dispositions, 22, each run against the tests that should catch
    it, all caught: an amount ignoring its step, the material's amount the energy brush's, a count ignoring
    doubling, the count's range the amounts', the dispositions skipping `remove` (`tests/controls.rs`); a clicked
    removal not disposed, the payload always recycling, `disposed` a no-op, the drawing preview not disposed
    (`tests/brush.rs`); a click carrying the defaults, a drawn disk recycling, `/` with any brush, `-` and `=`
    swapped, `-` and `=` scaling the energy brush with none armed (`tests/controls.rs`; this last survived a test
    that pressed `-` then `=` unarmed, which undo each other, and was caught once each key was checked alone); the
    host ignoring a click's settings, recycling a drawn removal, previewing at the defaults, and previewing a
    drawn disk recycled (this file); the line saying dissipated as taken out, and taken out as recycled
    (`tests/overlay.rs`); the `submitted` record's disposition absent, and always `recycle` (`src/main.rs`).
- `tests/offscreen_binary.rs` (1 test, FL-024, Metal compute, no window): `flife-studio --offscreen 2.5
  --offscreen-zooms` at 320 x 200 points, 2x, CPU controllers on 2 workers: `open` says `offscreen` and
  `pipelined` (FL-034), records the
  projection (`AffinityProjection::fixed()`'s rows, matrix and divisor, and the preset's limit 1) and carries
  its admission, whose terms sum to its peak within the budget, with no backend term on the CPU reference, and
  whose observers are charged at least the device bytes of the 640 x 400 drawable's extra pixels more than a
  0.1 s run at one pixel a point, which `--serial-frames` opens unpipelined and ends with every frame rendered;
  the world runs; every `frame` summary counts each frame rendered but the one in flight, none presented, and at
  least a 640 x 400 frame's bytes
  read back per frame; the `clock` records count frames; the `end` counts every frame rendered (the last drained), no keys and no
  dropped input, a move in every third frame interval with none unmoved and every move but perhaps the last
  drawn, and ordered percentiles; `camera_latency_bound` over exactly the drawn moves, each of its percentiles
  at least `camera_latency`'s (planted: the bound fed no moves, caught); `frame_prepare` and `frame_device` over
  every frame rendered, ordered, positive and none above the same percentile of `frame_times`; and the world it closed on is the
  configuration stepped directly to its tick, digest for digest.
- `tests/pipelined.rs` (1 test, FL-034, Metal compute, no window): an offscreen Studio, pipelined and recording,
  restyles, zooms, runs with the camera moving every third frame, pauses, steps, drains, and draws one unpipelined
  frame. Every call but the first completes the call before's frame, with its prepare and device times, and the
  first reads nothing back. `set_pipelined(false)` is refused while a frame is in flight. The timeline's replay
  draws every frame it drew at the tick it showed, byte for byte, so each `Draw` record sits where its frame's
  records end.
- `tests/telemetry_binary.rs` (3 tests, FL-024, FL-019, Metal compute, no window): `flife-studio --offscreen 2.5 --timeline
  T` on the preset at 32 x 32 with 384 founders that start above the birth threshold and pay 1.5 a second to live
  (in one run: through tick 763, 24 births, 361 deaths and 127,235 evaluations, the population alive). Each
  `telemetry` record equals the world stepped directly to its shown tick: the live count, parameters, quota bytes,
  every tally count, the uptake and the ledger's terms bit for bit, the headroom by the `open` record's admission,
  no fault and no capacity pause. Each `clock` record before one counts exactly the evaluations the telemetry
  gained since the last, and the record's full evaluations a second use the tick-mean input population.
  Every overlay T recorded has the telemetry lines of the direct world at its tick (the cadence line up to its
  rate, which depends on the clock's window). The records' shown ticks never go back, and advance over the run.
  - The same world with room for its 384 founders and no one more: its first birth pauses the run before it commits
    (in one run at tick 74, with no birth before). The binary's one `ended` status says `capacity-paused` at the
    tick the direct world pauses at; every `telemetry` record before it counts no capacity pause and every one
    after it one (in that run, none before and two after), the last shows the paused tick with no births; every
    overlay says `no capacity pause` or `1 capacity pause`, and the last says `1 capacity pause` and `paused`.
  - The field's key (FL-019): the first run's `open` record names `field_mapping` `energy`, and no overlay carries
    a field key. With `--field-mapping composition` the `open` record names `composition`, and every overlay the
    timeline recorded has the field's key on the line after the colour key's, its swatches after that key's.
  - Planted bugs, FL-024's telemetry, each run against the tests that should catch it (`tests/overlay.rs`,
    `tests/clock.rs`, this file): the telemetry left out of the overlay, births written from deaths, headroom from
    the genome share, full evaluations not divided by the live count, the clock's evaluations not differenced, the
    summary's telemetry stale, the record's uptake taken from the injected energy, the binary reading no
    evaluations, a unit stepped only above 1,024, three figures only from 1,000, capacity pauses never counted, and
    a run's end that does not pause the overlay: all twelve caught (the capacity pause count after the crowded run
    was added, the first run's one survivor).
- `src/main.rs` unit tests (12, FL-022, FL-024, FL-023, FL-021, plan §14.3, §2.2 and §13.4): a `measured` record
  carries the seen and read ticks, the disk and everything it holds, each figure the measurement's own; the `open`
  record's projection is rows 7, 14 and 25 with every matrix entry `(−1)^popcount(row & channel)`, the divisor
  √32 and the configuration's limit (1, and 0.5 in a world at half the limit); a `following` record
  carries the line's origin, the seen tick and the tick it was begun at, and a `handed` record the origin, the
  heir, the tick it has the line since, the hand-offs and the shown tick, each exactly; an `inspected` record of a watched organism of
  the preset two ticks in carries its sensed tick, scale and evaluation, its 104 inputs, three raw planes and 33
  gradients, and its activations' tick and layers, each value bit for bit, and its two steps' transactions: their
  ticks, each sum as written out over the two records, bit for bit, and the newest step's reproduction outcome,
  and null `descendants` in a world that traces none; in a traced world a founder's record counts from tick 0
  with nothing born, and a record of descendants with three ancestors on the path and two beyond is exactly its
  counts and every ancestor in path order, dead or alive, with `beyond`; a `weights` record of a preset
  organism names it, the shown and read ticks, its genome, topology and parameter count, and every weight and
  bias at its place in its layer, bit for bit, and a gone organism's is exactly its identity and ticks with null
  `tick` and `controller`; the parser takes `--timeline FILE` (offscreen too) and
  `--export FILE --out DIR` with or without `--export-fps` or `--export-mp4` (no MP4 unless asked), and refuses
  `--export` without `--out`, `--out`, `--export-fps` or `--export-mp4` alone, `--export-mp4` with `--offscreen`,
  `--export-fps 0`, and `--export` with `--timeline` or `--offscreen`, so an export never opens a Studio; it takes `--offscreen 2.5` (2 pixels a point by default),
  `--scale 3` and `--offscreen-zooms` with it, and refuses `--offscreen` of 0, -1, NaN, inf or a word,
  `--scale 0`, and `--scale` or `--offscreen-zooms` alone, so no refused run can open a window; `next_slot`
  keeps 300 frames of 15 ms work on their 30 Hz slots, exactly, though every wait overshoots by 6 ms, and after
  a frame three periods long starts the next at its end and the one after a period later (that the loop calls it
  with its last slot, not the frame's start, is shown by the pacing A/B below, not by a test); and
  the `submitted` record of each brush's stroke as JSON, exactly (the
  material's 32-component `direction`; absent fields null), the `finished` record of an applied command (tick,
  published tick, energy) and of a cancelled one, and the `clock` record of a reading, its evaluations included.
- In frankentorch, `ft-kernel-metal`'s `tests/native_input.rs` (13 real-window cases) qualifies the bridge itself,
  backing density included.
- In `flife-probes`, `native_input` (static, every host) and `native_window` (a real window, `flife-probe
  --window`) are qualified.
- `tests/admission.rs` (FL-043, no window): the Studio's observer bytes are its feed (`render_queue_capacity`
  slots of the founding epoch), its view's buffers, one frame's job, the frame's upload (host staging and device
  copy, each at the preparation limit plus the view's texel bytes), `DEVICE_BYTES_PER_PIXEL` (24) per drawable
  pixel and a status word per 16 x 16 tile, and, while a bloom is configured, its row sums on the device (16
  bytes a pixel of FrankenManim's ring for its widest bloom: a band of 128 rows and 96 above and below it, or
  the whole drawable when shorter, FL-019). With `torch` the backend gets the budget's remainder (on the
  preset at a
  3840 x 2160 drawable: 254.6 MiB of 2,048 without the bloom, 97.2 MiB before the layers were textures, and
  235.9 MiB with the preset's bloom, exactly 18.75 MiB less), with `cpu` nothing, and a budget one byte short of
  the observers is refused.
- `tests/frame_upload.rs` (FL-043, FL-033, Metal compute, no window): on a `MetalRenderer`, 48 frames of the preset
  at 4,096 and 16,384 organisms, 1280 x 720 and 3840 x 2160, one and two pixels per point, zooms 1 and 16, in
  points, density and raw density: the host heap the route holds to upload a frame, above the frame it returns,
  and the bytes it copies to the device (`MetalReport::upload_bytes`) are each within the view's preparation limit
  plus its texel bytes (at most 59.7% and 43.2%; the largest copy 22.6 MB, a 4K frame of 16,384 dots and halos);
  the readback is the RGBA8 frame. The Studio's frame tally (`FrameTally::count_copies`, the `frame` and `end`
  records' copy fields) counts the same 48 reports' copies: their sum, the largest, and the readback sum.
- `tests/frame_device.rs` (FL-043, FL-033, Metal compute, no window; its own binary, so nothing else allocates on the
  device): after each frame through one `MetalRenderer`, what the process holds on the device
  (`DeviceOwner::device_allocated_bytes`, Metal's `currentAllocatedSize`) beyond what it held before the renderer
  opened is within the largest so far of the render term's offscreen device part: the upload's device copy (the
  preparation limit plus the texel bytes), 12 of `DEVICE_BYTES_PER_PIXEL`'s 24 bytes a drawable pixel (the route's
  RGBA16F and RGBA8 surfaces), a status word per tile and the bloom's row sums. Two passes, each with a renderer of
  its own:
  - `frame_upload.rs`'s 48 frames, with no overlay and no bloom: at most 84.9%; after the last, a 4K frame of
    16,384 organisms, 122.59 MiB against 146.39 MiB;
  - the view as the Studio builds it, with its overlay, each frame with and without the preset's bloom (96
    frames): at most 64.4%; after the last, 130.80 MiB against 205.14 MiB. Each frame with the bloom also holds
    no more beyond the same frame just before without it than the term charges the bloom. Some frame's bloom
    holds more than nothing; the most is 5.23 MiB (the charge is 6.25 MiB at 1280 x 720 and 18.75 at
    3840 x 2160).
  The first renderer opens holding 507,904 bytes. The window's three drawables, the other 12 bytes a pixel, are not
  measured: no window is opened. The device is read after each frame, so a peak within one is not seen. Planted
  bugs: MUTANTS_FRAME_DEVICE.
- `tests/kept_texels.rs` (FL-033, Metal compute, no window): on one `MetalRenderer`, the preset 30 ticks in, in
  points, density and raw density, a pan, a zoom and a frame between epochs copy none of the layers' texels: each
  frame equals a fresh renderer's byte for byte, and its upload is the fresh renderer's less exactly the texels of
  the layers drawn (raw density draws no field). An epoch 30 ticks later copies them again. The old pin
  (FrankenManim `5d08cba2`) and a pan that moves the field's or the density's display scale each fail it. It is
  its own binary because `frame_upload.rs` counts every thread's heap.
- `tests/timeline.rs` (4 tests, FL-023, FL-019, plan §14.3, Metal compute, no window):
  - G10. An offscreen Studio on the preset at 320 x 200 points and 2x records its timeline while posted input
    sets an overlay, restyles (key 3, then C, the field's composition, then `]` twice, components 0 and 1), zooms,
    selects the shown organism nearest
    the centre, has the camera track it (T, which centres the view at once), arms the energy brush and clicks,
    arms the measuring tool (G), clicks to place a disk, waits for its measurement and puts the tool away (G),
    runs 48 frames with a scroll every fifth, pauses, steps and resets the camera (key 0). Among the regions
    recorded is the measuring disk's (a disc that measures and does not remove).
    Every kind of record is made (in one run: 275 records, 76 frames, 4 restyles, 65 view records, most of them
    tracking's, 4 brush regions, 47 shows, 58 placements and 13 advances, one between epochs at a fraction
    strictly inside (0, 1)), style records name the composition and components 0 and 1, and the stroke applies. The replay outlines each region as recorded. Written
    as NDJSON and read back, the records are equal. The replay redraws every frame in order at the tick the
    Studio showed it, its RGBA8 bytes hashing equal, and closes on the Studio's tick and digest with the one
    command. It refuses, with a `StateConflict`, a timeline whose end names another world, one with its
    command a tick late, one with a frame dated to an epoch the view was not given, and another seed's
    configuration. Plan §13.4: the header records `AffinityProjection::fixed()`'s rows, matrix and divisor; the
    replay refuses the timeline with its header's projection changed in a row, in one matrix entry or in its
    divisor (each naming the projection), and takes a header without one, which writes no `projection` field and
    reads back as itself (refused there only for its closing world).
  - A style record names its field mapping, and one written before FL-019's composition mapping, without one,
    reads as the energy field; each mapping is written and read back to the same style, and an unknown name is
    refused.
  - A region record says whether it measures (plan §14.3): the measuring disk's is written exactly, with
    `measures: true`, and reads back as itself; a removal's disc and a cell's rectangle are written exactly as
    before the measuring tool, with no `measures` field, and read back as themselves; a record that both removes
    and measures is refused with a `StateConflict`.
  - Export. A 96 x 60 point Studio at 2x records 24 frames, some closer than a 30 fps slot and some farther, with
    an overlay. `export` at 30 fps writes a PNG a frame. Each decodes to exactly the replay's bytes and hashes as
    the manifest says. Each frame's slot count equals a fresh count in the test (slot k at the first frame's time
    plus k/30 s shows the last frame drawn by then), with repeats and drops both present (in one run: 25 slots,
    7 repeated, 6 dropped). The video is byte for byte the header at 30/1 and each slot's frame through
    `rgba_to_nv12` (limited, left), it decodes at 192 x 120 with as many frames as slots, and its SHA-256 is the
    manifest's. The manifest names the timeline's SHA-256, the configuration's hash, the closing digest and
    tick, and the fixed projection, and parses back from disk. A second export into the directory is refused (`StorageFailed`) with the
    manifest unchanged. That export writes no MP4. The same timeline exported again with `mp4` into a new
    directory (this Mac's ffmpeg 8.1.2, which lists libx264) writes the same y4m, byte for byte, and
    `capture.mp4`. The manifest names it, the y4m it encodes, the ffmpeg's version line and `Y4M_TO_H264`, and
    its SHA-256 is the file's. ffprobe reads H.264 `yuv420p` at 192 x 120 and 30/1, one frame a slot, tagged
    `tv` range, `bt709` matrix and primaries, `iec61966-2-1` transfer and `left` chroma. Decoded by ffmpeg, each
    slot's I420 planes are the y4m's frame for it within compression: luma at least 39 dB with its mean within
    0.75 of a level, chroma at least 35 dB (in one run, worst 41.6 dB, 0.30, 42.8 dB). Tagging the encoder
    instead of the frames, ffmpeg 8.1 converted the samples from BT.601 to BT.709, 36.3 dB with a mean 1.58 off.
    Without a runnable ffmpeg listing libx264, the test expects that export refused (`MissingCapability`) with
    nothing written. The same timeline with a 191 x 120 drawable exports its frames at that size and no
    video, with the reason (`not even, as 4:2:0 needs`), and leaves no partial video. Asked for an MP4, it is
    refused (`StateConflict`, `withholds`) before anything is written.
- `tests/timeline_binary.rs` (1 test, FL-023, Metal compute, no window): `flife-studio --offscreen 1.5 --scale 1
  --width 96 --height 60 --timeline T`. T opens with its header, has a draw for each frame the `end` record
  rendered, and closes on the `end`'s tick and digest. `flife-studio --export T --out D` prints one `export`
  record on that digest and tick, with the frame count, T's SHA-256 and the configuration's 30 fps. D's manifest
  hashes every frame and the video as they are on disk, and names no MP4, nor does the record. With
  `--export-mp4` and an empty `PATH` the export exits 1 naming ffmpeg, and its directory is not made. With this
  Mac's ffmpeg, the record names `capture.mp4` and its SHA-256 as on disk, on the same digest, and the manifest
  names that MP4 beside the same y4m. A second recording onto T exits 2 before a Studio opens,
  saying it is never written over, and a second export into D exits 1, both files unchanged.
- FL-023's planted bugs, 33 in all:
  - 13 in the recording and the replay: a camera move, the overlay, a selection or a restyle not noted; the
    advance's fraction halved; a command applied a tick late; a show replayed as a placement, a placement as an
    advance; the density or the resize ignored; a frame's epoch unchecked; the founding not shown. 12 were
    caught. An advance replayed as a show survives (see the gaps).
  - The four missing-record bugs again, with the test's census of record kinds off, plus a camera that notes
    only its first move. Each was caught by the frame comparison alone (5 of 5).
  - 15 in the export and the binary: the clock at half its rate, a slot showing the frame after its time, the
    video in full range, each frame written once, drops or repeats miscounted, the header's rate halved,
    resizes not followed, an odd drawable not withheld, the timeline's hash of nothing; the binary writing no
    frame's records, no end or no timeline at all, and finding an existing timeline only after the Studio
    opens. All but one were caught. The binary dropping the session's statuses survives (see the gaps).
- `tests/kept.rs` (6 tests, FL-024, no window; the Studio offscreen on headless Metal), a
  `SessionThread::spawn_kept` over a 32 x 32 preset world with a checkpoint every 256 ticks, all retained:
  - `a_kept_studio_session_is_a_run_the_command_line_resumes`, under `volatile-in-memory` and
    `write-ahead-before-apply`: running, an energy stroke applies; paused, two steps, then a stroke accepted for
    the closing boundary is left pending at the close (`close_reporting`). The checkpoints reported hold tick 0,
    then exactly each multiple of 256 the session reached, 512 among them, then the closing boundary (the
    paused stroke's pre-intervention checkpoint) unless a multiple's holds it, and, under `volatile-in-memory`
    only, the closing boundary again, holding the stroke pending; their sequences rising, all
    `pause-and-stream`. The newest at each tick, which `flife_cli::inspect` restores, has the reported sequence
    and SHA-256 and the digest of the world stepped directly with the applied stroke at its tick; the last is
    the world the session closed on; and `flife_cli::resume` six ticks on reaches exactly the uninterrupted
    world, the pending stroke applied at the closing boundary.
  - `a_stroke_while_paused_keeps_the_exact_pre_intervention_checkpoint`, under both durabilities, a checkpoint
    every 4 ticks. A session closed at once has one checkpoint, the founding one. Then, paused: at tick 1 stroke
    A, whose checkpoint at 1 is reported before its `Submitted`; two steps; at 3 strokes B and C, sharing one
    checkpoint at 3 reported before B's `Submitted`; a step to 4, where the checkpointer's checkpoint is awaited
    and stroke E shares it; then running, stroke D takes none. After a checkpoint at 12 or later it is paused and
    closed. A, B, C and E apply
    at 1, 3, 3 and 4, D at 4 or later; the ticks checkpointed are exactly 0, 1, 3 and each multiple of 4 to the
    closing boundary; and the closed world is the world stepped directly with every stroke where it applied.
    `flife_cli::branch` at 3 and at 4 makes controls that hold A, and A, B and C, as accepted, and none of the
    later strokes; resumed to 11, each is bit for bit the world stepped directly with only those strokes, and
    differs from the session's world at 11.
  - `a_studio_resumes_its_kept_run_where_it_closed`, under both durabilities: a kept session, paused, steps
    twice, applies a stroke at tick 2, steps, and closes with a second stroke pending at tick 3. `Studio::resume`
    on the directory reports the closing checkpoint (its sequence, tick 3), nothing skipped, and tick 3, keeps the
    same directory, and shows tick 3. One step applies the pending stroke at 3 and reports it finished; E and a
    click submit a stroke numbered 3, after the run's two; three more steps apply it. The world it closes on at 7
    is, bit for bit, the world stepped directly with the three strokes at their ticks; it publishes one closing
    checkpoint at 7 with a sequence past the earlier session's last, and `flife_cli::inspect` restores that digest.
    Not recording, it leaves no pin in the store.
  - `a_failed_checkpoint_lets_the_session_run_on`: after the founding checkpoint the store's `tmp/` is replaced by
    a file (and is a directory again after), so no checkpoint can make its temporaries, whoever the process runs
    as; the checkpoint at the first multiple is reported `Unkept` once, the session runs on past the multiple, and
    it closes with no checkpoint but the founding one. (Read-only directories, the earlier way, do not stop root:
    on a Linux build host running as root every checkpoint was kept and the test failed.)
  - `what_cannot_be_resumed_is_refused`: `run` set (`kept where it is`) and an absent directory, recording or
    not (`is not a run directory`), the directory never made.
  - `what_cannot_be_kept_is_refused_before_anything_is_created`: a directory holding a file (`is not empty`),
    one holding a run the Studio kept (`already holds a run`), both unchanged, and a `maximum_total_bytes` one
    mebibyte past the genome bytes (`budget-exhausted`, `checkpoint memory`), the directory never made.
- `tests/kept_binary.rs` (1 test, FL-024, Metal compute, no window): `flife-studio --offscreen 2.5 --run R
  --timeline T` on that world with a checkpoint every 128 ticks. The `open` record names R and the
  `pause-and-stream` admission, whose `CHECKPOINT_FIXED_BYTES` the memory admission's `checkpoint` term
  charges. The `checkpoint` records are tick 0, exactly each multiple of 128 it reached, and the `end`'s tick
  unless a multiple's holds it, in order; `end.checkpoint_tick` names it, the `closed` status is the record
  before `end`, and the run's last end is `paused` at that tick. The
  overlays T recorded name only reported checkpoints, never an older one after a newer, and one past tick 0.
  `flife_cli::inspect(R)` restores the `end`'s digest at its tick. Then the configuration beside `--resume R`
  exits 2 and prints nothing, and `flife-studio --resume R --offscreen 1.5` (CPU controllers): its `open`
  record names R, `resumed` the closing checkpoint's tick and sequence, nothing skipped, and that tick, the
  `pause-and-stream` admission and the same `checkpoint` term; it ends past that tick, its `checkpoint` records
  continue the first run's chain (ticks and sequences rising) and are exactly each multiple of 128 after the
  tick it resumed at, then its `end`'s tick unless a multiple's holds it, which `checkpoint_tick` names (one
  run: 0, 128, ..., 1,408 and the close at 1,409; resumed, 1,536, ..., 2,176 and the close at 2,177); and its `end` digest is the world founded from the configuration and stepped directly to that tick.
  The resumed run records `--timeline T2`: T2's header names R's absolute path, the closing checkpoint's
  sequence and tick, and that tick opened at; `flife-studio R/config.toml --export T2 --out D2` prints one
  `export` record on the resumed `end`'s digest and tick with as many frames as it rendered (one run: 45
  frames, ticks 1,408 to 2,124, closing at 2,176).
- `tests/resumed_timeline.rs` (1 test, FL-023 with FL-024, Metal compute, no window), on a 32 x 32 world
  retaining one checkpoint. A kept run of the Studio's session (two steps, a stroke applied at 2, a step, a
  stroke pending at 3 where it closes), or a run made from one, is resumed through `R/store/..` by an offscreen
  recording Studio. The Studio steps once (a pending stroke applies), strokes with E and a click, and steps
  three more.
  - A transplant (FL-042: a disk of the world at tick 8, `write_package`, grafted into a host of the
    configuration), resumed from its founding checkpoint with nothing pending. Its world is not the one its
    configuration founds, so a replay that founded instead fails its first frame (planted).
  - A branch made at the kept run's closing tick, resumed from its founding checkpoint: the Studio resumes a
    branch as `flife resume` does, the inherited pending stroke applying at its first step.
  - The kept run (`volatile-in-memory`) resumed from its closing checkpoint.
  - The kept run (`write-ahead-before-apply`), its only checkpoint's manifest damaged: resumed from the founding
    world with the journal replayed to tick 3. The start names no checkpoint, and nothing is pinned.
  - Each with a checkpoint: the header's start is the run directory's canonical path, the checkpoint's sequence
    and tick with a pin, and the tick opened at; the store's one pin is that checkpoint under that holder, and it
    holds two checkpoints after the resumed session's close, the pinned one first (retention keeps one, so
    without the pin the replay's checkpoint is gone).
  - Each: written as NDJSON and read back, the records are equal; the replay draws every frame in order at the
    tick the Studio showed it, the first at the tick opened at, its RGBA8 bytes hashing equal, and closes on the
    Studio's tick and digest. Refused with a `StateConflict`: the start's tick moved two later (the first
    frame's tick is not the view's); with a checkpoint, a store another process holds (`another writer
    holds`), the run directory moved (`is not a run directory`) and the checkpoint's tick changed (`where the
    Studio restored tick`). A header with no start writes no `from` and reads back as one.
  - A run's or a branch's book holds every command applied since the founding, so founding and stepping with
    them reaches the same world: for those, the checkpoint saves the steps before it, and only the refusals show
    the replay reads it.
- Record on resume, planted bugs, 12, run against `tests/resumed_timeline.rs`, `tests/kept.rs` and
  `tests/kept_binary.rs`, each caught: the resumed Studio never pinning its checkpoint; `Checkpoints::pin`
  pinning nothing; pinning when not recording; the header naming no start; naming the run directory as given,
  not canonically; the binary refusing `--timeline` with `--resume` again; replay founding when the header
  names a checkpoint (caught first by the transplant's first frame, once the transplant case was added: before,
  only the refusals caught it); replay opening at the restored tick, ignoring the journal's; replay taking a
  checkpoint of another tick; replay showing the restored epoch as the one opened at; `restore_checkpoint`
  opening the catalog of what may be no run directory; and a header with no start writing `from: null`.
- FL-024's kept-run planted bugs, 15: no founding checkpoint; a checkpoint due again at the newest's own multiple;
  a checkpointer that never finds one due; no checkpoint of the closing boundary; a kept session closed rather
  than suspended; no pause before the closing checkpoint; the checkpoint not charged; the overlay never naming a
  checkpoint; the closing statuses not printed; the host keeping no checkpoints; the `open` record naming no
  directory; a directory holding files taken; in `flife-cli`, a streamed checkpoint not retained, the store not
  put back after one, and `vacant` taking a directory that holds files. Each was caught. The missing pause
  survived the first run (the session usually suspends at the boundary the closing checkpoint holds) and is
  caught by the run's `paused` end, checked since.
- FL-024's checkpoints on multiples, planted bugs in the checkpointer, 9: the hold at the current multiple; a
  multiple skipped; releasing before pausing at the close (a checkpoint then lands off its multiple in the
  binary run); a failed checkpoint keeping the hold; no hold set; the first hold ignoring a resumed run's tick:
  each caught. The close never releasing the hold hangs the close (killed after its timeout: the tests report
  it only by not finishing). Two survive: the checkpointer not checking for the close after a new hold (it
  guards a race between the close and a checkpoint being taken that no test forces), and an interval of zero
  dropping the closing checkpoint (unreachable: the schema requires a positive interval).
- §2.2's pre-intervention checkpoints, planted bugs in `keep.rs` and `session.rs`, 9: no checkpoint before a
  paused stroke; a running stroke checkpointing too; strokes at one boundary not sharing; the close ignoring the
  commands the newest holds; the close ignoring the journal; the newest's commands never recorded; a failed
  checkpoint keeping the chain; the close taking no checkpoint: each caught. One survives: the checkpointer not
  sharing a stroke's checkpoint at a multiple (a race guard: a stroke must win the lock at the multiple before the
  checkpointer, and the test waits for the checkpointer's).
- §14.3's measuring tool, planted bugs, 23, each run against the tests that should catch it: in the host, a drag
  measuring the click's disk, the disk never placed, kept with the tool put away, sent at half its radius, the
  preview blind to a drawing, the disk never outlined (`tests/offscreen.rs`), `measure_again` sending nothing
  (its wait times out there); in the controls, G leaving the brush armed, a brush leaving the tool armed, a
  removal's drawing measured, a measuring click selecting, `drawing()` blind to which tool draws
  (`tests/controls.rs`); a click's disk a point off, a placed disk outranking a drawing, the session thread
  measuring half the radius (`tests/measure.rs`); another disk's measurement shown, the tool unnamed, organisms
  and lineages swapped (`tests/overlay.rs`); the record's seen tick the read one (`src/main.rs`); a measuring
  record read as adding and a measuring region recorded as a stroke's (`tests/timeline.rs`); a measurement
  outlined in amber (`flife-manim`'s `tests/region.rs`): 22 caught. The binary not measuring again after a step
  survives: it runs only in a window, which no test here opens.
- §2.2's following, planted bugs, 25, each run against the tests that should catch it: in the engine's index,
  the heir the furthest generation, the youngest of its generation, or the eldest whatever its generation;
  the heir chosen as the organism's death is folded, or descendants marked after every death; only children
  marked; a dead descendant made heir; a line that never ends; the heir's tick not kept; hand-offs not
  counted; a dead organism followed (its unit tests and `tests/ancestry.rs`); an untraced world following
  silently; the session answering the line without following; an epoch keeping its slot's line; the session
  thread following nothing (`tests/follow.rs`); in the host, the selection handed on untracked, any line's
  heir taken, the heir not inspected, a click's line not kept, a click not followed, hand-offs not tallied,
  the hand-off not in the timeline, the frame naming no hand-off (`tests/offscreen.rs`); the `handed` record's
  count off by one (`src/main.rs`): 24 caught. The hand-off missing from the timeline survived the first run
  and was caught once the offscreen test recorded its timeline. The binary printing no `handed` record
  survives: a hand-off needs a click, which only a window gives the binary.
- §13.4's recorded projection, planted bugs, 14, each run against the tests that should catch it: in
  `flife-render`, the divisor the root of half the channels, the matrix's signs flipped, a row misnamed
  (`tests/epochs.rs`); a replay blind to the projection, the header recording none, a header without one
  refused, the export manifest recording another divisor (`tests/timeline.rs`); the `open` record's limit fixed
  at 1, its divisor rounded, its matrix one row thrice (`src/main.rs`); and in `flife render`'s `end` record the
  limit fixed at 1, the matrix one row thrice, the rows zero and the divisor rounded (`flife-cli`'s
  `tests/render.rs`): all 14 caught.
- FL-023's H.264 export (`--export-mp4`), planted bugs, 13, run against `tests/timeline.rs` and
  `tests/timeline_binary.rs`:
  - in `flife-cli`'s `Y4M_TO_H264`: the tags on the encoder instead of the frames; a BT.601-to-BT.709
    conversion with the tags kept; CRF 40; centre chroma siting; 4:4:4; a 25 fps stream; Cb and Cr swapped;
  - in the export: an MP4 of a withheld video not refused; the encoder not checked before anything is written;
    the manifest hashing the y4m for the MP4; the settings recorded not those used;
  - in the binary: `--export-mp4` not passed on; the record naming no MP4.

  All 13 caught. The conversion with its tags kept, CRF 40 and the swapped chroma were caught by the decoded
  frames' comparison. The encoder tags, the siting, 4:4:4 and the rate were caught by ffprobe's reading.
- Planted bugs in this crate were each caught (listed in the FL-018 commit).

**Validity domain.** macOS on Apple silicon with a window server, one window and one session per process, the
reference CPU world; offscreen, any thread of a process on a host with a Metal device. Linux has no native Studio (§13.6). Linux guarantees headless runs and frame export.

**Known gaps.**
- Moving the window to a screen of another density changes the backing scale; the next frame then takes the new
  drawable size and the view its new pixels per point. Only one 2× display is exercised here, so that path has no
  real-window test, and frankentorch's planted bug for `contentsScale` following a screen change survives for the
  same reason.
- Tracking (T) follows one organism, and while tracking, when it dies, its line of descent (plan §2.2's "Follow
  descendants of a selected organism") passes to one heir by one rule: the descendant alive fewest generations
  below it, then the eldest. There is no choice of heir, no view of the whole line, and no way to follow a line
  without tracking (untracked, the selection goes with the organism). A line ends with no descendant alive the
  index reaches, though one might yet be introduced; the index reaches descendants only through organisms alive
  since tracing began, which for the Studio's world is tick 0. The line is observer state: a checkpoint does not
  keep it, so a resumed or branched session follows nothing until clicked. A click on an organism that died at
  the committed boundary before the follow arrives is refused, and the host then follows nothing. The window
  shows tracking and a hand-off only by the camera and the selection; no overlay line says so (the overlay's
  longest is within 26 triangles of its budget). Tracking and hand-offs have run offscreen only: no window test
  here pressed T.
- §14.3's temporary measurement region is one disk, the removal brush's shape: no rectangle or lasso, and one at
  a time (a new one replaces it). It measures what a removal there takes and the field under it, not a time
  series: the binary reads it again about once a second while the world runs and after each step or finished
  command, and the overlay and the `measured` records show each reading, but nothing keeps them or charts them.
  It is not kept in the run, as plan §14.3 calls it temporary. The overlay's lines leave the centre out to fit
  the widest within the HUD's budget. Carrier holdings are exact committed-state observations; the readout
  distinguishes an unavailable trail carrier from an empty enabled one. The new session regression uses a
  one-cell disk with known nutrient and trail injections and verifies that measuring changes no state. These
  are regression targets, not new native-window qualification. The tool has run offscreen and through the
  session thread only: no window test here
  pressed G, and the binary's measuring (its refreshes, its record's printing, its overlay lines) runs only in a
  window, which no test here opens.
- Camera smoothing, trails and a pinch-zoom gesture are not implemented (§13.5 allows smoothing and trails; G6's
  100 ms budget argues against smoothing the camera).
- While the world runs faster than frames, each frame's newest epoch arrives at fraction 0, so the display shows the
  previous committed state each frame: one state late, with no visible in-between motion. Motion between epochs is
  seen when epochs arrive slower than frames, and for steps.
- FL-021's inspector panel is the overlay's last lines: what the last answer read (its tick, lineage, generation,
  energy and its change, age, speed and heading, what the committed field offers it where it stands (its exchange
  footprint's lowest and highest efficiency for its affinity, the gain and toxicity per unit taken in the
  footprint's proportions, and A.1's request there), hidden widths and parameter count, the held output's
  reproduction probability and emission gate, what it sensed, its activations, and what its budget stages
  added up to over its recorded steps, and its children's and descendants' counts and nearest ancestors). The
  host's send on a click runs offscreen in `tests/offscreen.rs`, where a posted click's inspection answers with
  descendants counted from tick 0, and an inspection refreshed while the world runs carries what it sensed, its
  activations and its transactions up to the answer's tick, the newest closing at its energy, and its descendants
  still counted from tick 0, none more alive than born; a posted W then dumps that organism's controller, read
  while the world runs at a tick of 8 or later, its layers laying out all its parameters. The binary's own
  refresh once a second
  (`Studio::inspect_selected`), the panel's drawing and the record's printing run only in a window, which no test
  here opened; `overlay_text` and the session thread's answers are tested without one. While the world runs,
  the snapshot is read at the session's committed boundary when the inspection is answered, usually later than the
  epoch the click selected on; the record carries both ticks and the panel names the tick it was read at, so it is
  up to about a second old. What it sensed is from the newest tick the session stepped while watching it, so on
  a selection while paused the panel says `sensed from its next tick` until a step. The panel shows none of the
  snapshot's genome, parent, position, phase, cooldown, motion response or affinity, nor any single input or
  activation, which the record carries. The transactions are sums over the steps the world recorded while
  watching it, at most 128 (a second at the reference tick), so a selection's first panel after a pause or a
  newly watched organism covers fewer; no single step's settlement is shown or recorded. What the field offers it
  is read from the committed field the Studio draws, not the field the next step's uptake reads after transport,
  and is a rate per unit taken, not a forecast of its grants. The descendants are the world's ancestry index's
  (`World::trace_ancestry`, which `Studio::open` calls before its memory admission, so the index's room, three
  entries for each organism the population can hold, is charged to the world's state): counts of the children
  and descendants born since the trace began and of those alive at the snapshot's tick, and the ancestors its line
  passes through that are alive or where two or more living lines meet. A dead ancestor through which only one
  living line passes is left out of the path, as is everything above a founder or an organism introduced by a
  brush. The panel names the two nearest and counts the rest; the record names up to eight. The Studio founds
  its world, so it traces from tick 0; a world traced later (`since`) is the engine's case, tested in
  `flife-engine`'s `tests/ancestry.rs`, and the panel's `since tick` line in `tests/overlay.rs`. Ancestry is
  observer state: an optional checkpoint chunk now preserves its counts, retained ancestors and original `since`
  across resume and branches; it remains absent from scientific digests and reports. The engine's tests compare a traced world's reports
  and digests equal an untraced one's. W dumps the selected organism's whole controller at the session's committed
  boundary as a `weights` record, the layout `flife inspect --weights` writes for a run directory; the window shows
  no sign of it (only the record does), and with nothing selected W does nothing. The dump's copy (at most the
  genome catalog's largest controller, 29,316 parameters, about 115 KiB of `f32`) and its written record are not in the memory
  admission: they fall within its reserve. The record's printing runs only in a window, which no test here
  opened; the host's offer and the session thread's answer run offscreen and headless.
- FL-022's brushes:
  - The host's brush path (the click through the frame's view to `Intent::Intervene`) runs offscreen in
    `tests/offscreen.rs` for all four brushes as far as the submitted stroke, and for the energy and material
    brushes through to the applied energy; the removal and introduction brushes' applied energy is checked in
    `tests/brush.rs` through the session thread, without the host. The printing of the `brush`, `submitted` and
    `finished` records and the `end` record's `strokes` and `unstroked` are the binary's and run only in a
    window, which no test here opened. The controls, the payload mapping, the session thread and the `submitted`
    and `finished` records' serialization are tested headlessly. `tests/live.rs` has a brush case
    that was compiled and not run.
  - The region is outlined on the world and named in world units in the overlay; a removal's disk is about the
    pointer. The outline in a window is unrun here: offscreen frames and the replay draw it. A command's applied energy is in its `finished`
    record, not the overlay. The binary's filling of the preview (the recycled share from the configuration) runs
    only in a window: no offscreen binary run arms a brush.
  - A stroke is one click, or one drawn removal disk. Its amount, count and removal disposition are chosen by key
    (`-`, `=` and `/`), in powers of two of the defaults: 1 to 4,096 energy and 1 to 64 organisms; there is no
    typed amount. The overlay's preview says the armed brush's amount, count or disposition only once the pointer
    is over the world. Painting by drag with the other brushes, a material other than the selected organism's,
    source edits and parameter edits have no Studio brush. The keys run offscreen (`tests/offscreen.rs` posts
    them as a window's events) and in `tests/controls.rs`; in a window they are unrun here.
  - The material brush takes the selected organism's composition from its `inspected` snapshot, which arrives
    after the click that selected it; a material click before then makes no stroke and is counted as
    `unstroked`. The host's tracking of that snapshot runs offscreen in `tests/offscreen.rs`.
  - A finished command is reported up to `OUTCOME_POLL` after its publication; while paused, a pending
    command's watcher keeps asking every 20 ms.
  - Without `--run` the Studio's session is volatile (`flife_runtime::open`): its commands are not journaled, so
    nothing a brush does survives the process. FL-023's timeline records what was presented and the commands
    applied, so a replay reaches the same world; it is not a journal, and no session resumes from it. With
    `--run` the session is a run `flife resume` continues (FL-024).
- FL-024, plan §14.1's telemetry:
  - The v1 schema configures no scientific rate (the Studio runs as fast as it can), so the telemetry shows the
    achieved ticks a second and no configured one.
  - Without `--run` the session keeps no run directory, so the checkpoint line reads `no checkpoint`. With it,
    checkpoints land on the interval's multiples (until FL-024's hold they landed at the first boundary a 50 ms
    poll read past one, 3 to 135 ticks late in `tests/kept_binary.rs`, and multiples passed between two reads
    shared one). The run waits at each multiple while its checkpoint is taken; how much that costs the achieved
    rate has not been measured (the binary test's 2.5 s run and 1.5 s resumption ran 1,409 and 768 ticks with
    the hold, 1,649 and 721 in one earlier run without it: single runs, not a comparison).
  - The Studio opens a new run directory or resumes one (`--resume`); it does not branch one (that is `flife
    branch`), though it resumes a branch's run directory as `flife resume` does. A resumed run's selection,
    camera and style start afresh; the run directory keeps the world and commands, not the view.
  - Closing a kept session pauses it before the closing checkpoint, so a running session's last run ends as
    `paused`, not `closed`.
  - A pre-intervention checkpoint is the control's only while it is the newest at its tick, since `flife branch
    --at T` takes the newest. Under `volatile-in-memory`, a session closed at a stroke's own boundary with the
    stroke still pending publishes a second checkpoint there holding it (with no journal, that is the only
    record of the stroke), so `--at` that tick then branches with the stroke pending. Resuming before closing,
    as §2.2's journey does, avoids it; under `write-ahead-before-apply` the close takes no second checkpoint.
    Before this, the volatile close took none either, and a stroke submitted after the newest checkpoint at the
    closing tick was in no checkpoint and was lost on resumption.
  - The checkpointer sharing a paused stroke's checkpoint at a multiple guards a race no test forces (a planted
    bug there survives).
  - Under `pause-before-commit` a capacity rejection pauses the run (under `refuse-excess-births-v1` it is a
    refused birth the overlay counts as `N refused for capacity`, `tests/overlay.rs`); the binary counts
    the capacity pauses its session reports (a run's end, or a held step, for a shortfall) and marks the world
    paused when the current run ends. The crowded offscreen run exercises a run's end; a held step's shortfall
    (a step taken while paused) is not exercised through the binary.
  - Full evaluations a second are the evaluations over the clock's window divided by the shown epoch's live count
    at its end, not a sum of each tick's evaluations over that tick's population.
  - Rejected births (every mutation candidate rejected) are in the record, not the overlay.
  - The telemetry is the shown epoch's when the overlay last changed, up to a second old while running, as the
    tick is. In a window it is unrun: no test here opened one.
- FL-024: the binary's `clock` records and overlay run offscreen in `tests/offscreen_binary.rs`, which checks the
  records' frames but neither their rates nor the overlay's pixels, and in a window, which no test here opened.
  `tests/offscreen.rs` draws the colour key through the Metal route; the meter, the record's JSON, the overlay's
  text and its glyphs are tested on their own; `flife-manim`'s `tests/hud.rs` renders the overlay through the CPU
  route. The overlay's tick is the shown tick when the session
  last reported a status or the clocks last read, so while running it is up to a second old. A window shorter than the summary interval, or one in which the feed published no newer epoch,
  reads what the feed shows: the session may have stepped further than it has published.
- FL-043: `Studio::open` admits the world and its observers before installing the backend
  (`memory::admit`), which `tests/admission.rs` checks without a window. That `open` itself does so and reports
  `memory` in its `open` record runs offscreen in `tests/offscreen_binary.rs`: on the CPU reference the terms sum
  to the peak, within the budget, with no backend term, and the observers are charged for the drawable in pixels.
  That it installs the bounded Metal backend runs only in a window, which no test here opened.
  - Live resizes and pixel-density changes are re-admitted through `memory::admit_resize` against
    `memory::observer_limit` before mutating the view; an oversize resize that would exceed `maximum_total_bytes` is
    refused with `Status::ResizeRefused` and keeps the previously admitted drawable size and density.
  - The device terms (`DEVICE_BYTES_PER_PIXEL`: the Metal route's RGBA16F and RGBA8 surfaces and three window
    drawables; and the bloom's row sums) come from FrankenManim's and AppKit's buffers as declared. Device memory
    is outside the heap the tests count; `tests/frame_device.rs` reads the device itself and finds each offscreen
    frame within the terms' offscreen part (at most 84.9% of the largest so far), and a bloom within its charge.
    The window's drawables are not measured.
  - FrankenManim bounds neither the Metal route's host staging of a frame nor its device copy. Both are charged at
    the view's preparation limit plus its texel bytes, which they stayed within on 48 measured frames (at most
    59.7% and 43.2%); a frame beyond them is not refused. From `b104feec` the device keeps the last frame's texels
    between frames, at most the view's texel bytes, inside the same term. FrankenManim drops them before it
    uploads others, so it never holds two sets. `tests/frame_device.rs` reads the device only between frames, so
    that is read from its code.
  - On the preset at 1920 x 1080 points with a 2x display, the observers take 410.5 MiB and the backend gets
    235.9 MiB of the 2,048 (391.8 and 254.6 without the preset's bloom, whose f32 row sums are charged 18.75
    MiB of the device: since FrankenManim `c6ad9c5b` its bloom works in bands, holding 146 rows at sigma 3
    where it held the whole frame's 126.56 MiB), where it was unbounded: parameter shards that do not fit are evaluated on the reference
    (the same bits, slower). The Studio's frame and inference rates under that budget are not measured here.
  - FL-033: the field and density layers are textures on one quad each. Since FrankenManim `b104feec` their
    texels are copied to the device only when a frame's textures differ in content from the last frame's, so a
    pan, a zoom or a frame between epochs copies none (`tests/kept_texels.rs`, headless; the window's frames were
    not run here). Measured headlessly against the vertex grids they replace, before that, in one interleaved
    invocation (six runs a side, 16,384 organisms, two pixels per point): a 4K density frame copies 1.50 MB to the
    device, not 21.46 MB, and its CPU preparation takes 4.21 ms, not 33.97 ms, at zoom 1. At zoom 16 the whole
    textures are copied, 1.95 MB against the culled grid's 1.45 MB, and the Metal route took 13.01 ms against
    6.69 ms (coefficients of variation 4% and 5%). The frame's preparation and Metal time together still fell,
    38.6 ms to 17.2 ms. The cause is not the texture sampling, as first written here. A later diagnosis read the
    command buffer's device time; the machine's load average was 17 to 58, so these figures are diagnostic, not a
    timing claim. Removing the sample (a constant colour) saved 0.66 ms of the fastest frame's 2.76 ms. The
    textured frame's fastest device time is 2.76 ms against the grids' 2.23 ms. Its median was 8.7 ms against 3.1:
    after its first frames it ran slow almost every time, the same with the sample removed. The grids ran slow
    only now and then, as other processes shared the GPU. That cause is not identified. In a run of that frame
    alone, both took 11.9 ms end to end (median). The Studio's `frame` and `end` records carry `MetalReport`'s
    copies, counted per presented or occluded frame. The tally is tested on real reports without a window, but
    no window was run here, so no session's records were read.
- G6 (§13.7) is now measured BOTH offscreen (below) AND in a real native macOS AppKit 2× Retina window (`tests/window_g6.rs`, `--features synthetic-input --release`, Apple M5 Ultra 80-core GPU, DELL U3224KB 3072×1728 @ 60 Hz 2× backing, 2026-11-24, `presets/reference-small-world.toml`, 30 fps fixed-slot pacing, full live HUD telemetry/legend overlay, zero readback (`0 B`), 100 real AppKit `SyntheticInput::Scroll` camera zooms over 10 s each, 0 dropped, 0 refused, 0 unmoved):
  - **1080p Retina (`960×540` pts @ 2× = `1920×1080` px, `cpu-reference` 16w):** **`30.00 fps`** (`300` presented in `10.00 s`), `frame_ms` `[p50=12.4, p95=15.5, p99=16.3, max=16.7]`, true arrival-to-drawn latency `[p50=26.6, p95=29.9, max=31.1] ms`, `MoveLatencyBound` `[p50=41.6, p95=44.9, max=45.3] ms` (`<= 100 ms`), `225.0 ticks/s` (`2,250` ticks), bit-exact closing digest match against the directly stepped reference world (`INV-09`).
  - **1080p Retina (`960×540` pts @ 2× = `1920×1080` px, live `metal (Apple M5 Ultra)` 8w sharing the GPU with Metal presentation):** **`30.00 fps`** (`300` presented in `10.00 s`), `frame_ms` `[p50=11.9, p95=13.7, p99=14.2, max=15.0]`, true latency `[p50=25.6, p95=30.0, max=30.5] ms`, `MoveLatencyBound` `[p50=41.2, p95=42.8, max=43.8] ms` (`<= 100 ms`), `190.3 ticks/s` (`1,688,290` live Metal batched independent controller evaluations).
  - **4K Retina (`1920×1080` pts @ 2× = `3840×2160` px, `cpu-reference` 16w):** **`30.00 fps`** (`300` presented in `10.00 s`), `frame_ms` `[p50=16.8, p95=20.6, p99=21.5, max=24.7]`, true latency `[p50=28.4, p95=30.5, max=30.8] ms`, `MoveLatencyBound` `[p50=46.0, p95=49.3, max=50.6] ms` (`<= 100 ms`), `232.7 ticks/s`.
  - `tests/live.rs` (34/34 real AppKit window checks including 2× Retina backing, 5 scene objects, `R` 3-look cycle, live resize `640×400 -> 800×450 @ 2×`, FL-022 energy brush command, and bit-exact closing digest) and `tests/window_g6.rs::verify_window_interactive_tools` (`C`/`[`/`]`, click+inspect, `W` weight dump, `T` live camera tracking, `G` measurement disk) all ran and passed in real native AppKit windows.
  - Opening Retina admission fix (`Studio::open_on`, `memory::reserve_resize_headroom`): `open_on` now reads `metrics.backing_size()` (matching `Controls::drawable_size()`) instead of pre-present 1× `drawable_width/height` so frame 1 on a 2× Retina display never triggers `ResizeRefused`, and resizable native windows trim up to half of `memory.backend` toward `RESIZABLE_WINDOW_TARGET` (`3840×2160`) under `INV-15` so live window growth works without exceeding `maximum_total_bytes` (`tests/admission.rs`, 7/7).
  - Earlier offscreen G6 baseline (retained for comparison): the release `flife-studio --offscreen 20
  --offscreen-zooms` on the preset (4,096 founders, 1920 x 1080 points, 30 frames a second), its controllers on
  the CPU reference with 16 workers, on an Apple M5 Ultra (36 cores) shared with other work (load average 22 to
  34), three interleaved rounds a scale:
  - At 1 pixel a point (1920 x 1080) it drew 30.00 frames a second (30.00, 29.99, 30.02; cv 0.04 %). Frame work
    p95 was 27.4 ms. A camera move's time from its arrival to the end of the frame that drew it was 32.7 ms at the
    median, 51.6 ms at p95 and 62.7 ms at most.
  - At 2 pixels a point (3840 x 2160) it drew 29.79 (29.42, 29.79, 29.80; cv 0.7 %). Frame work p95 was 33.2 ms,
    and the latency was 39.6, 59.9 and 87.5 ms.
  - Every move moved the view.
  - The fixed schedule is the lever (`next_slot`). In the same invocation the incumbent pacing drew 27.87
    (cv 3.6 %) and 28.32 (cv 0.3 %). It waits a period from each frame's start, so every oversleep delays every
    later frame. Paired, the schedule drew 1.074 to 1.145 times as many frames at 1x and 1.045 to 1.052 at 2x.
  - The simulation kept its pace. In an earlier study with the incumbent pacing, each Studio run closed on the
    world `flife run` reaches at the same tick, digest for digest. Its ticks a second were 0.97 to 1.08 (1x) and
    0.94 to 1.03 (2x) of `flife run`'s. Both pacings ran 114.5 to 118.5 ticks a second.

  What this does not show:
  - It includes neither AppKit's event delivery nor the window's present and vsync.
  - The offscreen frame adds a readback that a window does not do (33 MB a frame at 4K).
  - The 4K frame's work p95 sits at the 33.3 ms budget, so a heavier 4K frame misses its slot.
  - The controllers ran on the CPU reference, not on Metal.
  - The host was not quiet.
  - The windowed G6 run is `flife-studio presets/reference-small-world.toml` on a 2x screen, which no test here
    opens. Its `end` record gives `frame_times`, `presented` over `wall_seconds`, and `camera_latency_bound`
    for the pans and zooms made in it. `tests/offscreen_binary.rs` checks the bound offscreen against the
    posted moves' `camera_latency`: over the same moves, no percentile of the bounds is below theirs (one run:
    p95 50.1 against 44.1 ms).
- The colour key's swatches are their colours on the Metal route only without a bloom: the preset's bloom (0.15),
  which blurs the overlay with everything else, moved their interiors by up to 8 levels (the generation key) and
  16 (the affinity key). The binary's choice of the shown mapping's key each frame runs offscreen in
  `tests/offscreen_binary.rs`, where nothing restyles, and in a window, which no test here opened. The key shows
  sample values, not a continuous ramp; the lineage key cannot say which lineage a colour is. The presenter has no
  window-title setter. The style's meaning is in the `open` and `view` records. The field is drawn from the epoch's bounded `FieldTexture`
  at its texel resolution, so the picture is soft rather than detailed.
- The field's composition (FL-019) is a fixed projection of 32 channels on the affinity view's three axes: two
  materials that differ only off them show the same hue. A chosen component (plan §13.4's "chosen components")
  shows one channel at a time, in 127ths of its energy; nothing combines several chosen channels in one picture.
  C, `[`, `]` and `--field-mapping` run offscreen and in the timeline; no test opened a window with them, and no
  human has reviewed the picture (G5).
- A run ends only on pause, capacity shortfall, failure or close. A tick limit is later work; checkpoints are
  `--run`'s (FL-024).
- FL-023 / FL-050 timeline and export:
  - `export` provides live-capture export (the frames the Studio drew at its wall times); `export_cinema` (`--export-size <1080p|4k|WxH>`, `--export-every-ticks <N>`, `--export-camera <FILE>`) adds FL-050 Cinema export at 1080p (`1920×1080 @ 1x`) and 4K (`3840×2160 @ 2x`) with exact integer-tick `ExportMode::SimulationTime` sampling and torus-aware smoothstep `CameraPath` evaluation. `flife render` remains the headless CLI renderer for configurations and run directories without a Studio timeline.
  - With `--export-every-ticks`, Linux and other hosts without Metal render the sampled ticks on FrankenManim’s CPU renderer. The manifest identifies the renderer and its RGBA8 conversion. Live-capture replay requires Metal to reproduce the pixels the Studio presented.
  - To export a clip, use `--export-tick-range 121..=150 --export-every-ticks 5`. This produces six frames at ticks 121, 126, 131, 136, 141 and 146. Video time starts at zero. Camera keys and interventions keep their absolute ticks, and replay verifies the original recording’s closing digest.
  - The video is y4m, FrankenManim's raw 4:2:0 path; `--export-mp4` also encodes it as H.264 MP4. That runs
    the ffmpeg first on the `PATH`, as `flife render --video` does, not FrankenManim's negotiated ffmpeg boundary
    (`fmn-output`, which hashes and runs a private copy of the executable). The manifest names that ffmpeg's
    version line, not its executable's hash, and nothing pins its version. The MP4 is lossy (CRF 18). Only
    ffmpeg 8.1.2 has run it. Its bytes are not compared across encoders or runs, only its decoded frames
    against the y4m's. A failed encode leaves the frames and y4m without a manifest, as an unfinished export.
    The test reads the stream's tags with ffprobe and decodes it with ffmpeg, the tool that wrote it.
  - A timeline holds no audio cues, and no captions beyond the overlay's text.
  - Recording in a window is unrun here: no test opened one. A frame drawn in a window replays as it was
    rendered, before the window composited it. A frame the window did not draw (occluded) has no record, and
    the video shows it as repeats.
  - Replay founds the configuration's world, or restores a resumed Studio's checkpoint, and steps it from
    there, so its time grows with the ticks since. A world that paused for a capacity shortfall cannot be
    replayed: stepping refuses the pause.
  - New resumed timelines record the restored checkpoint container's SHA-256 alongside its sequence, tick
    and retention pin. `--export-source-run DIR` (`CinemaOptions.source_run`) can select a relocated copy of
    the saved run. Replay verifies the expected container hash under the same checkpoint-store lock used
    for restoration, before creating output; matching configuration, sequence and tick alone is insufficient.
    A recorded hash is also checked when replay uses the original path. A legacy timeline without the hash
    still works at its recorded path, but refuses the override because it cannot verify the original source.
    A timeline without a checkpoint source refuses the override. Replay still refuses a source held by a
    Studio or `flife resume` (`another writer holds`). A start from fresh founders reads no source run.
  - Nothing unpins a timeline's checkpoint: deleting the timeline leaves it pinned, and the store keeps it. With
    `persistence.preserve_pinned_discoveries = false`, retention removes it like any other, and the replay is
    refused. The pin is made once the session opens, so a Studio that fails after that (a thread that cannot
    start, an allocation) leaves a pin with no timeline.
  - The export's manifest carries optional `from` (`TimelineStart`) checkpoint/run-dir provenance when exported
    from a resumed timeline, alongside the original timeline's SHA-256. A source override does not rewrite
    either one; optional `replay_source_run` names the canonical override directory actually replayed,
    while `from.checkpoint.sha256` retains the verified checkpoint identity. The CLI export summary also
    reports `replay_source_run` when supplied; ordinary exports omit it.
  - `timeline::replay` and `export_cinema` admit the world, peak observer terms (across the timeline's coalesced `Resize`/`Density` flush points or target Cinema resolution, charging `REPLAY_SLOTS = 4` slots and any `V2-16` Epoch + `WorldView` apical-tick bytes), and `export_scratch_bytes` (PNG `flife_cli::encoding_bytes(size, 1)` + NV12/y4m `video_scratch_bytes(size)`) against `[execution] maximum_total_bytes` via `memory::admit_export` BEFORE creating `out/` or stepping the world (`FL-043`, `INV-15`). It steps the world on the reference, with no controller backend.
  - An advance replayed as a show survives the planted-bug run. A show re-lowers the field, whose display
    scale is `max(brightest, scale × 0.98)`. That only moves when the field's brightest value falls by more
    than 2% between the epochs an advance redraws, which G10's session never does. In such a session the
    frames would differ, but no test has one.
  - The binary's recording of the session's statuses is not exercised: an offscreen binary run posts no brush
    click, so dropping them survives. The library's records of them (`TimelineRecord::status`) are checked in
    G10.
  - Each test run leaves its exports and timelines, about 1 MB in all, under the target's temporary directory;
    nothing deletes them.
- `V2-16` (`v2-visual-mappings`, `INV-09`, `INV-15`): `Controls` expands `KEY_DIGITS` to 9 (`[18, 19, 20, 21, 23, 22, 26, 28, 25]`, matching `ColorMapping::ALL`) with `KEY_8` (`28`, `ColorMapping::CellState`), `KEY_9` (`25`, `ColorMapping::Polarity`), and `KEY_C` calling `FieldMapping::next_v2` (`Energy → Composition → Component → TrailCarrier → VascularConductance → Energy`), gated strictly on `config.is_v2_feature_enabled(V2Feature::V2VisualMappings)` (no-op / exact 3-way v1 cycle on v1 or `--disable v2-visual-mappings`). Both the CLI (`--color`/`--field-mapping`) and library entrypoints (`Studio::open` / `Studio::resume` via `open_on`, plus `validate_timeline` / `export_cinema`) enforce `validate_v2_style` before creating any Metal surface or output directory. Because `Style` carries all 9 `ColorMapping`s and 36 `FieldMapping`s directly, `WorldView::set_style`, `legends(&config)`, `field_key(style)`, `TimelineStyle`, `Record::View`, and Cinema export frames all wire end-to-end with zero shadow state, verified within FL-024's HUD vertex and triangle caps at 2× and 3× scale, while `memory::observer_bytes*` admits both the optional `Epoch` / `FieldTexture` buffers (`slots * (1+2 B/org + 4+4 B/texel)`) and `WorldView` polarity apical-tick buffers (`0` bytes when disabled).
- `FL-050` / `FL-043` / `G10` Cinema Export (`export_cinema`, `CinemaOptions`, `ExportMode::SimulationTime`, `CINEMA_1080P`, `CINEMA_4K`, `CINEMA_4K_SQUARE`, `memory::admit_export`, `validate_timeline`):
  - Pre-validates timeline structure (`Header`/`End` bounds, `config_hash`, `AffinityProjection`, applied command book agreement, sequential `Draw.frame` indices, monotonic ticks and non-negative wall times, valid `Show`/`Place`/`Advance` fractions, and `validate_v2_style` gating of `V2-16` styles) and runs honest FL-043 peak-memory admission (world + peak observers at target Cinema resolution + PNG `flife_cli::encoding_bytes(size, 1)` + NV12/y4m `video_scratch_bytes(size)`) BEFORE creating the export directory or writing any bytes on disk (`INV-15`; explicit `BudgetExhausted` on tight budgets).
  - Supports exact integer-tick simulation-time sampling (`plan_simulation_samples`, 0 dropped / 0 repeated video slots, optional torus-aware smoothstep `CameraPath` keyframes, with live-capture camera override re-placing the rendered view on each `Draw`), constant video clock rates via `--export-fps` (defaulting to `[presentation] frames_per_second`, supporting e.g. 30 and 60 fps `F60:1` y4m), 1080p (`1920×1080 @ 1x`), 4K UHD (`3840×2160 @ 2x`), and 4K Square (`2160×2160 @ 2x`, `4k-square` / `2160x2160`) overrides (`--export-size`, `--export-every-ticks`, `--export-camera`), V2-16 visual mapping propagation, crash-synced `manifest.json` durability, `Record::Export` stdout reporting (`mode`, `sample_every_ticks`, `admitted_peak_bytes`), and backward-compatible manifest provenance fields (`model`, `v2_features`, `v2_visual_mappings`, `from`, `sample_every_ticks`, `camera_keys`, `color_mappings`, `field_mappings`, `admitted_peak_bytes`, and per-frame `sim_seconds`/`mapping`/`field_mapping`/`camera_center`/`camera_zoom`).
  - A simulation-time frame carries no recorded `Overlay`: that text is the live session's readout at its own ticks
    and speeds (a frame of tick 1,280 read `running · tick 1,271 · 34.4 ticks/s`), so it would misstate the sampled
    frame; a live capture still draws it (`tests/cinema_overlay.rs`, found in FL-024's G5 review).
  - Kept-session shutdown (`keep::close`, `session.rs`): explicitly drops `Checkpoints` (releasing the chunk-store writer lock) immediately after `drain(...)` before suspending the session or awaiting watcher teardown.


## Selected-genome cloning regression coverage (FL-022)

The new tests exercise the existing input and session interfaces:

- `tests/brush.rs::cloning_previews_the_selected_donor_count_and_external_endowment` checks a
  hand-computed destination cell and rectangle at three display densities, the stable donor, count,
  endowment, adding outline, absent selection and letterbox refusal.
- `tests/brush.rs::a_paused_studio_session_clones_the_donor_and_reports_absence` drives the real session
  thread and compares its receipts and final world against direct `IntroduceClones` interventions;
  `closing_with_a_pending_clone_stroke_leaves_the_world_unchanged` checks the existing close path.
- `tests/controls.rs::k_arms_cloning_and_captures_its_independent_count` checks native key rules, count
  bounds and independence, click-time settings, disarming, panning and lost pointer capture.
- `tests/overlay.rs` includes exact clone-preview text and the new brush in the existing exhaustive
  widest-overlay budget test. The binary's payload test preserves a donor of `u64::MAX`.
- `tests/offscreen.rs::cloning_uses_the_selection_at_each_click_and_the_existing_command_path`
  checks selection and cloning in one input batch, a later selection and count change, the submitted
  donor, application, and the final direct-world digest. It requires Metal and returns early without it.

These tests were added and source-reviewed, but were not executed in the implementation session because
the executor was unavailable. No native-window, Metal, HUD-budget or behavioral qualification is claimed
for this increment.
