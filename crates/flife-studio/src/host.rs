//! The native Studio host: one window, one world, one frame at a time
//! (plan §13.6).
//!
//! [`Studio`] lives on the process main thread. Each [`Studio::frame`]:
//!
//! 1. drains the window's typed input (pointer, buttons, scroll, keys,
//!    modifiers, focus, capture loss, resize) through [`Controls`];
//! 2. offers the intents that makes to the session thread without
//!    blocking, and drains what the session reports;
//! 3. refits the viewport and camera when the content area changed;
//! 4. applies the camera moves the input made, in order (zoom about the
//!    pointer, pan, reset), and picks under a click through the view as it
//!    was at that click, among the shown epoch's organisms (FL-020); a
//!    pick that selects an organism offers the session an
//!    [`Intent::Inspect`] for it (FL-021), answered later as a
//!    [`Status::Inspected`], and the W key offers an
//!    [`Intent::DumpWeights`] for whatever is then selected, answered as a
//!    [`Status::Weights`];
//! 5. leases the newest render epoch, if newer than the one shown, and
//!    shows it one committed state late: its organisms move from where the
//!    previous epoch had them, over about the interval at which epochs
//!    arrive while the world runs, or [`MOTION_MAX`](crate::MOTION_MAX) for a step while
//!    paused ([`Pacer`]), and the selection stays only if that epoch still
//!    has its identity; after a style key or a camera move it lowers the
//!    pair again, so the change shows while paused too, and otherwise
//!    advances the motion; while the T key has the camera track the
//!    selected organism (plan §14.3), it then centres the view on where
//!    this frame draws that organism and places the pair again there;
//! 6. renders the cloud with FrankenManim's Metal 3D route straight into
//!    the window's drawable, with no pixel readback.
//!
//! An offscreen Studio ([`Surface::Offscreen`]) has no window: its input
//! is what [`Studio::post_input`] posts, the first frame reporting the
//! surface's geometry and focus as a window's first poll does, and step 6
//! renders through the same Metal 3D route to the route's RGBA8 surface and
//! reads it back ([`Studio::last_frame`]). Every other step is the same.
//!
//! The viewer holds the epoch shown and, while the display moves towards
//! it, the one before: [`DISPLAY_PAIR`] leases. At rest only the shown one
//! is held, so the publisher has every other slot.
//!
//! The world is only ever read through epochs, which are projections of
//! committed worlds: a selection is validated against the newest one by
//! identity, never by storage slot. Nothing on this thread waits for a
//! tick, a command or the session's lanes.
//!
//! With [`StudioOptions::run`] the session is kept in a run directory
//! ([`crate::keep`], FL-024): refused before any surface opens when the
//! directory holds anything, its checkpoint charged with the observers,
//! and the session opened through the run's command journal.
//! [`Studio::resume`] opens a kept run again where it stopped: the newest
//! checkpoint that restores, the journal replayed past it, kept on in the
//! same directory.

use flife_backend_metal::ControllerChoice;
use flife_cli::{CheckpointAdmission, CheckpointAt, Checkpoints, Recovered, SkippedCheckpoint};
use flife_core::canonical::Sha256Digest;
use flife_core::ids::{OrganismId, SessionId};
use flife_core::memory::MemoryAdmission;
use flife_core::{CoreError, Tick, V2Feature, ValidatedConfig};
use flife_engine::{CPU_REFERENCE, Followed, World};
use flife_manim::{HUD_TEXT_POINTS, HudFont, Motion, Style, Viewport, WorldView, hex_rgb, linear};
use flife_render::{DISPLAY_PAIR, Epoch, Feed, Lease, Prior, Viewer};
use flife_runtime::{CommandBook, SessionClosed, SessionConfig};
use fmn_frame::FrameBuffer;
use fmn_render::ThreeDJob;
use fmn_render::metal::{
    INPUT_QUEUE_CAPACITY, InputEvent, MetalRenderer, MetalReport, NativePreviewRenderer,
    PixelDensity, PreparedThreeDFrame, PresentOutcome, PresentationState, SurfaceMetrics,
    ThreeDPipeline,
};
use serde::Serialize;
use std::collections::VecDeque;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::keep::Keeping;

use crate::timeline::{Exact, TIMELINE_SCHEMA, TimelineCheckpoint, TimelineRecord, TimelineStart};
use crate::{
    Brush, BrushSettings, CameraMove, Controls, Disk, Intent, MeasurePreview, Pacer, Preview,
    SessionThread, SourceEditor, Status, Stroke, Supplies, brush, material_for, measure,
    source_displacement,
};

/// The session a Studio opens.
pub const STUDIO_SESSION: SessionId = SessionId::new(1);

/// How far from a click, in logical points, an organism is picked at least:
/// a click on a dot drawn wider than this picks too (`WorldView::pick_in`).
pub const PICK_RADIUS_POINTS: f64 = 8.0;

/// How the window opens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StudioOptions {
    /// The window title.
    pub title: String,
    /// The content area in logical points; `None` for `[presentation]`'s
    /// width and height.
    pub size: Option<[u32; 2]>,
    /// Whether the user may resize the window.
    pub resizable: bool,
    /// Threads for the world's field and organism phases, replacing
    /// `[execution] cpu_workers`; no result depends on it.
    pub cpu_workers: Option<NonZeroUsize>,
    /// Whether the world starts running when the window opens, as if Space
    /// had been pressed.
    pub run_on_open: bool,
    /// Where due controllers are evaluated. No result depends on it.
    pub controllers: ControllerChoice,
    /// The style the window opens in; keys change it later.
    pub style: Style,
    /// Where frames go: a native window, or offscreen.
    pub surface: Surface,
    /// Whether to record the presentation timeline (FL-023): every change a
    /// frame makes to the view and every frame drawn, as
    /// [`TimelineRecord`]s, from [`Studio::take_recorded`].
    pub record: bool,
    /// A run directory to keep the session in (FL-024, [`crate::Keeping`]):
    /// absent or empty when the Studio opens. `None` keeps nothing.
    pub run: Option<PathBuf>,
}

/// Where a Studio's frames go.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Surface {
    /// A native window on the process main thread: input from AppKit,
    /// frames presented to its drawable at the screen's density.
    #[default]
    Window,
    /// No window, on any thread (FL-024's frame study): `size` points at
    /// `scale` device pixels a point, input posted with
    /// [`Studio::post_input`], each frame rendered through the same Metal
    /// route and read back. The window options (`title`, `resizable`) are
    /// unused.
    Offscreen {
        /// Device pixels a point, as a screen's backing scale.
        scale: NonZeroU32,
    },
}

impl Default for StudioOptions {
    fn default() -> Self {
        Self {
            title: "FrankenLife Studio".into(),
            size: None,
            resizable: true,
            cpu_workers: None,
            run_on_open: false,
            controllers: ControllerChoice::Auto,
            style: Style::default(),
            surface: Surface::Window,
            record: false,
            run: None,
        }
    }
}

/// What one frame did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    /// The window's state after draining its events.
    pub state: PresentationState,
    /// Host time just after this call drained the native or offscreen input queue.
    pub input_drained_at: Instant,
    /// Typed input events drained.
    pub events: usize,
    /// Intents the session accepted into its lane.
    pub intents: usize,
    /// Intents refused because the lane was full or gone.
    pub refused: usize,
    /// Statuses drained from the session.
    pub statuses: usize,
    /// Whether the viewport was refitted to a new content area.
    pub refitted: bool,
    /// Whether a newer epoch was lowered.
    pub new_epoch: bool,
    /// Whether a style key changed the style this frame.
    pub restyled: bool,
    /// Whether a camera move changed the view this frame.
    pub moved: bool,
    /// Whether the view moved to keep the tracked organism centred this
    /// frame (plan §14.3).
    pub tracked: bool,
    /// Whether the camera tracks the selected organism after this frame.
    pub tracking: bool,
    /// The line of descent the selection passed along this frame (plan
    /// §2.2): while tracking, the shown epoch's line from the organism a
    /// click selected had passed to an heir it draws, which is now
    /// selected and tracked.
    pub handed: Option<Followed>,
    /// The epoch shown: the newest lowered, which the display has reached
    /// unless it is still moving towards it.
    pub shown: Option<Prior>,
    /// The display's motion towards the shown epoch; `None` at rest.
    pub motion: Option<Motion>,
    /// The selected organism, which the epoch on screen has.
    pub selected: Option<OrganismId>,
    /// The world point under the pointer.
    pub hover: Option<[f64; 2]>,
    /// The armed brush, if any (FL-022).
    pub brush: Option<Brush>,
    /// While a brush is armed, what a click at the pointer would do now
    /// (plan §14.3): the stroke the click would make through the view as
    /// this frame left it ([`brush::preview`]); while the removal brush's
    /// disk is being drawn, what a release there would apply
    /// ([`brush::drawing`]).
    pub preview: Option<Preview>,
    /// While the measuring tool is armed, what it shows (plan §14.3's
    /// temporary measurement region): the disk placed, or what a click or a
    /// release at the pointer would measure ([`measure::preview`]).
    pub measuring: Option<MeasurePreview>,
    /// The presentation outcome; `None` when the window was occluded or
    /// closed and nothing was rendered, and offscreen.
    ///
    /// This and [`Frame::drawn`], [`Frame::prepare`] and [`Frame::device`]
    /// are the frame this call completed: its own, or, in a pipelined Studio
    /// ([`Studio::set_pipelined`]), the one the call before submitted.
    pub outcome: Option<PresentOutcome>,
    /// Whether the frame was drawn: presented to the window's drawable, or
    /// rendered offscreen.
    pub drawn: bool,
    /// Host time when presentation or offscreen readback returned successfully.
    /// In pipelined mode this belongs to the previous submission.
    pub drawn_at: Option<Instant>,
    /// A rendered frame's host time deriving FrankenManim's Metal tables
    /// from the view's job (`MetalReport::prepare`), when the route timed
    /// it; `None` when nothing was rendered.
    pub prepare: Option<Duration>,
    /// A rendered frame's device time for its 3D raster kernel and bloom
    /// (`MetalReport::device_seconds`), when the route measured it; `None`
    /// when nothing was rendered.
    pub device: Option<Duration>,
}

/// A rendered frame's derivation and device times, as its Metal report
/// gives them ([`Frame::prepare`], [`Frame::device`]).
fn route_times(metal: &MetalReport) -> (Option<Duration>, Option<Duration>) {
    let device = metal
        .device_seconds
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok());
    (metal.prepare, device)
}

/// Frame counts for the Studio's life.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameTally {
    /// Frames run.
    pub frames: u64,
    /// Frames presented to a drawable.
    pub presented: u64,
    /// Frames rendered offscreen and read back.
    pub rendered: u64,
    /// Frames skipped because the window was occluded.
    pub occluded: u64,
    /// Epochs lowered.
    pub epochs: u64,
    /// Viewport refits.
    pub refits: u64,
    /// Style changes.
    pub restyles: u64,
    /// Frames whose camera moves changed the view.
    pub camera_moves: u64,
    /// Frames whose view moved to keep the tracked organism centred.
    pub tracked: u64,
    /// Selections passed to an heir while tracking (plan §2.2).
    pub handoffs: u64,
    /// Clicks picked (an organism, or nothing).
    pub selections: u64,
    /// Brush clicks offered to the session as strokes (FL-022).
    pub strokes: u64,
    /// Brush clicks that made no stroke: in the letterbox margin, or the
    /// material brush with no selected organism's affinity known.
    pub unstroked: u64,
    /// Disks the measuring tool placed and offered to the session to
    /// measure (plan §14.3).
    pub measures: u64,
    /// Measuring clicks and drags that placed no disk: pressed in the
    /// letterbox margin, or a drag of no length.
    pub unmeasured: u64,
    /// Intents accepted.
    pub intents: u64,
    /// Intents refused.
    pub refused: u64,
    /// Bytes the Metal route copied to the device, over every frame rendered.
    pub upload_bytes: u64,
    /// The most bytes one frame copied to the device.
    pub peak_upload_bytes: u64,
    /// Frame-pixel bytes copied back to the host, over every frame rendered
    /// (none for frames presented to the window's drawable).
    pub readback_bytes: u64,
}

impl FrameTally {
    /// Frames drawn: presented to a drawable or rendered offscreen.
    #[must_use]
    pub const fn drawn(&self) -> u64 {
        self.presented.saturating_add(self.rendered)
    }

    /// Count one rendered frame's copies, as its Metal report gives them.
    pub fn count_copies(&mut self, metal: &MetalReport) {
        let upload = u64::try_from(metal.upload_bytes).unwrap_or(u64::MAX);
        let readback = u64::try_from(metal.readback_bytes).unwrap_or(u64::MAX);
        self.upload_bytes = self.upload_bytes.saturating_add(upload);
        self.peak_upload_bytes = self.peak_upload_bytes.max(upload);
        self.readback_bytes = self.readback_bytes.saturating_add(readback);
    }
}

/// What a closed Studio leaves.
#[derive(Debug)]
pub struct StudioClosed {
    /// The session owner's committed world and command book.
    pub session: SessionClosed,
    /// Frame counts.
    pub frames: FrameTally,
    /// Typed input seen, by kind.
    pub input: crate::InputTally,
    /// Input the native queue dropped between polls.
    pub input_dropped: u64,
    /// The statuses the session reported that no frame took, those
    /// reported while it closed last: a run's end, a kept session's last
    /// checkpoints, the close.
    pub statuses: Vec<Status>,
}

/// The native Studio host.
#[derive(Debug)]
pub struct Studio {
    target: Target,
    session: SessionThread,
    feed: Feed,
    viewer: Viewer,
    /// The shown epoch.
    current: Lease,
    /// While the display moves: the epoch it moves from.
    prior: Option<Lease>,
    pacer: Pacer,
    view: WorldView,
    controls: Controls,
    events: Vec<InputEvent>,
    statuses: Vec<Status>,
    tally: FrameTally,
    window_closed: bool,
    /// Where due controllers are evaluated.
    controllers: String,
    /// The peak-memory admission it opened under (FL-043).
    memory: MemoryAdmission,
    /// Bytes reserved for the render feed's epoch ring, for live resize
    /// admission (FL-043).
    feed_bytes: u64,
    /// Last refused `(drawable, pixels_per_point.to_bits())` so one oversize
    /// resize emits one `Status::ResizeRefused` instead of repeating every
    /// frame (FL-043).
    refused_resize: Option<([u32; 2], u64)>,
    /// The run directory the session is kept in (FL-024).
    keeping: Option<Keeping>,
    /// Newest checkpoint published or recovered for the kept run directory,
    /// tracked across `take_statuses()` drains so `Studio::close` writes an
    /// accurate Appendix B.1 `manifest.json`.
    last_checkpoint: Option<(CheckpointAt, Option<String>)>,
    /// Whether checkpointing failed (`Status::Unkept`) during this session.
    unkept: bool,
    /// The last inspected organism and the material it converts best
    /// (FL-022): the material brush's composition while it is selected.
    material: Option<(OrganismId, Option<[f64; flife_engine::MATERIAL_CHANNELS]>)>,
    /// `population.initial_energy`: each introduced organism's endowment.
    founder_energy: f64,
    /// One source's bounded inspection and explicit power/chemistry draft.
    sources: SourceEditor,
    /// The overlay's font (FL-024).
    font: HudFont,
    /// The text drawn over the world.
    overlay: String,
    /// Its swatches' sRGB colours, in order (FL-019's key).
    swatches: Vec<[u8; 3]>,
    /// The timeline recorded since it was last taken, while recording
    /// (FL-023).
    recorded: Option<Vec<TimelineRecord>>,
    /// When it opened: the timeline's presentation clock.
    opened: Instant,
    /// Whether the camera tracks the selected organism (plan §14.3).
    tracking: bool,
    /// The organism a click selected, whose line of descent the session
    /// was asked to follow (plan §2.2): while tracking, an epoch whose line
    /// from it names an heir passes the selection on.
    following: Option<OrganismId>,
    /// The disk the measuring tool placed, while it is armed (plan §14.3).
    measure: Option<Disk>,
    /// What [`Studio::resume`] recovered.
    resumed: Option<Resumed>,
    /// Whether a frame is drawn on the device while the next is prepared
    /// (FL-034, [`Studio::set_pipelined`]).
    pipelined: bool,
    /// The frame submitted to the device and not yet presented or read
    /// back, while pipelined.
    in_flight: Option<InFlight>,
    /// The triangle rows the last pipelined frame left, for the next to
    /// write over.
    rows: Rows,
}

/// A frame's triangle rows, kept for the next (FL-034); debug-printed as
/// their size, not their tens of millions of values.
#[derive(Default)]
struct Rows(Vec<f32>);

impl std::fmt::Debug for Rows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Rows({} bytes)", self.0.capacity() * size_of::<f32>())
    }
}

/// A frame submitted to the device and not yet presented or read back
/// (FL-034), or one drawn just now: what its `Draw` record needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InFlight {
    /// Its index among the frames drawn, should it be drawn.
    frame: u64,
    /// The shown epoch's tick.
    tick: u64,
    /// Where its `Draw` record goes in the timeline being recorded: after
    /// the records of the frame that prepared it.
    at: usize,
}

/// What completing a frame did: presenting it to the window, or reading it
/// back offscreen ([`Frame`]'s fields of the same names, and
/// [`Studio::drain`]).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FrameDraw {
    /// The presentation outcome; `None` offscreen.
    pub outcome: Option<PresentOutcome>,
    /// Whether the frame was drawn: presented to the window's drawable, or
    /// rendered offscreen.
    pub drawn: bool,
    /// Host time when this presentation or offscreen readback returned successfully.
    pub drawn_at: Option<Instant>,
    /// Its host time deriving FrankenManim's Metal tables
    /// (`MetalReport::prepare`).
    pub prepare: Option<Duration>,
    /// Its device time for its 3D raster kernel and bloom
    /// (`MetalReport::device_seconds`).
    pub device: Option<Duration>,
}

/// How a Studio's session is kept (FL-024).
enum Kept {
    /// In memory only.
    Not,
    /// In a new run directory.
    New(Keeping),
    /// In the run directory it was recovered from.
    Resumed(Box<ResumedKept>),
}

/// A recovered run, to open where it was kept.
struct ResumedKept {
    keeping: Keeping,
    limits: SessionConfig,
    book: CommandBook,
    checkpoints: Checkpoints,
    /// The checkpoint a recorded timeline replays from, and the pin's
    /// holder, pinned once the session opens.
    pin: Option<(u64, Sha256Digest)>,
}

/// The holder of the pin a resumed Studio's timeline keeps `checkpoint` of
/// `run_dir` with: its own, as no other timeline's is, so it names the
/// timeline that holds the checkpoint.
fn timeline_pin(run_dir: &str, checkpoint: CheckpointAt) -> Sha256Digest {
    let opened = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos());
    Sha256Digest::of(
        format!(
            "{TIMELINE_SCHEMA} pin {run_dir} {} {} {opened}",
            checkpoint.sequence,
            std::process::id()
        )
        .as_bytes(),
    )
}

impl Kept {
    /// The bytes a checkpoint is charged in the memory admission.
    const fn checkpoint_bytes(&self) -> u64 {
        match self {
            Self::Not => 0,
            Self::New(keeping) => keeping.checkpoint_bytes(),
            Self::Resumed(resumed) => resumed.keeping.checkpoint_bytes(),
        }
    }
}

/// What [`Studio::resume`] recovered (FL-024).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Resumed {
    /// The checkpoint the run resumed from; `None` for the founding world.
    pub checkpoint: Option<CheckpointAt>,
    /// Newer checkpoints passed over, newest first.
    pub skipped: Vec<SkippedCheckpoint>,
    /// The committed tick the session opened at: the checkpoint's, or later
    /// once the command journal replayed past it.
    pub tick: u64,
}

impl Studio {
    /// Found `config`'s world, open its session on a session thread and a
    /// native window on this thread (or an offscreen surface), and show the
    /// founding epoch.
    ///
    /// # Errors
    /// - [`CoreError::MissingCapability`] for a window off the process main
    ///   thread or without a window server, without Metal, or when the
    ///   session thread cannot start.
    /// - [`CoreError::NumericalInvalid`] for an offscreen surface too large
    ///   to address.
    /// - The founding, session and view errors of [`World::found`],
    ///   [`flife_runtime::open`] and [`WorldView::new`].
    /// - [`CoreError::BudgetExhausted`] when the world and its observers do
    ///   not fit `maximum_total_bytes` ([`crate::memory::admit`]).
    /// - With [`StudioOptions::run`], before any surface opens:
    ///   [`Keeping::new`]'s refusals; then [`Keeping::open`]'s errors.
    pub fn open(config: &ValidatedConfig, options: &StudioOptions) -> Result<Self, CoreError> {
        let kept = match &options.run {
            Some(run) => Kept::New(Keeping::new(run.clone(), config)?),
            None => Kept::Not,
        };
        // The founders are made on the session's workers (FL-034).
        Self::open_on(config, options, kept, || {
            flife_cli::found_on(config, options.cpu_workers)
        })
    }

    /// Resume the run kept in `run_dir` (FL-024; `flife-studio --resume`),
    /// as `flife resume` does: the configuration and session the directory
    /// records, the newest checkpoint that loads and restores (the founding
    /// world when none does), and the session opened through the run's
    /// command journal, which replays what it holds past that checkpoint.
    /// It is kept on in `run_dir`, its checkpoints continuing the run's,
    /// and its ancestry traced from the tick it opens at. Otherwise it
    /// opens as [`Studio::open`] does; [`Studio::resumed`] says what it
    /// recovered.
    ///
    /// Recording ([`StudioOptions::record`]), the timeline's header names
    /// where the session started ([`TimelineStart`]): the run directory,
    /// the checkpoint restored and the tick opened at, so its replay
    /// restores that checkpoint (FL-023). The checkpoint is pinned for the
    /// timeline once the session opens, so retention keeps it while the
    /// configuration preserves pins (`persistence.preserve_pinned_discoveries`,
    /// the default); nothing unpins it.
    ///
    /// # Errors
    /// - [`CoreError::StateConflict`], before anything is read, with
    ///   [`StudioOptions::run`] (the run is kept where it is).
    /// - Before any surface opens, [`flife_cli::recover`]'s: not a run
    ///   directory, another configuration, a branch none of whose
    ///   checkpoints restores, the store's and the catalog's errors; and,
    ///   recording, [`CoreError::StorageFailed`] for a run directory whose
    ///   absolute path cannot be read.
    /// - Then as [`Studio::open`], and [`flife_cli::open_session`]'s; and,
    ///   recording, [`Checkpoints::pin`]'s.
    pub fn resume(run_dir: impl Into<PathBuf>, options: &StudioOptions) -> Result<Self, CoreError> {
        if options.run.is_some() {
            return Err(CoreError::StateConflict {
                operation: "resume a studio run",
                detail: "a resumed run is kept where it is, not in another run directory".into(),
            });
        }
        let run_dir = run_dir.into();
        let Recovered {
            config,
            limits,
            checkpoints,
            world,
            book,
            from,
            skipped,
        } = flife_cli::recover(&run_dir, |_| {})?;
        let restored_sha256 = checkpoints.last_sha256().map(|digest| digest.to_hex());
        // Recording, the timeline names the run directory absolutely and
        // the checkpoint by its verified contents and the pin that keeps it.
        let recording = if options.record {
            let absolute =
                std::fs::canonicalize(&run_dir).map_err(|error| CoreError::StorageFailed {
                    operation: "resolve the run directory",
                    path: run_dir.display().to_string(),
                    reason: error.to_string(),
                })?;
            let absolute = absolute.display().to_string();
            let pin = from.map(|checkpoint| (checkpoint, timeline_pin(&absolute, checkpoint)));
            Some((absolute, pin))
        } else {
            None
        };
        let keeping = Keeping::recovered(run_dir, &config, checkpoints.admission().clone());
        let kept = Kept::Resumed(Box::new(ResumedKept {
            keeping,
            limits,
            book,
            checkpoints,
            pin: recording
                .as_ref()
                .and_then(|(_, pin)| pin.map(|(checkpoint, holder)| (checkpoint.sequence, holder))),
        }));
        let mut studio = Self::open_on(&config, options, kept, move || Ok(world))?;
        let tick = studio.current.tick().get();
        if let Some((run_dir, pin)) = recording
            && let Some(TimelineRecord::Header { from, .. }) = studio
                .recorded
                .as_mut()
                .and_then(|recorded| recorded.first_mut())
        {
            *from = Some(TimelineStart {
                run_dir,
                checkpoint: pin.map(|(checkpoint, holder)| TimelineCheckpoint {
                    sequence: checkpoint.sequence,
                    tick: checkpoint.tick,
                    pin: holder.to_hex(),
                    sha256: restored_sha256.clone(),
                }),
                tick,
            });
        }
        studio.last_checkpoint = from.map(|checkpoint| (checkpoint, restored_sha256));
        studio.resumed = Some(Resumed {
            checkpoint: from,
            skipped,
            tick,
        });
        Ok(studio)
    }

    /// Open on the world `found` gives, kept as `kept` says.
    fn open_on(
        config: &ValidatedConfig,
        options: &StudioOptions,
        kept: Kept,
        found: impl FnOnce() -> Result<World, CoreError>,
    ) -> Result<Self, CoreError> {
        crate::timeline::validate_v2_style(config, options.style)?;
        let model = config.config();
        let background =
            hex_rgb(&model.presentation.background).ok_or_else(|| CoreError::NumericalInvalid {
                quantity: "presentation background",
                detail: format!("`{}` is not #rrggbb", model.presentation.background),
            })?;
        let [width, height] = options
            .size
            .unwrap_or([model.presentation.width, model.presentation.height]);
        // The surface first: without one there is nothing to run for.
        let target = match options.surface {
            Surface::Window => {
                let mut preview = NativePreviewRenderer::new(width, height, options.title.clone())
                    .map_err(|error| missing(format!("a native Metal preview window: {error}")))?;
                preview
                    .set_resizable(options.resizable)
                    .map_err(|error| missing(format!("a resizable preview window: {error}")))?;
                // One drawable pixel per device pixel: the window keeps its
                // size in points and each frame is drawn at the screen's
                // density.
                preview
                    .set_pixel_density(PixelDensity::Backing)
                    .map_err(|error| {
                        missing(format!("a preview window at screen density: {error}"))
                    })?;
                Target::Window(preview)
            }
            Surface::Offscreen { scale } => {
                Target::Offscreen(Offscreen::new([width, height], scale)?)
            }
        };
        let mut world = found()?;
        if let Some(workers) = options.cpu_workers {
            world.set_cpu_workers(workers)?;
        }
        // The inspector's descendants (FL-021): traced from the founding (a
        // resumed run's from the tick it opens at), so every birth since
        // counts, and its room is reserved before the memory admission
        // charges the world's state.
        world.trace_ancestry()?;
        // The observers are admitted before the backend (FL-043): the view
        // is made now, for the founding state, and the backend holds what
        // the budget leaves. Frames are drawn at the window's drawable.
        let founding = Epoch::standalone(&world)?;
        let mut view = studio_view(
            config,
            &founding,
            [width, height],
            options.style,
            background,
        )?;
        let font = HudFont::bundled()?;
        let initial_metrics = target
            .surface_metrics()
            .ok()
            .filter(|metrics| metrics.drawable_width > 0 && metrics.drawable_height > 0);
        let backing_scale = initial_metrics
            .map(|metrics| metrics.backing_scale)
            .filter(|scale| scale.is_finite() && *scale > 0.0)
            .unwrap_or(1.0);
        // Native windows set `PixelDensity::Backing` above, so frame 1 will
        // refit to `metrics.backing_size()` (e.g. 2x Retina backing pixels),
        // even though `drawable_width`/`drawable_height` may still report 1x
        // logical dimensions until the first frame presents.
        let drawable = initial_metrics.map_or([width, height], |metrics| {
            metrics
                .backing_size()
                .unwrap_or([metrics.drawable_width, metrics.drawable_height])
        });
        let feed_bytes = founding
            .reserved_bytes()
            .saturating_mul(u64::from(model.execution.render_queue_capacity));
        let mut memory = crate::memory::admit_kept_at(
            &world,
            options.controllers,
            &founding,
            &view,
            drawable,
            backing_scale,
            kept.checkpoint_bytes(),
        )?;
        if matches!(options.surface, Surface::Window) && options.resizable {
            crate::memory::reserve_resize_headroom(
                &mut memory,
                feed_bytes,
                &view,
                drawable,
                backing_scale,
            );
        }
        drop(founding);
        flife_cli::run::install(&mut world, options.controllers, memory.backend)?;
        let controllers = world
            .controller_report()
            .backend
            .clone()
            .unwrap_or_else(|| CPU_REFERENCE.to_owned());
        let (owner, handle, checkpoints, keeping) = match kept {
            Kept::Not => {
                let (owner, handle) = flife_runtime::open(world, config, STUDIO_SESSION)?;
                (owner, handle, None, None)
            }
            Kept::New(keeping) => {
                let (owner, handle, checkpoints) = keeping.open(world, config, STUDIO_SESSION)?;
                (owner, handle, Some(checkpoints), Some(keeping))
            }
            Kept::Resumed(resumed) => {
                let ResumedKept {
                    keeping,
                    limits,
                    book,
                    mut checkpoints,
                    pin,
                } = *resumed;
                let (owner, handle) =
                    flife_cli::open_session(world, book, limits, keeping.run_dir())?;
                if let Some((sequence, holder)) = pin {
                    checkpoints.pin(sequence, &holder)?;
                }
                (owner, handle, Some(checkpoints), Some(keeping))
            }
        };
        let feed = handle.feed();
        // The shown epoch and, while the display moves, its prior.
        let viewer = feed.viewer(DISPLAY_PAIR)?;
        let founding = viewer.latest()?;
        view.show(&founding)?;
        let mut pacer = Pacer::new();
        pacer.arrive(Instant::now());
        let session = SessionThread::spawn_kept(owner, handle, checkpoints)?;
        let mut events = Vec::new();
        events
            .try_reserve_exact(INPUT_QUEUE_CAPACITY)
            .map_err(|_| CoreError::AllocationFailed {
                buffer: "studio input events",
                bytes: u64::try_from(INPUT_QUEUE_CAPACITY * size_of::<InputEvent>())
                    .unwrap_or(u64::MAX),
            })?;
        if options.run_on_open {
            session.send(Intent::Resume)?;
        }
        let mut controls = Controls::new();
        controls.set_style(options.style);
        controls.set_v2_visual_enabled(config.is_v2_feature_enabled(V2Feature::V2VisualMappings));
        controls.set_trail_enabled(config.is_v2_feature_enabled(V2Feature::DualCarrierTrails));
        controls.reserve_moves(INPUT_QUEUE_CAPACITY)?;
        Ok(Self {
            target,
            session,
            feed,
            viewer,
            current: founding,
            prior: None,
            pacer,
            view,
            controls,
            events,
            statuses: Vec::new(),
            tally: FrameTally::default(),
            window_closed: false,
            controllers,
            memory,
            feed_bytes,
            refused_resize: None,
            keeping,
            last_checkpoint: None,
            unkept: false,
            material: None,
            founder_energy: model.population.initial_energy,
            sources: SourceEditor::new(model.sources.count, model.sources.power_per_source),
            font,
            overlay: String::new(),
            swatches: Vec::new(),
            recorded: options.record.then(|| {
                vec![TimelineRecord::header(
                    config,
                    [width, height],
                    options.style,
                )]
            }),
            opened: Instant::now(),
            tracking: false,
            following: None,
            measure: None,
            resumed: None,
            pipelined: false,
            in_flight: None,
            rows: Rows::default(),
        })
    }

    /// The timeline recorded since the last call, in order: empty unless
    /// [`StudioOptions::record`] is set. The first call's first record is
    /// the header; the caller adds the session's statuses
    /// ([`TimelineRecord::status`]) and, once closed, its end
    /// ([`TimelineRecord::end`]).
    pub fn take_recorded(&mut self) -> Vec<TimelineRecord> {
        // The frame in flight was submitted after every record taken: its
        // `Draw` goes before those that follow.
        if let Some(flight) = &mut self.in_flight {
            flight.at = 0;
        }
        self.recorded
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// Note `record` on the timeline while recording.
    fn note(&mut self, record: impl FnOnce() -> TimelineRecord) {
        if let Some(recorded) = &mut self.recorded {
            recorded.push(record());
        }
    }

    /// Draw `text` over the world from the next frame (FL-024's metric
    /// overlay; [`crate::overlay_text`] composes the Studio's): lines in
    /// IBM Plex Sans at [`HUD_TEXT_POINTS`] on the window's screen, over a
    /// dark plate in the drawable's top-left corner, each
    /// [`flife_manim::HUD_SWATCH`] in the next of `swatches` (sRGB; the
    /// colour key's, FL-019). An empty text draws nothing; the same text and
    /// swatches again do nothing.
    ///
    /// # Errors
    /// As [`HudFont::text_with_swatches`] and [`WorldView::set_overlay`];
    /// the overlay is unchanged on error.
    pub fn set_overlay(&mut self, text: &str, swatches: &[[u8; 3]]) -> Result<(), CoreError> {
        if text == self.overlay && swatches == self.swatches.as_slice() {
            return Ok(());
        }
        self.lay_out_overlay(text, swatches)?;
        text.clone_into(&mut self.overlay);
        swatches.clone_into(&mut self.swatches);
        Ok(())
    }

    /// The text drawn over the world.
    #[must_use]
    pub fn overlay(&self) -> &str {
        &self.overlay
    }

    /// Ask the session about the selected organism again (FL-021): its
    /// snapshot at the committed boundary arrives as a
    /// [`Status::Inspected`], as a selection's does. The Studio's binary
    /// refreshes the overlay's inspector panel this way, once a second while
    /// the world runs. `false` when nothing is selected or shown, or when
    /// the session refused it (counted as refused).
    pub fn inspect_selected(&mut self) -> bool {
        let (Some(organism), Some(shown)) = (self.view.selected(), self.view.shown()) else {
            return false;
        };
        let intent = Intent::Inspect {
            organism,
            seen: shown.tick,
        };
        if self.session.send(intent).is_ok() {
            self.tally.intents += 1;
            true
        } else {
            self.tally.refused += 1;
            self.controls.refused(intent);
            false
        }
    }

    fn lay_out_overlay(&mut self, text: &str, swatches: &[[u8; 3]]) -> Result<(), CoreError> {
        lay_out_overlay(&mut self.view, &self.font, text, swatches)?;
        self.note(|| TimelineRecord::Overlay {
            text: text.to_owned(),
            swatches: swatches.to_vec(),
        });
        Ok(())
    }

    /// Where due controllers are evaluated: a backend and device, or
    /// `cpu-reference`.
    #[must_use]
    pub fn controllers(&self) -> &str {
        &self.controllers
    }

    /// The peak-memory admission the Studio opened under (FL-043).
    #[must_use]
    pub const fn memory(&self) -> &MemoryAdmission {
        &self.memory
    }

    /// What [`Studio::resume`] recovered; `None` for a Studio that
    /// [`Studio::open`] founded.
    #[must_use]
    pub const fn resumed(&self) -> Option<&Resumed> {
        self.resumed.as_ref()
    }

    /// The run directory the session is kept in and its checkpoint
    /// admission (FL-024); `None` when nothing is kept.
    #[must_use]
    pub fn kept(&self) -> Option<(&Path, &CheckpointAdmission)> {
        self.keeping
            .as_ref()
            .map(|keeping| (keeping.run_dir(), keeping.admission()))
    }

    /// What the brushes draw on now: the selected organism's material,
    /// once its inspection has answered, its stable donor identity, a
    /// founder's endowment, and `settings`.
    fn supplies(&self, settings: BrushSettings) -> Supplies {
        Supplies {
            material: self
                .material
                .filter(|(organism, _)| self.view.selected() == Some(*organism))
                .and_then(|(_, material)| material),
            donor: self.view.selected(),
            founder_energy: self.founder_energy,
            settings,
        }
    }

    /// Run one frame.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] when the window cannot be polled or a
    /// frame cannot be rendered, presented or read back, and the view's
    /// errors.
    pub fn frame(&mut self) -> Result<Frame, CoreError> {
        self.tally.frames += 1;
        self.events.clear();
        let previous_offscreen = match &self.target {
            Target::Offscreen(offscreen) => Some(offscreen.metrics),
            Target::Window(_) => None,
        };
        let state = self.target.poll_input(&mut self.events)?;
        let input_drained_at = Instant::now();
        let (mut intents, mut refused) = (0, 0);
        for event in &self.events {
            if let Some(intent) = self.controls.apply(event) {
                match self.session.send(intent) {
                    Ok(()) => intents += 1,
                    Err(_) => {
                        refused += 1;
                        self.controls.refused(intent);
                    }
                }
            }
        }
        self.tally.intents += intents as u64;
        self.tally.refused += refused as u64;
        if state == PresentationState::Closed {
            self.window_closed = true;
        }

        let before = self.statuses.len();
        for status in self.session.statuses() {
            self.controls.follow(&status);
            match &status {
                Status::Inspected {
                    organism,
                    snapshot: Some(snapshot),
                    ..
                } => {
                    self.material = Some((*organism, snapshot_material(snapshot)));
                }
                Status::SourceInspected {
                    source, snapshot, ..
                } => {
                    self.sources.receive(*source, snapshot.as_deref().copied());
                }
                Status::Refused {
                    intent: Intent::InspectSource { source, .. },
                    ..
                } => self.sources.refused(*source),
                Status::Finished { .. } if self.controls.brush() == Some(Brush::Source) => {
                    self.sources.refresh();
                }
                Status::Checkpointed {
                    tick,
                    sequence,
                    sha256,
                    ..
                } => {
                    record_checkpoint(&mut self.last_checkpoint, *tick, *sequence, sha256.clone());
                }
                Status::Unkept { .. } => {
                    self.unkept = true;
                }
                _ => {}
            }
            self.statuses.push(status);
        }
        let statuses = self.statuses.len() - before;

        let style = self.controls.style();
        let restyled = style != self.view.style();
        if restyled {
            self.view.set_style(style);
            self.tally.restyles += 1;
            self.note(|| TimelineRecord::Style {
                style: style.into(),
            });
        }

        let current_drawable = self.view.viewport().drawable();
        let current_scale = self.view.viewport().pixels_per_point();
        let desired_drawable = self.controls.drawable_size().unwrap_or(current_drawable);
        let desired_scale = match self.controls.metrics() {
            Some(metrics) if metrics.backing_scale.is_finite() && metrics.backing_scale > 0.0 => {
                metrics.backing_scale
            }
            _ => current_scale,
        };
        let wants_geometry = desired_drawable != current_drawable
            || desired_scale.to_bits() != current_scale.to_bits();
        let (resized, redensed) = if wants_geometry {
            match crate::memory::admit_resize(
                &self.memory,
                self.feed_bytes,
                &self.view,
                desired_drawable,
                desired_scale,
            ) {
                Ok(required) => {
                    self.refused_resize = None;
                    let (resized, redensed) =
                        self.view.refit_surface(desired_drawable, desired_scale)?;
                    if resized {
                        self.note(|| TimelineRecord::Resize {
                            drawable: desired_drawable,
                        });
                    }
                    if redensed {
                        self.note(|| TimelineRecord::Density {
                            pixels_per_point: Exact(desired_scale),
                        });
                    }
                    self.memory.render = required;
                    self.memory.peak_bytes = self
                        .memory
                        .fixed_bytes()
                        .saturating_add(self.memory.backend)
                        .max(self.memory.restoring_bytes());
                    (resized, redensed)
                }
                Err(CoreError::BudgetExhausted {
                    required,
                    available,
                    ..
                }) => {
                    if let (Target::Offscreen(offscreen), Some(previous)) =
                        (&mut self.target, previous_offscreen)
                    {
                        offscreen.metrics = previous;
                        self.controls.set_metrics(previous);
                    }
                    let key = (desired_drawable, desired_scale.to_bits());
                    if self.refused_resize != Some(key) {
                        self.refused_resize = Some(key);
                        self.tally.refused += 1;
                        self.statuses.push(Status::ResizeRefused {
                            drawable: desired_drawable,
                            pixels_per_point: desired_scale,
                            required,
                            available,
                        });
                    }
                    (false, false)
                }
                Err(error) => return Err(error),
            }
        } else {
            if self
                .events
                .iter()
                .any(|event| matches!(event, InputEvent::Resized(_)))
            {
                self.refused_resize = None;
            }
            (false, false)
        };
        if redensed && !self.overlay.is_empty() {
            // The text keeps its size in points on the new screen.
            let text = std::mem::take(&mut self.overlay);
            let swatches = std::mem::take(&mut self.swatches);
            let laid = self.lay_out_overlay(&text, &swatches);
            self.overlay = text;
            self.swatches = swatches;
            laid?;
        }
        let refitted = resized || redensed;
        if refitted {
            self.tally.refits += 1;
        }

        let logical = self
            .controls
            .metrics()
            .map(|metrics| [metrics.logical_width, metrics.logical_height]);
        let mut viewport = *self.view.viewport();
        let mut picked = None;
        let mut strokes = Vec::new();
        let mut measured = Vec::new();
        let mut weights = false;
        let mut supplies = self.supplies(BrushSettings::default());
        for change in self.controls.take_moves() {
            match change {
                CameraMove::Zoom { anchor, factor } => {
                    if let Some(at) = logical
                        .and_then(|size| viewport.logical_to_drawable([anchor.x, anchor.y], size))
                    {
                        viewport = viewport.zoomed_about(at, factor)?;
                    }
                }
                CameraMove::Pan { delta } => {
                    // The hand takes the camera back.
                    self.tracking = false;
                    if let Some(size) = logical
                        && let Some(per_point) = drawable_per_point(&viewport, size)
                    {
                        viewport =
                            viewport.panned([delta[0] * per_point[0], delta[1] * per_point[1]])?;
                    }
                }
                CameraMove::Reset => {
                    self.tracking = false;
                    viewport = viewport.refit();
                }
                CameraMove::Select { at } => {
                    if let Some(size) = logical
                        && let Some(per_point) = drawable_per_point(&viewport, size)
                        && let Some(point) = viewport.logical_to_drawable([at.x, at.y], size)
                    {
                        let radius = PICK_RADIUS_POINTS * per_point[0].min(per_point[1]);
                        picked = Some(self.view.pick_in(&viewport, point, radius));
                        // A later clone click in the same input batch uses
                        // this selection; a later selection cannot rewrite
                        // any stroke already made.
                        supplies.donor = picked.flatten();
                        supplies.material = self
                            .material
                            .filter(|(organism, _)| Some(*organism) == supplies.donor)
                            .and_then(|(_, material)| material);
                    }
                }
                // Through the view as it was at the click, as a selection,
                // with the amounts set then.
                CameraMove::Brush {
                    at,
                    brush: Brush::Source,
                    ..
                } => {
                    let on_world =
                        logical.and_then(|size| viewport.logical_to_world([at.x, at.y], size));
                    match on_world.and_then(|_| self.sources.stroke()) {
                        Some(stroke) => strokes.push(stroke),
                        None => self.tally.unstroked += 1,
                    }
                }
                CameraMove::Brush {
                    at,
                    brush,
                    settings,
                } => {
                    supplies.settings = settings;
                    match logical.and_then(|size| {
                        brush::stroke(
                            brush,
                            &viewport,
                            size,
                            self.current.field().cells(),
                            [at.x, at.y],
                            &supplies,
                        )
                    }) {
                        Some(stroke) => strokes.push(stroke),
                        None => self.tally.unstroked += 1,
                    }
                }
                CameraMove::Drawn {
                    center,
                    edge,
                    disposition,
                } => {
                    match logical.and_then(|size| {
                        brush::drawn(&viewport, size, [center.x, center.y], [edge.x, edge.y])
                            .map(|made| made.disposed(disposition))
                    }) {
                        Some(stroke) => strokes.push(stroke),
                        None => self.tally.unstroked += 1,
                    }
                }
                CameraMove::DrawnRegion {
                    center,
                    edge,
                    brush,
                    settings,
                } => {
                    supplies.settings = settings;
                    match logical.and_then(|size| {
                        brush::drawn_brush(
                            brush,
                            &viewport,
                            size,
                            [center.x, center.y],
                            [edge.x, edge.y],
                            &supplies,
                        )
                    }) {
                        Some(stroke) => strokes.push(stroke),
                        None => self.tally.unstroked += 1,
                    }
                }
                // Through the view as it was at the click or the release.
                CameraMove::Measure { center, edge } => {
                    let center = [center.x, center.y];
                    match logical.and_then(|size| match edge {
                        Some(edge) => measure::drawn(&viewport, size, center, [edge.x, edge.y]),
                        None => measure::clicked(&viewport, size, center),
                    }) {
                        Some(disk) => measured.push(disk),
                        None => self.tally.unmeasured += 1,
                    }
                }
                CameraMove::Weights => weights = true,
                CameraMove::Track => self.tracking = !self.tracking,
                CameraMove::InspectSource => self.sources.reload(),
                CameraMove::CycleSource { next } => self.sources.cycle(next),
                CameraMove::SourcePower { up } => self.sources.scale_power(up),
                CameraMove::SourceMaterial => self.sources.use_material(supplies.material),
                CameraMove::ShiftSource { from, to } => {
                    let displacement = logical.and_then(|size| {
                        source_displacement(&viewport, size, [from.x, from.y], [to.x, to.y])
                    });
                    match (self.sources.draft(), displacement) {
                        (Some(draft), Some(displacement)) => {
                            strokes.push(Stroke::SourceShift {
                                source: draft.source,
                                displacement,
                            });
                        }
                        _ => self.tally.unstroked += 1,
                    }
                }
            }
        }
        let moved = self.view.set_view(viewport)?;
        if moved {
            self.tally.camera_moves += 1;
            let taken = *self.view.viewport();
            self.note(|| TimelineRecord::View {
                center: taken.center().map(Exact),
                zoom: Exact(taken.zoom()),
            });
        }
        if let Some(choice) = picked {
            let selected = self.view.select(choice)?;
            self.tally.selections += 1;
            self.note(|| TimelineRecord::Select {
                organism: choice.map(OrganismId::get),
            });
            // A click's selection is followed (plan §2.2); a click on
            // nothing follows nothing.
            self.following = None;
            if let Some(organism) = selected
                && let Some(shown) = self.view.shown()
            {
                let intent = Intent::Inspect {
                    organism,
                    seen: shown.tick,
                };
                if self.session.send(intent).is_ok() {
                    intents += 1;
                    self.tally.intents += 1;
                } else {
                    refused += 1;
                    self.tally.refused += 1;
                    self.controls.refused(intent);
                }
                let follow = Intent::Follow {
                    organism,
                    seen: shown.tick,
                };
                if self.offer(follow) {
                    intents += 1;
                    self.following = Some(organism);
                } else {
                    refused += 1;
                }
            }
        }
        for stroke in strokes {
            let seen = self
                .view
                .shown()
                .map_or_else(|| self.current.tick(), |shown| shown.tick);
            let intent = Intent::Intervene { stroke, seen };
            self.tally.strokes += 1;
            if self.session.send(intent).is_ok() {
                intents += 1;
                self.tally.intents += 1;
            } else {
                refused += 1;
                self.tally.refused += 1;
                self.controls.refused(intent);
            }
        }
        // One bounded read after draining input. Rapid source cycling
        // coalesces; late replies cannot overwrite a newer draft.
        if self.controls.brush() == Some(Brush::Source)
            && let Some(source) = self.sources.request()
        {
            let seen = self.current.tick();
            if self.offer(Intent::InspectSource { source, seen }) {
                intents += 1;
            } else {
                self.sources.refused(source);
                refused += 1;
            }
        }
        // Each disk placed is measured; the last stays placed while the
        // tool is armed, and putting the tool away takes it away.
        for disk in measured {
            self.measure = Some(disk);
            self.tally.measures += 1;
            if self.send_measure(disk) {
                intents += 1;
            } else {
                refused += 1;
            }
        }
        if !self.controls.measuring() {
            self.measure = None;
        }
        // A weight dump (FL-021) of whatever is selected once the frame's
        // moves are taken; with nothing selected, none.
        if weights && let (Some(organism), Some(shown)) = (self.view.selected(), self.view.shown())
        {
            let intent = Intent::DumpWeights {
                organism,
                seen: shown.tick,
            };
            if self.session.send(intent).is_ok() {
                intents += 1;
                self.tally.intents += 1;
            } else {
                refused += 1;
                self.tally.refused += 1;
                self.controls.refused(intent);
            }
        }

        let now = Instant::now();
        let shown = self.current.id();
        let mut new_epoch = false;
        if self.feed.latest().is_some_and(|latest| latest.id > shown) {
            // The pair is this viewer's whole budget: release the prior
            // first. The shown epoch becomes the prior of the newer one.
            self.prior = None;
            if let Some(lease) = self.viewer.latest_after(shown)? {
                self.prior = Some(std::mem::replace(&mut self.current, lease));
                if self.controls.running() {
                    self.pacer.arrive(now);
                } else {
                    self.pacer.arrive_alone(now);
                }
                new_epoch = true;
                self.tally.epochs += 1;
            }
        }
        let fraction = if self.prior.is_some() {
            self.pacer.fraction(now)
        } else {
            1.0
        };
        let prior = self.prior.as_deref();
        let ticks = (
            prior.map(|prior| prior.tick().get()),
            self.current.tick().get(),
        );
        let display = if new_epoch || restyled {
            // A newer epoch, or the pair again in the new style.
            self.view.show_between(prior, &self.current, fraction)?;
            Some(TimelineRecord::Show {
                prior: ticks.0,
                current: ticks.1,
                fraction: Exact(fraction),
            })
        } else if moved {
            // The pair placed in the new view, its display scales unmoved.
            self.view.place_between(prior, &self.current, fraction)?;
            Some(TimelineRecord::Place {
                prior: ticks.0,
                current: ticks.1,
                fraction: Exact(fraction),
            })
        } else if self.view.motion().is_some() {
            self.view.advance(prior, &self.current, fraction)?;
            Some(TimelineRecord::Advance {
                prior: ticks.0,
                current: ticks.1,
                fraction: Exact(fraction),
            })
        } else {
            None
        };
        if let Some(display) = display {
            self.note(|| display);
        }
        // Following descendants (plan §2.2): while tracking, when the shown
        // epoch's line from the organism a click selected has passed to an
        // heir that epoch draws, the selection passes to the heir, which is
        // inspected as a click's selection is, and tracking goes on.
        let mut handed = None;
        if self.tracking
            && let Some(origin) = self.following
            && let Some(line) = self.current.followed()
            && line.origin == origin
            && line.alive
            && self.view.selected() != Some(line.organism)
            && let Some(heir) = self.view.select(Some(line.organism))?
        {
            handed = Some(line);
            self.tally.handoffs += 1;
            self.note(|| TimelineRecord::Select {
                organism: Some(heir.get()),
            });
            let inspect = Intent::Inspect {
                organism: heir,
                seen: self.current.tick(),
            };
            if self.offer(inspect) {
                intents += 1;
            } else {
                refused += 1;
            }
        }
        // Tracking (plan §14.3's camera-follow target): the view centred on
        // the selected organism where this frame draws it, at the zoom it
        // has, and the pair placed there again. Losing the selection (a
        // click on nothing, or an epoch that no longer draws it with no heir
        // to pass it to) stops it.
        if self.view.selected().is_none() {
            self.tracking = false;
        }
        let mut tracked = false;
        if self.tracking
            && let Some(position) = self.view.selected_position()
        {
            let viewport = *self.view.viewport();
            if self
                .view
                .set_view(viewport.with_view(position, viewport.zoom())?)?
            {
                self.view
                    .place_between(self.prior.as_deref(), &self.current, fraction)?;
                tracked = true;
                self.tally.tracked += 1;
                let taken = *self.view.viewport();
                self.note(|| TimelineRecord::View {
                    center: taken.center().map(Exact),
                    zoom: Exact(taken.zoom()),
                });
                self.note(|| TimelineRecord::Place {
                    prior: ticks.0,
                    current: ticks.1,
                    fraction: Exact(fraction),
                });
            }
        }
        let shown_tick = ticks.1;
        if self.view.motion().is_none() {
            // At rest: the publisher may have the prior's slot back.
            self.prior = None;
        }

        // What a click at the pointer would do, or a release of the disk
        // being drawn, through the view as this frame leaves it, and its
        // region outlined on the world (FL-022, plan §14.3).
        let pointer = self
            .controls
            .pointer()
            .map(|pointer| [pointer.x, pointer.y]);
        let settings = self.controls.settings();
        let preview = if self.controls.trail_depletion_unavailable() {
            Some(Preview::TrailDepletionUnavailable)
        } else if self.controls.trail_unavailable() {
            Some(Preview::TrailUnavailable)
        } else {
            self.controls
                .brush()
                .filter(|brush| *brush != Brush::Source)
                .map(|brush| match self.controls.drawing() {
                    Some(center) => brush::drawing_brush(
                        brush,
                        self.view.viewport(),
                        logical,
                        [center.x, center.y],
                        pointer,
                        &self.supplies(settings),
                    ),
                    None => brush::preview(
                        brush,
                        self.view.viewport(),
                        logical,
                        self.current.field().cells(),
                        pointer,
                        &self.supplies(settings),
                    ),
                })
        };
        // The measuring tool's disk, placed or about to be, in the
        // measurement colour (plan §14.3); never with a brush armed.
        let measuring = self.controls.measuring().then(|| {
            measure::preview(
                self.view.viewport(),
                logical,
                pointer,
                self.controls.drawing().map(|center| [center.x, center.y]),
                self.measure,
            )
        });
        let source_region = self.source_editor().and_then(|editor| {
            let snapshot = editor.snapshot()?;
            let mut center = snapshot.center;
            if let (Some(from), Some(to), Some(size)) =
                (self.controls.source_drag(), pointer, logical)
                && let Some(delta) = source_displacement(self.view.viewport(), size, from, to)
            {
                let extent = self.view.viewport().extent();
                center = [0, 1].map(|axis| (center[axis] + delta[axis]).rem_euclid(extent[axis]));
            }
            Some(
                Disk {
                    center,
                    radius: snapshot.sigma,
                }
                .region(),
            )
        });
        let region = preview
            .as_ref()
            .and_then(brush::preview_region)
            .or_else(|| measuring.and_then(MeasurePreview::disk).map(Disk::region))
            .or(source_region);
        if self.view.set_region(region)? {
            self.note(|| TimelineRecord::Region {
                region: region.map(Into::into),
            });
        }

        let mut drew = FrameDraw::default();
        let job = if state == PresentationState::Visible {
            Some(self.view.job()?)
        } else {
            if state == PresentationState::Occluded {
                self.tally.occluded += 1;
            }
            None
        };
        // Where this frame's `Draw` goes, should it be drawn: after the
        // frames drawn so far and the records noted so far.
        let here = |tally: &FrameTally, recorded: &Option<Vec<TimelineRecord>>| InFlight {
            frame: tally.drawn(),
            tick: shown_tick,
            at: recorded.as_ref().map_or(0, Vec::len),
        };
        if self.pipelined {
            // FL-034: this frame is prepared while the device draws the one
            // before, which is then presented (or read back) and this one
            // submitted; a frame takes about the longer of the host's work
            // and the device's, not both. A closed window's frame in flight
            // is never presented.
            let prepared = job
                .as_ref()
                .map(|job| PreparedThreeDFrame::new(job, std::mem::take(&mut self.rows.0)))
                .transpose()
                .map_err(|error| conflict("prepare a studio frame", error))?;
            if state != PresentationState::Closed
                && let Some(flight) = self.in_flight.take()
            {
                drew = complete(
                    &mut self.target,
                    &mut self.tally,
                    &mut self.recorded,
                    self.opened,
                    flight,
                )?;
            }
            if let Some(prepared) = prepared {
                self.target.submit(&prepared)?;
                self.rows = Rows(prepared.into_rows());
                // After the frame before and its `Draw`.
                self.in_flight = Some(here(&self.tally, &self.recorded));
            }
        } else if let Some(job) = &job {
            let (report, outcome) = match &mut self.target {
                Target::Window(preview) => {
                    let report = preview
                        .render_three_d(job)
                        .map_err(|error| conflict("present a studio frame", error))?;
                    (report.metal, Some(report.outcome))
                }
                Target::Offscreen(offscreen) => (offscreen.render(job)?, None),
            };
            let this = here(&self.tally, &self.recorded);
            drew = tally_draw(
                &mut self.tally,
                &mut self.recorded,
                self.opened,
                &report,
                outcome,
                this,
            );
        }
        let FrameDraw {
            outcome,
            drawn,
            drawn_at,
            prepare,
            device,
        } = drew;

        Ok(Frame {
            state,
            input_drained_at,
            events: self.events.len(),
            intents,
            refused,
            statuses,
            refitted,
            new_epoch,
            restyled,
            moved,
            tracked,
            tracking: self.tracking,
            handed,
            shown: self.view.shown(),
            motion: self.view.motion(),
            selected: self.view.selected(),
            hover: self.controls.hover(self.view.viewport()),
            brush: self.controls.brush(),
            preview,
            measuring,
            outcome,
            drawn,
            drawn_at,
            prepare,
            device,
        })
    }

    /// Whether the Studio is pipelined ([`Studio::set_pipelined`]).
    #[must_use]
    pub const fn pipelined(&self) -> bool {
        self.pipelined
    }

    /// Draw each frame on the device while the next is prepared (FL-034):
    /// [`Studio::frame`] prepares its frame, then presents (or, offscreen,
    /// reads back) the frame the call before submitted, then submits its
    /// own, drawn on a thread of FrankenManim's renderer
    /// ([`ThreeDPipeline`]). A frame then takes about the longer of the
    /// host's work and the device's rather than both, and is shown one
    /// call later. Its pixels, its tallies and its `Draw` record, which
    /// goes where its frame's records end, are those of the same frame
    /// drawn in one call. Offscreen, [`Studio::last_frame`] is the frame
    /// a call completed. [`Studio::drain`] completes the frame in flight.
    /// The Studio opens unpipelined.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] while a frame is in flight.
    pub fn set_pipelined(&mut self, pipelined: bool) -> Result<(), CoreError> {
        if self.in_flight.is_some() {
            return Err(conflict(
                "change how studio frames are drawn",
                "a frame is in flight",
            ));
        }
        self.pipelined = pipelined;
        Ok(())
    }

    /// Complete the frame in flight, if any, as the next [`Studio::frame`]
    /// would: present it to the window, or read it back offscreen. `None`
    /// with nothing in flight; a closed window's frame is dropped, never
    /// presented.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] when the frame cannot be drawn,
    /// presented or read back.
    pub fn drain(&mut self) -> Result<Option<FrameDraw>, CoreError> {
        let Some(flight) = self.in_flight.take() else {
            return Ok(None);
        };
        if self.window_closed {
            return Ok(None);
        }
        complete(
            &mut self.target,
            &mut self.tally,
            &mut self.recorded,
            self.opened,
            flight,
        )
        .map(Some)
    }

    /// The selected source's observation and draft while the source tool
    /// is armed. The snapshot names its boundary; it is never a live borrow.
    #[must_use]
    pub fn source_editor(&self) -> Option<&SourceEditor> {
        (self.controls.brush() == Some(Brush::Source)).then_some(&self.sources)
    }

    /// Refresh the selected source without discarding an explicit draft.
    /// The binary calls this after a step and at most once a second while
    /// running. The frame loop coalesces reads to one outstanding request.
    pub fn source_again(&mut self) {
        if self.controls.brush() == Some(Brush::Source) {
            self.sources.refresh();
        }
    }

    /// The source drag preview's displacement in world units, if any.
    #[must_use]
    pub fn source_drag_displacement(&self) -> Option<[f64; 2]> {
        let from = self.controls.source_drag()?;
        let to = self.controls.pointer()?;
        let size = self.controls.metrics()?;
        source_displacement(
            self.view.viewport(),
            [size.logical_width, size.logical_height],
            from,
            [to.x, to.y],
        )
    }

    /// The disk the measuring tool placed, while it is armed (plan §14.3).
    #[must_use]
    pub const fn measured(&self) -> Option<Disk> {
        self.measure
    }

    /// Measure the placed disk again (plan §14.3): what it holds at the
    /// committed boundary arrives as a [`Status::Measured`], as a placing's
    /// does. The Studio's binary refreshes the overlay's measurement this
    /// way, once a second while the world runs and after each step. `false`
    /// when no disk is placed, or when the session refused it (counted as
    /// refused).
    pub fn measure_again(&mut self) -> bool {
        self.measure.is_some_and(|disk| self.send_measure(disk))
    }

    /// Offer the session `intent`, counted as an intent or as refused.
    fn offer(&mut self, intent: Intent) -> bool {
        if self.session.send(intent).is_ok() {
            self.tally.intents += 1;
            true
        } else {
            self.tally.refused += 1;
            self.controls.refused(intent);
            false
        }
    }

    /// Offer the session `disk` to measure, seen on the epoch shown;
    /// counted as an intent or as refused.
    fn send_measure(&mut self, disk: Disk) -> bool {
        let seen = self
            .view
            .shown()
            .map_or_else(|| self.current.tick(), |shown| shown.tick);
        let intent = Intent::Measure {
            center: disk.center,
            radius: disk.radius,
            seen,
        };
        if self.session.send(intent).is_ok() {
            self.tally.intents += 1;
            true
        } else {
            self.tally.refused += 1;
            self.controls.refused(intent);
            false
        }
    }

    /// Observe committed scientific work on the host clock, independent of the
    /// presentation clock and of which render epochs fit into the feed.
    ///
    /// # Errors
    /// As [`flife_render::feed::Feed::measure_work`].
    pub fn measure_work(
        &self,
        warmup: Duration,
        duration: Duration,
    ) -> Result<flife_render::feed::WorkWindow, CoreError> {
        self.feed.measure_work(warmup, duration)
    }

    /// The newest epoch the session has published: its committed tick,
    /// which the display may not show yet.
    #[must_use]
    pub fn committed(&self) -> Option<Prior> {
        self.feed.latest()
    }

    /// Whether the window closed or a close was asked for.
    #[must_use]
    pub const fn should_close(&self) -> bool {
        self.window_closed || self.controls.close_requested()
    }

    /// Take every status drained so far, in order.
    pub fn take_statuses(&mut self) -> std::vec::Drain<'_, Status> {
        self.statuses.drain(..)
    }

    /// The input controls.
    #[must_use]
    pub const fn controls(&self) -> &Controls {
        &self.controls
    }

    /// The world view.
    #[must_use]
    pub const fn view(&self) -> &WorldView {
        &self.view
    }

    /// Prepare each frame on up to `threads` host threads: FrankenManim's
    /// compile of the frame's dots and its tile lists, bins and checks
    /// ([`WorldView::set_preparation_threads`]). The Studio opens with 8
    /// (`FRAME_PREPARATION_THREADS`), or this host's cores when fewer. No
    /// frame depends on it, and the preparation's memory does not: its
    /// workers share the frame's preparation limit.
    pub fn set_preparation_threads(&mut self, threads: NonZeroUsize) {
        self.view.set_preparation_threads(threads);
    }

    /// The pacer that times the display's motion.
    #[must_use]
    pub const fn pacer(&self) -> &Pacer {
        &self.pacer
    }

    /// The epoch shown and, while the display moves towards it, the epoch
    /// it moves from: the leases the Studio holds.
    #[must_use]
    pub fn display_pair(&self) -> (Option<&Epoch>, &Epoch) {
        (self.prior.as_deref(), &self.current)
    }

    /// Frame counts so far.
    #[must_use]
    pub const fn tally(&self) -> FrameTally {
        self.tally
    }

    /// Input the native queue (or the offscreen surface's) dropped between
    /// polls.
    #[must_use]
    pub fn input_dropped(&self) -> u64 {
        self.target.input_dropped()
    }

    /// The surface's geometry now: the window's, or the offscreen
    /// surface's as its last drained [`InputEvent::Resized`] gave it.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] once the window has closed.
    pub fn surface_metrics(&self) -> Result<SurfaceMetrics, CoreError> {
        self.target.surface_metrics()
    }

    /// How frames map to the surface: [`PixelDensity::Backing`] from
    /// [`Studio::open`], so each frame is drawn at the screen's density (or
    /// the offscreen surface's scale).
    #[must_use]
    pub fn pixel_density(&self) -> PixelDensity {
        match &self.target {
            Target::Window(preview) => preview.pixel_density(),
            Target::Offscreen(_) => PixelDensity::Backing,
        }
    }

    /// Whether the Studio draws offscreen ([`Surface::Offscreen`]).
    #[must_use]
    pub const fn is_offscreen(&self) -> bool {
        matches!(self.target, Target::Offscreen(_))
    }

    /// Post one typed input event to an offscreen Studio; the next frame
    /// drains it as a window's next poll would. Past
    /// [`INPUT_QUEUE_CAPACITY`] undrained events it is dropped and counted
    /// ([`Studio::input_dropped`]), as the native queue drops them.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a window, whose input is AppKit's.
    pub fn post_input(&mut self, event: InputEvent) -> Result<(), CoreError> {
        match &mut self.target {
            Target::Window(_) => Err(conflict(
                "post studio input",
                "a window's input comes from AppKit",
            )),
            Target::Offscreen(offscreen) => {
                offscreen.post(event);
                Ok(())
            }
        }
    }

    /// The last frame an offscreen Studio rendered, tight RGBA8 at the
    /// drawable's size; `None` for a window or before a frame. Pipelined
    /// ([`Studio::set_pipelined`]), the last frame read back: the one the
    /// last call (or [`Studio::drain`]) completed.
    #[must_use]
    pub fn last_frame(&self) -> Option<&FrameBuffer> {
        match &self.target {
            Target::Window(_) => None,
            Target::Offscreen(offscreen) => offscreen.frame.as_ref(),
        }
    }

    /// Post one real AppKit event into the application queue for this
    /// window; the next frame drains it like any other (test seam).
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] when AppKit refuses it.
    #[cfg(feature = "synthetic-input")]
    pub fn post(&mut self, input: &fmn_render::metal::SyntheticInput) -> Result<(), CoreError> {
        match &mut self.target {
            Target::Window(preview) => preview
                .post_synthetic(input)
                .map_err(|error| conflict("post synthetic studio input", error)),
            Target::Offscreen(_) => Err(conflict(
                "post synthetic studio input",
                "an offscreen studio has no window",
            )),
        }
    }

    /// Close the window and the session, returning the committed world.
    ///
    /// # Errors
    /// The session's closing errors. The window is closed first either way.
    pub fn close(mut self) -> Result<StudioClosed, CoreError> {
        let window = self.target.close();
        // The display's leases go before the session closes.
        drop(self.prior.take());
        drop(self.current);
        let input_dropped = self.target.input_dropped();
        let (session, statuses) = self.session.close_reporting()?;
        for status in &statuses {
            match status {
                Status::Checkpointed {
                    tick,
                    sequence,
                    sha256,
                    ..
                } => {
                    record_checkpoint(&mut self.last_checkpoint, *tick, *sequence, sha256.clone());
                }
                Status::Unkept { .. } => {
                    self.unkept = true;
                }
                _ => {}
            }
        }
        if let Some(keeping) = &self.keeping
            && !self.unkept
        {
            flife_cli::write_studio_manifest(
                keeping.run_dir(),
                keeping.durability(),
                self.resumed.is_some(),
                &session,
                self.last_checkpoint
                    .as_ref()
                    .map(|(at, sha)| (*at, sha.as_deref())),
                self.opened.elapsed().as_secs_f64(),
            )?;
        }
        window?;
        Ok(StudioClosed {
            session,
            frames: self.tally,
            input: self.controls.tally(),
            input_dropped,
            statuses,
        })
    }
}

/// Remember the highest-sequence checkpoint published in a session so an
/// out-of-order status never overwrites a newer checkpoint in `manifest.json`.
fn record_checkpoint(
    slot: &mut Option<(CheckpointAt, Option<String>)>,
    tick: Tick,
    sequence: u64,
    sha256: String,
) {
    if slot
        .as_ref()
        .is_none_or(|(previous, _)| sequence >= previous.sequence)
    {
        *slot = Some((
            CheckpointAt {
                sequence,
                tick: tick.get(),
            },
            Some(sha256),
        ));
    }
}

/// The Studio's world view of `epoch`: `size` points on `background`, with
/// an overlay (admitted with the view, FL-024, FL-043), in `style`, with
/// the configuration's bloom and point radius. [`Studio::open`] makes it
/// so, and FL-023's [`crate::replay`] makes it again.
pub(crate) fn studio_view(
    config: &ValidatedConfig,
    epoch: &Epoch,
    size: [u32; 2],
    style: Style,
    background: [u8; 3],
) -> Result<WorldView, CoreError> {
    let mut view = WorldView::for_epoch(epoch, size, background)?;
    view.enable_overlay();
    view.set_style(style);
    let presentation = &config.config().presentation;
    view.set_bloom(
        presentation
            .bloom_enabled
            .then_some(presentation.bloom_strength),
    )?;
    view.set_point_radius(presentation.point_radius_pixels)?;
    if let Some(radius) = flife_engine::contact::body_radius(config) {
        view.set_body_radius(radius)?;
    }
    view.set_preparation_threads(frame_preparation_threads());
    Ok(view)
}

/// The most threads the Studio compiles a frame's dots on (FL-033): the
/// count measured against one, a 25,000-organism-sized job taking 0.742x
/// the time on 8. The world steps on its own threads meanwhile.
const FRAME_PREPARATION_THREADS: NonZeroUsize = match NonZeroUsize::new(8) {
    Some(threads) => threads,
    None => NonZeroUsize::MIN,
};

/// [`FRAME_PREPARATION_THREADS`], or this host's cores when fewer. No
/// frame depends on it.
fn frame_preparation_threads() -> NonZeroUsize {
    std::thread::available_parallelism().map_or(NonZeroUsize::MIN, |cores| {
        cores.min(FRAME_PREPARATION_THREADS)
    })
}

/// Lay `text` out over `view` in `font` at [`HUD_TEXT_POINTS`] on its
/// screen, each swatch in the next of `swatches`; empty draws nothing.
pub(crate) fn lay_out_overlay(
    view: &mut WorldView,
    font: &HudFont,
    text: &str,
    swatches: &[[u8; 3]],
) -> Result<(), CoreError> {
    let laid = if text.is_empty() {
        None
    } else {
        let em = HUD_TEXT_POINTS * view.viewport().pixels_per_point();
        let colors: Vec<_> = swatches.iter().map(|&rgb| linear(rgb)).collect();
        Some(font.text_with_swatches(text, em, &colors)?)
    };
    view.set_overlay(laid)
}

/// Where the Studio's frames go ([`Surface`]).
#[derive(Debug)]
enum Target {
    Window(NativePreviewRenderer),
    Offscreen(Offscreen),
}

impl Target {
    /// Drain the input since the last poll into `events`.
    fn poll_input(&mut self, events: &mut Vec<InputEvent>) -> Result<PresentationState, CoreError> {
        match self {
            Self::Window(preview) => preview
                .poll_input(events)
                .map_err(|error| conflict("poll the studio window", error)),
            Self::Offscreen(offscreen) => {
                for event in offscreen.posted.drain(..) {
                    if let InputEvent::Resized(metrics) = event {
                        offscreen.metrics = metrics;
                    }
                    events.push(event);
                }
                Ok(PresentationState::Visible)
            }
        }
    }

    fn surface_metrics(&self) -> Result<SurfaceMetrics, CoreError> {
        match self {
            Self::Window(preview) => preview
                .surface_metrics()
                .map_err(|error| conflict("read the studio surface", error)),
            Self::Offscreen(offscreen) => Ok(offscreen.metrics),
        }
    }

    fn input_dropped(&self) -> u64 {
        match self {
            Self::Window(preview) => preview.input_dropped(),
            Self::Offscreen(offscreen) => offscreen.dropped,
        }
    }

    fn close(&mut self) -> Result<(), CoreError> {
        match self {
            Self::Window(preview) => preview
                .close()
                .map_err(|error| conflict("close the studio window", error)),
            Self::Offscreen(_) => Ok(()),
        }
    }

    /// Copy `prepared` to the device and draw it on the renderer's thread
    /// (FL-034), to be completed by [`complete`].
    fn submit(&mut self, prepared: &PreparedThreeDFrame<'_>) -> Result<(), CoreError> {
        match self {
            Self::Window(preview) => preview
                .submit_three_d(prepared)
                .map_err(|error| conflict("submit a studio frame", error)),
            Self::Offscreen(offscreen) => offscreen.submit(prepared),
        }
    }
}

/// Complete the frame in flight (FL-034): present it to the window, or
/// read it back offscreen, then tally it as [`tally_draw`] does.
fn complete(
    target: &mut Target,
    tally: &mut FrameTally,
    recorded: &mut Option<Vec<TimelineRecord>>,
    opened: Instant,
    flight: InFlight,
) -> Result<FrameDraw, CoreError> {
    let (report, outcome) = match target {
        Target::Window(preview) => {
            let report = preview
                .present_three_d()
                .map_err(|error| conflict("present a studio frame", error))?
                .ok_or_else(|| conflict("present a studio frame", "no frame was in flight"))?;
            (report.metal, Some(report.outcome))
        }
        Target::Offscreen(offscreen) => (offscreen.collect()?, None),
    };
    Ok(tally_draw(
        tally, recorded, opened, &report, outcome, flight,
    ))
}

/// Tally a frame rendered with `report`: presented to the window with
/// `outcome`, or rendered offscreen (`None`). A drawn frame's `Draw` goes
/// where `frame` says while recording, at the presentation clock's time.
fn tally_draw(
    tally: &mut FrameTally,
    recorded: &mut Option<Vec<TimelineRecord>>,
    opened: Instant,
    report: &MetalReport,
    outcome: Option<PresentOutcome>,
    frame: InFlight,
) -> FrameDraw {
    let completed = Instant::now();
    tally.count_copies(report);
    let drawn = match outcome {
        Some(PresentOutcome::Presented) => {
            tally.presented += 1;
            true
        }
        Some(PresentOutcome::Occluded) => {
            tally.occluded += 1;
            false
        }
        None => {
            tally.rendered += 1;
            true
        }
    };
    if drawn && let Some(recorded) = recorded {
        let draw = TimelineRecord::Draw {
            frame: frame.frame,
            tick: frame.tick,
            wall_seconds: Exact(completed.duration_since(opened).as_secs_f64()),
        };
        recorded.insert(frame.at.min(recorded.len()), draw);
    }
    let (prepare, device) = route_times(report);
    FrameDraw {
        outcome,
        drawn,
        drawn_at: drawn.then_some(completed),
        prepare,
        device,
    }
}

/// An offscreen surface: FrankenManim's Metal renderer, the input posted
/// since the last frame, and the last frame read back.
#[derive(Debug)]
struct Offscreen {
    /// The renderer, lent to a thread while a pipelined frame is drawn
    /// (FL-034).
    renderer: ThreeDPipeline,
    metrics: SurfaceMetrics,
    posted: VecDeque<InputEvent>,
    dropped: u64,
    frame: Option<FrameBuffer>,
}

impl Offscreen {
    /// `size` points at `scale` pixels a point, its first poll reporting
    /// the geometry and the focus, as a window's does once it is key.
    fn new(size: [u32; 2], scale: NonZeroU32) -> Result<Self, CoreError> {
        if !MetalRenderer::is_available() {
            return Err(missing(
                "a Metal device for offscreen studio frames".to_owned(),
            ));
        }
        let renderer = MetalRenderer::new()
            .map_err(|error| missing(format!("a Metal renderer for offscreen frames: {error}")))?;
        let pixels = |points: u32| {
            points
                .checked_mul(scale.get())
                .ok_or_else(|| CoreError::NumericalInvalid {
                    quantity: "offscreen studio drawable",
                    detail: format!("{points} points at {scale} pixels a point"),
                })
        };
        let metrics = SurfaceMetrics {
            logical_width: f64::from(size[0]),
            logical_height: f64::from(size[1]),
            backing_scale: f64::from(scale.get()),
            drawable_width: pixels(size[0])?,
            drawable_height: pixels(size[1])?,
        };
        let mut posted = VecDeque::new();
        posted
            .try_reserve_exact(INPUT_QUEUE_CAPACITY)
            .map_err(|_| CoreError::AllocationFailed {
                buffer: "offscreen studio input",
                bytes: u64::try_from(INPUT_QUEUE_CAPACITY * size_of::<InputEvent>())
                    .unwrap_or(u64::MAX),
            })?;
        posted.push_back(InputEvent::Resized(metrics));
        posted.push_back(InputEvent::FocusGained);
        Ok(Self {
            renderer: ThreeDPipeline::new(renderer),
            metrics,
            posted,
            dropped: 0,
            frame: None,
        })
    }

    fn post(&mut self, event: InputEvent) {
        if self.posted.len() < INPUT_QUEUE_CAPACITY {
            self.posted.push_back(event);
        } else {
            self.dropped += 1;
        }
    }

    /// Render `job` and read it back; the last frame goes first, so one is
    /// held at a time.
    fn render(&mut self, job: &ThreeDJob<'_>) -> Result<MetalReport, CoreError> {
        self.frame = None;
        let (frame, report) = self
            .renderer
            .renderer_mut()
            .and_then(|renderer| renderer.render_three_d_rgba8(job))
            .map_err(|error| conflict("render an offscreen studio frame", error))?;
        self.frame = Some(frame);
        Ok(report)
    }

    /// Submit `prepared` to be drawn and read back on the renderer's thread
    /// (FL-034). The last frame stays until [`Offscreen::collect`] takes
    /// this one back, so two are held at most: 8 bytes a pixel, within
    /// the 12 the drawables are admitted at (`memory`'s
    /// `DEVICE_BYTES_PER_PIXEL`).
    fn submit(&mut self, prepared: &PreparedThreeDFrame<'_>) -> Result<(), CoreError> {
        self.renderer
            .submit_rgba8(prepared)
            .map_err(|error| conflict("submit an offscreen studio frame", error))
    }

    /// Take the frame in flight back, read back, in place of the last.
    fn collect(&mut self) -> Result<MetalReport, CoreError> {
        let (frame, report) = self
            .renderer
            .collect_rgba8()
            .map_err(|error| conflict("read back an offscreen studio frame", error))?
            .ok_or_else(|| {
                conflict(
                    "read back an offscreen studio frame",
                    "no frame was in flight",
                )
            })?;
        self.frame = Some(frame);
        Ok(report)
    }
}

/// Drawable pixels per logical point on each axis, or `None` while the
/// content area is empty.
fn drawable_per_point(viewport: &Viewport, logical: [f64; 2]) -> Option<[f64; 2]> {
    if !logical
        .iter()
        .all(|length| length.is_finite() && *length > 0.0)
    {
        return None;
    }
    let [width, height] = viewport.drawable().map(f64::from);
    Some([width / logical[0], height / logical[1]])
}

fn missing(capability: String) -> CoreError {
    CoreError::MissingCapability { capability }
}

fn conflict(operation: &'static str, error: impl std::fmt::Display) -> CoreError {
    CoreError::StateConflict {
        operation,
        detail: error.to_string(),
    }
}

/// Material brush composition for an inspected organism: its active rotated
/// `effective_affinity` when `V2-12` affinity rotation is active, or its
/// genetic `traits.affinity()` otherwise.
fn snapshot_material(
    snapshot: &flife_engine::OrganismSnapshot,
) -> Option<[f64; flife_engine::MATERIAL_CHANNELS]> {
    let affinity = snapshot
        .effective_affinity
        .as_ref()
        .unwrap_or_else(|| snapshot.traits.affinity());
    material_for(affinity)
}

#[cfg(test)]
mod tests {
    use super::snapshot_material;
    use flife_core::ValidatedConfig;
    use flife_engine::{Arrangement, MATERIAL_CHANNELS, NumericalProfile, Stepped, World};

    #[test]
    fn snapshot_material_prefers_effective_affinity_when_present() {
        let toml = include_str!("../../../presets/reference-small-world.toml").replacen(
            "initial_count = 4096",
            "initial_count = 16",
            1,
        );
        let cfg = ValidatedConfig::from_toml(&toml).expect("v1 preset");
        let mut world = World::found(
            &cfg,
            Arrangement::FreeList,
            NumericalProfile::reference_f32().expect("profile"),
        )
        .expect("founds");
        assert!(matches!(world.step().expect("step"), Stepped::Published(_)));
        let id = world.population().ids().next().expect("founder");
        let mut snap = world
            .organism_snapshot(id)
            .expect("inspects")
            .expect("live");
        assert_eq!(snap.effective_affinity, None);
        assert_eq!(
            snapshot_material(&snap).map(|v| v.map(f64::to_bits)),
            crate::material_for(snap.traits.affinity()).map(|v| v.map(f64::to_bits))
        );

        let mut rotated = [0.0; MATERIAL_CHANNELS];
        rotated[3] = -0.5;
        snap.effective_affinity = Some(rotated);
        assert_eq!(
            snapshot_material(&snap).map(|v| v.map(f64::to_bits)),
            crate::material_for(&rotated).map(|v| v.map(f64::to_bits))
        );
    }
}
