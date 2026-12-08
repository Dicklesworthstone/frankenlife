//! `flife render`: pre-rendered output. The world runs headlessly and every
//! `every` ticks its render epoch is drawn through the same FrankenManim
//! view the Studio shows, on FrankenManim's CPU reference 3D route, and
//! written as a PNG. With `video`, the frames are then encoded by an
//! external `ffmpeg` (plan §3.4: video uses an external encoder boundary).
//!
//! [`render`] founds a configuration's world. [`render_run`] renders a run
//! directory instead (plan §13.8's checkpoint replay export): a run, a
//! branch or a transplant continues from the state `flife resume` would
//! continue it from, its commands applying at their ticks, and nothing is
//! written to the directory. [`render_run_at`] starts at an exact historical
//! tick instead, reconstructing it from a qualified checkpoint and retaining
//! later recorded outcomes while the requested interval is rendered.

use std::io::{BufWriter, Write as _};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::Instant;

use flife_backend_metal::ControllerChoice;
use flife_core::memory::total;
use flife_core::{
    ConfigIssue, CoreError, Sha256Digest, TickSpan, TimeStep, V2Feature, ValidatedConfig,
};
use flife_engine::{Intervention, Stepped, World};
use flife_manim::{ColorMapping, FieldMapping, Style, WorldView, hex_rgb};
use flife_render::{AffinityProjection, Publisher};
use flife_runtime::{
    CommandBook, Durability, Journal as _, JournalReplay, Outcome, replay_journal,
};
use flife_store::CommandJournal;
use fmn_codec::CompressionLevel;
use serde::Serialize;

mod stream_mp4;
pub use stream_mp4::StreamingMp4;

use crate::camera::{CameraPath, CameraView};
use crate::found_on;
use crate::memory::MemoryAdmission;
use crate::persist::{
    CATALOG_FILE, HistoricalRun, Recovered, load_saved_run, on_plain_thread, recover_at,
};
use crate::run::{CheckpointAt, ControllerSummary, JournalMarks, SkippedCheckpoint, install};

/// The schema of `flife render`'s NDJSON records.
pub const RENDER_SCHEMA: &str = "frankenlife.render.v1";

/// What to render.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderOptions {
    /// Ticks to run after the first frame, whether founded, resumed or historical.
    pub ticks: u64,
    /// Draw a frame every this many ticks (at least one).
    pub every: u64,
    /// The frame size in pixels.
    pub size: [u32; 2],
    /// The directory the PNG frames go to; created if missing.
    pub out: PathBuf,
    /// Threads for the world, replacing `[execution] cpu_workers`.
    pub cpu_workers: Option<NonZeroUsize>,
    /// Where due controllers are evaluated. No result depends on it.
    pub controllers: ControllerChoice,
    /// Threads FrankenManim's CPU renderer may use.
    pub render_threads: NonZeroUsize,
    /// An MP4 to encode the frames into with `ffmpeg`, at `fps`.
    pub video: Option<PathBuf>,
    /// Write a browser-playable recording and verified frame manifest into
    /// a newly created output directory.
    pub recording: bool,
    /// Frames per second for the video and portable recording.
    pub fps: u32,
    /// How the frames are drawn: colour mapping, look, points or density,
    /// and the field.
    pub style: Style,
    /// A keyframed pan and zoom; `None` shows the whole torus. Presentation
    /// only: it changes no result.
    pub camera: Option<CameraPath>,
}

impl RenderOptions {
    // Preserve a published recording when rendering ordinary frames to the
    // same directory. Both the encoder and the manifest use this sequence.
    fn frame_prefix(&self) -> &'static str {
        if self.recording { "recording" } else { "frame" }
    }

    fn frame_name(&self, index: u64) -> String {
        format!("{}-{index:06}.png", self.frame_prefix())
    }
}

/// Plan §13.4: "A fixed high-dimensional projection has a recorded matrix
/// and scaling." The projection the frames' affinity and composition
/// colours are drawn through ([`AffinityProjection`]): display axis `k` of a
/// 32-channel vector is the sum of `matrix[k]` times it over `divisor`
/// times its unit, `affinity_limit` for an organism's affinity and a
/// block's energy for the field's composition.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RenderProjection {
    /// The rows of the 32 × 32 Sylvester Hadamard matrix taken.
    pub rows: [usize; 3],
    /// The matrix, a row per display axis and a column per channel.
    pub matrix: [[i8; 32]; 3],
    /// `√32`.
    pub divisor: f64,
    /// `chemistry.affinity_norm_limit`.
    pub affinity_limit: f64,
}

impl RenderProjection {
    /// [`AffinityProjection::fixed`] for `config`'s world.
    #[must_use]
    pub fn of(config: &ValidatedConfig) -> Self {
        let projection = AffinityProjection::fixed();
        Self {
            rows: projection.rows,
            matrix: projection.matrix,
            divisor: projection.divisor,
            affinity_limit: config.config().chemistry.affinity_norm_limit,
        }
    }
}

/// Where a run-directory render starts: the state `flife resume` continues
/// from for [`render_run`], or the exact requested tick for [`render_run_at`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RenderedRun {
    /// The run directory.
    pub run_dir: String,
    /// The checkpoint restored, or none for a founded run's founding world.
    pub checkpoint: Option<CheckpointAt>,
    /// For a historical volatile run, the checkpoint whose command book
    /// supplied the complete recorded history; it may be later than the
    /// state checkpoint. Absent for journal-backed and latest recovery.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub history_checkpoint: Option<CheckpointAt>,
    /// The explicitly requested start tick; absent for latest recovery.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_at: Option<u64>,
    /// Checkpoints passed over while finding a usable state, newest first;
    /// historical recovery also skips valid states after the requested tick.
    pub skipped: Vec<SkippedCheckpoint>,
    /// The command journal's watermarks, for a write-ahead run. Latest
    /// recovery replays its durable tail before the first frame; a historical
    /// render reaches only its requested start and retains later outcomes.
    pub journal: Option<JournalMarks>,
    /// The committed tick the first frame shows.
    pub tick: u64,
    /// The committed world's digest there.
    pub digest: String,
    /// Commands still unfinished at the first frame. Later recorded
    /// applications and cancellations retain their original boundaries.
    pub pending: usize,
}

/// One `flife render` record.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case", tag = "record")]
pub enum RenderRecord {
    /// The run was admitted (FL-043): emitted once, before any frame.
    Start {
        /// [`RENDER_SCHEMA`].
        schema: &'static str,
        /// The peak-memory admission, its observers' term included.
        memory: MemoryAdmission,
        /// Frames encoded at once: [`ENCODERS`], or fewer when the budget
        /// is short.
        encoders: usize,
        /// The run directory rendered ([`render_run`] or [`render_run_at`]); `None` for a
        /// founded configuration.
        run: Option<Box<RenderedRun>>,
    },
    /// A frame written.
    Frame {
        /// [`RENDER_SCHEMA`].
        schema: &'static str,
        /// The frame's index.
        frame: u64,
        /// The world tick it shows.
        tick: u64,
        /// Organisms alive.
        live: usize,
        /// The live organisms' mean speed, world units per simulated second.
        mean_speed: f64,
        /// The fastest live organism's speed.
        top_speed: f64,
        /// Where the frame looks: its center in world units and its zoom,
        /// 1 for the whole torus.
        view: CameraView,
        /// The PNG.
        path: String,
        /// The encoded PNG digest when producing a portable recording.
        #[serde(skip_serializing_if = "Option::is_none")]
        sha256: Option<String>,
        /// Seconds rendering and encoding it took.
        render_seconds: f64,
    },
    /// The run ended.
    End {
        /// [`RENDER_SCHEMA`].
        schema: &'static str,
        /// Frames written.
        frames: u64,
        /// The last tick.
        tick: u64,
        /// The committed world's digest.
        digest: String,
        /// The encoded video, if any.
        video: Option<String>,
        /// The colour mapping the frames show.
        mapping: &'static str,
        /// What that colour means.
        meaning: &'static str,
        /// `glow`, `raw` or `sphere`.
        look: &'static str,
        /// `points` or `density`.
        particles: &'static str,
        /// Whether the field is drawn.
        field: bool,
        /// What the field's colour means: `energy`, `composition`,
        /// `trail-carrier`, `vascular-conductance` or `component-C` for
        /// channel `C`.
        field_mapping: &'static str,
        /// The camera path the frames followed, if any.
        camera: Option<CameraPath>,
        /// The fixed projection the affinity and composition colours take
        /// (boxed: its matrix is most of the record).
        projection: Box<RenderProjection>,
        /// What the controller backend did. Not scientific state.
        controllers: ControllerSummary,
        /// Wall seconds for the whole run.
        wall_seconds: f64,
    },
}

/// Resolve the organism colour mapping for `flife render` / `flife discover`:
/// an explicit `--color` flag is preserved verbatim (so
/// [`validate_v2_visual_style`] refuses a disallowed v2 mapping), while a
/// `field-ecology-v2*` preset's default v2 `color_mapping` (such as
/// `morphogenesis-tissue-v2.toml`'s `cell-state-v1`) falls back cleanly to
/// [`ColorMapping::Lineage`] when `v2-visual-mappings` is disabled via
/// `--v1-compat` or `--disable v2-visual-mappings`. A v1 TOML file configured
/// with a v2 mapping never falls back silently and is refused by
/// [`validate_v2_visual_style`].
///
/// # Errors
/// [`ColorMapping::configured`]'s error when the configuration names an unknown
/// colour mapping.
pub fn resolve_color_mapping(
    config: &ValidatedConfig,
    explicit: Option<ColorMapping>,
) -> Result<ColorMapping, CoreError> {
    if let Some(mapping) = explicit {
        return Ok(mapping);
    }
    let configured = ColorMapping::configured(config)?;
    if configured.is_v2()
        && flife_core::model::is_v2_model(&config.config().model)
        && !config.is_v2_feature_enabled(V2Feature::V2VisualMappings)
    {
        Ok(ColorMapping::Lineage)
    } else {
        Ok(configured)
    }
}

/// Refuse `V2-16` colour mappings (`cell-state`, `polarity`) and field
/// overlays (`trail-carrier`, `vascular-conductance`) on `field-ecology-v1*`
/// models or when `v2-visual-mappings` is disabled, matching `flife-studio`.
///
/// # Errors
/// [`CoreError::InvalidConfig`] naming the disallowed presentation mapping.
pub fn validate_v2_visual_style(
    config: &ValidatedConfig,
    mapping: ColorMapping,
    field_mapping: FieldMapping,
) -> Result<(), CoreError> {
    if config.is_v2_feature_enabled(V2Feature::V2VisualMappings) {
        return Ok(());
    }
    if mapping.is_v2() {
        return Err(CoreError::InvalidConfig(vec![ConfigIssue {
            path: "presentation.color_mapping".into(),
            problem: format!(
                "`{}` requires a field-ecology-v2 model with `v2-visual-mappings` enabled",
                mapping.name()
            ),
        }]));
    }
    if field_mapping.is_v2_overlay() {
        return Err(CoreError::InvalidConfig(vec![ConfigIssue {
            path: "presentation.field_mapping".into(),
            problem: format!(
                "`{}` requires a field-ecology-v2 model with `v2-visual-mappings` enabled",
                field_mapping.name()
            ),
        }]));
    }
    Ok(())
}

/// Render `config` per `options`, passing each record to `emit`.
///
/// # Errors
/// [`validate_v2_visual_style`]'s and [`video_encoder`]'s, before anything is
/// founded or written. The world's founding and stepping errors;
/// [`CoreError::StateConflict`] for a capacity pause, an unwritable frame
/// or a failed encoder; and the view's errors.
pub fn render(
    config: &ValidatedConfig,
    options: &RenderOptions,
    emit: impl FnMut(&RenderRecord),
) -> Result<(), CoreError> {
    let clock = Instant::now();
    validate_v2_visual_style(config, options.style.mapping, options.style.field_mapping)?;
    // A video's encoder runs after every frame is drawn, so it is checked
    // before the first.
    if options.video.is_some() {
        video_encoder()?;
    }
    background(config)?;
    let world = found_on(config, options.cpu_workers)?;
    draw(config, world, None, options, clock, emit)
}

/// Render the run in `run_dir` per `options`, passing each record to
/// `emit`: plan §13.8's checkpoint replay export. The run is recovered as
/// `flife resume` recovers it, from the newest checkpoint that restores to
/// its configuration and session (a founded run's founding world if none
/// does), and a `write-ahead-before-apply` run's journal is replayed past
/// it; the start record reports where ([`RenderedRun`]). The first frame
/// shows that committed tick and the render steps `options.ticks` past it,
/// each command the run accepted applying at its tick, so it ends at the
/// world `flife resume` reaches at the same tick. Nothing is written to
/// the run directory: no checkpoint, journal record or catalog row, and its
/// store is released before the first frame. (Opening its catalog, as every
/// reader of a run does, lets FrankenSQLite rewrite the log files beside
/// it; what the catalog holds does not change.)
///
/// # Errors
/// [`video_encoder`]'s, before the run is read, when a video is asked for.
/// [`crate::recover`]'s: not a run directory, another process holding its store, a
/// branch or transplant none of whose checkpoints restores. The journal's
/// errors and [`replay_journal`]'s; then as [`render`].
pub fn render_run(
    run_dir: &Path,
    options: &RenderOptions,
    emit: impl FnMut(&RenderRecord),
) -> Result<(), CoreError> {
    let clock = Instant::now();
    if options.video.is_some() {
        video_encoder()?;
    }
    let preview_config = crate::persist::read_config(run_dir)?;
    validate_v2_visual_style(
        &preview_config,
        options.style.mapping,
        options.style.field_mapping,
    )?;
    background(&preview_config)?;
    let Recovered {
        config,
        limits,
        checkpoints,
        mut world,
        mut book,
        from,
        skipped,
    } = load_saved_run(run_dir, |_| {})?;
    // Nothing more is read from the store, and nothing is written to it.
    drop(checkpoints);
    validate_v2_visual_style(&config, options.style.mapping, options.style.field_mapping)?;
    background(&config)?;
    let journal = if limits.durability == Durability::WriteAhead {
        let catalog = run_dir.join(CATALOG_FILE);
        let contents = on_plain_thread("read the command journal", || {
            CommandJournal::open(&catalog)?.open_run(limits.session, limits.revision)
        })?;
        replay_journal(&mut world, &mut book, &contents)?;
        let marks = contents.watermarks();
        Some(JournalMarks {
            admitted: marks.admitted,
            outcomes: marks.outcomes,
        })
    } else {
        None
    };
    let run = RenderedRun {
        run_dir: run_dir.display().to_string(),
        checkpoint: from,
        history_checkpoint: None,
        requested_at: None,
        skipped,
        journal,
        tick: world.tick().get(),
        digest: world.digest().to_hex(),
        pending: book.unfinished(),
    };
    draw(
        &config,
        world,
        Some((book, run, None)),
        options,
        clock,
        emit,
    )
}

/// Render an exact committed tick of a run and the interval after it
/// (plan §13.8's checkpoint replay export). Restores a qualified checkpoint
/// at or before `at_tick`, replays only as far as that tick, and uses
/// the same recorded application and cancellation history throughout the
/// requested interval. The first frame is exactly `at_tick`; the final
/// world is `options.ticks` ticks later. Camera keyframes use absolute ticks.
///
/// Like [`render_run`], this leaves the run's scientific state, checkpoints
/// and logical catalog contents unchanged and releases its store before
/// drawing. It refuses a branch or transplant interval before the earliest
/// state that can be reconstructed from that run.
///
/// # Errors
/// [`video_encoder`]'s before recovery if a video is requested, [`recover_at`]'s
/// when the historical state cannot be reconstructed, and [`render`]'s
/// admission, drawing and output errors.
pub fn render_run_at(
    run_dir: &Path,
    at_tick: u64,
    options: &RenderOptions,
    emit: impl FnMut(&RenderRecord),
) -> Result<(), CoreError> {
    let clock = Instant::now();
    if options.video.is_some() {
        video_encoder()?;
    }
    let preview_config = crate::persist::read_config(run_dir)?;
    validate_v2_visual_style(
        &preview_config,
        options.style.mapping,
        options.style.field_mapping,
    )?;
    background(&preview_config)?;
    let HistoricalRun {
        config,
        world,
        book,
        replay,
        from,
        from_sha256: _,
        history_from,
        skipped,
        journal,
    } = recover_at(run_dir, at_tick)?;
    validate_v2_visual_style(&config, options.style.mapping, options.style.field_mapping)?;
    background(&config)?;
    let run = RenderedRun {
        run_dir: run_dir.display().to_string(),
        checkpoint: from,
        history_checkpoint: history_from,
        requested_at: Some(at_tick),
        skipped,
        journal,
        tick: world.tick().get(),
        digest: world.digest().to_hex(),
        pending: book.unfinished(),
    };
    draw(
        &config,
        world,
        Some((book, run, Some(replay))),
        options,
        clock,
        emit,
    )
}

/// `config`'s `[presentation] background`.
fn background(config: &ValidatedConfig) -> Result<[u8; 3], CoreError> {
    let background = &config.config().presentation.background;
    hex_rgb(background).ok_or_else(|| CoreError::NumericalInvalid {
        quantity: "presentation background",
        detail: format!("`{background}` is not #rrggbb"),
    })
}

/// Draw `world`, which `config` runs, per `options`: with `run`'s book, the
/// commands it holds apply at their ticks.
fn draw(
    config: &ValidatedConfig,
    mut world: World,
    run: Option<(CommandBook, RenderedRun, Option<JournalReplay>)>,
    options: &RenderOptions,
    clock: Instant,
    mut emit: impl FnMut(&RenderRecord),
) -> Result<(), CoreError> {
    let model = config.config();
    let background = background(config)?;
    let (mut commands, run) = run.map_or((None, None), |(book, run, replay)| {
        (Some((book, replay)), Some(Box::new(run)))
    });
    if let Some(workers) = options.cpu_workers {
        world.set_cpu_workers(workers)?;
    }
    let mut publisher = Publisher::new(&world, 3, || {})?;
    let viewer = publisher.feed().viewer(1)?;
    let founding = viewer.latest()?;
    let mut view = WorldView::for_epoch(&founding, options.size, background)?;
    view.set_style(options.style);
    view.set_preparation_threads(options.render_threads);
    let presentation = &model.presentation;
    view.set_bloom(
        presentation
            .bloom_enabled
            .then_some(presentation.bloom_strength),
    )?;
    view.set_point_radius(presentation.point_radius_pixels)?;
    if let Some(radius) = flife_engine::contact::body_radius(config) {
        view.set_body_radius(radius)?;
    }
    drop(founding);
    let (memory, encoders) = admit(&world, options, &publisher, &view)?;
    install(&mut world, options.controllers, memory.backend)?;
    let mut recording = if options.recording {
        Some(Recording::create(
            config,
            options,
            run.as_deref(),
            world.tick().get(),
        )?)
    } else {
        std::fs::create_dir_all(&options.out)
            .map_err(|error| io("create the frame directory", &options.out, &error))?;
        None
    };
    emit(&RenderRecord::Start {
        schema: RENDER_SCHEMA,
        memory,
        encoders,
        run,
    });
    let every = options.every.max(1);
    let mut frames = 0;
    // PNG encoding is the largest part of a frame and independent of every
    // other frame, so up to `encoders` frames encode on their own threads
    // while the world steps and the next frame renders. The bytes written
    // are the same; only when they are written changes.
    std::thread::scope(|scope| -> Result<(), CoreError> {
        let mut encoding = std::collections::VecDeque::new();
        for tick in 0..=options.ticks {
            if tick % every == 0 {
                publisher.offer(&world)?;
                let lease = viewer.latest()?;
                let started = Instant::now();
                if let Some(camera) = &options.camera {
                    let (viewport, _) = camera.viewport(view.viewport(), world.tick().get())?;
                    view.set_view(viewport)?;
                }
                let shown = CameraView {
                    center: view.viewport().center(),
                    zoom: view.viewport().zoom(),
                };
                view.show(&lease)?;
                let live = lease.len();
                let (mean_speed, top_speed) = speeds(lease.velocities());
                drop(lease);
                let rgba = view.render_rgba8(options.render_threads.get())?;
                let path = options.out.join(options.frame_name(frames));
                if encoding.len() >= encoders {
                    finish(encoding.pop_front(), recording.as_mut(), &mut emit)?;
                }
                let [width, height] = options.size;
                let tick = world.tick().get();
                let frame = frames;
                encoding.push_back(scope.spawn(move || {
                    let png =
                        fmn_codec::png::encode_rgba8(width, height, &rgba, CompressionLevel::Fast);
                    let sha256 = options.recording.then(|| Sha256Digest::of(&png).to_hex());
                    std::fs::write(&path, png)
                        .map_err(|error| io("write a frame", &path, &error))?;
                    Ok(RenderRecord::Frame {
                        schema: RENDER_SCHEMA,
                        frame,
                        tick,
                        live,
                        mean_speed,
                        top_speed,
                        view: shown,
                        path: path.display().to_string(),
                        sha256,
                        render_seconds: started.elapsed().as_secs_f64(),
                    })
                }));
                frames += 1;
            }
            if tick < options.ticks {
                advance(&mut world, commands.as_mut())?;
            }
        }
        while let Some(handle) = encoding.pop_front() {
            finish(Some(handle), recording.as_mut(), &mut emit)?;
        }
        Ok(())
    })?;
    let video = match &options.video {
        Some(video) => {
            encode(options, video, frames)?;
            Some(video.display().to_string())
        }
        None => None,
    };
    let digest = world.digest().to_hex();
    if let Some(recording) = recording {
        recording.publish(
            world.tick().get(),
            &digest,
            commands.as_ref().map(|(book, _)| book),
        )?;
    }
    emit(&RenderRecord::End {
        schema: RENDER_SCHEMA,
        frames,
        tick: world.tick().get(),
        digest,
        video,
        mapping: options.style.mapping.name(),
        meaning: options.style.mapping.meaning(),
        look: options.style.look.name(),
        particles: options.style.particles.name(),
        field: options.style.field,
        field_mapping: options.style.field_mapping.name(),
        camera: options.camera.clone(),
        projection: Box::new(RenderProjection::of(config)),
        controllers: ControllerSummary::of(&world),
        wall_seconds: clock.elapsed().as_secs_f64(),
    });
    Ok(())
}

/// Publish `world`'s next tick as a session owner does: the commands `book`
/// holds due at the committed tick are sealed, applied in order and
/// recorded as applied.
fn advance(
    world: &mut World,
    commands: Option<&mut (CommandBook, Option<JournalReplay>)>,
) -> Result<(), CoreError> {
    let committed = world.tick();
    let (book, sealed) = match commands {
        Some((book, Some(replay))) => {
            return replay.advance_to(world, book, committed.next()?);
        }
        Some((book, None)) => {
            let sealed = book.seal(committed)?;
            (Some(book), sealed)
        }
        None => (None, Vec::new()),
    };
    let interventions: Vec<Intervention> = sealed.iter().map(|&(_, i)| i).collect();
    match world.step_with(&interventions)? {
        Stepped::Published(report) => book.map_or(Ok(()), |book| book.published(&report, &sealed)),
        Stepped::Paused(shortfall) => Err(CoreError::StateConflict {
            operation: "render",
            detail: format!(
                "the world paused at tick {}: {shortfall:?}",
                committed.get()
            ),
        }),
    }
}

/// The most frames encoding at once: enough to keep pace with rendering,
/// and a bound on the frames held in memory.
pub const ENCODERS: usize = 4;

/// The most one frame being encoded holds per pixel (FL-043): its RGBA8
/// pixels, 4 bytes, and the PNG encoder's working set, which holds the
/// filtered rows, the compressor's copy of them, its match chains and
/// tokens, and the stream and file it writes. Measured on the pinned
/// FrankenManim encoder: at most 44 bytes a pixel on incompressible noise
/// from 640 x 360 to 1920 x 1080, and 24 on a flat frame.
pub const ENCODING_BYTES_PER_PIXEL: u64 = 4 + 48;

/// What one frame being encoded holds whatever its size: the compressor's
/// hash table and its thread. Measured at under 1 MiB.
pub const ENCODING_BYTES_FIXED: u64 = 2 << 20;

/// What `encoders` frames being encoded at once hold at `size`.
#[must_use]
pub fn encoding_bytes(size: [u32; 2], encoders: usize) -> u64 {
    let [width, height] = size.map(u64::from);
    width
        .saturating_mul(height)
        .saturating_mul(ENCODING_BYTES_PER_PIXEL)
        .saturating_add(ENCODING_BYTES_FIXED)
        .saturating_mul(encoders as u64)
}

/// Admit `world`'s render (FL-043). The observers' term is the feed's epoch
/// slots as reserved; the view's own buffers, one frame's job and the CPU
/// route's frame buffers ([`WorldView::reserved_bytes`],
/// [`WorldView::frame_bytes`], [`WorldView::offline_bytes`]); and the
/// frames being encoded ([`encoding_bytes`]). [`ENCODERS`] frames encode at
/// once, or as many as the budget leaves room for, one at least, so a
/// small budget slows a render before it refuses one. The backend gets
/// what remains.
fn admit(
    world: &World,
    options: &RenderOptions,
    publisher: &Publisher,
    view: &WorldView,
) -> Result<(MemoryAdmission, usize), CoreError> {
    let drawing = total([
        publisher.reserved_bytes(),
        view.reserved_bytes(),
        view.frame_bytes(),
        view.offline_bytes(options.render_threads.get()),
    ]);
    let observers = |encoders| drawing.saturating_add(encoding_bytes(options.size, encoders));
    for encoders in (2..=ENCODERS).rev() {
        if let Ok(memory) =
            crate::memory::admit(world, options.controllers, None, observers(encoders))
        {
            return Ok((memory, encoders));
        }
    }
    crate::memory::admit(world, options.controllers, None, observers(1)).map(|memory| (memory, 1))
}

/// Wait for one frame's encoder and pass on its result.
fn finish(
    handle: Option<std::thread::ScopedJoinHandle<'_, Result<RenderRecord, CoreError>>>,
    recording: Option<&mut Recording<'_>>,
    emit: &mut impl FnMut(&RenderRecord),
) -> Result<(), CoreError> {
    if let Some(handle) = handle {
        let record = handle.join().map_err(|_| CoreError::StateConflict {
            operation: "encode a frame",
            detail: "a frame encoder panicked".to_owned(),
        })??;
        if let Some(recording) = recording {
            recording.frame(&record)?;
        }
        emit(&record);
    }
    Ok(())
}

/// Stream in encoder completion order (the queue is drained oldest first).
/// Only a completed render, including any requested video, gets a manifest.
struct Recording<'a> {
    file: BufWriter<tempfile::NamedTempFile>,
    options: &'a RenderOptions,
    timestep: TimeStep,
    start_tick: u64,
}

impl<'a> Recording<'a> {
    fn create(
        config: &ValidatedConfig,
        options: &'a RenderOptions,
        run: Option<&RenderedRun>,
        tick: u64,
    ) -> Result<Self, CoreError> {
        let dir = &options.out;
        let failed = |err| io("create the recording", dir, &err);
        if let Some(parent) = dir.parent() {
            std::fs::create_dir_all(parent).map_err(failed)?;
        }
        std::fs::create_dir(dir).map_err(failed)?;
        let mut file = BufWriter::new(tempfile::NamedTempFile::new_in(dir).map_err(failed)?);
        let timestep = config.report().timestep;
        let header = serde_json::json!({
            "schema": "frankenlife.render-recording.v1", "mode": "simulation-time",
            "config_hash": config.config_hash().to_hex(), "name": config.config().name,
            "seed": config.config().seed, "model": config.config().model, "run": run,
            "start_tick": tick, "seconds_per_tick": timestep.seconds_per_tick(), "sample_every_ticks": options.every.max(1),
            "frames_per_second": options.fps.max(1), "size": options.size,
            "renderer": "FrankenManim CPU reference", "camera": options.camera,
            "look": options.style.look.name(), "particles": options.style.particles.name(),
            "field": options.style.field, "projection": RenderProjection::of(config),
        });
        // Write the known fields before opening the unbounded frames array.
        file.write_all(b"{").map_err(failed)?;
        if let serde_json::Value::Object(fields) = header {
            for (key, value) in fields {
                write!(file, "\"{key}\":{value},").map_err(failed)?;
            }
        }
        file.write_all(b"\"frames\":[").map_err(failed)?;
        Ok(Self {
            file,
            options,
            timestep,
            start_tick: tick,
        })
    }

    fn frame(&mut self, record: &RenderRecord) -> Result<(), CoreError> {
        let RenderRecord::Frame {
            frame,
            tick,
            live,
            view,
            sha256: Some(sha256),
            ..
        } = record
        else {
            return Err(CoreError::StateConflict {
                operation: "write a recording frame",
                detail: "a recorded PNG must have its digest".into(),
            });
        };
        let failed = |err| io("write a recording frame", &self.options.out, &err);
        let row = serde_json::json!({
            "frame": frame, "tick": tick, "live": live,
            "wall_seconds": *frame as f64 / f64::from(self.options.fps.max(1)),
            "sim_seconds": self.timestep.seconds(TickSpan::new(*tick)), "slots": 1,
            "camera_center": view.center, "camera_zoom": view.zoom,
            "mapping": self.options.style.mapping.name(), "field_mapping": self.options.style.field_mapping.name(),
            "file": self.options.frame_name(*frame), "sha256": sha256,
        });
        if *frame != 0 {
            self.file.write_all(b",").map_err(failed)?;
        }
        serde_json::to_writer(&mut self.file, &row).map_err(|err| failed(err.into()))
    }

    fn publish(
        mut self,
        tick: u64,
        digest: &str,
        book: Option<&CommandBook>,
    ) -> Result<(), CoreError> {
        let path = self.options.out.join("manifest.json");
        let failed = |err| io("publish the recording", &path, &err);
        self.file.write_all(b"],\"applied\":[").map_err(failed)?;
        // A recovered book also holds the history before this clip. Select on
        // the publication boundary, including a command visible in frame zero.
        // Stream from the book so a long export needs no second event buffer.
        if let Some(book) = book {
            let mut first = true;
            for cursor in 0..book.outcome_cursor() {
                let Some((
                    id,
                    Outcome::Applied {
                        tick: boundary,
                        published,
                        epoch,
                        applied,
                        ..
                    },
                )) = book.outcome_at(cursor)
                else {
                    continue;
                };
                if !(self.start_tick..=tick).contains(&published.get()) {
                    continue;
                }
                let command = book.command(id).ok_or_else(|| CoreError::StateConflict {
                    operation: "publish the recording",
                    detail: format!("missing command for applied outcome {cursor}"),
                })?;
                if !first {
                    self.file.write_all(b",").map_err(failed)?;
                }
                first = false;
                let row = serde_json::json!({
                    "command": id.get().to_string(),
                    "session": command.session.get().to_string(),
                    "content_sha256": command.content_hash().to_hex(),
                    "cursor": cursor.to_string(),
                    "epoch": epoch.get().to_string(),
                    "tick": boundary.get(), "published": published.get(), "energy": applied,
                    "intervention": crate::commands::CommandIntervention::from(command.intervention),
                });
                serde_json::to_writer(&mut self.file, &row).map_err(|err| failed(err.into()))?;
            }
        }
        writeln!(self.file, "],\"end_tick\":{tick},\"digest\":\"{digest}\"}}").map_err(failed)?;
        let file = self
            .file
            .into_inner()
            .map_err(|err| failed(err.into_error()))?;
        file.as_file().sync_all().map_err(failed)?;
        file.persist_noclobber(&path)
            .map_err(|err| failed(err.error))?;
        Ok(())
    }
}

/// The mean and largest of `velocities`' magnitudes; zeros when empty.
fn speeds(velocities: &[[f32; 2]]) -> (f64, f64) {
    let (sum, top) = velocities
        .iter()
        .fold((0.0, 0.0_f64), |(sum, top), [x, y]| {
            let speed = f64::from(*x).hypot(f64::from(*y));
            (sum + speed, top.max(speed))
        });
    let mean = if velocities.is_empty() {
        0.0
    } else {
        sum / velocities.len() as f64
    };
    (mean, top)
}

/// The external encoder `flife render --video` runs: `ffmpeg` on the
/// `PATH`, listing a `libx264` encoder. Returns ffmpeg's version line.
///
/// # Errors
/// [`CoreError::MissingCapability`] when ffmpeg cannot be run, exits with
/// an error, or lists no libx264 encoder.
pub fn video_encoder() -> Result<String, CoreError> {
    let ffmpeg = |args: &[&str]| -> Result<String, CoreError> {
        let output = std::process::Command::new("ffmpeg")
            .args(args)
            .output()
            .map_err(|error| CoreError::MissingCapability {
                capability: format!("ffmpeg, to encode a video: {error}"),
            })?;
        if output.status.success() {
            Ok(String::from_utf8_lossy(&output.stdout).into_owned())
        } else {
            Err(CoreError::MissingCapability {
                capability: format!(
                    "ffmpeg, to encode a video: `ffmpeg {}` exited with {}",
                    args.join(" "),
                    output.status
                ),
            })
        }
    };
    let encoders = ffmpeg(&["-hide_banner", "-encoders"])?;
    if !encoders
        .lines()
        .any(|line| line.split_whitespace().nth(1) == Some("libx264"))
    {
        return Err(CoreError::MissingCapability {
            capability: "ffmpeg's libx264 encoder, to encode a video: this ffmpeg lists none"
                .to_owned(),
        });
    }
    let version = ffmpeg(&["-version"])?;
    Ok(version.lines().next().unwrap_or_default().trim().to_owned())
}

/// Encode `frames/frame-%06d.png` into an H.264 MP4 with `ffmpeg`
/// ([`PNG_TO_H264`]).
fn encode(options: &RenderOptions, video: &Path, count: u64) -> Result<(), CoreError> {
    let mut command = std::process::Command::new("ffmpeg");
    command
        .args(["-y", "-loglevel", "error", "-framerate"])
        .arg(options.fps.max(1).to_string())
        .arg("-i")
        .arg(
            options
                .out
                .join(format!("{}-%06d.png", options.frame_prefix())),
        )
        .arg("-frames:v")
        .arg(count.to_string())
        .args(PNG_TO_H264)
        .arg(video);
    run_encoder(&mut command)
}

/// What `flife render --video` asks of ffmpeg after its PNG frames. The
/// sRGB frames are converted to BT.709 limited range 4:2:0 with left chroma
/// siting, as the Studio export's y4m is (fmn-frame's `rgba_to_nv12`), and
/// tagged as such. They are then compressed as [`Y4M_TO_H264`] compresses.
/// Left to itself, ffmpeg converted with BT.601 and tagged no matrix, which
/// players read as BT.709 at HD sizes.
pub const PNG_TO_H264: [&str; 12] = [
    "-vf",
    "scale=out_color_matrix=bt709:out_range=tv:out_chroma_loc=left,format=yuv420p,\
     setparams=range=tv:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709",
    "-c:v",
    "libx264",
    "-pix_fmt",
    "yuv420p",
    "-crf",
    "18",
    "-chroma_sample_location",
    "left",
    "-movflags",
    "+faststart",
];

/// What [`encode_y4m`] asks of ffmpeg after its input. The frames are
/// tagged with what the Studio export's y4m holds and its header cannot
/// say: BT.709 primaries, sRGB-encoded, BT.709 matrix, limited range (the
/// header's `C420mpeg2` says left chroma siting). Not a sample is
/// converted. They are then compressed as H.264 (libx264, CRF 18) 4:2:0,
/// into an MP4 whose index comes first.
pub const Y4M_TO_H264: [&str; 12] = [
    "-vf",
    "setparams=range=tv:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709",
    "-c:v",
    "libx264",
    "-pix_fmt",
    "yuv420p",
    "-crf",
    "18",
    "-chroma_sample_location",
    "left",
    "-movflags",
    "+faststart",
];

/// Encode the Studio export's y4m video `source` into the new MP4 `video`
/// with the ffmpeg on the `PATH` ([`Y4M_TO_H264`]). Every frame is kept,
/// at the y4m's rate.
///
/// # Errors
/// [`CoreError::MissingCapability`] when ffmpeg cannot be run;
/// [`CoreError::StateConflict`] when it fails, as it does when `video`
/// exists (ffmpeg's `-n`).
pub fn encode_y4m(source: &Path, video: &Path) -> Result<(), CoreError> {
    let mut command = std::process::Command::new("ffmpeg");
    command
        .args(["-n", "-loglevel", "error", "-i"])
        .arg(source)
        .args(Y4M_TO_H264)
        .arg(video);
    run_encoder(&mut command)
}

/// Run an ffmpeg encode to its end.
fn run_encoder(command: &mut std::process::Command) -> Result<(), CoreError> {
    let output = command
        .output()
        .map_err(|error| CoreError::MissingCapability {
            capability: format!("ffmpeg, to encode a video: {error}"),
        })?;
    if output.status.success() {
        Ok(())
    } else {
        Err(CoreError::StateConflict {
            operation: "encode video",
            detail: format!(
                "ffmpeg exited with {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            ),
        })
    }
}

fn io(operation: &'static str, path: &Path, error: &std::io::Error) -> CoreError {
    CoreError::StateConflict {
        operation,
        detail: format!("{}: {error}", path.display()),
    }
}
