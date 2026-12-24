//! `flife-studio`: the live world in a native window (FL-018; plan §13.6).
//!
//! Every line on standard output is one `frankenlife.studio.v1` record: an
//! `open`, then a `status` per session status, a `view` per style change,
//! a `selection` each time the selected organism changes (a click, or the
//! selected organism gone from a newer epoch), an `inspected` record for
//! each organism a click selects, and about once a second while it stays
//! selected and the world runs (FL-021: it at the session's committed
//! boundary `tick`, selected on the epoch of `seen_tick`), a `brush` each
//! time the armed brush changes, a `submitted` record for each brush click
//! the session accepted as a command (FL-022: the boundary of
//! `effective_tick` it applies at) and a `finished` record when it applied
//! (the tick, the published tick and the energy it moved) or was cancelled,
//! a `frame` summary about once a second and, while `[presentation]
//! show_clock_telemetry` is set, a `clock` record beside it (plan §12.2:
//! ticks committed per wall second, the simulation-time to wall-time
//! ratio, frames presented per second and the display's backlog in ticks),
//! then an `end` with the committed world's digest and the frames' times
//! (FL-024's G6 evidence: the median, 95th and 99th percentiles and the
//! longest of each frame's work, from draining input to the overlay set,
//! without the wait for the next frame). The window draws the
//! same state as text in its top-left corner: running or paused at the
//! shown tick, the clocks while they are reported, the colour mapping's key
//! (FL-019), the armed brush and the selected organism (FL-024), and under
//! them that organism's last inspection (FL-021's panel). An error
//! is one `frankenlife.error.v1` record on standard error. Exit status: 0
//! after a clean close, 2 for an unreadable or invalid configuration or a
//! window that cannot open, 1 for any later failure.
//!
//! `--offscreen SECONDS` runs the same loop with no window for that long
//! (FL-024's frame study): each frame is rendered through the same Metal
//! route and read back, at `--scale` pixels a point, and nothing posts
//! input but `--offscreen-zooms`' camera moves.
//!
//! Each frame is drawn on the device while the next is prepared, and shown
//! one frame later (FL-034); `--serial-frames` draws and shows each before
//! preparing the next. The pixels are the same either way.
//!
//! `--timeline FILE` records the session's presentation timeline (FL-023,
//! plan §13.8) to FILE, which must not exist: one `frankenlife.timeline.v1`
//! record a line, written as the frames go, closing with an `end` record
//! when the Studio closes cleanly. `--export TIMELINE --out DIR` opens no
//! Studio and no window. It replays TIMELINE headless through the same
//! Metal route and writes each frame as a PNG into DIR, which must not
//! exist. It also writes the frames on a constant `--export-fps` clock (the
//! configuration's `[presentation] frames_per_second` by default) as y4m,
//! with `--export-mp4` that video as H.264 MP4 through the ffmpeg on the
//! `PATH`, and a `frankenlife.export.v1` manifest. Then it prints one
//! `export` record.
//!
//! `--run DIR` keeps the session in run directory DIR (FL-024), which must
//! be absent or empty: the configuration, the command journal (every brush
//! applied is a journaled command) and checkpoints, as `flife run
//! --run-dir` keeps them, so `flife resume`, `flife branch` and `flife
//! inspect` take it. The `open` record names it and its checkpoint
//! admission, a `checkpoint` record follows each checkpoint published (the
//! founding one, one as the committed tick passes each multiple of the
//! interval, and the closing boundary's), and the window's telemetry names
//! the newest checkpoint's tick. Closing suspends the session: a command
//! still pending stays pending, to apply when the run is resumed. The
//! statuses reported while the Studio closes are printed before `end`.
//!
//! `--resume DIR` opens such a run again, with the configuration DIR holds
//! (no configuration is named): the newest checkpoint that restores, the
//! command journal replayed past it, as `flife resume` recovers it. The
//! `open` record's `resumed` names that checkpoint (null for the founding
//! world), those passed over and the tick the session opened at; it is kept
//! on in DIR, its checkpoints continuing the run's. With `--timeline`, the
//! timeline's header names where the session started: DIR's absolute path,
//! the checkpoint restored and the tick opened at. The checkpoint is pinned
//! so retention keeps it, and `--export` (with DIR's `config.toml` as the
//! configuration) restores it and replays from there. New resumed timelines
//! also record the checkpoint's SHA-256. After moving the run, pass its new
//! location as `--export-source-run DIR`; replay verifies the recorded
//! checkpoint before creating the export.

#![forbid(unsafe_code)]

mod live_study;

use std::io::{BufWriter, Write};
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::{ArgMatches, CommandFactory, FromArgMatches, Parser};
use flife_backend_metal::ControllerChoice;
use flife_cli::{CameraPath, CheckpointAdmission, InspectedLayer, InspectedWeights};
use flife_core::memory::MemoryAdmission;
use flife_core::schema::Scope;
use flife_core::{
    CoreError, FeatureOverride, RunConfig, Tick, V2Feature, ValidatedConfig,
    apply_feature_overrides,
};
use flife_engine::{Followed, OrganismSnapshot, ReproductionOutcome};
use flife_render::{AffinityProjection, Metrics};
use flife_runtime::Outcome;
use flife_studio::{
    Brush, BrushPreview, CameraInput, CameraTimes, CinemaOptions, ClockMeter, ClockReading,
    ColorMapping, End, ExportManifest, ExportMode, FieldMapping, FrameTimeSummary, FrameTimes,
    Inspected, Intent, Look, Measuring, OverlayState, Particles, Resumed, STUDIO_SCHEMA, Status,
    Stroke, Studio, StudioOptions, Style, Surface, Telemetry, TimelineRecord, legends,
    overlay_text, parse_cinema_resolution, source_lines, write_timeline_record,
};
use fmn_render::metal::{InputEvent, LogicalPoint, Modifiers, ScrollUnit};
use serde::Serialize;

const ERROR_SCHEMA: &str = "frankenlife.error.v1";

#[derive(Debug, Parser)]
#[command(
    name = "flife-studio",
    version,
    about = "FrankenLife's Studio: the live world in a native window"
)]
struct Cli {
    /// The configuration or preset, as TOML; with `--resume` or
    /// `--list-features`, none.
    #[arg(
        required_unless_present_any = ["resume", "list_features"],
        conflicts_with_all = ["resume", "list_features"]
    )]
    config: Option<PathBuf>,
    /// Content width in points; `[presentation] width` by default.
    #[arg(long, requires = "height")]
    width: Option<u32>,
    /// Content height in points; `[presentation] height` by default.
    #[arg(long, requires = "width")]
    height: Option<u32>,
    /// Keep the window at its opening size.
    #[arg(long)]
    fixed: bool,
    /// Open paused; Space starts the world.
    #[arg(long)]
    paused: bool,
    /// Threads for the world's field and organism phases: a count, or
    /// `auto` (the default) for one per available core, up to 16. No result
    /// depends on it.
    #[arg(long, default_value = "auto", value_parser = parse_workers)]
    cpu_workers: NonZeroUsize,
    /// Host threads the live Studio prepares each frame on (FrankenManim's
    /// compile of the frame's dots, tile lists and bins). The default is 8,
    /// or this host's cores when fewer. No frame depends on it.
    #[arg(long, value_name = "THREADS")]
    preparation_threads: Option<NonZeroUsize>,
    /// Where due controllers are evaluated: `metal`, `cpu` (the reference),
    /// `torch` (FrankenTorch's CPU kernel on the world's workers), or `auto`
    /// (the default): Metal where this host has it and the world uses at
    /// most 16 CPU workers, else `torch` at most 64 on Apple silicon (4
    /// elsewhere) or, there, from 25,000 organisms. No result depends on it.
    #[arg(long, default_value = "auto")]
    controllers: ControllerChoice,
    /// What the organisms' colour means: `lineage`, `energy`, `generation`,
    /// `motion`, `topology`, `affinity`, `lineage-energy`, `cell-state`, or
    /// `polarity` (or a registered name such as `founder-lineage-v1`,
    /// `cell-state-v1`, or `polarity-v1`). The default is the configuration's
    /// `[presentation] color_mapping`. Keys 1 to 9 change it (`8` and `9`
    /// require `field-ecology-v2` with `v2-visual-mappings`).
    #[arg(long)]
    color: Option<ColorMapping>,
    /// `glow` (the default), `raw`: no halos and a linear grey field, or
    /// `sphere`: raw with each organism lit as a sphere. R cycles them.
    #[arg(long, default_value = "glow")]
    look: Look,
    /// Draw organism density per screen bin instead of dots. D switches.
    #[arg(long)]
    density: bool,
    /// Hide the energy field. F switches.
    #[arg(long)]
    no_field: bool,
    /// Hide physical stone/barrier wall overlays on V3–V7 worlds. B switches.
    #[arg(long)]
    no_barriers: bool,
    /// What the field's colour means: `energy` (the default),
    /// `composition`, its mean chemical composition coloured as the
    /// affinity mapping colours organisms, `component-C`, moment channel
    /// C (0 to 31) per unit energy from blue (-1) to red (+1), or (when
    /// `v2-visual-mappings` is enabled) `trail-carrier` or
    /// `vascular-conductance`. C switches, `[` and `]` choose the channel.
    #[arg(long, default_value = "energy")]
    field_mapping: FieldMapping,
    /// Run for SECONDS wall seconds with no window, then close: each frame
    /// is rendered through the same Metal route and read back, and nothing
    /// posts input (FL-024's frame study).
    #[arg(long, value_name = "SECONDS", value_parser = parse_seconds)]
    offscreen: Option<f64>,
    /// Measure actual scientific work and presentations in a native window
    /// for SECONDS after warmup, emit a live-interval record and close.
    #[arg(long, value_name = "SECONDS", conflicts_with_all = ["offscreen", "export", "list_features"])]
    live_seconds: Option<NonZeroU64>,
    /// Run the native window this many seconds before measuring it.
    #[arg(long, value_name = "SECONDS", requires = "live_seconds")]
    live_warmup_seconds: Option<u64>,
    /// Device pixels a point offscreen, as a screen's backing scale.
    #[arg(long, default_value = "2", requires = "offscreen")]
    scale: NonZeroU32,
    /// Offscreen, a camera move arrives in every third frame interval, at a
    /// moment drawn uniformly over it (a fixed seed): a scroll of 4 points
    /// at the content's centre, zooming in and out in turn. The `end`
    /// record's `camera_latency` is each one's time from its arrival to the
    /// end of the frame that drew it (G6). A move that arrives during a
    /// frame's work waits for the next frame, as a native queue holds it.
    #[arg(long, requires = "offscreen")]
    offscreen_zooms: bool,
    /// Draw each frame and show it before preparing the next. By default a
    /// frame is drawn on the device while the next is prepared and shown
    /// one frame later (FL-034), so a frame takes about the longer of the
    /// host's work and the device's rather than both; the pixels are the
    /// same.
    #[arg(long)]
    serial_frames: bool,
    /// Record the session's presentation timeline (FL-023) to FILE, which
    /// must not exist.
    #[arg(long, value_name = "FILE", conflicts_with = "export")]
    timeline: Option<PathBuf>,
    /// Open no Studio: replay the timeline TIMELINE headless and export
    /// its frames, video and manifest to `--out` (FL-023).
    #[arg(
        long,
        value_name = "TIMELINE",
        requires = "out",
        conflicts_with = "offscreen"
    )]
    export: Option<PathBuf>,
    /// The export's directory, which must not exist.
    #[arg(long, value_name = "DIR", requires = "export")]
    out: Option<PathBuf>,
    /// The exported video's constant rate; the configuration's
    /// `[presentation] frames_per_second` by default.
    #[arg(long, value_name = "FPS", requires = "export")]
    export_fps: Option<NonZeroU32>,
    /// Also encode the exported video as H.264 into `capture.mp4`, with
    /// the ffmpeg on the `PATH`, which must list libx264. It is checked
    /// before anything is written.
    #[arg(long, requires = "export")]
    export_mp4: bool,
    /// Encode capture.mp4 during replay and keep the lossless PNG frames.
    /// Pipes the raw video to ffmpeg without creating capture.y4m.
    #[arg(long, requires = "export", conflicts_with = "export_mp4")]
    export_stream_mp4: bool,
    /// Override the exported Cinema frame resolution (`1080p`, `4k`
    /// (`3840x2160`), `4k-square` (`2160x2160`), or `WIDTHxHEIGHT`, FL-050).
    /// Admitted up front against `[execution] maximum_total_bytes` (FL-043,
    /// INV-15).
    #[arg(long, value_name = "1080p|4k|4k-square|WxH", requires = "export", value_parser = parse_cinema_resolution)]
    export_size: Option<[u32; 2]>,
    /// Export in exact simulation-time mode (FL-050, plan §13.8): sample one
    /// frame every N committed ticks (0 dropped, 0 repeated video slots).
    /// Uses the FrankenManim CPU renderer on hosts without Metal.
    #[arg(long, value_name = "TICKS", requires = "export")]
    export_every_ticks: Option<NonZeroU64>,
    /// Sample only this inclusive absolute tick range. Frame zero shows START.
    /// END is sampled when it falls on the requested cadence.
    #[arg(long, value_name = "START..=END", requires = "export_every_ticks", value_parser = parse_export_tick_range)]
    export_tick_range: Option<[u64; 2]>,
    /// JSON camera keyframe path (`flife render --camera` format) evaluated
    /// smoothly across integer ticks during Cinema export (FL-050, G10).
    #[arg(long, value_name = "FILE", requires = "export")]
    export_camera: Option<PathBuf>,
    /// Read a resumed timeline's checkpoint from this relocated run. Its
    /// contents must match the checkpoint SHA-256 recorded in the timeline.
    #[arg(long, value_name = "DIR", requires = "export")]
    export_source_run: Option<PathBuf>,
    /// Keep the session in run directory DIR (FL-024), which must be
    /// absent or empty: `flife resume`, `branch` and `inspect` take it.
    #[arg(long, value_name = "DIR", conflicts_with = "export")]
    run: Option<PathBuf>,
    /// Resume the run kept in run directory DIR, as `flife resume` does,
    /// and keep it on there (FL-024).
    #[arg(
        long,
        value_name = "DIR",
        conflicts_with_all = ["run", "export"]
    )]
    resume: Option<PathBuf>,
    /// Disable one or more `field-ecology-v2` feature slugs or aliases
    /// (`all-v2`, `bundle-a`, `bundle-b`), comma-separated or repeated.
    /// Founding-only: refused with `--resume` (`INV-14`) and on v1 models.
    #[arg(long, value_name = "FEATURE[,...]", conflicts_with = "resume")]
    disable: Vec<String>,
    /// Enable one or more `field-ecology-v2` feature slugs or aliases,
    /// applied in exact command-line order with `--disable` and `--v1-compat`.
    /// Founding-only: refused with `--resume` (`INV-14`) and on v1 models.
    #[arg(long, value_name = "FEATURE[,...]", conflicts_with = "resume")]
    enable: Vec<String>,
    /// Disable all 21 `field-ecology-v2` features (equivalent to
    /// `--disable all-v2`), applied in exact command-line order.
    /// Founding-only: refused with `--resume` (`INV-14`) and on v1 models.
    #[arg(long, action = clap::ArgAction::Count, conflicts_with = "resume")]
    v1_compat: u8,
    /// Print all 21 `field-ecology-v2` feature slugs, default profile
    /// memberships, `INV-08` status, and ABI impact, then exit.
    #[arg(
        long,
        conflicts_with_all = [
            "resume",
            "run",
            "timeline",
            "export",
            "offscreen",
            "disable",
            "enable",
            "v1_compat",
            "ab",
        ]
    )]
    list_features: bool,
    /// Directory where live V3–V7 Studio saves `S` checkpoints and `P` PNG screenshots
    /// (defaults to the current working directory; refused on V1/V2 sessions, which use `--run DIR`).
    #[arg(
        long,
        visible_alias = "checkpoint-dir",
        value_name = "DIR",
        conflicts_with_all = ["resume", "list_features", "run", "export"]
    )]
    save_dir: Option<PathBuf>,
    /// Repeatable modular A/B switches (`KEY=VALUE`) when opening a
    /// `field-ecology-v7`, `v6`, `v5`, `v4`, or `v3` preset (refused on sealed checkpoints, `INV-14`).
    #[arg(long = "ab", value_name = "KEY=VALUE", conflicts_with_all = ["resume", "run", "export"])]
    ab: Vec<String>,
}

/// Extract `--disable`, `--enable`, and `--v1-compat` overrides in exact
/// left-to-right command-line order so combinations like
/// `--disable all-v2 --enable so2-motor` and `--enable so2-motor --v1-compat`
/// resolve unambiguously.
fn extract_feature_overrides(cli: &Cli, matches: &ArgMatches) -> Vec<FeatureOverride> {
    let mut ordered: Vec<(usize, FeatureOverride)> = Vec::new();
    if let Some(indices) = matches.indices_of("disable") {
        for (index, value) in indices.zip(&cli.disable) {
            ordered.push((index, FeatureOverride::Disable(value.clone())));
        }
    }
    if let Some(indices) = matches.indices_of("enable") {
        for (index, value) in indices.zip(&cli.enable) {
            ordered.push((index, FeatureOverride::Enable(value.clone())));
        }
    }
    // Clap's `ArgAction::Count` records the index of the final `--v1-compat`
    // occurrence, which is exact because `V1Compat` is a total reset: every
    // earlier `--enable`/`--disable` still stays in `ordered` for validation.
    if cli.v1_compat > 0
        && matches.value_source("v1_compat") == Some(clap::parser::ValueSource::CommandLine)
        && let Some(indices) = matches.indices_of("v1_compat")
    {
        for index in indices {
            ordered.push((index, FeatureOverride::V1Compat));
        }
    }
    ordered.sort_by_key(|(index, _)| *index);
    ordered.into_iter().map(|(_, item)| item).collect()
}

/// A timeline file being written (`--timeline`).
struct TimelineFile {
    path: PathBuf,
    out: BufWriter<std::fs::File>,
}

impl TimelineFile {
    fn create(path: &Path) -> Result<Self, CoreError> {
        let file = std::fs::File::create_new(path)
            .map_err(|error| storage("create the timeline", path, &error))?;
        Ok(Self {
            path: path.to_owned(),
            out: BufWriter::new(file),
        })
    }

    fn write<'a>(
        &mut self,
        records: impl IntoIterator<Item = &'a TimelineRecord>,
    ) -> Result<(), CoreError> {
        for record in records {
            write_timeline_record(&mut self.out, record)
                .map_err(|error| storage("write the timeline", &self.path, &error))?;
        }
        Ok(())
    }

    /// Write the last `records` and make the file durable.
    fn finish<'a>(
        mut self,
        records: impl IntoIterator<Item = &'a TimelineRecord>,
    ) -> Result<(), CoreError> {
        self.write(records)?;
        let path = self.path;
        let file = self
            .out
            .into_inner()
            .map_err(|error| storage("write the timeline", &path, error.error()))?;
        file.sync_all()
            .map_err(|error| storage("write the timeline", &path, &error))
    }
}

fn storage(operation: &'static str, path: &Path, error: &std::io::Error) -> CoreError {
    CoreError::StorageFailed {
        operation,
        path: path.display().to_string(),
        reason: error.to_string(),
    }
}

fn parse_export_tick_range(text: &str) -> Result<[u64; 2], String> {
    let (start, end) = text
        .split_once("..=")
        .ok_or_else(|| format!("expected START..=END, got `{text}`"))?;
    let start = start
        .parse::<u64>()
        .map_err(|_| format!("invalid starting tick `{start}`"))?;
    let end = end
        .parse::<u64>()
        .map_err(|_| format!("invalid ending tick `{end}`"))?;
    if start > end {
        return Err(format!("starting tick {start} exceeds ending tick {end}"));
    }
    Ok([start, end])
}

/// `--export`: replay `timeline` and export it to `out`.
fn export_timeline(config: &ValidatedConfig, cli: &Cli, timeline: &Path, out: &Path) -> ExitCode {
    let text = match std::fs::read_to_string(timeline) {
        Ok(text) => text,
        Err(error) => {
            let error = storage("read the timeline", timeline, &error);
            return fail(error.kind(), error.to_string(), 2);
        }
    };
    let camera = match &cli.export_camera {
        Some(path) => {
            let json = match std::fs::read_to_string(path) {
                Ok(json) => json,
                Err(error) => {
                    let error = storage("read the export camera path", path, &error);
                    return fail(error.kind(), error.to_string(), 2);
                }
            };
            match CameraPath::from_json(&json) {
                Ok(camera) => Some(camera),
                Err(error) => return fail(error.kind(), error.to_string(), 2),
            }
        }
        None => None,
    };
    let configured = config.config().presentation.frames_per_second;
    let options = CinemaOptions {
        frames_per_second: cli
            .export_fps
            .unwrap_or_else(|| NonZeroU32::new(configured).unwrap_or(NonZeroU32::MIN)),
        cpu_workers: Some(cli.cpu_workers),
        mp4: cli.export_mp4,
        mode: cli
            .export_every_ticks
            .map_or(ExportMode::LiveCapture, |every_ticks| {
                match cli.export_tick_range {
                    Some([start_tick, end_tick]) => ExportMode::SimulationInterval {
                        start_tick,
                        end_tick,
                        every_ticks,
                    },
                    None => ExportMode::SimulationTime { every_ticks },
                }
            }),
        resolution: cli.export_size,
        pixels_per_point: None,
        camera,
        source_run: cli.export_source_run.clone(),
    };
    let result = if cli.export_stream_mp4 {
        flife_studio::export_cinema_streamed_mp4(config, &text, &options, out)
    } else {
        flife_studio::export_cinema(config, &text, &options, out)
    };
    match result {
        Ok(manifest) => {
            print(&export_record(&manifest, out));
            ExitCode::SUCCESS
        }
        Err(error) => fail(error.kind(), error.to_string(), 1),
    }
}

fn export_record<'a>(manifest: &'a ExportManifest, out: &Path) -> Record<'a> {
    Record::Export {
        schema: STUDIO_SCHEMA,
        mode: &manifest.mode,
        out: out.display().to_string(),
        timeline_sha256: &manifest.timeline_sha256,
        replay_source_run: manifest.replay_source_run.as_deref(),
        frames: manifest.frames.len(),
        ticks: manifest.ticks,
        end_tick: manifest.end_tick,
        sample_every_ticks: manifest.sample_every_ticks,
        admitted_peak_bytes: manifest.admitted_peak_bytes,
        digest: &manifest.digest,
        commands: manifest.commands,
        frames_per_second: manifest.video.as_ref().map(|video| video.frames_per_second),
        slots: manifest.video.as_ref().map(|video| video.slots),
        repeated: manifest.video.as_ref().map(|video| video.repeated),
        dropped: manifest.video.as_ref().map(|video| video.dropped),
        video_withheld: manifest.video_withheld.as_deref(),
        mp4: manifest
            .encoded
            .as_ref()
            .map(|encoded| encoded.file.as_str()),
        mp4_sha256: manifest
            .encoded
            .as_ref()
            .map(|encoded| encoded.sha256.as_str()),
    }
}

/// The fixed-seed draws of `--offscreen-zooms`' arrival moments.
struct Xorshift(u64);

impl Xorshift {
    /// A draw uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        #[expect(clippy::cast_precision_loss, reason = "53 bits fit an f64 exactly")]
        let unit = (self.0 >> 11) as f64 / (1_u64 << 53) as f64;
        unit
    }
}

/// A positive, finite number of seconds.
fn parse_seconds(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(seconds) if seconds.is_finite() && seconds > 0.0 => Ok(seconds),
        _ => Err(format!("`{text}` is not a positive number of seconds")),
    }
}

/// A worker count, or `auto`.
fn parse_workers(text: &str) -> Result<NonZeroUsize, String> {
    if text == "auto" {
        return Ok(std::thread::available_parallelism()
            .map_or(NonZeroUsize::MIN, |cores| cores.min(AUTO_WORKER_CEILING)));
    }
    text.parse()
        .map_err(|_| format!("`{text}` is not a positive worker count or `auto`"))
}

/// The most workers `auto` picks.
const AUTO_WORKER_CEILING: NonZeroUsize = match NonZeroUsize::new(16) {
    Some(ceiling) => ceiling,
    None => NonZeroUsize::MIN,
};

/// Plan §13.4: "A fixed high-dimensional projection has a recorded matrix
/// and scaling." The projection the affinity mapping's and the field
/// composition's colours are drawn through, as the `open` record carries it:
/// display axis `k` of a 32-channel vector is the sum of `matrix[k]` times
/// it over `divisor` times its unit, `affinity_limit` for an organism's
/// affinity and a block's energy for the field's composition.
#[derive(Debug, Serialize)]
struct ProjectionRecord {
    rows: [usize; 3],
    matrix: [[i8; 32]; 3],
    divisor: f64,
    affinity_limit: f64,
}

impl ProjectionRecord {
    /// [`AffinityProjection::fixed`] for `config`'s world.
    fn of(config: &ValidatedConfig) -> Self {
        let projection = AffinityProjection::fixed();
        Self {
            rows: projection.rows,
            matrix: projection.matrix,
            divisor: projection.divisor,
            affinity_limit: config.config().chemistry.affinity_norm_limit,
        }
    }
}

/// Exact holdings of each field carrier, independently of the aggregate's
/// summation order. An unavailable trail carrier is null, an empty one zero.
#[derive(Serialize)]
struct FieldCarriersRecord {
    nutrient: f64,
    trail: Option<f64>,
}

impl From<flife_field::CarrierEnergy> for FieldCarriersRecord {
    fn from(energy: flife_field::CarrierEnergy) -> Self {
        Self {
            nutrient: energy.nutrient,
            trail: energy.trail,
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "kebab-case", tag = "record")]
enum Record<'a> {
    Open {
        schema: &'static str,
        name: &'a str,
        config_hash: String,
        world: [f64; 2],
        capacity: usize,
        window: [u32; 2],
        frames_per_second: u32,
        cpu_workers: usize,
        controllers: &'a str,
        memory: &'a MemoryAdmission,
        mapping: &'static str,
        meaning: &'static str,
        look: &'static str,
        particles: &'static str,
        field: bool,
        field_mapping: &'static str,
        /// The fixed projection the affinity and composition colours take.
        projection: ProjectionRecord,
        clock_telemetry: bool,
        /// `window` or `offscreen`.
        surface: &'static str,
        /// Whether each frame is drawn while the next is prepared (FL-034;
        /// `false` with `--serial-frames`).
        pipelined: bool,
        /// The run directory the session is kept in (`--run`), and its
        /// checkpoint admission.
        run_dir: Option<String>,
        checkpoints: Option<&'a CheckpointAdmission>,
        /// What `--resume` recovered.
        resumed: Option<&'a Resumed>,
    },
    /// A checkpoint of the kept session was published (`--run`, FL-024).
    Checkpoint {
        schema: &'static str,
        tick: u64,
        epoch: u64,
        sequence: u64,
        sha256: String,
        bytes: u64,
        retired: Vec<u64>,
        mode: &'static str,
        paused_seconds: f64,
    },
    View {
        schema: &'static str,
        mapping: &'static str,
        meaning: &'static str,
        look: &'static str,
        particles: &'static str,
        field: bool,
        field_mapping: &'static str,
        shown_tick: Option<u64>,
    },
    Selection {
        schema: &'static str,
        organism: Option<u64>,
        position: Option<[f64; 2]>,
        shown_tick: Option<u64>,
    },
    /// The armed brush changed (FL-022); `None` when disarmed.
    Brush {
        schema: &'static str,
        brush: Option<&'static str>,
    },
    /// A brush's command was accepted for the boundary of `effective_tick`.
    Submitted {
        schema: &'static str,
        command: u64,
        brush: &'static str,
        #[serde(flatten)]
        payload: Payload,
        seen_tick: u64,
        effective_tick: u64,
    },
    /// A command finished: `applied` at the boundary of `tick`, published
    /// as `published_tick`, moving `energy`; or `cancelled` or `failed`.
    Finished {
        schema: &'static str,
        command: u64,
        outcome: &'static str,
        tick: Option<u64>,
        published_tick: Option<u64>,
        energy: Option<f64>,
        detail: Option<String>,
    },
    Status {
        schema: &'static str,
        status: &'static str,
        run: Option<u64>,
        tick: Option<u64>,
        why: Option<&'static str>,
        detail: Option<String>,
    },
    SourceInspected {
        schema: &'static str,
        source: u32,
        seen_tick: u64,
        tick: Option<u64>,
        /// Predicted next injection midpoint under committed settings.
        center: Option<[f64; 2]>,
        power: Option<f64>,
        direction: Option<[f64; 32]>,
        sigma: Option<f64>,
    },
    Inspected {
        schema: &'static str,
        organism: u64,
        seen_tick: u64,
        /// The committed boundary it was read at; absent when the committed
        /// world no longer holds it.
        tick: Option<u64>,
        /// Boxed: an inspection is the largest record by far.
        snapshot: Option<Box<Inspection>>,
    },
    /// A weight dump's answer (FL-021, plan §14.2): the organism's whole
    /// controller, laid out as `flife inspect --weights` writes it.
    Weights {
        schema: &'static str,
        organism: u64,
        seen_tick: u64,
        /// The committed boundary it was read at; absent when the committed
        /// world no longer holds it.
        tick: Option<u64>,
        /// Boxed: its parameters, a few hundred kilobytes written out.
        controller: Option<Box<ControllerRecord>>,
    },
    /// A measurement's answer (plan §14.3's temporary measurement region):
    /// what the disk about `center`, `radius` world units across, held at
    /// the committed boundary `tick`. Its organisms are exactly those a
    /// removal of that disk there would take, their energy summed as it
    /// sums them; its cells are those whose centres the disk holds.
    Measured {
        schema: &'static str,
        seen_tick: u64,
        tick: u64,
        center: [f64; 2],
        radius: f64,
        organisms: u64,
        organism_energy: f64,
        lineages: u64,
        cells: u64,
        field_energy: f64,
        field_carriers: FieldCarriersRecord,
    },
    /// A follow's answer (plan §2.2): the session's world follows the line
    /// of descent from `origin`, selected on the epoch of `seen_tick`, from
    /// the committed boundary `tick` on.
    Following {
        schema: &'static str,
        origin: u64,
        seen_tick: u64,
        tick: u64,
    },
    /// While tracking, the selection passed along the line it follows
    /// (plan §2.2): the organism that had it died in tick `since`, and its
    /// heir `organism`, now selected, is the line's `handoffs`th from
    /// `origin`. The `selection` record that follows names it too.
    Handed {
        schema: &'static str,
        origin: u64,
        organism: u64,
        since: u64,
        handoffs: u64,
        shown_tick: Option<u64>,
    },
    /// The clocks over the last window (plan §12.2).
    Clock {
        schema: &'static str,
        wall_seconds: f64,
        ticks: u64,
        ticks_per_second: f64,
        simulation_rate: f64,
        frames: u64,
        frames_per_second: f64,
        committed_tick: u64,
        shown_tick: Option<u64>,
        behind_ticks: Option<u64>,
        evaluations: Option<u64>,
        evaluations_per_second: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        controller_work: Option<flife_studio::ControllerWork>,
    },
    /// Plan §14.1's persistent telemetry, from the shown epoch.
    Telemetry {
        schema: &'static str,
        shown_tick: u64,
        live: u64,
        organism_energy: f64,
        field_energy: f64,
        field_carriers: FieldCarriersRecord,
        parameters: u64,
        genome_logical_bytes: u64,
        genome_allocated_bytes: u64,
        headroom_bytes: u64,
        counted_from_tick: Option<u64>,
        births: Option<u64>,
        introductions: Option<u64>,
        deaths: Option<u64>,
        evaluations: Option<u64>,
        rejected_births: Option<u64>,
        refused_births: Option<u64>,
        uptake: Option<f64>,
        injected: f64,
        removed: f64,
        dissipated: f64,
        residual: f64,
        faulted: bool,
        capacity_pauses: u64,
        full_evaluations_per_second: Option<f64>,
    },
    Frame {
        schema: &'static str,
        frames: u64,
        presented: u64,
        rendered: u64,
        occluded: u64,
        epochs: u64,
        shown_tick: Option<u64>,
        hover: Option<[f64; 2]>,
        center: [f64; 2],
        zoom: f64,
        input_dropped: u64,
        /// Cumulative poll-drain to successful draw for manual camera changes.
        camera_response: Option<FrameTimeSummary>,
        camera_latency_bound: Option<FrameTimeSummary>,
        upload_bytes: u64,
        peak_upload_bytes: u64,
        readback_bytes: u64,
    },
    End {
        schema: &'static str,
        tick: u64,
        digest: String,
        frames: u64,
        presented: u64,
        rendered: u64,
        epochs: u64,
        refits: u64,
        strokes: u64,
        unstroked: u64,
        intents: u64,
        refused: u64,
        keys: u64,
        pointer_moves: u64,
        resizes: u64,
        input_dropped: u64,
        controller_evaluations: u64,
        deferred_evaluations: u64,
        controller_failure: Option<String>,
        upload_bytes: u64,
        peak_upload_bytes: u64,
        readback_bytes: u64,
        wall_seconds: f64,
        /// Each frame's work (FL-024's G6 evidence); absent before a frame.
        frame_times: Option<FrameTimeSummary>,
        /// Within each rendered frame's work, the host's time deriving
        /// FrankenManim's Metal tables from the view's job (FL-034); absent
        /// before one.
        frame_prepare: Option<FrameTimeSummary>,
        /// Within each rendered frame's work, the device's own time for its
        /// 3D raster kernel and bloom, from the GPU's start of each command
        /// buffer to its end (FL-034); absent before one.
        frame_device: Option<FrameTimeSummary>,
        /// With `--offscreen-zooms`: the moves posted, those whose frame
        /// did not move the view, and their latency.
        camera_moves: Option<u64>,
        camera_moves_unmoved: Option<u64>,
        camera_latency: Option<FrameTimeSummary>,
        /// Earliest observed camera input to the draw that made it visible.
        camera_response: Option<FrameTimeSummary>,
        /// In a window or offscreen, each drawn camera move's latency bound:
        /// from the poll before the one that drained it to the end of the
        /// frame that drew it (`MoveLatencyBound`); absent before a move is
        /// drawn.
        camera_latency_bound: Option<FrameTimeSummary>,
        /// The newest checkpoint's tick (`--run`).
        checkpoint_tick: Option<u64>,
    },
    /// One `field-ecology-v2` feature entry printed by `--list-features`.
    Feature {
        schema: &'static str,
        slug: &'static str,
        bit: u64,
        scope: &'static str,
        bundle_a_default: bool,
        bundle_b_default: bool,
        inv08_status: &'static str,
        abi_impact: &'static str,
    },
    /// `--export`'s summary (FL-023); the manifest in `out` has the rest.
    Export {
        schema: &'static str,
        mode: &'a str,
        out: String,
        timeline_sha256: &'a str,
        /// The verified source location selected by `--export-source-run`.
        #[serde(skip_serializing_if = "Option::is_none")]
        replay_source_run: Option<&'a str>,
        frames: usize,
        /// The ticks of the first and last frames.
        ticks: [u64; 2],
        end_tick: u64,
        /// Committed ticks between consecutive samples in `simulation-time` mode.
        #[serde(skip_serializing_if = "Option::is_none")]
        sample_every_ticks: Option<u64>,
        /// FL-043 peak memory admitted for this export.
        #[serde(skip_serializing_if = "Option::is_none")]
        admitted_peak_bytes: Option<u64>,
        digest: &'a str,
        commands: usize,
        /// The video's rate, slots, repeats and drops; absent when withheld.
        frames_per_second: Option<u32>,
        slots: Option<u64>,
        repeated: Option<u64>,
        dropped: Option<u64>,
        video_withheld: Option<&'a str>,
        /// The H.264 MP4's file and SHA-256 (`--export-mp4`).
        mp4: Option<&'a str>,
        mp4_sha256: Option<&'a str>,
    },
}

/// A stroke's payload, its absent fields null (FL-022).
#[derive(Serialize, Default)]
struct Payload {
    /// The chosen stable donor for a clone introduction; absent for the
    /// existing brushes so their records keep their shape.
    #[serde(skip_serializing_if = "Option::is_none")]
    donor: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    power: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    displacement: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    carrier: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fraction: Option<f64>,
    cell: Option<[u32; 2]>,
    amount: Option<f64>,
    /// Local composition per unit energy: 32 material or eight trail components.
    direction: Option<Vec<f64>>,
    center: Option<[f64; 2]>,
    radius: Option<f64>,
    /// Where a removal sends the removed organisms' energy: `recycle`,
    /// `dissipate` or `remove`.
    disposition: Option<&'static str>,
    /// The organisms introduced, each with `endowment`.
    count: Option<u32>,
    endowment: Option<f64>,
}

impl Payload {
    fn of(stroke: Stroke) -> Self {
        match stroke {
            Stroke::SourceEdit {
                source,
                power,
                direction,
            } => Self {
                source: Some(source),
                power: Some(power),
                direction: Some(direction.to_vec()),
                ..Self::default()
            },
            Stroke::SourceShift {
                source,
                displacement,
            } => Self {
                source: Some(source),
                displacement: Some(displacement),
                ..Self::default()
            },
            Stroke::Energy { cell, amount } => Self {
                cell: Some(cell),
                amount: Some(amount),
                ..Self::default()
            },
            Stroke::EnergyRegion {
                center,
                radius,
                amount,
            } => Self {
                center: Some(center),
                radius: Some(radius),
                amount: Some(amount),
                ..Self::default()
            },
            Stroke::Removal {
                center,
                radius,
                disposition,
            } => Self {
                center: Some(center),
                radius: Some(radius),
                disposition: Some(disposition.name()),
                ..Self::default()
            },
            Stroke::Material {
                cell,
                amount,
                direction,
            } => Self {
                cell: Some(cell),
                amount: Some(amount),
                direction: Some(direction.to_vec()),
                ..Self::default()
            },
            Stroke::MaterialRegion {
                center,
                radius,
                amount,
                direction,
            } => Self {
                center: Some(center),
                radius: Some(radius),
                amount: Some(amount),
                direction: Some(direction.to_vec()),
                ..Self::default()
            },
            Stroke::TrailRegion {
                center,
                radius,
                amount,
                direction,
            } => Self {
                center: Some(center),
                radius: Some(radius),
                amount: Some(amount),
                direction: Some(direction.to_vec()),
                ..Self::default()
            },
            Stroke::DepleteField {
                center,
                radius,
                fraction,
                carrier,
            } => Self {
                center: Some(center),
                radius: Some(radius),
                fraction: Some(fraction),
                carrier: Some(carrier.name()),
                ..Self::default()
            },
            Stroke::Introduction {
                cell,
                count,
                energy,
            } => Self {
                cell: Some(cell),
                count: Some(count),
                endowment: Some(energy),
                ..Self::default()
            },
            Stroke::Cloning {
                donor,
                cell,
                count,
                energy,
            } => Self {
                donor: Some(donor.get()),
                cell: Some(cell),
                count: Some(count),
                endowment: Some(energy),
                ..Self::default()
            },
        }
    }
}

/// One organism at a committed tick: its row, age, controller shape and
/// heritable traits, and its held output as the world decodes it.
#[derive(Serialize)]
struct Inspection {
    genome: u64,
    parent: Option<u64>,
    lineage: u64,
    generation: u32,
    birth_tick: u64,
    age_ticks: u64,
    position: [f64; 2],
    velocity: [f64; 2],
    energy: f64,
    energy_change_rate: f64,
    phase: u32,
    cooldown_until_tick: u64,
    topology: usize,
    hidden_widths: Vec<u32>,
    parameters: usize,
    sensing_scale: f64,
    motion_response: Vec<f64>,
    affinity: Vec<f64>,
    /// What the committed field offers it where it stands.
    local: LocalRecord,
    decoded: Option<Decoded>,
    /// Bounded recurrent controller state carried into the next evaluation
    /// (FL-054); omitted for stateless controller families.
    #[serde(skip_serializing_if = "Option::is_none")]
    recurrent_state: Option<Vec<f32>>,
    /// Secretory readiness `r_i ∈ [0, 1]` when `V2-04` `excitable-relay` is
    /// enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    secretory_readiness: Option<f64>,
    /// Effective metabolic affinity `a_eff(h_0)` when `V2-12`
    /// `epigenetic-recurrence` with `affinity_rotation_enabled` is active;
    /// omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    effective_affinity: Option<Vec<f64>>,
    /// Persisted kin-weighted mean neighbor `h̄_0 ∈ [-1, 1]` when `V2-12`
    /// `notch-delta` is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    last_neighbor_h0: Option<f64>,
    /// Apical-basal unit polarity vector `p_i ∈ S^1` when `V2-08`
    /// `pcp-polarity` is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    polarity: Option<[f64; 2]>,
    /// Heritable lateral-belt polarity strength `α_pol ∈ [0, 1]` when `V2-08`
    /// `pcp-polarity` is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    polarity_strength: Option<f64>,
    /// Heritable spontaneous apical wedge curvature `β` when `V2-08`
    /// `pcp-polarity` is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    wedge_curvature: Option<f64>,
    /// Decoupled 4-D unit cadherin adhesion tag `c_i ∈ S^3` when `V2-13`
    /// `cadherin-4d` is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    cadherin_tag: Option<[f64; flife_genome::CADHERIN_TERMS]>,
    /// Heritable cadherin cohesiveness scalar `s_i ∈ [0, 1]` when `V2-13`
    /// `cadherin-4d` is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    cohesiveness: Option<f64>,
    /// What it observed in the newest tick the world recorded for it.
    sensed: Option<SensedRecord>,
    /// The hidden activations its held output came from.
    activations: Option<ActivationsRecord>,
    /// What its budget stages added up to over the steps the world
    /// recorded for it.
    transactions: Option<TransactionsRecord>,
    /// Its descendants and the ancestors its line passes through.
    descendants: Option<DescendantsRecord>,
}

/// An organism's whole controller (FL-021, plan §14.2's on-demand weight
/// dump): `flife inspect --weights`'s record but for the organism, which
/// the `weights` record names.
#[derive(Serialize)]
struct ControllerRecord {
    genome: u64,
    topology: usize,
    parameters: usize,
    /// In evaluation order, each `weights[out][in]` and `biases[out]` as
    /// stored.
    layers: Vec<InspectedLayer>,
}

/// An organism's descendants (FL-021, plan §14.2's Descendants): births
/// counted from `since`, the tick the world began tracing its ancestry,
/// and the ancestors its line passes through, nearest first, those past
/// the path counted in `beyond`.
#[derive(Serialize)]
struct DescendantsRecord {
    since: u64,
    children_born: u64,
    children_living: u64,
    born: u64,
    living: u64,
    ancestors: Vec<AncestorRecord>,
    beyond: u64,
}

/// One ancestor an organism's line passes through: alive, or dead where
/// two or more of its lines with live members meet.
#[derive(Serialize)]
struct AncestorRecord {
    organism: u64,
    generation: u32,
    birth_tick: u64,
    alive: bool,
    born: u64,
    living: u64,
}

/// What the committed field offers an organism where it stands (FL-021,
/// plan §14.2's Chemistry): its exchange footprint's cells, each with its
/// weight, energy and efficiency for its affinity; the footprint's density
/// and A.1's request there; and the gain and toxicity per unit taken in the
/// footprint's proportions.
#[derive(Serialize)]
struct LocalRecord {
    cells: Vec<ExchangeCellRecord>,
    density: f64,
    request: f64,
    gain: f64,
    toxicity: f64,
}

/// One cell of an organism's exchange footprint.
#[derive(Serialize)]
struct ExchangeCellRecord {
    cell: usize,
    weight: f64,
    energy: f32,
    efficiency: f64,
}

/// An organism's recorded observation (FL-021, plan §14.2's Inputs), every
/// value as the step read it.
#[derive(Serialize)]
struct SensedRecord {
    /// The committed tick its step started from.
    tick: u64,
    scale: f64,
    evaluated: bool,
    /// The blended `R, M_0, …, M_31`, and their x and y derivatives.
    raw: [Vec<f64>; 3],
    /// The 104 controller inputs in ABI order.
    inputs: Vec<f64>,
    /// `[∂q, ∂Z_0, …, ∂Z_31]`, each `[∂/∂x, ∂/∂y]`, unsaturated.
    gradients: Vec<[f64; 2]>,
}

/// What an organism's recorded steps add up to (plan §14.2's
/// Transactions), as the inspector panel sums them: chemistry's net gain,
/// then what maintenance, motion, emission and births paid, each a
/// nonnegative amount, and the net change.
#[derive(Serialize)]
struct TransactionsRecord {
    steps: usize,
    /// The first and the newest recorded steps' start ticks.
    ticks: [u64; 2],
    uptake: f64,
    maintenance: f64,
    motion: f64,
    emission: f64,
    births: usize,
    endowed: f64,
    /// Energy staged as obligate symplectic metabolic waste (`V2-11`);
    /// omitted when zero.
    #[serde(skip_serializing_if = "Option::is_none")]
    byproduct_staged: Option<f64>,
    /// Signed net energy moved by passive exact-quantum kin trophallaxis
    /// (`V2-13`); omitted when zero.
    #[serde(skip_serializing_if = "Option::is_none")]
    trophallaxis: Option<f64>,
    net: f64,
    /// What the newest step's reproduction stage came to:
    /// `cooling-down`, `no-attempt`, `unviable`, `born` or `rejected`.
    reproduction: Option<&'static str>,
}

/// One evaluation's hidden activations (plan §14.2's Brain).
#[derive(Serialize)]
struct ActivationsRecord {
    /// The tick its output is held from.
    tick: u64,
    hidden: Vec<Vec<f32>>,
}

#[derive(Serialize)]
struct Decoded {
    attempt_rate: f64,
    attempt_probability: f64,
    child_fraction: f64,
    emission_gate: f64,
    emission_direction: Option<Vec<f64>>,
    emission_spend_fraction: Option<f64>,
    /// Decoded `V2-05` `so2-motor` steering controls; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    motor: Option<DecodedMotor>,
    /// Decoded `V2-06` `so2-budding` local-frame offset; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    budding: Option<DecodedBudding>,
    /// Decoded `V2-08` `emt-gate` sigmoid `σ(o_adh) ∈ [0, 1]`; omitted when
    /// disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    emt_gate: Option<f64>,
    /// Decoded `V2-04` `wake-offset` neural pump control `tanh(o_pump) ∈ [-1, 1]`;
    /// omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    wake_pump: Option<f64>,
}

/// Decoded `V2-05` `so2-motor` steering controls (`[-1, 1]`).
#[derive(Serialize)]
struct DecodedMotor {
    energy_gradient: f64,
    chemical_gradient: f64,
    chiral_contour: f64,
    heading_propulsion: f64,
}

/// Decoded `V2-06` `so2-budding` local-frame offset in the unit disk.
#[derive(Serialize)]
struct DecodedBudding {
    radial: f64,
    tangential: f64,
}

#[derive(Serialize)]
struct ErrorRecord<'a> {
    schema: &'static str,
    kind: &'a str,
    detail: String,
}

fn main() -> ExitCode {
    let matches = Cli::command().get_matches();
    let cli = match Cli::from_arg_matches(&matches) {
        Ok(cli) => cli,
        Err(error) => error.exit(),
    };
    if cli.list_features {
        for feature in V2Feature::ALL {
            print(&feature_record(feature));
        }
        return ExitCode::SUCCESS;
    }
    if cli.resume.is_none()
        && let Some(path) = cli.config.as_deref()
    {
        match flife_studio::cellular_live::detect_cellular_input(path) {
            Ok(Some(kind)) => {
                if cli.run.is_some() {
                    return fail(
                        "missing-capability",
                        "`--run DIR` is only supported on V1/V2 Studio sessions; press `S` in live V3–V8 Studio, or use `flife v3..v7 run --out-ckpt` or `flife v8 run --checkpoint` for cellular checkpoints"
                            .to_owned(),
                        2,
                    );
                }
                if cli.timeline.is_some() || cli.export.is_some() {
                    return fail(
                        "missing-capability",
                        "`--timeline`/`--export` is only supported on V1/V2 Studio sessions; use `flife v8 run --video`, `flife v7 batch-render` (or `v6`/`v5`/`v4`/`v3` render commands) for cellular video export"
                            .to_owned(),
                        2,
                    );
                }
                if !cli.disable.is_empty() || !cli.enable.is_empty() || cli.v1_compat > 0 {
                    return fail(
                        "usage",
                        "`--enable`/`--disable`/`--v1-compat` are `field-ecology-v2` flags; use `--ab KEY=VALUE` on V3–V8 presets"
                            .to_owned(),
                        2,
                    );
                }
                if cli.density || cli.offscreen_zooms {
                    return fail(
                        "missing-capability",
                        "`--density` and `--offscreen-zooms` are only supported on V1/V2 Studio sessions"
                            .to_owned(),
                        2,
                    );
                }
                let look = if matches.value_source("look")
                    == Some(clap::parser::ValueSource::CommandLine)
                {
                    cli.look
                } else {
                    Look::Sphere
                };
                let color_override = match cli.color {
                    None => None,
                    Some(c) if !kind.is_v4() => match c {
                        ColorMapping::Lineage
                        | ColorMapping::Motion
                        | ColorMapping::LineageEnergy => {
                            Some(flife_studio::cellular_live::CellularColorMode::Lineage)
                        }
                        ColorMapping::CellState | ColorMapping::Polarity => {
                            Some(flife_studio::cellular_live::CellularColorMode::Expressed)
                        }
                        _ => {
                            return fail(
                                "missing-capability",
                                "`field-ecology-v3` Studio supports `--color cell-state` (species) and `--color lineage` only"
                                    .to_owned(),
                                2,
                            );
                        }
                    },
                    Some(c) => Some(match c {
                        ColorMapping::Affinity => {
                            flife_studio::cellular_live::CellularColorMode::Genome
                        }
                        ColorMapping::Lineage
                        | ColorMapping::Motion
                        | ColorMapping::LineageEnergy => {
                            flife_studio::cellular_live::CellularColorMode::Lineage
                        }
                        ColorMapping::Energy
                        | ColorMapping::Generation
                        | ColorMapping::Topology => {
                            flife_studio::cellular_live::CellularColorMode::Trophic
                        }
                        ColorMapping::CellState | ColorMapping::Polarity => {
                            flife_studio::cellular_live::CellularColorMode::Expressed
                        }
                    }),
                };
                let parsed_field_layer = if matches.value_source("field_mapping")
                    == Some(clap::parser::ValueSource::CommandLine)
                {
                    match cli.field_mapping {
                        FieldMapping::Energy => {
                            Some(flife_studio::cellular_live::CellularFieldLayer::Energy)
                        }
                        FieldMapping::Composition => {
                            Some(flife_studio::cellular_live::CellularFieldLayer::Morphogens)
                        }
                        _ => {
                            return fail(
                                "missing-capability",
                                "only `--field-mapping energy` and `--field-mapping composition` (morphogens/scent) apply to V3–V7 Studio sessions"
                                    .to_owned(),
                                2,
                            );
                        }
                    }
                } else {
                    None
                };
                let field_layer_override = if cli.no_field {
                    Some(flife_studio::cellular_live::CellularFieldLayer::BarriersOnly)
                } else {
                    parsed_field_layer
                };
                let show_barriers_override = if cli.no_barriers { Some(false) } else { None };
                let cellular_opts = flife_studio::cellular_live::CellularStudioOptions {
                    size: cli.width.zip(cli.height).map(|(w, h)| [w, h]),
                    resizable: !cli.fixed,
                    run_on_open: !cli.paused,
                    controllers: cli.controllers,
                    look,
                    color_override,
                    field_layer_override,
                    show_barriers_override,
                    checkpoint_dir: cli.save_dir.clone(),
                    surface: cli
                        .offscreen
                        .map_or(Surface::Window, |_| Surface::Offscreen { scale: cli.scale }),
                    offscreen_seconds: cli.offscreen,
                    ab_switches: cli.ab.clone(),
                    preparation_threads: cli.preparation_threads,
                    quiet: false,
                };
                return match flife_studio::cellular_live::run_cellular_studio(
                    path,
                    kind,
                    &cellular_opts,
                ) {
                    Ok(_) => ExitCode::SUCCESS,
                    Err(error) => fail(error.kind(), error.to_string(), 2),
                };
            }
            Ok(None) => {}
            Err(error) => return fail(error.kind(), error.to_string(), 2),
        }
    }
    if !cli.ab.is_empty() {
        return fail(
            "usage",
            "`--ab KEY=VALUE` is only supported on `field-ecology-v7`, `v6`, `v5`, `v4`, and `v3` presets"
                .to_owned(),
            2,
        );
    }
    if cli.no_barriers {
        return fail(
            "missing-capability",
            "`--no-barriers` applies only to `field-ecology-v3`–`v7` worlds with physical barriers"
                .to_owned(),
            2,
        );
    }
    if cli.save_dir.is_some() {
        return fail(
            "usage",
            "`--save-dir` (`--checkpoint-dir`) applies to V3–V7 Studio sessions (`S` checkpoints / `P` PNGs); use `--run DIR` on V1/V2 sessions"
                .to_owned(),
            2,
        );
    }
    let overrides = extract_feature_overrides(&cli, &matches);
    let loaded = match (&cli.resume, &cli.config) {
        (Some(run_dir), _) => flife_cli::persist::read_config(run_dir)
            .map_err(|error| fail(error.kind(), error.to_string(), 2)),
        (None, Some(path)) => load(path, &overrides),
        // The arguments require one or the other.
        (None, None) => Err(fail(
            "internal",
            "neither a configuration nor --resume DIR was given".to_owned(),
            2,
        )),
    };
    let config = match loaded {
        Ok(config) => config,
        Err(code) => return code,
    };
    if let (Some(timeline), Some(out)) = (&cli.export, &cli.out) {
        return export_timeline(&config, &cli, timeline, out);
    }
    let mapping = match resolve_opening_color_mapping(&config, cli.color) {
        Ok(mapping) => mapping,
        Err(error) => return fail(error.kind(), error.to_string(), 2),
    };
    if let Err(error) = validate_v2_visual_style(&config, mapping, cli.field_mapping) {
        return fail(error.kind(), error.to_string(), 2);
    }
    let options = StudioOptions {
        size: cli
            .width
            .zip(cli.height)
            .map(|(width, height)| [width, height]),
        resizable: !cli.fixed,
        cpu_workers: Some(cli.cpu_workers),
        run_on_open: !cli.paused,
        controllers: cli.controllers,
        style: Style {
            mapping,
            look: cli.look,
            particles: if cli.density {
                Particles::Density
            } else {
                Particles::Points
            },
            field: !cli.no_field,
            field_mapping: cli.field_mapping,
        },
        surface: cli
            .offscreen
            .map_or(Surface::Window, |_| Surface::Offscreen { scale: cli.scale }),
        record: cli.timeline.is_some(),
        run: cli.run.clone(),
        ..StudioOptions::default()
    };
    // Refused before a window opens; creating it refuses a race as well.
    if let Some(path) = cli.timeline.as_deref().filter(|path| path.exists()) {
        let error = CoreError::StorageFailed {
            operation: "create the timeline",
            path: path.display().to_string(),
            reason: "it exists, and a timeline is never written over".to_owned(),
        };
        return fail(error.kind(), error.to_string(), 2);
    }
    let clock = Instant::now();
    let opened = match &cli.resume {
        Some(run_dir) => Studio::resume(run_dir, &options),
        None => Studio::open(&config, &options),
    };
    let mut studio = match opened {
        Ok(studio) => studio,
        Err(error) => return fail(error.kind(), error.to_string(), 2),
    };
    if let Some(threads) = cli.preparation_threads {
        studio.set_preparation_threads(threads);
    }
    if let Err(error) = studio.set_pipelined(!cli.serial_frames) {
        let code = fail(error.kind(), error.to_string(), 1);
        let _ = studio.close();
        return code;
    }
    let mut timeline = match cli
        .timeline
        .as_deref()
        .map(TimelineFile::create)
        .transpose()
    {
        Ok(timeline) => timeline,
        Err(error) => {
            let code = fail(error.kind(), error.to_string(), 2);
            let _ = studio.close();
            return code;
        }
    };
    // The session's statuses a frame took, for the timeline.
    let mut noted = Vec::new();
    let model = config.config();
    let fps = model.presentation.frames_per_second.max(1);
    print(&Record::Open {
        schema: STUDIO_SCHEMA,
        name: &model.name,
        config_hash: config.config_hash().to_hex(),
        world: studio.view().viewport().extent(),
        capacity: studio.view().cloud().capacity(),
        window: studio.view().viewport().drawable(),
        frames_per_second: fps,
        cpu_workers: cli.cpu_workers.get(),
        controllers: studio.controllers(),
        memory: studio.memory(),
        mapping: options.style.mapping.name(),
        meaning: options.style.mapping.meaning(),
        look: options.style.look.name(),
        particles: options.style.particles.name(),
        field: options.style.field,
        field_mapping: options.style.field_mapping.name(),
        projection: ProjectionRecord::of(&config),
        clock_telemetry: model.presentation.show_clock_telemetry,
        surface: if studio.is_offscreen() {
            "offscreen"
        } else {
            "window"
        },
        pipelined: studio.pipelined(),
        run_dir: studio
            .kept()
            .map(|(run_dir, _)| run_dir.display().to_string()),
        checkpoints: studio.kept().map(|(_, admission)| admission),
        resumed: studio.resumed(),
    });
    let deadline = cli
        .offscreen
        .map(|seconds| Instant::now() + Duration::from_secs_f64(seconds));

    let period = Duration::from_secs(1) / fps;
    // Frames start on a fixed schedule, `period` apart: a wait that
    // overshoots (macOS adds slack to a sleeping thread's timer) shortens
    // the next wait instead of delaying every later frame, and a frame that
    // runs past its slot starts the schedule again from its end.
    let mut slot = Instant::now();
    let mut summary = Instant::now();
    let mut clocks = ClockMeter::new(config.report().timestep);
    if model.presentation.show_clock_telemetry {
        let _ = clocks.read_epoch(
            summary,
            studio.committed().map_or(Tick::ZERO, |epoch| epoch.tick),
            studio.tally().drawn(),
            None,
            studio.display_pair().1.metrics(),
        );
    }
    let mut selected = None;
    let mut armed = None;
    // The overlay (FL-024): the session's last reported state, the tick
    // shown when it or the clocks last changed, and the last clock reading.
    let mut paused = None;
    let mut overlay_tick = None;
    let mut last_clock = None;
    // The shown epoch's metrics when the overlay last changed (plan §14.1's
    // telemetry), the current run, whose end leaves the world paused, and
    // the capacity shortfalls reported.
    let mut telemetry_metrics: Option<Metrics> = None;
    let mut current_run = None;
    let mut capacity_pauses = 0_u64;
    // The newest checkpoint's sequence and tick (`--run` or `--resume`).
    let mut checkpoint: Option<(u64, Tick)> = studio.resumed().and_then(|resumed| {
        resumed
            .checkpoint
            .map(|at| (at.sequence, Tick::new(at.tick)))
    });
    // The last inspection's answer and whom it was about (FL-021's panel).
    let mut inspected = None;
    // The last measurement's answer (plan §14.3's measurement region).
    let mut measurement = None;
    // Every colour mapping's key (FL-019 and V2-16).
    let keys = match legends(&config) {
        Ok(keys) => keys,
        Err(error) => {
            let code = fail(error.kind(), error.to_string(), 1);
            let _ = studio.close();
            return code;
        }
    };
    let (mut times, mut camera, mut prepares, mut devices) = match FrameTimes::new().and_then(|a| {
        Ok((
            a,
            CameraTimes::new()?,
            FrameTimes::new()?,
            FrameTimes::new()?,
        ))
    }) {
        Ok(all) => all,
        Err(error) => {
            let code = fail(error.kind(), error.to_string(), 1);
            let _ = studio.close();
            return code;
        }
    };
    let mut camera_line = String::new();
    // `--offscreen-zooms`: the arrival of the move posted for the next
    // frame, the moves posted and those that did not move the view.
    let mut arrived: Option<Instant> = None;
    let (mut moves, mut unmoved) = (0_u64, 0_u64);
    let mut draws = Xorshift(0x9E37_79B9_7F4A_7C15);
    // A pipelined Studio draws a frame in the call after the one that
    // prepared it (FL-034): the frame in flight's poll, whether it moved
    // the view, and the arrival of the move it drained wait for its draw.
    let pipelined = studio.pipelined();
    let mut flight: Option<CameraInput> = None;
    let mut live = match cli
        .live_seconds
        .map(|seconds| {
            live_study::LiveStudy::start(
                &studio,
                Duration::from_secs(cli.live_warmup_seconds.unwrap_or(0)),
                Duration::from_secs(seconds.get()),
            )
        })
        .transpose()
    {
        Ok(live) => live,
        Err(error) => {
            let code = fail(error.kind(), error.to_string(), 2);
            let _ = studio.close();
            return code;
        }
    };
    let deadline = live
        .as_ref()
        .map(live_study::LiveStudy::deadline)
        .or(deadline);
    while !studio.should_close() && deadline.is_none_or(|deadline| Instant::now() < deadline) {
        let started = Instant::now();
        let frame = match studio.frame() {
            Ok(frame) => frame,
            Err(error) => {
                let code = fail(error.kind(), error.to_string(), 1);
                let _ = studio.close();
                return code;
            }
        };
        if let Some(prepare) = frame.prepare {
            prepares.record(prepare);
        }
        if let Some(device) = frame.device {
            devices.record(device);
        }
        // `started` precedes the frame's poll, so the bound only widens.
        let drained = arrived.take();
        if drained.is_some() && !frame.moved {
            unmoved += 1;
        }
        let prepared = CameraInput {
            polled: started,
            observed: frame.moved.then_some(frame.input_drained_at),
            posted: drained,
        };
        // The frame this call drew: its own, or the one in flight.
        let completed = if pipelined {
            flight.replace(prepared)
        } else {
            Some(prepared)
        };
        if let Some(completed) = completed {
            camera.account(completed, frame.drawn_at);
        }
        if let Some(live) = &mut live {
            live.frame(prepared, completed, frame.drawn_at);
        }
        let mut reported = false;
        // A step moves the world, and a command finishing may change what
        // the placed disk holds: measure it again once they are reported.
        let mut moved_on = false;
        for status in studio.take_statuses() {
            if timeline.is_some() {
                noted.extend(TimelineRecord::status(&status));
            }
            match &status {
                Status::Running { run, .. } => {
                    paused = Some(false);
                    current_run = Some(*run);
                }
                Status::Paused { .. }
                | Status::Refused {
                    intent: Intent::Resume,
                    ..
                } => paused = Some(true),
                // The current run's end leaves the world paused, however it
                // ended; an earlier run's end can arrive after a later run
                // started.
                Status::Ended { run, why, .. } => {
                    if current_run == Some(*run) {
                        paused = Some(true);
                    }
                    if matches!(why, End::CapacityPaused { .. }) {
                        capacity_pauses += 1;
                    }
                }
                Status::StepHeld {
                    why: End::CapacityPaused { .. },
                    ..
                } => capacity_pauses += 1,
                Status::Inspected {
                    organism, snapshot, ..
                } => inspected = Some((*organism, snapshot.clone())),
                Status::Checkpointed { tick, sequence, .. } => {
                    note_checkpoint(&mut checkpoint, *sequence, *tick);
                }
                Status::Measured {
                    measurement: answer,
                    ..
                } => measurement = Some(*answer),
                Status::Stepped { .. } | Status::Finished { .. } => moved_on = true,
                _ => {}
            }
            overlay_tick = frame.shown.map(|shown| shown.tick);
            reported = true;
            print(&status_record(&status));
        }
        if reported {
            telemetry_metrics = Some(*studio.display_pair().1.metrics());
        }
        if moved_on {
            studio.measure_again();
            studio.source_again();
        }
        if frame.restyled {
            let style = studio.view().style();
            print(&Record::View {
                schema: STUDIO_SCHEMA,
                mapping: style.mapping.name(),
                meaning: style.mapping.meaning(),
                look: style.look.name(),
                particles: style.particles.name(),
                field: style.field,
                field_mapping: style.field_mapping.name(),
                shown_tick: frame.shown.map(|shown| shown.tick.get()),
            });
        }
        if frame.brush != armed {
            armed = frame.brush;
            print(&Record::Brush {
                schema: STUDIO_SCHEMA,
                brush: armed.map(Brush::name),
            });
        }
        if let Some(line) = &frame.handed {
            print(&handed_record(line, frame.shown.map(|shown| shown.tick)));
        }
        if frame.selected != selected {
            selected = frame.selected;
            print(&Record::Selection {
                schema: STUDIO_SCHEMA,
                organism: selected.map(|id| id.get()),
                position: studio.view().selected_position(),
                shown_tick: frame.shown.map(|shown| shown.tick.get()),
            });
        }
        if summary.elapsed() >= Duration::from_secs(1) {
            summary = Instant::now();
            overlay_tick = frame.shown.map(|shown| shown.tick);
            telemetry_metrics = Some(*studio.display_pair().1.metrics());
            let tally = studio.tally();
            let viewport = studio.view().viewport();
            let response = camera.response();
            let latency_bound = camera.bound();
            if model.presentation.show_clock_telemetry
                && let Some(response) = response
            {
                camera_line = format!(
                    "\nCamera input drain to draw p95 {:.1} ms ({} draws)",
                    response.p95_ms, response.frames
                );
            }
            print(&Record::Frame {
                schema: STUDIO_SCHEMA,
                frames: tally.frames,
                presented: tally.presented,
                rendered: tally.rendered,
                occluded: tally.occluded,
                epochs: tally.epochs,
                shown_tick: frame.shown.map(|shown| shown.tick.get()),
                hover: frame.hover,
                center: viewport.center(),
                zoom: viewport.zoom(),
                input_dropped: studio.input_dropped(),
                camera_response: response,
                camera_latency_bound: latency_bound,
                upload_bytes: tally.upload_bytes,
                peak_upload_bytes: tally.peak_upload_bytes,
                readback_bytes: tally.readback_bytes,
            });
            if model.presentation.show_clock_telemetry
                && let Some(reading) = clocks.read_epoch(
                    summary,
                    studio.committed().map_or(Tick::ZERO, |epoch| epoch.tick),
                    tally.drawn(),
                    frame.shown.map(|shown| shown.tick),
                    studio.display_pair().1.metrics(),
                )
            {
                print(&clock_record(&reading));
                last_clock = Some(reading);
            }
            if let Some(metrics) = &telemetry_metrics {
                print(&telemetry_record(
                    metrics,
                    last_clock.as_ref(),
                    studio.memory(),
                    capacity_pauses,
                ));
            }
            // A running world moves on: read the selected organism, and
            // the placed disk, again.
            if paused == Some(false) {
                if selected.is_some() {
                    studio.inspect_selected();
                }
                studio.measure_again();
                studio.source_again();
            }
        }
        if overlay_tick.is_none() {
            overlay_tick = frame.shown.map(|shown| shown.tick);
        }
        if telemetry_metrics.is_none() {
            telemetry_metrics = Some(*studio.display_pair().1.metrics());
        }
        let style = studio.view().style();
        let mapping = style.mapping;
        let field_key = flife_studio::field_key(style);
        let Some(legend) = keys
            .iter()
            .find_map(|(key, legend)| (*key == mapping).then_some(legend))
        else {
            let code = fail("internal", format!("no key for the {mapping} mapping"), 1);
            let _ = studio.close();
            return code;
        };
        let mut text = overlay_text(&OverlayState {
            paused,
            shown: overlay_tick,
            clock: last_clock.as_ref(),
            legend,
            field_key: field_key.as_ref(),
            brush: armed,
            preview: frame.preview.map(|preview| BrushPreview {
                preview,
                recycle_fraction: model.death.residual_energy_recycle_fraction,
            }),
            measuring: frame.measuring.map(|preview| Measuring {
                preview,
                measurement: measurement.as_ref(),
            }),
            selected,
            inspected: inspected
                .as_ref()
                .filter(|(organism, _)| armed != Some(Brush::Source) && selected == Some(*organism))
                .map(|(_, snapshot)| snapshot.as_deref().map_or(Inspected::Gone, Inspected::Read)),
            telemetry: telemetry_metrics.as_ref().map(|metrics| Telemetry {
                metrics,
                model: &model.model,
                seed: model.seed,
                evaluation_interval_ticks: model.controller.evaluation_interval_ticks,
                memory: studio.memory(),
                capacity_pauses,
                checkpoint: checkpoint.map(|(_, tick)| tick),
            }),
        });
        text.push_str(&camera_line);
        if let Some(editor) = studio.source_editor() {
            text.push('\n');
            text.push_str(&source_lines(editor, studio.source_drag_displacement()));
        }
        let swatches: Vec<[u8; 3]> = legend
            .swatches
            .iter()
            .chain(field_key.iter().flat_map(|key| &key.swatches))
            .copied()
            .collect();
        if let Err(error) = studio.set_overlay(&text, &swatches) {
            let code = fail(error.kind(), error.to_string(), 1);
            let _ = studio.close();
            return code;
        }
        times.record(started.elapsed());
        if let Some(timeline) = &mut timeline {
            let records = studio.take_recorded();
            if let Err(error) = timeline.write(records.iter().chain(&noted)) {
                let code = fail(error.kind(), error.to_string(), 1);
                let _ = studio.close();
                return code;
            }
        }
        noted.clear();
        if studio.should_close() || deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            break;
        }
        slot = next_slot(slot, period, Instant::now());
        let next = deadline.map_or(slot, |end| end.min(slot));
        if cli.offscreen_zooms && studio.tally().frames.is_multiple_of(3) {
            // Uniformly over this frame's interval; a moment already past
            // is posted now, as the queue would have held it.
            let at = started + (next - started).mul_f64(draws.unit());
            if let Some(wait) = at.checked_duration_since(Instant::now()) {
                std::thread::sleep(wait);
            }
            let centre = studio.surface_metrics().map_or([0.0, 0.0], |metrics| {
                [metrics.logical_width / 2.0, metrics.logical_height / 2.0]
            });
            let delta = if moves.is_multiple_of(2) { 4.0 } else { -4.0 };
            if let Err(error) = studio.post_input(InputEvent::Scroll {
                delta: [0.0, delta],
                unit: ScrollUnit::Points,
                position: LogicalPoint {
                    x: centre[0],
                    y: centre[1],
                },
                modifiers: Modifiers::NONE,
            }) {
                let code = fail(error.kind(), error.to_string(), 1);
                let _ = studio.close();
                return code;
            }
            arrived = Some(at);
            moves += 1;
        }
        if let Some(rest) = next.checked_duration_since(Instant::now()) {
            std::thread::sleep(rest);
        }
    }
    if let Some(live) = live {
        print(&live.finish(config.report().timestep, studio.should_close()));
    }
    // The frame still in flight (FL-034) is drawn before the Studio closes;
    // a closed window's is not.
    match studio.drain() {
        Ok(Some(drew)) => {
            if let Some(prepare) = drew.prepare {
                prepares.record(prepare);
            }
            if let Some(device) = drew.device {
                devices.record(device);
            }
            if let Some(completed) = flight.take() {
                camera.account(completed, drew.drawn_at);
            }
        }
        Ok(None) => {}
        Err(error) => {
            let code = fail(error.kind(), error.to_string(), 1);
            let _ = studio.close();
            return code;
        }
    }

    let last = studio.take_recorded();
    match studio.close() {
        Ok(closed) => {
            if let Some(timeline) = timeline {
                let closing: Vec<TimelineRecord> = closed
                    .statuses
                    .iter()
                    .filter_map(TimelineRecord::status)
                    .collect();
                let end = TimelineRecord::end(&closed.session);
                if let Err(error) = timeline.finish(last.iter().chain(&closing).chain([&end])) {
                    return fail(error.kind(), error.to_string(), 1);
                }
            }
            for status in &closed.statuses {
                if let Status::Checkpointed { tick, sequence, .. } = status {
                    note_checkpoint(&mut checkpoint, *sequence, *tick);
                }
                print(&status_record(status));
            }
            print(&Record::End {
                schema: STUDIO_SCHEMA,
                tick: closed.session.boundary.tick.get(),
                digest: closed.session.world.digest().to_hex(),
                frames: closed.frames.frames,
                presented: closed.frames.presented,
                rendered: closed.frames.rendered,
                epochs: closed.frames.epochs,
                refits: closed.frames.refits,
                strokes: closed.frames.strokes,
                unstroked: closed.frames.unstroked,
                intents: closed.frames.intents,
                refused: closed.frames.refused,
                keys: closed.input.keys,
                pointer_moves: closed.input.pointer_moves,
                resizes: closed.input.resizes,
                input_dropped: closed.input_dropped,
                controller_evaluations: closed.session.world.controller_report().batched,
                deferred_evaluations: closed.session.world.controller_report().deferred,
                controller_failure: closed.session.world.controller_report().failure.clone(),
                upload_bytes: closed.frames.upload_bytes,
                peak_upload_bytes: closed.frames.peak_upload_bytes,
                readback_bytes: closed.frames.readback_bytes,
                wall_seconds: clock.elapsed().as_secs_f64(),
                frame_times: times.summary(),
                frame_prepare: prepares.summary(),
                frame_device: devices.summary(),
                camera_moves: cli.offscreen_zooms.then_some(moves),
                camera_moves_unmoved: cli.offscreen_zooms.then_some(unmoved),
                camera_latency: camera.latency(),
                camera_response: camera.response(),
                camera_latency_bound: camera.bound(),
                checkpoint_tick: checkpoint.map(|(_, tick)| tick.get()),
            });
            ExitCode::SUCCESS
        }
        Err(error) => fail(error.kind(), error.to_string(), 1),
    }
}

fn status_record(status: &Status) -> Record<'static> {
    let record = |status, run, tick, why, detail| Record::Status {
        schema: STUDIO_SCHEMA,
        status,
        run,
        tick,
        why,
        detail,
    };
    match status {
        Status::Running { run, from } => {
            record("running", Some(*run), Some(from.get()), None, None)
        }
        Status::Paused { at } => record("paused", None, Some(at.get()), None, None),
        Status::Ended { run, at, why } => {
            let (why, detail) = end(why);
            record("ended", Some(*run), Some(at.get()), Some(why), detail)
        }
        Status::Stepped { tick } => record("stepped", None, Some(tick.get()), None, None),
        Status::StepHeld { at, why } => {
            let (why, detail) = end(why);
            record("step-held", None, Some(at.get()), Some(why), detail)
        }
        Status::ResizeRefused {
            drawable,
            pixels_per_point,
            required,
            available,
        } => record(
            "resize-refused",
            None,
            None,
            Some("budget-exhausted"),
            Some(format!(
                "resize to {}x{} @ {pixels_per_point}x requires {required} observer bytes, \
                 only {available} bytes fit maximum_total_bytes",
                drawable[0], drawable[1]
            )),
        ),
        Status::Refused { kind, detail, .. } => {
            record("refused", None, None, Some(kind), Some(detail.clone()))
        }
        Status::Closed { at } => record("closed", None, Some(at.get()), None, None),
        Status::Checkpointed {
            tick,
            epoch,
            sequence,
            sha256,
            bytes,
            retired,
            mode,
            paused_seconds,
        } => Record::Checkpoint {
            schema: STUDIO_SCHEMA,
            tick: tick.get(),
            epoch: *epoch,
            sequence: *sequence,
            sha256: sha256.clone(),
            bytes: *bytes,
            retired: retired.clone(),
            mode,
            paused_seconds: *paused_seconds,
        },
        Status::Unkept { kind, detail } => {
            record("unkept", None, None, Some(kind), Some(detail.clone()))
        }
        Status::Submitted {
            command,
            stroke,
            seen,
            effective,
        } => Record::Submitted {
            schema: STUDIO_SCHEMA,
            command: command.get(),
            brush: stroke.brush().name(),
            payload: Payload::of(*stroke),
            seen_tick: seen.get(),
            effective_tick: effective.get(),
        },
        Status::Finished { command, outcome } => {
            let finished = |outcome, tick, published_tick, energy, detail| Record::Finished {
                schema: STUDIO_SCHEMA,
                command: command.get(),
                outcome,
                tick,
                published_tick,
                energy,
                detail,
            };
            match outcome {
                Outcome::Applied {
                    tick,
                    published,
                    applied,
                    ..
                } => finished(
                    "applied",
                    Some(tick.get()),
                    Some(published.get()),
                    Some(*applied),
                    None,
                ),
                Outcome::Cancelled {
                    boundary, reason, ..
                } => finished(
                    "cancelled",
                    Some(boundary.get()),
                    None,
                    None,
                    Some(format!("{reason:?}")),
                ),
                Outcome::Failed { detail, .. } => {
                    finished("failed", None, None, None, Some(detail.clone()))
                }
            }
        }
        Status::SourceInspected {
            source,
            seen,
            snapshot,
        } => Record::SourceInspected {
            schema: STUDIO_SCHEMA,
            source: *source,
            seen_tick: seen.get(),
            tick: snapshot.as_ref().map(|snapshot| snapshot.tick.get()),
            center: snapshot.as_ref().map(|snapshot| snapshot.center),
            power: snapshot.as_ref().map(|snapshot| snapshot.power),
            direction: snapshot.as_ref().map(|snapshot| snapshot.direction),
            sigma: snapshot.as_ref().map(|snapshot| snapshot.sigma),
        },
        Status::Inspected {
            organism,
            seen,
            snapshot,
        } => Record::Inspected {
            schema: STUDIO_SCHEMA,
            organism: organism.get(),
            seen_tick: seen.get(),
            tick: snapshot.as_ref().map(|snapshot| snapshot.tick.get()),
            snapshot: snapshot
                .as_deref()
                .map(|snapshot| Box::new(inspection(snapshot))),
        },
        Status::Weights {
            organism,
            seen,
            weights,
        } => {
            let tick = weights.as_ref().map(|weights| weights.tick.get());
            match weights.as_deref().map(InspectedWeights::of).transpose() {
                Ok(controller) => Record::Weights {
                    schema: STUDIO_SCHEMA,
                    organism: organism.get(),
                    seen_tick: seen.get(),
                    tick,
                    controller: controller.map(|controller| {
                        Box::new(ControllerRecord {
                            genome: controller.genome,
                            topology: controller.topology,
                            parameters: controller.parameters,
                            layers: controller.layers,
                        })
                    }),
                },
                // Layers that do not lay out the parameters, which a dump
                // from the world never has.
                Err(error) => record(
                    "refused",
                    None,
                    tick,
                    Some(error.kind()),
                    Some(error.to_string()),
                ),
            }
        }
        Status::Measured { seen, measurement } => Record::Measured {
            schema: STUDIO_SCHEMA,
            seen_tick: seen.get(),
            tick: measurement.tick.get(),
            center: measurement.center,
            radius: measurement.radius,
            organisms: measurement.organisms,
            organism_energy: measurement.organism_energy,
            lineages: measurement.lineages,
            cells: measurement.cells,
            field_energy: measurement.field_energy,
            field_carriers: measurement.carrier_energy.into(),
        },
        Status::Following { seen, line } => Record::Following {
            schema: STUDIO_SCHEMA,
            origin: line.origin.get(),
            seen_tick: seen.get(),
            tick: line.since.get(),
        },
    }
}

/// The record of the selection passing along `line` while tracking (plan
/// §2.2), on the epoch of `shown`.
fn handed_record(line: &Followed, shown: Option<Tick>) -> Record<'static> {
    Record::Handed {
        schema: STUDIO_SCHEMA,
        origin: line.origin.get(),
        organism: line.organism.get(),
        since: line.since.get(),
        handoffs: line.handoffs,
        shown_tick: shown.map(Tick::get),
    }
}

fn clock_record(reading: &ClockReading) -> Record<'static> {
    Record::Clock {
        schema: STUDIO_SCHEMA,
        wall_seconds: reading.wall_seconds,
        ticks: reading.ticks,
        ticks_per_second: reading.ticks_per_second,
        simulation_rate: reading.simulation_rate,
        frames: reading.frames,
        frames_per_second: reading.frames_per_second,
        committed_tick: reading.committed.get(),
        shown_tick: reading.shown.map(Tick::get),
        behind_ticks: reading.behind,
        evaluations: reading.evaluations,
        evaluations_per_second: reading.evaluations_per_second,
        controller_work: reading.controller_work,
    }
}

fn telemetry_record(
    metrics: &Metrics,
    clock: Option<&ClockReading>,
    memory: &MemoryAdmission,
    capacity_pauses: u64,
) -> Record<'static> {
    let tally = metrics.tally;
    Record::Telemetry {
        schema: STUDIO_SCHEMA,
        shown_tick: metrics.tick.get(),
        live: metrics.live,
        organism_energy: metrics.organism_energy,
        field_energy: metrics.field_energy,
        field_carriers: metrics.carrier_energy.into(),
        parameters: metrics.parameters,
        genome_logical_bytes: metrics.genome_logical_bytes,
        genome_allocated_bytes: metrics.genome_allocated_bytes,
        headroom_bytes: memory.budget_bytes.saturating_sub(memory.peak_bytes),
        counted_from_tick: tally.map(|tally| tally.since.get()),
        births: tally.map(|tally| tally.births),
        introductions: tally.map(|tally| tally.introductions),
        deaths: tally.map(|tally| tally.deaths),
        evaluations: tally.map(|tally| tally.evaluations),
        rejected_births: tally.map(|tally| tally.rejected_births),
        refused_births: tally.map(|tally| tally.refused_births),
        uptake: tally.map(|tally| tally.uptake),
        injected: metrics.ledger.injected,
        removed: metrics.ledger.removed,
        dissipated: metrics.ledger.dissipated,
        residual: metrics.ledger.residual,
        faulted: metrics.faulted,
        capacity_pauses,
        full_evaluations_per_second: clock
            .and_then(|clock| clock.controller_work)
            .and_then(|work| work.full_evaluations_per_second),
    }
}

fn inspection(snapshot: &OrganismSnapshot) -> Inspection {
    let organism = &snapshot.organism;
    Inspection {
        genome: organism.genome.get(),
        parent: organism.parent.map(|parent| parent.get()),
        lineage: organism.lineage.get(),
        generation: organism.generation.get(),
        birth_tick: organism.birth_tick.get(),
        age_ticks: snapshot.age_ticks,
        position: organism.position,
        velocity: organism.velocity,
        energy: organism.energy,
        energy_change_rate: organism.energy_change_rate,
        phase: organism.phase,
        cooldown_until_tick: organism.cooldown_deadline.get(),
        topology: snapshot.topology,
        hidden_widths: snapshot.hidden_widths.clone(),
        parameters: snapshot.parameters,
        sensing_scale: snapshot.traits.sensing_scale(),
        motion_response: snapshot.traits.motion_response().to_vec(),
        affinity: snapshot.traits.affinity().to_vec(),
        local: LocalRecord {
            cells: snapshot
                .local
                .cells
                .iter()
                .map(|cell| ExchangeCellRecord {
                    cell: cell.cell,
                    weight: cell.weight,
                    energy: cell.energy,
                    efficiency: cell.efficiency,
                })
                .collect(),
            density: snapshot.local.density,
            request: snapshot.local.request,
            gain: snapshot.local.gain,
            toxicity: snapshot.local.toxicity,
        },
        decoded: snapshot.decoded.map(|decoded| Decoded {
            attempt_rate: decoded.attempt_rate,
            attempt_probability: decoded.attempt_probability,
            child_fraction: decoded.child_fraction,
            emission_gate: decoded.emission_gate,
            emission_direction: decoded.emission.map(|emission| emission.direction.to_vec()),
            emission_spend_fraction: decoded.emission.map(|emission| emission.spend_fraction),
            motor: decoded.motor.map(|motor| DecodedMotor {
                energy_gradient: motor.energy_gradient,
                chemical_gradient: motor.chemical_gradient,
                chiral_contour: motor.chiral_contour,
                heading_propulsion: motor.heading_propulsion,
            }),
            budding: decoded.budding.map(|budding| DecodedBudding {
                radial: budding.radial,
                tangential: budding.tangential,
            }),
            emt_gate: decoded.emt_gate,
            wake_pump: decoded.wake_pump,
        }),
        recurrent_state: (!organism.held.recurrent_state().is_empty())
            .then(|| organism.held.recurrent_state().to_vec()),
        secretory_readiness: snapshot.secretory_readiness,
        effective_affinity: snapshot
            .effective_affinity
            .map(|affinity| affinity.to_vec()),
        last_neighbor_h0: snapshot.last_neighbor_h0,
        polarity: snapshot
            .traits
            .polarity_strength()
            .map(|_| organism.polarity),
        polarity_strength: snapshot.traits.polarity_strength(),
        wedge_curvature: snapshot.traits.wedge_curvature(),
        cadherin_tag: snapshot.cadherin_tag(),
        cohesiveness: snapshot.cohesiveness(),
        sensed: snapshot.sensed.as_ref().map(|sensed| SensedRecord {
            tick: sensed.tick.get(),
            scale: sensed.scale,
            evaluated: sensed.evaluated,
            raw: [
                sensed.raw.values.to_vec(),
                sensed.raw.dx.to_vec(),
                sensed.raw.dy.to_vec(),
            ],
            inputs: sensed.observation.inputs.to_vec(),
            gradients: sensed.observation.gradients.to_vec(),
        }),
        activations: snapshot
            .activations
            .as_ref()
            .map(|activations| ActivationsRecord {
                tick: activations.tick.get(),
                hidden: activations.hidden.clone(),
            }),
        transactions: flife_studio::recent(&snapshot.transactions).map(|recent| {
            TransactionsRecord {
                steps: recent.steps,
                ticks: recent.ticks.map(Tick::get),
                uptake: recent.uptake,
                maintenance: recent.maintenance,
                motion: recent.motion,
                emission: recent.emission,
                births: recent.births,
                endowed: recent.endowed,
                byproduct_staged: (recent.byproduct_staged > 0.0)
                    .then_some(recent.byproduct_staged),
                trophallaxis: (recent.trophallaxis != 0.0).then_some(recent.trophallaxis),
                net: recent.net,
                reproduction: recent.reproduction.map(|outcome| match outcome {
                    ReproductionOutcome::CoolingDown { .. } => "cooling-down",
                    ReproductionOutcome::NoAttempt => "no-attempt",
                    ReproductionOutcome::Unviable(_) => "unviable",
                    ReproductionOutcome::Born { .. } => "born",
                    ReproductionOutcome::Rejected { .. } => "rejected",
                    ReproductionOutcome::Refused { .. } => "refused",
                }),
            }
        }),
        descendants: snapshot
            .descendants
            .as_ref()
            .map(|descendants| DescendantsRecord {
                since: descendants.since.get(),
                children_born: descendants.children_born,
                children_living: descendants.children_living,
                born: descendants.born,
                living: descendants.living,
                ancestors: descendants
                    .path
                    .iter()
                    .map(|ancestor| AncestorRecord {
                        organism: ancestor.organism.get(),
                        generation: ancestor.generation.get(),
                        birth_tick: ancestor.birth_tick.get(),
                        alive: ancestor.alive,
                        born: ancestor.born,
                        living: ancestor.living,
                    })
                    .collect(),
                beyond: descendants.beyond,
            }),
    }
}

fn end(why: &End) -> (&'static str, Option<String>) {
    match why {
        End::Paused => ("paused", None),
        End::Reached => ("reached", None),
        End::CapacityPaused { detail } => ("capacity-paused", Some(detail.clone())),
        End::Failed { kind, detail } => (kind, Some(detail.clone())),
        End::Closed => ("closed", None),
    }
}

/// Remember the highest-sequence checkpoint published or resumed so an
/// out-of-order status never regresses telemetry or `end.checkpoint_tick`.
fn note_checkpoint(slot: &mut Option<(u64, Tick)>, sequence: u64, tick: Tick) {
    if slot.is_none_or(|(previous, _)| sequence >= previous) {
        *slot = Some((sequence, tick));
    }
}

/// The next frame's start: one `period` after this frame's slot, so an
/// oversleep shortens the next wait instead of delaying every later frame,
/// or `now` when this frame ran past it, so a long frame is not followed by
/// a burst of frames catching up.
fn next_slot(slot: Instant, period: Duration, now: Instant) -> Instant {
    (slot + period).max(now)
}

fn feature_record(feature: V2Feature) -> Record<'static> {
    let scope = match feature.scope() {
        Scope::Run => "run",
        Scope::Model => "model",
        Scope::Numerics => "numerics",
        Scope::Execution => "execution",
        Scope::Presentation => "presentation",
    };
    Record::Feature {
        schema: STUDIO_SCHEMA,
        slug: feature.slug(),
        bit: feature.bit(),
        scope,
        bundle_a_default: feature.default_in_bundle_a(),
        bundle_b_default: feature.default_in_bundle_b(),
        inv08_status: feature.inv08_status(),
        abi_impact: feature.abi_impact(),
    }
}

fn load_toml(text: &str, overrides: &[FeatureOverride]) -> Result<ValidatedConfig, CoreError> {
    let mut parsed = RunConfig::from_toml(text)?;
    apply_feature_overrides(&mut parsed, overrides)?;
    flife_core::validate(parsed)
}

/// Resolve the opening colour mapping for `flife-studio`: an explicit `--color`
/// flag is preserved verbatim (and gated by [`validate_v2_visual_style`]),
/// whereas a `field-ecology-v2*` preset's default v2 mapping (such as
/// `morphogenesis-tissue-v2.toml`'s `cell-state-v1`) falls back cleanly to
/// [`ColorMapping::Lineage`] when `v2-visual-mappings` is disabled via
/// `--v1-compat` or `--disable v2-visual-mappings`.
fn resolve_opening_color_mapping(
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
/// overlays (`trail-carrier`, `vascular-conductance`) on v1 models or when
/// `v2-visual-mappings` is disabled.
fn validate_v2_visual_style(
    config: &ValidatedConfig,
    mapping: ColorMapping,
    field_mapping: FieldMapping,
) -> Result<(), CoreError> {
    if config.is_v2_feature_enabled(V2Feature::V2VisualMappings) {
        return Ok(());
    }
    if mapping.is_v2() {
        return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
            path: "presentation.color_mapping".into(),
            problem: format!(
                "`{}` requires a field-ecology-v2 model with `v2-visual-mappings` enabled",
                mapping.name()
            ),
        }]));
    }
    if field_mapping.is_v2_overlay() {
        return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
            path: "presentation.field_mapping".into(),
            problem: format!(
                "`{}` requires a field-ecology-v2 model with `v2-visual-mappings` enabled",
                field_mapping.name()
            ),
        }]));
    }
    Ok(())
}

fn load(path: &Path, overrides: &[FeatureOverride]) -> Result<ValidatedConfig, ExitCode> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| fail("io", format!("{}: {error}", path.display()), 2))?;
    load_toml(&text, overrides).map_err(|error| fail(error.kind(), error.to_string(), 2))
}

fn print(record: &impl Serialize) {
    match serde_json::to_string(record) {
        Ok(line) => {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{line}");
            let _ = out.flush();
        }
        Err(error) => {
            fail("serialization", error.to_string(), 1);
        }
    }
}

fn fail(kind: &str, detail: String, code: u8) -> ExitCode {
    let record = ErrorRecord {
        schema: ERROR_SCHEMA,
        kind,
        detail,
    };
    if let Ok(line) = serde_json::to_string(&record) {
        let _ = writeln!(std::io::stderr().lock(), "{line}");
    }
    ExitCode::from(code)
}

#[cfg(test)]
mod tests {
    //! The FL-022 records as the binary prints them: what the window-run
    //! paths print is `status_record` serialized, which needs no window.
    //! And FL-024's offscreen arguments, on the parser alone.

    use clap::Parser;
    use flife_core::ids::{CommandId, ResourceEpoch};
    use flife_core::{Tick, ValidatedConfig};
    use flife_engine::Disposition;
    use flife_runtime::{CancelReason, Outcome};
    use flife_studio::{ColorMapping, FieldMapping, Status, Stroke};
    use serde_json::{Value, json};

    #[test]
    fn bounded_native_window_arguments() {
        let parse = |args: &[&str]| {
            super::Cli::try_parse_from(["flife-studio", "preset.toml"].iter().chain(args).copied())
        };
        let cli = parse(&["--live-seconds", "600", "--live-warmup-seconds", "30"])
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(cli.live_seconds.map(std::num::NonZeroU64::get), Some(600));
        assert_eq!(cli.live_warmup_seconds, Some(30));
        for args in [
            &["--live-seconds", "0"][..],
            &["--live-warmup-seconds", "10"],
            &["--offscreen", "4", "--live-seconds", "5"],
        ] {
            assert!(parse(args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn offscreen_arguments_are_parsed_and_refused() {
        let parse = |args: &[&str]| {
            super::Cli::try_parse_from(["flife-studio", "preset.toml"].iter().chain(args).copied())
        };
        let cli = parse(&["--offscreen", "2.5"]).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(cli.offscreen, Some(2.5));
        assert_eq!(cli.scale.get(), 2, "two pixels a point by default");
        let cli = parse(&["--offscreen", "1", "--scale", "3"]).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((cli.offscreen, cli.scale.get()), (Some(1.0), 3));
        let cli = parse(&[]).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(cli.offscreen, None, "a window by default");
        assert!(!cli.offscreen_zooms);
        let cli =
            parse(&["--offscreen", "1", "--offscreen-zooms"]).unwrap_or_else(|e| panic!("{e}"));
        assert!(cli.offscreen_zooms);
        for args in [
            &["--offscreen", "0"][..],
            &["--offscreen", "-1"],
            &["--offscreen", "NaN"],
            &["--offscreen", "inf"],
            &["--offscreen", "soon"],
            &["--offscreen", "1", "--scale", "0"],
            // A scale and posted moves are an offscreen surface's.
            &["--scale", "2"],
            &["--offscreen-zooms"],
        ] {
            assert!(parse(args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn timeline_and_export_arguments_are_parsed_and_refused() {
        let parse = |args: &[&str]| {
            super::Cli::try_parse_from(["flife-studio", "preset.toml"].iter().chain(args).copied())
        };
        let cli = parse(&["--timeline", "t.ndjson"]).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(cli.timeline.as_deref(), Some("t.ndjson".as_ref()));
        let cli = parse(&["--offscreen", "1", "--timeline", "t"]).unwrap_or_else(|e| panic!("{e}"));
        assert!(cli.timeline.is_some(), "an offscreen session records too");
        let cli = parse(&["--export", "t", "--out", "d"]).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            (cli.export.as_deref(), cli.out.as_deref(), cli.export_fps),
            (Some("t".as_ref()), Some("d".as_ref()), None)
        );
        assert!(cli.export_source_run.is_none());
        let cli = parse(&[
            "--export",
            "t",
            "--out",
            "d",
            "--export-source-run",
            "moved-run",
        ])
        .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            cli.export_source_run.as_deref(),
            Some(std::path::Path::new("moved-run"))
        );
        let cli = parse(&["--export", "t", "--out", "d", "--export-fps", "60"])
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(cli.export_fps.map(std::num::NonZeroU32::get), Some(60));
        assert!(!cli.export_mp4, "no MP4 unless asked");
        let cli = parse(&["--export", "t", "--out", "d", "--export-mp4"])
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(cli.export_mp4);
        assert!(
            parse(&["--export", "t", "--out", "d", "--export-stream-mp4"])
                .unwrap_or_else(|e| panic!("{e}"))
                .export_stream_mp4
        );
        for args in [
            &["--export-stream-mp4"][..],
            &[
                "--export",
                "t",
                "--out",
                "d",
                "--export-mp4",
                "--export-stream-mp4",
            ],
            // An export needs its directory, and the directory its export.
            &["--export", "t"][..],
            &["--out", "d"],
            &["--export-fps", "30"],
            &["--export-source-run", "moved-run"],
            &["--export-mp4"],
            &["--offscreen", "1", "--export-mp4"],
            &["--export", "t", "--out", "d", "--export-fps", "0"],
            // An export opens no Studio: it neither records nor runs one.
            &["--export", "t", "--out", "d", "--timeline", "u"],
            &["--export", "t", "--out", "d", "--offscreen", "1"],
        ] {
            assert!(parse(args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn frames_keep_their_schedule_through_oversleeping() {
        use std::time::{Duration, Instant};
        let period = Duration::from_secs(1) / 30;
        let work = Duration::from_millis(15);
        let base = Instant::now();
        // Every wait overshoots by 6 ms, as macOS' timer slack did (the
        // median for a 16.7 ms sleep): frames still start `period` apart.
        let (mut slot, mut start) = (base, base);
        for frame in 1..=300 {
            slot = super::next_slot(slot, period, start + work);
            assert_eq!(slot, base + period * frame, "frame {frame} keeps its slot");
            start = slot + Duration::from_millis(6);
        }
        // A frame that runs past its slot: the next starts at its end, and
        // the schedule goes on from there, one frame a period.
        let end = start + period * 3;
        let next = super::next_slot(slot, period, end);
        assert_eq!(next, end, "no frame starts before the long one ends");
        assert_eq!(super::next_slot(next, period, next + work), end + period);
    }

    fn line(status: &Status) -> Value {
        serde_json::to_value(super::status_record(status)).unwrap_or(Value::Null)
    }

    #[test]
    fn submitted_records_carry_each_strokes_payload() {
        let mut direction = [0.0; 32];
        direction[5] = -0.25;
        let submitted = |stroke| Status::Submitted {
            command: CommandId::new(7),
            stroke,
            seen: Tick::new(40),
            effective: Tick::new(41),
        };
        let material = line(&submitted(Stroke::Material {
            cell: [3, 4],
            amount: 64.0,
            direction,
        }));
        let mut expected = json!({
            "record": "submitted",
            "schema": "frankenlife.studio.v1",
            "command": 7,
            "brush": "material",
            "cell": [3, 4],
            "amount": 64.0,
            "direction": direction.to_vec(),
            "center": null,
            "radius": null,
            "disposition": null,
            "count": null,
            "endowment": null,
            "seen_tick": 40,
            "effective_tick": 41
        });
        assert_eq!(material, expected);
        expected["cell"] = Value::Null;
        expected["center"] = json!([1.5, 2.5]);
        expected["radius"] = json!(3.0);
        assert_eq!(
            line(&submitted(Stroke::MaterialRegion {
                center: [1.5, 2.5],
                radius: 3.0,
                amount: 64.0,
                direction,
            })),
            expected
        );
        let trail_direction = [0.6, 0.0, 0.0, -0.0, 0.0, 0.0, 0.0, -0.8];
        expected["brush"] = json!("trail");
        expected["direction"] = json!(trail_direction);
        assert_eq!(
            line(&submitted(Stroke::TrailRegion {
                center: [1.5, 2.5],
                radius: 3.0,
                amount: 64.0,
                direction: trail_direction,
            })),
            expected
        );
        expected["brush"] = json!("energy");
        expected["direction"] = Value::Null;
        assert_eq!(
            line(&submitted(Stroke::EnergyRegion {
                center: [1.5, 2.5],
                radius: 3.0,
                amount: 64.0,
            })),
            expected
        );
        for (disposition, name) in [
            (Disposition::Recycle, "recycle"),
            (Disposition::Dissipate, "dissipate"),
            (Disposition::Remove, "remove"),
        ] {
            let removal = line(&submitted(Stroke::Removal {
                center: [1.5, 2.5],
                radius: 3.0,
                disposition,
            }));
            for (key, value) in [
                ("brush", json!("removal")),
                ("cell", Value::Null),
                ("amount", Value::Null),
                ("direction", Value::Null),
                ("center", json!([1.5, 2.5])),
                ("radius", json!(3.0)),
                ("disposition", json!(name)),
            ] {
                expected[key] = value;
            }
            assert_eq!(removal, expected);
        }
        let introduction = line(&submitted(Stroke::Introduction {
            cell: [9, 1],
            count: 8,
            energy: 2.0,
        }));
        assert_eq!(introduction["brush"], "introduction");
        assert_eq!(introduction["cell"], json!([9, 1]));
        assert_eq!(introduction["count"], 8);
        assert_eq!(introduction["endowment"], 2.0);
        assert_eq!(introduction["amount"], Value::Null);
        let energy = line(&submitted(Stroke::Energy {
            cell: [0, 31],
            amount: 64.0,
        }));
        assert_eq!(energy["brush"], "energy");
        assert_eq!(
            (&energy["cell"], &energy["amount"]),
            (&json!([0, 31]), &json!(64.0))
        );
    }

    #[test]
    fn clock_records_carry_the_reading() {
        let reading = flife_studio::ClockReading {
            wall_seconds: 1.25,
            ticks: 160,
            ticks_per_second: 128.0,
            simulation_rate: 1.0,
            frames: 75,
            frames_per_second: 60.0,
            committed: Tick::new(1_000),
            shown: Some(Tick::new(999)),
            behind: Some(1),
            evaluations: Some(4_096),
            evaluations_per_second: Some(3_276.8),
            controller_work: None,
        };
        let record = serde_json::to_value(super::clock_record(&reading)).unwrap_or(Value::Null);
        assert_eq!(
            record,
            json!({
                "record": "clock",
                "schema": "frankenlife.studio.v1",
                "wall_seconds": 1.25,
                "ticks": 160,
                "ticks_per_second": 128.0,
                "simulation_rate": 1.0,
                "frames": 75,
                "frames_per_second": 60.0,
                "committed_tick": 1000,
                "shown_tick": 999,
                "behind_ticks": 1,
                "evaluations": 4096,
                "evaluations_per_second": 3276.8
            })
        );
    }

    #[test]
    fn submitted_clone_records_keep_the_full_donor_and_external_endowment() {
        let record = line(&Status::Submitted {
            command: CommandId::new(7),
            stroke: Stroke::Cloning {
                donor: flife_core::ids::OrganismId::new(u64::MAX),
                cell: [9, 1],
                count: 3,
                energy: 2.25,
            },
            seen: Tick::new(4),
            effective: Tick::new(5),
        });
        assert_eq!(
            record,
            json!({
                "record": "submitted",
                "schema": "frankenlife.studio.v1",
                "command": 7,
                "brush": "cloning",
                "donor": u64::MAX,
                "cell": [9, 1],
                "amount": null,
                "direction": null,
                "center": null,
                "radius": null,
                "disposition": null,
                "count": 3,
                "endowment": 2.25,
                "seen_tick": 4,
                "effective_tick": 5
            })
        );
    }

    #[test]
    fn finished_records_reconcile_the_tick_and_energy() {
        let applied = line(&Status::Finished {
            command: CommandId::new(2),
            outcome: Outcome::Applied {
                tick: Tick::new(10),
                published: Tick::new(11),
                epoch: ResourceEpoch::new(12),
                applied: 63.5,
                cursor: 0,
            },
        });
        assert_eq!(
            applied,
            json!({
                "record": "finished",
                "schema": "frankenlife.studio.v1",
                "command": 2,
                "outcome": "applied",
                "tick": 10,
                "published_tick": 11,
                "energy": 63.5,
                "detail": null
            })
        );
        let cancelled = line(&Status::Finished {
            command: CommandId::new(3),
            outcome: Outcome::Cancelled {
                boundary: Tick::new(5),
                reason: CancelReason::SessionClosed,
                cursor: 1,
            },
        });
        assert_eq!(cancelled["outcome"], "cancelled");
        assert_eq!(cancelled["tick"], 5);
        assert_eq!(cancelled["energy"], Value::Null);
        assert_eq!(cancelled["detail"], "SessionClosed");
    }

    /// Plan §14.3's temporary measurement region: a measurement's record
    /// carries the disk, the epoch it was seen on, the committed boundary
    /// it was read at and everything it holds, each figure the
    /// measurement's own.
    #[test]
    fn measured_records_carry_the_disk_and_what_it_holds() {
        for (carrier_energy, carriers) in [
            (
                flife_field::CarrierEnergy {
                    nutrient: 812.46,
                    trail: None,
                },
                json!({ "nutrient": 812.46, "trail": null }),
            ),
            (
                flife_field::CarrierEnergy {
                    nutrient: 812.46,
                    trail: Some(0.0),
                },
                json!({ "nutrient": 812.46, "trail": 0.0 }),
            ),
            (
                flife_field::CarrierEnergy {
                    nutrient: 700.21,
                    trail: Some(112.25),
                },
                json!({ "nutrient": 700.21, "trail": 112.25 }),
            ),
        ] {
            let measurement = flife_engine::RegionMeasurement {
                tick: Tick::new(5_120),
                center: [12.3, 45.6],
                radius: 4.56,
                organisms: 17,
                organism_energy: 41.23,
                lineages: 3,
                cells: 1_064,
                field_energy: 812.46,
                carrier_energy,
            };
            assert_eq!(
                line(&Status::Measured {
                    seen: Tick::new(5_118),
                    measurement,
                }),
                json!({
                    "record": "measured",
                    "schema": "frankenlife.studio.v1",
                    "seen_tick": 5_118,
                    "tick": 5_120,
                    "center": [12.3, 45.6],
                    "radius": 4.56,
                    "organisms": 17,
                    "organism_energy": 41.23,
                    "lineages": 3,
                    "cells": 1_064,
                    "field_energy": 812.46,
                    "field_carriers": carriers
                })
            );
        }
    }

    /// Plan §13.4: the `open` record carries the affinity projection's
    /// matrix and scaling: rows 7, 14 and 25 of the Sylvester Hadamard
    /// matrix, every entry `(−1)^popcount(row & channel)` written out, the
    /// divisor √32 and the preset's affinity norm limit.
    #[test]
    fn the_open_record_carries_the_projections_matrix_and_scaling() {
        let config = flife_core::ValidatedConfig::from_toml(include_str!(
            "../../../presets/reference-small-world.toml"
        ))
        .expect("the preset");
        let rows = [7_usize, 14, 25];
        let matrix: Vec<Vec<i64>> = rows
            .iter()
            .map(|row| {
                (0..32_usize)
                    .map(|channel| {
                        if (row & channel).count_ones() % 2 == 0 {
                            1
                        } else {
                            -1
                        }
                    })
                    .collect()
            })
            .collect();
        let halved = flife_core::ValidatedConfig::from_toml(
            &include_str!("../../../presets/reference-small-world.toml").replacen(
                "affinity_norm_limit = 1.0",
                "affinity_norm_limit = 0.5",
                1,
            ),
        )
        .expect("a world at half the limit");
        for (config, limit) in [(config, 1.0), (halved, 0.5)] {
            assert_eq!(
                serde_json::to_value(super::ProjectionRecord::of(&config)).expect("serializes"),
                json!({
                    "rows": rows,
                    "matrix": matrix,
                    "divisor": 32.0_f64.sqrt(),
                    "affinity_limit": limit
                })
            );
        }
    }

    #[test]
    fn field_depletion_submission_records_include_the_explicit_carrier_and_fraction() {
        for (carrier, name, brush) in [
            (
                flife_engine::FieldCarrier::Nutrient,
                "nutrient",
                "deplete-nutrient",
            ),
            (flife_engine::FieldCarrier::Trail, "trail", "deplete-trail"),
        ] {
            let record = line(&Status::Submitted {
                command: CommandId::new(7),
                stroke: Stroke::DepleteField {
                    center: [1.5, 2.5],
                    radius: 3.0,
                    fraction: 0.5,
                    carrier,
                },
                seen: Tick::new(40),
                effective: Tick::new(41),
            });
            assert_eq!(
                record,
                json!({
                    "record": "submitted", "schema": "frankenlife.studio.v1",
                    "command": 7, "brush": brush,
                    "carrier": name, "fraction": 0.5,
                    "cell": null, "amount": null, "direction": null,
                    "center": [1.5, 2.5], "radius": 3.0, "disposition": null,
                    "count": null, "endowment": null,
                    "seen_tick": 40, "effective_tick": 41,
                })
            );
        }
    }

    /// Plan §2.2: a follow's record names the line's origin and the
    /// boundary it began at; a hand-off's names the heir, the tick the one
    /// before it died, and how many times the line has passed.
    #[test]
    fn following_and_handed_records_carry_the_line() {
        let begun = flife_engine::Followed {
            origin: flife_core::ids::OrganismId::new(455),
            organism: flife_core::ids::OrganismId::new(455),
            since: Tick::new(5_120),
            handoffs: 0,
            alive: true,
        };
        assert_eq!(
            line(&Status::Following {
                seen: Tick::new(5_118),
                line: begun,
            }),
            json!({
                "record": "following",
                "schema": "frankenlife.studio.v1",
                "origin": 455,
                "seen_tick": 5_118,
                "tick": 5_120
            })
        );
        let passed = flife_engine::Followed {
            organism: flife_core::ids::OrganismId::new(1_234),
            since: Tick::new(6_001),
            handoffs: 2,
            ..begun
        };
        let value = serde_json::to_value(super::handed_record(&passed, Some(Tick::new(6_001))))
            .expect("serializes");
        assert_eq!(
            value,
            json!({
                "record": "handed",
                "schema": "frankenlife.studio.v1",
                "origin": 455,
                "organism": 1_234,
                "since": 6_001,
                "handoffs": 2,
                "shown_tick": 6_001
            })
        );
    }

    /// FL-021 (plan §14.2): an inspection's record carries what the watched
    /// organism sensed, the activations of its held output, what its budget
    /// stages added up to, and what the committed field offers it where it
    /// stands, every value the snapshot's own, bit for bit.
    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "an F32 written out reads back as itself"
    )]
    fn inspected_records_carry_what_it_sensed_its_activations_transactions_and_surroundings() {
        let config = flife_core::ValidatedConfig::from_toml(include_str!(
            "../../../presets/reference-small-world.toml"
        ))
        .expect("the preset");
        let mut world = flife_engine::World::found(
            &config,
            flife_engine::Arrangement::FreeList,
            flife_engine::NumericalProfile::reference_f32().expect("the profile"),
        )
        .expect("founds");
        let id = world.population().ids().next().expect("a founder");
        world.watch(Some(id));
        for _ in 0..2 {
            world.step().expect("steps");
        }
        let snapshot = world
            .organism_snapshot(id)
            .expect("inspects")
            .expect("it lives");
        let sensed = snapshot.sensed.clone().expect("sensed");
        let activations = snapshot.activations.clone().expect("activations");
        let transactions = snapshot.transactions.clone();
        let here = snapshot.local.clone();
        let record = serde_json::to_value(super::status_record(&Status::Inspected {
            organism: id,
            seen: Tick::new(2),
            snapshot: Some(Box::new(snapshot)),
        }))
        .unwrap_or(Value::Null);
        let bits = |value: &Value| -> Vec<u64> {
            value
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_f64)
                .map(f64::to_bits)
                .collect()
        };
        let read = &record["snapshot"]["sensed"];
        assert_eq!(read["tick"], 1);
        assert_eq!(
            read["scale"].as_f64().map(f64::to_bits),
            Some(sensed.scale.to_bits())
        );
        assert_eq!(read["evaluated"], true);
        assert_eq!(
            bits(&read["inputs"]),
            sensed.observation.inputs.map(f64::to_bits).to_vec()
        );
        for (plane, values) in [sensed.raw.values, sensed.raw.dx, sensed.raw.dy]
            .iter()
            .enumerate()
        {
            assert_eq!(bits(&read["raw"][plane]), values.map(f64::to_bits).to_vec());
        }
        let gradients: Vec<u64> = read["gradients"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(bits)
            .collect();
        assert_eq!(
            gradients,
            sensed
                .observation
                .gradients
                .iter()
                .flatten()
                .map(|gradient| gradient.to_bits())
                .collect::<Vec<_>>()
        );
        let brain = &record["snapshot"]["activations"];
        assert_eq!(brain["tick"], 2);
        assert_eq!(
            brain["hidden"].as_array().map(Vec::len),
            Some(activations.hidden.len())
        );
        for (layer, values) in activations.hidden.iter().enumerate() {
            let read: Vec<u32> = brain["hidden"][layer]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_f64)
                .map(|value| (value as f32).to_bits())
                .collect();
            assert_eq!(
                read,
                values
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
        // The two steps' transactions, summed here in step order.
        assert_eq!(transactions.len(), 2);
        let sum = |part: &dyn Fn(&flife_engine::Transactions) -> f64| {
            transactions
                .iter()
                .fold(0.0, |total, step| total + part(step))
        };
        let ledger = &record["snapshot"]["transactions"];
        assert_eq!(ledger["steps"], 2);
        assert_eq!(ledger["ticks"], serde_json::json!([0, 1]));
        for (name, expected) in [
            (
                "uptake",
                sum(&|step| step.uptake.gain - step.uptake.toxicity.paid),
            ),
            (
                "maintenance",
                sum(&|step| step.maintenance.map_or(0.0, |paid| paid.cost.paid)),
            ),
            (
                "motion",
                sum(&|step| step.motion.map_or(0.0, |paid| paid.cost.paid)),
            ),
            (
                "emission",
                sum(&|step| step.emission.map_or(0.0, |paid| paid.cost.paid)),
            ),
            ("net", transactions[1].closing - transactions[0].opening),
        ] {
            assert_eq!(
                ledger[name].as_f64().map(f64::to_bits),
                Some(expected.to_bits()),
                "{name}"
            );
        }
        assert!(ledger["maintenance"].as_f64() > Some(0.0), "it paid upkeep");
        let reproduction = match transactions[1].reproduction {
            Some(super::ReproductionOutcome::CoolingDown { .. }) => "cooling-down",
            Some(super::ReproductionOutcome::NoAttempt) => "no-attempt",
            Some(super::ReproductionOutcome::Unviable(_)) => "unviable",
            Some(super::ReproductionOutcome::Born { .. }) => "born",
            Some(super::ReproductionOutcome::Rejected { .. }) => "rejected",
            Some(super::ReproductionOutcome::Refused { .. }) => "refused",
            None => "none",
        };
        assert_eq!(ledger["reproduction"], reproduction);

        let local = &record["snapshot"]["local"];
        assert!(!here.cells.is_empty());
        assert_eq!(
            local["cells"].as_array().map(Vec::len),
            Some(here.cells.len())
        );
        for (read, cell) in local["cells"]
            .as_array()
            .into_iter()
            .flatten()
            .zip(&here.cells)
        {
            assert_eq!(read["cell"].as_u64(), u64::try_from(cell.cell).ok());
            assert_eq!(
                read["energy"]
                    .as_f64()
                    .map(|energy| (energy as f32).to_bits()),
                Some(cell.energy.to_bits())
            );
            for (name, expected) in [("weight", cell.weight), ("efficiency", cell.efficiency)] {
                assert_eq!(
                    read[name].as_f64().map(f64::to_bits),
                    Some(expected.to_bits()),
                    "{name}"
                );
            }
        }
        for (name, expected) in [
            ("density", here.density),
            ("request", here.request),
            ("gain", here.gain),
            ("toxicity", here.toxicity),
        ] {
            assert_eq!(
                local[name].as_f64().map(f64::to_bits),
                Some(expected.to_bits()),
                "{name}"
            );
        }
        // An untraced world's snapshot carries no descendants.
        assert_eq!(record["snapshot"]["descendants"], Value::Null);
    }

    /// FL-021's Descendants: the record names every count, every ancestor
    /// the path holds, nearest first, and how many more lie beyond it.
    #[test]
    fn inspected_records_carry_descendants_and_every_ancestor() {
        use flife_core::ids::{Generation, OrganismId};
        use flife_engine::{Ancestor, Descendants};
        let config = flife_core::ValidatedConfig::from_toml(include_str!(
            "../../../presets/reference-small-world.toml"
        ))
        .expect("the preset");
        let mut world = flife_engine::World::found(
            &config,
            flife_engine::Arrangement::FreeList,
            flife_engine::NumericalProfile::reference_f32().expect("the profile"),
        )
        .expect("founds");
        world.trace_ancestry().expect("traces");
        let id = world.population().ids().next().expect("a founder");
        let mut snapshot = world
            .organism_snapshot(id)
            .expect("inspects")
            .expect("it lives");
        // A founder traced from its founding: nothing born, no ancestors.
        let founded = snapshot.descendants.clone().expect("traced");
        assert_eq!(founded.since, Tick::ZERO);
        assert_eq!(
            (founded.born, founded.living, founded.path.len()),
            (0, 0, 0)
        );
        let ancestor = |organism, generation, alive, living| Ancestor {
            organism: OrganismId::new(organism),
            generation: Generation::new(generation),
            birth_tick: Tick::new(organism * 10),
            alive,
            born: living * 3,
            living,
        };
        snapshot.descendants = Some(Descendants {
            since: Tick::new(1_024),
            children_born: 3,
            children_living: 2,
            born: 41,
            living: 17,
            path: vec![
                ancestor(455, 41, true, 204),
                ancestor(301, 38, false, 1_022),
            ],
            beyond: 5,
        });
        let record = serde_json::to_value(super::status_record(&Status::Inspected {
            organism: id,
            seen: Tick::ZERO,
            snapshot: Some(Box::new(snapshot)),
        }))
        .unwrap_or(Value::Null);
        assert_eq!(
            record["snapshot"]["descendants"],
            serde_json::json!({
                "since": 1_024,
                "children_born": 3,
                "children_living": 2,
                "born": 41,
                "living": 17,
                "ancestors": [
                    {"organism": 455, "generation": 41, "birth_tick": 4_550, "alive": true,
                     "born": 612, "living": 204},
                    {"organism": 301, "generation": 38, "birth_tick": 3_010, "alive": false,
                     "born": 3_066, "living": 1_022},
                ],
                "beyond": 5,
            })
        );
    }

    /// FL-021's on-demand weight dump: the `weights` record names the
    /// organism, the shown and read ticks, and its whole controller laid
    /// out as `flife inspect --weights` lays it out, every parameter bit for
    /// bit; a gone organism's has neither a tick nor a controller.
    #[test]
    fn weights_records_carry_every_parameter_by_layer() {
        use flife_core::ids::OrganismId;
        let config = flife_core::ValidatedConfig::from_toml(include_str!(
            "../../../presets/reference-small-world.toml"
        ))
        .expect("the preset");
        let world = flife_engine::World::found(
            &config,
            flife_engine::Arrangement::FreeList,
            flife_engine::NumericalProfile::reference_f32().expect("the profile"),
        )
        .expect("founds");
        let id = world.population().ids().nth(3).expect("an organism");
        let dump = world
            .organism_weights(id)
            .expect("dumps")
            .expect("it lives");
        let record = line(&Status::Weights {
            organism: id,
            seen: Tick::new(3),
            weights: Some(Box::new(dump.clone())),
        });
        assert_eq!(record["record"], "weights");
        assert_eq!(record["organism"], id.get());
        assert_eq!(record["seen_tick"], 3);
        assert_eq!(record["tick"], dump.tick.get());
        let controller = &record["controller"];
        assert_eq!(controller["genome"], dump.genome.get());
        assert_eq!(controller["topology"], dump.topology);
        assert_eq!(controller["parameters"], dump.parameters.len());
        let layers = controller["layers"].as_array().expect("layers");
        assert_eq!(layers.len(), dump.layers.len());
        let mut seen = 0;
        for (layer, shape) in layers.iter().zip(&dump.layers) {
            assert_eq!(layer["inputs"], shape.inputs);
            assert_eq!(layer["outputs"], shape.outputs);
            let value = |value: &Value| value.as_f64().expect("a number") as f32;
            for output in 0..shape.outputs {
                for input in 0..shape.inputs {
                    let at = shape.weight(output, input).expect("in the layer");
                    assert_eq!(
                        value(&layer["weights"][output][input]).to_bits(),
                        dump.parameters[at].to_bits(),
                        "weight [{output}][{input}]"
                    );
                    seen += 1;
                }
                let at = shape.bias(output).expect("in the layer");
                assert_eq!(
                    value(&layer["biases"][output]).to_bits(),
                    dump.parameters[at].to_bits(),
                    "bias [{output}]"
                );
                seen += 1;
            }
            assert_eq!(
                layer["weights"].as_array().map(Vec::len),
                Some(shape.outputs)
            );
            assert_eq!(
                layer["biases"].as_array().map(Vec::len),
                Some(shape.outputs)
            );
        }
        assert_eq!(seen, dump.parameters.len());
        let gone = line(&Status::Weights {
            organism: OrganismId::new(1 << 40),
            seen: Tick::new(3),
            weights: None,
        });
        assert_eq!(
            gone,
            json!({
                "record": "weights",
                "schema": super::STUDIO_SCHEMA,
                "organism": 1_u64 << 40,
                "seen_tick": 3,
                "tick": null,
                "controller": null,
            })
        );
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "an F32 written out reads back as itself"
    )]
    fn resize_refused_and_recurrent_inspected_records_serialize_cleanly() {
        let refused = line(&Status::ResizeRefused {
            drawable: [3840, 2160],
            pixels_per_point: 2.0,
            required: 240_000_000,
            available: 120_000_000,
        });
        assert_eq!(refused["record"], "status");
        assert_eq!(refused["status"], "resize-refused");
        assert_eq!(
            refused["why"],
            flife_core::CoreError::BudgetExhausted {
                budget: "",
                required: 0,
                available: 0,
            }
            .kind()
        );
        assert!(
            refused["detail"]
                .as_str()
                .is_some_and(|text| text.contains("3840x2160") && text.contains("240000000"))
        );

        let telemetry_metrics = flife_render::Metrics {
            tick: Tick::new(5),
            live: 10,
            organism_energy: 20.0,
            field_energy: 30.0,
            carrier_energy: flife_field::CarrierEnergy {
                nutrient: 24.5,
                trail: Some(5.5),
            },
            max_generation: 2,
            events: 0,
            parameters: 1024,
            genome_logical_bytes: 4096,
            genome_allocated_bytes: 4096,
            ledger: flife_core::LedgerReport {
                ticks: 5,
                initial: 50.0,
                current: 50.0,
                injected: 0.0,
                removed: 0.0,
                dissipated: 0.0,
                turnover: 0.0,
                residual: 0.0,
                normalized: None,
                versus_initial: None,
                versus_current: None,
                largest_tick_residual: 0.0,
                drift_per_tick: None,
                allowance: 1.0,
            },
            faulted: false,
            tally: Some(flife_render::Tally {
                since: Tick::ZERO,
                births: 4,
                introductions: 1,
                deaths: 2,
                evaluations: 100,
                parameter_evaluations: 0,
                input_organism_ticks: 0,
                input_parameter_ticks: 0,
                rejected_births: 3,
                refused_births: 7,
                uptake: 1.5,
            }),
        };
        let memory = flife_core::memory::MemoryAdmission {
            budget_bytes: 1_000_000,
            logical_parameters: 1024,
            logical_genome_bytes: 4096,
            genomes: 4096,
            state: 1024,
            field: 1024,
            scratch: 1024,
            births: 1024,
            render: 1024,
            checkpoint: 0,
            package: 0,
            restore: 0,
            reserve: 1024,
            backend: 0,
            peak_bytes: 10_240,
        };
        let telemetry = serde_json::to_value(super::telemetry_record(
            &telemetry_metrics,
            None,
            &memory,
            0,
        ))
        .expect("serializes telemetry");
        assert_eq!(telemetry["rejected_births"], 3);
        assert_eq!(telemetry["refused_births"], 7);
        assert_eq!(telemetry["organism_energy"], 20.0);
        assert_eq!(telemetry["field_energy"], 30.0);
        assert_eq!(
            telemetry["field_carriers"],
            json!({ "nutrient": 24.5, "trail": 5.5 })
        );
        for (trail, expected) in [(None, Value::Null), (Some(0.0), json!(0.0))] {
            let metrics = flife_render::Metrics {
                carrier_energy: flife_field::CarrierEnergy {
                    nutrient: 30.0,
                    trail,
                },
                ..telemetry_metrics
            };
            let telemetry =
                serde_json::to_value(super::telemetry_record(&metrics, None, &memory, 0))
                    .expect("serializes telemetry");
            assert_eq!(telemetry["field_energy"], 30.0);
            assert_eq!(
                telemetry["field_carriers"],
                json!({ "nutrient": 30.0, "trail": expected })
            );
        }

        let recurrent_toml = include_str!("../../../presets/reference-small-world.toml")
            .replace(
                "family = \"independent-dense-mlp-v1\"",
                "family = \"independent-recurrent-mlp-v1\"\nrecurrent_state_width = 4",
            )
            .replace(
                "catalog = \"dense-104-36-catalog-v1\"",
                "catalog = \"recurrent-104-36-catalog-v1\"",
            );
        let config = flife_core::ValidatedConfig::from_toml(&recurrent_toml).expect("valid");
        let mut world = flife_engine::World::found(
            &config,
            flife_engine::Arrangement::FreeList,
            flife_engine::NumericalProfile::reference_f32().expect("profile"),
        )
        .expect("founds");
        let id = world.population().ids().next().expect("founder");
        world.watch(Some(id));
        world.step().expect("steps");
        let snapshot = world
            .organism_snapshot(id)
            .expect("inspects")
            .expect("lives");
        let expected_state = snapshot.organism.held.recurrent_state().to_vec();
        assert_eq!(expected_state.len(), 4);
        let record = line(&Status::Inspected {
            organism: id,
            seen: Tick::new(1),
            snapshot: Some(Box::new(snapshot)),
        });
        let got: Vec<f32> = record["snapshot"]["recurrent_state"]
            .as_array()
            .expect("recurrent_state present on recurrent world")
            .iter()
            .map(|v| v.as_f64().expect("f64") as f32)
            .collect();
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_state
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );

        let mut checkpoint = Some((4, Tick::new(512)));
        super::note_checkpoint(&mut checkpoint, 3, Tick::new(256));
        assert_eq!(
            checkpoint,
            Some((4, Tick::new(512))),
            "stale lower sequence must not overwrite a newer checkpoint"
        );
        super::note_checkpoint(&mut checkpoint, 5, Tick::new(640));
        assert_eq!(checkpoint, Some((5, Tick::new(640))));
    }

    #[test]
    fn v2_feature_toggle_arguments_and_list_features_follow_v2_01_contract() {
        use clap::{CommandFactory, FromArgMatches};
        use flife_core::{FeatureOverride, V2Feature};

        let parse_raw = |args: &[&str]| {
            let matches = super::Cli::command().try_get_matches_from(
                std::iter::once("flife-studio").chain(args.iter().copied()),
            )?;
            let cli = super::Cli::from_arg_matches(&matches)?;
            let overrides = super::extract_feature_overrides(&cli, &matches);
            Ok::<_, clap::Error>((cli, overrides))
        };

        // Exact left-to-right CLI ordering is preserved.
        let (cli, overrides) = parse_raw(&[
            "v2.toml",
            "--disable",
            "all-v2",
            "--enable",
            "so2-motor,oases",
            "--disable",
            "oases",
        ])
        .unwrap_or_else(|error| panic!("{error}"));
        assert!(!cli.list_features);
        assert_eq!(
            overrides,
            vec![
                FeatureOverride::Disable("all-v2".to_owned()),
                FeatureOverride::Enable("so2-motor,oases".to_owned()),
                FeatureOverride::Disable("oases".to_owned()),
            ]
        );

        let (_, compat_first) = parse_raw(&["v2.toml", "--v1-compat", "--enable", "so2-motor"])
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(
            compat_first,
            vec![
                FeatureOverride::V1Compat,
                FeatureOverride::Enable("so2-motor".to_owned()),
            ]
        );
        let (_, compat_last) = parse_raw(&["v2.toml", "--enable", "so2-motor", "--v1-compat"])
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(
            compat_last,
            vec![
                FeatureOverride::Enable("so2-motor".to_owned()),
                FeatureOverride::V1Compat,
            ]
        );
        // Repeated `--v1-compat` is accepted (matching `flife-cli`) and keeps
        // the final reset position, preserving exact resolved semantics.
        let (_, compat_repeated_last) =
            parse_raw(&["v2.toml", "--v1-compat", "--enable", "oases", "--v1-compat"])
                .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(
            compat_repeated_last,
            vec![
                FeatureOverride::Enable("oases".to_owned()),
                FeatureOverride::V1Compat,
            ]
        );
        let (_, compat_repeated_first) =
            parse_raw(&["v2.toml", "--v1-compat", "--v1-compat", "--enable", "oases"])
                .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(
            compat_repeated_first,
            vec![
                FeatureOverride::V1Compat,
                FeatureOverride::Enable("oases".to_owned()),
            ]
        );

        // Export accepts founding toggles so exported timelines match config_hash.
        let (export_cli, export_overrides) = parse_raw(&[
            "v2.toml",
            "--disable",
            "oases",
            "--export",
            "t.ndjson",
            "--out",
            "out",
        ])
        .unwrap_or_else(|error| panic!("{error}"));
        assert!(export_cli.export.is_some());
        assert_eq!(
            export_overrides,
            vec![FeatureOverride::Disable("oases".to_owned())]
        );

        // Standalone `--list-features` succeeds without a config path.
        let (list_cli, list_overrides) =
            parse_raw(&["--list-features"]).unwrap_or_else(|error| panic!("{error}"));
        assert!(list_cli.list_features);
        assert!(list_cli.config.is_none());
        assert!(list_overrides.is_empty());

        // Strict INV-14 refusals: toggles are refused on `--resume`, and
        // `--list-features` is refused with run/config/resume/toggle flags.
        for refused in [
            &["--resume", "run-dir", "--disable", "oases"][..],
            &["--resume", "run-dir", "--enable", "oases"][..],
            &["--resume", "run-dir", "--v1-compat"][..],
            &["--resume", "run-dir", "--list-features"][..],
            &["v2.toml", "--list-features"][..],
            &["--list-features", "--disable", "oases"][..],
            &["--list-features", "--v1-compat"][..],
        ] {
            assert!(parse_raw(refused).is_err(), "{refused:?} must be refused");
        }

        // `--list-features` serializes all 21 features with exact metadata.
        let records: Vec<Value> = V2Feature::ALL
            .into_iter()
            .map(|feature| {
                serde_json::to_value(super::feature_record(feature))
                    .expect("serializes feature record")
            })
            .collect();
        assert_eq!(records.len(), 21);
        assert_eq!(records[0]["record"], "feature");
        assert_eq!(records[0]["slug"], "oases");
        assert_eq!(records[0]["scope"], "model");
        assert_eq!(records[0]["bundle_a_default"], false);
        assert_eq!(records[0]["bundle_b_default"], true);
        assert_eq!(records[20]["slug"], "v2-visual-mappings");
        assert_eq!(records[20]["scope"], "presentation");

        // `load_toml` refuses toggles on v1 configs and applies left-to-right
        // overrides cleanly on v2 configs.
        let v1_toml = include_str!("../../../presets/reference-small-world.toml");
        assert!(matches!(
            super::load_toml(v1_toml, &[FeatureOverride::V1Compat]),
            Err(flife_core::CoreError::InvalidConfig(_))
        ));
        let v2_toml = v1_toml.replacen(
            "model = \"field-ecology-v1\"",
            "model = \"field-ecology-v2\"",
            1,
        );
        let only_so2 = super::load_toml(&v2_toml, &compat_first).expect("v2 compat + so2-motor");
        assert_eq!(only_so2.v2_feature_bitmask(), V2Feature::So2Motor.bit());
        assert_eq!(only_so2.v2_abi().action_width, 40);
        let all_off = super::load_toml(&v2_toml, &compat_last).expect("v2 so2-motor then compat");
        assert_eq!(all_off.v2_feature_bitmask(), 0);
        assert_eq!(all_off.v2_abi().action_width, 36);
        assert_ne!(only_so2.config_hash(), all_off.config_hash());
        let repeated_off =
            super::load_toml(&v2_toml, &compat_repeated_last).expect("repeated compat last");
        assert_eq!(repeated_off.v2_feature_bitmask(), 0);
        let repeated_oases =
            super::load_toml(&v2_toml, &compat_repeated_first).expect("repeated compat first");
        assert_eq!(repeated_oases.v2_feature_bitmask(), V2Feature::Oases.bit());

        // `V2-16` CLI `--color` and `--field-mapping` parse and gate cleanly
        // on `v2-visual-mappings`.
        let parsed = parse_raw(&[
            "v2.toml",
            "--color",
            "cell-state",
            "--field-mapping",
            "trail-carrier",
        ])
        .expect("v2 visual CLI flags parse");
        assert_eq!(parsed.0.color, Some(ColorMapping::CellState));
        assert_eq!(parsed.0.field_mapping, FieldMapping::TrailCarrier);
        let v1_cfg = ValidatedConfig::from_toml(v1_toml).expect("v1 config");
        let v2_vis_on = super::load_toml(&v2_toml, &[]).expect("v2 default has v2-visual-mappings");
        let v2_vis_off = super::load_toml(
            &v2_toml,
            &[FeatureOverride::Disable("v2-visual-mappings".to_owned())],
        )
        .expect("v2 with visual mappings disabled");
        for mapping in [ColorMapping::CellState, ColorMapping::Polarity] {
            super::validate_v2_visual_style(&v2_vis_on, mapping, FieldMapping::Energy)
                .expect("v2 visual mapping allowed when enabled");
            assert!(matches!(
                super::validate_v2_visual_style(&v1_cfg, mapping, FieldMapping::Energy),
                Err(flife_core::CoreError::InvalidConfig(_))
            ));
            assert!(matches!(
                super::validate_v2_visual_style(&v2_vis_off, mapping, FieldMapping::Energy),
                Err(flife_core::CoreError::InvalidConfig(_))
            ));
        }
        for field_mapping in [
            FieldMapping::TrailCarrier,
            FieldMapping::VascularConductance,
        ] {
            super::validate_v2_visual_style(&v2_vis_on, ColorMapping::Lineage, field_mapping)
                .expect("v2 field overlay allowed when enabled");
            assert!(matches!(
                super::validate_v2_visual_style(&v1_cfg, ColorMapping::Lineage, field_mapping),
                Err(flife_core::CoreError::InvalidConfig(_))
            ));
            assert!(matches!(
                super::validate_v2_visual_style(&v2_vis_off, ColorMapping::Lineage, field_mapping),
                Err(flife_core::CoreError::InvalidConfig(_))
            ));
        }

        // FL-050 Cinema export CLI flags parse cleanly and refuse bad values.
        let cinema_1080 = parse_raw(&[
            "v2.toml",
            "--export",
            "t.ndjson",
            "--out",
            "out-dir",
            "--export-size",
            "1080p",
            "--export-every-ticks",
            "4",
            "--export-tick-range",
            "17..=29",
            "--export-camera",
            "cam.json",
        ])
        .expect("cinema 1080p CLI parses");
        assert_eq!(cinema_1080.0.export_size, Some([1920, 1080]));
        assert_eq!(
            cinema_1080
                .0
                .export_every_ticks
                .map(std::num::NonZeroU64::get),
            Some(4)
        );
        assert_eq!(cinema_1080.0.export_tick_range, Some([17, 29]));
        assert!(cinema_1080.0.export_camera.is_some());
        let cinema_4k = parse_raw(&[
            "v2.toml",
            "--export",
            "t.ndjson",
            "--out",
            "out-dir",
            "--export-size",
            "4K",
            "--export-fps",
            "60",
        ])
        .expect("cinema 4K 60fps CLI parses");
        assert_eq!(cinema_4k.0.export_size, Some([3840, 2160]));
        assert_eq!(
            cinema_4k.0.export_fps.map(std::num::NonZeroU32::get),
            Some(60)
        );
        for (flag, expected) in [
            ("2160x2160", [2160, 2160]),
            ("4k-square", [2160, 2160]),
            ("3840x2160", [3840, 2160]),
        ] {
            let parsed = parse_raw(&[
                "v2.toml",
                "--export",
                "t.ndjson",
                "--out",
                "out-dir",
                "--export-size",
                flag,
                "--export-fps",
                "60",
                "--export-every-ticks",
                "2",
            ])
            .expect("cinema 60fps resolution CLI parses");
            assert_eq!(parsed.0.export_size, Some(expected), "{flag}");
            assert_eq!(parsed.0.export_fps.map(std::num::NonZeroU32::get), Some(60));
        }
        for bad_cinema in [
            &[
                "v2.toml",
                "--export",
                "t",
                "--out",
                "d",
                "--export-size",
                "0x1080",
            ][..],
            &[
                "v2.toml",
                "--export",
                "t",
                "--out",
                "d",
                "--export-every-ticks",
                "0",
            ][..],
            &[
                "v2.toml",
                "--export",
                "t",
                "--out",
                "d",
                "--export-tick-range",
                "4..=8",
            ][..],
            &[
                "v2.toml",
                "--export",
                "t",
                "--out",
                "d",
                "--export-every-ticks",
                "2",
                "--export-tick-range",
                "8..=4",
            ][..],
            &["v2.toml", "--export-size", "1080p"][..],
        ] {
            assert!(
                parse_raw(bad_cinema).is_err(),
                "{bad_cinema:?} must be refused"
            );
        }
    }

    #[test]
    fn opening_color_mapping_falls_back_on_v2_compat_and_still_refuses_explicit_v2_flags() {
        use flife_core::FeatureOverride;

        let bundle_a_toml = include_str!("../../../presets/morphogenesis-tissue-v2.toml");
        let default_cfg = super::load_toml(bundle_a_toml, &[]).expect("Bundle A preset loads");
        let default_mapping =
            super::resolve_opening_color_mapping(&default_cfg, None).expect("default mapping");
        assert_eq!(default_mapping, ColorMapping::CellState);
        super::validate_v2_visual_style(&default_cfg, default_mapping, FieldMapping::Energy)
            .expect("Bundle A default cell-state mapping is valid");

        for overrides in [
            vec![FeatureOverride::V1Compat],
            vec![FeatureOverride::Disable("v2-visual-mappings".to_owned())],
        ] {
            let disabled_cfg =
                super::load_toml(bundle_a_toml, &overrides).expect("v2 preset with override");
            let fallback = super::resolve_opening_color_mapping(&disabled_cfg, None)
                .expect("fallback resolves cleanly");
            assert_eq!(
                fallback,
                ColorMapping::Lineage,
                "v2 preset default cell-state-v1 falls back to lineage when v2-visual-mappings is disabled ({overrides:?})"
            );
            super::validate_v2_visual_style(&disabled_cfg, fallback, FieldMapping::Energy)
                .expect("fallback lineage mapping passes v2 visual gate");

            // Explicit `--color cell-state` is preserved and still refused.
            let explicit =
                super::resolve_opening_color_mapping(&disabled_cfg, Some(ColorMapping::CellState))
                    .expect("explicit mapping preserved");
            assert_eq!(explicit, ColorMapping::CellState);
            assert!(matches!(
                super::validate_v2_visual_style(&disabled_cfg, explicit, FieldMapping::Energy),
                Err(flife_core::CoreError::InvalidConfig(_))
            ));
        }

        // A v1 TOML file configured with a v2 mapping must NOT silently fall back.
        let bad_v1_toml = include_str!("../../../presets/reference-small-world.toml").replacen(
            "color_mapping = \"founder-lineage-v1\"",
            "color_mapping = \"cell-state-v1\"",
            1,
        );
        let bad_v1_cfg = ValidatedConfig::from_toml(&bad_v1_toml).expect("v1 config parses");
        let configured =
            super::resolve_opening_color_mapping(&bad_v1_cfg, None).expect("reads v1 mapping");
        assert_eq!(configured, ColorMapping::CellState);
        assert!(matches!(
            super::validate_v2_visual_style(&bad_v1_cfg, configured, FieldMapping::Energy),
            Err(flife_core::CoreError::InvalidConfig(_))
        ));
    }

    #[test]
    fn v2_inspected_records_emit_polarity_cadherin_and_v2_transactions() {
        // Baseline v1 omits all optional V2 organism and transaction keys.
        let v1_toml = include_str!("../../../presets/reference-small-world.toml").replacen(
            "initial_count = 4096",
            "initial_count = 16",
            1,
        );
        let v1_cfg = ValidatedConfig::from_toml(&v1_toml).expect("v1 preset");
        let mut v1_world = flife_engine::World::found(
            &v1_cfg,
            flife_engine::Arrangement::FreeList,
            flife_engine::NumericalProfile::reference_f32().expect("profile"),
        )
        .expect("v1 founds");
        let v1_id = v1_world.population().ids().next().expect("v1 founder");
        v1_world.watch(Some(v1_id));
        v1_world.step().expect("v1 step");
        let v1_snap = v1_world
            .organism_snapshot(v1_id)
            .expect("v1 inspect")
            .expect("v1 lives");
        let v1_record = serde_json::to_value(super::status_record(&Status::Inspected {
            organism: v1_id,
            seen: Tick::new(1),
            snapshot: Some(Box::new(v1_snap)),
        }))
        .expect("v1 serializes");
        let v1_obj = v1_record["snapshot"]
            .as_object()
            .expect("v1 snapshot object");
        for omitted in [
            "recurrent_state",
            "secretory_readiness",
            "effective_affinity",
            "last_neighbor_h0",
            "polarity",
            "polarity_strength",
            "wedge_curvature",
            "cadherin_tag",
            "cohesiveness",
        ] {
            assert!(
                !v1_obj.contains_key(omitted),
                "v1 inspection must omit {omitted}"
            );
        }
        let v1_decoded = v1_record["snapshot"]["decoded"]
            .as_object()
            .expect("v1 decoded object");
        for omitted in ["motor", "budding", "emt_gate", "wake_pump"] {
            assert!(
                !v1_decoded.contains_key(omitted),
                "v1 decoded must omit {omitted}"
            );
        }
        let v1_tx = v1_record["snapshot"]["transactions"]
            .as_object()
            .expect("v1 transactions object");
        assert!(!v1_tx.contains_key("byproduct_staged"));
        assert!(!v1_tx.contains_key("trophallaxis"));

        // Bundle A (`morphogenesis-tissue-v2.toml`) with `so2-budding`,
        // `emt-gate`, and neural `wake-offset` pump enabled emits all four
        // decoded V2 action families, `effective_affinity`, `last_neighbor_h0`,
        // polarity, cadherin, recurrent state, and non-zero V2 transactions.
        let v2_toml = include_str!("../../../presets/morphogenesis-tissue-v2.toml")
            .replacen("initial_count = 10954", "initial_count = 16", 1)
            .replacen("maximum_count = 262144", "maximum_count = 64", 1)
            .replacen(
                "pump_direction_mode = \"fixed-sign-v1\"",
                "pump_direction_mode = \"neural-output-v1\"",
                1,
            );
        let v2_cfg = super::load_toml(
            &v2_toml,
            &[
                flife_core::FeatureOverride::Enable("so2-budding".to_owned()),
                flife_core::FeatureOverride::Enable("emt-gate".to_owned()),
            ],
        )
        .expect("Bundle A config loads");
        let mut v2_world = flife_engine::World::found(
            &v2_cfg,
            flife_engine::Arrangement::FreeList,
            flife_engine::NumericalProfile::reference_f32().expect("profile"),
        )
        .expect("v2 founds");
        let v2_id = v2_world.population().ids().next().expect("v2 founder");
        v2_world.watch(Some(v2_id));
        for _ in 0..2 {
            v2_world.step().expect("v2 step");
        }
        let mut v2_snap = v2_world
            .organism_snapshot(v2_id)
            .expect("v2 inspect")
            .expect("v2 lives");
        assert!(v2_snap.transactions.len() >= 2);
        v2_snap.transactions[0].byproduct_staged = 0.045;
        v2_snap.transactions[1].byproduct_staged = 0.015;
        v2_snap.transactions[0].trophallaxis_delta = 0.025;
        v2_snap.transactions[1].trophallaxis_delta = -0.150;

        let expected_decoded = v2_snap.decoded.expect("v2 decoded");
        let expected_motor = expected_decoded.motor.expect("so2-motor decoded");
        let expected_budding = expected_decoded.budding.expect("so2-budding decoded");
        let expected_emt = expected_decoded.emt_gate.expect("emt-gate decoded");
        let expected_pump = expected_decoded.wake_pump.expect("wake-pump decoded");
        let expected_eff_affinity = v2_snap
            .effective_affinity
            .expect("Bundle A has effective_affinity");
        let expected_neighbor_h0 = v2_snap
            .last_neighbor_h0
            .expect("Bundle A has last_neighbor_h0");
        assert_eq!(v2_snap.secretory_readiness, None);
        let expected_polarity = v2_snap.organism.polarity;
        let expected_strength = v2_snap
            .traits
            .polarity_strength()
            .expect("all-v2 has polarity_strength");
        let expected_wedge = v2_snap
            .traits
            .wedge_curvature()
            .expect("all-v2 has wedge_curvature");
        let expected_cadherin = v2_snap.cadherin_tag().expect("all-v2 has cadherin_tag");
        let expected_cohesiveness = v2_snap.cohesiveness().expect("all-v2 has cohesiveness");
        assert!(
            !v2_snap.organism.held.recurrent_state().is_empty(),
            "all-v2 holds recurrent state"
        );

        let v2_record = serde_json::to_value(super::status_record(&Status::Inspected {
            organism: v2_id,
            seen: Tick::new(2),
            snapshot: Some(Box::new(v2_snap)),
        }))
        .expect("v2 serializes");
        let snap = &v2_record["snapshot"];
        assert!(snap.get("secretory_readiness").is_none());
        let eff: Vec<u64> = snap["effective_affinity"]
            .as_array()
            .expect("effective_affinity array")
            .iter()
            .filter_map(Value::as_f64)
            .map(f64::to_bits)
            .collect();
        assert_eq!(eff, expected_eff_affinity.map(f64::to_bits).to_vec());
        assert_eq!(
            snap["last_neighbor_h0"].as_f64().map(f64::to_bits),
            Some(expected_neighbor_h0.to_bits())
        );
        let dec = &snap["decoded"];
        assert_eq!(
            dec["motor"]["energy_gradient"].as_f64().map(f64::to_bits),
            Some(expected_motor.energy_gradient.to_bits())
        );
        assert_eq!(
            dec["motor"]["chemical_gradient"].as_f64().map(f64::to_bits),
            Some(expected_motor.chemical_gradient.to_bits())
        );
        assert_eq!(
            dec["motor"]["chiral_contour"].as_f64().map(f64::to_bits),
            Some(expected_motor.chiral_contour.to_bits())
        );
        assert_eq!(
            dec["motor"]["heading_propulsion"]
                .as_f64()
                .map(f64::to_bits),
            Some(expected_motor.heading_propulsion.to_bits())
        );
        assert_eq!(
            dec["budding"]["radial"].as_f64().map(f64::to_bits),
            Some(expected_budding.radial.to_bits())
        );
        assert_eq!(
            dec["budding"]["tangential"].as_f64().map(f64::to_bits),
            Some(expected_budding.tangential.to_bits())
        );
        assert_eq!(
            dec["emt_gate"].as_f64().map(f64::to_bits),
            Some(expected_emt.to_bits())
        );
        assert_eq!(
            dec["wake_pump"].as_f64().map(f64::to_bits),
            Some(expected_pump.to_bits())
        );
        let pol: Vec<u64> = snap["polarity"]
            .as_array()
            .expect("polarity array")
            .iter()
            .filter_map(Value::as_f64)
            .map(f64::to_bits)
            .collect();
        assert_eq!(pol, expected_polarity.map(f64::to_bits).to_vec());
        assert_eq!(
            snap["polarity_strength"].as_f64().map(f64::to_bits),
            Some(expected_strength.to_bits())
        );
        assert_eq!(
            snap["wedge_curvature"].as_f64().map(f64::to_bits),
            Some(expected_wedge.to_bits())
        );
        let cad: Vec<u64> = snap["cadherin_tag"]
            .as_array()
            .expect("cadherin_tag array")
            .iter()
            .filter_map(Value::as_f64)
            .map(f64::to_bits)
            .collect();
        assert_eq!(cad, expected_cadherin.map(f64::to_bits).to_vec());
        assert_eq!(
            snap["cohesiveness"].as_f64().map(f64::to_bits),
            Some(expected_cohesiveness.to_bits())
        );
        assert!(snap["recurrent_state"].is_array());
        assert_eq!(
            snap["transactions"]["byproduct_staged"]
                .as_f64()
                .map(f64::to_bits),
            Some((0.045_f64 + 0.015_f64).to_bits())
        );
        assert_eq!(
            snap["transactions"]["trophallaxis"]
                .as_f64()
                .map(f64::to_bits),
            Some((0.025_f64 - 0.150_f64).to_bits())
        );

        // Bundle B (`supercolony-v2.toml`) emits `secretory_readiness` and
        // `decoded.motor`, while omitting disabled Bundle A keys.
        let bundle_b_toml = include_str!("../../../presets/supercolony-v2.toml")
            .replacen("initial_count = 16384", "initial_count = 16", 1)
            .replacen("maximum_count = 262144", "maximum_count = 64", 1);
        let bundle_b_cfg = super::load_toml(&bundle_b_toml, &[]).expect("Bundle B loads");
        let mut bundle_b = flife_engine::World::found(
            &bundle_b_cfg,
            flife_engine::Arrangement::FreeList,
            flife_engine::NumericalProfile::reference_f32().expect("profile"),
        )
        .expect("Bundle B founds");
        let b_id = bundle_b
            .population()
            .ids()
            .next()
            .expect("Bundle B founder");
        bundle_b.step().expect("Bundle B step");
        let b_snap = bundle_b
            .organism_snapshot(b_id)
            .expect("Bundle B inspect")
            .expect("Bundle B lives");
        let expected_readiness = b_snap
            .secretory_readiness
            .expect("Bundle B has secretory_readiness");
        let b_record = serde_json::to_value(super::status_record(&Status::Inspected {
            organism: b_id,
            seen: Tick::new(1),
            snapshot: Some(Box::new(b_snap)),
        }))
        .expect("Bundle B serializes");
        let b_obj = b_record["snapshot"]
            .as_object()
            .expect("Bundle B snapshot object");
        assert_eq!(
            b_obj["secretory_readiness"].as_f64().map(f64::to_bits),
            Some(expected_readiness.to_bits())
        );
        assert!(b_obj["decoded"]["motor"].is_object());
        for omitted in [
            "effective_affinity",
            "last_neighbor_h0",
            "polarity",
            "cadherin_tag",
            "cohesiveness",
            "recurrent_state",
        ] {
            assert!(
                !b_obj.contains_key(omitted),
                "Bundle B inspection must omit {omitted}"
            );
        }
    }

    #[test]
    fn studio_cli_parses_save_dir_alias_and_no_barriers() {
        for flag in ["--save-dir", "--checkpoint-dir"] {
            let parsed = super::Cli::try_parse_from([
                "flife-studio",
                "presets/baffles-ecosystem-v7.toml",
                flag,
                "/tmp/flife_captures",
                "--no-barriers",
            ])
            .expect("flife-studio must parse --save-dir / --checkpoint-dir and --no-barriers");
            assert_eq!(
                parsed.save_dir.as_deref(),
                Some(std::path::Path::new("/tmp/flife_captures"))
            );
            assert!(parsed.no_barriers);
            for conflicting in [
                ["--run", "/tmp/flife_run"],
                ["--export", "/tmp/flife_out.mp4"],
                ["--resume", "/tmp/flife_ckpt.flv7"],
            ] {
                assert!(
                    super::Cli::try_parse_from([
                        "flife-studio",
                        "presets/baffles-ecosystem-v7.toml",
                        flag,
                        "/tmp/flife_captures",
                        conflicting[0],
                        conflicting[1],
                    ])
                    .is_err(),
                    "{flag} must conflict with {}",
                    conflicting[0]
                );
            }
        }
        for conflicting in [
            ["--run", "/tmp/flife_run"],
            ["--export", "/tmp/flife_out.mp4"],
            ["--resume", "/tmp/flife_ckpt.flv7"],
        ] {
            assert!(
                super::Cli::try_parse_from([
                    "flife-studio",
                    "presets/baffles-ecosystem-v7.toml",
                    "--ab",
                    "split=1",
                    conflicting[0],
                    conflicting[1],
                ])
                .is_err(),
                "--ab must conflict with {}",
                conflicting[0]
            );
        }
    }
}

#[cfg(test)]
mod source_record_tests {
    use super::*;
    use flife_core::ids::CommandId;
    use flife_engine::SourceSnapshot;

    #[test]
    fn source_records_keep_identity_units_and_exact_command_payloads() {
        let mut direction = [0.0; 32];
        direction[5] = -0.25;
        let edit = Status::Submitted {
            command: CommandId::new(7),
            stroke: Stroke::SourceEdit {
                source: 3,
                power: 40.0,
                direction,
            },
            seen: Tick::new(12),
            effective: Tick::new(13),
        };
        let edit = serde_json::to_value(status_record(&edit)).expect("record");
        assert_eq!(edit["brush"], "source");
        assert_eq!(edit["source"], 3);
        assert_eq!(edit["power"], 40.0);
        assert_eq!(edit["direction"], serde_json::json!(direction.to_vec()));
        assert!(edit.get("displacement").is_none());
        assert_eq!(edit["effective_tick"], 13);
        let shift = Status::Submitted {
            command: CommandId::new(8),
            stroke: Stroke::SourceShift {
                source: 3,
                displacement: [1.25, -2.5],
            },
            seen: Tick::new(12),
            effective: Tick::new(13),
        };
        let shift = serde_json::to_value(status_record(&shift)).expect("record");
        assert_eq!(shift["displacement"], serde_json::json!([1.25, -2.5]));
        assert!(shift.get("power").is_none());
        let inspected = Status::SourceInspected {
            source: 3,
            seen: Tick::new(11),
            snapshot: Some(Box::new(SourceSnapshot {
                source: 3,
                tick: Tick::new(12),
                center: [4.0, 8.0],
                power: 80.0,
                direction,
                sigma: 2.0,
            })),
        };
        let inspected = serde_json::to_value(status_record(&inspected)).expect("record");
        assert_eq!(inspected["record"], "source-inspected");
        assert_eq!(inspected["seen_tick"], 11);
        assert_eq!(inspected["tick"], 12);
        assert_eq!(inspected["power"], 80.0);
        assert_eq!(inspected["center"], serde_json::json!([4.0, 8.0]));
    }
}
