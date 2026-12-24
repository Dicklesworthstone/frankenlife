//! FrankenLife's headless command line (FL-015; plan §14.6, §15.1, §15.2).
//!
//! - [`validate`]: a validated configuration's canonical summary.
//! - [`mod@run`]: a headless run through the FL-014 session owner on
//!   Asupersync's native runtime, emitting versioned NDJSON [`Record`]s.
//! - [`persist`]: run directories (FL-037). A run with one keeps its
//!   configuration, its FL-036 command journal and its FL-035 checkpoints
//!   there, and [`resume`] continues it from the newest checkpoint that
//!   restores, reaching exactly the uninterrupted run's state.
//! - [`mod@branch`]: branches (FL-039). [`branch()`] starts a new run
//!   directory from a checkpoint of another, as a new session that
//!   inherits its commands and shares its stored chunks; each branch then
//!   resumes on its own.
//! - [`mod@compare`]: paired observations of related runs (FL-039).
//!   [`compare()`] reconstructs both histories at aligned committed ticks
//!   and reports exact count and energy differences without changing the
//!   saved runs.
//! - [`checkpointing`]: how a run directory's checkpoints are taken
//!   (FL-038): `pause-and-stream`, streamed into the chunk store a page at
//!   a time while the run waits, or `bounded-background`, drained by a
//!   writer through a queue bounded by `checkpoint_retained_bytes` while
//!   the run steps on; and [`checkpointing::admit`], their memory
//!   admission.
//! - [`metrics`]: incremental metrics and lineage summaries (FL-040). A
//!   run with `metrics_every` folds every report into a [`Tracker`] and
//!   emits a [`Metrics`] record every so many ticks: complete window,
//!   population and lineage statistics, and statistics sampled from the
//!   render epoch at the record's tick.
//! - [`mod@experiment`]: seed ensembles, sweeps and ablations (FL-041).
//!   [`experiment()`] runs an [`Experiment`]'s conditions over discovery
//!   and held-out seeds into an experiment directory, catalogs every run
//!   with its manifest whatever its ending, continues after a kill, and
//!   writes a [`Report`] of paired comparisons with the control that
//!   depends only on the catalog.
//! - [`mod@trajectories`]: paired time-series observations from an experiment.
//!   [`trajectories()`] verifies recorded artifacts, then streams aligned
//!   committed-tick comparisons with explicit missing and undefined seeds;
//!   no simulation runs and no source artifact changes.
//! - [`mod@discovery`]: saved discoveries (FL-042). [`discover()`] saves a
//!   run checkpoint's discovery (selection, thumbnail, presentation,
//!   description) into a bundle directory with a full-world export and,
//!   for a region, a [`mod@package`] (one disk, its declared boundary and
//!   its endowment), and pins the checkpoint in the run's store against
//!   retention.
//! - [`mod@transplant`]: a package grafted into a host world as it is
//!   founded (FL-042). [`transplant()`] makes the grafted world a new run
//!   directory's founding checkpoint, which resumes as its own session.
//! - [`mod@inspect`]: a run directory's committed state at one checkpoint,
//!   organism by organism and optionally cell by cell (plan §14.6).
//! - [`observe`]: what a run did. A [`Tally`] of the published reports, and
//!   a [`Survey`] of a committed world's raw state: generations, lineages,
//!   distinct genomes and position-by-position heredity between live
//!   relatives.
//! - [`mod@capabilities`]: what this machine and build can run (plan
//!   §14.6, §20.5). [`capabilities()`] runs every controller route on a
//!   world and compares it with the reference, and reports the host and
//!   video encoding, with explicit refusals.
//! - [`v2_diagnostics`]: read-only `field-ecology-v2` periodic tissue geometry
//!   and `so2-motor` neural-agency diagnostics (`V2-10` / `V2-17`) over live
//!   worlds, organism snapshots, and restored inspections.
//! - [`mod@render`]: pre-rendered PNG frames and video through the
//!   Studio's FrankenManim view. [`render()`] founds a configuration;
//!   [`render_run`] continues a run directory (a run, branch or transplant)
//!   from the state `flife resume` would, while [`render_run_at`] seeks an
//!   exact earlier tick through [`recover_at`]. Both retain command and
//!   cancellation timing and write nothing to the source run (plan §13.8's
//!   checkpoint replay export).
//!
//! The `flife` binary wraps these as `flife validate <config>`,
//! `flife capabilities [--config C]`,
//! `flife run <config> --ticks N --every K [--run-dir DIR]`,
//! `flife render (<config> | --run-dir DIR [--at T]) --ticks N --out FRAMES [--video V]`,
//! `flife resume DIR --until T`, `flife step DIR [--ticks N]`,
//! `flife branch PARENT DIR [--at T] [--name N] [--inject …] [--remove …]`,
//! `flife compare CONTROL TREATMENT --at T [--until U] [--every K]`,
//! `flife inspect DIR [--at T] [--field] [--ancestry ORGANISM]`,
//! `flife commands DIR [--id ID] [--pending]`,
//! `flife discover DIR BUNDLE [--at T] [--region X,Y,R | --lineage L]`,
//! `flife transplant PACKAGE DIR --config HOST --at X,Y [--name N]`,
//! `flife experiment SPEC --out DIR`, `flife analyze DIR DIR…`, and
//! `flife trajectories DIR`. The
//! repository's presets live in `presets/`.

#![forbid(unsafe_code)]

pub mod analyze;
pub mod branch;
pub mod camera;
pub mod capabilities;
pub mod checkpointing;
pub mod commands;
pub mod compare;
pub mod discovery;
pub mod experiment;
pub mod features;
pub mod inspect;
pub mod memory;
pub mod metrics;
pub mod observe;
pub mod package;
pub mod persist;
pub mod render;
pub mod run;
pub mod trajectories;
pub mod transplant;
pub mod v2_diagnostics;
pub mod v3_cli;
pub mod v4_cli;
pub mod v5_cli;
pub mod v6_cli;
pub mod v7_cli;
pub mod v8_cli;
pub mod validate;

pub use analyze::{
    ANALYSIS_SCHEMA, Analysis, AnalyzedExperiment, DesignedCondition, Part, Pooled, analyze,
};
pub use branch::{
    BRANCH_NAME_MAX_BYTES, BranchOptions, BranchParent, ForkRecord, FoundingChunks, Inherited,
    branch, branch_session, branch_with_config,
};
pub use camera::{CameraKey, CameraPath, CameraView};
pub use capabilities::{
    Admitted, Auto, Build, CAPABILITIES_SCHEMA, Capabilities, CapabilitiesOptions, PRESET_DIGEST,
    PROBE_TICKS, ProbedWorld, Refusal, Route, RouteStatus, Video, capabilities,
};
pub use checkpointing::{
    BOUNDED_BACKGROUND, CHECKPOINT_FIXED_BYTES, CheckpointAdmission, CheckpointMode,
    PAUSE_AND_STREAM, admit,
};
pub use commands::{
    COMMANDS_SCHEMA, CommandIntervention, CommandListing, CommandState, CommandTarget,
    CommandsOptions, ListedCommand, commands,
};
pub use compare::{
    COMPARISON_SCHEMA, CompareOptions, Comparison, ComparisonCounts, ComparisonEnergy,
    ComparisonSample, ComparisonSource, ComparisonState, MAX_COMPARISON_SAMPLES, RegionComparison,
    RegionObservation, RegionSample, compare, compare_with_region,
};
pub use discovery::{
    Camera, DESCRIPTION_MAX_BYTES, DISCOVERY_FILE, DISCOVERY_SCHEMA, DiscoverOptions, Discovery,
    Disk, Exports, FullWorld, LocalPackage, Presentation, REGION_FILL, Selected, Selection, Source,
    THUMBNAIL_FILE, THUMBNAIL_MAX_PIXELS, Thumbnail, WORLD_DIR, discover, discovery_id,
};
pub use experiment::{
    ABLATIONS, Ablation, CancelToken, Condition, EXPERIMENT_CATALOG_FILE, EXPERIMENT_SCHEMA,
    EXTRA_MEASURES, EnsembleOptions, EnsembleOutcome, EnsembleStage, Experiment, ExperimentOptions,
    ExperimentRecord, ImportSummary, JOB_IDENTITY_SCHEMA, LastRecord, MANIFEST_SCHEMA, MEASURES,
    Measure, Measures, REPORT_FILE, REPORT_SCHEMA, Report, RunResult, ShardSpec, Spec,
    TransplantSpec, V2Measures, experiment, import_shards, run_ensemble,
};
pub use features::{FEATURES_SCHEMA, FeatureInfo, FeatureListing, list_features};
pub use flife_backend_metal::{BackendBudget, ControllerChoice};
pub use flife_manim::{ColorMapping, FieldComponent, FieldMapping, Look, Particles, Style};
pub use inspect::{
    CELLULAR_INSPECT_SCHEMA, CellularCheckpointInspection, CellularInspectedOrganism,
    CellularInspectedWeights, INSPECT_SCHEMA, InspectOptions, Inspected, InspectedAncestor,
    InspectedAncestry, InspectedCheckpoint, InspectedDiagnostics, InspectedExtent, InspectedField,
    InspectedLayer, InspectedOrganism, InspectedWeights, Inspection, MAX_ANCESTRY_QUERIES, inspect,
    inspect_cellular_checkpoint,
};
pub use memory::{MemoryAdmission, RESERVE_BYTES};
pub use metrics::{Declaration, METRICS_SCHEMA, Metrics, Tracked, Tracker};
pub use observe::{Heredity, Survey, Tally};
pub use package::{
    Boundary, Crop, Endowment, HOST_EXTERIOR, PACKAGE_DIR, PACKAGE_FILE, PACKAGE_SCHEMA,
    PACKAGE_WORLD_FILE, Package, PackageSource, PackageWorld, read_package, write_package,
};
pub use persist::{
    CATALOG_FILE, CONFIG_FILE, Checkpoints, CloneIntroduction, HistoricalRun, Injection,
    Introduction, MANIFEST_FILE, Material, Persistence, Recovered, RegionFieldRemoval,
    RegionInjection, RegionMaterial, RegionTrail, Removal, ResumeCommands, ResumeOptions,
    STORE_DIR, ScheduledCommand, SourceEdit, SourceShift, StoreDurability, create, open_session,
    recover, recover_at, restore_checkpoint, restore_checkpoint_verified, resume, resume_with,
    resume_with_interrupt, vacant, write_studio_manifest,
};
pub use render::{
    ENCODERS, ENCODING_BYTES_FIXED, ENCODING_BYTES_PER_PIXEL, PNG_TO_H264, RENDER_SCHEMA,
    RenderOptions, RenderProjection, RenderRecord, RenderedRun, StreamingMp4, Y4M_TO_H264,
    encode_y4m, encoding_bytes, render, render_run, render_run_at, resolve_color_mapping,
    validate_v2_visual_style, video_encoder,
};
pub use run::{
    AUTO_WORKER_CEILING, CheckpointAt, Finished, JournalMarks, Persisted, RUN_SCHEMA, RUN_SESSION,
    Record, RunOptions, SkippedCheckpoint, Stop, Until, WallInterval, auto_workers, configure,
    configure_with_observers, found, found_on, run, run_for_wall_seconds, run_saved_interruptibly,
    run_with, start,
};
pub use trajectories::{Record as TrajectoryRecord, SCHEMA as TRAJECTORY_SCHEMA, trajectories};
pub use transplant::{
    FoundingTransplant, FoundingTransplantRecord, GraftContents, GraftRecord, HeldEnergy,
    TRANSPLANT_FILE, TransplantHost, TransplantOptions, TransplantPackage, transplant,
    transplant_session, transplant_session_with_contents,
};
pub use v2_diagnostics::{
    COORDINATION_RADIUS_MULTIPLIER, GeometryDiagnostics, MotorAgencyDiagnostics, MotorSample,
    PSI6_MIN_DENOMINATOR, SO2_MOTOR_ACTION_OFFSET, V2Diagnostics,
};
pub use validate::{VALIDATE_SCHEMA, Validation};

/// The schema of an error record.
pub const ERROR_SCHEMA: &str = "frankenlife.error.v1";

/// Write `bytes` atomically to `path` via `<name>.tmp.<pid>` + `sync_all` + `rename`,
/// creating missing parent directories first (`INV-10` crash-safe checkpoint publication).
pub(crate) fn write_bytes_atomic(
    path: &std::path::Path,
    operation: &'static str,
    bytes: &[u8],
) -> Result<(), flife_core::CoreError> {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};

    static ATOMIC_SEQ: AtomicU64 = AtomicU64::new(0);
    let Some(base_name) = path.file_name() else {
        return Err(flife_core::CoreError::StorageFailed {
            operation,
            path: path.display().to_string(),
            reason: "output path has no file name".to_owned(),
        });
    };

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| flife_core::CoreError::StorageFailed {
            operation,
            path: parent.display().to_string(),
            reason: e.to_string(),
        })?;
    }
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut tmp_name = base_name.to_os_string();
    tmp_name.push(format!(".tmp.{}.{seq}", std::process::id()));
    let staging = path.with_file_name(tmp_name);
    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&staging)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&staging);
        return Err(flife_core::CoreError::StorageFailed {
            operation,
            path: staging.display().to_string(),
            reason: err.to_string(),
        });
    }
    std::fs::rename(&staging, path).map_err(|e| {
        let _ = std::fs::remove_file(&staging);
        flife_core::CoreError::StorageFailed {
            operation,
            path: path.display().to_string(),
            reason: e.to_string(),
        }
    })
}

/// Sort key extracting any trailing ASCII digit sequence from a filename stem
/// (handling `ckpt_t0000200.fl5`, `studio_v5_tick_00000042.flv5`, `ckpt_900.flv6`,
/// `ckpt_1000.flv6`, `epoch_000010.v3epoch`, etc.), falling back to filename order.
pub(crate) fn trailing_tick_sort_key(p: &std::path::Path) -> (Option<u64>, &std::ffi::OsStr) {
    let num = p.file_stem().and_then(|s| s.to_str()).and_then(|stem| {
        let start = stem
            .bytes()
            .rposition(|b| !b.is_ascii_digit())
            .map_or(0, |i| i + 1);
        let digits = &stem[start..];
        if digits.is_empty() {
            None
        } else {
            digits.parse::<u64>().ok()
        }
    });
    (num, p.as_os_str())
}

/// Shared ffmpeg video filter converting sRGB frames (`PNG` or `rawvideo rgba`) into
/// BT.709 limited-range `yuv420p` with left chroma siting and explicit BT.709 / sRGB VUI tags,
/// matching [`PNG_TO_H264`] so QuickTime/Safari/Chrome never misread cellular MP4s as BT.601.
pub(crate) const SRGB_TO_BT709_VF: &str = "scale=out_color_matrix=bt709:out_range=tv:\
    out_chroma_loc=left,format=yuv420p,\
    setparams=range=tv:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709";

/// Verify `yuv420p` H.264 video parameters and `ffmpeg`/`libx264` availability before
/// rendering frames or creating output directories (FL-051 capability honesty).
pub(crate) fn preflight_video_encode(
    fps: u32,
    width: u32,
    height: u32,
) -> Result<(), flife_core::CoreError> {
    if fps == 0 {
        return Err(flife_core::CoreError::InvalidConfig(vec![
            flife_core::ConfigIssue {
                path: "fps".into(),
                problem: "video fps must be >= 1".into(),
            },
        ]));
    }
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(flife_core::CoreError::InvalidConfig(vec![
            flife_core::ConfigIssue {
                path: "size".into(),
                problem: format!(
                    "yuv420p video encoding requires positive even dimensions, got {width}x{height}"
                ),
            },
        ]));
    }
    let _ = video_encoder()?;
    Ok(())
}

#[cfg(test)]
mod cellular_helper_tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn trailing_tick_sort_key_orders_prefixed_and_unpadded_cellular_filenames() {
        let mut paths = [
            PathBuf::from("ckpt_t1000.fl5"),
            PathBuf::from("ckpt_t900.fl5"),
            PathBuf::from("studio_v5_tick_00000042.flv5"),
            PathBuf::from("ckpt_99.flv6"),
            PathBuf::from("ckpt_100.flv6"),
        ];
        paths.sort_by(|a, b| trailing_tick_sort_key(a).cmp(&trailing_tick_sort_key(b)));
        let names: Vec<&str> = paths.iter().map(|p| p.to_str().expect("utf8")).collect();
        assert_eq!(
            names,
            vec![
                "studio_v5_tick_00000042.flv5",
                "ckpt_99.flv6",
                "ckpt_100.flv6",
                "ckpt_t900.fl5",
                "ckpt_t1000.fl5",
            ]
        );
    }

    #[test]
    fn preflight_video_encode_rejects_zero_fps_and_odd_dimensions() {
        assert!(matches!(
            preflight_video_encode(0, 128, 128),
            Err(flife_core::CoreError::InvalidConfig(_))
        ));
        assert!(matches!(
            preflight_video_encode(30, 127, 128),
            Err(flife_core::CoreError::InvalidConfig(_))
        ));
        assert!(matches!(
            preflight_video_encode(30, 128, 0),
            Err(flife_core::CoreError::InvalidConfig(_))
        ));
    }

    #[test]
    fn srgb_to_bt709_vf_matches_canonical_png_to_h264_filter() {
        assert_eq!(SRGB_TO_BT709_VF, PNG_TO_H264[1]);
    }
}
