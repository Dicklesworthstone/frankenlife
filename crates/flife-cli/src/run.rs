//! A headless run through the session owner (plan §12.1, §14.6; FL-015).
//!
//! [`run`] founds the configured world, opens an FL-014 session, and drives
//! it from a client task on Asupersync's native current-thread runtime. The
//! client steps the session one tick at a time over the control lane, so
//! every published tick's report reaches it, folds each report into a
//! [`Tally`], and emits a progress [`Record`] every `every` ticks. Then it
//! closes the session, and the committed world the owner returns is
//! [`Survey`]ed directly.
//!
//! The scientific content of the records (everything except
//! `wall_seconds`) depends only on the configuration and the tick count.
//!
//! [`run_with`] adds scheduled commands and, with a run directory
//! ([`crate::persist`], FL-037), checkpoints and the command journal.
//!
//! With `metrics_every`, a [`Tracker`] folds every report too and a
//! [`Record::Metrics`] follows at every multiple of it and at the end when
//! ticks remain ([`crate::metrics`], FL-040).

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use asupersync::Cx;
use asupersync::runtime::RuntimeBuilder;
use flife_backend_metal::{BackendBudget, ControllerChoice};
use flife_core::ids::{CommandId, LineageId, SessionId};
use flife_core::memory::bytes_for;
use flife_core::resident::ResidentMemory;
use flife_core::{CoreError, ValidatedConfig};
use flife_engine::{Arrangement, CPU_REFERENCE, ControllerReport, NumericalProfile, World};
use flife_runtime::{
    Admission, CancelReason, Cancellation, Command, CommandBook, Durability, Outcome,
    SessionClosed, SessionConfig, SessionHandle, SessionOwner, StepOutcome, VOLATILE_IN_MEMORY,
    WRITE_AHEAD_BEFORE_APPLY, open_with,
};
use serde::Serialize;

use crate::branch::{BranchParent, ForkRecord, FoundingChunks, Inherited};
use crate::checkpointing::CheckpointAdmission;
use crate::commands::{CommandState, durability_name};
use crate::compare::RegionObservation;
use crate::discovery::Disk;
use crate::memory::MemoryAdmission;
use crate::metrics::{Declaration, Metrics, Tracker};
use crate::observe::{Survey, Tally};
use crate::persist::{
    Checkpoints, Persistence, ResumeCommands, RunManifestTarget, ScheduledCommand,
};

/// The schema of every record a run emits.
pub const RUN_SCHEMA: &str = "frankenlife.run.v1";

/// One worker per available core, at most 16: the `auto` worker count.
#[must_use]
pub fn auto_workers() -> NonZeroUsize {
    std::thread::available_parallelism()
        .map_or(NonZeroUsize::MIN, |cores| cores.min(AUTO_WORKER_CEILING))
}

/// The most workers `auto` picks.
pub const AUTO_WORKER_CEILING: NonZeroUsize = match NonZeroUsize::new(16) {
    Some(ceiling) => ceiling,
    None => NonZeroUsize::MIN,
};

/// The session a headless run opens.
pub const RUN_SESSION: SessionId = SessionId::new(1);

/// What to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunOptions {
    /// Ticks to publish.
    pub ticks: u64,
    /// Emit a progress record every this many published ticks; zero for
    /// none.
    pub every: u64,
    /// Threads for the organism phases, replacing `[execution] cpu_workers`.
    /// No result depends on it.
    pub cpu_workers: Option<NonZeroUsize>,
    /// Where due controllers are evaluated. No result depends on it.
    pub controllers: ControllerChoice,
    /// Emit a metrics record at every multiple of this committed tick and
    /// at the end; zero for none.
    pub metrics_every: u64,
    /// Keep bounded descendant counts and ancestry paths from founding.
    /// The index is observational, admitted against the memory budget and
    /// carried by checkpoints without changing the scientific digest.
    pub trace_ancestry: bool,
}

/// What the controller backend did over a run (FL-030). Not scientific
/// state: it says where the arithmetic ran, so a record shows whether the
/// GPU did the work.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ControllerSummary {
    /// The backend, or `cpu-reference`.
    pub backend: String,
    /// Evaluations the backend returned.
    pub batched: u64,
    /// Evaluations it deferred to the reference.
    pub deferred: u64,
    /// Ticks the reference redid whole after an error on the batched path.
    pub reference_ticks: u64,
    /// Why the backend stopped serving, if it failed.
    pub failure: Option<String>,
    /// The most bytes it held after a batch, host and device (FL-043):
    /// within the start record's `memory.backend`.
    pub resident_peak_bytes: u64,
    /// The device's time on its commands, summed over the run, in
    /// nanoseconds (FL-029): zero for the CPU reference and for a backend
    /// that runs on the host.
    pub device_nanoseconds: u64,
}

impl ControllerSummary {
    /// `world`'s controller report.
    #[must_use]
    pub fn of(world: &World) -> Self {
        let ControllerReport {
            backend,
            batched,
            deferred,
            reference_ticks,
            failure,
            resident_peak_bytes,
            device_nanoseconds,
        } = world.controller_report().clone();
        Self {
            backend: backend.unwrap_or_else(|| CPU_REFERENCE.to_owned()),
            batched,
            deferred,
            reference_ticks,
            failure,
            resident_peak_bytes,
            device_nanoseconds,
        }
    }
}

/// Give `world` the backend `choice` selects on this host, holding at most
/// `bytes` (FL-043) for batches of the population's capacity.
///
/// # Errors
/// [`ControllerChoice::backend`]'s.
pub fn install(world: &mut World, choice: ControllerChoice, bytes: u64) -> Result<(), CoreError> {
    let budget = BackendBudget {
        bytes,
        organisms: world.population().capacity() as u64,
    };
    world.set_controller_backend(choice.backend(
        world.cpu_workers(),
        world.population().len(),
        budget,
    )?);
    Ok(())
}

/// Why the run stopped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case", tag = "end")]
pub enum Stop {
    /// It published every requested tick.
    Reached,
    /// A requested wall-time interval finished at a committed boundary.
    WallElapsed {
        /// Committed tick at the start of the interval.
        from_tick: u64,
        /// Requested active wall seconds, including in-run checkpoints.
        requested_seconds: u64,
        /// Actual time from opening the stepping loop to its final boundary.
        elapsed_millis: u64,
    },
    /// An operator requested a graceful pause. The committed world and its
    /// pending commands were saved for continuation.
    Interrupted,
    /// A capacity shortfall paused it at an unchanged boundary.
    CapacityPaused {
        /// What could not be covered.
        detail: String,
    },
    /// A tick failed; `stopped` when a numerical fault stopped the run.
    Failed {
        /// The error's class.
        kind: &'static str,
        /// The error.
        detail: String,
        /// Whether the run stopped under `stop-and-preserve`.
        stopped: bool,
    },
}

/// Observations across a requested wall-time run, including a shortened interval.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WallInterval {
    /// The run's starting committed boundary after any replay.
    pub from_tick: u64,
    /// Requested active wall seconds.
    pub requested_seconds: u64,
    /// Measured stepping time including periodic checkpoints and observers.
    pub elapsed_millis: u64,
    /// Sampled process RSS, with unavailable readings and sampling gaps identified.
    pub process_resident: serde_json::Value,
}

/// One line of a run's NDJSON output.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case", tag = "record")]
pub enum Record {
    /// What is about to run.
    Start {
        /// [`RUN_SCHEMA`].
        schema: &'static str,
        /// The configuration's name.
        name: String,
        /// Its canonical hash.
        config_hash: String,
        /// Its world seed.
        seed: u64,
        /// Founders.
        founders: u64,
        /// The field grid, `[x, y]` cells.
        grid: [u64; 2],
        /// Δt as `[numerator, denominator]` simulation-seconds.
        timestep: [u64; 2],
        /// Absolute tick ceiling. For a wall-only run this is the last representable tick.
        ticks: u64,
        /// Active wall-time goal, measured from the first stepping boundary.
        #[serde(skip_serializing_if = "Option::is_none")]
        wall_seconds_limit: Option<NonZeroU64>,
        /// Threads the organism phases use.
        cpu_workers: usize,
        /// Where due controllers are evaluated: a backend and device, or
        /// `cpu-reference`.
        controllers: String,
        /// The metrics records to follow and how they are computed.
        #[serde(skip_serializing_if = "Option::is_none")]
        metrics: Option<Declaration>,
        /// For a run directory, how its checkpoints are taken and their
        /// memory admission (FL-038).
        #[serde(skip_serializing_if = "Option::is_none")]
        checkpoints: Option<CheckpointAdmission>,
        /// The peak-memory preflight (FL-043): §19.4's terms, and the
        /// controller backend's budget.
        #[serde(skip_serializing_if = "Option::is_none")]
        memory: Option<MemoryAdmission>,
        /// Verified colony input, actual transferred matter, and startup
        /// admission before the runtime controller backend was installed.
        #[serde(skip_serializing_if = "Option::is_none")]
        transplant: Option<Box<crate::transplant::FoundingTransplantRecord>>,
    },
    /// The run so far.
    Progress {
        /// [`RUN_SCHEMA`].
        schema: &'static str,
        /// The committed tick.
        tick: u64,
        /// Live organisms.
        live: usize,
        /// The run's tally so far.
        tally: Box<Tally>,
        /// Wall-clock seconds since the run started. Not scientific state.
        wall_seconds: f64,
    },
    /// Incremental metrics and lineage summaries (FL-040).
    Metrics(Box<Metrics>),
    /// How the run ended, and the committed world's raw state.
    End {
        /// [`RUN_SCHEMA`].
        schema: &'static str,
        /// Why it stopped.
        stop: Stop,
        /// The committed tick.
        tick: u64,
        /// The committed world's digest.
        digest: String,
        /// The whole run's tally.
        tally: Box<Tally>,
        /// The committed world, surveyed directly.
        survey: Box<Survey>,
        /// What the controller backend did. Not scientific state.
        controllers: ControllerSummary,
        /// Wall-clock seconds the run took. Not scientific state.
        wall_seconds: f64,
        /// Observed wall interval for time-limited runs, including early stops.
        #[serde(skip_serializing_if = "Option::is_none")]
        wall_interval: Option<Box<WallInterval>>,
        /// For a run directory: what is durable, reported apart from the
        /// committed tick (§8.3).
        #[serde(skip_serializing_if = "Option::is_none")]
        persisted: Option<Persisted>,
    },
    /// A checkpoint published to the run directory's chunk store and
    /// indexed in its catalog (FL-037).
    Checkpoint {
        /// [`RUN_SCHEMA`].
        schema: &'static str,
        /// The committed tick it holds.
        tick: u64,
        /// The committed epoch it holds.
        epoch: u64,
        /// Its chunk-store sequence number.
        sequence: u64,
        /// The container's SHA-256.
        sha256: String,
        /// The container's size.
        bytes: u64,
        /// Chunks written, and chunks already stored and shared.
        chunks: [usize; 2],
        /// Older checkpoints removed under `retain_recent_checkpoints`.
        retired: Vec<u64>,
        /// The mode it was taken in (FL-038).
        mode: &'static str,
        /// The most page bytes it retained while the run stepped: zero for
        /// `pause-and-stream`, at most `checkpoint_retained_bytes` for
        /// `bounded-background`.
        retained_peak: u64,
        /// Wall-clock seconds the run took no step for it. Not scientific
        /// state.
        paused_seconds: f64,
    },
    /// A branch made from a parent run's checkpoint (FL-039).
    Branch {
        /// [`RUN_SCHEMA`].
        schema: &'static str,
        /// The branch's name.
        name: String,
        /// Its session.
        session: u64,
        /// The child's canonical configuration hash.
        config_hash: String,
        /// Parameter keys changed from the parent's configuration.
        #[serde(skip_serializing_if = "Vec::is_empty")]
        parameter_changes: Vec<String>,
        /// The checkpoint it starts from.
        parent: BranchParent,
        /// Every fork it descends through, root first; the last is its own.
        lineage: Vec<ForkRecord>,
        /// The commands and outcomes it inherited.
        inherited: Inherited,
        /// Its own commands' identities.
        commands: Vec<u64>,
        /// Its founding checkpoint.
        checkpoint: CheckpointAt,
        /// The founding checkpoint container's SHA-256.
        sha256: String,
        /// The container's size.
        bytes: u64,
        /// The founding checkpoint's chunks written and linked from the
        /// parent's store.
        chunks: FoundingChunks,
        /// The committed world's digest, the parent's at the checkpoint.
        digest: String,
    },
    /// A local package grafted into a founded host, made a run directory
    /// (FL-042).
    Transplant {
        /// [`RUN_SCHEMA`].
        schema: &'static str,
        /// The transplant's name.
        name: String,
        /// Its session.
        session: u64,
        /// The package grafted.
        package: crate::transplant::TransplantPackage,
        /// The host grafted into.
        host: crate::transplant::TransplantHost,
        /// What the graft did.
        graft: crate::transplant::GraftRecord,
        /// The founding checkpoint.
        checkpoint: CheckpointAt,
        /// The founding checkpoint container's SHA-256.
        sha256: String,
        /// The container's size.
        bytes: u64,
        /// The grafted world's digest.
        digest: String,
        /// The peak-memory admission (FL-043): the host's terms, the
        /// founding checkpoint's and the package's.
        memory: Box<MemoryAdmission>,
    },
    /// Where a resumed run starts (FL-037).
    Resume {
        /// [`RUN_SCHEMA`].
        schema: &'static str,
        /// The checkpoint it recovered, or none for the founding world.
        checkpoint: Option<CheckpointAt>,
        /// Newer checkpoints passed over, newest first.
        skipped: Vec<SkippedCheckpoint>,
        /// The committed tick after replaying the command journal past the
        /// checkpoint.
        tick: u64,
        /// The committed world's digest there.
        digest: String,
        /// The journal's durable watermarks, for a write-ahead run.
        journal: Option<JournalMarks>,
    },
    /// A resumed intervention accepted by the owner, after its journal
    /// receipt for a write-ahead run. Reuse its identity when retrying.
    CommandAccepted {
        /// [`RUN_SCHEMA`].
        schema: &'static str,
        /// The session the command belongs to.
        session: u64,
        /// The command's stable identity.
        id: u64,
        /// Its position in admission order, from zero.
        order: u64,
        /// The committed boundary where it applies.
        effective_tick: u64,
        /// Whether this repeats an earlier acceptance unchanged.
        retry: bool,
        /// How the acceptance is held.
        durability: &'static str,
        /// Its present status; a retry can already have a terminal outcome.
        status: CommandState,
    },
    /// A requested cancellation acknowledged by the owner, after its durable
    /// receipt for a write-ahead session.
    CommandCancelled {
        /// [`RUN_SCHEMA`].
        schema: &'static str,
        /// The current session in which cancellation was requested.
        session: u64,
        /// The cancelled command's stable identity.
        id: u64,
        /// The committed boundary at which the original cancellation won.
        boundary: u64,
        /// The original cancellation's position in the outcome stream.
        cursor: u64,
        /// Whether this repeats an earlier requested cancellation.
        retry: bool,
        /// Whether this request invalidated a sealed candidate.
        sealed: bool,
        /// How the cancellation is held.
        durability: &'static str,
    },
}

/// A checkpoint by its sequence number and tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CheckpointAt {
    /// Its chunk-store sequence number.
    pub sequence: u64,
    /// The committed tick it holds.
    pub tick: u64,
}

/// A checkpoint recovery passed over, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SkippedCheckpoint {
    /// Its sequence number.
    pub sequence: u64,
    /// The error's class.
    pub kind: &'static str,
    /// The error.
    pub reason: String,
}

/// The command journal's durable watermarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct JournalMarks {
    /// Acceptances durable, by admission order.
    pub admitted: u64,
    /// Terminal outcomes durable, by cursor.
    pub outcomes: u64,
}

/// What a run directory holds durably when a run ends.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Persisted {
    /// The run directory.
    pub run_dir: String,
    /// The command durability: `volatile-in-memory` or
    /// `write-ahead-before-apply`.
    pub durability: &'static str,
    /// The newest checkpoint published, the tick a crash now recovers from
    /// before replaying the journal.
    pub checkpoint: Option<CheckpointAt>,
    /// The journal's durable watermarks, for a write-ahead run.
    pub journal: Option<JournalMarks>,
}

/// What a run returns besides its records.
#[derive(Debug)]
pub struct Finished {
    /// Why it stopped.
    pub stop: Stop,
    /// The whole run's tally.
    pub tally: Tally,
    /// The committed world, surveyed.
    pub survey: Survey,
    /// What the session owner returned: the committed world and its book.
    pub closed: SessionClosed,
}

/// Found `config`'s world in the free-list arrangement with the reference
/// F32 profile.
///
/// # Errors
/// [`World::found`]'s errors.
pub fn found(config: &ValidatedConfig) -> Result<World, CoreError> {
    World::found(
        config,
        Arrangement::FreeList,
        NumericalProfile::reference_f32()?,
    )
}

/// [`found`], with the founders made on `cpu_workers` threads and the world
/// then using them, if set ([`World::found_on`]): the same world.
///
/// # Errors
/// [`World::found_on`]'s errors.
pub fn found_on(
    config: &ValidatedConfig,
    cpu_workers: Option<NonZeroUsize>,
) -> Result<World, CoreError> {
    match cpu_workers {
        Some(workers) => World::found_on(
            config,
            Arrangement::FreeList,
            NumericalProfile::reference_f32()?,
            workers,
        ),
        None => found(config),
    }
}

/// The [`Record::Start`] for running `config` for `ticks`, declaring a
/// metrics record every `metrics_every` ticks unless it is zero.
#[must_use]
pub fn start(
    config: &ValidatedConfig,
    ticks: u64,
    cpu_workers: usize,
    controllers: String,
    metrics_every: u64,
) -> Record {
    let model = config.config();
    let timestep = config.report().timestep;
    Record::Start {
        schema: RUN_SCHEMA,
        name: model.name.clone(),
        config_hash: config.config_hash().to_hex(),
        seed: model.seed,
        founders: u64::from(model.population.initial_count),
        grid: [
            u64::from(model.world.grid_width),
            u64::from(model.world.grid_height),
        ],
        timestep: [
            u64::from(timestep.numerator()),
            u64::from(timestep.denominator()),
        ],
        ticks,
        wall_seconds_limit: None,
        cpu_workers,
        controllers,
        checkpoints: None,
        memory: None,
        transplant: None,
        metrics: (metrics_every > 0).then(|| Declaration::new(metrics_every)),
    }
}

/// Run `config` headlessly for `options.ticks` through a session owner,
/// passing every record to `emit` in order.
///
/// # Errors
/// As [`run_with`].
pub fn run(
    config: &ValidatedConfig,
    options: RunOptions,
    emit: impl FnMut(&Record) + Send + 'static,
) -> Result<Finished, CoreError> {
    run_with(config, options, &[], None, emit)
}

/// Run `config` headlessly for `options.ticks` through a session owner,
/// first submitting `scheduled` (commands 1, 2, … in order) and, with
/// `persistence`, keeping the run in a new run directory: the command
/// journal for a `write-ahead-before-apply` configuration, and a
/// checkpoint at every multiple of `persistence.checkpoint_every` and at
/// the end ([`crate::persist`]).
///
/// # Errors
/// The world's founding errors; the session's opening errors;
/// [`CoreError::MissingCapability`] for a `write-ahead-before-apply`
/// configuration without a run directory, or when the native runtime
/// cannot be built or its tasks spawned; [`CoreError::StateConflict`] for a
/// scheduled command that is not admitted, or a run directory that already
/// holds a run or other files; [`CoreError::BudgetExhausted`] when the
/// configuration's memory cannot hold a checkpoint ([`crate::admit`]),
/// before anything is created; the store's and catalog's errors.
pub fn run_with(
    config: &ValidatedConfig,
    options: RunOptions,
    scheduled: &[ScheduledCommand],
    persistence: Option<&Persistence>,
    emit: impl FnMut(&Record) + Send + 'static,
) -> Result<Finished, CoreError> {
    run_with_stop(config, options, scheduled, persistence, None, emit)
}

/// Run with checkpoints and a cooperative interrupt. Once the saved session
/// opens, interruption at a tick boundary flushes its last metrics window,
/// checkpoints the committed world, and keeps future commands pending.
///
/// # Errors
/// [`run_with`]'s errors, or [`CoreError::Cancelled`] if interrupted before
/// creating the run directory.
pub fn run_saved_interruptibly(
    config: &ValidatedConfig,
    options: RunOptions,
    scheduled: &[ScheduledCommand],
    persistence: &Persistence,
    interrupt: crate::CancelToken,
    emit: impl FnMut(&Record) + Send + 'static,
) -> Result<Finished, CoreError> {
    run_with_stop(
        config,
        options,
        scheduled,
        Some(persistence),
        Some(StopRequest::Save(interrupt)),
        emit,
    )
}

pub(crate) enum StopRequest {
    /// Unfinished ensemble jobs stay uncataloged and restart from founding.
    Cancel(Arc<AtomicBool>),
    /// Saved standalone runs suspend at their latest committed state.
    Save(crate::CancelToken),
}

impl StopRequest {
    fn requested(&self) -> bool {
        match self {
            Self::Cancel(flag) => flag.load(Ordering::Acquire),
            Self::Save(token) => token.is_cancelled(),
        }
    }
}

pub(crate) fn run_with_stop(
    config: &ValidatedConfig,
    options: RunOptions,
    scheduled: &[ScheduledCommand],
    persistence: Option<&Persistence>,
    stop_request: Option<StopRequest>,
    emit: impl FnMut(&Record) + Send + 'static,
) -> Result<Finished, CoreError> {
    run_with_stop_and_observers(
        config,
        options,
        scheduled,
        persistence,
        stop_request,
        Observers::default(),
        emit,
    )
}

/// Host-owned observation state, admitted before backend allocation. Periodic
/// regional scratch is released before endpoint observation, so they share
/// one reservation rather than charging the same storage twice.
#[derive(Default)]
pub(crate) struct Observers {
    pub endpoint_bytes: u64,
    pub measurement_region: Option<Disk>,
}

/// Reserve observation state before granting the backend its memory allowance.
pub(crate) fn run_with_stop_and_observers(
    config: &ValidatedConfig,
    options: RunOptions,
    scheduled: &[ScheduledCommand],
    persistence: Option<&Persistence>,
    stop_request: Option<StopRequest>,
    observers: Observers,
    emit: impl FnMut(&Record) + Send + 'static,
) -> Result<Finished, CoreError> {
    run_with_stop_and_observers_from(
        config,
        options,
        scheduled,
        persistence,
        stop_request,
        observers,
        None,
        emit,
    )
}

/// Use the ordinary owner, observers and driver for an authenticated
/// package-founded condition as well as for fresh random founders.
#[expect(
    clippy::too_many_arguments,
    reason = "the private driver adds an optional founding input without changing public RunOptions"
)]
pub(crate) fn run_with_stop_and_observers_from(
    config: &ValidatedConfig,
    options: RunOptions,
    scheduled: &[ScheduledCommand],
    persistence: Option<&Persistence>,
    stop_request: Option<StopRequest>,
    observers: Observers,
    founding: Option<&crate::transplant::FoundingTransplant>,
    emit: impl FnMut(&Record) + Send + 'static,
) -> Result<Finished, CoreError> {
    run_to(
        config,
        options,
        scheduled,
        persistence,
        Until::Tick(options.ticks),
        stop_request,
        observers,
        founding,
        emit,
    )
}

/// Run a new world for a wall-clock interval using the normal headless owner,
/// metrics and checkpoint policy. The interval replaces `options.ticks`.
/// An optional interrupt suspends a saved run at a committed boundary.
///
/// # Errors
/// As [`run_with`].
pub fn run_for_wall_seconds(
    config: &ValidatedConfig,
    options: RunOptions,
    scheduled: &[ScheduledCommand],
    persistence: Option<&Persistence>,
    seconds: NonZeroU64,
    interrupt: Option<crate::CancelToken>,
    emit: impl FnMut(&Record) + Send + 'static,
) -> Result<Finished, CoreError> {
    run_to(
        config,
        options,
        scheduled,
        persistence,
        Until::WallSeconds(seconds),
        interrupt.map(StopRequest::Save),
        Observers::default(),
        None,
        emit,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the private driver admits observers without changing public RunOptions"
)]
fn run_to(
    config: &ValidatedConfig,
    options: RunOptions,
    scheduled: &[ScheduledCommand],
    persistence: Option<&Persistence>,
    until: Until,
    stop_request: Option<StopRequest>,
    observers: Observers,
    founding: Option<&crate::transplant::FoundingTransplant>,
    emit: impl FnMut(&Record) + Send + 'static,
) -> Result<Finished, CoreError> {
    if stop_request.as_ref().is_some_and(StopRequest::requested) {
        return Err(CoreError::Cancelled {
            reason: "run cancelled before founding".to_owned(),
        });
    }
    if observers.measurement_region.is_some() && options.metrics_every == 0 {
        return Err(CoreError::StateConflict {
            operation: "record regional metrics",
            detail: "regional sampling requires a nonzero metrics interval".into(),
        });
    }
    // The session's limits are checked before the world is founded, so an
    // unadmitted durability is refused without founding 4,096 organisms.
    let session = match founding {
        Some(founding) => founding.session(config)?,
        None => RUN_SESSION,
    };
    let limits = SessionConfig::from_config(session, config)?;
    if persistence.is_none() && limits.durability != Durability::Volatile {
        return Err(CoreError::MissingCapability {
            capability: format!(
                "a {WRITE_AHEAD_BEFORE_APPLY} run needs a command journal: give it a run \
                 directory (flife run --run-dir), or run {VOLATILE_IN_MEMORY}"
            ),
        });
    }
    let commands = crate::persist::scheduled(session, 1, scheduled);
    // Checkpoint memory, then the whole peak (FL-043), are admitted before
    // anything is created.
    let checkpointing = persistence
        .map(|persistence| {
            crate::checkpointing::admit(config, persistence.mode, persistence.retained_bytes)
        })
        .transpose()?;
    let (mut world, founding_record) = match founding {
        Some(founding) => {
            let (world, record) = founding.found(
                config,
                options.cpu_workers,
                checkpointing
                    .as_ref()
                    .map_or(0, |admission| admission.peak_bytes),
            )?;
            (world, Some(record))
        }
        None => (found_on(config, options.cpu_workers)?, None),
    };
    if let Some(disk) = observers.measurement_region {
        world.check_intervention(&flife_engine::Intervention::RemoveOrganisms {
            center: disk.center,
            radius: disk.radius,
            disposition: flife_engine::lifecycle::Disposition::Remove,
        })?;
    }
    if options.trace_ancestry {
        world.trace_ancestry()?;
    }
    if stop_request.as_ref().is_some_and(StopRequest::requested) {
        return Err(CoreError::Cancelled {
            reason: "run cancelled after founding".to_owned(),
        });
    }
    // Source identity is world-specific. Refuse every source edit before
    // creating a run directory or admitting any command to its journal.
    for command in &commands {
        if matches!(
            command.intervention,
            flife_engine::Intervention::EditSource { .. }
                | flife_engine::Intervention::ShiftSource { .. }
        ) {
            world.check_intervention(&command.intervention)?;
        }
    }
    let extra_lineages = scheduled
        .iter()
        .map(|command| match command {
            ScheduledCommand::Introduce(intro) => {
                usize::try_from(intro.count).unwrap_or(usize::MAX)
            }
            ScheduledCommand::IntroduceClones(intro) => {
                usize::try_from(intro.count).unwrap_or(usize::MAX)
            }
            _ => 0,
        })
        .fold(0_usize, usize::saturating_add);
    let periodic_observers = if options.metrics_every > 0 {
        Tracker::bound_bytes(&world, extra_lineages)
    } else {
        0
    };
    let region_capacity = if observers.measurement_region.is_some() {
        usize::try_from(config.config().population.maximum_count).map_err(|_| {
            CoreError::Overflow {
                quantity: "regional measurement population",
            }
        })?
    } else {
        0
    };
    let observer_bytes = periodic_observers
        .checked_add(
            observers
                .endpoint_bytes
                .max(bytes_for::<LineageId>(region_capacity)),
        )
        .ok_or(CoreError::Overflow {
            quantity: "run observer memory",
        })?;
    let memory = configure_with_observers(
        &mut world,
        options.cpu_workers,
        options.controllers,
        checkpointing.as_ref(),
        observer_bytes,
    )?;
    let region = observers
        .measurement_region
        .map(|disk| RegionSampler::new(disk, region_capacity))
        .transpose()?;
    if let Some(persistence) = persistence {
        crate::persist::create(&persistence.run_dir, config)?;
        if let Some(record) = &founding_record {
            record.publish(&persistence.run_dir, persistence.durability)?;
        }
    }
    let founders = u64::try_from(world.population().len()).unwrap_or(u64::MAX);
    let cpu_workers = world.cpu_workers();
    let controllers = ControllerSummary::of(&world).backend;
    let metrics = tracker(&world, options.metrics_every)?;
    let (owner, handle, checkpoints) = match persistence {
        Some(persistence) => {
            let checkpoints = Checkpoints::open(persistence, config, session)?;
            let book = CommandBook::new(limits.session, limits.revision, limits.command_capacity);
            let (owner, handle) =
                crate::persist::open_session(world, book, limits, &persistence.run_dir)?;
            (owner, handle, Some(checkpoints))
        }
        None => {
            let (owner, handle) = open_with(world, limits)?;
            (owner, handle, None)
        }
    };
    let clock = Instant::now();
    let mut opening = start(
        config,
        options.ticks,
        cpu_workers,
        controllers,
        options.metrics_every,
    );
    if let Record::Start {
        founders: actual,
        transplant,
        ..
    } = &mut opening
    {
        *actual = founders;
        *transplant = founding_record.map(Box::new);
    }
    if let Record::Start {
        metrics: Some(declaration),
        ..
    } = &mut opening
    {
        declaration.measurement_region = observers.measurement_region;
    }
    let plan = Plan {
        start: with_memory(opening, memory),
        until,
        every: options.every,
        commands,
        resumed_commands: None,
        resumed: None,
        observers_uncheckpointed: false,
        founding_checkpoint: founding.is_some(),
        metrics,
        region,
        stop_request,
    };
    let driven = drive(owner, handle, plan, checkpoints, emit, clock)?;
    finish(
        driven,
        persistence.map(|persistence| RunManifestTarget {
            run_dir: persistence.run_dir.as_path(),
            durability: persistence.durability,
            kind: if founding.is_some() {
                "transplant"
            } else {
                "run"
            },
        }),
        limits.durability,
        clock,
    )
}

/// A metrics tracker over `world` for a record every `every` ticks; none
/// for zero.
///
/// # Errors
/// [`Tracker::new`]'s.
pub(crate) fn tracker(world: &World, every: u64) -> Result<Option<Tracker>, CoreError> {
    (every > 0).then(|| Tracker::new(world, every)).transpose()
}

/// Give `world` `cpu_workers`, if set; admit its peak memory with
/// `choice`'s backend and `checkpoint`'s admission
/// ([`crate::memory::admit`]); and give it the controller backend `choice`
/// selects on this host, within the admitted budget.
///
/// # Errors
/// [`World::set_cpu_workers`]'s, [`crate::memory::admit`]'s and
/// [`install`]'s.
pub fn configure(
    world: &mut World,
    cpu_workers: Option<NonZeroUsize>,
    choice: ControllerChoice,
    checkpoint: Option<&CheckpointAdmission>,
) -> Result<MemoryAdmission, CoreError> {
    configure_with_observers(world, cpu_workers, choice, checkpoint, 0)
}

/// [`configure`] with `observers` bytes of observer state (such as a
/// [`Tracker`] when `--metrics-every` is nonzero) charged into the
/// preflight's `render` term before the controller backend is granted the
/// remainder (FL-043).
///
/// # Errors
/// [`World::set_cpu_workers`]'s, [`crate::memory::admit`]'s and
/// [`install`]'s.
pub fn configure_with_observers(
    world: &mut World,
    cpu_workers: Option<NonZeroUsize>,
    choice: ControllerChoice,
    checkpoint: Option<&CheckpointAdmission>,
    observers: u64,
) -> Result<MemoryAdmission, CoreError> {
    if let Some(workers) = cpu_workers {
        world.set_cpu_workers(workers)?;
    }
    let memory = crate::memory::admit(world, choice, checkpoint, observers)?;
    install(world, choice, memory.backend)?;
    Ok(memory)
}

/// `start` with the preflight's admission.
pub(crate) fn with_memory(mut start: Record, admission: MemoryAdmission) -> Record {
    if let Record::Start { memory, .. } = &mut start {
        *memory = Some(admission);
    }
    start
}

/// What a session is driven to do.
pub(crate) struct Plan {
    /// The [`Record::Start`] emitted first, its `ticks` set to the tick
    /// `until` resolves to.
    pub start: Record,
    /// The committed tick to reach.
    pub until: Until,
    /// Emit a progress record at every multiple of this tick; zero for
    /// none.
    pub every: u64,
    /// Commands to submit, in order, before the first step. Each must be
    /// admitted afresh.
    pub commands: Vec<Command>,
    /// A resumed batch, numbered and preflighted only after journal replay.
    pub resumed_commands: Option<ResumeCommands>,
    /// For a resumed run: the checkpoint it recovered and those it passed
    /// over, reported in a [`Record::Resume`] before anything else.
    pub resumed: Option<(Option<CheckpointAt>, Vec<SkippedCheckpoint>)>,
    /// A newly enabled persistent observer must be checkpointed even when
    /// the session takes no scientific step and admits no command.
    pub observers_uncheckpointed: bool,
    /// The initial state cannot be regenerated from configuration. Keep
    /// its complete command closure before the first scientific step.
    pub founding_checkpoint: bool,
    /// The metrics tracker, from the world the session was opened with.
    pub metrics: Option<Tracker>,
    /// Optional complete regional holdings, sampled only at metrics boundaries.
    pub region: Option<RegionSampler>,
    /// A cooperative stop request polled at every tick boundary.
    pub stop_request: Option<StopRequest>,
}

/// One reusable population-bounded lineage buffer. It is lent to the owner
/// only while reading a committed boundary; neither the world nor its genomes
/// are copied, and no observation is taken on intervening scientific ticks.
pub(crate) struct RegionSampler {
    disk: Disk,
    lineages: Vec<LineageId>,
}

impl RegionSampler {
    fn new(disk: Disk, capacity: usize) -> Result<Self, CoreError> {
        let mut lineages = Vec::new();
        lineages
            .try_reserve_exact(capacity)
            .map_err(|_| CoreError::AllocationFailed {
                buffer: "regional metrics lineages",
                bytes: bytes_for::<LineageId>(capacity),
            })?;
        Ok(Self { disk, lineages })
    }

    async fn sample(
        &mut self,
        handle: &SessionHandle,
        cx: &Cx,
        metrics: &mut Metrics,
    ) -> Result<(), CoreError> {
        let clock = Instant::now();
        let disk = self.disk;
        let mut lineages = std::mem::take(&mut self.lineages);
        let (measured, lineages) = handle
            .checkpoint_with(cx, move |world, _, _| {
                let measured =
                    world.measure_region_with_scratch(disk.center, disk.radius, &mut lineages);
                (measured, lineages)
            })
            .await?;
        self.lineages = lineages;
        let measured = measured?;
        if measured.tick.get() != metrics.tick {
            return Err(CoreError::StateConflict {
                operation: "record regional metrics",
                detail: format!(
                    "regional tick {} differs from metrics tick {}",
                    measured.tick.get(),
                    metrics.tick,
                ),
            });
        }
        metrics.region = Some(RegionObservation::measured(measured)?);
        metrics.sample_seconds += clock.elapsed().as_secs_f64();
        Ok(())
    }
}

/// What driving a session returned.
pub(crate) struct Driven<E> {
    pub stop: Stop,
    pub wall_interval: Option<Box<WallInterval>>,
    pub closing_observation_error: Option<Box<CoreError>>,
    pub tally: Tally,
    pub closed: SessionClosed,
    pub emit: E,
    pub checkpoints: Option<Checkpoints>,
}

/// Where a session's stepping stops (plan §12.3, §14.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Until {
    /// At this committed tick.
    Tick(u64),
    /// At the boundary the session opens at after journal replay, without
    /// publishing another world tick (`flife step --ticks 0`).
    Current,
    /// This many ticks past the committed tick the session opens at, after
    /// a resumed run has replayed its journal (`flife step`).
    Past(NonZeroU64),
    /// Run for this many wall seconds after recovery, command admission and the
    /// opening checkpoint. In-flight ticks complete before suspension.
    WallSeconds(NonZeroU64),
}

impl Until {
    /// The absolute tick ceiling from a session opened at `committed`. A
    /// wall-time run has only the representational ceiling.
    #[must_use]
    pub const fn resolve(self, committed: u64) -> u64 {
        match self {
            Self::Tick(tick) => tick,
            Self::Current => committed,
            Self::Past(ticks) => committed.saturating_add(ticks.get()),
            Self::WallSeconds(_) => u64::MAX,
        }
    }
}

/// A closing observer must identify the actual committed boundary. Failure
/// here is reported after the scientific state and its manifest are saved.
async fn closing_sample(
    handle: &SessionHandle,
    cx: &Cx,
    viewer: &flife_render::Viewer,
    tracker: &mut Tracker,
    committed: u64,
) -> Result<Box<Metrics>, CoreError> {
    let previous = viewer.latest()?;
    let source = previous.tick().get();
    if source == committed {
        return tracker.sample(&previous).map(Box::new);
    }
    drop(previous);
    let stale = |tick: u64, reason: String| CoreError::StateConflict {
        operation: "sample closing metrics",
        detail: format!(
            "committed tick {committed}, projection tick {tick}, lag {}: {reason}",
            i128::from(committed) - i128::from(tick)
        ),
    };
    match handle.publish_current(cx).await {
        Ok(flife_render::Publication::Busy { kept, .. }) => {
            return Err(stale(kept.tick.get(), "all render slots are busy".into()));
        }
        Err(error) => return Err(stale(source, error.to_string())),
        Ok(_) => {}
    }
    let epoch = viewer.latest()?;
    if epoch.tick().get() != committed {
        return Err(stale(
            epoch.tick().get(),
            "projection is not current".into(),
        ));
    }
    tracker.sample(&epoch).map(Box::new)
}

/// Drive the session from a client task on Asupersync's native
/// current-thread runtime: submit the plan's commands, then step one tick at
/// a time until the committed tick reaches the tick `plan.until` resolves to
/// from the session's starting boundary, a capacity pause
/// or a failure, emitting a progress record at every multiple of
/// `plan.every`. With `checkpoints`, publish one at each tick it is due (the
/// starting tick included, once the commands are admitted) and at the end
/// unless the run stopped on a fault, then suspend the session; without
/// them, close it. With a metrics tracker, fold every report into it and
/// emit a metrics record at each tick it is due and at the end when ticks
/// remain; a tracker behind the session's starting tick (a resumed session
/// replayed its journal) starts again from a checkpoint of it.
pub(crate) fn drive<E>(
    owner: SessionOwner,
    handle: SessionHandle,
    plan: Plan,
    checkpoints: Option<Checkpoints>,
    mut emit: E,
    clock: Instant,
) -> Result<Driven<E>, CoreError>
where
    E: FnMut(&Record) + Send + 'static,
{
    let runtime = RuntimeBuilder::current_thread()
        .build()
        .map_err(|error| missing(format!("an Asupersync runtime: {error}")))?;
    let spawner = runtime.handle();
    // Keep the driver's owned session and plan out of block_on's future
    // wrappers. Allocate once per run, before entering the executor.
    runtime.block_on(Box::pin(async move {
        let owner = spawner
            .try_spawn(async move {
                let cx = Cx::current().ok_or_else(|| missing("a task context".into()))?;
                Ok::<_, CoreError>(owner.run(&cx).await)
            })
            .map_err(|error| missing(format!("the owner task: {error}")))?;
        let client = spawner
            .try_spawn(async move {
                // Keep a control handle until every client error has had a
                // chance to suspend a saved run. Dropping the last handle
                // closes the book and would cancel unrelated pending commands.
                let preserve_pending = checkpoints.is_some();
                let recovery_handle = handle.clone();
                // Retain the store's writer lock through error suspension
                // and journal drain, even when the client work fails early.
                let mut checkpoints = checkpoints;
                // Checkpointing, command admission and metrics all contribute
                // state to this future. Allocate it once on the client task,
                // rather than carry it inline through task registration and
                // the enclosing driver. No allocation is added per tick.
                let result = Box::pin(async {
                    let cx = Cx::current().ok_or_else(|| missing("a task context".into()))?;
                    let mut metrics = plan.metrics;
                    let mut region = plan.region;
                    let viewer = match metrics {
                        Some(_) => Some(handle.feed().viewer(1)?),
                        None => None,
                    };
                    let snapshot = handle.inspect(&cx).await?;
                    let mut committed = snapshot.boundary.tick.get();
                    let until = plan.until.resolve(committed);
                    if until < committed {
                        return Err(CoreError::StateConflict {
                            operation: "continue the run",
                            detail: format!(
                                "the run is already at tick {committed}, past tick {until}"
                            ),
                        });
                    }
                    // A checkpoint may predate later durable acceptances and
                    // outcomes. Number and validate only against the replayed
                    // owner's state, without admitting a prefix on refusal.
                    let resuming_commands = plan.resumed_commands.is_some();
                    let (commands, cancellations) = match plan.resumed_commands {
                        Some(requested)
                            if !requested.commands.is_empty()
                                || !requested.cancellations.is_empty() =>
                        {
                            handle
                                .checkpoint_with(&cx, move |world, book, _| {
                                    crate::persist::prepare_resume_commands(world, book, &requested)
                                        .map(|commands| {
                                            let cancellations = requested
                                                .cancellations
                                                .iter()
                                                .map(|&id| {
                                                    (
                                                        CommandId::new(id),
                                                        book.session(),
                                                        book.durability(),
                                                    )
                                                })
                                                .collect::<Vec<_>>();
                                            (commands, cancellations)
                                        })
                                })
                                .await??
                        }
                        Some(_) => (Vec::new(), Vec::new()),
                        None => (plan.commands, Vec::new()),
                    };
                    let mut start = plan.start;
                    let wall_limit = match plan.until {
                        Until::WallSeconds(seconds) => Some(seconds),
                        _ => None,
                    };
                    if let Record::Start {
                        ticks,
                        wall_seconds_limit,
                        ..
                    } = &mut start
                    {
                        *ticks = until;
                        *wall_seconds_limit = wall_limit;
                    }
                    if let (
                        Record::Start {
                            checkpoints: admitted,
                            ..
                        },
                        Some(checkpoints),
                    ) = (&mut start, &checkpoints)
                    {
                        *admitted = Some(checkpoints.admission().clone());
                    }
                    emit(&start);
                    if let Some((checkpoint, skipped)) = plan.resumed {
                        emit(&Record::Resume {
                            schema: RUN_SCHEMA,
                            checkpoint,
                            skipped,
                            tick: committed,
                            digest: snapshot.digest.to_hex(),
                            journal: snapshot.journal.map(|journal| JournalMarks {
                                admitted: journal.durable.admitted,
                                outcomes: journal.durable.outcomes,
                            }),
                        });
                    }
                    if let Some(tracker) = metrics.take() {
                        metrics = Some(if tracker.tick() == committed {
                            tracker
                        } else {
                            // Re-found from the committed world itself, read
                            // where a checkpoint would be: no copy of it.
                            handle
                                .checkpoint_with(&cx, move |world, _, _| {
                                    let mut tracker = tracker;
                                    tracker.refound(world).map(|()| tracker)
                                })
                                .await??
                        });
                    }
                    let mut state_uncheckpointed = plan.observers_uncheckpointed;
                    // The complete cancellation-and-addition batch has passed
                    // preflight. Free pending capacity before accepting additions.
                    for (id, session, durability) in cancellations {
                        let cancellation = handle.cancel(&cx, id).await?;
                        let (boundary, cursor, retry, sealed) = match cancellation {
                            Cancellation::Cancelled {
                                outcome:
                                    Outcome::Cancelled {
                                        boundary,
                                        reason: CancelReason::Requested,
                                        cursor,
                                    },
                                sealed,
                            } => (boundary, cursor, false, sealed),
                            Cancellation::AlreadyTerminal(Outcome::Cancelled {
                                boundary,
                                reason: CancelReason::Requested,
                                cursor,
                            }) => (boundary, cursor, true, false),
                            refused => {
                                return Err(CoreError::StateConflict {
                                    operation: "cancel a saved command",
                                    detail: format!("{id} was not cancelled: {refused:?}"),
                                });
                            }
                        };
                        state_uncheckpointed |= !retry;
                        emit(&Record::CommandCancelled {
                            schema: RUN_SCHEMA,
                            session: session.get(),
                            id: id.get(),
                            boundary: boundary.get(),
                            cursor,
                            retry,
                            sealed,
                            durability: durability_name(durability),
                        });
                    }
                    for command in commands {
                        let admission = handle.submit(&cx, command).await?;
                        match admission {
                            Admission::Accepted {
                                accepted,
                                status,
                                retry,
                            } if resuming_commands || !retry => {
                                state_uncheckpointed |= !retry;
                                if resuming_commands {
                                    emit(&Record::CommandAccepted {
                                        schema: RUN_SCHEMA,
                                        session: command.session.get(),
                                        id: command.id.get(),
                                        order: accepted.order,
                                        effective_tick: accepted.effective.get(),
                                        retry,
                                        durability: durability_name(accepted.durability),
                                        status: (&status).into(),
                                    });
                                }
                            }
                            refused => {
                                return Err(CoreError::StateConflict {
                                    operation: "submit a scheduled command",
                                    detail: format!("{} was not admitted: {refused:?}", command.id),
                                });
                            }
                        }
                    }
                    // The starting state, commands included, when it is due and
                    // not already stored.
                    if let Some(checkpoints) = &mut checkpoints
                        && (plan.founding_checkpoint || checkpoints.due(committed))
                        && (checkpoints.last_tick() != Some(committed) || state_uncheckpointed)
                    {
                        for record in checkpoints.take(&handle, &cx).await? {
                            emit(&record);
                        }
                        if plan.founding_checkpoint {
                            for record in checkpoints.drain(&handle, &cx).await? {
                                emit(&record);
                            }
                        }
                        state_uncheckpointed = false;
                    }
                    let mut tally = Tally::default();
                    let opening_tick = committed;
                    let mut resident = wall_limit.map(|_| ResidentMemory::start());
                    let active_clock = Instant::now();
                    let stop = loop {
                        if committed >= until {
                            break Stop::Reached;
                        }
                        if let Some(request) = &plan.stop_request
                            && request.requested()
                        {
                            if matches!(request, StopRequest::Save(_)) {
                                break Stop::Interrupted;
                            }
                            handle.close(&cx).await?;
                            return Err(CoreError::Cancelled {
                                reason: format!("run cancelled at committed tick {committed}"),
                            });
                        }
                        if let (Some(seconds), Some(sampler)) = (wall_limit, &mut resident) {
                            let now = Instant::now();
                            let elapsed = now.duration_since(active_clock);
                            if elapsed.as_secs() >= seconds.get() {
                                break Stop::WallElapsed {
                                    from_tick: opening_tick,
                                    requested_seconds: seconds.get(),
                                    elapsed_millis: u64::try_from(elapsed.as_millis())
                                        .unwrap_or(u64::MAX),
                                };
                            }
                            sampler.sample_if_due(now);
                        }
                        let next_tick = committed.saturating_add(1);
                        let need_render = metrics
                            .as_ref()
                            .is_some_and(|tracker| tracker.due(next_tick) || next_tick == until);
                        match handle.step_with_render(&cx, need_render).await? {
                            StepOutcome::Published { report, .. } => {
                                tally.record(&report);
                                committed = report.tick.get();
                                if let Some(tracker) = &mut metrics {
                                    tracker.record(&report)?;
                                    if tracker.due(committed)
                                        && let Some(viewer) = &viewer
                                    {
                                        let epoch = viewer.latest()?;
                                        let mut sample = tracker.sample(&epoch)?;
                                        drop(epoch);
                                        if let Some(region) = &mut region {
                                            region.sample(&handle, &cx, &mut sample).await?;
                                        }
                                        emit(&Record::Metrics(Box::new(sample)));
                                    }
                                }
                                if plan.every > 0 && committed.is_multiple_of(plan.every) {
                                    emit(&Record::Progress {
                                        schema: RUN_SCHEMA,
                                        tick: committed,
                                        live: report.live,
                                        tally: Box::new(tally.clone()),
                                        wall_seconds: clock.elapsed().as_secs_f64(),
                                    });
                                }
                                if let Some(checkpoints) = &mut checkpoints
                                    && checkpoints.due(committed)
                                {
                                    for record in checkpoints.take(&handle, &cx).await? {
                                        emit(&record);
                                    }
                                    state_uncheckpointed = false;
                                }
                            }
                            StepOutcome::Paused { shortfall, .. } => {
                                break Stop::CapacityPaused {
                                    detail: format!("{shortfall:?}"),
                                };
                            }
                            StepOutcome::Failed { error, stopped, .. } => {
                                break Stop::Failed {
                                    kind: error.kind(),
                                    detail: error.to_string(),
                                    stopped,
                                };
                            }
                        }
                    };
                    let wall_interval = wall_limit.zip(resident).map(|(seconds, sampler)| {
                        let elapsed_millis = match &stop {
                            Stop::WallElapsed { elapsed_millis, .. } => *elapsed_millis,
                            _ => u64::try_from(active_clock.elapsed().as_millis())
                                .unwrap_or(u64::MAX),
                        };
                        Box::new(WallInterval {
                            from_tick: opening_tick,
                            requested_seconds: seconds.get(),
                            elapsed_millis,
                            process_resident: sampler.finish(),
                        })
                    });
                    // An observer failure must never abandon a successful scientific
                    // boundary before the checkpoint, drain and suspension below.
                    let closing_observation_error = if let Some(tracker) = &mut metrics
                        && tracker.pending() > 0
                        && let Some(viewer) = &viewer
                    {
                        let observed = async {
                            let mut sample =
                                closing_sample(&handle, &cx, viewer, tracker, committed).await?;
                            if let Some(region) = &mut region {
                                region.sample(&handle, &cx, &mut sample).await?;
                            }
                            Ok::<_, CoreError>(sample)
                        }
                        .await;
                        match observed {
                            Ok(metrics) => {
                                emit(&Record::Metrics(metrics));
                                None
                            }
                            Err(error) => Some(Box::new(error)),
                        }
                    } else {
                        None
                    };
                    // The last committed state, unless a fault stopped the run.
                    if let Some(checkpoints) = &mut checkpoints
                        && !matches!(stop, Stop::Failed { stopped: true, .. })
                        && (checkpoints.last_tick() != Some(committed) || state_uncheckpointed)
                    {
                        for record in checkpoints.take(&handle, &cx).await? {
                            emit(&record);
                        }
                    }
                    // A background checkpoint still in flight is published
                    // before the run ends.
                    if let Some(checkpoints) = &mut checkpoints {
                        for record in checkpoints.drain(&handle, &cx).await? {
                            emit(&record);
                        }
                    }
                    // A kept run is suspended, not closed: commands still
                    // pending stay pending in its checkpoint and journal, to
                    // apply when it is resumed past their ticks.
                    if checkpoints.is_some() {
                        handle.suspend(&cx).await?;
                    } else {
                        handle.close(&cx).await?;
                    }
                    Ok::<_, CoreError>((
                        stop,
                        tally,
                        wall_interval,
                        closing_observation_error,
                        emit,
                    ))
                })
                .await;
                if preserve_pending
                    && result.is_err()
                    && let Some(cx) = Cx::current()
                {
                    // An explicit close or a failed owner may already have
                    // ended. Preserve the original error in that case.
                    let _suspended = recovery_handle.suspend(&cx).await;
                }
                result.map(|state| (state, checkpoints))
            })
            .map_err(|error| missing(format!("the client task: {error}")))?;
        let client = client.await;
        let closed = owner.await?;
        let ((stop, tally, wall_interval, closing_observation_error, emit), checkpoints) = client?;
        Ok(Driven {
            stop,
            wall_interval,
            closing_observation_error,
            tally,
            closed,
            emit,
            checkpoints,
        })
    }))
}

/// Write `manifest.json` for a persisted run directory, emit [`Record::End`]
/// for `driven`, and return what the run did.
pub(crate) fn finish<E: FnMut(&Record)>(
    driven: Driven<E>,
    target: Option<RunManifestTarget<'_>>,
    durability: Durability,
    clock: Instant,
) -> Result<Finished, CoreError> {
    let Driven {
        stop,
        wall_interval,
        closing_observation_error,
        tally,
        closed,
        mut emit,
        checkpoints,
    } = driven;
    let survey = Survey::of(&closed.world);
    let controllers = ControllerSummary::of(&closed.world);
    let wall_seconds = clock.elapsed().as_secs_f64();
    let digest = closed.world.digest().to_hex();
    let checkpoint = checkpoints.as_ref().and_then(Checkpoints::last);
    if let Some(target) = target {
        let sha256 = checkpoints.as_ref().and_then(Checkpoints::last_sha256);
        let last = checkpoint.map(|at| (at, sha256));
        crate::persist::write_run_manifest(
            target,
            &closed,
            &stop,
            &tally,
            &digest,
            &controllers,
            last,
            wall_seconds,
            wall_interval.as_deref(),
            closing_observation_error.as_deref(),
        )?;
    }
    if let Some(error) = closing_observation_error {
        return Err(*error);
    }
    let persisted = target.map(|target| Persisted {
        run_dir: target.run_dir.display().to_string(),
        durability: match durability {
            Durability::Volatile => VOLATILE_IN_MEMORY,
            Durability::WriteAhead => WRITE_AHEAD_BEFORE_APPLY,
        },
        checkpoint,
        journal: closed.journal.as_ref().map(|journal| JournalMarks {
            admitted: journal.durable.admitted,
            outcomes: journal.durable.outcomes,
        }),
    });
    emit(&Record::End {
        schema: RUN_SCHEMA,
        stop: stop.clone(),
        tick: closed.boundary.tick.get(),
        digest,
        tally: Box::new(tally.clone()),
        survey: Box::new(survey.clone()),
        controllers,
        wall_seconds,
        wall_interval,
        persisted,
    });
    Ok(Finished {
        stop,
        tally,
        survey,
        closed,
    })
}

fn missing(capability: String) -> CoreError {
    CoreError::MissingCapability { capability }
}

#[cfg(test)]
mod closing_tests;
