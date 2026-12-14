//! `flife`: FrankenLife's headless command line (FL-015; plan §14.6).
//!
//! Every line on standard output is one versioned JSON record. An error is
//! one `frankenlife.error.v1` record on standard error. Exit status: 0 when
//! the command did what it was asked, 1 when a run stopped early (a
//! capacity pause or a failed tick), 2 for an unreadable or invalid
//! configuration, a refused session or run directory.

#![forbid(unsafe_code)]

use std::future::Future;
use std::io::Write;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use clap::{CommandFactory as _, FromArgMatches as _, Parser, Subcommand};
use flife_cli::{
    BranchOptions, CancelToken, CheckpointMode, CloneIntroduction, ColorMapping, CompareOptions,
    ControllerChoice, DiscoverOptions, Discovery, ERROR_SCHEMA, EnsembleOptions, EnsembleOutcome,
    EnsembleStage, Experiment, FieldMapping, Injection, InspectOptions, Introduction, Look,
    Material, Particles, Persistence, RegionFieldRemoval, RegionInjection, RegionMaterial,
    RegionTrail, Removal, ResumeCommands, ResumeOptions, RunOptions, ScheduledCommand, Selection,
    ShardSpec, SourceEdit, SourceShift, Stop, StoreDurability, Style, TransplantOptions, Until,
    Validation,
};

/// `flife discover`'s one record: the [`Discovery`] its bundle's
/// `discovery.json` holds, tagged.
#[derive(Serialize)]
struct DiscoverRecord<'a> {
    record: &'static str,
    #[serde(flatten)]
    discovery: &'a Discovery,
}
use flife_core::{CoreError, FeatureOverride, ValidatedConfig};
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(
    name = "flife",
    version,
    about = "FrankenLife's headless command line",
    arg_required_else_help = true
)]
struct Cli {
    /// Print the canonical registry of all 21 `field-ecology-v2` feature
    /// toggles with bundle defaults, `INV-08` status, and ABI impact.
    #[arg(long)]
    list_features: bool,
    #[command(subcommand)]
    command: Option<Command>,
}

/// Founding-only `field-ecology-v2` feature toggles (V2-01, INV-14).
/// Values are extracted via `ArgMatches` in [`ordered_overrides`] to preserve
/// exact left-to-right CLI ordering across interleaved `--disable`, `--enable`,
/// and `--v1-compat` flags.
#[derive(Debug, clap::Args)]
#[expect(
    dead_code,
    reason = "values read via ordered_overrides(ArgMatches) to preserve exact CLI flag order"
)]
struct FeatureFlags {
    /// Disable one or more `field-ecology-v2` feature slugs or aliases
    /// (`all-v2`, `bundle-a`, `bundle-b`), comma-separated or repeatable.
    #[arg(long = "disable", value_name = "SLUGS")]
    disable: Vec<String>,
    /// Enable one or more `field-ecology-v2` feature slugs or aliases
    /// (`all-v2`, `bundle-a`, `bundle-b`), comma-separated or repeatable.
    #[arg(long = "enable", value_name = "SLUGS")]
    enable: Vec<String>,
    /// Disable every `field-ecology-v2` feature (`--disable all-v2` alias)
    /// for exact v1 compatibility verification.
    #[arg(long = "v1-compat", action = clap::ArgAction::Count)]
    v1_compat: u8,
}

/// Hidden toggle traps on resuming commands (`resume`, `step`) so passing
/// `--disable`/`--enable`/`--v1-compat` returns a structured
/// `frankenlife.error.v1` refusal citing `INV-14` instead of silently ignoring
/// or mutating checkpoint provenance.
#[derive(Debug, clap::Args)]
struct RefusedFeatureFlags {
    #[arg(long = "disable", value_name = "SLUGS", hide = true)]
    disable: Vec<String>,
    #[arg(long = "enable", value_name = "SLUGS", hide = true)]
    enable: Vec<String>,
    #[arg(long = "v1-compat", action = clap::ArgAction::Count, hide = true)]
    v1_compat: u8,
}

impl RefusedFeatureFlags {
    fn any(&self) -> bool {
        !self.disable.is_empty() || !self.enable.is_empty() || self.v1_compat > 0
    }
}

/// Additional interventions available when founding, branching or resuming.
#[derive(Debug, clap::Args)]
struct RegionBrushFlags {
    /// Share AMOUNT total energy across cell centres in a periodic disk;
    /// X,Y and RADIUS are world units. A subcell disk uses its containing
    /// cell. Repeatable; numbered after the legacy single-cell commands.
    #[arg(long = "inject-region", value_name = "TICK:X,Y:RADIUS:AMOUNT")]
    region_injections: Vec<RegionInjection>,
    /// Share AMOUNT total energy with signed composition K=V,... across a
    /// periodic disk. The direction's norm must be at most one. Repeatable;
    /// numbered after --inject-region commands.
    #[arg(
        long = "inject-material-region",
        value_name = "TICK:X,Y:RADIUS:AMOUNT:K=V,..."
    )]
    region_materials: Vec<RegionMaterial>,
    /// Replace zero-based SOURCE's power (energy/second) and complete
    /// composition at TICK. Unspecified channels become zero; use 0=0 for
    /// a zero composition. Power must be finite and nonnegative, direction
    /// norm at most one. Repeatable; numbered after region brush commands.
    #[arg(long = "edit-source", value_name = "TICK:SOURCE:POWER:K=V,...")]
    source_edits: Vec<SourceEdit>,
    /// Introduce COUNT exact copies of DONOR's genome into field cell X,Y,
    /// each endowed with ENERGY. DONOR is resolved at committed TICK; an
    /// absent donor or insufficient capacity introduces none. Each clone
    /// has a fresh identity, lineage and controller state. Repeatable;
    /// numbered after source-edit commands.
    #[arg(long = "clone", value_name = "TICK:DONOR:X,Y:COUNT:ENERGY")]
    clones: Vec<CloneIntroduction>,
    /// Translate zero-based SOURCE's trajectory by DX,DY world units at
    /// TICK, wrapping around the world. Keeps its motion phase, power and
    /// chemistry. Repeatable; numbered after clone commands.
    #[arg(long = "shift-source", value_name = "TICK:SOURCE:DX,DY")]
    source_shifts: Vec<SourceShift>,
    /// Share AMOUNT external energy and an eight-component trail signal
    /// across a periodic disk. Requires a world with the trail carrier;
    /// K is 0..7 and direction norm is at most one (0=0 gives energy only).
    /// Repeatable; numbered after every existing command group.
    #[arg(
        long = "inject-trail-region",
        value_name = "TICK:X,Y:RADIUS:AMOUNT:K=V,..."
    )]
    trail_regions: Vec<RegionTrail>,
    /// Remove FRACTION (0..=1) of the nutrient or trail carrier from a
    /// periodic disk, scaling energy and composition together. Zero is a
    /// no-op; one erases the carrier. Keeps organisms and the other carrier.
    /// Repeatable; numbered after every existing command group.
    #[arg(
        long = "remove-field-region",
        value_name = "TICK:CARRIER:X,Y:RADIUS:FRACTION"
    )]
    field_removals: Vec<RegionFieldRemoval>,
}

impl RegionBrushFlags {
    fn commands(
        &self,
        injections: &[Injection],
        materials: &[Material],
        removals: &[Removal],
        introductions: &[Introduction],
    ) -> Vec<ScheduledCommand> {
        let mut commands = ScheduledCommand::listed_with_sources(
            injections,
            materials,
            removals,
            introductions,
            &self.region_injections,
            &self.region_materials,
            &self.source_edits,
        );
        commands.extend(self.clones.iter().copied().map(ScheduledCommand::from));
        commands.extend(
            self.source_shifts
                .iter()
                .copied()
                .map(ScheduledCommand::from),
        );
        commands.extend(
            self.trail_regions
                .iter()
                .copied()
                .map(ScheduledCommand::from),
        );
        commands.extend(
            self.field_removals
                .iter()
                .copied()
                .map(ScheduledCommand::from),
        );
        commands
    }
}

/// Additional interventions for an existing run. Reuses the founding and
/// branching parsers and their established command-group order.
#[derive(Debug, clap::Args)]
struct ResumeCommandFlags {
    /// First command identity; by default append after every recovered ID.
    /// Reuse this value with identical flags to retry a previous invocation
    /// without applying its accepted commands twice.
    #[arg(long = "command-id-start", value_name = "ID")]
    first_id: Option<u64>,
    /// Cancel an accepted command before it applies; repeatable. Cancellations
    /// run before additions and persist even with --ticks 0. Repeating an
    /// already requested cancellation is safe; applied or unknown IDs fail.
    #[arg(long = "cancel-command", value_name = "ID")]
    cancellations: Vec<u64>,
    /// Inject energy at an absolute committed boundary. The current boundary
    /// is allowed when still open. Repeatable; numbered first.
    #[arg(long = "inject", value_name = "TICK:X,Y:AMOUNT")]
    injections: Vec<Injection>,
    /// Inject energy with signed composition at an absolute boundary;
    /// repeatable, numbered after --inject.
    #[arg(long = "inject-material", value_name = "TICK:X,Y:AMOUNT:K=V,...")]
    materials: Vec<Material>,
    /// Remove organisms in a periodic disk at an absolute boundary;
    /// DISPOSITION is remove, dissipate or recycle. Numbered after material.
    #[arg(long = "remove", value_name = "TICK:X,Y:RADIUS:DISPOSITION")]
    removals: Vec<Removal>,
    /// Introduce endowed founder organisms at an absolute boundary;
    /// repeatable, numbered after --remove.
    #[arg(long = "introduce", value_name = "TICK:X,Y:COUNT:ENERGY")]
    introductions: Vec<Introduction>,
    #[command(flatten)]
    regions: RegionBrushFlags,
}

impl ResumeCommandFlags {
    fn commands(&self) -> ResumeCommands {
        ResumeCommands {
            first_id: self.first_id,
            cancellations: self.cancellations.clone(),
            commands: self.regions.commands(
                &self.injections,
                &self.materials,
                &self.removals,
                &self.introductions,
            ),
        }
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Validate a configuration and print its canonical summary.
    Validate {
        /// The configuration or preset, as TOML.
        config: PathBuf,
        #[command(flatten)]
        features: FeatureFlags,
    },
    /// Report what this machine and build can run. Every controller route
    /// (`cpu`, `torch`, `metal`) runs a world and is compared with the
    /// reference, and the host, the memory admission and video encoding are
    /// reported, each with its reason where it is unavailable or refused.
    /// Exit 1 when a route disagrees with the reference or fails; 2 when
    /// the reference itself is refused.
    Capabilities {
        /// A configuration to run instead of the compiled-in reference
        /// preset, whose world after 8 ticks is pinned.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Ticks each route runs.
        #[arg(long, default_value_t = flife_cli::PROBE_TICKS,
              value_parser = clap::value_parser!(u64).range(1..))]
        ticks: u64,
        /// Threads for the world, replacing `[execution] cpu_workers`: a
        /// count or `auto`. No result depends on it; `auto`'s route does.
        #[arg(long, value_parser = parse_workers)]
        cpu_workers: Option<NonZeroUsize>,
        #[command(flatten)]
        features: FeatureFlags,
    },
    /// Run a configuration headlessly through the session owner, printing
    /// NDJSON records. With --run-dir, SIGINT or SIGTERM saves the committed
    /// world and pending commands before exiting with status 1.
    Run {
        /// The configuration or preset, as TOML.
        config: PathBuf,
        /// Ticks to publish when no wall-time interval is selected.
        #[arg(long, default_value_t = 1024, conflicts_with = "wall_seconds")]
        ticks: u64,
        /// Run for this many elapsed seconds after setup. Finish the current
        /// tick and save the closing checkpoint when using --run-dir.
        #[arg(long, value_name = "SECONDS")]
        wall_seconds: Option<NonZeroU64>,
        /// Print a progress record every this many ticks; 0 for none.
        #[arg(long, default_value_t = 128)]
        every: u64,
        /// Print a metrics record (complete window, population and lineage
        /// statistics; spatial statistics sampled from the render epoch) at
        /// every multiple of this tick and at the end; 0 for none. The
        /// configuration's `[persistence] metrics_interval_ticks` is not read.
        #[arg(long, default_value_t = 0)]
        metrics_every: u64,
        /// Preserve bounded descendant counts and ancestry paths from
        /// founding through checkpoints and resume. Does not change the
        /// scientific state; its memory is admitted before running.
        #[arg(long)]
        trace_ancestry: bool,
        /// Threads for the organism phases, replacing `[execution]
        /// cpu_workers`; `auto` for one per available core, up to 16. No
        /// result depends on it.
        #[arg(long, value_parser = parse_workers)]
        cpu_workers: Option<NonZeroUsize>,
        /// Where due controllers are evaluated: `metal`, `cpu` (the
        /// reference), `torch` (FrankenTorch's CPU kernel on the world's
        /// workers), or `auto` for Metal where this host has it and the
        /// world uses at most 16 CPU workers, else `torch` at most 64 on
        /// Apple silicon (4 elsewhere) or, there, for a world of at least
        /// 25,000 organisms (where each measured faster), else the
        /// reference. No result depends on it.
        #[arg(long, default_value = "auto")]
        controllers: ControllerChoice,
        /// Keep the run in this new (or empty) directory: its
        /// configuration, command journal and checkpoints, so `flife
        /// resume` can continue it. A `write-ahead-before-apply`
        /// configuration needs one.
        #[arg(long)]
        run_dir: Option<PathBuf>,
        #[command(flatten)]
        checkpoints: CheckpointFlags,
        /// Inject energy into a field cell at a committed tick, written
        /// `TICK:X,Y:AMOUNT`; repeatable. Commands 1, 2, … in order.
        #[arg(long = "inject", value_name = "TICK:X,Y:AMOUNT")]
        injections: Vec<Injection>,
        /// Inject energy with a signed chemical composition into a field
        /// cell at a committed tick (the material brush), written
        /// `TICK:X,Y:AMOUNT:K=V,…` with the direction's nonzero channels,
        /// its norm at most 1; repeatable. Numbered after the `--inject`
        /// commands, in order.
        #[arg(long = "inject-material", value_name = "TICK:X,Y:AMOUNT:K=V,...")]
        materials: Vec<Material>,
        /// Remove every organism within RADIUS world units of (X, Y) at a
        /// committed tick, its energy removed from the world, dissipated or
        /// recycled into the field, written
        /// `TICK:X,Y:RADIUS:DISPOSITION`; repeatable. Numbered after the
        /// `--inject` and `--inject-material` commands, in order.
        #[arg(long = "remove", value_name = "TICK:X,Y:RADIUS:DISPOSITION")]
        removals: Vec<Removal>,
        /// Introduce COUNT new organisms, each endowed with ENERGY, into a
        /// field cell at the end of a committed tick (seeded introduction:
        /// founder-drawn genomes, new lineages; all or none under the
        /// population cap), written `TICK:X,Y:COUNT:ENERGY`; repeatable.
        /// Numbered after the `--inject`, `--inject-material` and `--remove`
        /// commands, in order.
        #[arg(long = "introduce", value_name = "TICK:X,Y:COUNT:ENERGY")]
        introductions: Vec<Introduction>,
        #[command(flatten)]
        regions: RegionBrushFlags,
        #[command(flatten)]
        features: FeatureFlags,
    },
    /// Continue the run in a run directory from its newest checkpoint that
    /// restores, replaying its command journal, to a committed tick. SIGINT
    /// or SIGTERM saves the current committed boundary for another resume.
    Resume {
        /// The run directory `flife run --run-dir` made.
        run_dir: PathBuf,
        /// The committed tick to reach.
        #[arg(
            long,
            required_unless_present = "wall_seconds",
            conflicts_with = "wall_seconds"
        )]
        until: Option<u64>,
        /// Run for this many elapsed seconds after restoring and admitting commands.
        #[arg(long, value_name = "SECONDS")]
        wall_seconds: Option<NonZeroU64>,
        /// Print a progress record at every multiple of this tick; 0 for
        /// none.
        #[arg(long, default_value_t = 128)]
        every: u64,
        /// Print a metrics record (complete window, population and lineage
        /// statistics; spatial statistics sampled from the render epoch) at
        /// every multiple of this tick and at the end; 0 for none. The
        /// configuration's `[persistence] metrics_interval_ticks` is not read.
        #[arg(long, default_value_t = 0)]
        metrics_every: u64,
        /// Begin ancestry tracing if the saved world has no index.
        /// Saved ancestry continues even when this flag is omitted.
        #[arg(long)]
        trace_ancestry: bool,
        /// Threads for the organism phases: a count or `auto`. No result
        /// depends on it.
        #[arg(long, value_parser = parse_workers)]
        cpu_workers: Option<NonZeroUsize>,
        /// Where due controllers are evaluated: `metal`, `cpu`, `torch` or
        /// `auto`.
        /// No result depends on it.
        #[arg(long, default_value = "auto")]
        controllers: ControllerChoice,
        #[command(flatten)]
        checkpoints: CheckpointFlags,
        #[command(flatten)]
        commands: ResumeCommandFlags,
        #[command(flatten)]
        refused_features: RefusedFeatureFlags,
    },
    /// Advance the run in a run directory TICKS committed ticks past its
    /// newest durable one: `flife resume` from its newest checkpoint that
    /// restores, its command journal replayed, to that tick plus TICKS. A
    /// progress record reports each committed tick (`--every 1`), and the
    /// end record whether the last one committed. Exit 1 when a tick did
    /// not commit (a capacity pause or a failed tick).
    Step {
        /// The run directory `flife run --run-dir` made.
        run_dir: PathBuf,
        /// Committed ticks to advance; 0 saves command changes at the
        /// recovered boundary without advancing beyond journal replay.
        #[arg(long, default_value_t = 1)]
        ticks: u64,
        /// Print a progress record at every multiple of this tick; 0 for
        /// none.
        #[arg(long, default_value_t = 1)]
        every: u64,
        /// Print a metrics record (complete window, population and lineage
        /// statistics; spatial statistics sampled from the render epoch) at
        /// every multiple of this tick and at the end; 0 for none. `[persistence] metrics_interval_ticks` is not read.
        #[arg(long, default_value_t = 0)]
        metrics_every: u64,
        /// Begin ancestry tracing if the saved world has no index.
        /// Saved ancestry continues even when this flag is omitted.
        #[arg(long)]
        trace_ancestry: bool,
        /// Threads for the organism phases: a count or `auto`. No result
        /// depends on it.
        #[arg(long, value_parser = parse_workers)]
        cpu_workers: Option<NonZeroUsize>,
        /// Where due controllers are evaluated: `metal`, `cpu`, `torch` or
        /// `auto`. No result depends on it.
        #[arg(long, default_value = "auto")]
        controllers: ControllerChoice,
        #[command(flatten)]
        checkpoints: CheckpointFlags,
        #[command(flatten)]
        commands: ResumeCommandFlags,
        #[command(flatten)]
        refused_features: RefusedFeatureFlags,
    },
    /// Branch a run directory at one of its checkpoints into a new run
    /// directory: a control branch, or with `--inject`, `--inject-material`,
    /// `--remove`, `--introduce` or `--clone` an intervention branch. Continue it with `flife resume`.
    Branch {
        /// The run directory to branch.
        parent: PathBuf,
        /// The new (or empty) run directory.
        run_dir: PathBuf,
        /// The committed tick of the checkpoint to branch from; the newest
        /// that restores if omitted.
        #[arg(long)]
        at: Option<u64>,
        /// The branch's name, part of its identity; the new directory's
        /// name if omitted.
        #[arg(long)]
        name: Option<String>,
        /// Complete child configuration with compatible changes to emission,
        /// mutation, energy costs or a registered control of the same model
        /// family. Seed, controller ABI, cadence, features and quotas stay fixed.
        #[arg(long)]
        config: Option<PathBuf>,
        /// The branch's own command: energy into a field cell at a
        /// committed tick at or after the checkpoint's, written
        /// `TICK:X,Y:AMOUNT`; repeatable.
        #[arg(long = "inject", value_name = "TICK:X,Y:AMOUNT")]
        injections: Vec<Injection>,
        /// The branch's own command: energy with a signed chemical
        /// composition into a field cell at a committed tick at or after the
        /// checkpoint's, written `TICK:X,Y:AMOUNT:K=V,…`; repeatable,
        /// numbered after the `--inject` commands.
        #[arg(long = "inject-material", value_name = "TICK:X,Y:AMOUNT:K=V,...")]
        materials: Vec<Material>,
        /// The branch's own command: every organism within RADIUS world
        /// units of (X, Y) removed at a committed tick at or after the
        /// checkpoint's, written `TICK:X,Y:RADIUS:DISPOSITION` (`remove`,
        /// `dissipate` or `recycle`); repeatable, numbered after the
        /// `--inject` and `--inject-material` commands.
        #[arg(long = "remove", value_name = "TICK:X,Y:RADIUS:DISPOSITION")]
        removals: Vec<Removal>,
        /// The branch's own command: COUNT new organisms, each endowed with
        /// ENERGY, introduced into a field cell at the end of a committed
        /// tick at or after the checkpoint's, written
        /// `TICK:X,Y:COUNT:ENERGY`; repeatable, numbered after the
        /// `--inject`, `--inject-material` and `--remove` commands.
        #[arg(long = "introduce", value_name = "TICK:X,Y:COUNT:ENERGY")]
        introductions: Vec<Introduction>,
        #[command(flatten)]
        regions: RegionBrushFlags,
        /// `power-loss` (the default) flushes the founding checkpoint to
        /// stable storage before publishing it; `process-crash` relies on
        /// atomic renames.
        #[arg(long, default_value = "power-loss", value_parser = parse_durability)]
        checkpoint_durability: StoreDurability,
    },
    /// Compare related runs at aligned committed ticks without changing either
    /// saved run: siblings, cousins sharing a recorded fork, or an ancestor
    /// retaining its descendant's exact fork checkpoint. Differences are
    /// treatment minus control.
    Compare {
        /// The control run directory.
        control: PathBuf,
        /// The treatment run directory, with verified common checkpoint ancestry.
        treatment: PathBuf,
        /// First committed tick to compare, at or after both sessions' forks.
        #[arg(long)]
        at: u64,
        /// Final committed tick, included even between sampling intervals.
        /// Omit to compare only --at.
        #[arg(long)]
        until: Option<u64>,
        /// Sample every this many ticks relative to --at.
        #[arg(long, default_value = "1")]
        every: NonZeroU64,
        /// Also compare organisms, founder lineages and field carriers inside
        /// the same periodic disk at every sampled tick (world units).
        #[arg(long, value_name = "X,Y,RADIUS")]
        region: Option<flife_cli::Disk>,
    },
    /// Run an experiment specification's conditions over its discovery
    /// and held-out seeds into an experiment directory, cataloging every
    /// run, and write its report. Continues the experiment the directory
    /// already holds.
    Experiment {
        /// The experiment specification, as TOML.
        spec: PathBuf,
        /// The experiment directory: new, empty, or holding this
        /// experiment.
        #[arg(long)]
        out: PathBuf,
        /// Threads per world's organism phases: a count or `auto`. If omitted,
        /// --parallel 1 keeps each condition's configured count; larger
        /// parallelism shares one automatic host budget (at most 16 workers).
        /// Explicit values, including `auto`, apply separately to each world.
        /// No scientific result depends on this choice.
        #[arg(long, value_parser = parse_workers)]
        cpu_workers: Option<NonZeroUsize>,
        /// Where due controllers are evaluated: `metal`, `cpu`, `torch` or
        /// `auto`.
        /// No result depends on it.
        #[arg(long, default_value = "auto")]
        controllers: ControllerChoice,
        /// Maximum concurrent independent worlds supervised under Asupersync
        /// (FL-057, plan §20.4). Without --cpu-workers, the automatic CPU budget
        /// also limits this count. An experiment-workers record reports the
        /// admitted concurrency. Default `1`; scientific results are unchanged.
        #[arg(long, default_value = "1")]
        parallel: NonZeroUsize,
        /// Shared byte allowance for concurrent worlds. Each slot reserves
        /// the largest pending condition's execution.maximum_total_bytes;
        /// concurrency is reduced to fit, or refused if one world cannot fit.
        /// Bounds declared world reservations, not total process resident memory.
        #[arg(long, value_name = "BYTES")]
        memory_budget_bytes: Option<NonZeroU64>,
        /// Run only deterministic shard `K/N` (`1 <= K <= N`) of the planned
        /// jobs so independent machines execute disjoint slices (FL-057).
        #[arg(long)]
        shard: Option<ShardSpec>,
        /// Which ensemble stage to run: `all` (default), `discovery`, or
        /// `held-out` (for two-stage `[select]` multi-machine sharding).
        #[arg(long, default_value = "all")]
        stage: EnsembleStage,
        /// Verify and import completed shard directories before running or
        /// reporting (repeatable; refuses mismatched experiments or tampered
        /// records).
        #[arg(long = "import", value_name = "DIR")]
        imports: Vec<PathBuf>,
        /// Assemble `report.json` strictly from already-cataloged and imported
        /// runs without executing missing jobs (refuses if any run is missing).
        #[arg(long)]
        report_only: bool,
        /// Keep each completed world's final checkpoint in a normal run
        /// directory for inspect, resume, branch, render and discover. Paths
        /// are printed as experiment-world records. Incomplete jobs restart
        /// from founding on retry; existing attempts are never overwritten.
        /// Requires persistence.preserve_pinned_discoveries=true in every
        /// condition so later continuation keeps the experiment checkpoint.
        #[arg(long)]
        retain_worlds: bool,
        #[command(flatten)]
        features: FeatureFlags,
    },
    /// Analyze experiment directories together, read-only: each condition's
    /// paired differences from the control pooled across the experiments
    /// that ran it, with the experiment report's statistics, beside each
    /// experiment's own. One `frankenlife.analysis.v1` record. Refused
    /// (exit 2) unless the experiments share their base configuration,
    /// ticks, metrics interval, measures and control, define each shared
    /// condition alike, keep each seed in one split, and pool each seed
    /// once.
    Analyze {
        /// Two or more experiment directories `flife experiment` made.
        #[arg(required = true, num_args = 2..)]
        experiments: Vec<PathBuf>,
    },
    /// Stream paired metric trajectories from one experiment directory,
    /// read-only, as versioned NDJSON. Verifies recorded artifacts first;
    /// aligns actual committed ticks without interpolation or rerunning worlds.
    Trajectories {
        /// The experiment directory that `flife experiment` created.
        directory: PathBuf,
        /// Select measures in output order; repeat or separate names with commas.
        /// Defaults to population, field_energy, organism_energy, live_lineages,
        /// and lineage_entropy. Complete carrier choices are nutrient_energy
        /// and trail_energy (undefined when unavailable). Sampled choices include mean_speed,
        /// moving_fraction, occupied_fraction, organism_morisita,
        /// organism_morans_i, field_gini, field_morans_i, and
        /// field_top_decile_share. Experiments recorded with regional_metrics
        /// also support region_live, region_lineages_alive, region_cells,
        /// region_organism_energy, region_field_energy, region_nutrient_energy,
        /// region_trail_energy, and region_total_energy in their declared disk.
        /// Cumulative choices sum recorded windows from tick zero: cumulative_births,
        /// cumulative_deaths, cumulative_attempted_births, cumulative_refused_births,
        /// cumulative_emission_paid, cumulative_uptake_granted, cumulative_injected,
        /// cumulative_removed, and cumulative_dissipated. These are totals, not rates.
        #[arg(long = "measure", value_name = "NAME", value_delimiter = ',')]
        measures: Vec<String>,
        /// Include exact control/treatment values and differences for every
        /// declared seed, alongside the summary. Missing observations remain
        /// distinct from recorded undefined measures; one-sided values are kept.
        #[arg(long)]
        per_seed: bool,
    },
    /// Print a run directory's committed state at an exact historical tick
    /// as NDJSON: a header, every live organism in identity order, with
    /// `--field` the field's energy plane, with `--weights` an organism's
    /// whole controller, and with `--diagnostics` read-only V2 tissue
    /// geometry and `so2-motor` neural-agency diagnostics.
    Inspect {
        /// The run directory.
        run_dir: PathBuf,
        /// An exact committed tick, replayed from retained checkpoints and
        /// command history; the newest checkpoint that restores if omitted.
        #[arg(long)]
        at: Option<u64>,
        /// Print rows only for these live organism IDs, once per ID in
        /// ascending order. The header always describes the whole world.
        #[arg(long = "organism", value_name = "ID", conflicts_with = "summary")]
        organisms: Vec<u64>,
        /// Omit organism rows. May be combined with --field, --weights,
        /// --ancestry or --diagnostics.
        #[arg(long)]
        summary: bool,
        /// Also print the field's energy plane, row-major.
        #[arg(long)]
        field: bool,
        /// Measure counts and energy in a periodic disk at the inspected
        /// tick. With --summary only the header and requested details print.
        #[arg(long, value_name = "X,Y,RADIUS")]
        region: Option<flife_cli::Disk>,
        /// Also print this organism's whole controller: each layer's
        /// weights and biases as stored. Repeatable; printed in the order
        /// given.
        #[arg(long = "weights", value_name = "ORGANISM")]
        weights: Vec<u64>,
        /// Report retained descendants and ancestor paths for this live
        /// organism. Repeatable, up to 256 requests; requires saved ancestry
        /// from Studio or --trace-ancestry. Reports when tracing began.
        #[arg(long = "ancestry", value_name = "ORGANISM")]
        ancestry: Vec<u64>,
        /// Also print read-only `V2-10` / `V2-17` periodic tissue geometry
        /// and `so2-motor` neural-agency diagnostics from the restored world.
        #[arg(long)]
        diagnostics: bool,
        /// Override body diameter `D` (world units) for periodic geometry
        /// diagnostics (defaults to `[contact] diameter` when configured).
        #[arg(long, value_name = "WORLD_UNITS", requires = "diagnostics")]
        diameter: Option<f64>,
    },
    /// List accepted commands, original payloads and terminal outcomes from
    /// a run's recovered checkpoint and journal, without advancing the run.
    Commands {
        /// The run directory.
        run_dir: PathBuf,
        /// Select an accepted identity; repeatable. Unknown identities fail.
        #[arg(long = "id", value_name = "ID")]
        ids: Vec<u64>,
        /// Show only unfinished commands, including sealed commands.
        #[arg(long)]
        pending: bool,
    },
    /// Save a discovery (plan §14.5) of a run directory's checkpoint into a
    /// new bundle directory: `discovery.json` (source reference,
    /// selection, presentation, description), `thumbnail.png`, the
    /// full-world export `world/`, a run directory `flife resume`
    /// continues, and for a region the local transplant package `package/`,
    /// which `flife transplant` grafts. The run's store pins the checkpoint
    /// against retention.
    Discover {
        /// The run directory.
        run_dir: PathBuf,
        /// The new (or empty) bundle directory.
        out: PathBuf,
        /// The committed tick of the checkpoint; the newest that restores
        /// if omitted.
        #[arg(long)]
        at: Option<u64>,
        /// The discovery's name, part of its identity; the bundle
        /// directory's name if omitted.
        #[arg(long)]
        name: Option<String>,
        /// What the discovery is.
        #[arg(long, default_value = "")]
        description: String,
        /// Select the organisms and field cells within RADIUS world units
        /// of (X, Y); the thumbnail frames them.
        #[arg(long, value_name = "X,Y,RADIUS", conflicts_with = "lineage")]
        region: Option<flife_cli::Disk>,
        /// Select one founder lineage's live organisms.
        #[arg(long, value_name = "LINEAGE")]
        lineage: Option<u64>,
        /// Thumbnail width in pixels.
        #[arg(long, default_value_t = 640)]
        width: u32,
        /// Thumbnail height in pixels.
        #[arg(long, default_value_t = 360)]
        height: u32,
        /// Leave the full-world export out.
        #[arg(long)]
        no_world: bool,
        /// Leave a region's local transplant package out.
        #[arg(long)]
        no_package: bool,
        /// Threads for FrankenManim's CPU renderer: a count or `auto`.
        #[arg(long, default_value = "auto", value_parser = parse_workers)]
        render_threads: NonZeroUsize,
        /// What the organisms' colour means, as for `flife render`; the
        /// default is the configuration's `[presentation] color_mapping`.
        #[arg(long)]
        color: Option<ColorMapping>,
        /// `glow` (the default), `raw`, or `sphere`: raw with each organism lit as a sphere.
        #[arg(long, default_value = "glow")]
        look: Look,
        /// Draw organism density per screen bin instead of dots.
        #[arg(long)]
        density: bool,
        /// Leave the energy field out.
        #[arg(long)]
        no_field: bool,
        /// What the field's colour means, as for `flife render`.
        #[arg(long, default_value = "energy")]
        field_mapping: FieldMapping,
        /// `power-loss` (the default) flushes the export, the pin and the
        /// bundle's files to stable storage; `process-crash` relies on
        /// atomic renames.
        #[arg(long, default_value = "power-loss", value_parser = parse_durability)]
        checkpoint_durability: StoreDurability,
    },
    /// Graft a discovery's local transplant package into a host world as it
    /// is founded, into a new run directory whose founding checkpoint is the
    /// grafted world. Continue it with `flife resume`.
    Transplant {
        /// The package directory (a discovery bundle's `package/`).
        package: PathBuf,
        /// The new (or empty) run directory.
        run_dir: PathBuf,
        /// The host's configuration or preset, as TOML: the run's.
        #[arg(long)]
        config: PathBuf,
        /// Where the package's disk centre goes in the host, in world
        /// units; snapped to the nearest whole-cell move.
        #[arg(long, value_name = "X,Y", value_parser = parse_position)]
        at: [f64; 2],
        /// Transfer the whole colony (whole), only its organisms (organisms),
        /// or only its surrounding field (field). The other host component
        /// is preserved, allowing controlled tests of environmental dependence.
        #[arg(long, default_value = "whole", value_name = "COMPONENTS", value_parser = parse_graft_contents)]
        contents: flife_cli::GraftContents,
        /// The transplant's name, part of its identity; the new directory's
        /// name if omitted.
        #[arg(long)]
        name: Option<String>,
        /// `power-loss` (the default) flushes the founding checkpoint and
        /// `transplant.json` to stable storage; `process-crash` relies on
        /// atomic renames.
        #[arg(long, default_value = "power-loss", value_parser = parse_durability)]
        checkpoint_durability: StoreDurability,
        #[command(flatten)]
        features: FeatureFlags,
    },
    /// Run a configuration headlessly and render it to PNG frames (and
    /// optionally an MP4) through the Studio's FrankenManim view; or, with
    /// --run-dir, continue a run directory (a run, branch or transplant)
    /// from where `flife resume` would or from --at, writing nothing to it.
    Render {
        /// The configuration or preset, as TOML.
        #[arg(required_unless_present = "run_dir", conflicts_with = "run_dir")]
        config: Option<PathBuf>,
        /// A run directory to render from its newest restorable checkpoint
        /// and journal, or from --at, with commands applying at their ticks.
        #[arg(long)]
        run_dir: Option<PathBuf>,
        /// Start at this exact committed tick of the run, reconstructing
        /// it from an earlier checkpoint and its recorded commands.
        #[arg(
            long,
            value_name = "TICK",
            requires = "run_dir",
            conflicts_with = "config"
        )]
        at: Option<u64>,
        /// Ticks to run after the first frame.
        #[arg(long, default_value_t = 1280)]
        ticks: u64,
        /// Draw a frame every this many ticks.
        #[arg(long, default_value_t = 4)]
        every: u64,
        /// Frame width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Frame height in pixels.
        #[arg(long, default_value_t = 1280)]
        height: u32,
        /// The directory for the PNG frames.
        #[arg(long)]
        out: PathBuf,
        /// Threads for the world: a count or `auto`.
        #[arg(long, default_value = "auto", value_parser = parse_workers)]
        cpu_workers: NonZeroUsize,
        /// Where due controllers are evaluated: `metal`, `cpu`, `torch`, or
        /// `auto` (Metal at most 16 CPU workers, else `torch` at most 64 on
        /// Apple silicon (4 elsewhere) or, there, from 25,000 organisms). No
        /// result depends on it.
        #[arg(long, default_value = "auto")]
        controllers: ControllerChoice,
        /// Threads for FrankenManim's CPU renderer: a count or `auto`.
        #[arg(long, default_value = "auto", value_parser = parse_workers)]
        render_threads: NonZeroUsize,
        /// Encode the frames into this MP4 with ffmpeg.
        #[arg(long)]
        video: Option<PathBuf>,
        /// Publish a hash-verified recording for the offline browser viewer.
        /// --out must name a new directory.
        #[arg(long)]
        recording: bool,
        /// Playback frames per second for the video or recording.
        #[arg(long, default_value_t = 30)]
        fps: u32,
        /// What the organisms' colour means: `lineage`, `energy`,
        /// `generation`, `motion`, `topology`, `affinity`, `lineage-energy`,
        /// `cell-state` or `polarity` (or a registered name such as
        /// `founder-lineage-v1`, `cell-state-v1` or `polarity-v1`). The
        /// default is the configuration's `[presentation] color_mapping`.
        #[arg(long)]
        color: Option<ColorMapping>,
        /// `glow` (the default), `raw`: no halos and a linear grey field, or `sphere`: raw with
        /// each organism lit as a sphere at its body size.
        #[arg(long, default_value = "glow")]
        look: Look,
        /// Draw organism density per screen bin instead of dots.
        #[arg(long)]
        density: bool,
        /// Leave the energy field out.
        #[arg(long)]
        no_field: bool,
        /// What the field's colour means: `energy` (the default),
        /// `composition`, its mean chemical composition coloured as the
        /// affinity mapping colours organisms, `component-C`, moment
        /// channel C (0 to 31) per unit energy from blue (-1) to red (+1)
        /// (the previous two as bright as its energy), `trail-carrier`,
        /// Carrier-1 slow trail energy density (`dual-carrier-trails`), or
        /// `vascular-conductance`, mean vascular edge conductance
        /// (`vascular-field`).
        #[arg(long, default_value = "energy")]
        field_mapping: FieldMapping,
        /// A camera path, as JSON: `{"keys": [{"tick", "center": [x, y],
        /// "zoom"}, …]}`, eased between keys, held before the first and
        /// after the last. Presentation only.
        #[arg(long)]
        camera: Option<PathBuf>,
        #[command(flatten)]
        features: FeatureFlags,
    },
}

#[derive(Debug, clap::Args)]
struct CheckpointFlags {
    /// With a run directory, publish a checkpoint at every multiple of
    /// this tick and at the end; 0 for only the end. The default is the
    /// configuration's `[persistence]
    /// checkpoint_interval_simulation_seconds`.
    #[arg(long)]
    checkpoint_every: Option<u64>,
    /// `power-loss` (the default) flushes each checkpoint to stable storage
    /// before publishing it; `process-crash` relies on atomic renames.
    #[arg(long, default_value = "power-loss", value_parser = parse_durability)]
    checkpoint_durability: StoreDurability,
    /// `pause-and-stream` waits while each checkpoint streams into the
    /// store a page at a time; `bounded-background` steps on while a
    /// writer drains at most `--checkpoint-retained-bytes` of its pages.
    /// The default is the configuration's `[persistence] checkpoint_mode`.
    /// No result depends on it.
    #[arg(long, value_parser = parse_mode)]
    checkpoint_mode: Option<CheckpointMode>,
    /// The most page bytes a `bounded-background` checkpoint retains. The
    /// default is the configuration's `[execution]
    /// checkpoint_retained_bytes`.
    #[arg(long)]
    checkpoint_retained_bytes: Option<u64>,
}

#[derive(Serialize)]
struct ErrorRecord<'a> {
    schema: &'static str,
    kind: &'a str,
    detail: String,
}

/// Extract `--disable`, `--enable`, and `--v1-compat` in exact command-line
/// order so chains like `--disable all-v2 --enable so2-motor` apply cleanly.
/// Returns an empty list on subcommands that do not define feature flags.
fn ordered_overrides(matches: &clap::ArgMatches) -> Vec<FeatureOverride> {
    let mut entries: Vec<(usize, FeatureOverride)> = Vec::new();
    if let Ok(Some(values)) = matches.try_get_many::<String>("disable")
        && let Some(indices) = matches.indices_of("disable")
    {
        for (idx, value) in indices.zip(values) {
            entries.push((idx, FeatureOverride::Disable(value.clone())));
        }
    }
    if let Ok(Some(values)) = matches.try_get_many::<String>("enable")
        && let Some(indices) = matches.indices_of("enable")
    {
        for (idx, value) in indices.zip(values) {
            entries.push((idx, FeatureOverride::Enable(value.clone())));
        }
    }
    if let Ok(Some(&count)) = matches.try_get_one::<u8>("v1_compat")
        && count > 0
        && matches.value_source("v1_compat") == Some(clap::parser::ValueSource::CommandLine)
        && let Some(indices) = matches.indices_of("v1_compat")
    {
        for idx in indices {
            entries.push((idx, FeatureOverride::V1Compat));
        }
    }
    entries.sort_by_key(|(idx, _)| *idx);
    entries.into_iter().map(|(_, item)| item).collect()
}

fn refuse_resuming_toggles(command_name: &str) -> ExitCode {
    fail(
        "incompatible_checkpoint",
        format!(
            "v2 feature toggles (--disable/--enable/--v1-compat) are refused on `{command_name}` \
             (INV-14): features are baked into the checkpoint configuration and cannot be mutated \
             on resume or replay"
        ),
    )
}

fn main() -> ExitCode {
    let matches = Cli::command().get_matches();
    let cli = match Cli::from_arg_matches(&matches) {
        Ok(cli) => cli,
        Err(error) => error.exit(),
    };
    if cli.list_features {
        if cli.command.is_some() {
            return fail(
                "usage",
                "`--list-features` cannot be combined with a subcommand".to_owned(),
            );
        }
        print(&flife_cli::list_features());
        return ExitCode::SUCCESS;
    }
    let overrides = matches
        .subcommand()
        .map_or_else(Vec::new, |(_, sub)| ordered_overrides(sub));
    let Some(command) = cli.command else {
        return fail(
            "usage",
            "a subcommand or --list-features is required".to_owned(),
        );
    };
    match command {
        Command::Validate {
            config,
            features: _,
        } => match load(&config, &overrides) {
            Ok(config) => {
                print(&Validation::of(&config));
                ExitCode::SUCCESS
            }
            Err(code) => code,
        },
        Command::Capabilities {
            config,
            ticks,
            cpu_workers,
            features: _,
        } => {
            if config.is_none() && !overrides.is_empty() {
                return fail(
                    "usage",
                    "v2 feature toggles (--disable/--enable/--v1-compat) require `--config <PATH>` \
                     on `flife capabilities`"
                        .to_owned(),
                );
            }
            capabilities(config.as_ref(), &overrides, ticks, cpu_workers)
        }
        Command::Render {
            config,
            run_dir,
            at,
            ticks,
            every,
            width,
            height,
            out,
            cpu_workers,
            controllers,
            render_threads,
            video,
            recording,
            fps,
            color,
            look,
            density,
            no_field,
            field_mapping,
            camera,
            features: _,
        } => {
            if run_dir.is_some() && !overrides.is_empty() {
                return refuse_resuming_toggles("flife render --run-dir");
            }
            render(
                (config.as_ref(), run_dir.as_ref(), at),
                &overrides,
                ticks,
                every,
                [width, height],
                out,
                (cpu_workers, controllers),
                render_threads,
                (video, camera),
                recording,
                fps,
                (
                    color,
                    Style {
                        look,
                        particles: if density {
                            Particles::Density
                        } else {
                            Particles::Points
                        },
                        field: !no_field,
                        field_mapping,
                        ..Style::default()
                    },
                ),
            )
        }
        Command::Run {
            config,
            ticks,
            wall_seconds,
            every,
            metrics_every,
            trace_ancestry,
            cpu_workers,
            controllers,
            run_dir,
            checkpoints,
            injections,
            materials,
            removals,
            introductions,
            regions,
            features: _,
        } => {
            let config = match load(&config, &overrides) {
                Ok(config) => config,
                Err(code) => return code,
            };
            let persistence = run_dir.map(|run_dir| {
                let defaults = Persistence::new(run_dir, &config);
                Persistence {
                    checkpoint_every: checkpoints
                        .checkpoint_every
                        .unwrap_or(defaults.checkpoint_every),
                    durability: checkpoints.checkpoint_durability,
                    mode: checkpoints.checkpoint_mode.unwrap_or(defaults.mode),
                    retained_bytes: checkpoints
                        .checkpoint_retained_bytes
                        .unwrap_or(defaults.retained_bytes),
                    ..defaults
                }
            });
            let options = RunOptions {
                ticks,
                every,
                cpu_workers,
                controllers,
                metrics_every,
                trace_ancestry,
            };
            let scheduled = regions.commands(&injections, &materials, &removals, &introductions);
            exit(match (wall_seconds, persistence) {
                (Some(seconds), Some(persistence)) => run_with_signal_cancel(|token| {
                    flife_cli::run_for_wall_seconds(
                        &config,
                        options,
                        &scheduled,
                        Some(&persistence),
                        seconds,
                        Some(token),
                        print,
                    )
                }),
                (Some(seconds), None) => flife_cli::run_for_wall_seconds(
                    &config, options, &scheduled, None, seconds, None, print,
                ),
                (None, Some(persistence)) => run_with_signal_cancel(|token| {
                    flife_cli::run_saved_interruptibly(
                        &config,
                        options,
                        &scheduled,
                        &persistence,
                        token,
                        print,
                    )
                }),
                (None, None) => flife_cli::run_with(&config, options, &scheduled, None, print),
            })
        }
        Command::Branch {
            parent,
            run_dir,
            at,
            name,
            config,
            injections,
            materials,
            removals,
            introductions,
            regions,
            checkpoint_durability,
        } => {
            let config = match config.as_ref().map(|path| load(path, &[])).transpose() {
                Ok(config) => config,
                Err(code) => return code,
            };
            match flife_cli::branch_with_config(
                &parent,
                &run_dir,
                &BranchOptions {
                    at,
                    name,
                    commands: regions.commands(&injections, &materials, &removals, &introductions),
                    durability: checkpoint_durability,
                },
                config.as_ref(),
            ) {
                Ok(record) => {
                    print(&record);
                    ExitCode::SUCCESS
                }
                Err(error) => fail(error.kind(), error.to_string()),
            }
        }
        Command::Compare {
            control,
            treatment,
            at,
            until,
            every,
            region,
        } => match flife_cli::compare_with_region(
            &control,
            &treatment,
            &CompareOptions { at, until, every },
            region,
        ) {
            Ok(comparison) => {
                print(&comparison);
                ExitCode::SUCCESS
            }
            Err(error) => fail(error.kind(), error.to_string()),
        },
        Command::Discover {
            run_dir,
            out,
            at,
            name,
            description,
            region,
            lineage,
            width,
            height,
            no_world,
            no_package,
            render_threads,
            color,
            look,
            density,
            no_field,
            field_mapping,
            checkpoint_durability,
        } => {
            let config = match flife_cli::persist::read_config(&run_dir) {
                Ok(config) => config,
                Err(error) => return fail(error.kind(), error.to_string()),
            };
            let mapping = match flife_cli::resolve_color_mapping(&config, color) {
                Ok(mapping) => mapping,
                Err(error) => return fail(error.kind(), error.to_string()),
            };
            if let Err(error) = flife_cli::validate_v2_visual_style(&config, mapping, field_mapping)
            {
                return fail(error.kind(), error.to_string());
            }
            let selection = match (region, lineage) {
                (Some(disk), _) => Selection::Region(disk),
                (None, Some(lineage)) => Selection::Lineage(lineage),
                (None, None) => Selection::World,
            };
            let options = DiscoverOptions {
                at,
                name,
                description,
                selection,
                size: [width, height],
                style: Style {
                    mapping,
                    look,
                    particles: if density {
                        Particles::Density
                    } else {
                        Particles::Points
                    },
                    field: !no_field,
                    field_mapping,
                },
                render_threads,
                full_world: !no_world,
                package: !no_package,
                durability: checkpoint_durability,
            };
            match flife_cli::discover(&run_dir, &out, &options) {
                Ok(discovery) => {
                    print(&DiscoverRecord {
                        record: "discovery",
                        discovery: &discovery,
                    });
                    ExitCode::SUCCESS
                }
                Err(error) => fail(error.kind(), error.to_string()),
            }
        }
        Command::Transplant {
            package,
            run_dir,
            config,
            at,
            contents,
            name,
            checkpoint_durability,
            features: _,
        } => {
            let host = match load(&config, &overrides) {
                Ok(host) => host,
                Err(code) => return code,
            };
            match flife_cli::transplant(
                &package,
                &host,
                &run_dir,
                &TransplantOptions {
                    at,
                    contents,
                    name,
                    durability: checkpoint_durability,
                },
            ) {
                Ok(record) => {
                    print(&record);
                    ExitCode::SUCCESS
                }
                Err(error) => fail(error.kind(), error.to_string()),
            }
        }
        Command::Commands {
            run_dir,
            ids,
            pending,
        } => match flife_cli::commands(&run_dir, &flife_cli::CommandsOptions { ids, pending }) {
            Ok(listing) => {
                print(&listing);
                ExitCode::SUCCESS
            }
            Err(error) => fail(error.kind(), error.to_string()),
        },
        Command::Inspect {
            run_dir,
            at,
            organisms,
            summary,
            field,
            region,
            weights,
            ancestry,
            diagnostics,
            diameter,
        } => match flife_cli::inspect::inspect_with_region(
            &run_dir,
            InspectOptions {
                at,
                organisms: (summary || !organisms.is_empty()).then_some(organisms),
                field,
                weights,
                ancestry,
                diagnostics,
                diameter,
            },
            region,
        ) {
            Ok(inspection) => {
                print(&inspection.inspected);
                for organism in &inspection.organisms {
                    print(organism);
                }
                if let Some(field) = &inspection.field {
                    print(field);
                }
                for controller in &inspection.weights {
                    print(controller);
                }
                for ancestry in &inspection.ancestry {
                    print(ancestry);
                }
                if let Some(diagnostics) = &inspection.diagnostics {
                    print(diagnostics);
                }
                ExitCode::SUCCESS
            }
            Err(error) => fail(error.kind(), error.to_string()),
        },
        Command::Experiment {
            spec,
            out,
            cpu_workers,
            controllers,
            parallel,
            memory_budget_bytes,
            shard,
            stage,
            imports,
            report_only,
            retain_worlds,
            features: _,
        } => {
            let experiment = match Experiment::load_with_overrides(&spec, &overrides) {
                Ok(experiment) => experiment,
                Err(error) => return fail(error.kind(), error.to_string()),
            };
            let outcome = run_with_signal_cancel(|cancel| {
                flife_cli::run_ensemble(
                    &experiment,
                    &out,
                    &EnsembleOptions {
                        cpu_workers,
                        controllers,
                        parallel,
                        memory_budget_bytes,
                        shard,
                        stage,
                        imports,
                        report_only,
                        retain_worlds,
                        cancel: Some(cancel),
                    },
                    print,
                )
            });
            match outcome {
                Ok(EnsembleOutcome::Complete(_) | EnsembleOutcome::Partial { .. }) => {
                    ExitCode::SUCCESS
                }
                Ok(EnsembleOutcome::Cancelled { .. }) => ExitCode::from(1),
                Err(error) => fail(error.kind(), error.to_string()),
            }
        }
        Command::Analyze { experiments } => {
            let directories: Vec<&std::path::Path> =
                experiments.iter().map(PathBuf::as_path).collect();
            match flife_cli::analyze(&directories) {
                Ok(analysis) => {
                    print(&analysis);
                    ExitCode::SUCCESS
                }
                Err(error) => fail(error.kind(), error.to_string()),
            }
        }
        Command::Trajectories {
            directory,
            measures,
            per_seed,
        } => {
            let mut output = std::io::stdout().lock();
            let result = flife_cli::trajectories::trajectories_with_options(
                &directory,
                &flife_cli::trajectories::TrajectoryOptions { measures, per_seed },
                |record| write_trajectory_record(&mut output, record),
            )
            .and_then(|()| output.flush().map_err(trajectory_output_error));
            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => fail(error.kind(), error.to_string()),
            }
        }
        Command::Resume {
            run_dir,
            until,
            wall_seconds,
            every,
            metrics_every,
            trace_ancestry,
            cpu_workers,
            controllers,
            checkpoints,
            commands,
            refused_features,
        } => {
            if refused_features.any() {
                return refuse_resuming_toggles("flife resume");
            }
            let horizon = match (until, wall_seconds) {
                (Some(tick), None) => Until::Tick(tick),
                (None, Some(seconds)) => Until::WallSeconds(seconds),
                _ => {
                    return fail(
                        "invalid_config",
                        "choose --until or --wall-seconds".to_owned(),
                    );
                }
            };
            exit(run_with_signal_cancel(|token| {
                flife_cli::resume_with_interrupt(
                    &run_dir,
                    &ResumeOptions {
                        until: horizon,
                        every,
                        cpu_workers,
                        controllers,
                        checkpoint_every: checkpoints.checkpoint_every,
                        durability: checkpoints.checkpoint_durability,
                        checkpoint_mode: checkpoints.checkpoint_mode,
                        retained_bytes: checkpoints.checkpoint_retained_bytes,
                        metrics_every,
                        trace_ancestry,
                    },
                    &commands.commands(),
                    Some(token),
                    print,
                )
            }))
        }
        Command::Step {
            run_dir,
            ticks,
            every,
            metrics_every,
            trace_ancestry,
            cpu_workers,
            controllers,
            checkpoints,
            commands,
            refused_features,
        } => {
            if refused_features.any() {
                return refuse_resuming_toggles("flife step");
            }
            exit(run_with_signal_cancel(|token| {
                flife_cli::resume_with_interrupt(
                    &run_dir,
                    &ResumeOptions {
                        until: NonZeroU64::new(ticks).map_or(Until::Current, Until::Past),
                        every,
                        cpu_workers,
                        controllers,
                        checkpoint_every: checkpoints.checkpoint_every,
                        durability: checkpoints.checkpoint_durability,
                        checkpoint_mode: checkpoints.checkpoint_mode,
                        retained_bytes: checkpoints.checkpoint_retained_bytes,
                        metrics_every,
                        trace_ancestry,
                    },
                    &commands.commands(),
                    Some(token),
                    print,
                )
            }))
        }
    }
}

/// 0 for a run that reached its tick, 1 for one that stopped early, 2 (and
/// an error record) for one refused.
fn exit(finished: Result<flife_cli::Finished, flife_core::CoreError>) -> ExitCode {
    match finished {
        Ok(finished) if matches!(finished.stop, Stop::Reached | Stop::WallElapsed { .. }) => {
            ExitCode::SUCCESS
        }
        Ok(_) => ExitCode::from(1),
        Err(error) => fail(error.kind(), error.to_string()),
    }
}

/// A checkpoint durability profile by name.
fn parse_mode(text: &str) -> Result<CheckpointMode, String> {
    [
        CheckpointMode::PauseAndStream,
        CheckpointMode::BoundedBackground,
    ]
    .into_iter()
    .find(|mode| mode.name() == text)
    .ok_or_else(|| format!("`{text}` is not `pause-and-stream` or `bounded-background`"))
}

/// Which colony components to transfer into a founding host.
fn parse_graft_contents(text: &str) -> Result<flife_cli::GraftContents, String> {
    match text {
        "whole" => Ok(flife_cli::GraftContents::Whole),
        "organisms" => Ok(flife_cli::GraftContents::Organisms),
        "field" => Ok(flife_cli::GraftContents::Field),
        _ => Err("expected whole, organisms or field".into()),
    }
}

/// A world position, `X,Y`.
fn parse_position(text: &str) -> Result<[f64; 2], String> {
    let parts: Vec<&str> = text.split(',').map(str::trim).collect();
    let [x, y] = parts.as_slice() else {
        return Err(format!("`{text}` is not X,Y"));
    };
    let value = |part: &str| {
        part.parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
            .ok_or_else(|| format!("`{part}` in `{text}` is not a finite number"))
    };
    Ok([value(x)?, value(y)?])
}

fn parse_durability(text: &str) -> Result<StoreDurability, String> {
    [StoreDurability::PowerLoss, StoreDurability::ProcessCrash]
        .into_iter()
        .find(|durability| durability.name() == text)
        .ok_or_else(|| format!("`{text}` is not `power-loss` or `process-crash`"))
}

/// A worker count, or `auto`.
fn parse_workers(text: &str) -> Result<NonZeroUsize, String> {
    if text == "auto" {
        return Ok(flife_cli::auto_workers());
    }
    text.parse()
        .map_err(|_| format!("`{text}` is not a positive worker count or `auto`"))
}

#[expect(clippy::too_many_arguments, reason = "one argument per flag")]
/// Render a configuration, or with a run directory that run (its
/// configuration read from it for the default colour): 2 when the
/// configuration cannot be read or is invalid, 1 when the render fails.
fn render(
    (config, run_dir, at): (Option<&PathBuf>, Option<&PathBuf>, Option<u64>),
    overrides: &[FeatureOverride],
    ticks: u64,
    every: u64,
    size: [u32; 2],
    out: PathBuf,
    (cpu_workers, controllers): (NonZeroUsize, ControllerChoice),
    render_threads: NonZeroUsize,
    (video, camera): (Option<PathBuf>, Option<PathBuf>),
    recording: bool,
    fps: u32,
    (color, style): (Option<ColorMapping>, Style),
) -> ExitCode {
    let camera = match camera {
        Some(path) => match std::fs::read_to_string(&path)
            .map_err(|error| format!("{}: {error}", path.display()))
            .and_then(|text| flife_cli::CameraPath::from_json(&text).map_err(|e| e.to_string()))
        {
            Ok(camera) => Some(camera),
            Err(error) => return fail("usage", format!("--camera: {error}")),
        },
        None => None,
    };
    let config = match (run_dir, config) {
        (Some(run_dir), _) => match flife_cli::persist::read_config(run_dir) {
            Ok(config) => config,
            Err(error) => return fail(error.kind(), error.to_string()),
        },
        (None, Some(config)) => match load(config, overrides) {
            Ok(config) => config,
            Err(code) => return code,
        },
        (None, None) => return fail("usage", "a configuration or --run-dir".to_owned()),
    };
    let mapping = match flife_cli::resolve_color_mapping(&config, color) {
        Ok(mapping) => mapping,
        Err(error) => return fail(error.kind(), error.to_string()),
    };
    if let Err(error) = flife_cli::validate_v2_visual_style(&config, mapping, style.field_mapping) {
        return fail(error.kind(), error.to_string());
    }
    let style = Style { mapping, ..style };
    let options = flife_cli::RenderOptions {
        ticks,
        every,
        size,
        out,
        cpu_workers: Some(cpu_workers),
        controllers,
        render_threads,
        video,
        recording,
        fps,
        style,
        camera,
    };
    let rendered = match (run_dir, at) {
        (Some(run_dir), Some(at)) => flife_cli::render_run_at(run_dir, at, &options, print),
        (Some(run_dir), None) => flife_cli::render_run(run_dir, &options, print),
        (None, _) => flife_cli::render(&config, &options, print),
    };
    match rendered {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            fail(error.kind(), error.to_string());
            ExitCode::from(1)
        }
    }
}

/// The capability report: 0 when every route ran as the reference did or
/// says why it could not, 1 when one disagreed or failed, 2 when the
/// reference was refused (the report printed) or nothing could be probed
/// (an error record).
fn capabilities(
    config: Option<&PathBuf>,
    overrides: &[FeatureOverride],
    ticks: u64,
    cpu_workers: Option<NonZeroUsize>,
) -> ExitCode {
    let config = match config.map(|path| load(path, overrides)).transpose() {
        Ok(config) => config,
        Err(code) => return code,
    };
    let options = flife_cli::CapabilitiesOptions { ticks, cpu_workers };
    match flife_cli::capabilities(config.as_ref(), &options) {
        Ok(report) => {
            print(&report);
            if report.defect() {
                ExitCode::from(1)
            } else if report.refused() {
                ExitCode::from(2)
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(error) => fail(error.kind(), error.to_string()),
    }
}

/// Run `f` with a [`CancelToken`] triggered cleanly by `SIGINT` or `SIGTERM`
/// via Asupersync's native signal stream (FL-057), with zero detached threads.
fn run_with_signal_cancel<T>(f: impl FnOnce(CancelToken) -> T) -> T {
    struct WakeOnDrop<'a> {
        done: &'a AtomicBool,
        wake: &'a asupersync::sync::Notify,
    }
    impl Drop for WakeOnDrop<'_> {
        fn drop(&mut self) {
            self.done.store(true, Ordering::Release);
            self.wake.notify_waiters();
        }
    }

    let cancel = CancelToken::new();
    let Ok(rt) = asupersync::runtime::RuntimeBuilder::current_thread().build() else {
        return f(cancel);
    };
    let sig_int = asupersync::signal::signal(asupersync::signal::SignalKind::interrupt()).ok();
    let sig_term = asupersync::signal::signal(asupersync::signal::SignalKind::terminate()).ok();
    if sig_int.is_none() && sig_term.is_none() {
        return f(cancel);
    }
    let done = Arc::new(AtomicBool::new(false));
    let wake = Arc::new(asupersync::sync::Notify::new());
    let cancel_w = cancel.clone();
    let done_w = Arc::clone(&done);
    let wake_w = Arc::clone(&wake);
    std::thread::scope(|scope| {
        scope.spawn(move || {
            rt.block_on(async move {
                let mut int_active = sig_int.is_some();
                let mut term_active = sig_term.is_some();
                let mut sig_int = sig_int;
                let mut sig_term = sig_term;
                let mut int_fut = std::pin::pin!(async {
                    match &mut sig_int {
                        Some(s) => s.recv().await,
                        None => None,
                    }
                });
                let mut term_fut = std::pin::pin!(async {
                    match &mut sig_term {
                        Some(s) => s.recv().await,
                        None => None,
                    }
                });
                let mut done_fut = std::pin::pin!(wake_w.notified());
                std::future::poll_fn(|cx| {
                    if done_w.load(Ordering::Acquire) {
                        return std::task::Poll::Ready(());
                    }
                    if done_fut.as_mut().poll(cx).is_ready() || done_w.load(Ordering::Acquire) {
                        return std::task::Poll::Ready(());
                    }
                    if int_active {
                        match int_fut.as_mut().poll(cx) {
                            std::task::Poll::Ready(Some(())) => {
                                cancel_w.cancel();
                                return std::task::Poll::Ready(());
                            }
                            std::task::Poll::Ready(None) => int_active = false,
                            std::task::Poll::Pending => {}
                        }
                    }
                    if term_active {
                        match term_fut.as_mut().poll(cx) {
                            std::task::Poll::Ready(Some(())) => {
                                cancel_w.cancel();
                                return std::task::Poll::Ready(());
                            }
                            std::task::Poll::Ready(None) => term_active = false,
                            std::task::Poll::Pending => {}
                        }
                    }
                    if !int_active && !term_active {
                        return std::task::Poll::Ready(());
                    }
                    std::task::Poll::Pending
                })
                .await;
            });
        });
        let _guard = WakeOnDrop {
            done: &done,
            wake: &wake,
        };
        f(cancel)
    })
}

fn load(path: &PathBuf, overrides: &[FeatureOverride]) -> Result<ValidatedConfig, ExitCode> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| fail("io", format!("{}: {error}", path.display())))?;
    ValidatedConfig::from_toml_with_overrides(&text, overrides)
        .map_err(|error| fail(error.kind(), error.to_string()))
}

/// A streamed record succeeds only after its JSON and newline were written.
fn write_trajectory_record(
    output: &mut impl Write,
    record: &impl Serialize,
) -> Result<(), CoreError> {
    serde_json::to_writer(&mut *output, record).map_err(trajectory_output_error)?;
    output.write_all(b"\n").map_err(trajectory_output_error)
}

fn trajectory_output_error(error: impl std::fmt::Display) -> CoreError {
    CoreError::StateConflict {
        operation: "write trajectory output",
        detail: error.to_string(),
    }
}

fn print(record: &impl Serialize) {
    match serde_json::to_string(record) {
        Ok(line) => {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{line}");
            let _ = out.flush();
        }
        Err(error) => {
            fail("serialization", error.to_string());
        }
    }
}

fn fail(kind: &str, detail: String) -> ExitCode {
    let record = ErrorRecord {
        schema: ERROR_SCHEMA,
        kind,
        detail,
    };
    if let Ok(line) = serde_json::to_string(&record) {
        let _ = writeln!(std::io::stderr().lock(), "{line}");
    }
    ExitCode::from(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_overrides(argv: &[&str]) -> Vec<FeatureOverride> {
        let matches = Cli::command()
            .try_get_matches_from(argv)
            .expect("valid CLI invocation");
        matches
            .subcommand()
            .map_or_else(Vec::new, |(_, sub)| ordered_overrides(sub))
    }

    #[test]
    fn experiment_world_retention_is_explicitly_opt_in() {
        for (flag, expected) in [(None, false), (Some("--retain-worlds"), true)] {
            let mut argv = vec!["flife", "experiment", "design.toml", "--out", "results"];
            if let Some(flag) = flag {
                argv.push(flag);
            }
            let parsed = Cli::try_parse_from(argv).expect("experiment command");
            assert!(matches!(
                parsed.command,
                Some(Command::Experiment { retain_worlds, .. }) if retain_worlds == expected
            ));
        }
    }

    #[test]
    fn trajectories_accepts_exactly_one_experiment_directory() {
        let parsed = Cli::try_parse_from(["flife", "trajectories", "saved-ensemble"])
            .expect("trajectory command");
        assert!(matches!(
            parsed.command,
            Some(Command::Trajectories { directory, measures, per_seed })
                if directory == PathBuf::from("saved-ensemble") && measures.is_empty() && !per_seed
        ));
        assert!(Cli::try_parse_from(["flife", "trajectories"]).is_err());
        assert!(Cli::try_parse_from(["flife", "trajectories", "first", "second"]).is_err());
        let selected = Cli::try_parse_from([
            "flife",
            "trajectories",
            "saved-ensemble",
            "--measure",
            "field_energy,mean_speed",
            "--measure",
            "field_gini",
            "--per-seed",
        ])
        .expect("repeatable and comma-delimited measures");
        let Some(Command::Trajectories {
            measures, per_seed, ..
        }) = selected.command
        else {
            panic!("trajectory command");
        };
        assert_eq!(measures, ["field_energy", "mean_speed", "field_gini"]);
        assert!(per_seed);
    }

    #[test]
    fn trajectory_output_reports_json_and_newline_write_failures() {
        let record = serde_json::json!({"record": "point"});
        let expected = b"{\"record\":\"point\"}\n";
        let mut complete = Vec::new();
        write_trajectory_record(&mut complete, &record).expect("a complete record");
        assert_eq!(complete.as_slice(), &expected[..]);
        // A fixed slice cannot grow: zero bytes refuses the JSON, while
        // exactly the JSON's length refuses its mandatory trailing newline.
        for capacity in [0, expected.len() - 1] {
            let mut storage = vec![0_u8; capacity];
            let mut limited = std::io::Cursor::new(storage.as_mut_slice());
            assert!(matches!(
                write_trajectory_record(&mut limited, &record),
                Err(CoreError::StateConflict {
                    operation: "write trajectory output",
                    ..
                })
            ));
        }
    }

    #[test]
    fn clone_and_shift_flags_preserve_existing_command_order_on_run_branch_resume_and_step() {
        for mut argv in [
            vec!["flife", "run", "config.toml"],
            vec!["flife", "branch", "parent", "child"],
            vec!["flife", "resume", "run", "--until", "20"],
            vec!["flife", "step", "run"],
        ] {
            argv.extend([
                "--remove-field-region",
                "11:trail:1,2:0.5:0.25",
                "--inject-trail-region",
                "10:1,2:0.5:2:7=-1",
                "--shift-source",
                "9:0:-4,8",
                "--clone",
                "4:1:2,3:4:1.5",
                "--inject",
                "2:0,0:1",
                "--edit-source",
                "3:0:0:0=0",
                "--clone",
                "8:9:1,1:2:3",
            ]);
            let parsed = Cli::try_parse_from(argv).expect("clone flags");
            let commands = match parsed.command {
                Some(Command::Run {
                    injections,
                    materials,
                    removals,
                    introductions,
                    regions,
                    ..
                })
                | Some(Command::Branch {
                    injections,
                    materials,
                    removals,
                    introductions,
                    regions,
                    ..
                }) => regions.commands(&injections, &materials, &removals, &introductions),
                Some(Command::Resume { commands, .. }) | Some(Command::Step { commands, .. }) => {
                    commands.commands().commands
                }
                _ => panic!("run, branch, resume or step"),
            };
            assert_eq!(commands.len(), 7);
            assert!(matches!(commands[0], ScheduledCommand::Inject(_)));
            assert!(matches!(commands[1], ScheduledCommand::EditSource(_)));
            assert!(matches!(
                commands[2],
                ScheduledCommand::IntroduceClones(CloneIntroduction {
                    donor: 1,
                    count: 4,
                    ..
                })
            ));
            assert!(matches!(
                commands[3],
                ScheduledCommand::IntroduceClones(CloneIntroduction {
                    donor: 9,
                    tick: 8,
                    ..
                })
            ));
            assert_eq!(
                commands[4],
                ScheduledCommand::ShiftSource(SourceShift {
                    tick: 9,
                    source: 0,
                    displacement: [-4.0, 8.0],
                })
            );
            assert!(matches!(
                commands[5],
                ScheduledCommand::TrailRegion(RegionTrail { tick: 10, .. })
            ));
            assert_eq!(
                commands[6],
                ScheduledCommand::RemoveFieldRegion(RegionFieldRemoval {
                    tick: 11,
                    carrier: flife_engine::FieldCarrier::Trail,
                    center: [1.0, 2.0],
                    radius: 0.5,
                    fraction: 0.25,
                })
            );
        }
    }

    #[test]
    fn historical_render_requires_a_run_directory_and_keeps_latest_as_default() {
        for at in ["0", "24"] {
            let parsed = Cli::try_parse_from([
                "flife",
                "render",
                "--run-dir",
                "run",
                "--at",
                at,
                "--out",
                "frames",
                "--recording",
            ])
            .expect("a historical run render");
            let Some(Command::Render {
                at: parsed_at,
                recording,
                ..
            }) = parsed.command
            else {
                panic!("the render command");
            };
            assert_eq!(parsed_at, at.parse().ok());
            assert!(recording);
        }
        let parsed =
            Cli::try_parse_from(["flife", "render", "--run-dir", "run", "--out", "frames"])
                .expect("a latest run render");
        assert!(matches!(
            parsed.command,
            Some(Command::Render { at: None, .. })
        ));
        for argv in [
            &["flife", "render", "--at", "24", "--out", "frames"][..],
            &[
                "flife",
                "render",
                "config.toml",
                "--at",
                "24",
                "--out",
                "frames",
            ][..],
            &[
                "flife",
                "render",
                "--run-dir",
                "run",
                "--at",
                "-1",
                "--out",
                "frames",
            ][..],
        ] {
            assert!(Cli::try_parse_from(argv).is_err(), "{argv:?}");
        }
    }

    #[test]
    fn source_edit_flags_are_repeatable_on_run_and_branch() {
        for argv in [
            &[
                "flife",
                "run",
                "config.toml",
                "--edit-source",
                "100:0:0:0=0",
                "--edit-source",
                "160:0:240:0=0.6,31=-0.8",
            ][..],
            &[
                "flife",
                "branch",
                "parent",
                "child",
                "--edit-source",
                "100:0:0:0=0",
                "--edit-source",
                "160:0:240:0=0.6,31=-0.8",
            ][..],
        ] {
            let parsed = Cli::try_parse_from(argv).expect("valid source flags");
            let edits = match parsed.command {
                Some(Command::Run { regions, .. }) | Some(Command::Branch { regions, .. }) => {
                    regions.source_edits
                }
                _ => panic!("run or branch"),
            };
            assert_eq!(edits.len(), 2);
            assert_eq!((edits[0].tick, edits[0].source), (100, 0));
            assert_eq!(edits[0].power.to_bits(), 0.0_f64.to_bits());
            assert_eq!(edits[1].tick, 160);
            assert_eq!(edits[1].direction[31].to_bits(), (-0.8_f64).to_bits());
        }
    }

    #[test]
    fn ordered_overrides_never_panics_on_any_subcommand() {
        for argv in [
            &["flife", "inspect", "run_dir"][..],
            &["flife", "branch", "parent", "child"][..],
            &["flife", "analyze", "exp_a", "exp_b"][..],
            &["flife", "discover", "run_dir", "out_dir"][..],
            &["flife", "validate", "config.toml"][..],
            &["flife", "capabilities"][..],
            &["flife", "run", "config.toml"][..],
            &["flife", "resume", "run_dir", "--until", "10"][..],
            &["flife", "step", "run_dir"][..],
            &["flife", "experiment", "spec.toml", "--out", "out_dir"][..],
            &[
                "flife",
                "transplant",
                "pkg",
                "run_dir",
                "--config",
                "host.toml",
                "--at",
                "1,2",
            ][..],
            &["flife", "render", "config.toml", "--out", "frames"][..],
        ] {
            assert!(
                parse_overrides(argv).is_empty(),
                "expected empty overrides for {argv:?}"
            );
        }
    }

    #[test]
    fn ordered_overrides_preserves_interleaved_cli_order() {
        assert_eq!(
            parse_overrides(&[
                "flife",
                "validate",
                "v2.toml",
                "--disable",
                "all-v2",
                "--enable",
                "oases",
            ]),
            vec![
                FeatureOverride::Disable("all-v2".to_owned()),
                FeatureOverride::Enable("oases".to_owned()),
            ]
        );
        assert_eq!(
            parse_overrides(&[
                "flife",
                "run",
                "v2.toml",
                "--v1-compat",
                "--enable",
                "oases",
                "--disable",
                "oases",
            ]),
            vec![
                FeatureOverride::V1Compat,
                FeatureOverride::Enable("oases".to_owned()),
                FeatureOverride::Disable("oases".to_owned()),
            ]
        );
        assert_eq!(
            parse_overrides(&[
                "flife",
                "validate",
                "v2.toml",
                "--enable",
                "oases",
                "--v1-compat"
            ]),
            vec![
                FeatureOverride::Enable("oases".to_owned()),
                FeatureOverride::V1Compat,
            ]
        );
    }

    #[test]
    fn render_help_lists_v2_color_and_field_mappings() {
        let mut command = Cli::command();
        let render = command
            .find_subcommand_mut("render")
            .expect("render subcommand exists");
        let help = render.render_long_help().to_string();
        for token in [
            "cell-state",
            "polarity",
            "trail-carrier",
            "vascular-conductance",
        ] {
            assert!(
                help.contains(token),
                "flife render --help must document `{token}`:\n{help}"
            );
        }
        for argv in [
            &[
                "flife",
                "render",
                "config.toml",
                "--out",
                "frames",
                "--color",
                "cell-state",
                "--field-mapping",
                "trail-carrier",
            ][..],
            &[
                "flife",
                "render",
                "config.toml",
                "--out",
                "frames",
                "--color",
                "polarity",
                "--field-mapping",
                "vascular-conductance",
            ][..],
        ] {
            assert!(
                Cli::command().try_get_matches_from(argv).is_ok(),
                "flife render must accept {argv:?}"
            );
        }
    }

    #[test]
    fn render_color_mapping_falls_back_on_v2_compat_and_refuses_explicit_v2_flags() {
        let bundle_a = include_str!("../../../presets/morphogenesis-tissue-v2.toml");
        let v1_toml = include_str!("../../../presets/reference-small-world.toml");
        let default_cfg = ValidatedConfig::from_toml(bundle_a).expect("Bundle A loads");
        let v1_cfg = ValidatedConfig::from_toml(v1_toml).expect("v1 preset loads");

        let default_mapping =
            flife_cli::resolve_color_mapping(&default_cfg, None).expect("Bundle A default");
        assert_eq!(default_mapping, ColorMapping::CellState);
        flife_cli::validate_v2_visual_style(&default_cfg, default_mapping, FieldMapping::Energy)
            .expect("Bundle A default cell-state mapping is valid");

        for mapping in [ColorMapping::CellState, ColorMapping::Polarity] {
            flife_cli::validate_v2_visual_style(&default_cfg, mapping, FieldMapping::Energy)
                .expect("v2 color mapping allowed when v2-visual-mappings enabled");
            assert!(matches!(
                flife_cli::validate_v2_visual_style(&v1_cfg, mapping, FieldMapping::Energy),
                Err(flife_core::CoreError::InvalidConfig(_))
            ));
        }
        for field_mapping in [
            FieldMapping::TrailCarrier,
            FieldMapping::VascularConductance,
        ] {
            flife_cli::validate_v2_visual_style(&default_cfg, ColorMapping::Lineage, field_mapping)
                .expect("v2 field overlay allowed when v2-visual-mappings enabled");
            assert!(matches!(
                flife_cli::validate_v2_visual_style(&v1_cfg, ColorMapping::Lineage, field_mapping),
                Err(flife_core::CoreError::InvalidConfig(_))
            ));
        }

        for overrides in [
            [FeatureOverride::V1Compat],
            [FeatureOverride::Disable("v2-visual-mappings".to_owned())],
        ] {
            let disabled = ValidatedConfig::from_toml_with_overrides(bundle_a, &overrides)
                .expect("v2 preset with override loads");
            let fallback = flife_cli::resolve_color_mapping(&disabled, None)
                .expect("omitted --color falls back cleanly");
            assert_eq!(fallback, ColorMapping::Lineage);
            flife_cli::validate_v2_visual_style(&disabled, fallback, FieldMapping::Energy)
                .expect("fallback lineage passes v2 visual gate");

            for mapping in [ColorMapping::CellState, ColorMapping::Polarity] {
                let explicit = flife_cli::resolve_color_mapping(&disabled, Some(mapping))
                    .expect("explicit --color preserved");
                assert_eq!(explicit, mapping);
                assert!(matches!(
                    flife_cli::validate_v2_visual_style(&disabled, explicit, FieldMapping::Energy),
                    Err(flife_core::CoreError::InvalidConfig(_))
                ));
            }
            for field_mapping in [
                FieldMapping::TrailCarrier,
                FieldMapping::VascularConductance,
            ] {
                assert!(matches!(
                    flife_cli::validate_v2_visual_style(
                        &disabled,
                        ColorMapping::Lineage,
                        field_mapping
                    ),
                    Err(flife_core::CoreError::InvalidConfig(_))
                ));
            }
        }

        // A v1 TOML file configured with a v2 colour mapping must NOT fall back silently.
        let bad_v1_toml = v1_toml.replacen(
            "color_mapping = \"founder-lineage-v1\"",
            "color_mapping = \"cell-state-v1\"",
            1,
        );
        let bad_v1 = ValidatedConfig::from_toml(&bad_v1_toml).expect("v1 toml parses");
        let configured = flife_cli::resolve_color_mapping(&bad_v1, None).expect("reads v1 mapping");
        assert_eq!(configured, ColorMapping::CellState);
        assert!(matches!(
            flife_cli::validate_v2_visual_style(&bad_v1, configured, FieldMapping::Energy),
            Err(flife_core::CoreError::InvalidConfig(_))
        ));
    }

    #[test]
    fn inspect_cli_parses_diagnostics_and_requires_diagnostics_for_diameter() {
        let mut command = Cli::command();
        let inspect = command
            .find_subcommand_mut("inspect")
            .expect("inspect subcommand exists");
        let help = inspect.render_long_help().to_string();
        assert!(help.contains("--diagnostics"), "{help}");
        assert!(help.contains("--diameter"), "{help}");

        assert!(
            Cli::command()
                .try_get_matches_from(["flife", "inspect", "run_dir", "--diagnostics"])
                .is_ok()
        );
        assert!(
            Cli::command()
                .try_get_matches_from([
                    "flife",
                    "inspect",
                    "run_dir",
                    "--diagnostics",
                    "--diameter",
                    "0.5",
                ])
                .is_ok()
        );
        assert!(
            Cli::command()
                .try_get_matches_from(["flife", "inspect", "run_dir", "--diameter", "0.5"])
                .is_err(),
            "--diameter without --diagnostics must be rejected by CLI"
        );
    }
}
