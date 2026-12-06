//! Retained experiment results are ordinary saved worlds, not regenerated
//! approximations. Default ensembles keep their existing storage and reports.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test fixtures and independent oracles"
)]

use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use flife_cli::experiment::{RUNS_DIR, RetainedWorld};
use flife_cli::{
    BranchOptions, CancelToken, CommandState, CommandsOptions, ControllerChoice,
    EXPERIMENT_CATALOG_FILE, EnsembleOptions, EnsembleOutcome, Experiment, ExperimentRecord,
    InspectOptions, Persistence, REPORT_FILE, ResumeOptions, RunOptions, STORE_DIR, Spec,
    StoreDurability, Until, branch, commands, found, import_shards, inspect, recover, resume,
    run_ensemble, run_with,
};
use flife_core::{CoreError, RunConfig, validate};
use flife_engine::Stepped;
use flife_store::{CatalogedRun, ChunkStore, ExperimentCatalog};
use serde_json::Value;

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");
const HORIZON: u64 = 8;
const ENERGY: &str = r#"
[[conditions]]
name = "pulse"
[[conditions.interventions]]
kind = "inject-energy"
tick = 3
cell = [1, 2]
amount = 7.0
"#;

fn fixture(label: &str, durability: &str, capacity: u32) -> (PathBuf, String) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "flife-retained-{label}-{}-{stamp}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&root).expect("fixture directory");
    let mut config = RunConfig::from_toml(PRESET).expect("preset");
    config.world.width = 16.0;
    config.world.height = 16.0;
    config.world.grid_width = 16;
    config.world.grid_height = 16;
    config.population.initial_count = 8;
    config.population.maximum_count = capacity;
    config.population.initial_energy = 10.0;
    config.sources.count = 2;
    config.sources.power_per_source = 12.0;
    config.sources.sigma_world_units = 1.5;
    config.reproduction.maximum_attempt_rate_per_second = 0.0;
    config.emission.maximum_fractional_rate_per_second = 0.0;
    config.costs.basal_energy_per_second = 0.0;
    config.execution.cpu_workers = 1;
    config.execution.command_durability = durability.into();
    config.persistence.retain_recent_checkpoints = 1;
    config.persistence.preserve_pinned_discoveries = true;
    (
        root,
        validate(config).expect("small ecology").canonical_toml(),
    )
}

fn experiment(base: &str, ticks: u64, protocol: &str, seeds: &[u64]) -> Experiment {
    let text = format!(
        r#"schema = "frankenlife.experiment.v1"
name = "retained-worlds"
hypothesis = "Retained states support exact follow-up experiments."
base = "base.toml"
ticks = {ticks}
metrics_every = 2
control = "control"
selection = "Every declared run is kept in the report."
[seeds]
discovery = {seeds:?}
held_out = []
[[conditions]]
name = "control"
{protocol}
"#
    );
    let spec: Spec = toml::from_str(&text).expect("specification");
    Experiment::new(spec, base).expect("resolved experiment")
}

fn options(retain_worlds: bool) -> EnsembleOptions {
    EnsembleOptions {
        cpu_workers: NonZeroUsize::new(1),
        controllers: ControllerChoice::Cpu,
        retain_worlds,
        ..EnsembleOptions::default()
    }
}

fn rows(out: &Path) -> Vec<CatalogedRun> {
    ExperimentCatalog::read(&out.join(EXPERIMENT_CATALOG_FILE))
        .expect("catalog")
        .runs()
        .expect("rows")
}

fn worlds(records: &[ExperimentRecord]) -> Vec<RetainedWorld> {
    records
        .iter()
        .filter_map(|record| match record {
            ExperimentRecord::ExperimentWorld { world, .. } => Some(world.clone()),
            _ => None,
        })
        .collect()
}

fn resume_options(until: u64) -> ResumeOptions {
    ResumeOptions {
        until: Until::Tick(until),
        every: 0,
        cpu_workers: NonZeroUsize::new(1),
        controllers: ControllerChoice::Cpu,
        checkpoint_every: Some(1),
        durability: StoreDurability::ProcessCrash,
        checkpoint_mode: None,
        retained_bytes: None,
        metrics_every: 0,
        trace_ancestry: false,
    }
}

fn run_options(ticks: u64) -> RunOptions {
    RunOptions {
        ticks,
        every: 0,
        cpu_workers: NonZeroUsize::new(1),
        controllers: ControllerChoice::Cpu,
        metrics_every: 2,
        trace_ancestry: false,
    }
}

fn manifest_world(row: &CatalogedRun) -> RetainedWorld {
    let manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
    let artifact = manifest["artifacts"]
        .as_array()
        .expect("artifacts")
        .iter()
        .find(|artifact| artifact["kind"] == "world")
        .expect("retained world");
    serde_json::from_value(artifact.clone()).expect("typed world")
}

#[test]
fn retained_worlds_preserve_reports_and_support_inspection_branching_and_continuation() {
    let (root, base) = fixture("follow-up", "volatile-in-memory", 64);
    let exp = experiment(&base, HORIZON, ENERGY, &[3, 7]);
    let ordinary = root.join("ordinary");
    let kept = root.join("kept");
    run_ensemble(&exp, &ordinary, &options(false), |_| {}).expect("ordinary ensemble");
    let mut records = Vec::new();
    let mut parallel = options(true);
    parallel.parallel = NonZeroUsize::new(2).expect("two worlds");
    run_ensemble(&exp, &kept, &parallel, |record| {
        records.push(record.clone())
    })
    .expect("retained ensemble");
    assert_eq!(
        fs::read(ordinary.join(REPORT_FILE)).expect("ordinary report"),
        fs::read(kept.join(REPORT_FILE)).expect("retained report"),
        "retention and parallelism change no scientific result"
    );
    assert!(
        fs::read_dir(ordinary.join(RUNS_DIR))
            .expect("ordinary records")
            .all(|entry| entry.expect("entry").file_type().expect("type").is_file()),
        "default ensembles create no world directories"
    );
    for row in rows(&ordinary) {
        let manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
        assert_eq!(
            manifest["artifacts"].as_array().expect("artifacts").len(),
            1
        );
    }
    assert_eq!(worlds(&records).len(), 4);
    let kept_rows = rows(&kept);
    for row in &kept_rows {
        let artifact = manifest_world(row);
        assert!(worlds(&records).contains(&artifact));
        let run_dir = kept.join(&artifact.path);
        let snapshot = inspect(&run_dir, InspectOptions::default()).expect("inspect result");
        assert_eq!(snapshot.inspected.tick, HORIZON);
        assert_eq!(snapshot.inspected.digest, artifact.world_digest);
        let restored = recover(&run_dir, |_| {}).expect("recover result");
        assert!(!restored.book.is_closed(), "retained sessions remain open");
        assert_eq!(restored.world.digest().to_hex(), artifact.world_digest);
        drop(restored);

        let condition = exp
            .conditions
            .iter()
            .position(|condition| condition.name == row.condition)
            .expect("cataloged condition");
        let mut oracle =
            found(&exp.configuration(condition, row.seed).expect("condition")).expect("oracle");
        while oracle.tick().get() < HORIZON + 4 {
            let interventions: Vec<_> = exp.conditions[condition]
                .interventions
                .iter()
                .filter(|command| command.tick() == oracle.tick().get())
                .map(flife_cli::ScheduledCommand::intervention)
                .collect();
            assert!(matches!(
                oracle.step_with(&interventions).expect("oracle step"),
                Stepped::Published(_)
            ));
        }
        let child = root.join(format!("branch-{}", row.ordinal));
        branch(
            &run_dir,
            &child,
            &BranchOptions {
                at: Some(HORIZON),
                name: Some(format!("follow-up-{}", row.ordinal)),
                commands: Vec::new(),
                durability: StoreDurability::ProcessCrash,
            },
        )
        .expect("branch saved experiment");
        let branched = resume(&child, &resume_options(HORIZON + 4), |_| {}).expect("branch runs");
        assert_eq!(branched.closed.world.digest(), oracle.digest());
        let continued = resume(&run_dir, &resume_options(HORIZON + 4), |_| {})
            .expect("retained world continues");
        assert_eq!(continued.closed.world.digest(), oracle.digest());

        // Retention keeps only one recent checkpoint, so this proves that the
        // experiment's original ending is pinned independently of its new tip.
        let original = inspect(
            &run_dir,
            InspectOptions {
                at: Some(HORIZON),
                ..InspectOptions::default()
            },
        )
        .expect("original ending remains inspectable");
        assert_eq!(original.inspected.digest, artifact.world_digest);
        let store = ChunkStore::open(run_dir.join(STORE_DIR), StoreDurability::ProcessCrash)
            .expect("store");
        assert_eq!(
            store
                .verify(artifact.checkpoint)
                .expect("original checkpoint")
                .to_hex(),
            artifact.checkpoint_sha256
        );
    }

    let before = fs::read(kept.join(REPORT_FILE)).expect("report before skip");
    let mut skipped = Vec::new();
    run_ensemble(&exp, &kept, &options(true), |record| {
        skipped.push(record.clone())
    })
    .expect("cataloged results verify against original endings");
    assert_eq!(worlds(&skipped).len(), 4);
    assert!(
        !skipped
            .iter()
            .any(|record| matches!(record, ExperimentRecord::ExperimentRun { .. }))
    );
    assert_eq!(
        fs::read(kept.join(REPORT_FILE)).expect("report after skip"),
        before
    );
    let encoded = serde_json::to_value(
        skipped
            .iter()
            .find(|record| matches!(record, ExperimentRecord::ExperimentWorld { .. }))
            .expect("discoverable result"),
    )
    .expect("machine record");
    assert_eq!(encoded["record"], "experiment-world");
    assert!(
        encoded["world"]["path"]
            .as_str()
            .expect("relative path")
            .starts_with("runs/")
    );
}

#[test]
fn capacity_paused_worlds_keep_future_interventions_in_both_durability_modes() {
    for durability in ["volatile-in-memory", "write-ahead-before-apply"] {
        let (root, base) = fixture("capacity", durability, 8);
        let mut config = RunConfig::from_toml(&base).expect("base");
        config.reproduction.maximum_attempt_rate_per_second = 1_000_000.0;
        config.reproduction.cooldown_seconds = 1.0 / 128.0;
        let base = validate(config).expect("capacity ecology").canonical_toml();
        let exp = experiment(&base, HORIZON, ENERGY, &[13]);
        let out = root.join("experiment");
        let mut emitted = Vec::new();
        run_ensemble(&exp, &out, &options(true), |record| {
            emitted.push(record.clone())
        })
        .expect("retained capacity stop");
        let row = rows(&out)
            .into_iter()
            .find(|row| row.condition == "pulse")
            .expect("pulse result");
        assert_eq!(row.status, "capacity-paused");
        let artifact = manifest_world(&row);
        assert!(worlds(&emitted).contains(&artifact));
        assert_eq!(artifact.tick, 1, "full capacity stops the first birth tick");
        let run_dir = out.join(&artifact.path);
        let pending = commands(
            &run_dir,
            &CommandsOptions {
                pending: true,
                ..CommandsOptions::default()
            },
        )
        .expect("pending interventions");
        assert_eq!(pending.commands.len(), 1);
        assert_eq!(pending.commands[0].effective_tick, 3);
        assert!(matches!(pending.commands[0].status, CommandState::Pending));
        let imported = root.join("imported");
        import_shards(&exp, &imported, std::slice::from_ref(&out)).expect("import paused worlds");
        let imported_pending = commands(
            &imported.join(&artifact.path),
            &CommandsOptions {
                pending: true,
                ..CommandsOptions::default()
            },
        )
        .expect("imported pending interventions");
        assert_eq!(imported_pending.commands, pending.commands);

        let mut oracle = found(&exp.configuration(0, 13).expect("condition")).expect("oracle");
        assert!(matches!(
            oracle.step().expect("first tick"),
            Stepped::Published(_)
        ));
        let before = oracle.digest();
        assert!(matches!(
            oracle.step().expect("birth tick"),
            Stepped::Paused(_)
        ));
        assert_eq!(oracle.digest(), before);
        assert_eq!(artifact.world_digest, before.to_hex());

        let child = root.join("capacity-branch");
        branch(
            &run_dir,
            &child,
            &BranchOptions {
                at: Some(1),
                name: Some("capacity-follow-up".into()),
                commands: Vec::new(),
                durability: StoreDurability::ProcessCrash,
            },
        )
        .expect("branch capacity result");
        let inherited =
            commands(&child, &CommandsOptions::default()).expect("inherited future pulse");
        assert_eq!(inherited.commands[0].status, CommandState::Pending);
        assert_eq!(inherited.commands[0].effective_tick, 3);
        let retried =
            resume(&run_dir, &resume_options(HORIZON), |_| {}).expect("retry paused world");
        assert_eq!(retried.closed.world.digest(), before);
        assert!(!retried.closed.book.is_closed());
        let pending_again = commands(&run_dir, &CommandsOptions::default()).expect("future pulse");
        assert_eq!(pending_again.commands[0].status, CommandState::Pending);
        reject_swapped_pending_world(&root, &out, &exp, row);
    }
}

/// A pulse and its paired control can stop at *identical* scientific state
/// before the pulse is due. Only one ending contains that future commitment.
fn reject_swapped_pending_world(
    root: &Path,
    source: &Path,
    exp: &Experiment,
    mut pulse: CatalogedRun,
) {
    let control = rows(source)
        .into_iter()
        .find(|row| row.condition == "control")
        .expect("control");
    let control_world = manifest_world(&control);
    let pulse_world = manifest_world(&pulse);
    assert_eq!(control.config_hash, pulse.config_hash);
    assert_eq!(control_world.world_digest, pulse_world.world_digest);
    assert_eq!(control_world.tick, pulse_world.tick);
    assert_ne!(
        control_world.checkpoint_sha256,
        pulse_world.checkpoint_sha256
    );

    let shard = root.join("swapped-shard");
    let runs = shard.join(RUNS_DIR);
    fs::create_dir_all(&runs).expect("shard runs");
    fs::rename(
        source.join(&control_world.path),
        shard.join(&pulse_world.path),
    )
    .expect("swap checkpoint closure");
    let records = format!("run-{:06}.ndjson", pulse.ordinal);
    fs::copy(source.join(RUNS_DIR).join(&records), runs.join(records))
        .expect("original pulse observations");
    let mut manifest: Value = serde_json::from_str(&pulse.manifest).expect("pulse manifest");
    let reference = manifest["artifacts"]
        .as_array_mut()
        .expect("artifacts")
        .iter_mut()
        .find(|item| item["kind"] == "world")
        .expect("world");
    reference["checkpoint"] = serde_json::json!(control_world.checkpoint);
    reference["checkpoint_sha256"] = serde_json::json!(control_world.checkpoint_sha256);
    pulse.manifest = serde_json::to_string(&manifest).expect("updated reference");
    let mut catalog = ExperimentCatalog::open(
        &shard.join(EXPERIMENT_CATALOG_FILE),
        &exp.identity().to_hex(),
        exp.design(),
    )
    .expect("independent shard catalog");
    catalog.record(&pulse).expect("catalog swapped closure");
    drop(catalog);
    let destination = root.join("rejected-swap");
    let error = import_shards(exp, &destination, &[shard]).expect_err("wrong pending treatment");
    assert!(
        error
            .to_string()
            .contains("command history disagrees with the intervention protocol"),
        "{error}"
    );
    assert!(rows(&destination).is_empty());
    assert_eq!(
        fs::read_dir(destination.join(RUNS_DIR))
            .expect("staging cleaned")
            .count(),
        0
    );
}

#[test]
fn an_uncataloged_attempt_is_preserved_and_retry_keeps_a_new_complete_world() {
    let (root, base) = fixture("retry", "volatile-in-memory", 64);
    let exp = experiment(&base, HORIZON, ENERGY, &[5]);
    let out = root.join("experiment");
    fs::create_dir_all(&out).expect("experiment directory");
    drop(
        ExperimentCatalog::open(
            &out.join(EXPERIMENT_CATALOG_FILE),
            &exp.identity().to_hex(),
            exp.design(),
        )
        .expect("empty matching catalog"),
    );
    // Reproduce a crash after checkpoint publication but before catalog commit.
    let first = out.join(RUNS_DIR).join("world-000001-000001");
    let config = exp.configuration(0, 5).expect("condition");
    let persistence = Persistence {
        checkpoint_every: 0,
        ..Persistence::new(&first, &config)
    };
    run_with(
        &config,
        run_options(HORIZON),
        &exp.conditions[0].interventions,
        Some(&persistence),
        |_| {},
    )
    .expect("uncataloged completed attempt");
    let original = inspect(&first, InspectOptions::default())
        .expect("old attempt")
        .inspected;
    let mut records = Vec::new();
    run_ensemble(&exp, &out, &options(true), |record| {
        records.push(record.clone())
    })
    .expect("fresh retry");
    let artifact = manifest_world(&rows(&out)[0]);
    assert!(worlds(&records).contains(&artifact));
    assert_eq!(artifact.path, "runs/world-000001-000002");
    assert_eq!(artifact.world_digest, original.digest);
    let unchanged = inspect(&first, InspectOptions::default()).expect("old attempt preserved");
    assert_eq!(unchanged.inspected, original);
    assert_eq!(
        rows(&out).len(),
        2,
        "only the completed attempt for each condition is reported"
    );
}

#[test]
fn missing_or_changed_retained_checkpoints_are_not_silently_skipped() {
    let (root, base) = fixture("verify", "volatile-in-memory", 64);
    let exp = experiment(&base, HORIZON, ENERGY, &[11]);
    let out = root.join("experiment");
    run_ensemble(&exp, &out, &options(true), |_| {}).expect("retained ensemble");
    let artifact = manifest_world(&rows(&out)[0]);
    let run_dir = out.join(&artifact.path);
    let store =
        ChunkStore::open(run_dir.join(STORE_DIR), StoreDurability::ProcessCrash).expect("store");
    let manifest = store.manifest_path(artifact.checkpoint);
    drop(store);
    fs::write(manifest, b"corrupted retained checkpoint").expect("damage fixture");
    let before = fs::read(out.join(REPORT_FILE)).expect("prior report");
    let mut report_only = options(false);
    report_only.report_only = true;
    assert!(run_ensemble(&exp, &out, &report_only, |_| {}).is_err());
    assert_eq!(
        fs::read(out.join(REPORT_FILE)).expect("prior report retained"),
        before
    );
    assert_eq!(
        rows(&out).len(),
        2,
        "a broken artifact never reruns or replaces its result"
    );

    let ordinary = root.join("ordinary");
    run_ensemble(&exp, &ordinary, &options(false), |_| {}).expect("unretained result");
    assert!(matches!(
        run_ensemble(&exp, &ordinary, &options(true), |_| {}),
        Err(CoreError::StateConflict {
            operation: "retain experiment world",
            ..
        })
    ));
    assert!(!ordinary.join(RUNS_DIR).join("world-000001-000001").exists());
}

#[test]
fn cancellation_never_catalogs_a_partial_world_and_retry_does_not_overwrite_it() {
    let (root, base) = fixture("cancel", "volatile-in-memory", 64);
    let exp = experiment(&base, 1_000_000, ENERGY, &[19]);
    let out = root.join("experiment");
    for attempt in 1..=2 {
        let attempted = out
            .join(RUNS_DIR)
            .join(format!("world-000001-{attempt:06}"));
        let cancel = CancelToken::new();
        let watcher_cancel = cancel.clone();
        let config_path = attempted.join("config.toml");
        let watcher = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(10);
            while !config_path.is_file() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            let started = config_path.is_file();
            watcher_cancel.cancel();
            started
        });
        let mut opts = options(true);
        opts.cancel = Some(cancel);
        let mut records = Vec::new();
        let outcome = run_ensemble(&exp, &out, &opts, |record| records.push(record.clone()))
            .expect("cooperatively interrupted ensemble");
        assert!(
            watcher.join().expect("cancellation observer"),
            "job really started"
        );
        assert!(matches!(
            outcome,
            EnsembleOutcome::Cancelled { cataloged: 0, .. }
        ));
        assert!(worlds(&records).is_empty());
        assert!(rows(&out).is_empty());
        assert!(!out.join(REPORT_FILE).exists());
        assert!(
            attempted.join("config.toml").is_file(),
            "partial attempt remains untouched"
        );
    }
}

#[test]
fn shard_import_preserves_the_exact_ending_and_supports_independent_continuation() {
    let (root, base) = fixture("import", "write-ahead-before-apply", 64);
    let exp = experiment(&base, HORIZON, ENERGY, &[23]);
    let source = root.join("source");
    run_ensemble(&exp, &source, &options(true), |_| {}).expect("source result");
    let pulse = rows(&source)
        .into_iter()
        .find(|row| row.condition == "pulse")
        .expect("pulse");
    let ending = manifest_world(&pulse);
    let source_tip = resume(
        &source.join(&ending.path),
        &resume_options(HORIZON + 3),
        |_| {},
    )
    .expect("advance shard beyond the experiment ending")
    .closed
    .world
    .digest();
    let history_tick = HORIZON - 1;
    let historical = || InspectOptions {
        at: Some(history_tick),
        ..InspectOptions::default()
    };
    let source_history = inspect(&source.join(&ending.path), historical()).expect("donor history");
    let donor_temporary = source
        .join(&ending.path)
        .join(STORE_DIR)
        .join("tmp/import-sentinel");
    fs::write(&donor_temporary, b"pending donor cleanup").expect("donor temporary");
    let destination = root.join("destination");
    let shards = std::slice::from_ref(&source);
    // A distributed worker can expose completed results read-only. Keep the
    // source run directory, its database and its lock file unwritable.
    #[cfg(unix)]
    let original_permissions = {
        use std::os::unix::fs::PermissionsExt;
        let source_run = source.join(&ending.path);
        [
            source_run.clone(),
            source_run.join("catalog.db"),
            source_run.join(STORE_DIR).join("lock"),
        ]
        .map(|path| {
            let metadata = fs::metadata(&path).expect("donor permissions");
            let permissions = metadata.permissions();
            let mode = permissions.mode() & !0o222;
            fs::set_permissions(&path, fs::Permissions::from_mode(mode)).expect("read-only donor");
            (path, permissions)
        })
    };
    let imported = import_shards(&exp, &destination, shards);
    #[cfg(unix)]
    for (path, permissions) in original_permissions {
        fs::set_permissions(path, permissions).expect("restore fixture permissions");
    }
    assert_eq!(imported.expect("import from read-only donor").imported, 2);
    assert!(
        donor_temporary.is_file(),
        "import leaves donor recovery work untouched"
    );
    assert_eq!(rows(&source), rows(&destination));
    let local = destination.join(&ending.path);
    let earlier = inspect(&local, historical()).expect("replay before the imported checkpoint");
    assert_eq!(earlier.inspected.digest, source_history.inspected.digest);
    let at = inspect(&local, InspectOptions::default()).expect("inspect exact imported ending");
    assert_eq!(at.inspected.digest, ending.world_digest);
    assert_eq!(at.inspected.tick, HORIZON);
    let outcomes = commands(&local, &CommandsOptions::default()).expect("imported command closure");
    assert_eq!(outcomes.commands.len(), 1);
    let continued = resume(&local, &resume_options(HORIZON + 3), |_| {}).expect("continue locally");
    assert_eq!(continued.closed.world.digest(), source_tip);
    assert_eq!(
        import_shards(&exp, &destination, shards)
            .expect("idempotent import")
            .skipped_existing,
        2
    );
    fs::rename(&source, root.join("offline-shard"))
        .expect("remove source from its original location");
    let branch_path = root.join("local-branch");
    branch(
        &local,
        &branch_path,
        &BranchOptions {
            at: Some(HORIZON),
            name: Some("imported-ending".into()),
            commands: Vec::new(),
            durability: StoreDurability::ProcessCrash,
        },
    )
    .expect("branch original pinned ending with the shard offline");
    assert_eq!(
        resume(&branch_path, &resume_options(HORIZON + 3), |_| {})
            .expect("continue branch")
            .closed
            .world
            .digest(),
        source_tip
    );
}

#[test]
fn a_damaged_later_shard_world_publishes_neither_worlds_nor_rows() {
    let (root, base) = fixture("damaged-import", "volatile-in-memory", 64);
    let exp = experiment(&base, HORIZON, ENERGY, &[23]);
    let source = root.join("source");
    run_ensemble(&exp, &source, &options(true), |_| {}).expect("source worlds");
    let damaged = manifest_world(&rows(&source)[1]);
    let store = ChunkStore::open(
        source.join(&damaged.path).join(STORE_DIR),
        StoreDurability::ProcessCrash,
    )
    .expect("source store");
    let path = store.manifest_path(damaged.checkpoint);
    drop(store);
    fs::write(path, b"broken manifest").expect("damage source fixture");
    let destination = root.join("destination");
    assert!(import_shards(&exp, &destination, &[source]).is_err());
    assert!(rows(&destination).is_empty());
    assert_eq!(
        fs::read_dir(destination.join(RUNS_DIR))
            .expect("destination runs")
            .count(),
        0
    );
}

#[test]
fn retention_preflights_all_conditions_without_changing_their_configuration() {
    let (root, base) = fixture("pin-policy", "volatile-in-memory", 64);
    let exp = experiment(
        &base,
        HORIZON,
        r#"
[[conditions]]
name = "unpinned"
[conditions.set]
"persistence.preserve_pinned_discoveries" = false
"#,
        &[3],
    );
    let before = exp.configuration(1, 3).expect("valid unpinned policy");
    assert!(!before.config().persistence.preserve_pinned_discoveries);
    let out = root.join("retained");
    let mut records = Vec::new();
    let error = run_ensemble(&exp, &out, &options(true), |record| {
        records.push(record.clone())
    })
    .expect_err("a later unpinned condition must be rejected before any job");
    assert!(matches!(
        error,
        CoreError::StateConflict {
            operation: "retain experiment world",
            ..
        }
    ));
    assert!(records.is_empty());
    assert!(
        !out.exists(),
        "preflight must not publish an earlier condition"
    );
    assert_eq!(
        before.config_hash(),
        exp.configuration(1, 3)
            .expect("unchanged policy")
            .config_hash()
    );

    // The storage restriction belongs to retention, not to the scientific
    // specification: the same valid condition still runs without retention.
    let ordinary = root.join("ordinary");
    run_ensemble(&exp, &ordinary, &options(false), |_| {}).expect("ordinary ensemble");
    assert_eq!(rows(&ordinary).len(), 2);
    assert!(rows(&ordinary).iter().all(|row| {
        let manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
        manifest["artifacts"].as_array().expect("artifacts").len() == 1
    }));
}
