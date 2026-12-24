//! Package-founded conditions are native experiments: their component controls,
//! scientific identities, independent workers, shard imports and retained worlds
//! all describe the same grafted state. Expected worlds use the engine directly.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "native integration fixtures: an unexpected refusal is a test failure"
)]

use std::collections::BTreeSet;
use std::fs;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use flife_cli::experiment::{DISCOVERY, RUNS_DIR, RetainedWorld};
use flife_cli::{
    ControllerChoice, Disk, EXPERIMENT_CATALOG_FILE, EnsembleOptions, EnsembleOutcome, Experiment,
    GraftContents, MANIFEST_FILE, PACKAGE_FILE, PACKAGE_WORLD_FILE, Package, PackageSource,
    REPORT_FILE, RUN_SESSION, ResumeOptions, RunResult, STORE_DIR, StoreDurability, Until, analyze,
    found, import_shards, read_package, recover, resume, run_ensemble, write_package,
};
use flife_core::ids::{CommandId, SessionId};
use flife_core::{RunConfig, Sha256Digest, Tick, validate};
use flife_engine::{NumericalProfile, Stepped, World};
use flife_runtime::{CommandBook, checkpoint, restore};
use flife_store::{CatalogedRun, ChunkStore, ExperimentCatalog};
use serde_json::Value;

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");
const AT: [f64; 2] = [8.3, 24.6];
const HORIZON: u64 = 8;

struct Fixture {
    root: PathBuf,
    package: PathBuf,
}

impl Fixture {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "flife-transplant-experiments-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).expect("fixture directory");
        let mut config = RunConfig::from_toml(PRESET).expect("preset");
        config.world.width = 32.0;
        config.world.height = 32.0;
        config.world.grid_width = 32;
        config.world.grid_height = 32;
        config.population.initial_count = 48;
        config.population.maximum_count = 256;
        config.population.initial_energy = 3.0;
        config.field_initialization.energy_per_cell = 1.0;
        config.sources.count = 4;
        config.sources.power_per_source = 120.0;
        config.sources.sigma_world_units = 3.0;
        config.sources.path_direction_interval_seconds = 2.0;
        config.chemistry.uptake_capacity_per_second = 8.0;
        config.costs.basal_energy_per_second = 0.6;
        config.reproduction.minimum_parent_energy_before_attempt = 2.2;
        config.reproduction.maximum_attempt_rate_per_second = 4.0;
        config.reproduction.cooldown_seconds = 0.25;
        config.controller.evaluation_interval_ticks = 4;
        config.execution.cpu_workers = 1;
        config.execution.command_durability = "volatile-in-memory".into();
        config.persistence.retain_recent_checkpoints = 4;
        config.persistence.preserve_pinned_discoveries = true;
        fs::write(
            root.join("base.toml"),
            validate(config.clone())
                .expect("host configuration")
                .canonical_toml(),
        )
        .expect("host preset");
        config.seed = 997;
        let config = validate(config).expect("source configuration");
        let mut world = found(&config).expect("native source world");
        while world.tick().get() < 30 {
            assert!(matches!(
                world.step().expect("source tick"),
                Stepped::Published(_)
            ));
        }
        let position = world
            .population()
            .iter()
            .next()
            .expect("living donor")
            .position;
        let disk = Disk {
            center: position,
            radius: 6.0,
        };
        let book = CommandBook::new(SessionId::new(77), config.config_hash(), 16);
        let bytes = checkpoint(&world, &book).expect("actual source checkpoint");
        fs::write(root.join("source.ckpt"), &bytes).expect("source evidence");
        let package = root.join("package");
        let manifest = write_package(
            &package,
            &world,
            disk,
            PackageSource {
                run_dir: root.display().to_string(),
                session: book.session().get(),
                sequence: 1,
                tick: world.tick().get(),
                checkpoint_sha256: Sha256Digest::of(&bytes).to_hex(),
                config_sha256: config.config_hash().to_hex(),
            },
            StoreDurability::ProcessCrash,
        )
        .expect("native local package");
        assert!(
            manifest.organisms > 0,
            "the organism control transfers living founders"
        );
        assert!(
            manifest.endowment.field > 0.0,
            "the field control transfers evolved chemistry"
        );
        Self { root, package }
    }

    fn spec(&self, name: &str, protocol: &str, discovery: &[u64], held_out: &[u64]) -> PathBuf {
        let path = self.root.join(format!("{name}.toml"));
        fs::write(
            &path,
            format!(
                r#"schema = "frankenlife.experiment.v1"
name = "package-founded-conditions"
hypothesis = "The discovered organisms and local field have separable effects in fresh hosts."
base = "base.toml"
ticks = {HORIZON}
metrics_every = 2
control = "control"
selection = "Retain every declared discovery and held-out outcome."
[seeds]
discovery = {discovery:?}
held_out = {held_out:?}
[[conditions]]
name = "control"
{protocol}
"#
            ),
        )
        .expect("experiment specification");
        path
    }
}

fn condition(
    name: &str,
    package: &str,
    contents: Option<&str>,
    at: [f64; 2],
    pulse: bool,
) -> String {
    let contents = contents.map_or_else(String::new, |value| format!("contents = {value:?}\n"));
    let pulse = if pulse {
        "[[conditions.interventions]]\nkind = \"inject-energy\"\ntick = 3\ncell = [1, 2]\namount = 7.0\n"
    } else {
        ""
    };
    format!(
        "[[conditions]]\nname = {name:?}\n[conditions.transplant]\npackage = {package:?}\nat = {at:?}\n{contents}{pulse}"
    )
}

fn options(parallel: usize, retained: bool) -> EnsembleOptions {
    EnsembleOptions {
        cpu_workers: NonZeroUsize::new(parallel),
        controllers: ControllerChoice::Cpu,
        parallel: NonZeroUsize::new(parallel).expect("positive concurrency"),
        retain_worlds: retained,
        ..EnsembleOptions::default()
    }
}

fn rows(out: &Path) -> Vec<CatalogedRun> {
    ExperimentCatalog::read(&out.join(EXPERIMENT_CATALOG_FILE))
        .expect("experiment catalog")
        .runs()
        .expect("cataloged jobs")
}

fn retained(row: &CatalogedRun) -> RetainedWorld {
    let manifest: Value = serde_json::from_str(&row.manifest).expect("job manifest");
    let artifact = manifest["artifacts"]
        .as_array()
        .expect("artifacts")
        .iter()
        .find(|artifact| artifact["kind"] == "world")
        .expect("retained grafted world");
    serde_json::from_value(artifact.clone()).expect("world reference")
}

/// No experiment founding or transplant driver is called in this oracle.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the fixture's nearest-cell offsets fit within its 32-cell sides"
)]
fn native_world(
    experiment: &Experiment,
    index: usize,
    seed: u64,
    package: &Path,
    until: u64,
) -> World {
    let config = experiment
        .configuration(index, seed)
        .expect("host configuration");
    let mut world = found(&config).expect("independent host");
    let condition = &experiment.conditions[index];
    let contents = match condition.name.as_str() {
        "whole" => Some(GraftContents::Whole),
        "organisms" => Some(GraftContents::Organisms),
        "field" => Some(GraftContents::Field),
        "control" => None,
        other => panic!("undeclared fixture condition {other}"),
    };
    if let Some(contents) = contents {
        let (manifest, crop) =
            read_package(package, NumericalProfile::reference_f32().expect("profile"))
                .expect("independently restored package");
        let disk = manifest.crop.disk();
        let grid = world.field().grid();
        let cell = [grid.cell_width(), grid.cell_height()];
        let offset =
            [0, 1].map(|axis| ((AT[axis] - disk.center[axis]) / cell[axis]).round() as i64);
        world
            .graft_with_contents(&crop, disk.center, disk.radius, offset, contents)
            .expect("independent native graft");
    }
    while world.tick().get() < until {
        let interventions: Vec<_> = condition
            .interventions
            .iter()
            .filter(|command| command.tick() == world.tick().get())
            .map(flife_cli::ScheduledCommand::intervention)
            .collect();
        assert!(matches!(
            world.step_with(&interventions).expect("native tick"),
            Stepped::Published(_)
        ));
    }
    world
}

fn check_native_results(experiment: &Experiment, package: &Path, out: &Path, keep: bool) {
    let mut digests = BTreeSet::new();
    for row in rows(out) {
        let index = experiment
            .conditions
            .iter()
            .position(|condition| condition.name == row.condition)
            .expect("declared condition");
        let expected = native_world(experiment, index, row.seed, package, HORIZON);
        let result: RunResult = serde_json::from_str(&row.result).expect("scientific result");
        assert_eq!(
            result.status, "reached",
            "{}: {:?}",
            row.condition, result.detail
        );
        assert_eq!(result.tick, HORIZON);
        assert_eq!(
            result.digest.as_deref(),
            Some(expected.digest().to_hex().as_str())
        );
        assert!(
            digests.insert(expected.digest().to_hex()),
            "the modes and seeds are distinct controls"
        );
        let manifest: Value = serde_json::from_str(&row.manifest).expect("job manifest");
        assert_eq!(
            manifest["identity"]["job_id"],
            experiment
                .job_id(row.ordinal, &row.condition, &row.split, row.seed)
                .to_hex()
        );
        if keep {
            let artifact = retained(&row);
            let recovered =
                recover(&out.join(&artifact.path), |_| {}).expect("retained native world");
            assert_eq!(recovered.world.digest(), expected.digest());
            if row.condition == "control" {
                assert_eq!(recovered.book.session(), RUN_SESSION);
            } else {
                assert_ne!(recovered.book.session(), RUN_SESSION);
                assert_eq!(
                    manifest["identity"]["session"],
                    recovered.book.session().get()
                );
                assert_eq!(manifest["identity"]["parent"]["kind"], "package");
            }
        }
    }
}

#[test]
fn package_component_controls_match_native_worlds_across_workers_and_retained_shards() {
    let fixture = Fixture::new("workers");
    let protocol: String = ["whole", "organisms", "field"]
        .iter()
        .map(|name| condition(name, "package", Some(name), AT, false))
        .collect();
    let experiment = Experiment::load(&fixture.spec("all-components", &protocol, &[3, 7], &[11]))
        .expect("package conditions resolve relative to their specification");
    let capped_dir = fixture.root.join("aggregate-capped");
    let mut capped = options(2, true);
    capped.memory_budget_bytes = NonZeroU64::new(u64::MAX);
    let refused = run_ensemble(&experiment, &capped_dir, &capped, |_| {})
        .expect_err("host-only reservations cannot bound donor restoration");
    assert!(
        matches!(refused, flife_core::CoreError::MissingCapability { .. }),
        "{refused}"
    );
    assert!(rows(&capped_dir).is_empty());
    assert!(
        fs::read_dir(capped_dir.join(RUNS_DIR))
            .expect("empty run directory")
            .next()
            .is_none(),
        "aggregate-budget refusal precedes every run record or world attempt"
    );
    let serial = fixture.root.join("serial");
    let parallel = fixture.root.join("parallel");
    assert!(matches!(
        run_ensemble(&experiment, &serial, &options(1, false), |_| {}).expect("serial experiment"),
        EnsembleOutcome::Complete(_)
    ));
    assert!(matches!(
        run_ensemble(&experiment, &parallel, &options(2, false), |_| {})
            .expect("parallel experiment"),
        EnsembleOutcome::Complete(_)
    ));
    assert_eq!(rows(&serial).len(), 12);
    check_native_results(&experiment, &fixture.package, &serial, false);
    let baseline = fs::read(serial.join(REPORT_FILE)).expect("serial report");
    assert_eq!(
        fs::read(parallel.join(REPORT_FILE)).expect("parallel report"),
        baseline
    );

    let mut shards = Vec::new();
    let mut ordinals = BTreeSet::new();
    for index in 0..2 {
        let shard = flife_cli::ShardSpec { index, total: 2 };
        let out = fixture.root.join(format!("shard-{index}"));
        let mut shard_options = options(2, true);
        shard_options.shard = Some(shard);
        assert!(matches!(
            run_ensemble(&experiment, &out, &shard_options, |_| {}).expect("retained shard"),
            EnsembleOutcome::Partial { executed: 6, .. }
        ));
        for row in rows(&out) {
            assert!(shard.owns(row.ordinal));
            assert!(ordinals.insert(row.ordinal), "shards never duplicate a job");
        }
        shards.push(out);
    }
    assert_eq!(ordinals, (1..=12).collect());
    let merged = fixture.root.join("merged");
    let mut merge_options = options(1, true);
    merge_options.report_only = true;
    merge_options.imports = shards;
    assert!(matches!(
        run_ensemble(&experiment, &merged, &merge_options, |_| {})
            .expect("verified retained shard import"),
        EnsembleOutcome::Complete(_)
    ));
    assert_eq!(
        fs::read(merged.join(REPORT_FILE)).expect("merged report"),
        baseline
    );
    check_native_results(&experiment, &fixture.package, &merged, true);
}

fn check_refused_package_jobs(experiment: &Experiment, out: &Path, detail: Option<&str>) {
    assert!(matches!(
        run_ensemble(experiment, out, &options(1, true), |_| {})
            .expect("refusals remain explicit scientific outcomes"),
        EnsembleOutcome::Complete(_)
    ));
    let jobs = rows(out);
    assert_eq!(
        jobs.len(),
        2,
        "ordinary control and the explicitly refused package job"
    );
    for row in jobs {
        let result: RunResult = serde_json::from_str(&row.result).expect("result");
        if row.condition == "control" {
            assert_eq!(result.status, "reached");
            continue;
        }
        assert_eq!(result.status, "error");
        assert_eq!(result.tick, 0);
        assert!(result.digest.is_none());
        let refused = result.detail.as_deref().expect("explicit refusal");
        if let Some(detail) = detail {
            assert!(refused.contains(detail), "{refused}");
        }
        let manifest: Value = serde_json::from_str(&row.manifest).expect("refusal manifest");
        assert!(
            manifest["artifacts"]
                .as_array()
                .expect("artifacts")
                .iter()
                .all(|entry| entry["kind"] != "world")
        );
        let records = fs::read_to_string(
            out.join(RUNS_DIR)
                .join(format!("run-{:06}.ndjson", row.ordinal)),
        )
        .expect("refusal records");
        assert_eq!(
            records.lines().count(),
            1,
            "no start or simulated tick preceded refusal"
        );
        let record: Value = serde_json::from_str(records.trim()).expect("error record");
        assert_eq!(record["schema"], flife_cli::ERROR_SCHEMA);
    }
}

#[test]
fn package_identity_is_path_neutral_and_changed_inputs_never_run_as_the_original_condition() {
    let fixture = Fixture::new("identity");
    let copy = fixture.root.join("relocated");
    fs::create_dir(&copy).expect("relocated directory");
    for name in [PACKAGE_FILE, PACKAGE_WORLD_FILE] {
        fs::copy(fixture.package.join(name), copy.join(name)).expect("identical package copy");
    }
    let original_manifest = fs::read(fixture.package.join(PACKAGE_FILE)).expect("manifest bytes");
    let mut relocated: Package =
        serde_json::from_slice(&original_manifest).expect("package manifest");
    relocated.source.run_dir = "/another/machine/source-run".into();
    fs::write(
        copy.join(PACKAGE_FILE),
        serde_json::to_vec_pretty(&relocated).expect("relocated provenance"),
    )
    .expect("informational source location");
    let spec = fixture.spec(
        "original",
        &condition("whole", "package", None, AT, false),
        &[3],
        &[],
    );
    let experiment = Experiment::load(&spec).expect("default whole package");
    let relocated = Experiment::load(&fixture.spec(
        "relocated",
        &condition("whole", "relocated", Some("whole"), AT, false),
        &[3],
        &[],
    ))
    .expect("explicit whole package on another path");
    assert_eq!(experiment.design(), relocated.design());
    assert_eq!(experiment.identity(), relocated.identity());
    assert_eq!(
        experiment.job_id(2, "whole", DISCOVERY, 3),
        relocated.job_id(2, "whole", DISCOVERY, 3)
    );
    assert!(
        !experiment
            .design()
            .contains(&fixture.root.display().to_string())
    );
    let out = fixture.root.join("original-result");
    run_ensemble(&experiment, &out, &options(1, false), |_| {}).expect("original ensemble");
    let before = fs::read(out.join(REPORT_FILE)).expect("original report");
    for (name, contents, at) in [("field", "field", AT), ("moved", "whole", [9.3, 24.6])] {
        let changed = Experiment::load(&fixture.spec(
            name,
            &condition("whole", "package", Some(contents), at, false),
            &[3],
            &[],
        ))
        .expect("different scientific condition");
        assert_ne!(changed.identity(), experiment.identity());
        assert_ne!(
            changed.job_id(2, "whole", DISCOVERY, 3),
            experiment.job_id(2, "whole", DISCOVERY, 3)
        );
        assert!(run_ensemble(&changed, &out, &options(1, false), |_| {}).is_err());
        assert_eq!(
            fs::read(out.join(REPORT_FILE)).expect("preserved report"),
            before
        );
        let other = fixture.root.join(format!("result-{name}"));
        run_ensemble(&changed, &other, &options(1, false), |_| {})
            .expect("other declared experiment");
        let pooled =
            analyze(&[&out, &other]).expect_err("different founding controls cannot be pooled");
        assert!(
            pooled.to_string().contains("defined differently"),
            "{pooled}"
        );
        assert!(
            import_shards(
                &experiment,
                &fixture.root.join(format!("import-{name}")),
                &[other]
            )
            .is_err(),
            "another founding identity cannot supply this experiment's jobs"
        );
    }

    let mut changed: Package = serde_json::from_slice(&original_manifest).expect("source metadata");
    changed.source.sequence += 1;
    fs::write(
        fixture.package.join(PACKAGE_FILE),
        serde_json::to_vec_pretty(&changed).expect("changed manifest"),
    )
    .expect("mutate scientific provenance after resolution");
    check_refused_package_jobs(
        &experiment,
        &fixture.root.join("changed-manifest"),
        Some("changed after"),
    );
    fs::write(fixture.package.join(PACKAGE_FILE), original_manifest)
        .expect("restore original manifest");
    let container_path = fixture.package.join(PACKAGE_WORLD_FILE);
    let mut container = fs::read(&container_path).expect("package container");
    *container.last_mut().expect("nonempty checkpoint") ^= 1;
    fs::write(container_path, container).expect("damage container after resolution");
    check_refused_package_jobs(&experiment, &fixture.root.join("changed-container"), None);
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

#[test]
fn founding_sessions_bind_crop_geometry_even_when_the_donor_container_is_identical() {
    let fixture = Fixture::new("crop-identity");
    let wider = fixture.root.join("wider");
    fs::create_dir(&wider).expect("wider package directory");
    fs::copy(
        fixture.package.join(PACKAGE_WORLD_FILE),
        wider.join(PACKAGE_WORLD_FILE),
    )
    .expect("the exact same donor container");
    let (mut manifest, crop) = read_package(
        &fixture.package,
        NumericalProfile::reference_f32().expect("profile"),
    )
    .expect("source crop");
    let source_sha = manifest.world.sha256.clone();
    let disk = manifest.crop.disk();
    manifest.crop.radius = disk.radius + 1.0;
    manifest.crop.radius_bits = manifest.crop.radius.to_bits();
    manifest.crop.cells = crop
        .measure_region(disk.center, manifest.crop.radius)
        .expect("wider crop contains the original material and an empty ring")
        .cells;
    fs::write(
        wider.join(PACKAGE_FILE),
        serde_json::to_vec_pretty(&manifest).expect("wider declaration"),
    )
    .expect("wider package metadata");
    let (checked, _) = read_package(&wider, NumericalProfile::reference_f32().expect("profile"))
        .expect("a wider containing crop is a valid package");
    assert_eq!(checked.world.sha256, source_sha);

    let mut jobs = Vec::new();
    for name in ["package", "wider"] {
        let experiment = Experiment::load(&fixture.spec(
            name,
            &condition("whole", name, None, AT, false),
            &[3],
            &[],
        ))
        .expect("declared crop");
        let out = fixture.root.join(format!("result-{name}"));
        run_ensemble(&experiment, &out, &options(1, false), |_| {})
            .expect("native crop experiment");
        check_native_results(&experiment, &fixture.root.join(name), &out, false);
        let row = rows(&out)
            .into_iter()
            .find(|row| row.condition == "whole")
            .expect("grafted job");
        let manifest: Value = serde_json::from_str(&row.manifest).expect("graft manifest");
        let result: RunResult = serde_json::from_str(&row.result).expect("graft result");
        jobs.push((
            row.config_hash,
            manifest["identity"]["session"].clone(),
            result.digest,
        ));
    }
    assert_eq!(
        jobs[0].0, jobs[1].0,
        "identical host configuration and seed"
    );
    assert_ne!(
        jobs[0].1, jobs[1].1,
        "a wider displacement cannot reuse the narrower session identity"
    );
    assert_ne!(
        jobs[0].2, jobs[1].2,
        "the wider empty ring displaces additional host field energy"
    );
}

#[test]
fn retained_foundation_keeps_pending_commands_and_resumes_without_the_donor_package() {
    let fixture = Fixture::new("resume");
    let experiment = Experiment::load(&fixture.spec(
        "pulse",
        &condition("whole", "package", Some("whole"), AT, true),
        &[3],
        &[],
    ))
    .expect("declared transplant and later pulse");
    let out = fixture.root.join("retained");
    run_ensemble(&experiment, &out, &options(1, true), |_| {}).expect("retained ensemble");
    let row = rows(&out)
        .into_iter()
        .find(|row| row.condition == "whole")
        .expect("grafted job");
    let artifact = retained(&row);
    let run_dir = out.join(&artifact.path);
    let index = experiment
        .conditions
        .iter()
        .position(|condition| condition.name == "whole")
        .expect("grafted condition");
    let initial = native_world(&experiment, index, row.seed, &fixture.package, 0);
    let expected = native_world(&experiment, index, row.seed, &fixture.package, HORIZON + 4);
    let store = ChunkStore::open(run_dir.join(STORE_DIR), StoreDurability::ProcessCrash)
        .expect("retained store");
    let (founding_sequence, founding) = store
        .sequences()
        .expect("checkpoint sequences")
        .into_iter()
        .find_map(|sequence| {
            let restored = restore(
                &store.load(sequence).expect("checkpoint bytes"),
                NumericalProfile::reference_f32().expect("profile"),
            )
            .expect("world and command book");
            (restored.world.tick() == Tick::new(0)).then_some((sequence, restored))
        })
        .expect("checkpoint_every=0 still saves the package-founded boundary");
    assert_eq!(founding.world.digest(), initial.digest());
    assert_ne!(founding.book.session(), RUN_SESSION);
    assert_eq!(
        founding.book.schedule().collect::<Vec<_>>(),
        [(Tick::new(3), 0, CommandId::new(1))]
    );
    let pending = founding
        .book
        .command(CommandId::new(1))
        .expect("volatile future command survived founding checkpoint");
    assert_eq!(pending.session, founding.book.session());
    assert_eq!(
        pending.intervention,
        experiment.conditions[index].interventions[0].intervention()
    );
    let session = founding.book.session();
    // Lose the completed ending, as a torn publication would: continuation
    // must apply the future volatile command from the actual tick-zero book.
    for sequence in store.sequences().expect("retained checkpoints") {
        if sequence != founding_sequence {
            fs::write(store.manifest_path(sequence), b"damaged later checkpoint")
                .expect("force recovery from the package-founded boundary");
        }
    }
    drop(store);
    let before: Value =
        serde_json::from_slice(&fs::read(run_dir.join(MANIFEST_FILE)).expect("retained manifest"))
            .expect("manifest");
    assert_eq!(before["identity"]["parent"]["kind"], "package");
    let parent = before["identity"]["parent"].clone();
    assert_eq!(before["identity"]["session"], session.get());

    fs::rename(&fixture.package, fixture.root.join("offline-package"))
        .expect("donor is no longer at its resolved path");
    let recovered = recover(&run_dir, |_| {}).expect("recover the actual founding checkpoint");
    assert_eq!(recovered.world.tick(), Tick::new(0));
    assert_eq!(recovered.world.digest(), initial.digest());
    drop(recovered);
    let continued = resume(&run_dir, &resume_options(HORIZON + 4), |_| {})
        .expect("saved graft resumes without its package");
    assert_eq!(continued.closed.world.digest(), expected.digest());
    assert_eq!(continued.closed.book.session(), session);
    let after: Value =
        serde_json::from_slice(&fs::read(run_dir.join(MANIFEST_FILE)).expect("continued manifest"))
            .expect("manifest");
    assert_eq!(
        after["identity"]["parent"], parent,
        "continuation keeps the exact package origin"
    );
    assert_eq!(after["identity"]["session"], session.get());
    drop(continued);

    let store = ChunkStore::open(run_dir.join(STORE_DIR), StoreDurability::ProcessCrash)
        .expect("retained store after continuation");
    for sequence in store.sequences().expect("all retained checkpoints") {
        fs::write(
            store.manifest_path(sequence),
            b"damaged checkpoint manifest",
        )
        .expect("damage every retained recovery candidate");
    }
    drop(store);
    let refused = recover(&run_dir, |_| {})
        .err()
        .expect("a graft cannot silently become random host founders");
    assert!(
        refused
            .to_string()
            .contains("no founding world to fall back to"),
        "{refused}"
    );
}
