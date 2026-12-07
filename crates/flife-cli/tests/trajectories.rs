//! Experiment trajectories are aligned observations from verified recordings:
//! no replay, interpolation, final-status filtering or retained output history.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    reason = "small integration fixtures and independently calculated point estimates"
)]

#[allow(dead_code)]
mod common;

use std::collections::BTreeMap;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use flife_cli::experiment::{DISCOVERY, HELD_OUT, RUNS_DIR};
use flife_cli::trajectories;
use flife_cli::{
    ControllerChoice, EXPERIMENT_CATALOG_FILE, Experiment, ExperimentOptions, RunResult, Spec,
};
use flife_core::{CoreError, RunConfig, Sha256Digest, validate};
use flife_store::{CatalogedRun, ExperimentCatalog};
use peak_alloc::PeakAlloc;
use serde_json::{Value, json};

#[global_allocator]
static ALLOC: PeakAlloc = PeakAlloc;
static SERIAL: Mutex<()> = Mutex::new(());

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");
const SCHEMA: &str = "frankenlife.trajectories.v1";
const SEEDS: &str = "discovery = [11, 12]\nheld_out = [21]";
const MEASURES: [&str; 5] = [
    "population",
    "field_energy",
    "organism_energy",
    "live_lineages",
    "lineage_entropy",
];
const TREATMENTS: &str = r#"
[[conditions]]
name = "injury"

[[conditions.interventions]]
kind = "remove-organisms"
tick = 2
center = [8.0, 8.0]
radius = 6.0
disposition = "remove"

[[conditions]]
name = "recovery"

[[conditions.interventions]]
kind = "remove-organisms"
tick = 2
center = [8.0, 8.0]
radius = 6.0
disposition = "remove"

[[conditions.interventions]]
kind = "introduce-organisms"
tick = 4
cell = [4, 5]
count = 3
energy = 2.5

[[conditions.interventions]]
kind = "inject-energy"
tick = 4
cell = [4, 5]
amount = 5.0
"#;

fn directory(label: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "flife-trajectories-{label}-{}-{stamp}",
        std::process::id()
    ));
    fs::create_dir_all(&path).expect("fixture directory");
    path
}

fn small_config() -> RunConfig {
    let mut config = RunConfig::from_toml(PRESET).expect("preset");
    config.world.width = 16.0;
    config.world.height = 16.0;
    config.world.grid_width = 16;
    config.world.grid_height = 16;
    config.population.initial_count = 8;
    config.population.maximum_count = 64;
    config.population.initial_energy = 10.0;
    config.sources.count = 2;
    config.sources.power_per_source = 12.0;
    config.sources.sigma_world_units = 1.5;
    config.reproduction.maximum_attempt_rate_per_second = 0.0;
    config.emission.maximum_fractional_rate_per_second = 0.0;
    config.costs.basal_energy_per_second = 0.0;
    config.execution.cpu_workers = 1;
    config.execution.command_durability = "volatile-in-memory".into();
    config
}

fn design(config: RunConfig, ticks: u64, every: u64, conditions: &str, seeds: &str) -> Experiment {
    let base = validate(config).expect("valid base").canonical_toml();
    let text = format!(
        r#"schema = "frankenlife.experiment.v1"
name = "recorded-recovery"
hypothesis = "H4: boundary injury and recovery have distinct temporal effects"
base = "unused.toml"
ticks = {ticks}
metrics_every = {every}
control = "control"
selection = "All discovery and held-out runs, including failures, are retained."

[seeds]
{seeds}

[[conditions]]
name = "control"
{conditions}
"#
    );
    let spec: Spec = toml::from_str(&text).expect("specification");
    Experiment::new(spec, &base).expect("resolved design")
}

fn run(experiment: &Experiment, out: &Path) {
    flife_cli::experiment(
        experiment,
        out,
        ExperimentOptions {
            cpu_workers: Some(NonZeroUsize::MIN),
            controllers: ControllerChoice::Cpu,
        },
        |_| {},
    )
    .expect("real ensemble");
}

fn read(directory: &Path) -> Vec<Value> {
    let mut records = Vec::new();
    trajectories::trajectories(directory, |record| {
        records.push(serde_json::to_value(record).expect("trajectory JSON"));
        Ok(())
    })
    .expect("read recorded trajectories");
    records
}

fn cli(directory: &Path) -> std::process::Output {
    common::output(
        Command::new(env!("CARGO_BIN_EXE_flife"))
            .arg("trajectories")
            .arg(directory),
    )
}

type Samples = BTreeMap<(String, String, u64), BTreeMap<u64, Value>>;

/// Independent, deliberately simple whole-file reader for these small test
/// fixtures. The production reader is measured separately on long recordings.
fn raw_samples(directory: &Path) -> (Vec<CatalogedRun>, Samples) {
    let rows = ExperimentCatalog::read(&directory.join(EXPERIMENT_CATALOG_FILE))
        .expect("catalog")
        .runs()
        .expect("runs");
    let mut all = Samples::new();
    for row in &rows {
        let bytes = fs::read_to_string(
            directory
                .join(RUNS_DIR)
                .join(format!("run-{:06}.ndjson", row.ordinal)),
        )
        .expect("genuine records");
        let mut samples = BTreeMap::new();
        for line in bytes.lines() {
            let record: Value = serde_json::from_str(line).expect("genuine JSON");
            if record["record"] == "metrics" {
                let tick = record["tick"].as_u64().expect("committed tick");
                assert!(samples.insert(tick, record).is_none());
            }
        }
        all.insert(
            (row.condition.clone(), row.split.clone(), row.seed),
            samples,
        );
    }
    (rows, all)
}

fn value(sample: &Value, measure: &str) -> Option<f64> {
    match measure {
        "population" => sample["population"]["live"].as_f64(),
        "field_energy" => sample["window"]["holdings"]["field"].as_f64(),
        "organism_energy" => sample["window"]["holdings"]["organisms"].as_f64(),
        "live_lineages" => sample["lineages"]["alive"].as_f64(),
        "lineage_entropy" => sample["lineages"]["entropy"].as_f64(),
        _ => panic!("unexpected measure {measure}"),
    }
}

fn number(actual: &Value, expected: Option<f64>) {
    match expected {
        None => assert!(actual.is_null(), "undefined estimate: {actual}"),
        Some(expected) => {
            let actual = actual.as_f64().expect("finite estimate");
            // Independent ordinary summation may differ from compensated
            // reduction by a few rounding steps over the two-seed fixture.
            let bound = 16.0 * f64::EPSILON * expected.abs().max(1.0);
            assert!((actual - expected).abs() <= bound, "{actual} vs {expected}");
        }
    }
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn verify_points(experiment: &Experiment, records: &[Value], samples: &Samples) {
    for point in records.iter().filter(|record| record["record"] == "point") {
        assert_eq!(point["schema"], SCHEMA);
        assert_eq!(point["control"], experiment.spec.control);
        let condition = point["condition"].as_str().expect("condition");
        let split = point["split"].as_str().expect("split");
        let tick = point["tick"].as_u64().expect("tick");
        let measure = point["measure"].as_str().expect("measure");
        assert!(MEASURES.contains(&measure));
        let seeds = match split {
            DISCOVERY => &experiment.spec.seeds.discovery,
            HELD_OUT => &experiment.spec.seeds.held_out,
            _ => panic!("unknown split"),
        };
        let mut paired = Vec::new();
        let mut unpaired = Vec::new();
        let mut undefined = Vec::new();
        let mut left = Vec::new();
        let mut right = Vec::new();
        for &seed in seeds {
            let control = samples
                .get(&(experiment.spec.control.clone(), split.to_owned(), seed))
                .and_then(|samples| samples.get(&tick));
            let treatment = samples
                .get(&(condition.to_owned(), split.to_owned(), seed))
                .and_then(|samples| samples.get(&tick));
            match (control, treatment) {
                (Some(control), Some(treatment)) => {
                    match (value(control, measure), value(treatment, measure)) {
                        (Some(control), Some(treatment)) => {
                            paired.push(seed);
                            left.push(control);
                            right.push(treatment);
                        }
                        _ => undefined.push(seed),
                    }
                }
                _ => unpaired.push(seed),
            }
        }
        let differences: Vec<_> = right
            .iter()
            .zip(&left)
            .map(|(right, left)| right - left)
            .collect();
        assert_eq!(point["n"], paired.len());
        assert_eq!(point["paired_seeds"], json!(paired));
        assert_eq!(point["unpaired_seeds"], json!(unpaired));
        assert_eq!(point["undefined_seeds"], json!(undefined));
        number(&point["control_mean"], mean(&left));
        number(&point["condition_mean"], mean(&right));
        number(&point["delta_mean"], mean(&differences));
        number(
            &point["delta_min"],
            differences.iter().copied().reduce(f64::min),
        );
        number(
            &point["delta_max"],
            differences.iter().copied().reduce(f64::max),
        );
    }
}

fn snapshot(directory: &Path) -> BTreeMap<PathBuf, Sha256Digest> {
    fn visit(directory: &Path, result: &mut BTreeMap<PathBuf, Sha256Digest>) {
        for entry in fs::read_dir(directory).expect("directory entries") {
            let entry = entry.expect("entry");
            if entry.file_type().expect("file type").is_dir() {
                visit(&entry.path(), result);
            } else {
                result.insert(
                    entry.path(),
                    Sha256Digest::of(&fs::read(entry.path()).expect("bytes")),
                );
            }
        }
    }
    let mut result = BTreeMap::new();
    visit(directory, &mut result);
    result
}

/// Make an independent catalog from genuine recorded runs, changing exactly
/// the row or bytes selected by a test. The source experiment stays intact.
fn copy_catalog(
    experiment: &Experiment,
    source: &Path,
    destination: &Path,
    mut edit: impl FnMut(&mut CatalogedRun, &mut Vec<u8>) -> bool,
) {
    fs::create_dir_all(destination.join(RUNS_DIR)).expect("copied run directory");
    let rows = ExperimentCatalog::read(&source.join(EXPERIMENT_CATALOG_FILE))
        .expect("source catalog")
        .runs()
        .expect("source rows");
    let mut catalog = ExperimentCatalog::open(
        &destination.join(EXPERIMENT_CATALOG_FILE),
        &experiment.identity().to_hex(),
        experiment.design(),
    )
    .expect("copied catalog");
    for mut row in rows {
        let filename = format!("run-{:06}.ndjson", row.ordinal);
        let mut bytes = fs::read(source.join(RUNS_DIR).join(&filename)).expect("source records");
        if edit(&mut row, &mut bytes) {
            fs::write(destination.join(RUNS_DIR).join(filename), bytes).expect("copied records");
            catalog.record(&row).expect("copied row");
        }
    }
}

fn rejected_without_output(directory: &Path) {
    let mut emitted = 0;
    let result = trajectories::trajectories(directory, |_| {
        emitted += 1;
        Ok(())
    });
    assert!(result.is_err(), "invalid recording must be refused");
    assert_eq!(emitted, 0, "validation must precede every output callback");
    let output = cli(directory);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty(), "no partial scientific NDJSON");
}

#[test]
fn recovery_trajectories_match_independent_recorded_pairs_and_change_no_saved_file() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("paired");
    let out = root.join("experiment");
    let experiment = design(small_config(), 7, 2, TREATMENTS, SEEDS);
    run(&experiment, &out);
    let before = snapshot(&out);
    let (rows, samples) = raw_samples(&out);
    let records = read(&out);
    assert_eq!(records.first().expect("start")["record"], "start");
    assert_eq!(records.last().expect("end")["record"], "end");
    assert!(records.iter().all(|record| record["schema"] == SCHEMA));
    assert_eq!(
        records
            .iter()
            .filter(|record| record["record"] == "point")
            .count(),
        80
    );
    verify_points(&experiment, &records, &samples);
    for condition in ["injury", "recovery"] {
        for split in [DISCOVERY, HELD_OUT] {
            for measure in MEASURES {
                let ticks: Vec<_> = records
                    .iter()
                    .filter(|record| {
                        record["record"] == "point"
                            && record["condition"] == condition
                            && record["split"] == split
                            && record["measure"] == measure
                    })
                    .map(|record| record["tick"].as_u64().expect("tick"))
                    .collect();
                assert_eq!(
                    ticks,
                    [2, 4, 6, 7],
                    "no interpolation; include the final partial window"
                );
            }
        }
    }
    let runs: Vec<_> = records
        .iter()
        .filter(|record| record["record"] == "run")
        .collect();
    assert_eq!(runs.len(), rows.len());
    for row in &rows {
        let recorded = runs
            .iter()
            .find(|record| record["ordinal"] == row.ordinal)
            .expect("run metadata");
        let result: RunResult = serde_json::from_str(&row.result).expect("run result");
        let samples = &samples[&(row.condition.clone(), row.split.clone(), row.seed)];
        assert_eq!(recorded["condition"], row.condition);
        assert_eq!(recorded["split"], row.split);
        assert_eq!(recorded["seed"], row.seed);
        assert_eq!(recorded["status"], row.status);
        assert_eq!(recorded["final_tick"], result.tick);
        assert_eq!(recorded["records_sha256"], row.records_sha256);
        assert_eq!(recorded["samples"], samples.len());
        assert_eq!(
            recorded["first_tick"],
            json!(samples.keys().next().copied())
        );
        assert_eq!(
            recorded["last_tick"],
            json!(samples.keys().next_back().copied())
        );
    }
    assert_eq!(read(&out), records);
    let output = cli(&out);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let cli_records: Vec<Value> = std::str::from_utf8(&output.stdout)
        .expect("UTF-8")
        .lines()
        .map(|line| serde_json::from_str(line).expect("CLI record"))
        .collect();
    assert_eq!(cli_records, records);
    let mut calls = 0;
    let stopped = trajectories::trajectories(&out, |_| {
        calls += 1;
        Err(CoreError::Cancelled {
            reason: "consumer stopped".into(),
        })
    });
    assert!(matches!(stopped, Err(CoreError::Cancelled { .. })));
    assert_eq!(calls, 1);
    assert_eq!(snapshot(&out), before);
}

#[test]
fn extinct_zero_samples_undefined_entropy_errors_and_missing_seed_pairs_are_explicit() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("coverage");
    let out = root.join("experiment");
    let conditions = r#"
[[conditions]]
name = "starved"
[conditions.set]
"costs.basal_energy_per_second" = 1000000.0

[[conditions]]
name = "unavailable"
[conditions.set]
"execution.command_durability" = "write-ahead-before-apply"
"#;
    let experiment = design(small_config(), 7, 2, conditions, SEEDS);
    run(&experiment, &out);
    let (_, samples) = raw_samples(&out);
    let records = read(&out);
    verify_points(&experiment, &records, &samples);
    for measure in ["population", "live_lineages"] {
        let point = records
            .iter()
            .find(|record| {
                record["record"] == "point"
                    && record["condition"] == "starved"
                    && record["split"] == DISCOVERY
                    && record["tick"] == 7
                    && record["measure"] == measure
            })
            .expect("extinct populations remain paired");
        assert_eq!(point["n"], 2);
        assert_eq!(point["condition_mean"], 0.0);
        assert_eq!(point["paired_seeds"], json!([11, 12]));
    }
    let entropy = records
        .iter()
        .find(|record| {
            record["record"] == "point"
                && record["condition"] == "starved"
                && record["split"] == DISCOVERY
                && record["tick"] == 7
                && record["measure"] == "lineage_entropy"
        })
        .expect("undefined diversity remains visible");
    assert_eq!(entropy["n"], 0);
    assert_eq!(entropy["undefined_seeds"], json!([11, 12]));
    let failures: Vec<_> = records
        .iter()
        .filter(|record| record["record"] == "run" && record["condition"] == "unavailable")
        .collect();
    assert_eq!(failures.len(), 3);
    assert!(
        failures
            .iter()
            .all(|record| record["status"] == "error" && record["samples"] == 0)
    );
    assert!(records.iter().any(|record| record["record"] == "point"
        && record["condition"] == "unavailable"
        && record["split"] == DISCOVERY
        && record["unpaired_seeds"] == json!([11, 12])));

    let partial = root.join("partial");
    copy_catalog(&experiment, &out, &partial, |row, _| {
        !(row.condition == "starved" && row.split == DISCOVERY && row.seed == 12)
    });
    let (_, partial_samples) = raw_samples(&partial);
    let partial_records = read(&partial);
    verify_points(&experiment, &partial_records, &partial_samples);
    let population = partial_records
        .iter()
        .find(|record| {
            record["record"] == "point"
                && record["condition"] == "starved"
                && record["split"] == DISCOVERY
                && record["tick"] == 7
                && record["measure"] == "population"
        })
        .expect("a remaining treatment run defines the comparison");
    assert_eq!(population["n"], 1);
    assert_eq!(population["paired_seeds"], json!([11]));
    assert_eq!(population["unpaired_seeds"], json!([12]));
}

#[test]
fn a_capacity_paused_run_keeps_its_exact_historical_samples_in_comparisons() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("paused");
    // The established experiment ending fixture, sampled each tick so
    // historical pairs remain observable even before its early capacity stop.
    let mut config = small_config();
    config.world.width = 32.0;
    config.world.height = 32.0;
    config.world.grid_width = 32;
    config.world.grid_height = 32;
    config.population.initial_count = 48;
    config.population.maximum_count = 1024;
    config.population.initial_energy = 3.0;
    config.sources.count = 4;
    config.sources.power_per_source = 120.0;
    config.sources.sigma_world_units = 3.0;
    config.sources.path_direction_interval_seconds = 2.0;
    config.chemistry.uptake_capacity_per_second = 8.0;
    config.chemistry.motion_response_norm_limit = 1.0;
    config.costs.basal_energy_per_second = 0.6;
    config.reproduction.minimum_parent_energy_before_attempt = 2.2;
    config.reproduction.maximum_attempt_rate_per_second = 4.0;
    config.reproduction.cooldown_seconds = 0.25;
    config.controller.evaluation_interval_ticks = 4;
    config.emission.maximum_fractional_rate_per_second = RunConfig::from_toml(PRESET)
        .expect("preset emission")
        .emission
        .maximum_fractional_rate_per_second;
    let experiment = design(
        config,
        120,
        1,
        "[[conditions]]\nname = \"crowded\"\n[conditions.set]\n\"population.maximum_count\" = 50",
        "discovery = [1, 2]\nheld_out = [11]",
    );
    run(&experiment, &root.join("experiment"));
    let out = root.join("experiment");
    let (rows, samples) = raw_samples(&out);
    let records = read(&out);
    verify_points(&experiment, &records, &samples);
    let mut historical = 0;
    for row in rows.iter().filter(|row| row.condition == "crowded") {
        assert_eq!(row.status, "capacity-paused");
        let recorded = &samples[&(row.condition.clone(), row.split.clone(), row.seed)];
        for tick in recorded.keys() {
            let point = records
                .iter()
                .find(|record| {
                    record["record"] == "point"
                        && record["condition"] == "crowded"
                        && record["split"] == row.split
                        && record["tick"] == *tick
                        && record["measure"] == "population"
                })
                .expect("historical point");
            assert!(
                point["paired_seeds"]
                    .as_array()
                    .expect("paired seeds")
                    .contains(&json!(row.seed))
            );
            historical += 1;
        }
    }
    assert!(
        historical > 0,
        "a non-complete run contributes its committed historical evidence"
    );
}

#[test]
fn late_checksum_corruption_and_rehashed_nonmonotonic_metrics_emit_nothing() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("verification");
    let out = root.join("genuine");
    let experiment = design(small_config(), 7, 2, TREATMENTS, SEEDS);
    run(&experiment, &out);
    let malformed = root.join("rehashed-nonmonotonic");
    let mut altered = false;
    copy_catalog(&experiment, &out, &malformed, |row, bytes| {
        if !altered && row.condition == "recovery" && row.split == HELD_OUT {
            let mut lines: Vec<Value> = std::str::from_utf8(bytes)
                .expect("UTF-8")
                .lines()
                .map(|line| serde_json::from_str(line).expect("record"))
                .collect();
            let last = lines
                .iter_mut()
                .rev()
                .find(|record| record["record"] == "metrics")
                .expect("last metrics");
            assert_eq!(last["tick"], 7);
            last["tick"] = json!(4);
            bytes.clear();
            for line in lines {
                bytes.extend_from_slice(&serde_json::to_vec(&line).expect("rewritten JSON"));
                bytes.push(b'\n');
            }
            row.records_sha256 = Sha256Digest::of(bytes).to_hex();
            let mut manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
            manifest["artifacts"][0]["sha256"] = json!(row.records_sha256);
            row.manifest = serde_json::to_string(&manifest).expect("consistent artifact hash");
            altered = true;
        }
        true
    });
    assert!(altered);
    rejected_without_output(&malformed);

    let rows = ExperimentCatalog::read(&out.join(EXPERIMENT_CATALOG_FILE))
        .expect("catalog")
        .runs()
        .expect("rows");
    let last = rows.iter().max_by_key(|row| row.ordinal).expect("last run");
    let path = out
        .join(RUNS_DIR)
        .join(format!("run-{:06}.ndjson", last.ordinal));
    let mut bytes = fs::read(&path).expect("late artifact");
    bytes.extend_from_slice(b"damaged final artifact\n");
    fs::write(path, bytes).expect("controlled checksum corruption");
    rejected_without_output(&out);
}

#[test]
fn an_experiment_without_recorded_metrics_is_refused_without_output() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("no-metrics");
    let experiment = design(small_config(), 7, 0, TREATMENTS, SEEDS);
    run(&experiment, &root.join("experiment"));
    rejected_without_output(&root.join("experiment"));
}

#[test]
fn retained_worlds_keep_trajectories_readable_and_validate_recorded_checkpoints() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("retained-worlds");
    let experiment = design(small_config(), 7, 2, TREATMENTS, SEEDS);
    let ordinary = root.join("ordinary");
    run(&experiment, &ordinary);
    let kept = root.join("kept");
    let outcome = flife_cli::experiment::run_ensemble(
        &experiment,
        &kept,
        &flife_cli::EnsembleOptions {
            cpu_workers: Some(NonZeroUsize::MIN),
            controllers: ControllerChoice::Cpu,
            retain_worlds: true,
            ..flife_cli::EnsembleOptions::default()
        },
        |_| {},
    )
    .expect("real ensemble with retained worlds");
    assert!(matches!(outcome, flife_cli::EnsembleOutcome::Complete(_)));
    let before = snapshot(&kept);
    let records = read(&kept);
    let (_, samples) = raw_samples(&kept);
    verify_points(&experiment, &records, &samples);
    let points = |records: Vec<Value>| {
        records
            .into_iter()
            .filter(|record| record["record"] == "point")
            .collect::<Vec<_>>()
    };
    assert_eq!(points(records), points(read(&ordinary)));
    assert_eq!(snapshot(&kept), before);

    // The trajectory consumes the verified NDJSON. Its independent metric
    // archive does not require the much larger retained world directories.
    let archive = root.join("records-only");
    copy_catalog(&experiment, &kept, &archive, |_, _| true);
    assert_eq!(points(read(&archive)), points(read(&ordinary)));

    let duplicated = root.join("duplicate-artifact");
    copy_catalog(&experiment, &kept, &duplicated, |row, _| {
        let mut manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
        let records = manifest["artifacts"][0].clone();
        manifest["artifacts"]
            .as_array_mut()
            .expect("artifacts")
            .push(records);
        row.manifest = serde_json::to_string(&manifest).expect("manifest JSON");
        true
    });
    rejected_without_output(&duplicated);

    let malformed = root.join("invalid-checkpoint");
    let mut altered = false;
    copy_catalog(&experiment, &kept, &malformed, |row, bytes| {
        if altered {
            return true;
        }
        let mut lines: Vec<Value> = std::str::from_utf8(bytes)
            .expect("UTF-8")
            .lines()
            .map(|line| serde_json::from_str(line).expect("record"))
            .collect();
        let checkpoint = lines
            .iter_mut()
            .find(|record| record["record"] == "checkpoint")
            .expect("retained run publishes a checkpoint");
        checkpoint["tick"] = json!(8);
        bytes.clear();
        for line in lines {
            bytes.extend_from_slice(&serde_json::to_vec(&line).expect("record JSON"));
            bytes.push(b'\n');
        }
        row.records_sha256 = Sha256Digest::of(bytes).to_hex();
        let mut manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
        manifest["artifacts"][0]["sha256"] = json!(row.records_sha256);
        row.manifest = serde_json::to_string(&manifest).expect("manifest JSON");
        altered = true;
        true
    });
    assert!(altered);
    rejected_without_output(&malformed);
}

fn reader_peak(directory: &Path) -> (usize, u64) {
    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let mut points = 0;
    trajectories::trajectories(directory, |record| {
        let value = serde_json::to_value(record).expect("one streamed record");
        points += u64::from(value["record"] == "point");
        Ok(())
    })
    .expect("stream trajectories");
    (ALLOC.peak_usage().saturating_sub(base), points)
}

#[test]
fn long_recordings_and_many_emitted_points_do_not_accumulate_in_memory() {
    let _serial = SERIAL.lock().expect("isolated allocator measurement");
    let root = directory("memory");
    let memory_design = |ticks| {
        let mut config = small_config();
        config.world.width = 8.0;
        config.world.height = 8.0;
        config.world.grid_width = 8;
        config.world.grid_height = 8;
        config.sensors.maximum_scale_world_units = 8.0;
        config.population.initial_count = 4;
        config.population.maximum_count = 8;
        config.population.initial_energy = 100.0;
        config.sources.count = 0;
        config.sources.sigma_world_units = 1.0;
        design(
            config,
            ticks,
            1,
            "[[conditions]]\nname = \"replicate\"",
            "discovery = [7]",
        )
    };
    let warm = root.join("warm");
    run(&memory_design(2), &warm);
    reader_peak(&warm);
    let short = root.join("short");
    run(&memory_design(32), &short);
    let (short_peak, short_points) = reader_peak(&short);
    assert_eq!(short_points, 32 * 5);
    let long = root.join("long");
    run(&memory_design(4096), &long);
    let recorded_bytes: u64 = fs::read_dir(long.join(RUNS_DIR))
        .expect("run artifacts")
        .map(|entry| entry.expect("artifact").metadata().expect("length").len())
        .sum();
    assert!(
        recorded_bytes > 8 * 1024 * 1024,
        "substantial real history: {recorded_bytes}"
    );
    let (long_peak, long_points) = reader_peak(&long);
    assert_eq!(long_points, 4096 * 5);
    assert!(
        long_peak <= short_peak + 2 * 1024 * 1024,
        "streamed history must stay bounded: short {short_peak}, long {long_peak}, files {recorded_bytes}"
    );
}
