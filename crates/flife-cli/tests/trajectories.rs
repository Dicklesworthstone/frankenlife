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
    ControllerChoice, Disk, EXPERIMENT_CATALOG_FILE, Experiment, ExperimentOptions, RunResult, Spec,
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
const SAMPLED_MEASURES: [&str; 8] = [
    "mean_speed",
    "moving_fraction",
    "occupied_fraction",
    "organism_morisita",
    "organism_morans_i",
    "field_gini",
    "field_morans_i",
    "field_top_decile_share",
];
const CARRIER_MEASURES: [&str; 2] = ["nutrient_energy", "trail_energy"];
const REGIONAL_MEASURES: [&str; 8] = [
    "region_live",
    "region_lineages_alive",
    "region_cells",
    "region_organism_energy",
    "region_field_energy",
    "region_nutrient_energy",
    "region_trail_energy",
    "region_total_energy",
];
const CUMULATIVE_MEASURES: [&str; 9] = [
    "cumulative_births",
    "cumulative_deaths",
    "cumulative_attempted_births",
    "cumulative_refused_births",
    "cumulative_emission_paid",
    "cumulative_uptake_granted",
    "cumulative_injected",
    "cumulative_removed",
    "cumulative_dissipated",
];
const REGION: Disk = Disk {
    center: [0.5, 0.5],
    radius: 1.0,
};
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

fn regional_design(
    config: RunConfig,
    ticks: u64,
    every: u64,
    conditions: &str,
    seeds: &str,
) -> Experiment {
    let base = validate(config.clone())
        .expect("regional base")
        .canonical_toml();
    let mut spec = design(config, ticks, every, conditions, seeds).spec;
    spec.extra_measures = REGIONAL_MEASURES.map(str::to_owned).to_vec();
    spec.measurement_region = Some(REGION);
    spec.regional_metrics = true;
    Experiment::new(spec, &base).expect("regional sampling design")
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

fn read_selected(directory: &Path, names: &[&str]) -> Vec<Value> {
    let names: Vec<_> = names.iter().map(|name| (*name).to_owned()).collect();
    let mut records = Vec::new();
    trajectories::trajectories_with_measures(directory, &names, |record| {
        records.push(serde_json::to_value(record).expect("selected trajectory JSON"));
        Ok(())
    })
    .expect("read selected trajectories");
    records
}

fn read_per_seed(directory: &Path, names: &[&str]) -> Vec<Value> {
    let options = trajectories::TrajectoryOptions {
        measures: names.iter().map(|name| (*name).to_owned()).collect(),
        per_seed: true,
    };
    let mut records = Vec::new();
    trajectories::trajectories_with_options(directory, &options, |record| {
        records.push(serde_json::to_value(record).expect("per-seed trajectory JSON"));
        Ok(())
    })
    .expect("read per-seed trajectories");
    assert_eq!(records[0]["per_seed"], true);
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
        "nutrient_energy" => sample["window"]["holdings"]["field_carriers"]["nutrient"].as_f64(),
        "trail_energy" => sample["window"]["holdings"]["field_carriers"]["trail"].as_f64(),
        "organism_energy" => sample["window"]["holdings"]["organisms"].as_f64(),
        "live_lineages" => sample["lineages"]["alive"].as_f64(),
        "lineage_entropy" => sample["lineages"]["entropy"].as_f64(),
        "mean_speed" => sample["sampled"]["motility"]["mean_speed"].as_f64(),
        "moving_fraction" => sample["sampled"]["motility"]["moving"].as_f64(),
        "occupied_fraction" => sample["sampled"]["dispersion"]["occupied"].as_f64(),
        "organism_morisita" => sample["sampled"]["dispersion"]["morisita"].as_f64(),
        "organism_morans_i" => sample["sampled"]["dispersion"]["morans_i"].as_f64(),
        "field_gini" => sample["sampled"]["resources"]["gini"].as_f64(),
        "field_morans_i" => sample["sampled"]["resources"]["morans_i"].as_f64(),
        "field_top_decile_share" => sample["sampled"]["resources"]["top_decile_share"].as_f64(),
        "region_live" => sample["region"]["organisms"].as_f64(),
        "region_lineages_alive" => sample["region"]["lineages"].as_f64(),
        "region_cells" => sample["region"]["cells"].as_f64(),
        "region_organism_energy" => sample["region"]["organism_energy"].as_f64(),
        "region_field_energy" => sample["region"]["field_energy"].as_f64(),
        "region_nutrient_energy" => sample["region"]["field_carriers"]["nutrient"].as_f64(),
        "region_trail_energy" => sample["region"]["field_carriers"]["trail"].as_f64(),
        "region_total_energy" => sample["region"]["total_energy"].as_f64(),
        _ => panic!("unexpected measure {measure}"),
    }
}

fn cumulative_field(measure: &str) -> (&'static str, bool) {
    match measure {
        "cumulative_births" => ("/window/tally/births", true),
        "cumulative_deaths" => ("/window/tally/deaths", true),
        "cumulative_attempted_births" => ("/window/attempted_births", true),
        "cumulative_refused_births" => ("/window/tally/refused_births", true),
        "cumulative_emission_paid" => ("/window/tally/emission_paid", false),
        "cumulative_uptake_granted" => ("/window/uptake/granted", false),
        "cumulative_injected" => ("/window/injected", false),
        "cumulative_removed" => ("/window/removed", false),
        "cumulative_dissipated" => ("/window/dissipated", false),
        _ => panic!("unexpected cumulative measure {measure}"),
    }
}

// Deliberately rescan each entire prefix, independently of the reader's fixed
// per-run accumulators. Counts use a wider integer before the one conversion.
fn observation(samples: &BTreeMap<u64, Value>, tick: u64, measure: &str) -> Option<f64> {
    let sample = samples.get(&tick)?;
    if !CUMULATIVE_MEASURES.contains(&measure) {
        return value(sample, measure);
    }
    let (path, count) = cumulative_field(measure);
    if count {
        let total: u128 = samples
            .range(..=tick)
            .map(|(_, sample)| {
                u128::from(sample.pointer(path).and_then(Value::as_u64).expect("count"))
            })
            .sum();
        Some(total as f64)
    } else {
        Some(
            samples
                .range(..=tick)
                .map(|(_, sample)| {
                    sample
                        .pointer(path)
                        .and_then(Value::as_f64)
                        .expect("energy")
                })
                .sum(),
        )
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
        assert!(
            MEASURES.contains(&measure)
                || SAMPLED_MEASURES.contains(&measure)
                || CARRIER_MEASURES.contains(&measure)
                || REGIONAL_MEASURES.contains(&measure)
                || CUMULATIVE_MEASURES.contains(&measure)
        );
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
        let mut seed_values = Vec::new();
        for &seed in seeds {
            let control = samples
                .get(&(experiment.spec.control.clone(), split.to_owned(), seed))
                .filter(|samples| samples.contains_key(&tick));
            let treatment = samples
                .get(&(condition.to_owned(), split.to_owned(), seed))
                .filter(|samples| samples.contains_key(&tick));
            let control_value = control.and_then(|history| observation(history, tick, measure));
            let treatment_value = treatment.and_then(|history| observation(history, tick, measure));
            seed_values.push(json!({
                "seed": seed,
                "control": control_value,
                "condition": treatment_value,
                "delta": control_value.zip(treatment_value).map(|(a, b)| b - a),
                "control_observed": control.is_some(),
                "condition_observed": treatment.is_some(),
            }));
            match (control, treatment) {
                (Some(control), Some(treatment)) => {
                    match (
                        observation(control, tick, measure),
                        observation(treatment, tick, measure),
                    ) {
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
        if records[0]["per_seed"] == true {
            assert!(
                point.get("seed_values").is_some(),
                "every point in a per-seed stream must include its observations"
            );
        }
        if let Some(actual) = point.get("seed_values") {
            assert_eq!(
                actual,
                &json!(seed_values),
                "raw seed observations at {tick}"
            );
        }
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
    for per_seed in [false, true] {
        let mut emitted = 0;
        let result = trajectories::trajectories_with_options(
            directory,
            &trajectories::TrajectoryOptions {
                per_seed,
                ..trajectories::TrajectoryOptions::default()
            },
            |_| {
                emitted += 1;
                Ok(())
            },
        );
        assert!(result.is_err(), "invalid recording must be refused");
        assert_eq!(emitted, 0, "validation must precede every output callback");
    }
    let output = cli(directory);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty(), "no partial scientific NDJSON");
}

fn rejected_selected_without_output(directory: &Path, measures: &[&str]) -> String {
    let measures: Vec<_> = measures.iter().map(|name| (*name).to_owned()).collect();
    let mut emitted = 0;
    let error = trajectories::trajectories_with_measures(directory, &measures, |_| {
        emitted += 1;
        Ok(())
    })
    .expect_err("invalid selected observation");
    assert_eq!(
        emitted, 0,
        "validation precedes all output, including late errors"
    );
    error.to_string()
}

fn rewrite_metric_records(
    row: &mut CatalogedRun,
    bytes: &mut Vec<u8>,
    mut edit: impl FnMut(&mut Value),
) {
    rewrite_records(row, bytes, |record| {
        if record["record"] == "metrics" {
            edit(record);
        }
    });
}

fn rewrite_records(row: &mut CatalogedRun, bytes: &mut Vec<u8>, mut edit: impl FnMut(&mut Value)) {
    let mut records: Vec<Value> = std::str::from_utf8(bytes)
        .expect("source UTF-8")
        .lines()
        .map(|line| serde_json::from_str(line).expect("source JSON"))
        .collect();
    bytes.clear();
    for record in &mut records {
        edit(record);
        bytes.extend_from_slice(&serde_json::to_vec(record).expect("rewritten JSON"));
        bytes.push(b'\n');
    }
    row.records_sha256 = Sha256Digest::of(bytes).to_hex();
    let mut manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
    manifest["artifacts"][0]["sha256"] = json!(row.records_sha256);
    row.manifest = serde_json::to_string(&manifest).expect("updated manifest");
}

fn check_unequal_cumulative_windows(experiment: &Experiment, out: &Path, destination: &Path) {
    // Re-bin selected totals on one side while preserving endpoint state and
    // render epochs. At tick 4 this side has one [0, 4] window; its control
    // has two [0, 2], [2, 4] windows. Both prefixes still cover [0, 4].
    copy_catalog(experiment, out, destination, |row, bytes| {
        if row.condition == "local" {
            let mut records: Vec<Value> = std::str::from_utf8(bytes)
                .expect("UTF-8")
                .lines()
                .map(|line| serde_json::from_str(line).expect("JSON"))
                .collect();
            let first = records
                .iter()
                .find(|record| record["record"] == "metrics" && record["tick"] == 2)
                .expect("first window")
                .clone();
            records.retain(|record| record["record"] != "metrics" || record["tick"] != 2);
            let second = records
                .iter_mut()
                .find(|record| record["record"] == "metrics" && record["tick"] == 4)
                .expect("second window");
            second["window"]["from"] = json!(0);
            second["window"]["tally"]["ticks"] = json!(4);
            for name in CUMULATIVE_MEASURES {
                let (path, count) = cumulative_field(name);
                let left = first.pointer(path).expect("first total");
                let right = second.pointer_mut(path).expect("second total");
                *right = if count {
                    json!(left.as_u64().expect("count") + right.as_u64().expect("count"))
                } else {
                    json!(left.as_f64().expect("energy") + right.as_f64().expect("energy"))
                };
            }
            bytes.clear();
            for record in records {
                bytes.extend_from_slice(&serde_json::to_vec(&record).expect("rebinned JSON"));
                bytes.push(b'\n');
            }
            row.records_sha256 = Sha256Digest::of(bytes).to_hex();
            let mut manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
            manifest["artifacts"][0]["sha256"] = json!(row.records_sha256);
            row.manifest = serde_json::to_string(&manifest).expect("rebound artifact");
        }
        true
    });
    let (_, samples) = raw_samples(destination);
    let records = read_selected(destination, &CUMULATIVE_MEASURES);
    verify_points(experiment, &records, &samples);
    for point in records.iter().filter(|record| record["record"] == "point") {
        assert_eq!(point["undefined_seeds"], json!([]));
        if point["condition"] == "local" && point["tick"] == 2 {
            assert_eq!(point["n"], 0);
            assert!(point["condition_mean"].is_null(), "no interpolation");
        } else if point["measure"] == "cumulative_injected" && point["tick"] == 7 {
            assert_eq!(point["condition_mean"], 8.0);
            assert_eq!(point["delta_mean"], 8.0);
        }
    }
}

/// A named way of damaging one metric record.
type Mutation = (&'static str, fn(&mut Value));

#[test]
fn cumulative_fields_are_checked_only_when_selected_and_overflow_emits_nothing() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("cumulative-validation");
    let out = root.join("genuine");
    let experiment = design(
        small_config(),
        6,
        2,
        "[[conditions]]\nname = \"replicate\"",
        "discovery = [11]",
    );
    run(&experiment, &out);
    let defaults: Vec<_> = read(&out)
        .into_iter()
        .filter(|record| record["record"] == "point")
        .collect();
    let mutations: [Mutation; 14] = [
        ("missing-births", |record| {
            record["window"]["tally"]
                .as_object_mut()
                .expect("tally")
                .remove("births");
        }),
        ("null-deaths", |record| {
            record["window"]["tally"]["deaths"] = Value::Null
        }),
        ("negative-births", |record| {
            record["window"]["tally"]["births"] = json!(-1)
        }),
        ("fractional-attempts", |record| {
            record["window"]["attempted_births"] = json!(0.5)
        }),
        ("missing-refusals", |record| {
            record["window"]["tally"]
                .as_object_mut()
                .expect("tally")
                .remove("refused_births");
        }),
        ("invalid-emission", |record| {
            record["window"]["tally"]["emission_paid"] = json!("invalid")
        }),
        ("negative-uptake", |record| {
            record["window"]["uptake"]["granted"] = json!(-1.0)
        }),
        ("null-injected", |record| {
            record["window"]["injected"] = Value::Null
        }),
        ("missing-removed", |record| {
            record["window"]
                .as_object_mut()
                .expect("window")
                .remove("removed");
        }),
        ("negative-dissipated", |record| {
            record["window"]["dissipated"] = json!(-1.0)
        }),
        ("wrong-tick-count", |record| {
            record["window"]["tally"]["ticks"] = json!(1)
        }),
        ("missing-tick-count", |record| {
            record["window"]["tally"]
                .as_object_mut()
                .expect("tally")
                .remove("ticks");
        }),
        ("count-overflow", |record| {
            record["window"]["tally"]["births"] =
                json!(if record["tick"] == 2 { u64::MAX } else { 1 });
        }),
        ("energy-overflow", |record| {
            record["window"]["injected"] = json!(f64::MAX)
        }),
    ];
    for (label, mutation) in mutations {
        let changed = root.join(label);
        copy_catalog(&experiment, &out, &changed, |row, bytes| {
            rewrite_metric_records(row, bytes, |record| {
                if label.ends_with("overflow") || record["tick"] == 6 {
                    mutation(record);
                }
            });
            true
        });
        let error = rejected_selected_without_output(&changed, &CUMULATIVE_MEASURES);
        if label.ends_with("overflow") {
            assert!(error.contains("overflows"), "{label}: {error}");
        }
        let unchanged: Vec<_> = read(&changed)
            .into_iter()
            .filter(|record| record["record"] == "point")
            .collect();
        assert_eq!(
            unchanged, defaults,
            "{label}: defaults consume no new fields"
        );
    }

    let precise = root.join("exact-count-prefix");
    copy_catalog(&experiment, &out, &precise, |row, bytes| {
        rewrite_metric_records(row, bytes, |record| {
            record["window"]["tally"]["births"] =
                json!(if record["tick"] == 2 { 1_u64 << 53 } else { 1 });
            record["window"]["uptake"] = Value::Null;
        });
        true
    });
    let selected = read_selected(&precise, &["cumulative_births"]);
    let (_, samples) = raw_samples(&precise);
    verify_points(&experiment, &selected, &samples);
    let last = selected
        .iter()
        .find(|record| record["record"] == "point" && record["tick"] == 6)
        .expect("last cumulative observation");
    assert_eq!(
        last["control_mean"],
        ((1_u64 << 53) + 2) as f64,
        "convert after integer accumulation, preserving two one-birth windows"
    );
    assert_eq!(last["delta_mean"], 0.0);
    assert_eq!(last["undefined_seeds"], json!([]));
    rejected_selected_without_output(&precise, &["cumulative_uptake_granted"]);

    let gap = root.join("missing-initial-interval");
    copy_catalog(&experiment, &out, &gap, |row, bytes| {
        rewrite_metric_records(row, bytes, |record| {
            if record["tick"] == 2 {
                record["window"]["from"] = json!(1);
            }
        });
        true
    });
    assert!(
        rejected_selected_without_output(&gap, &["cumulative_births"])
            .contains("contiguous metric windows from tick 0")
    );
}

#[test]
fn regional_recovery_trajectories_separate_local_and_remote_changes_and_preserve_legacy_runs() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("regional-recovery");
    let mut config = small_config();
    config.sources.count = 0;
    config.world.diffusion = 0.0;
    config.world.decay_per_second = 0.0;
    config.field_initialization.energy_per_cell = 2.0;
    config.chemistry.uptake_capacity_per_second = 0.0;
    let conditions = r#"
[[conditions]]
name = "local"
[[conditions.interventions]]
kind = "inject-energy"
tick = 2
cell = [15, 0]
amount = 8.0

[[conditions]]
name = "remote"
[[conditions.interventions]]
kind = "inject-energy"
tick = 2
cell = [8, 8]
amount = 8.0
"#;
    let experiment = regional_design(config.clone(), 7, 2, conditions, SEEDS);
    let out = root.join("recorded");
    run(&experiment, &out);
    let before = snapshot(&out);
    let (rows, samples) = raw_samples(&out);
    let mut names = REGIONAL_MEASURES.to_vec();
    names.extend(["field_energy", "mean_speed"]);
    names.extend(CUMULATIVE_MEASURES);
    let records = read_selected(&out, &names);
    verify_points(&experiment, &records, &samples);
    assert_eq!(records[0]["measurement_region"], json!(REGION));
    assert_eq!(records[0]["measures"], json!(names));
    for (index, name) in CUMULATIVE_MEASURES.iter().enumerate() {
        let definition = records[0]["definitions"]
            .as_array()
            .expect("definitions")
            .iter()
            .find(|definition| definition["name"] == *name)
            .expect("cumulative definition");
        assert_eq!(
            definition["basis"],
            "complete: cumulative sum of recorded contiguous metric-window totals from tick 0 through the observed tick"
        );
        assert_eq!(
            definition["units"],
            match index {
                0 => "births",
                1 => "deaths",
                2 => "viable birth attempts",
                3 => "capacity-refused births",
                _ => "ecological energy",
            }
        );
    }
    for condition in ["local", "remote"] {
        for split in [DISCOVERY, HELD_OUT] {
            let points: Vec<_> = records
                .iter()
                .filter(|record| {
                    record["record"] == "point"
                        && record["condition"] == condition
                        && record["split"] == split
                        && record["measure"] == "region_field_energy"
                })
                .collect();
            assert_eq!(
                points
                    .iter()
                    .map(|point| point["tick"].as_u64().expect("tick"))
                    .collect::<Vec<_>>(),
                [2, 4, 6, 7]
            );
            for point in points {
                let after = point["tick"].as_u64().expect("tick") > 2;
                assert_eq!(
                    point["control_mean"], 10.0,
                    "five known seam cells at energy two"
                );
                assert_eq!(
                    point["delta_mean"],
                    if after && condition == "local" {
                        8.0
                    } else {
                        0.0
                    }
                );
            }
        }
    }
    for point in records.iter().filter(|record| record["record"] == "point") {
        if point["measure"] == "cumulative_injected" {
            assert_eq!(point["control_mean"], 0.0, "a defined zero prefix");
            assert_eq!(
                point["condition_mean"],
                if point["tick"].as_u64().expect("tick") > 2 {
                    8.0
                } else {
                    0.0
                }
            );
            assert_eq!(point["undefined_seeds"], json!([]));
        }
        if point["measure"] == "field_energy" {
            assert_eq!(
                point["delta_mean"],
                if point["tick"].as_u64().expect("tick") > 2 {
                    8.0
                } else {
                    0.0
                }
            );
        }
        if point["measure"] == "region_cells" {
            assert_eq!(point["control_mean"], 5.0);
            assert_eq!(point["condition_mean"], 5.0);
        }
        if point["measure"] == "region_trail_energy" {
            assert_eq!(point["n"], 0);
            assert!(point["delta_mean"].is_null());
            assert!(
                !point["undefined_seeds"]
                    .as_array()
                    .expect("seeds")
                    .is_empty()
            );
        }
    }
    let output = common::output(
        Command::new(env!("CARGO_BIN_EXE_flife"))
            .arg("trajectories")
            .arg(&out)
            .args([
                "--measure",
                "region_field_energy,cumulative_injected,field_energy,cumulative_injected",
            ]),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let cli_records: Vec<Value> = std::str::from_utf8(&output.stdout)
        .expect("UTF-8")
        .lines()
        .map(|line| serde_json::from_str(line).expect("CLI JSON"))
        .collect();
    assert_eq!(
        cli_records,
        read_selected(
            &out,
            &["region_field_energy", "cumulative_injected", "field_energy"]
        )
    );
    assert_eq!(snapshot(&out), before);
    for condition in ["local", "remote"] {
        let history = &samples[&(condition.into(), DISCOVERY.into(), 11)];
        assert_eq!(history[&7]["window"]["injected"], 0.0);
        assert_eq!(
            observation(history, 7, "cumulative_injected"),
            Some(8.0),
            "the final partial window is not the cumulative prefix"
        );
    }
    assert_eq!(read(&out), read_selected(&out, &MEASURES));

    check_unequal_cumulative_windows(&experiment, &out, &root.join("unequal-windows"));

    // The same endpoint-only design still has complete global trajectories;
    // none of its earlier unrecorded local history can be reconstructed here.
    let base = validate(config).expect("base").canonical_toml();
    let mut spec = experiment.spec.clone();
    spec.regional_metrics = false;
    let legacy = Experiment::new(spec, &base).expect("endpoint-only design");
    let legacy_dir = root.join("endpoint-only");
    run(&legacy, &legacy_dir);
    let (legacy_rows, legacy_samples) = raw_samples(&legacy_dir);
    assert!(read(&legacy_dir)[0].get("measurement_region").is_none());
    let cumulative = read_selected(&legacy_dir, &CUMULATIVE_MEASURES);
    verify_points(&legacy, &cumulative, &legacy_samples);
    assert!(
        cumulative[0].get("measurement_region").is_none(),
        "complete window totals do not require regional sampling"
    );
    for row in &rows {
        let original = legacy_rows
            .iter()
            .find(|original| original.ordinal == row.ordinal)
            .expect("same world");
        let observed: RunResult = serde_json::from_str(&row.result).expect("observed result");
        let original: RunResult = serde_json::from_str(&original.result).expect("original result");
        assert_eq!(
            observed.digest, original.digest,
            "sampling leaves the world unchanged"
        );
    }
    let mut emitted = 0;
    let error = trajectories::trajectories_with_measures(
        &legacy_dir,
        &["region_field_energy".to_owned()],
        |_| {
            emitted += 1;
            Ok(())
        },
    )
    .expect_err("endpoint-only histories have no regional trajectory");
    assert!(
        error
            .to_string()
            .contains("regional trajectories were not recorded")
    );
    assert_eq!(emitted, 0);
}

#[test]
fn regional_trajectories_keep_enabled_zero_trails_and_partial_history_distinct() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("regional-trails");
    let mut config = small_config();
    config.model = "field-ecology-v2".into();
    config.sources.count = 0;
    config.field_initialization.energy_per_cell = 8.0;
    config.v2 = Some(flife_core::V2Config {
        profile: "minimal".into(),
        enabled_features: vec!["dual-carrier-trails".into()],
        ..Default::default()
    });
    let conditions = r#"
[[conditions]]
name = "pulse"
[[conditions.interventions]]
kind = "inject-trail-region"
tick = 2
center = [0.5, 0.5]
radius = 1.0
amount = 2.0
direction = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

[[conditions]]
name = "unavailable"
[conditions.set]
"execution.command_durability" = "write-ahead-before-apply"
"#;
    let experiment = regional_design(config, 5, 2, conditions, SEEDS);
    let out = root.join("genuine");
    run(&experiment, &out);
    let (_, samples) = raw_samples(&out);
    let records = read_selected(&out, &["region_trail_energy"]);
    verify_points(&experiment, &records, &samples);
    for point in records.iter().filter(|record| record["record"] == "point") {
        if point["condition"] == "unavailable" {
            assert_eq!(point["n"], 0);
            assert!(
                point["undefined_seeds"]
                    .as_array()
                    .expect("undefined")
                    .is_empty()
            );
            assert!(
                !point["unpaired_seeds"]
                    .as_array()
                    .expect("unpaired")
                    .is_empty()
            );
        } else {
            assert_eq!(
                point["control_mean"], 0.0,
                "enabled empty trail is measured"
            );
            assert!(
                point["undefined_seeds"]
                    .as_array()
                    .expect("undefined")
                    .is_empty()
            );
            if point["tick"] == 2 {
                assert_eq!(point["condition_mean"], 0.0);
            } else {
                assert!(point["condition_mean"].as_f64().expect("trail") > 0.0);
            }
        }
    }
    let partial = root.join("missing-seed");
    copy_catalog(&experiment, &out, &partial, |row, _| {
        !(row.condition == "pulse" && row.split == DISCOVERY && row.seed == 12)
    });
    let (_, samples) = raw_samples(&partial);
    let records = read_selected(&partial, &REGIONAL_MEASURES);
    verify_points(&experiment, &records, &samples);
    assert!(records.iter().any(|record| record["record"] == "point"
        && record["condition"] == "pulse"
        && record["split"] == DISCOVERY
        && record["measure"] == "region_trail_energy"
        && record["paired_seeds"] == json!([11])
        && record["unpaired_seeds"] == json!([12])));
}

#[test]
fn declared_regional_payloads_are_checked_before_output_even_for_global_measures() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("regional-validation");
    let mut config = small_config();
    config.model = "field-ecology-v2".into();
    config.sources.count = 0;
    config.field_initialization.energy_per_cell = 8.0;
    config.v2 = Some(flife_core::V2Config {
        profile: "minimal".into(),
        enabled_features: vec!["dual-carrier-trails".into()],
        ..Default::default()
    });
    let experiment = regional_design(
        config,
        4,
        2,
        "[[conditions]]\nname = \"treatment\"",
        "discovery = [11]\nheld_out = []",
    );
    let out = root.join("genuine");
    run(&experiment, &out);
    type Mutation = (&'static str, fn(&mut Value));
    let mutations: [Mutation; 11] = [
        ("missing-region", |record| {
            record.as_object_mut().expect("record").remove("region");
        }),
        ("null-region", |record| {
            record["region"] = Value::Null;
        }),
        ("negative-energy", |record| {
            record["region"]["organism_energy"] = json!(-1.0);
        }),
        ("impossible-organisms", |record| {
            record["region"]["organisms"] =
                json!(record["population"]["live"].as_u64().expect("live") + 1);
        }),
        ("impossible-lineages", |record| {
            record["region"]["lineages"] =
                json!(record["region"]["organisms"].as_u64().expect("organisms") + 1);
        }),
        ("wrong-total", |record| {
            record["region"]["total_energy"] = json!(-0.5);
        }),
        ("no-cells", |record| {
            record["region"]["cells"] = json!(0);
        }),
        ("missing-trail", |record| {
            record["region"]["field_carriers"]
                .as_object_mut()
                .expect("carriers")
                .remove("trail");
        }),
        ("absent-trail", |record| {
            record["region"]["field_carriers"]["trail"] = Value::Null;
        }),
        ("changing-coverage", |record| {
            if record["tick"] == 2 {
                record["region"]["cells"] = json!(6);
            }
        }),
        ("endpoint-disagrees", |record| {
            record["region"]["cells"] = json!(6);
        }),
    ];
    for (label, edit) in mutations {
        let altered = root.join(label);
        copy_catalog(&experiment, &out, &altered, |row, bytes| {
            rewrite_metric_records(row, bytes, edit);
            true
        });
        rejected_without_output(&altered);
        let mut emitted = 0;
        assert!(
            trajectories::trajectories_with_measures(
                &altered,
                &["region_total_energy".to_owned()],
                |_| {
                    emitted += 1;
                    Ok(())
                },
            )
            .is_err(),
            "{label}"
        );
        assert_eq!(emitted, 0, "{label}");
    }
    // Match the corrupt endpoint as well, so the grid bound is independently
    // exercised rather than being caught only by final-sample agreement.
    let oversized = root.join("coverage-exceeds-grid");
    copy_catalog(&experiment, &out, &oversized, |row, bytes| {
        rewrite_metric_records(row, bytes, |record| {
            record["region"]["cells"] = json!(257);
        });
        let mut result: Value = serde_json::from_str(&row.result).expect("result");
        result["measures"]["region"]["cells"] = json!(257);
        row.result = serde_json::to_string(&result).expect("changed result");
        let mut manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
        manifest["results"]["result"] = result;
        row.manifest = serde_json::to_string(&manifest).expect("changed manifest");
        true
    });
    let mut emitted = 0;
    let error = trajectories::trajectories(&oversized, |_| {
        emitted += 1;
        Ok(())
    })
    .expect_err("regional coverage must fit the recorded grid");
    assert!(
        error
            .to_string()
            .contains("regional field coverage exceeds its recorded grid")
    );
    assert_eq!(emitted, 0);

    // This exact rounding case is also exercised by the engine's independent
    // carrier fixture: 2^54 + 2 + 2 rounds down when interleaved, while summing
    // the two small trail cells first preserves four. Preserve both readings.
    let rounded = root.join("native-summation-roundoff");
    let large = 18_014_398_509_481_984.0;
    copy_catalog(&experiment, &out, &rounded, |row, bytes| {
        rewrite_metric_records(row, bytes, |record| {
            if record["tick"] != 2 {
                return;
            }
            record["region"]["field_energy"] = json!(large);
            record["region"]["field_carriers"] = json!({"nutrient": large, "trail": 4.0});
            let organisms = record["region"]["organism_energy"]
                .as_f64()
                .expect("organisms");
            record["region"]["total_energy"] = json!(organisms + large);
            record["window"]["holdings"]["field"] = json!(large + 4.0);
            record["window"]["holdings"]["field_carriers"] =
                json!({"nutrient": large, "trail": 4.0});
        });
        true
    });
    let records = read_selected(&rounded, &["region_field_energy", "region_trail_energy"]);
    let first = records
        .iter()
        .find(|record| {
            record["record"] == "point"
                && record["tick"] == 2
                && record["measure"] == "region_field_energy"
        })
        .expect("rounded observation");
    assert_eq!(first["control_mean"], large);
    assert_eq!(first["condition_mean"], large);
}

#[test]
fn regional_sampling_declarations_bind_the_design_manifest_and_recorded_disk() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("regional-declarations");
    let experiment = regional_design(
        small_config(),
        4,
        2,
        "[[conditions]]\nname = \"treatment\"",
        "discovery = [11]\nheld_out = []",
    );
    let out = root.join("genuine");
    run(&experiment, &out);
    type Mutation = (&'static str, fn(&mut Value));
    let start_mutations: [Mutation; 3] = [
        ("missing-start-disk", |metrics| {
            metrics
                .as_object_mut()
                .expect("metrics")
                .remove("measurement_region");
        }),
        ("changed-start-disk", |metrics| {
            metrics["measurement_region"]["center"][0] = json!(15.5);
        }),
        ("invalid-start-disk", |metrics| {
            metrics["measurement_region"] = Value::Null;
        }),
    ];
    for (label, edit) in start_mutations {
        let altered = root.join(label);
        copy_catalog(&experiment, &out, &altered, |row, bytes| {
            rewrite_records(row, bytes, |record| {
                if record["record"] == "start" {
                    edit(&mut record["metrics"]);
                }
            });
            true
        });
        rejected_without_output(&altered);
    }
    let manifest_mutations: [Mutation; 4] = [
        ("missing-sampling-flag", |provenance| {
            provenance
                .as_object_mut()
                .expect("provenance")
                .remove("regional_metrics");
        }),
        ("disabled-sampling", |provenance| {
            provenance["regional_metrics"] = json!(false);
        }),
        ("invalid-sampling-flag", |provenance| {
            provenance["regional_metrics"] = json!("true");
        }),
        ("changed-manifest-disk", |provenance| {
            provenance["measurement_region"]["radius"] = json!(2.0);
        }),
    ];
    for (label, edit) in manifest_mutations {
        let altered = root.join(label);
        copy_catalog(&experiment, &out, &altered, |row, _| {
            let mut manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
            edit(&mut manifest["provenance"]);
            row.manifest = serde_json::to_string(&manifest).expect("manifest JSON");
            true
        });
        rejected_without_output(&altered);
    }
}

#[test]
fn carrier_trajectories_distinguish_absent_empty_and_recovered_trails() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("carriers");
    let seeds = "discovery = [11]\nheld_out = [21]";
    let absent = design(
        small_config(),
        2,
        1,
        "[[conditions]]\nname = \"treatment\"",
        seeds,
    );
    let absent_dir = root.join("absent");
    run(&absent, &absent_dir);
    let (_, samples) = raw_samples(&absent_dir);
    let records = read_selected(&absent_dir, &CARRIER_MEASURES);
    verify_points(&absent, &records, &samples);
    for point in records.iter().filter(|record| record["record"] == "point") {
        if point["measure"] == "trail_energy" {
            assert_eq!(point["n"], 0);
            assert!(point["delta_mean"].is_null());
            assert_eq!(point["undefined_seeds"].as_array().expect("seeds").len(), 1);
        } else {
            assert_eq!(point["n"], 1);
            assert_eq!(point["delta_mean"], 0.0);
        }
    }

    let mut config = small_config();
    config.model = "field-ecology-v2".into();
    config.sources.count = 0;
    config.field_initialization.energy_per_cell = 8.0;
    config.v2 = Some(flife_core::V2Config {
        profile: "minimal".into(),
        enabled_features: vec!["dual-carrier-trails".into()],
        ..Default::default()
    });
    let recovery = design(
        config,
        4,
        1,
        r#"
[[conditions]]
name = "recovery"

[[conditions.interventions]]
kind = "inject-trail-region"
tick = 1
center = [0.5, 0.5]
radius = 1.0
amount = 2.0
direction = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

[[conditions.interventions]]
kind = "remove-field-region"
tick = 2
carrier = "trail"
center = [0.5, 0.5]
radius = 8.0
fraction = 1.0

[[conditions.interventions]]
kind = "inject-trail-region"
tick = 3
center = [0.5, 0.5]
radius = 1.0
amount = 2.0
direction = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
"#,
        seeds,
    );
    let recovery_dir = root.join("recovery");
    run(&recovery, &recovery_dir);
    let before = snapshot(&recovery_dir);
    let (_, samples) = raw_samples(&recovery_dir);
    let names = [
        "trail_energy",
        "nutrient_energy",
        "field_energy",
        "mean_speed",
    ];
    let records = read_selected(&recovery_dir, &names);
    verify_points(&recovery, &records, &samples);
    assert_eq!(records[0]["measures"], json!(names));
    for definition in records[0]["definitions"].as_array().expect("definitions") {
        if CARRIER_MEASURES.contains(&definition["name"].as_str().expect("name")) {
            assert!(
                definition["basis"]
                    .as_str()
                    .expect("basis")
                    .starts_with("complete:")
            );
            assert_eq!(definition["units"], "ecological energy");
        }
    }
    for point in records
        .iter()
        .filter(|record| record["record"] == "point" && record["measure"] == "trail_energy")
    {
        assert_eq!(point["n"], 1, "empty enabled carriers are valid pairs");
        assert_eq!(point["undefined_seeds"], json!([]));
        assert_eq!(point["control_mean"], 0.0);
        let tick = point["tick"].as_u64().expect("tick");
        if tick == 1 || tick == 3 {
            assert_eq!(point["condition_mean"], 0.0);
        } else {
            assert!(point["condition_mean"].as_f64().expect("trail energy") > 0.0);
        }
    }
    let output = common::output(
        Command::new(env!("CARGO_BIN_EXE_flife"))
            .arg("trajectories")
            .arg(&recovery_dir)
            .args([
                "--measure",
                "trail_energy,nutrient_energy,field_energy,mean_speed",
            ]),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let cli_records: Vec<Value> = std::str::from_utf8(&output.stdout)
        .expect("UTF-8")
        .lines()
        .map(|line| serde_json::from_str(line).expect("selected CLI record"))
        .collect();
    assert_eq!(cli_records, records);
    assert_eq!(snapshot(&recovery_dir), before);
}

#[test]
fn carrier_trajectories_verify_breakdowns_independently_of_sampled_diagnostics() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("carrier-validation");
    let out = root.join("genuine");
    let experiment = design(
        small_config(),
        2,
        1,
        "[[conditions]]\nname = \"treatment\"",
        "discovery = [11]\nheld_out = []",
    );
    run(&experiment, &out);
    let names = CARRIER_MEASURES.map(str::to_owned);
    type Mutation = (&'static str, fn(&mut Value));
    let mutations: [Mutation; 5] = [
        ("legacy-aggregate-only", |record| {
            record["window"]["holdings"]
                .as_object_mut()
                .expect("holdings")
                .remove("field_carriers");
        }),
        ("negative-nutrient", |record| {
            record["window"]["holdings"]["field_carriers"]["nutrient"] = json!(-1.0);
        }),
        ("missing-trail", |record| {
            record["window"]["holdings"]["field_carriers"]
                .as_object_mut()
                .expect("carriers")
                .remove("trail");
        }),
        ("negative-trail", |record| {
            record["window"]["holdings"]["field_carriers"]["trail"] = json!(-1.0);
        }),
        ("invalid-trail", |record| {
            record["window"]["holdings"]["field_carriers"]["trail"] = json!("unavailable");
        }),
    ];
    for (label, mutation) in mutations {
        let changed = root.join(label);
        copy_catalog(&experiment, &out, &changed, |row, bytes| {
            rewrite_metric_records(row, bytes, mutation);
            true
        });
        let mut emitted = 0;
        let result = trajectories::trajectories_with_measures(&changed, &names, |_| {
            emitted += 1;
            Ok(())
        });
        assert!(
            result.is_err(),
            "{label} must be refused with verified hashes"
        );
        assert_eq!(emitted, 0, "refuse before output");
        assert!(
            !read(&changed).is_empty(),
            "legacy default measures remain readable"
        );
    }

    let complete_only = root.join("without-render-samples");
    copy_catalog(&experiment, &out, &complete_only, |row, bytes| {
        rewrite_metric_records(row, bytes, |record| {
            record.as_object_mut().expect("record").remove("sampled");
        });
        true
    });
    let records = read_selected(&complete_only, &CARRIER_MEASURES);
    let (_, samples) = raw_samples(&complete_only);
    verify_points(&experiment, &records, &samples);
    for record in records.iter().filter(|record| record["record"] == "run") {
        assert!(record.get("first_epoch").is_none());
        assert!(record.get("last_epoch").is_none());
    }
    let mixed = ["nutrient_energy".to_owned(), "mean_speed".to_owned()];
    let mut emitted = 0;
    assert!(
        trajectories::trajectories_with_measures(&complete_only, &mixed, |_| {
            emitted += 1;
            Ok(())
        })
        .is_err()
    );
    assert_eq!(
        emitted, 0,
        "mixed selections still verify their sampled source"
    );
}

#[test]
fn sampled_diagnostics_match_raw_pairs_and_cli_selection_preserves_order() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("sampled");
    let out = root.join("experiment");
    let experiment = design(small_config(), 7, 2, TREATMENTS, SEEDS);
    run(&experiment, &out);
    let before = snapshot(&out);
    let (_, samples) = raw_samples(&out);
    let records = read_selected(&out, &SAMPLED_MEASURES);
    verify_points(&experiment, &records, &samples);
    assert_eq!(records[0]["measures"], json!(SAMPLED_MEASURES));
    let definitions = records[0]["definitions"].as_array().expect("definitions");
    assert_eq!(definitions.len(), SAMPLED_MEASURES.len());
    for (name, definition) in SAMPLED_MEASURES.iter().zip(definitions) {
        assert_eq!(definition["name"], *name);
        assert!(
            definition["basis"]
                .as_str()
                .expect("basis")
                .starts_with("sampled:")
        );
        assert_eq!(
            definition["units"],
            if *name == "mean_speed" {
                "world length per simulation-second"
            } else {
                "dimensionless"
            }
        );
    }
    for record in &records {
        if record["record"] == "run" {
            let key = (
                record["condition"].as_str().expect("condition").to_owned(),
                record["split"].as_str().expect("split").to_owned(),
                record["seed"].as_u64().expect("seed"),
            );
            let samples = &samples[&key];
            assert_eq!(
                record["first_epoch"],
                samples.values().next().expect("first")["sampled"]["epoch"]
            );
            assert_eq!(
                record["last_epoch"],
                samples.values().next_back().expect("last")["sampled"]["epoch"]
            );
        } else if record["record"] == "point" {
            let definition = definitions
                .iter()
                .find(|entry| entry["name"] == record["measure"])
                .expect("measure definition");
            assert_eq!(record["basis"], definition["basis"]);
        }
    }
    assert_eq!(read(&out), read_selected(&out, &MEASURES));
    let selected = ["population", "field_gini", "mean_speed"];
    let expected = read_selected(&out, &selected);
    assert_eq!(expected[0]["measures"], json!(selected));
    assert_eq!(
        expected,
        read_selected(
            &out,
            &["population", "field_gini", "mean_speed", "field_gini"]
        )
    );
    let output = common::output(
        Command::new(env!("CARGO_BIN_EXE_flife"))
            .arg("trajectories")
            .arg(&out)
            .args([
                "--measure",
                "population,field_gini",
                "--measure",
                "mean_speed,field_gini",
            ]),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual: Vec<Value> = std::str::from_utf8(&output.stdout)
        .expect("UTF-8")
        .lines()
        .map(|line| serde_json::from_str(line).expect("CLI selected record"))
        .collect();
    assert_eq!(actual, expected);
    let mut emitted = 0;
    let error = trajectories::trajectories_with_measures(
        &root.join("does-not-exist"),
        &["not_a_measure".to_owned()],
        |_| {
            emitted += 1;
            Ok(())
        },
    )
    .expect_err("unknown names are rejected before opening the catalog");
    assert!(error.to_string().contains("unknown trajectory measure"));
    assert_eq!(emitted, 0);
    assert_eq!(snapshot(&out), before);
}

#[test]
fn sampled_metadata_is_verified_before_output_and_signed_statistics_are_preserved() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("sampled-validation");
    let out = root.join("experiment");
    let experiment = design(
        small_config(),
        4,
        2,
        "[[conditions]]\nname = \"treatment\"",
        "discovery = [11]\nheld_out = []",
    );
    run(&experiment, &out);
    type Mutation = (&'static str, fn(&mut Value));
    let mutations: [Mutation; 7] = [
        ("stale-source", |record| {
            record["sampled"]["source_tick"] = json!(0)
        }),
        ("lagged", |record| record["sampled"]["lag"] = json!(1)),
        ("reused-epoch", |record| {
            record["sampled"]["epoch"] = json!(0)
        }),
        ("missing", |record| {
            record["sampled"]["resources"]
                .as_object_mut()
                .expect("resources")
                .remove("gini");
        }),
        ("invalid-number", |record| {
            record["sampled"]["resources"]["gini"] = json!("invalid")
        }),
        ("invalid-fraction", |record| {
            record["sampled"]["motility"]["moving"] = json!(1.1)
        }),
        ("undefined-live-speed", |record| {
            record["sampled"]["motility"]["mean_speed"] = Value::Null
        }),
    ];
    let names: Vec<_> = ["field_gini", "moving_fraction", "mean_speed"]
        .map(str::to_owned)
        .into();
    for (label, mutation) in mutations {
        let malformed = root.join(label);
        copy_catalog(&experiment, &out, &malformed, |row, bytes| {
            rewrite_metric_records(row, bytes, mutation);
            true
        });
        let mut emitted = 0;
        let result = trajectories::trajectories_with_measures(&malformed, &names, |_| {
            emitted += 1;
            Ok(())
        });
        assert!(
            result.is_err(),
            "{label} must be refused even with consistent hashes"
        );
        assert_eq!(emitted, 0, "{label}: validation precedes output");
        assert!(
            !read(&malformed).is_empty(),
            "defaults do not consume sampled fields"
        );
    }
    let signed = root.join("signed-statistics");
    let uniform = vec![f64::from(1.234_567_f32); 512 * 512];
    let residue = flife_cli::metrics::gini(&uniform).expect("finite uniform-grid statistic");
    assert!(residue < 0.0, "source estimator's real rounding residue");
    // The reader must preserve recorded statistics. This fixture uses hand-set
    // signed correlations and an actual producer residue, then rebinds hashes.
    copy_catalog(&experiment, &out, &signed, |row, bytes| {
        let control = row.condition == "control";
        let correlation = if control { -0.25 } else { 0.5 };
        let gini = if control { 0.0 } else { residue };
        rewrite_metric_records(row, bytes, |record| {
            record["sampled"]["resources"]["morans_i"] = json!(correlation);
            record["sampled"]["resources"]["gini"] = json!(gini);
        });
        true
    });
    let records = read_selected(&signed, &["field_morans_i", "field_gini"]);
    let points: Vec<_> = records
        .iter()
        .filter(|record| record["record"] == "point")
        .collect();
    assert_eq!(points.len(), 4);
    for point in points {
        let (control, condition) = if point["measure"] == "field_morans_i" {
            (-0.25, 0.5)
        } else {
            (0.0, residue)
        };
        assert_eq!(point["control_mean"], control);
        assert_eq!(point["condition_mean"], condition);
        assert_eq!(point["delta_mean"], condition - control);
        assert_eq!(point["paired_seeds"], json!([11]));
    }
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
fn per_seed_observations_match_raw_history_and_preserve_aggregate_output() {
    let _serial = SERIAL.lock().expect("isolated allocator");
    let root = directory("per-seed");
    let out = root.join("experiment");
    // Adjacent seeds beyond JavaScript's exact integer range must remain
    // distinct identities, in declaration order, throughout the export.
    let experiment = design(
        small_config(),
        7,
        2,
        TREATMENTS,
        "discovery = [9007199254740993, 9007199254740992]\nheld_out = [21]",
    );
    run(&experiment, &out);
    let before = snapshot(&out);
    let (_, samples) = raw_samples(&out);
    let measures = [
        "population",
        "mean_speed",
        "cumulative_injected",
        "cumulative_deaths",
    ];
    let aggregate = read_selected(&out, &measures);
    let detailed = read_per_seed(&out, &measures);
    verify_points(&experiment, &detailed, &samples);
    assert!(aggregate[0].get("per_seed").is_none());
    assert!(
        aggregate
            .iter()
            .all(|record| record.get("seed_values").is_none())
    );
    let mut without_detail = detailed.clone();
    for record in &mut without_detail {
        // Not `remove`: with ordered keys, which a dependency turns on, it moves
        // the last key into the gap, and the bytes below compare the order too.
        record
            .as_object_mut()
            .expect("record object")
            .retain(|key, _| key != "per_seed" && key != "seed_values");
    }
    assert_eq!(
        serde_json::to_vec(&without_detail).expect("original-shaped bytes"),
        serde_json::to_vec(&aggregate).expect("aggregate bytes"),
        "per-seed detail changes no existing aggregate or provenance field"
    );
    let final_injection = detailed
        .iter()
        .find(|record| {
            record["record"] == "point"
                && record["condition"] == "recovery"
                && record["split"] == DISCOVERY
                && record["tick"] == 7
                && record["measure"] == "cumulative_injected"
        })
        .expect("known treatment energy prefix");
    for (index, &seed) in experiment.spec.seeds.discovery.iter().enumerate() {
        let observation = &final_injection["seed_values"][index];
        assert_eq!(observation["seed"].as_u64(), Some(seed));
        assert_eq!(observation["control_observed"], true);
        assert_eq!(observation["condition_observed"], true);
        // The three endowments are exact. The brush raises its cell to an f32
        // rounded down and records what the cell gained, so it gives at most
        // the 5 asked for, and less by under one f32 step of a cell below 8.
        let delta = observation["delta"].as_f64().expect("paired difference");
        let short = 3.0 * 2.5 + 5.0 - delta;
        let summed = 16.0 * f64::EPSILON * 12.5;
        assert!(
            (-summed..4.0 * f64::from(f32::EPSILON)).contains(&short),
            "seed {seed}: {delta} is {short:e} short of 12.5"
        );
    }
    // The wire type itself retains the entire u64 domain. The experiment
    // TOML loader separately limits executable seeds to signed TOML integers.
    let largest = trajectories::SeedValue {
        seed: u64::MAX,
        control: Some(0.0),
        condition: None,
        delta: None,
        control_observed: true,
        condition_observed: false,
    };
    let encoded = serde_json::to_string(&largest).expect("full-width seed");
    assert!(encoded.contains("18446744073709551615"));
    assert_eq!(
        serde_json::from_str::<Value>(&encoded).expect("wire seed")["seed"].as_u64(),
        Some(u64::MAX)
    );
    let output = common::output(
        Command::new(env!("CARGO_BIN_EXE_flife"))
            .arg("trajectories")
            .arg(&out)
            .arg("--measure")
            .arg(measures.join(","))
            .arg("--per-seed"),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let cli_records: Vec<Value> = std::str::from_utf8(&output.stdout)
        .expect("trajectory UTF-8")
        .lines()
        .map(|line| serde_json::from_str(line).expect("trajectory JSON"))
        .collect();
    assert_eq!(cli_records, detailed);
    assert_eq!(
        snapshot(&out),
        before,
        "inspection writes no source artifact"
    );
    let corrupted = root.join("corrupted");
    copy_catalog(&experiment, &out, &corrupted, |_, bytes| {
        bytes.push(b'\n');
        true
    });
    rejected_without_output(&corrupted);
}

#[test]
fn per_seed_extinct_undefined_failed_and_missing_observations_remain_distinct() {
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
    let selected = read_selected(
        &partial,
        &["mean_speed", "organism_morisita", "occupied_fraction"],
    );
    verify_points(&experiment, &selected, &partial_samples);
    for point in selected.iter().filter(|record| {
        record["record"] == "point"
            && record["condition"] == "starved"
            && record["split"] == DISCOVERY
            && record["tick"] == 7
    }) {
        assert_eq!(point["unpaired_seeds"], json!([12]));
        if point["measure"] == "occupied_fraction" {
            assert_eq!(point["n"], 1);
            assert_eq!(point["condition_mean"], 0.0);
        } else {
            assert_eq!(point["n"], 0);
            assert_eq!(point["undefined_seeds"], json!([11]));
            assert!(point["condition_mean"].is_null());
        }
    }
    let cumulative = read_selected(&partial, &CUMULATIVE_MEASURES);
    verify_points(&experiment, &cumulative, &partial_samples);
    for point in cumulative
        .iter()
        .filter(|record| record["record"] == "point" && record["split"] == DISCOVERY)
    {
        assert_eq!(
            point["undefined_seeds"],
            json!([]),
            "complete prefixes are defined even after extinction"
        );
        if point["condition"] == "starved" {
            assert_eq!(point["paired_seeds"], json!([11]));
            assert_eq!(point["unpaired_seeds"], json!([12]));
            if point["measure"] == "cumulative_deaths" {
                assert_eq!(
                    point["condition_mean"], 8.0,
                    "the eight founders remain dead in every later prefix"
                );
            }
        } else if point["condition"] == "unavailable" {
            assert_eq!(point["n"], 0);
            assert_eq!(point["unpaired_seeds"], json!([11, 12]));
            assert!(
                point["condition_mean"].is_null(),
                "missing history is never zero"
            );
        }
    }

    let detailed = read_per_seed(
        &partial,
        &[
            "population",
            "lineage_entropy",
            "mean_speed",
            "cumulative_deaths",
        ],
    );
    verify_points(&experiment, &detailed, &partial_samples);
    for point in detailed.iter().filter(|record| {
        record["record"] == "point"
            && record["condition"] == "starved"
            && record["split"] == DISCOVERY
            && record["tick"] == 7
    }) {
        let present = &point["seed_values"][0];
        let absent = &point["seed_values"][1];
        assert_eq!(present["control_observed"], true);
        assert_eq!(present["condition_observed"], true);
        assert_eq!(absent["control_observed"], true);
        assert_eq!(absent["condition_observed"], false);
        assert!(absent["control"].as_f64().is_some());
        assert!(absent["condition"].is_null());
        assert!(absent["delta"].is_null());
        match point["measure"].as_str().expect("measure") {
            "population" => assert_eq!(present["condition"], 0.0),
            "cumulative_deaths" => assert_eq!(present["condition"], 8.0),
            _ => {
                assert!(present["condition"].is_null());
                assert!(present["delta"].is_null());
            }
        }
    }
    let unavailable = detailed
        .iter()
        .find(|record| {
            record["record"] == "point"
                && record["condition"] == "unavailable"
                && record["split"] == DISCOVERY
                && record["tick"] == 7
                && record["measure"] == "population"
        })
        .expect("one-sided evidence after a run error");
    assert_eq!(unavailable["seed_values"][0]["control_observed"], true);
    assert_eq!(unavailable["seed_values"][0]["condition_observed"], false);
    assert!(unavailable["seed_values"][0]["control"].as_f64().is_some());
    assert!(unavailable["seed_values"][0]["condition"].is_null());

    let both_missing = root.join("both-missing");
    copy_catalog(&experiment, &out, &both_missing, |row, _| {
        !(row.split == DISCOVERY && row.seed == 12)
    });
    let (_, sparse_samples) = raw_samples(&both_missing);
    let sparse = read_per_seed(&both_missing, &["population"]);
    verify_points(&experiment, &sparse, &sparse_samples);
    for point in sparse
        .iter()
        .filter(|record| record["record"] == "point" && record["split"] == DISCOVERY)
    {
        assert_eq!(
            point["seed_values"][1],
            json!({
                "seed": 12,
                "control": null,
                "condition": null,
                "delta": null,
                "control_observed": false,
                "condition_observed": false,
            })
        );
    }
}

#[test]
fn per_seed_capacity_paused_run_keeps_exact_historical_samples() {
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
    let cumulative = read_selected(&out, &CUMULATIVE_MEASURES);
    verify_points(&experiment, &cumulative, &samples);
    assert!(
        cumulative.iter().any(|record| record["record"] == "point"
            && record["measure"] == "cumulative_births"
            && record["n"].as_u64().is_some_and(|pairs| pairs > 0)),
        "committed prefixes before a capacity pause remain paired"
    );
    for point in cumulative
        .iter()
        .filter(|record| record["record"] == "point")
    {
        assert_eq!(point["undefined_seeds"], json!([]));
    }
    let detailed = read_per_seed(&out, &["population", "cumulative_births"]);
    verify_points(&experiment, &detailed, &samples);
    let mut after_pause = 0;
    for row in rows.iter().filter(|row| row.condition == "crowded") {
        let recorded = &samples[&(row.condition.clone(), row.split.clone(), row.seed)];
        let last = recorded.keys().next_back().expect("history before pause");
        for point in detailed.iter().filter(|record| {
            record["record"] == "point"
                && record["condition"] == "crowded"
                && record["split"] == row.split
                && record["tick"].as_u64().is_some_and(|tick| tick > *last)
        }) {
            let observation = point["seed_values"]
                .as_array()
                .expect("per-seed rows")
                .iter()
                .find(|observation| observation["seed"].as_u64() == Some(row.seed))
                .expect("the paused seed remains visible");
            assert_eq!(observation["control_observed"], true);
            assert_eq!(observation["condition_observed"], false);
            assert!(observation["control"].as_f64().is_some());
            assert!(observation["condition"].is_null());
            assert!(
                observation["delta"].is_null(),
                "never carry forward a paused value"
            );
            after_pause += 1;
        }
    }
    assert!(
        after_pause > 0,
        "a stopped run leaves one-sided later evidence"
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
    rejected_selected_without_output(&root.join("experiment"), &CUMULATIVE_MEASURES);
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
    let selected = read_selected(&kept, &SAMPLED_MEASURES);
    verify_points(&experiment, &selected, &samples);
    assert_eq!(
        points(selected),
        points(read_selected(&ordinary, &SAMPLED_MEASURES))
    );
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

fn reader_peak(directory: &Path, per_seed: bool) -> (usize, u64) {
    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let mut points = 0;
    trajectories::trajectories_with_options(
        directory,
        &trajectories::TrajectoryOptions {
            per_seed,
            ..trajectories::TrajectoryOptions::default()
        },
        |record| {
            let value = serde_json::to_value(record).expect("one streamed record");
            points += u64::from(value["record"] == "point");
            Ok(())
        },
    )
    .expect("stream trajectories");
    (ALLOC.peak_usage().saturating_sub(base), points)
}

#[test]
fn per_seed_long_recordings_and_many_emitted_points_do_not_accumulate_in_memory() {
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
    let short = root.join("short");
    run(&memory_design(32), &short);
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
    for per_seed in [false, true] {
        reader_peak(&warm, per_seed);
        let (short_peak, short_points) = reader_peak(&short, per_seed);
        assert_eq!(short_points, 32 * 5);
        let (long_peak, long_points) = reader_peak(&long, per_seed);
        assert_eq!(long_points, 4096 * 5);
        assert!(
            long_peak <= short_peak + 2 * 1024 * 1024,
            "streamed history must stay bounded (per_seed={per_seed}): short {short_peak}, \
             long {long_peak}, files {recorded_bytes}"
        );
    }
}
