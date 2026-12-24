//! FL-041 evidence (plan §15.3–§15.5, §21.6, Appendix B.1): repeatable
//! comparisons and a complete run catalog.
//!
//! - The same experiment reports byte-identical results at any worker
//!   count, with or without the Metal controller backend, and when it is
//!   killed mid-way and continued: the report depends on the catalog alone,
//!   and the catalog on the specification alone.
//! - The report's comparisons equal paired differences, seed counts and an
//!   exact sign-flip test recomputed here, from the listed runs, by other
//!   code.
//! - Every run is cataloged whatever its ending (reached, extinct, paused
//!   at a capacity limit, refused), listed, counted and kept out of the
//!   paired differences only by name; each has its records and a run
//!   manifest naming its configuration, seed, source, host and artifacts.
//! - A selection rule picks from the discovery runs alone, and only the
//!   control and the pick run on the held-out seeds.
//! - Each named ablation changes what it names, read from the runs' own
//!   end and metrics records.
//! - A specification that would leave a choice hidden is refused.
//! - `flife analyze` pools experiments of one design into exactly the pairs
//!   their own reports compare, and refuses experiments it cannot pool.

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    reason = "test helpers and oracles: a failure in one is a test failure, and counts here are \
              far below 2^53"
)]

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead as _, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use flife_cli::experiment::{
    DISCOVERY, EXACT_TEST_MAX_SEEDS, EnsembleOptions, HELD_OUT, RUNS_DIR, import_shards,
    run_ensemble, sign_flip_p,
};
use flife_cli::{
    ABLATIONS, ControllerChoice, Disk, EXPERIMENT_CATALOG_FILE, Experiment, ExperimentOptions,
    ExperimentRecord, LastRecord, MANIFEST_SCHEMA, MEASURES, Measures, Metrics, Part, REPORT_FILE,
    Record, Report, RunOptions, RunResult, Spec, analyze,
};
use flife_core::{CoreError, RunConfig, Sha256Digest, V2Config, validate};
use flife_store::{CatalogedRun, ExperimentCatalog};
use serde_json::Value;

const PLAN: &str = include_str!("../../../COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md");
const CARGO_LOCK: &str = include_str!("../../../Cargo.lock");

/// Appendix A, as the base configuration every experiment here starts from.
fn appendix_a() -> &'static str {
    let appendix = PLAN.find("## Appendix A").map_or("", |at| &PLAN[at..]);
    let start = appendix
        .find("```toml\n")
        .map_or(0, |at| at + "```toml\n".len());
    let length = appendix[start..].find("```").unwrap_or(0);
    &appendix[start..start + length]
}

/// The FL-013 32 × 32 test ecology as shared overrides, volatile.
const ECOLOGY: &str = r#"
[set]
"world.width" = 32.0
"world.height" = 32.0
"world.grid_width" = 32
"world.grid_height" = 32
"population.initial_count" = 48
"population.maximum_count" = 1024
"population.initial_energy" = 3.0
"sources.count" = 4
"sources.power_per_source" = 120.0
"sources.sigma_world_units" = 3.0
"sources.path_direction_interval_seconds" = 2.0
"chemistry.uptake_capacity_per_second" = 8.0
"costs.basal_energy_per_second" = 0.6
"reproduction.minimum_parent_energy_before_attempt" = 2.2
"reproduction.maximum_attempt_rate_per_second" = 4.0
"reproduction.cooldown_seconds" = 0.25
"controller.evaluation_interval_ticks" = 4
"execution.command_durability" = "volatile-in-memory"
"#;

fn scratch(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("flife-experiment")
        .join(name);
    if path.exists() {
        fs::remove_dir_all(&path).expect("clears the last run's directory");
    }
    fs::create_dir_all(&path).expect("creates the scratch directory");
    path
}

/// Write `base.toml` (Appendix A) and `experiment.toml` (`header`, the
/// ecology, then `rest`) into `directory`; the specification's path.
fn write_spec(directory: &Path, header: &str, rest: &str) -> PathBuf {
    fs::write(directory.join("base.toml"), appendix_a()).expect("writes the base");
    let spec = directory.join("experiment.toml");
    let text = format!(
        "schema = \"frankenlife.experiment.v1\"\nbase = \"base.toml\"\n{header}\n{ECOLOGY}\n{rest}"
    );
    fs::write(&spec, text).expect("writes the specification");
    spec
}

fn run(spec: &Path, out: &Path, cpu_workers: usize, controllers: ControllerChoice) -> Report {
    let experiment = Experiment::load(spec).expect("the specification loads");
    flife_cli::experiment(
        &experiment,
        out,
        ExperimentOptions {
            cpu_workers: std::num::NonZeroUsize::new(cpu_workers),
            controllers,
        },
        |_| {},
    )
    .expect("the experiment runs")
}

fn catalog_runs(out: &Path, spec: &Path) -> Vec<CatalogedRun> {
    let experiment = Experiment::load(spec).expect("the specification loads");
    ExperimentCatalog::open(
        &out.join(EXPERIMENT_CATALOG_FILE),
        &experiment.identity().to_hex(),
        experiment.design(),
    )
    .expect("the catalog opens")
    .runs()
    .expect("the runs read")
}

const EMISSION: &str = r#"
name = "emission-and-decisions"
hypothesis = "H2 and H3: neural decisions and paid emission change the ecology"
ticks = 120
control = "control"
selection = "Every run of every condition is reported; none is excluded."

[seeds]
discovery = [1, 2, 3]
held_out = [11, 12]
"#;

const EMISSION_CONDITIONS: &str = r#"
[[conditions]]
name = "control"

[[conditions]]
name = "no-emission"
ablation = "no-emission"

[[conditions]]
name = "chemistry-only"
ablation = "chemistry-only"
"#;

/// Two's-complement-free brute force over sign assignments, by recursion:
/// how many give `|Σ ± d|` at least the observed magnitude.
fn extreme(differences: &[f64], index: usize, sum: f64, threshold: f64) -> u64 {
    if index == differences.len() {
        return u64::from(sum.abs() >= threshold);
    }
    extreme(differences, index + 1, sum + differences[index], threshold)
        + extreme(differences, index + 1, sum - differences[index], threshold)
}

/// Recompute every comparison of `report` from its run listing.
fn check_comparisons(report: &Report) {
    let find = |condition: &str, split: &str, seed: u64| {
        report
            .runs
            .iter()
            .find(|run| run.condition == condition && run.split == split && run.seed == seed)
            .map(|run| &run.result)
    };
    let mut expected = 0;
    for (split, seeds) in [
        (DISCOVERY, &report.seeds.discovery),
        (HELD_OUT, &report.seeds.held_out),
    ] {
        for condition in &report.conditions {
            if condition.name == report.control
                || !seeds
                    .iter()
                    .any(|&seed| find(&condition.name, split, seed).is_some())
            {
                continue;
            }
            expected += 1;
            let comparison = report
                .comparisons
                .iter()
                .find(|c| c.split == split && c.condition == condition.name)
                .expect("a comparison for every condition that ran");
            fn complete(result: Option<&RunResult>) -> Option<&RunResult> {
                result.filter(|result| result.status == "reached")
            }
            let paired: Vec<u64> = seeds
                .iter()
                .copied()
                .filter(|&seed| {
                    complete(find(&report.control, split, seed)).is_some()
                        && complete(find(&condition.name, split, seed)).is_some()
                })
                .collect();
            assert_eq!(comparison.seeds, paired);
            assert_eq!(comparison.unpaired_seeds.len() + paired.len(), seeds.len());
            for measure in MEASURES {
                let name = measure.name;
                let effect = &comparison.effects[name];
                let mut pairs: Vec<(f64, f64)> = Vec::new();
                let mut undefined = Vec::new();
                for &seed in &paired {
                    let a = find(&report.control, split, seed)
                        .and_then(|r| r.measures)
                        .expect("measures");
                    let b = find(&condition.name, split, seed)
                        .and_then(|r| r.measures)
                        .expect("measures");
                    match ((measure.read)(&a), (measure.read)(&b)) {
                        (Some(a), Some(b)) => pairs.push((a, b)),
                        _ => undefined.push(seed),
                    }
                }
                assert_eq!(
                    effect.undefined_seeds, undefined,
                    "{split} {} {name}",
                    condition.name
                );
                let differences: Vec<f64> = pairs.iter().map(|(a, b)| b - a).collect();
                assert_eq!(
                    effect.differences, differences,
                    "{split} {} {name}",
                    condition.name
                );
                let n = differences.len();
                assert_eq!(effect.n, n);
                let mean = |values: &mut dyn Iterator<Item = f64>| {
                    let mut sum = 0.0;
                    for value in values {
                        sum += value;
                    }
                    sum / n as f64
                };
                if n > 0 {
                    assert_eq!(
                        effect.mean_difference,
                        mean(&mut differences.iter().copied())
                    );
                    assert_eq!(effect.control_mean, mean(&mut pairs.iter().map(|p| p.0)));
                    assert_eq!(effect.condition_mean, mean(&mut pairs.iter().map(|p| p.1)));
                    let observed = differences.iter().sum::<f64>().abs();
                    let count = extreme(&differences, 0, 0.0, observed - observed * 1.0e-12);
                    assert_eq!(
                        effect.p_two_sided,
                        Some(count as f64 / (1_u64 << n) as f64),
                        "{split} {} {name}",
                        condition.name
                    );
                }
                assert_eq!(
                    effect.higher,
                    differences.iter().filter(|d| **d > 0.0).count()
                );
                assert_eq!(
                    effect.lower,
                    differences.iter().filter(|d| **d < 0.0).count()
                );
                assert_eq!(
                    effect.equal,
                    differences.iter().filter(|d| **d == 0.0).count()
                );
            }
        }
    }
    assert_eq!(report.comparisons.len(), expected);
}

#[test]
fn repeated_experiments_report_byte_identically_at_any_worker_count_and_across_a_kill() {
    let root = scratch("repeat");
    let spec = write_spec(&root, EMISSION, EMISSION_CONDITIONS);
    let total = 3 * (3 + 2);

    let first = run(&spec, &root.join("one-worker"), 1, ControllerChoice::Cpu);
    let other = run(
        &spec,
        &root.join("three-workers"),
        3,
        ControllerChoice::Auto,
    );
    let one = fs::read(root.join("one-worker").join(REPORT_FILE)).expect("a report");
    let three = fs::read(root.join("three-workers").join(REPORT_FILE)).expect("a report");
    assert_eq!(
        one, three,
        "worker count and backend change no reported byte"
    );
    assert_eq!(first, other);
    assert_eq!(first.runs.len(), total);
    assert!(first.runs.iter().all(|run| run.result.status == "reached"));
    check_comparisons(&first);

    // Kill the binary once it has cataloged four runs, then continue.
    let killed = root.join("killed");
    let mut child = Command::new(env!("CARGO_BIN_EXE_flife"))
        .args(["experiment", "--cpu-workers", "2", "--out"])
        .arg(&killed)
        .arg(&spec)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("flife starts");
    let stdout = child.stdout.take().expect("its output");
    let mut ran = 0;
    for line in BufReader::new(stdout).lines() {
        if line
            .expect("a line")
            .contains("\"record\":\"experiment-run\"")
        {
            ran += 1;
            if ran == 4 {
                break;
            }
        }
    }
    child.kill().expect("SIGKILL");
    let status = child.wait().expect("the killed child");
    assert!(!status.success());
    assert!(
        killed.join("experiment.lock").is_file(),
        "a crashed writer's marker remains; its OS lease must not"
    );
    let held = catalog_runs(&killed, &spec);
    assert!(
        held.len() >= 4 && held.len() < total,
        "{} cataloged",
        held.len()
    );
    assert!(!killed.join(REPORT_FILE).exists());

    let output = Command::new(env!("CARGO_BIN_EXE_flife"))
        .args(["experiment", "--cpu-workers", "4", "--out"])
        .arg(&killed)
        .arg(&spec)
        .output()
        .expect("flife runs");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let lines: Vec<Value> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).expect("NDJSON"))
        .collect();
    assert_eq!(lines[0]["record"], "experiment-start");
    assert_eq!(lines[0]["cataloged"], held.len());
    let rerun = lines
        .iter()
        .filter(|line| line["record"] == "experiment-run")
        .count();
    assert_eq!(
        rerun,
        total - held.len(),
        "cataloged runs are not run again"
    );
    let continued = fs::read(killed.join(REPORT_FILE)).expect("a report");
    assert_eq!(
        continued, one,
        "an interrupted experiment reports the same bytes"
    );
    let end = lines.last().expect("an end record");
    assert_eq!(
        end["report_sha256"],
        Sha256Digest::of(&continued).to_hex(),
        "the end record names the report's hash"
    );

    // Another experiment cannot write into this directory.
    let other_spec = write_spec(
        &root,
        &EMISSION.replace("ticks = 120", "ticks = 121"),
        EMISSION_CONDITIONS,
    );
    let refused = flife_cli::experiment(
        &Experiment::load(&other_spec).expect("loads"),
        &killed,
        ExperimentOptions {
            cpu_workers: None,
            controllers: ControllerChoice::Cpu,
        },
        |_| {},
    );
    assert!(
        matches!(refused, Err(CoreError::StateConflict { .. })),
        "{refused:?}"
    );
}

#[test]
fn experiment_writers_are_exclusive_but_catalog_readers_are_not() {
    let root = scratch("exclusive-writer");
    let header = EMISSION
        .replace("ticks = 120", "ticks = 4")
        .replace("discovery = [1, 2, 3]", "discovery = [1]")
        .replace("held_out = [11, 12]", "held_out = []");
    let spec = write_spec(&root, &header, EMISSION_CONDITIONS);
    let experiment = Experiment::load(&spec).expect("loads");
    let out = root.join("out");
    let options = ExperimentOptions {
        cpu_workers: std::num::NonZeroUsize::new(1),
        controllers: ControllerChoice::Cpu,
    };
    let mut checked = false;
    let report = flife_cli::experiment(&experiment, &out, options, |record| {
        if checked || !matches!(record, ExperimentRecord::ExperimentRun { .. }) {
            return;
        }
        checked = true;
        let catalog = ExperimentCatalog::read(&out.join(EXPERIMENT_CATALOG_FILE))
            .expect("read-only observers remain available during execution");
        let rows = catalog.runs().expect("reads committed results");
        assert_eq!(rows.len(), 1);
        drop(catalog);
        let records = out.join(RUNS_DIR).join("run-000001.ndjson");
        let held = fs::read(&records).expect("first complete records");
        let refused = |error: CoreError| {
            assert!(
                matches!(
                    error,
                    CoreError::StateConflict {
                        operation: "open experiment directory",
                        ..
                    }
                ),
                "{error:?}"
            );
            assert!(error.to_string().contains("another writer"));
        };
        refused(
            flife_cli::experiment(&experiment, &out, options, |_| {
                panic!("a competing writer must refuse before emitting or running")
            })
            .expect_err("same-process writer refused"),
        );
        refused(import_shards(&experiment, &out, &[]).expect_err("import writer refused"));
        refused(
            run_ensemble(
                &experiment,
                &out,
                &EnsembleOptions {
                    report_only: true,
                    ..EnsembleOptions::default()
                },
                |_| panic!("report assembly must refuse before output"),
            )
            .expect_err("report writer refused"),
        );
        let child = Command::new(env!("CARGO_BIN_EXE_flife"))
            .args(["experiment", "--cpu-workers", "1", "--out"])
            .arg(&out)
            .arg(&spec)
            .output()
            .expect("competing process starts");
        assert!(!child.status.success());
        assert!(child.stdout.is_empty(), "no competing scientific work");
        assert!(String::from_utf8_lossy(&child.stderr).contains("another writer"));
        assert_eq!(fs::read(&records).expect("preserved records"), held);
        assert_eq!(catalog_runs(&out, &spec), rows);
    })
    .expect("the original writer completes");
    assert!(
        checked,
        "contention was exercised while the writer was active"
    );
    let before = fs::read(out.join(REPORT_FILE)).expect("the original report");
    assert_eq!(run(&spec, &out, 1, ControllerChoice::Cpu), report);
    assert_eq!(
        fs::read(out.join(REPORT_FILE)).expect("continued report"),
        before
    );
}

#[test]
fn an_experiment_error_releases_its_writer_for_continuation() {
    let root = scratch("writer-error");
    let header = EMISSION
        .replace("ticks = 120", "ticks = 4")
        .replace("discovery = [1, 2, 3]", "discovery = [1]")
        .replace("held_out = [11, 12]", "held_out = []");
    let spec = write_spec(&root, &header, EMISSION_CONDITIONS);
    let experiment = Experiment::load(&spec).expect("loads");
    let out = root.join("out");
    assert!(
        run_ensemble(
            &experiment,
            &out,
            &EnsembleOptions {
                report_only: true,
                ..EnsembleOptions::default()
            },
            |_| {},
        )
        .is_err(),
        "an incomplete experiment cannot produce a report"
    );
    assert!(out.join("experiment.lock").is_file());
    assert!(!out.join(REPORT_FILE).exists());
    let imported = import_shards(&experiment, &out, &[]).expect("failed writer released");
    assert_eq!(imported.imported, 0);
    let report = run(&spec, &out, 1, ControllerChoice::Cpu);
    assert_eq!(report.runs.len(), 3);
    assert!(report.runs.iter().all(|run| run.result.status == "reached"));
}

#[test]
fn the_catalog_keeps_every_run_whatever_its_ending() {
    let root = scratch("endings");
    let spec = write_spec(
        &root,
        r#"
name = "endings"
hypothesis = "Every ending is cataloged"
ticks = 120
metrics_every = 60
control = "control"
selection = "Every run of every condition is reported; none is excluded."

[seeds]
discovery = [1, 2]
held_out = [11]
"#,
        r#"
[[conditions]]
name = "control"

[[conditions]]
name = "starved"
[conditions.set]
"costs.basal_energy_per_second" = 40.0

[[conditions]]
name = "crowded"
[conditions.set]
"population.maximum_count" = 50

[[conditions]]
name = "journaled"
[conditions.set]
"execution.command_durability" = "write-ahead-before-apply"
"#,
    );
    let out = root.join("out");
    let mut records = Vec::new();
    let experiment = Experiment::load(&spec).expect("loads");
    let report = flife_cli::experiment(
        &experiment,
        &out,
        ExperimentOptions {
            cpu_workers: None,
            controllers: ControllerChoice::Cpu,
        },
        |record| records.push(record.clone()),
    )
    .expect("the experiment runs");

    let expected = [
        ("control", "reached", false),
        ("starved", "reached", true),
        ("crowded", "capacity-paused", false),
        ("journaled", "error", false),
    ];
    let rows = catalog_runs(&out, &spec);
    assert_eq!(rows.len(), 4 * 3, "every planned run is cataloged");
    assert_eq!(report.runs.len(), rows.len(), "and listed");
    let mut ordinal = 0;
    for split in [DISCOVERY, HELD_OUT] {
        let seeds: &[u64] = if split == DISCOVERY { &[1, 2] } else { &[11] };
        for (condition, status, extinct) in expected {
            for &seed in seeds {
                ordinal += 1;
                let row = &rows[ordinal - 1];
                assert_eq!(
                    (
                        row.ordinal,
                        row.condition.as_str(),
                        row.split.as_str(),
                        row.seed
                    ),
                    (ordinal as u64, condition, split, seed)
                );
                let result: RunResult = serde_json::from_str(&row.result).expect("a result");
                assert_eq!(result.status, status, "{condition} {seed}");
                assert_eq!(row.status, status);
                assert_eq!(result.extinct, extinct, "{condition} {seed}");
                match status {
                    "reached" => assert_eq!(result.tick, 120),
                    "capacity-paused" => {
                        assert!(result.tick < 120);
                        assert!(
                            result
                                .detail
                                .as_deref()
                                .is_some_and(|d| d.contains("PopulationSlots"))
                        );
                    }
                    _ => {
                        assert!(result.measures.is_none());
                        assert!(
                            result
                                .detail
                                .as_deref()
                                .is_some_and(|d| d.contains("command journal"))
                        );
                    }
                }
                if extinct {
                    let measures = result.measures.expect("measures");
                    assert_eq!((measures.survived, measures.final_live), (0, 0));
                }

                // The records file is the one the catalog hashes; its last
                // line is the end record, or the error.
                let text =
                    fs::read_to_string(out.join(RUNS_DIR).join(format!("run-{ordinal:06}.ndjson")))
                        .expect("a records file");
                assert_eq!(
                    Sha256Digest::of(text.as_bytes()).to_hex(),
                    row.records_sha256
                );
                let last: Value =
                    serde_json::from_str(text.lines().last().expect("a line")).expect("JSON");
                if status == "error" {
                    assert_eq!(last["schema"], "frankenlife.error.v1");
                } else {
                    assert_eq!(last["record"], "end");
                    assert_eq!(last["digest"], result.digest.clone().expect("a digest"));
                    assert_eq!(last["tick"], result.tick);
                    // The last metrics record is at the run's end, and the
                    // result's last-record measures are what it says.
                    let metrics: Value = text
                        .lines()
                        .rev()
                        .map(|line| serde_json::from_str::<Value>(line).expect("JSON"))
                        .find(|line| line["record"] == "metrics")
                        .expect("a metrics record");
                    assert_eq!(metrics["tick"], result.tick);
                    let held = result.measures.and_then(|m| m.last).expect("a last record");
                    let number = |value: &Value| value.as_f64();
                    assert_eq!(held.tick, result.tick);
                    assert_eq!(
                        held.lineage_entropy,
                        number(&metrics["lineages"]["entropy"])
                    );
                    assert_eq!(
                        held.dominant_lineage_share,
                        number(&metrics["lineages"]["dominant_share"])
                    );
                    assert_eq!(
                        held.mean_generation,
                        number(&metrics["population"]["mean_generation"])
                    );
                    let sampled = &metrics["sampled"];
                    assert_eq!(
                        Some(held.occupied_fraction),
                        number(&sampled["dispersion"]["occupied"])
                    );
                    assert_eq!(
                        held.organism_morisita,
                        number(&sampled["dispersion"]["morisita"])
                    );
                    assert_eq!(
                        held.organism_morans_i,
                        number(&sampled["dispersion"]["morans_i"])
                    );
                    assert_eq!(held.field_gini, number(&sampled["resources"]["gini"]));
                    assert_eq!(
                        held.field_morans_i,
                        number(&sampled["resources"]["morans_i"])
                    );
                    assert_eq!(held.mean_speed, number(&sampled["motility"]["mean_speed"]));
                    assert_eq!(held.moving_fraction, number(&sampled["motility"]["moving"]));
                    // An extinct world has nothing to clump or move.
                    if extinct {
                        assert_eq!(
                            (
                                held.organism_morisita,
                                held.mean_speed,
                                held.lineage_entropy
                            ),
                            (None, None, None)
                        );
                    } else {
                        assert!(held.organism_morisita.is_some() && held.lineage_entropy.is_some());
                    }
                    let topologies = last["survey"]["topologies"]
                        .as_object()
                        .expect("topologies")
                        .values()
                        .filter(|live| live.as_u64() > Some(0))
                        .count();
                    assert_eq!(
                        result.measures.expect("measures").topologies_alive,
                        topologies as u64
                    );
                }

                // The manifest (Appendix B.1).
                let manifest: Value = serde_json::from_str(&row.manifest).expect("a manifest");
                assert_eq!(manifest["schema"], MANIFEST_SCHEMA);
                assert_eq!(manifest["identity"]["condition"], condition);
                assert_eq!(manifest["identity"]["split"], split);
                assert_eq!(manifest["identity"]["seed"], seed);
                assert_eq!(manifest["identity"]["ordinal"], ordinal);
                assert_eq!(
                    manifest["identity"]["experiment_identity"],
                    experiment.identity().to_hex()
                );
                assert_eq!(manifest["model"]["config_hash"], row.config_hash);
                assert_eq!(manifest["provenance"]["seed"], seed);
                assert_eq!(
                    manifest["results"]["result"],
                    serde_json::to_value(&result).expect("JSON")
                );
                assert_eq!(
                    manifest["artifacts"][0]["path"],
                    format!("{RUNS_DIR}/run-{ordinal:06}.ndjson")
                );
                assert_eq!(manifest["artifacts"][0]["sha256"], row.records_sha256);
                assert!(manifest["hardware"]["host"]["logical_cores"].as_u64() >= Some(1));
                let suite = manifest["source"]["suite"].as_array().expect("suite pins");
                let asupersync = suite
                    .iter()
                    .filter_map(Value::as_str)
                    .find(|pin| pin.starts_with("asupersync@"))
                    .expect("the asupersync pin");
                let commit = asupersync.trim_start_matches("asupersync@");
                assert!(
                    CARGO_LOCK.contains(&format!("asupersync?rev={commit}#{commit}"))
                        || CARGO_LOCK.contains(&format!("#{commit}\"")),
                    "{asupersync} is Cargo.lock's"
                );
                assert_eq!(
                    manifest["source"]["profile"].as_str().is_some(),
                    manifest["source"]["target"].as_str().is_some()
                );
            }
        }
    }

    // Counts and comparisons name what they leave out.
    for (condition, status, extinct) in expected {
        for (split, runs) in [(DISCOVERY, 2), (HELD_OUT, 1)] {
            let counts = &report.counts[condition][split];
            assert_eq!(counts.runs, runs);
            let reached = if status == "reached" { runs } else { 0 };
            assert_eq!(counts.reached, reached);
            assert_eq!(counts.extinct, if extinct { runs } else { 0 });
            assert_eq!(
                counts.capacity_paused,
                if status == "capacity-paused" { runs } else { 0 }
            );
            assert_eq!(counts.error, if status == "error" { runs } else { 0 });
        }
    }
    check_comparisons(&report);
    for comparison in &report.comparisons {
        match comparison.condition.as_str() {
            "starved" => {
                assert_eq!(comparison.unpaired_seeds, Vec::<u64>::new());
                let survived = &comparison.effects["survived"];
                assert_eq!(survived.mean_difference, -1.0, "extinct runs are compared");
                assert_eq!(survived.lower, survived.n);
                // A sampled statistic of an extinct world is undefined: the
                // effect names every paired seed it leaves out.
                let clumping = &comparison.effects["organism_morisita"];
                assert_eq!(clumping.n, 0);
                assert_eq!(clumping.undefined_seeds, comparison.seeds);
                // The field still has a texture.
                assert_eq!(comparison.effects["field_gini"].n, comparison.seeds.len());
            }
            _ => {
                assert!(comparison.seeds.is_empty(), "{}", comparison.condition);
                assert!(!comparison.unpaired_seeds.is_empty());
            }
        }
    }
    let ended = records
        .iter()
        .filter(|record| matches!(record, ExperimentRecord::ExperimentRun { .. }))
        .count();
    assert_eq!(ended, rows.len());
    // The report declares every measure's basis (§15.2).
    let declared: Vec<(&str, &str)> = report
        .measures
        .iter()
        .map(|measure| (measure.name, measure.basis))
        .collect();
    assert_eq!(declared.len(), MEASURES.len());
    for (name, basis) in declared {
        let sampled = name.starts_with("organism_")
            || name.starts_with("field_")
            || ["occupied_fraction", "mean_speed", "moving_fraction"].contains(&name);
        assert_eq!(basis.starts_with("sampled:"), sampled, "{name}: {basis}");
    }
}

#[test]
fn a_selection_rule_sees_only_discovery_runs_and_holds_out_the_rest() {
    let root = scratch("selection");
    let spec = write_spec(
        &root,
        r#"
name = "basal-sweep"
hypothesis = "Which maintenance cost keeps the largest population?"
ticks = 120
control = "control"
selection = "The sweep condition with the largest mean final population over the discovery seeds is evaluated on the held-out seeds against the control."

[seeds]
discovery = [1, 2]
held_out = [11, 12]

[select]
measure = "final_live"
rule = "max"
"#,
        r#"
[[conditions]]
name = "control"

[sweep]
"costs.basal_energy_per_second" = [0.3, 1.2]
"#,
    );
    let out = root.join("out");
    let report = run(&spec, &out, 2, ControllerChoice::Cpu);
    let written = fs::read(out.join(REPORT_FILE)).expect("a report");
    // Continuing a finished experiment runs nothing and selects again from
    // a catalog that now holds the held-out runs too: the same pick, the
    // same bytes.
    let mut ran = 0;
    let again = flife_cli::experiment(
        &Experiment::load(&spec).expect("loads"),
        &out,
        ExperimentOptions {
            cpu_workers: None,
            controllers: ControllerChoice::Cpu,
        },
        |record| ran += usize::from(matches!(record, ExperimentRecord::ExperimentRun { .. })),
    )
    .expect("continues");
    assert_eq!(ran, 0);
    assert_eq!(again, report);
    assert_eq!(fs::read(out.join(REPORT_FILE)).expect("a report"), written);
    let names: Vec<&str> = report.conditions.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "control",
            "costs.basal_energy_per_second=0.3",
            "costs.basal_energy_per_second=1.2"
        ]
    );
    let mean = |condition: &str| {
        let values: Vec<f64> = report
            .runs
            .iter()
            .filter(|run| run.condition == condition && run.split == DISCOVERY)
            .map(|run| run.result.measures.expect("measures").final_live as f64)
            .collect();
        values.iter().sum::<f64>() / values.len() as f64
    };
    let low = mean("costs.basal_energy_per_second=0.3");
    let high = mean("costs.basal_energy_per_second=1.2");
    assert_ne!(low, high);
    let expected = if low > high {
        "costs.basal_energy_per_second=0.3"
    } else {
        "costs.basal_energy_per_second=1.2"
    };
    let selection = &report.selection;
    assert_eq!(selection.selected.as_deref(), Some(expected));
    assert_eq!(selection.candidates.len(), 2);
    for candidate in &selection.candidates {
        assert_eq!(candidate.mean, Some(mean(&candidate.condition)));
        assert_eq!(candidate.runs, 2);
    }
    assert!(selection.procedure.starts_with("The sweep condition"));

    // Held out: the control and the pick, nothing else.
    let held_out: Vec<(&str, u64)> = report
        .runs
        .iter()
        .filter(|run| run.split == HELD_OUT)
        .map(|run| (run.condition.as_str(), run.seed))
        .collect();
    let mut planned = vec![
        ("control", 11),
        ("control", 12),
        (expected, 11),
        (expected, 12),
    ];
    planned.sort_by_key(|(condition, _)| names.iter().position(|name| name == condition));
    assert_eq!(held_out, planned);
    let held_out_comparisons: Vec<&str> = report
        .comparisons
        .iter()
        .filter(|c| c.split == HELD_OUT)
        .map(|c| c.condition.as_str())
        .collect();
    assert_eq!(held_out_comparisons, [expected]);
    check_comparisons(&report);
}

/// The end record and the last metrics record of a run's records file.
fn end_and_metrics(out: &Path, ordinal: u64) -> (Value, Value) {
    let text = fs::read_to_string(out.join(RUNS_DIR).join(format!("run-{ordinal:06}.ndjson")))
        .expect("records");
    let lines: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).expect("JSON"))
        .collect();
    let end = lines
        .iter()
        .find(|line| line["record"] == "end")
        .expect("an end record")
        .clone();
    let metrics = lines
        .iter()
        .rev()
        .find(|line| line["record"] == "metrics")
        .expect("a metrics record")
        .clone();
    (end, metrics)
}

#[test]
fn every_named_ablation_changes_what_it_names() {
    let root = scratch("ablations");
    let mut conditions = String::from("[[conditions]]\nname = \"control\"\n");
    for ablation in ABLATIONS {
        conditions.push_str(&format!(
            "\n[[conditions]]\nname = \"{0}\"\nablation = \"{0}\"\n",
            ablation.name
        ));
    }
    // Frequent topology changes give the fixed-topology control something
    // to remove.
    let spec = write_spec(
        &root,
        r#"
name = "ablations"
hypothesis = "Each ablation removes the mechanism it names"
ticks = 240
metrics_every = 240
control = "control"
selection = "Every run of every condition is reported; none is excluded."

[seeds]
discovery = [5]
"#,
        &conditions,
    );
    let text = fs::read_to_string(&spec)
        .expect("the specification")
        .replace(
            "\"controller.evaluation_interval_ticks\" = 4",
            "\"controller.evaluation_interval_ticks\" = 4\n\"architecture_mutation.probability_per_birth\" = 0.5",
        );
    fs::write(&spec, text).expect("rewrites it");
    let out = root.join("out");
    let report = run(&spec, &out, 2, ControllerChoice::Cpu);
    let by_name: BTreeMap<&str, &flife_cli::experiment::ReportedRun> = report
        .runs
        .iter()
        .map(|run| (run.condition.as_str(), run))
        .collect();
    let measures = |name: &str| by_name[name].result.measures.expect("measures");
    let flows =
        |name: &str| end_and_metrics(&out, by_name[name].ordinal).1["window"]["flows"].clone();
    let heredity =
        |name: &str| end_and_metrics(&out, by_name[name].ordinal).0["survey"]["heredity"].clone();
    assert!(report.runs.iter().all(|run| run.result.status == "reached"));

    let control = measures("control");
    assert!(control.births > 0 && control.emitter_ticks > 0 && control.topology_changes > 0);
    assert!(control.mutated_parameters > 0);

    // An open gate at a zero rate spends nothing.
    assert!(control.emission_paid > 0.0);
    assert_eq!(measures("no-emission").emission_paid, 0.0);

    assert_eq!(measures("fixed-topology").topology_changes, 0);
    assert!(measures("fixed-topology").mutated_parameters > 0);

    // Zero per-parameter cost leaves only rounding: `MaintenanceBill::settle`
    // attributes what remains of the rounded payment after basal and sensor
    // to the controller term, a few ulps per tick.
    let charged = flows("control")["controller-cost"]
        .as_f64()
        .expect("a flow");
    let free = flows("no-complexity-cost")["controller-cost"]
        .as_f64()
        .expect("a flow");
    assert!(charged > 1.0e-3, "{charged}");
    assert!(free < charged * 1.0e-9, "{free} against {charged}");

    let fixed = measures("fixed-controller");
    assert_eq!((fixed.mutated_parameters, fixed.topology_changes), (0, 0));
    assert!(fixed.births > 0);
    let pairs = heredity("fixed-controller");
    assert!(pairs["pairs"].as_u64() > Some(0));
    assert_eq!(pairs["pair_parameters_identical"], pairs["pair_parameters"]);

    assert_eq!(measures("chemistry-only").emitter_ticks, 0);
    assert!(measures("chemistry-only").births > 0);
    let shuffled = measures("shuffled-inheritance");
    assert!(shuffled.births > 0 && shuffled.mutated_parameters > 0);
    assert!(shuffled.topology_changes > 0);
    assert!(shuffled.shuffled_births > 0);
    assert!(shuffled.shuffled_births <= shuffled.births);
    assert_eq!(control.shuffled_births, 0);
    let legacy = serde_json::to_value(control).expect("serializes baseline measures");
    assert!(legacy.get("shuffled_births").is_none());
    let decoded: Measures = serde_json::from_value(legacy).expect("reads absent exposure as zero");
    assert_eq!(decoded, control);

    let inherited = heredity("control");
    let fresh = heredity("fresh-offspring");
    let share = |h: &Value| {
        h["pair_parameters_identical"].as_f64().expect("count")
            / h["pair_parameters"].as_f64().expect("count")
    };
    assert!(share(&inherited) > 0.9, "{inherited}");
    assert!(share(&fresh) < 0.25, "{fresh}");
}

#[test]
fn frozen_decision_controls_keep_the_model_family_and_reproduce_across_workers() {
    for model in ["field-ecology-v1", "field-ecology-v2"] {
        let root = scratch(&format!("frozen-{model}"));
        let specification = write_spec(
            &root,
            r#"
name = "responsive-decisions"
hypothesis = "H2: responses to changing inputs matter beyond the first decisions"
ticks = 32
metrics_every = 8
control = "control"
selection = "Every seed and condition is retained."

[seeds]
discovery = [5]
"#,
            r#"
[[conditions]]
name = "control"

[[conditions]]
name = "frozen"
ablation = "frozen-decisions"
"#,
        );
        fs::write(
            root.join("base.toml"),
            appendix_a().replacen(
                "model = \"field-ecology-v1\"",
                &format!("model = \"{model}\""),
                1,
            ),
        )
        .expect("writes the chosen model family");
        let experiment = Experiment::load(&specification).expect("control is registered");
        let control = experiment.configuration(0, 5).expect("control");
        let frozen = experiment.configuration(1, 5).expect("frozen");
        assert_eq!(control.config().model, model);
        assert_eq!(frozen.config().model, format!("{model}-frozen-decisions"));
        assert_eq!(control.v2_feature_bitmask(), frozen.v2_feature_bitmask());
        assert_eq!(control.config().controller, frozen.config().controller);
        assert_eq!(control.config().costs, frozen.config().costs);
        assert_eq!(control.config().mutation, frozen.config().mutation);

        let first = run(
            &specification,
            &root.join("one-worker"),
            1,
            ControllerChoice::Cpu,
        );
        let parallel = run(
            &specification,
            &root.join("four-workers"),
            4,
            ControllerChoice::Cpu,
        );
        assert_eq!(first, parallel, "{model}: worker-neutral experiment report");
        assert_eq!(first.runs.len(), 2);
        assert!(first.runs.iter().all(|run| run.result.status == "reached"));
        let normal = first
            .runs
            .iter()
            .find(|run| run.condition == "control")
            .expect("baseline result");
        let held = first
            .runs
            .iter()
            .find(|run| run.condition == "frozen")
            .expect("frozen result");
        assert!(normal.result.digest.is_some() && held.result.digest.is_some());
        assert_ne!(normal.result.digest, held.result.digest, "{model}");
    }
}

#[test]
fn shuffled_inheritance_controls_preserve_configuration_and_model_family() {
    for model in [
        "field-ecology-v1",
        "field-ecology-v2",
        "field-ecology-v1-shuffled-inheritance",
        "field-ecology-v2-shuffled-inheritance",
    ] {
        let base = appendix_a().replacen(
            "model = \"field-ecology-v1\"",
            &format!("model = \"{model}\""),
            1,
        );
        let text = format!(
            "schema = \"frankenlife.experiment.v1\"\nbase = \"base.toml\"\n{EMISSION}\n{ECOLOGY}\n\
             [[conditions]]\nname = \"control\"\n\
             [[conditions]]\nname = \"shuffled\"\nablation = \"shuffled-inheritance\"\n"
        );
        let experiment = Experiment::new(spec(&text), &base).expect("a registered control");
        let control = experiment.configuration(0, 1).expect("the baseline");
        let shuffled = experiment
            .configuration(1, 1)
            .expect("the shuffled condition");
        let mut expected = control.config().clone();
        if !model.ends_with("-shuffled-inheritance") {
            expected.model = format!("{model}-shuffled-inheritance");
        }
        assert_eq!(shuffled.config(), &expected, "{model}");
        assert_eq!(shuffled.v2_feature_bitmask(), control.v2_feature_bitmask());
    }
}

#[test]
fn shuffled_decision_controls_preserve_configuration_and_model_family() {
    for model in [
        "field-ecology-v1",
        "field-ecology-v2",
        "field-ecology-v1-shuffled-decisions",
        "field-ecology-v2-shuffled-decisions",
    ] {
        let base = appendix_a().replacen(
            "model = \"field-ecology-v1\"",
            &format!("model = \"{model}\""),
            1,
        );
        let text = format!(
            "schema = \"frankenlife.experiment.v1\"\nbase = \"base.toml\"\n{EMISSION}\n{ECOLOGY}\n\
             [[conditions]]\nname = \"control\"\n\
             [[conditions]]\nname = \"shuffled\"\nablation = \"shuffled-decisions\"\n"
        );
        let experiment = Experiment::new(spec(&text), &base).expect("a registered control");
        let control = experiment.configuration(0, 1).expect("the baseline");
        let shuffled = experiment
            .configuration(1, 1)
            .expect("the shuffled condition");
        let mut expected = control.config().clone();
        if !model.ends_with("-shuffled-decisions") {
            expected.model = format!("{model}-shuffled-decisions");
        }
        assert_eq!(shuffled.config(), &expected, "{model}");
        assert_eq!(shuffled.v2_feature_bitmask(), control.v2_feature_bitmask());
    }
}

#[test]
fn a_run_is_measured_by_its_last_metrics_record_only_at_its_end() {
    let text = format!(
        "schema = \"frankenlife.experiment.v1\"\nbase = \"base.toml\"\n{EMISSION}\n{ECOLOGY}\n{EMISSION_CONDITIONS}"
    );
    let experiment = Experiment::new(spec(&text), appendix_a()).expect("resolves");
    let config = experiment.configuration(0, 3).expect("a configuration");
    let held: Arc<Mutex<Vec<Metrics>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&held);
    let finished = flife_cli::run(
        &config,
        RunOptions {
            ticks: 120,
            every: 0,
            cpu_workers: None,
            controllers: ControllerChoice::Cpu,
            metrics_every: 50,
            trace_ancestry: false,
        },
        move |record| {
            if let Record::Metrics(metrics) = record {
                sink.lock()
                    .expect("the records")
                    .push(metrics.as_ref().clone());
            }
        },
    )
    .expect("the run");
    let records = held.lock().expect("the records").clone();
    let ticks: Vec<u64> = records.iter().map(|metrics| metrics.tick).collect();
    assert_eq!(ticks, [50, 100, 120]);
    let measure =
        |last: Option<&Metrics>| Measures::of(&finished.tally, &finished.survey, last).last;
    assert_eq!(measure(records.last()), Some(LastRecord::of(&records[2])));
    // A record of another tick is not the run's end.
    assert_eq!(measure(Some(&records[1])), None);
    assert_eq!(measure(None), None);
}

fn spec(text: &str) -> Spec {
    toml::from_str(text).expect("parses")
}

const CONTACT: &str = "
[contact]
diameter = 0.25
stiffness = 0.5
adhesion = 0.25
adhesion_range = 2.0
";

#[test]
fn contact_ablations_preserve_every_rule_except_the_named_control() {
    let conditions = r#"
[[conditions]]
name = "control"

[[conditions]]
name = "chemistry-only"
ablation = "chemistry-only"

[[conditions]]
name = "fresh-offspring"
ablation = "fresh-offspring"
"#;
    let text = format!(
        "schema = \"frankenlife.experiment.v1\"\nbase = \"base.toml\"\n{EMISSION}\n{ECOLOGY}\n{conditions}"
    );
    for (model, extra) in [
        ("field-ecology-v1-contact", ""),
        (
            "field-ecology-v1-contact-inhibition",
            "sweeps = 3\ninhibition = 0.75\n",
        ),
        ("field-ecology-v1-contact-sorting", "repulsion = 0.6\n"),
    ] {
        let base = format!(
            "{}{CONTACT}{extra}",
            appendix_a().replacen(
                "model = \"field-ecology-v1\"",
                &format!("model = \"{model}\""),
                1,
            )
        );
        let experiment = Experiment::new(spec(&text), &base).expect("contact controls resolve");
        let control = experiment.configuration(0, 1).expect("the contact control");
        assert!(control.config().contact.is_some());
        for (index, ablation) in [(1, "chemistry-only"), (2, "fresh-offspring")] {
            let actual = experiment
                .configuration(index, 1)
                .expect("the ablated world");
            let mut expected = control.config().clone();
            expected.model = format!("{model}-{ablation}");
            assert_eq!(actual.config(), &expected, "{model}: {ablation}");
            assert_ne!(actual.config_hash(), control.config_hash());
            assert_eq!(
                experiment.conditions[index].set["model"],
                format!("\"{model}-{ablation}\"")
            );
        }
    }
}

#[test]
fn ablations_refuse_to_silently_replace_other_model_rules() {
    for (model, ablation) in [
        ("field-ecology-v1-ungated-motion", "chemistry-only"),
        ("field-ecology-v1-ungated-motion", "frozen-decisions"),
        ("field-ecology-v2-fixed-controller", "frozen-decisions"),
        ("field-ecology-v1-contact", "shuffled-decisions"),
        ("field-ecology-v1-chemistry-only", "shuffled-decisions"),
        ("field-ecology-v2-frozen-decisions", "shuffled-decisions"),
        ("field-ecology-v2-shuffled-decisions", "chemistry-only"),
        ("field-ecology-v1-ungated-motion", "fresh-offspring"),
        ("field-ecology-v1-chemistry-only", "fresh-offspring"),
        ("field-ecology-v1-fresh-offspring", "chemistry-only"),
        ("field-ecology-v2-fixed-controller", "chemistry-only"),
        ("field-ecology-v1-fresh-offspring", "fixed-controller"),
        ("field-ecology-v2-fresh-offspring", "fixed-controller"),
        ("field-ecology-v1-ungated-motion", "shuffled-inheritance"),
        ("field-ecology-v1-chemistry-only", "shuffled-inheritance"),
        ("field-ecology-v1-fresh-offspring", "shuffled-inheritance"),
        ("field-ecology-v2-fixed-controller", "shuffled-inheritance"),
        ("field-ecology-v1-shuffled-inheritance", "chemistry-only"),
        ("field-ecology-v2-shuffled-inheritance", "fresh-offspring"),
    ] {
        let mut base = appendix_a().replacen(
            "model = \"field-ecology-v1\"",
            &format!("model = \"{model}\""),
            1,
        );
        if model == "field-ecology-v1-contact" {
            base.push_str(CONTACT);
        }
        flife_core::ValidatedConfig::from_toml(&base).expect("valid base for ablation");
        let text = format!(
            "schema = \"frankenlife.experiment.v1\"\nbase = \"base.toml\"\n{EMISSION}\n{ECOLOGY}\n\
             [[conditions]]\nname = \"control\"\n\
             [[conditions]]\nname = \"ablated\"\nablation = \"{ablation}\"\n"
        );
        let error = Experiment::new(spec(&text), &base).expect_err("no matching combined model");
        assert!(
            error.to_string().contains("no registered control"),
            "{model}: {ablation}: {error}"
        );
    }
}

#[test]
fn fixed_controller_checks_the_model_selected_by_condition_overrides() {
    let text = format!(
        "schema = \"frankenlife.experiment.v1\"\nbase = \"base.toml\"\n{EMISSION}\n{ECOLOGY}\n\
         [[conditions]]\nname = \"control\"\n\
         [[conditions]]\nname = \"fixed\"\nablation = \"fixed-controller\"\n"
    );
    for model in [
        "field-ecology-v1-fresh-offspring",
        "field-ecology-v2-fresh-offspring",
    ] {
        for shared in [false, true] {
            let mut input = spec(&text);
            let overrides = if shared {
                &mut input.set
            } else {
                &mut input.conditions[1].set
            };
            overrides.insert("model".into(), toml::Value::String(model.into()));
            let error = Experiment::new(input, appendix_a())
                .expect_err("fresh offspring cannot inherit fixed controllers");
            assert!(
                error.to_string().contains("no registered control"),
                "shared={shared}, {model}: {error}"
            );
        }
    }
}

#[test]
fn specifications_that_would_hide_a_choice_are_refused() {
    let base = appendix_a();
    let good = format!(
        "schema = \"frankenlife.experiment.v1\"\nbase = \"base.toml\"\n{EMISSION}\n{ECOLOGY}\n{EMISSION_CONDITIONS}"
    );
    let accepted = Experiment::new(spec(&good), base).expect("the good specification resolves");
    // An ablation's keys and a condition's own overrides are resolved and
    // recorded: nothing about a condition is implicit.
    // The identity covers the measures: a catalog measured by another set is
    // another experiment.
    let design: Value = serde_json::from_str(accepted.design()).expect("JSON");
    let names: Vec<&str> = MEASURES.iter().map(|measure| measure.name).collect();
    assert_eq!(
        design["measures"],
        serde_json::to_value(&names).expect("JSON")
    );
    assert_eq!(
        accepted.identity(),
        Sha256Digest::of(accepted.design().as_bytes())
    );
    let chemistry = &accepted.conditions[2];
    assert_eq!(chemistry.ablation, Some("chemistry-only"));
    assert_eq!(
        chemistry.set["model"],
        "\"field-ecology-v1-chemistry-only\""
    );
    assert_eq!(chemistry.set["world.width"], "32.0");

    let refused = |text: String, why: &str| {
        let result = Experiment::new(spec(&text), base);
        assert!(result.is_err(), "{why}: accepted");
    };
    refused(
        good.replace("held_out = [11, 12]", "held_out = [3, 12]"),
        "a held-out seed is a discovery seed",
    );
    refused(
        good.replace("discovery = [1, 2, 3]", "discovery = []"),
        "no discovery seed",
    );
    refused(
        good.replace("control = \"control\"", "control = \"nothing\""),
        "no control",
    );
    refused(
        good.replace(
            "selection = \"Every run of every condition is reported; none is excluded.\"",
            "selection = \" \"",
        ),
        "no selection procedure",
    );
    refused(
        good.replace("\"world.width\" = 32.0", "\"world.widths\" = 32.0"),
        "an override names no key",
    );
    refused(
        good.replace("\"world.width\" = 32.0", "\"seed\" = 9"),
        "an override sets the seed",
    );
    refused(
        good.replace("ablation = \"no-emission\"", "ablation = \"no-emission\"\n[conditions.set]\n\"emission.maximum_fractional_rate_per_second\" = 0.1"),
        "a condition changes its ablation's key",
    );
    refused(
        good.replace("ablation = \"no-emission\"", "ablation = \"no-rules\""),
        "an unknown ablation",
    );
    refused(
        good.replace("name = \"no-emission\"", "name = \"control\""),
        "a repeated condition name",
    );
    refused(
        good.replace("\"world.width\" = 32.0", "\"world.width\" = -32.0"),
        "an invalid condition",
    );
    refused(
        format!("{good}\n[sweep]\n\"costs.birth_energy\" = []\n"),
        "an empty sweep",
    );
    refused(
        format!("{good}\n[select]\nmeasure = \"beauty\"\nrule = \"max\"\n"),
        "an unknown measure",
    );
    assert!(
        toml::from_str::<Spec>(&format!("{good}\nextra = 1\n")).is_err(),
        "an unknown key"
    );

    // A directory with files but no catalog is not taken over.
    let root = scratch("refusals");
    fs::write(root.join("notes.txt"), "mine").expect("writes");
    let taken = flife_cli::experiment(
        &accepted,
        &root,
        ExperimentOptions {
            cpu_workers: None,
            controllers: ControllerChoice::Cpu,
        },
        |_| {},
    );
    assert!(
        matches!(taken, Err(CoreError::StateConflict { .. })),
        "{taken:?}"
    );
    assert_eq!(fs::read_dir(&root).expect("lists").count(), 1);
    assert_eq!(
        fs::read_to_string(root.join("notes.txt")).expect("notes"),
        "mine"
    );
}

#[test]
fn the_sign_flip_test_by_hand() {
    // [1, 2, 3]: only all-plus and all-minus reach |6| of 8 assignments.
    assert_eq!(sign_flip_p(&[1.0, 2.0, 3.0]), Some(0.25));
    // [3, 1]: sums 4, 2, -2, -4; two reach 4.
    assert_eq!(sign_flip_p(&[3.0, 1.0]), Some(0.5));
    // [1, -1]: the observed sum is 0, which every assignment reaches.
    assert_eq!(sign_flip_p(&[1.0, -1.0]), Some(1.0));
    assert_eq!(sign_flip_p(&[0.0, 0.0, 0.0]), Some(1.0));
    assert_eq!(sign_flip_p(&[]), None);
    assert_eq!(sign_flip_p(&[1.0; EXACT_TEST_MAX_SEEDS + 1]), None);
    assert_eq!(
        sign_flip_p(&[1.0; EXACT_TEST_MAX_SEEDS]),
        Some(2.0 / f64::from(1_u32 << EXACT_TEST_MAX_SEEDS))
    );
}

/// `analyze`'s refusal of `directories`, whose detail must contain `detail`.
#[track_caller]
fn refused_analysis(directories: &[&Path], detail: &str) {
    match analyze(directories) {
        Err(CoreError::StateConflict { detail: found, .. }) => {
            assert!(found.contains(detail), "{detail}: {found}");
        }
        other => panic!("expected a refusal naming {detail}, got {other:?}"),
    }
}

/// `flife analyze` (plan §14.6). The emission experiment run again on
/// disjoint seeds pools with the first. Each condition and split's pooled
/// differences, counts and exact p-value are the two reports' own
/// differences concatenated, and each experiment's part is its report's.
/// The binary prints the library's record, the same twice. Refused:
/// - one experiment alone, or one given twice;
/// - other ticks, metrics interval or control;
/// - a condition defined another way;
/// - a seed held out in one and a discovery seed of the other;
/// - a seed already pooled;
/// - a directory with no catalog, or a file there that is not one (left
///   as it was).
#[test]
fn analysis_pools_experiments_into_the_pairs_their_reports_compare() {
    let root = scratch("analyze");
    let run_in = |name: &str, header: &str, conditions: &str| {
        let directory = root.join(name);
        fs::create_dir_all(&directory).expect("creates the specification's directory");
        let spec = write_spec(&directory, header, conditions);
        let out = directory.join("out");
        let report = run(&spec, &out, 1, ControllerChoice::Cpu);
        (out, report)
    };
    let (first, a) = run_in("first", EMISSION, EMISSION_CONDITIONS);
    let again = EMISSION
        .replace("discovery = [1, 2, 3]", "discovery = [4, 5]")
        .replace("held_out = [11, 12]", "held_out = [13]");
    let (second, b) = run_in("second", &again, EMISSION_CONDITIONS);
    // The catalog's files, and the bytes of its database and log.
    let held = |directory: &Path| {
        let mut files: Vec<(String, Option<Vec<u8>>)> = fs::read_dir(directory)
            .expect("lists")
            .map(|entry| {
                let path = entry.expect("an entry").path();
                let name = path
                    .file_name()
                    .expect("a name")
                    .to_string_lossy()
                    .into_owned();
                let data = name
                    .strip_prefix(EXPERIMENT_CATALOG_FILE)
                    .is_some_and(|rest| rest.is_empty() || rest == "-wal")
                    .then(|| fs::read(&path).expect("reads"));
                (name, data)
            })
            .collect();
        files.sort();
        files
    };
    let before = (held(&first), held(&second));

    let analysis = analyze(&[&first, &second]).expect("the two pool");
    assert_eq!((held(&first), held(&second)), before, "read only");
    assert_eq!(analysis.schema, "frankenlife.analysis.v1");
    assert_eq!(analysis.base_config_hash, a.base_config_hash);
    assert_eq!(analysis.ticks, 120);
    assert_eq!(analysis.control, "control");
    let identities: Vec<&str> = analysis
        .experiments
        .iter()
        .map(|experiment| experiment.experiment.as_str())
        .collect();
    assert_eq!(identities, [a.experiment.as_str(), b.experiment.as_str()]);
    assert_eq!(analysis.experiments[0].runs, a.runs.len());
    assert_eq!(analysis.experiments[1].runs, b.runs.len());
    assert_eq!(analysis.comparisons.len(), a.comparisons.len());
    assert_eq!(analysis.measures.len(), MEASURES.len());
    let mut differing = 0;
    for pooled in &analysis.comparisons {
        let own = |report: &Report| {
            report
                .comparisons
                .iter()
                .find(|c| c.split == pooled.split && c.condition == pooled.condition)
                .cloned()
                .expect("each report compares it")
        };
        let (ca, cb) = (own(&a), own(&b));
        assert_eq!(pooled.control, "control");
        assert_eq!(
            pooled.experiments,
            [a.experiment.clone(), b.experiment.clone()]
        );
        assert_eq!(pooled.seeds, [ca.seeds.clone(), cb.seeds.clone()]);
        assert_eq!(
            pooled.unpaired_seeds,
            [ca.unpaired_seeds.clone(), cb.unpaired_seeds.clone()]
        );
        assert_eq!(pooled.effects.len(), MEASURES.len());
        for (measure, effect) in &pooled.effects {
            let (ea, eb) = (&ca.effects[measure], &cb.effects[measure]);
            let mut differences = ea.differences.clone();
            differences.extend(&eb.differences);
            assert_eq!(effect.differences, differences, "{measure}");
            assert_eq!(effect.n, ea.n + eb.n, "{measure}");
            assert_eq!(effect.higher, ea.higher + eb.higher, "{measure}");
            assert_eq!(effect.lower, ea.lower + eb.lower, "{measure}");
            assert_eq!(effect.equal, ea.equal + eb.equal, "{measure}");
            assert_eq!(effect.p_two_sided, sign_flip_p(&differences), "{measure}");
            if !differences.is_empty() {
                let mean = differences.iter().sum::<f64>() / differences.len() as f64;
                assert_eq!(effect.mean_difference, mean, "{measure}");
            }
            let mut undefined = ea.undefined_seeds.clone();
            undefined.extend(&eb.undefined_seeds);
            assert_eq!(effect.undefined_seeds, undefined, "{measure}");
            assert_eq!(
                pooled.parts[measure],
                [
                    Part {
                        n: ea.n,
                        mean_difference: ea.mean_difference
                    },
                    Part {
                        n: eb.n,
                        mean_difference: eb.mean_difference
                    }
                ],
                "{measure}"
            );
            differing += usize::from(differences.iter().any(|difference| *difference != 0.0));
        }
    }
    assert!(differing > 0, "the ablations change some measure");

    let printed = |directories: &[&Path]| {
        let output = Command::new(env!("CARGO_BIN_EXE_flife"))
            .arg("analyze")
            .args(directories)
            .output()
            .expect("flife runs");
        (output.status.code(), output.stdout, output.stderr)
    };
    let (status, out, err) = printed(&[&first, &second]);
    assert_eq!(status, Some(0), "{}", String::from_utf8_lossy(&err));
    let text = String::from_utf8_lossy(&out);
    assert_eq!(text.lines().count(), 1, "one record");
    let record: Value = serde_json::from_str(text.trim_end()).expect("JSON");
    assert_eq!(record, serde_json::to_value(&analysis).expect("serializes"));
    assert_eq!(printed(&[&first, &second]).1, out, "the same bytes again");

    refused_analysis(&[&first], "at least two");
    refused_analysis(&[&first, &first], "given twice");
    let shorter = EMISSION
        .replace("ticks = 120", "ticks = 60")
        .replace("discovery = [1, 2, 3]", "discovery = [6]")
        .replace("held_out = [11, 12]", "held_out = []");
    let two = "[[conditions]]\nname = \"control\"\n\n[[conditions]]\nname = \"no-emission\"\nablation = \"no-emission\"\n";
    let (short, _) = run_in("short", &shorter, two);
    refused_analysis(&[&first, &short], "ticks 60");
    let one_seed = EMISSION
        .replace("discovery = [1, 2, 3]", "discovery = [7]")
        .replace("held_out = [11, 12]", "held_out = []");
    let redefined = two.replace(
        "ablation = \"no-emission\"",
        "ablation = \"chemistry-only\"",
    );
    let (other, _) = run_in("redefined", &one_seed, &redefined);
    refused_analysis(&[&first, &other], "defined differently");
    let repeated = EMISSION
        .replace("discovery = [1, 2, 3]", "discovery = [2]")
        .replace("held_out = [11, 12]", "held_out = []");
    let (again, _) = run_in("repeated", &repeated, two);
    refused_analysis(&[&first, &again], "counted twice");
    let sampled = EMISSION
        .replace("ticks = 120", "ticks = 120\nmetrics_every = 40")
        .replace("discovery = [1, 2, 3]", "discovery = [8]")
        .replace("held_out = [11, 12]", "held_out = []");
    let (sampled, _) = run_in("sampled", &sampled, two);
    refused_analysis(&[&first, &sampled], "metrics interval 40");
    let controlled = EMISSION
        .replace("control = \"control\"", "control = \"no-emission\"")
        .replace("discovery = [1, 2, 3]", "discovery = [9]")
        .replace("held_out = [11, 12]", "held_out = []");
    let (controlled, _) = run_in("controlled", &controlled, two);
    refused_analysis(&[&first, &controlled], "control no-emission");
    // Held out here, but a discovery seed of the first: its control run
    // would be in both splits, whichever order they are given in.
    let crossed = EMISSION
        .replace("discovery = [1, 2, 3]", "discovery = [10]")
        .replace("held_out = [11, 12]", "held_out = [3]");
    let (crossed, _) = run_in("crossed", &crossed, two);
    refused_analysis(&[&first, &crossed], "seed 3 is held out");
    refused_analysis(&[&crossed, &first], "seed 3 is held out");
    let empty = root.join("empty");
    fs::create_dir_all(&empty).expect("creates an empty directory");
    assert!(matches!(
        analyze(&[&first, &empty]),
        Err(CoreError::StorageFailed { .. })
    ));
    assert_eq!(
        fs::read_dir(&empty).expect("lists").count(),
        0,
        "nothing created"
    );
    // A file in the catalog's place that is not a database is refused, and
    // left as it was.
    let garbage = root.join("garbage");
    fs::create_dir_all(&garbage).expect("creates a directory");
    fs::write(garbage.join(EXPERIMENT_CATALOG_FILE), b"not a database").expect("writes");
    assert!(matches!(
        analyze(&[&first, &garbage]),
        Err(CoreError::StorageFailed { .. })
    ));
    assert_eq!(
        fs::read(garbage.join(EXPERIMENT_CATALOG_FILE)).expect("reads"),
        b"not a database"
    );
    assert_eq!(
        fs::read_dir(&garbage).expect("lists").count(),
        1,
        "nothing created beside it"
    );
    let (status, out, err) = printed(&[&first, &first]);
    assert_eq!(status, Some(2));
    assert!(out.is_empty(), "nothing analyzed");
    assert!(String::from_utf8_lossy(&err).contains("given twice"));
}

#[test]
fn sweep_combination_count_overflow_is_refused_without_panicking() {
    let dir = scratch("sweep_overflow");
    fs::write(dir.join("base.toml"), appendix_a()).expect("writes base");
    let mut spec = String::from(
        r#"
schema = "frankenlife.experiment.v1"
name = "overflow-sweep"
hypothesis = "overflowing cartesian sweep is refused cleanly"
base = "base.toml"
ticks = 1
control = "control"
selection = "none"

[seeds]
discovery = [1]

[[conditions]]
name = "control"

[sweep]
"#,
    );
    // 65 independent 2-value sweep keys => 2^65 combinations, overflowing usize.
    for i in 0..65 {
        spec.push_str(&format!("\"synthetic.key_{i}\" = [0, 1]\n"));
    }
    let path = dir.join("experiment.toml");
    fs::write(&path, spec).expect("writes spec");
    let err = Experiment::load(&path).expect_err("2^65 sweep must refuse with overflow");
    assert!(
        matches!(err, CoreError::Overflow { .. }),
        "expected CoreError::Overflow, got {err:?}"
    );

    // 20 independent 2-value sweep keys => 1_048_576 combinations (fits usize,
    // exceeds the combination cap without allocating gigabytes).
    let mut huge = String::from(
        r#"
schema = "frankenlife.experiment.v1"
name = "huge-sweep"
hypothesis = "oversized cartesian sweep is refused before allocation"
base = "base.toml"
ticks = 1
control = "control"
selection = "none"

[seeds]
discovery = [1]

[[conditions]]
name = "control"

[sweep]
"#,
    );
    for i in 0..20 {
        huge.push_str(&format!("\"synthetic.key_{i}\" = [0, 1]\n"));
    }
    let huge_path = dir.join("huge.toml");
    fs::write(&huge_path, huge).expect("writes huge spec");
    let huge_err = Experiment::load(&huge_path).expect_err("2^20 sweep must refuse before OOM");
    assert!(
        matches!(huge_err, CoreError::InvalidConfig(_)),
        "expected CoreError::InvalidConfig, got {huge_err:?}"
    );
    assert!(huge_err.to_string().contains("combinations"), "{huge_err}");
}

/// The disk crosses the x seam and contains exactly eight cell centres:
/// (0,0), (15,0), (1,0), (14,0), (0,1), (15,1), (0,15), (15,15).
/// Two equal interventions differ only in whether they land inside it.
fn regional_fixture(dual: bool) -> (String, Spec) {
    let mut config = RunConfig::from_toml(appendix_a()).expect("reference configuration");
    config.world.width = 16.0;
    config.world.height = 16.0;
    config.world.grid_width = 16;
    config.world.grid_height = 16;
    config.world.diffusion = 0.0;
    config.world.decay_per_second = 0.0;
    config.population.initial_count = 0;
    config.population.maximum_count = 64;
    config.sources.count = 0;
    config.sources.sigma_world_units = 1.5;
    config.field_initialization.energy_per_cell = 2.0;
    config.chemistry.uptake_capacity_per_second = 0.0;
    config.reproduction.maximum_attempt_rate_per_second = 0.0;
    config.emission.maximum_fractional_rate_per_second = 0.0;
    config.costs.basal_energy_per_second = 0.0;
    config.costs.sensor_energy_per_second_at_unit_scale = 0.0;
    config.costs.neural_energy_per_parameter_evaluation = 0.0;
    config.costs.motion_energy_per_speed_squared_second = 0.0;
    config.execution.cpu_workers = 1;
    config.execution.command_durability = "volatile-in-memory".into();
    if dual {
        config.model = "field-ecology-v2".into();
        config.v2 = Some(V2Config {
            profile: "minimal".into(),
            enabled_features: vec!["dual-carrier-trails".into()],
            ..Default::default()
        });
    }
    let base = validate(config)
        .expect("stationary field fixture")
        .canonical_toml();
    let mut text = String::from(
        r#"
schema = "frankenlife.experiment.v1"
name = "regional-endpoints"
hypothesis = "A local perturbation changes local holdings; a remote one does not"
base = "unused.toml"
ticks = 1
metrics_every = 0
control = "control"
selection = "Select by declared discovery endpoints, retaining every outcome"
extra_measures = ["region_live", "region_lineages_alive", "region_cells",
                  "region_organism_energy", "region_field_energy",
                  "region_nutrient_energy", "region_trail_energy", "region_total_energy"]
measurement_region = { center = [0.0, 0.5], radius = 1.5 }

[seeds]
discovery = [11]
held_out = [21]

[[conditions]]
name = "control"
"#,
    );
    for (name, cell) in [("local", [15, 0]), ("remote", [8, 8])] {
        text.push_str(&format!(
            "\n[[conditions]]\nname = \"{name}\"\n\
             [[conditions.interventions]]\nkind = \"introduce-organisms\"\n\
             tick = 0\ncell = {cell:?}\ncount = 2\nenergy = 3.0\n\
             [[conditions.interventions]]\nkind = \"inject-energy\"\n\
             tick = 0\ncell = {cell:?}\namount = 8.0\n"
        ));
    }
    (base, spec(&text))
}

fn run_regional(experiment: &Experiment, out: &Path) -> Report {
    flife_cli::experiment(
        experiment,
        out,
        ExperimentOptions {
            cpu_workers: Some(std::num::NonZeroUsize::MIN),
            controllers: ControllerChoice::Cpu,
        },
        |_| {},
    )
    .expect("regional experiment")
}

#[test]
fn regional_endpoints_measure_the_periodic_disk_and_select_without_metrics() {
    let root = scratch("regional-endpoints");
    let (base, mut input) = regional_fixture(false);
    let legacy = {
        let mut input = input.clone();
        input.extra_measures.clear();
        input.measurement_region = None;
        Experiment::new(input, &base).expect("same worlds without observations")
    };
    input.select = Some(
        toml::from_str("measure = \"region_total_energy\"\nrule = \"max\"")
            .expect("regional selection"),
    );
    let measured = Experiment::new(input, &base).expect("regional design");
    let report = run_regional(&measured, &root.join("measured"));
    let unobserved = run_regional(&legacy, &root.join("unobserved"));
    assert_eq!(report.measurement_region, measured.spec.measurement_region);
    assert_eq!(report.selection.selected.as_deref(), Some("local"));
    assert_eq!(
        report.runs.len(),
        5,
        "three discovery and two held-out runs"
    );
    assert_eq!(report.measures.len(), MEASURES.len() + 8);
    for row in &report.runs {
        assert!(row.result.complete());
        assert_eq!(row.result.tick, 1);
        let measures = row.result.measures.expect("completed measures");
        assert!(measures.last.is_none(), "metrics are disabled");
        assert!(
            measures.field_carriers.is_none(),
            "whole-world extras were not declared"
        );
        let region = measures.region.expect("regional endpoint");
        let local = row.condition == "local";
        assert_eq!(region.organisms, if local { 2 } else { 0 });
        assert_eq!(region.lineages, if local { 2 } else { 0 });
        assert_eq!(region.cells, 8);
        assert_eq!(region.organism_energy, if local { 6.0 } else { 0.0 });
        assert_eq!(region.field_energy, if local { 24.0 } else { 16.0 });
        assert_eq!(region.field_carriers.nutrient, region.field_energy);
        assert_eq!(region.field_carriers.trail, None);
        assert_eq!(region.total_energy, if local { 30.0 } else { 16.0 });
        let original = unobserved
            .runs
            .iter()
            .find(|candidate| {
                candidate.condition == row.condition
                    && candidate.split == row.split
                    && candidate.seed == row.seed
            })
            .expect("same unobserved job");
        assert_eq!(
            row.result.digest, original.result.digest,
            "measurement leaves the world unchanged"
        );
        let serialized = serde_json::to_value(&original.result).expect("legacy result");
        assert!(serialized["measures"].get("region").is_none());
    }
    for comparison in &report.comparisons {
        let local = comparison.condition == "local";
        assert_eq!(
            comparison.effects["region_live"].differences,
            [if local { 2.0 } else { 0.0 }]
        );
        assert_eq!(
            comparison.effects["region_total_energy"].differences,
            [if local { 14.0 } else { 0.0 }]
        );
        assert_eq!(comparison.effects["region_trail_energy"].n, 0);
        assert_eq!(
            comparison.effects["region_trail_energy"].undefined_seeds,
            comparison.seeds
        );
    }
    let legacy_design: Value = serde_json::from_str(legacy.design()).expect("legacy design");
    let legacy_report = serde_json::to_value(&unobserved).expect("legacy report");
    assert!(legacy_design.get("measurement_region").is_none());
    assert!(legacy_report.get("measurement_region").is_none());
    let imported = root.join("imported");
    import_shards(&measured, &imported, &[root.join("measured")]).expect("regional shard import");
    assert_eq!(run_regional(&measured, &imported), report);
}

#[test]
fn regional_zero_trail_is_observed_and_missing_regional_payloads_are_refused() {
    let root = scratch("regional-availability");
    let (base, input) = regional_fixture(true);
    let experiment = Experiment::new(input, &base).expect("dual-carrier regional design");
    let source = root.join("source");
    let report = run_regional(&experiment, &source);
    for row in &report.runs {
        let region = row
            .result
            .measures
            .expect("measures")
            .region
            .expect("region");
        assert_eq!(region.field_carriers.trail, Some(0.0));
        let encoded = serde_json::to_value(region).expect("endpoint JSON");
        assert_eq!(encoded["field_carriers"]["trail"], 0.0);
    }
    for comparison in &report.comparisons {
        let effect = &comparison.effects["region_trail_energy"];
        assert_eq!(effect.n, 1);
        assert_eq!(effect.differences, [0.0]);
        assert!(effect.undefined_seeds.is_empty());
    }
    let rows = ExperimentCatalog::read(&source.join(EXPERIMENT_CATALOG_FILE))
        .expect("catalog")
        .runs()
        .expect("runs");
    for label in [
        "missing-region",
        "missing-trail",
        "negative-energy",
        "wrong-total",
        "wrong-count",
    ] {
        let mut malformed = rows.clone();
        for row in &mut malformed {
            let mut result: Value = serde_json::from_str(&row.result).expect("result JSON");
            match label {
                "missing-region" => {
                    result["measures"]
                        .as_object_mut()
                        .expect("measures")
                        .remove("region");
                }
                "missing-trail" => {
                    result["measures"]["region"]["field_carriers"]
                        .as_object_mut()
                        .expect("carriers")
                        .remove("trail");
                }
                "negative-energy" => {
                    result["measures"]["region"]["organism_energy"] = (-1.0).into();
                }
                "wrong-total" => result["measures"]["region"]["total_energy"] = 999.0.into(),
                _ => result["measures"]["region"]["lineages"] = 999.into(),
            }
            row.result = serde_json::to_string(&result).expect("malformed result");
        }
        assert!(
            Report::of(&experiment, &malformed, None).is_err(),
            "{label}"
        );
        let shard = root.join(label);
        fs::create_dir_all(shard.join(RUNS_DIR)).expect("tampered shard directory");
        let mut catalog = ExperimentCatalog::open(
            &shard.join(EXPERIMENT_CATALOG_FILE),
            &experiment.identity().to_hex(),
            experiment.design(),
        )
        .expect("tampered catalog");
        for mut row in malformed {
            let mut manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
            manifest["results"]["result"] = serde_json::from_str(&row.result).expect("result");
            row.manifest = serde_json::to_string(&manifest).expect("matching malformed manifest");
            let file = format!("run-{:06}.ndjson", row.ordinal);
            fs::copy(
                source.join(RUNS_DIR).join(&file),
                shard.join(RUNS_DIR).join(file),
            )
            .expect("genuine records");
            catalog.record(&row).expect("tampered row");
        }
        drop(catalog);
        let destination = root.join(format!("{label}-import"));
        let error = import_shards(&experiment, &destination, &[shard])
            .expect_err("incomplete endpoint refuses");
        let expected = if label == "missing-trail" {
            "trail"
        } else {
            "regional"
        };
        assert!(error.to_string().contains(expected), "{label}: {error}");
        assert!(
            ExperimentCatalog::read(&destination.join(EXPERIMENT_CATALOG_FILE))
                .expect("destination")
                .runs()
                .expect("rows")
                .is_empty()
        );
    }
}

#[test]
fn regional_declarations_validate_every_grid_and_change_experiment_identity() {
    let (base, input) = regional_fixture(false);
    let original = Experiment::new(input.clone(), &base).expect("regional design");
    for region in [
        None,
        Some(Disk {
            center: [f64::NAN, 0.5],
            radius: 1.5,
        }),
        Some(Disk {
            center: [0.0, f64::INFINITY],
            radius: 1.5,
        }),
        Some(Disk {
            center: [-0.5, 0.5],
            radius: 1.5,
        }),
        Some(Disk {
            center: [16.0, 0.5],
            radius: 1.5,
        }),
        Some(Disk {
            center: [0.0, 0.5],
            radius: 0.0,
        }),
        Some(Disk {
            center: [0.0, 0.5],
            radius: -1.0,
        }),
        Some(Disk {
            center: [0.0, 0.5],
            radius: f64::INFINITY,
        }),
        Some(Disk {
            center: [0.0, 0.5],
            radius: 8.1,
        }),
    ] {
        let mut changed = input.clone();
        changed.measurement_region = region;
        let error = Experiment::new(changed, &base).expect_err("invalid regional geometry");
        assert!(error.to_string().contains("measurement_region"), "{error}");
    }
    let mut undeclared = input.clone();
    undeclared.extra_measures.clear();
    assert!(
        Experiment::new(undeclared, &base).is_err(),
        "unused region refuses"
    );
    let mut unselected = input.clone();
    unselected.extra_measures = vec!["region_live".into()];
    unselected.select = Some(
        toml::from_str("measure = \"region_total_energy\"\nrule = \"max\"").expect("selection"),
    );
    assert!(
        Experiment::new(unselected, &base).is_err(),
        "selection requires its exact extra"
    );
    let mut other_grid = input.clone();
    other_grid.measurement_region = Some(Disk {
        center: [12.0, 0.5],
        radius: 1.5,
    });
    for (key, value) in [
        ("world.width", 8.0),
        ("sensors.maximum_scale_world_units", 8.0),
        ("sources.sigma_world_units", 0.75),
    ] {
        other_grid.conditions[1]
            .set
            .insert(key.into(), toml::Value::Float(value));
    }
    let error = Experiment::new(other_grid, &base).expect_err("region must fit every condition");
    assert!(
        error
            .to_string()
            .contains("condition `local` measurement_region"),
        "{error}"
    );
    assert!(toml::from_str::<Disk>("center = [0.0, 0.5]\nradius = 1.5\nextra = 1").is_err());

    let root = scratch("regional-declaration-identity");
    let source = root.join("source");
    run_regional(&original, &source);
    for (index, region) in [
        Disk {
            center: [0.5, 0.5],
            radius: 1.5,
        },
        Disk {
            center: [0.0, 0.5],
            radius: 2.0,
        },
    ]
    .into_iter()
    .enumerate()
    {
        let mut changed = input.clone();
        changed.measurement_region = Some(region);
        let changed = Experiment::new(changed, &base).expect("different valid region");
        assert_ne!(original.identity(), changed.identity());
        assert_ne!(
            original.job_id(1, "control", DISCOVERY, 11),
            changed.job_id(1, "control", DISCOVERY, 11)
        );
        assert!(
            import_shards(
                &changed,
                &root.join(format!("changed-{index}")),
                std::slice::from_ref(&source),
            )
            .is_err()
        );
    }
    let shard = root.join("changed-manifest");
    fs::create_dir_all(shard.join(RUNS_DIR)).expect("changed manifest directory");
    let mut catalog = ExperimentCatalog::open(
        &shard.join(EXPERIMENT_CATALOG_FILE),
        &original.identity().to_hex(),
        original.design(),
    )
    .expect("unchanged design");
    let rows = ExperimentCatalog::read(&source.join(EXPERIMENT_CATALOG_FILE))
        .expect("source catalog")
        .runs()
        .expect("source rows");
    for mut row in rows {
        let mut manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
        manifest["provenance"]["measurement_region"]["radius"] = 2.0.into();
        row.manifest = serde_json::to_string(&manifest).expect("different declared region");
        let file = format!("run-{:06}.ndjson", row.ordinal);
        fs::copy(
            source.join(RUNS_DIR).join(&file),
            shard.join(RUNS_DIR).join(file),
        )
        .expect("genuine records");
        catalog.record(&row).expect("tampered manifest");
    }
    drop(catalog);
    let error = import_shards(&original, &root.join("manifest-import"), &[shard])
        .expect_err("manifest region must agree with the design");
    assert!(error.to_string().contains("measurement_region"), "{error}");
}
