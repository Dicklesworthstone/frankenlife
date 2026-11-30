//! FL-041 / FL-057: experiment recording is bounded by one sample and a
//! fixed writer buffer, not elapsed simulation time. A failed recording
//! never becomes a scientific result in the catalog.

#![allow(
    clippy::expect_used,
    reason = "test failures identify the measured operation"
)]

use std::fs;
use std::io::Read as _;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(target_os = "linux")]
use flife_cli::REPORT_FILE;
use flife_cli::{ControllerChoice, EXPERIMENT_CATALOG_FILE, Experiment, ExperimentOptions, Spec};
#[cfg(target_os = "linux")]
use flife_core::CoreError;
use flife_core::Sha256Stream;
use flife_store::ExperimentCatalog;
use peak_alloc::PeakAlloc;

#[global_allocator]
static ALLOC: PeakAlloc = PeakAlloc;
static SERIAL: Mutex<()> = Mutex::new(());
const BASE: &str = include_str!("../../../presets/reference-small-world.toml");

fn directory(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "flife-experiment-streaming-{}-{}-{name}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    fs::create_dir_all(&path).expect("test directory");
    path
}

fn design(ticks: u64) -> Experiment {
    let spec: Spec = toml::from_str(&format!(
        r#"
schema = "frankenlife.experiment.v1"
name = "bounded-recording"
hypothesis = "Recording the same living world longer has bounded heap cost"
base = "unused.toml"
ticks = {ticks}
metrics_every = 1
control = "control"
selection = "Every run is retained, with no selection."

[seeds]
discovery = [7]

[set]
"world.width" = 8.0
"world.height" = 8.0
"world.grid_width" = 8
"world.grid_height" = 8
"population.initial_count" = 4
"population.maximum_count" = 8
"population.initial_energy" = 100.0
"sources.count" = 0
"sources.sigma_world_units" = 1.0
"sensors.maximum_scale_world_units" = 8.0
"reproduction.maximum_attempt_rate_per_second" = 0.0
"emission.maximum_fractional_rate_per_second" = 0.0
"costs.basal_energy_per_second" = 0.0
"execution.command_durability" = "volatile-in-memory"

[[conditions]]
name = "control"

[[conditions]]
name = "replicate"
"#
    ))
    .expect("experiment specification");
    Experiment::new(spec, BASE).expect("valid experiment")
}

fn options() -> ExperimentOptions {
    ExperimentOptions {
        cpu_workers: Some(NonZeroUsize::MIN),
        controllers: ControllerChoice::Cpu,
    }
}

fn measured_run(experiment: &Experiment, directory: &Path) -> usize {
    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let report = flife_cli::experiment(experiment, directory, options(), |_| {})
        .expect("the experiment completes");
    let peak = ALLOC.peak_usage().saturating_sub(base);
    assert_eq!(report.runs.len(), 2);
    assert!(
        report
            .runs
            .iter()
            .all(|run| run.result.status == "reached" && !run.result.extinct)
    );
    peak
}

#[test]
fn long_experiments_stream_records_without_retaining_the_run_history() {
    let _serial = SERIAL.lock().expect("isolated allocator measurement");
    let root = directory("memory");
    // Initialize shared libraries before comparing the same four-organism
    // world at short and long durations. Every tick still evaluates its own
    // controllers and records a complete metrics sample.
    measured_run(&design(2), &root.join("warm"));
    let short = measured_run(&design(32), &root.join("short"));
    let long_dir = root.join("long");
    let long = measured_run(&design(4096), &long_dir);
    let rows = ExperimentCatalog::read(&long_dir.join(EXPERIMENT_CATALOG_FILE))
        .expect("catalog")
        .runs()
        .expect("rows");
    let mut written = 0;
    for row in rows {
        let path = long_dir
            .join("runs")
            .join(format!("run-{:06}.ndjson", row.ordinal));
        written += fs::metadata(&path).expect("record length").len();
        let mut file = fs::File::open(path).expect("records");
        let mut hash = Sha256Stream::new();
        let mut block = [0; 64 * 1024];
        loop {
            let count = file.read(&mut block).expect("read records");
            if count == 0 {
                break;
            }
            hash.update(&block[..count]);
        }
        assert_eq!(hash.finish().to_hex(), row.records_sha256);
    }
    assert!(
        written > 8 * 1024 * 1024,
        "the run must write enough history to expose retention: {written}"
    );
    assert!(
        long <= short + 2 * 1024 * 1024,
        "short peak {short}, long peak {long}, {written} bytes of recorded history"
    );
}

#[test]
#[cfg(target_os = "linux")]
fn a_full_recording_sink_stops_the_run_without_cataloging_a_false_result() {
    let _serial = SERIAL.lock().expect("isolated allocator measurement");
    let root = directory("full-sink");
    let experiment = design(4096);
    drop(
        ExperimentCatalog::open(
            &root.join(EXPERIMENT_CATALOG_FILE),
            &experiment.identity().to_hex(),
            experiment.design(),
        )
        .expect("catalog"),
    );
    let runs = root.join("runs");
    fs::create_dir_all(&runs).expect("record directory");
    // The kernel supplies a genuine ENOSPC write failure, after a run has
    // emitted enough data to flush the bounded recording buffer.
    std::os::unix::fs::symlink("/dev/full", runs.join("run-000001.partial"))
        .expect("full recording sink");
    let error = flife_cli::experiment(&experiment, &root, options(), |_| {})
        .expect_err("recording failure must stop the ensemble");
    assert!(matches!(
        error,
        CoreError::StorageFailed {
            operation: "write experiment records",
            ..
        }
    ));
    assert!(
        ExperimentCatalog::read(&root.join(EXPERIMENT_CATALOG_FILE))
            .expect("catalog")
            .runs()
            .expect("rows")
            .is_empty()
    );
    assert!(!root.join(REPORT_FILE).exists());
    assert_eq!(fs::read_dir(&runs).expect("records directory").count(), 0);

    // The failed run's identity remains available for a complete retry.
    let report = flife_cli::experiment(&experiment, &root, options(), |_| {})
        .expect("retry uses ordinary disk");
    assert_eq!(report.runs.len(), 2);
    assert!(report.runs.iter().all(|run| run.result.status == "reached"));
}
