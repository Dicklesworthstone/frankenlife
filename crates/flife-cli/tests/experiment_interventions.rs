//! Designed perturbations must reach the same worlds and outcomes as direct
//! engine interventions, including in independent shards and pooled analyses.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test oracles"
)]

#[allow(dead_code)]
mod common;

use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use flife_cli::experiment::{DISCOVERY, RUNS_DIR};
use flife_cli::{
    ControllerChoice, EXPERIMENT_CATALOG_FILE, EnsembleOptions, EnsembleOutcome, Experiment,
    REPORT_FILE, RunResult, Spec, analyze, found, import_shards, run_ensemble,
};
use flife_core::ids::OrganismId;
use flife_core::{CoreError, RunConfig, Sha256Digest, ValidatedConfig, validate};
use flife_engine::{Disposition, FieldCarrier, Intervention, Stepped};
use flife_store::ExperimentCatalog;
use serde_json::{Value, json};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");
const HORIZON: u64 = 8;
const INJURY: &str = r#"
[[conditions.interventions]]
kind = "remove-organisms"
tick = 3
center = [8.0, 8.0]
radius = 3.0
disposition = "remove"
"#;

// Declaration order deliberately differs from application order. The two
// introductions share tick zero, so their relative order assigns identities.
const RECOVERY: &str = r#"
[[conditions.interventions]]
kind = "remove-organisms"
tick = 3
center = [8.0, 8.0]
radius = 3.0
disposition = "remove"

[[conditions.interventions]]
kind = "introduce-clones"
tick = 0
donor = 0
cell = [4, 5]
count = 2
energy = 2.5

[[conditions.interventions]]
kind = "introduce-organisms"
tick = 0
cell = [6, 7]
count = 1
energy = 3.0

[[conditions.interventions]]
kind = "inject-energy"
tick = 1
cell = [1, 2]
amount = 2.5

[[conditions.interventions]]
kind = "inject-material"
tick = 1
cell = [2, 3]
amount = 1.25
direction = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

[[conditions.interventions]]
kind = "inject-energy-region"
tick = 2
center = [0.5, 0.5]
radius = 1.25
amount = 4.0

[[conditions.interventions]]
kind = "inject-material-region"
tick = 5
center = [15.5, 15.5]
radius = 1.25
amount = 2.0
direction = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

[[conditions.interventions]]
kind = "edit-source"
tick = 6
source = 0
power = 0.0
direction = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

[[conditions.interventions]]
kind = "shift-source"
tick = 4
source = 1
displacement = [3.5, -2.0]
"#;

const REGION: &str = r#"
[[conditions.interventions]]
kind = "inject-energy-region"
tick = 1
center = [0.0, 0.5]
radius = 0.5
amount = 1.0
"#;

const FIELD_REMOVAL: &str = r#"
[[conditions.interventions]]
kind = "remove-field-region"
tick = 3
carrier = "nutrient"
center = [0.5, 0.5]
radius = 1.0
fraction = 0.5
"#;

fn fixture(label: &str) -> (PathBuf, String) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "flife-experiment-protocol-{label}-{}-{stamp}-{}",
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
    let base = validate(config)
        .expect("valid small ecology")
        .canonical_toml();
    fs::write(root.join("base.toml"), &base).expect("base configuration");
    (root, base)
}

fn specification(conditions: &str, discovery: &[u64], held_out: &[u64]) -> String {
    format!(
        r#"schema = "frankenlife.experiment.v1"
name = "boundary-injury-recovery"
hypothesis = "H4: declared boundary injury and recovery change the ecology"
base = "base.toml"
ticks = {HORIZON}
metrics_every = 2
control = "control"
selection = "All declared discovery and held-out runs are retained."

[seeds]
discovery = {discovery:?}
held_out = {held_out:?}

[[conditions]]
name = "control"
{conditions}
"#
    )
}

fn treatment(protocol: &str) -> String {
    format!("\n[[conditions]]\nname = \"treated\"\n{protocol}")
}

fn resolve(base: &str, text: &str) -> Experiment {
    let spec: Spec = toml::from_str(text).expect("specification parses");
    Experiment::new(spec, base).expect("valid experiment")
}

fn save_spec(root: &Path, name: &str, text: &str) -> PathBuf {
    let path = root.join(format!("{name}.toml"));
    fs::write(&path, text).expect("specification");
    path
}

fn options(parallel: usize) -> EnsembleOptions {
    EnsembleOptions {
        controllers: ControllerChoice::Cpu,
        cpu_workers: NonZeroUsize::new(1),
        parallel: NonZeroUsize::new(parallel).expect("positive parallelism"),
        ..EnsembleOptions::default()
    }
}

fn complete(experiment: &Experiment, out: &Path, options: &EnsembleOptions) {
    assert!(matches!(
        run_ensemble(experiment, out, options, |_| {}).expect("ensemble"),
        EnsembleOutcome::Complete(_)
    ));
}

fn injury() -> Intervention {
    Intervention::RemoveOrganisms {
        center: [8.0, 8.0],
        radius: 3.0,
        disposition: Disposition::Remove,
    }
}

/// This oracle does not deserialize or execute ScheduledCommand. It supplies
/// engine actions directly and observes the energy actually applied.
fn reference(config: &ValidatedConfig, condition: &str) -> (String, Vec<Value>) {
    let mut direction = [0.0; 32];
    direction[0] = 1.0;
    let actions = match condition {
        "control" => Vec::new(),
        "injury" => vec![(3, injury())],
        "recovery" => vec![
            (3, injury()),
            (
                0,
                Intervention::IntroduceClones {
                    donor: OrganismId::new(0),
                    cell: [4, 5],
                    count: 2,
                    energy: 2.5,
                },
            ),
            (
                0,
                Intervention::IntroduceOrganisms {
                    cell: [6, 7],
                    count: 1,
                    energy: 3.0,
                },
            ),
            (
                1,
                Intervention::InjectEnergy {
                    cell: [1, 2],
                    amount: 2.5,
                },
            ),
            (
                1,
                Intervention::InjectMaterial {
                    cell: [2, 3],
                    amount: 1.25,
                    direction,
                },
            ),
            (
                2,
                Intervention::InjectEnergyRegion {
                    center: [0.5, 0.5],
                    radius: 1.25,
                    amount: 4.0,
                },
            ),
            (
                5,
                Intervention::InjectMaterialRegion {
                    center: [15.5, 15.5],
                    radius: 1.25,
                    amount: 2.0,
                    direction,
                },
            ),
            (
                6,
                Intervention::EditSource {
                    source: 0,
                    power: 0.0,
                    direction,
                },
            ),
            (
                4,
                Intervention::ShiftSource {
                    source: 1,
                    displacement: [3.5, -2.0],
                },
            ),
        ],
        _ => panic!("unknown condition"),
    };
    let mut world = found(config).expect("reference world");
    assert_eq!(world.population().ids().next(), Some(OrganismId::new(0)));
    let mut outcomes = vec![Value::Null; actions.len()];
    let mut cursor = 0_u64;
    while world.tick().get() < HORIZON {
        let tick = world.tick().get();
        let due: Vec<_> = actions
            .iter()
            .enumerate()
            .filter(|(_, (at, _))| *at == tick)
            .collect();
        let batch: Vec<_> = due.iter().map(|(_, (_, action))| *action).collect();
        let Stepped::Published(report) = world.step_with(&batch).expect("reference tick") else {
            panic!("reference cannot pause at this population limit");
        };
        assert_eq!(report.interventions.len(), due.len());
        for ((index, _), applied) in due.iter().zip(&report.interventions) {
            outcomes[*index] = json!({
                "id": u64::try_from(*index + 1).expect("small command identity"),
                "effective_tick": tick,
                "status": {
                    "state": "applied", "tick": tick, "published": report.tick.get(),
                    "epoch": report.epoch.get(), "applied": applied.applied, "cursor": cursor,
                },
            });
            cursor += 1;
        }
    }
    (world.digest().to_hex(), outcomes)
}

#[test]
fn declared_perturbations_match_engine_worlds_outcomes_and_distributed_reports() {
    let (root, base) = fixture("execution");
    let conditions = format!(
        "\n[[conditions]]\nname = \"injury\"\n{INJURY}\
         \n[[conditions]]\nname = \"recovery\"\n{RECOVERY}"
    );
    let text = specification(&conditions, &[11, 12], &[21]);
    let spec_path = save_spec(&root, "experiment", &text);
    let experiment = resolve(&base, &text);
    let declared: toml::Value = toml::from_str(&text).expect("raw declared protocol");
    let serial = root.join("serial");
    let output = common::output(
        Command::new(env!("CARGO_BIN_EXE_flife"))
            .arg("experiment")
            .arg(&spec_path)
            .arg("--out")
            .arg(&serial)
            .args(["--controllers", "cpu", "--cpu-workers", "2"]),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let serial_report = fs::read(serial.join(REPORT_FILE)).expect("CLI report");
    let catalog = ExperimentCatalog::read(&serial.join(EXPERIMENT_CATALOG_FILE))
        .expect("CLI catalog")
        .runs()
        .expect("cataloged runs");
    assert_eq!(catalog.len(), 9);
    for row in &catalog {
        let condition = experiment
            .conditions
            .iter()
            .position(|condition| condition.name == row.condition)
            .expect("condition index");
        let config = experiment
            .configuration(condition, row.seed)
            .expect("configuration");
        let (digest, outcomes) = reference(&config, &row.condition);
        let result: RunResult = serde_json::from_str(&row.result).expect("run result");
        assert_eq!(result.status, "reached");
        assert_eq!(result.tick, HORIZON);
        assert_eq!(result.digest.as_deref(), Some(digest.as_str()));
        let manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
        let provenance = &manifest["provenance"];
        assert_eq!(provenance["interventions"], outcomes.len());
        if outcomes.is_empty() {
            assert!(provenance.get("scheduled_interventions").is_none());
            assert!(provenance.get("intervention_outcomes").is_none());
        } else {
            let expected =
                serde_json::to_value(&declared["conditions"][condition]["interventions"])
                    .expect("input protocol as JSON");
            assert_eq!(provenance["scheduled_interventions"], expected);
            assert_eq!(provenance["intervention_outcomes"], json!(outcomes));
        }
        let bytes = fs::read(
            serial
                .join(RUNS_DIR)
                .join(format!("run-{:06}.ndjson", row.ordinal)),
        )
        .expect("records");
        assert_eq!(row.records_sha256, Sha256Digest::of(&bytes).to_hex());
        let end: Value = serde_json::from_str(
            std::str::from_utf8(&bytes)
                .expect("UTF-8")
                .lines()
                .last()
                .expect("end record"),
        )
        .expect("end JSON");
        assert_eq!(end["record"], "end");
        assert_eq!(end["digest"], digest);
    }

    let parallel = root.join("parallel");
    complete(&experiment, &parallel, &options(2));
    assert_eq!(
        fs::read(parallel.join(REPORT_FILE)).expect("parallel report"),
        serial_report
    );
    let mut shards = Vec::new();
    for shard in ["1/2", "2/2"] {
        let dir = root.join(format!("shard-{}", shards.len()));
        let options = EnsembleOptions {
            shard: Some(flife_cli::ShardSpec::from_str(shard).expect("shard")),
            ..options(2)
        };
        assert!(matches!(
            run_ensemble(&experiment, &dir, &options, |_| {}).expect("shard"),
            EnsembleOutcome::Partial { .. }
        ));
        shards.push(dir);
    }
    let assembled = root.join("assembled");
    complete(
        &experiment,
        &assembled,
        &EnsembleOptions {
            imports: shards,
            report_only: true,
            ..options(1)
        },
    );
    assert_eq!(
        fs::read(assembled.join(REPORT_FILE)).expect("assembled report"),
        serial_report
    );

    // A genuine result and unchanged record hash cannot authenticate a
    // declaration altered inside its manifest under the same job identity.
    let forged = root.join("forged-protocol");
    fs::create_dir_all(forged.join(RUNS_DIR)).expect("forged shard directory");
    let mut forged_catalog = ExperimentCatalog::open(
        &forged.join(EXPERIMENT_CATALOG_FILE),
        &experiment.identity().to_hex(),
        experiment.design(),
    )
    .expect("same-design shard catalog");
    let mut changed = false;
    for mut row in catalog {
        let filename = format!("run-{:06}.ndjson", row.ordinal);
        fs::copy(
            serial.join(RUNS_DIR).join(&filename),
            forged.join(RUNS_DIR).join(&filename),
        )
        .expect("unchanged genuine records");
        if !changed && row.condition == "recovery" {
            let mut manifest: Value =
                serde_json::from_str(&row.manifest).expect("genuine manifest");
            manifest["provenance"]["scheduled_interventions"][0]["tick"] = json!(2);
            row.manifest = serde_json::to_string(&manifest).expect("altered declaration");
            changed = true;
        }
        forged_catalog.record(&row).expect("copied catalog row");
    }
    assert!(changed);
    drop(forged_catalog);
    let rejected = root.join("rejected-protocol-import");
    assert!(matches!(
        import_shards(&experiment, &rejected, &[forged]),
        Err(CoreError::StateConflict { .. })
    ));
    assert!(
        ExperimentCatalog::read(&rejected.join(EXPERIMENT_CATALOG_FILE))
            .expect("rejected destination")
            .runs()
            .expect("destination rows")
            .is_empty()
    );
    assert_eq!(
        fs::read_dir(rejected.join(RUNS_DIR))
            .expect("destination records")
            .count(),
        0
    );
}

#[test]
fn protocol_identity_preserves_empty_designs_and_distinguishes_payload_bits_and_order() {
    let (_root, base) = fixture("identity");
    let old_text = specification(&treatment(""), &[11], &[]);
    let old = resolve(&base, &old_text);
    let explicit_empty = resolve(
        &base,
        &specification(&treatment("interventions = []"), &[11], &[]),
    );
    assert_eq!(old.design(), explicit_empty.design());
    assert_eq!(old.identity(), explicit_empty.identity());
    let legacy: Value = serde_json::from_str(old.design()).expect("design");
    assert!(
        legacy["conditions"]
            .as_array()
            .expect("conditions")
            .iter()
            .all(|condition| condition.get("interventions").is_none())
    );

    let baseline = resolve(&base, &specification(&treatment(REGION), &[11], &[]));
    for protocol in [
        REGION.replace("tick = 1", "tick = 2"),
        REGION.replace("amount = 1.0", "amount = 2.0"),
        REGION.replace("center = [0.0", "center = [-0.0"),
    ] {
        let changed = resolve(&base, &specification(&treatment(&protocol), &[11], &[]));
        assert_eq!(
            baseline
                .configuration(1, 11)
                .expect("base configuration")
                .config_hash(),
            changed
                .configuration(1, 11)
                .expect("changed configuration")
                .config_hash()
        );
        assert_ne!(baseline.identity(), changed.identity());
        assert_ne!(
            baseline.job_id(1, "treated", DISCOVERY, 11),
            changed.job_id(1, "treated", DISCOVERY, 11)
        );
    }
    let second = REGION.replace("amount = 1.0", "amount = 2.0");
    let first_then_second = resolve(
        &base,
        &specification(&treatment(&format!("{REGION}{second}")), &[11], &[]),
    );
    let second_then_first = resolve(
        &base,
        &specification(&treatment(&format!("{second}{REGION}")), &[11], &[]),
    );
    assert_ne!(first_then_second.identity(), second_then_first.identity());
}

#[test]
fn pooling_and_catalog_reuse_refuse_a_different_protocol_under_the_same_condition_name() {
    let (root, base) = fixture("pooling");
    let mut directories = Vec::new();
    for (index, protocol) in [
        REGION.to_owned(),
        REGION.to_owned(),
        REGION.replace("tick = 1", "tick = 2"),
        REGION.replace("center = [0.0", "center = [-0.0"),
    ]
    .iter()
    .enumerate()
    {
        let seed = 100 + u64::try_from(index).expect("small seed index");
        let experiment = resolve(&base, &specification(&treatment(protocol), &[seed], &[]));
        let dir = root.join(format!("pool-{index}"));
        complete(&experiment, &dir, &options(1));
        directories.push(dir);
    }
    analyze(&[directories[0].as_path(), directories[1].as_path()])
        .expect("identical protocols on disjoint seeds can pool");
    for dir in &directories[2..] {
        assert!(
            matches!(
                analyze(&[directories[0].as_path(), dir.as_path()]),
                Err(CoreError::StateConflict { .. })
            ),
            "different schedules must not pool as one condition"
        );
    }
    let changed = resolve(
        &base,
        &specification(
            &treatment(&REGION.replace("tick = 1", "tick = 2")),
            &[100],
            &[],
        ),
    );
    let report_before = fs::read(directories[0].join(REPORT_FILE)).expect("original report");
    assert!(matches!(
        run_ensemble(&changed, &directories[0], &options(1), |_| {}),
        Err(CoreError::StateConflict { .. })
    ));
    assert_eq!(
        fs::read(directories[0].join(REPORT_FILE)).expect("retained report"),
        report_before
    );
    assert!(matches!(
        import_shards(&changed, &root.join("mismatched-import"), &directories[..1]),
        Err(CoreError::StateConflict { .. })
    ));
}

#[test]
fn invalid_protocols_are_rejected_before_any_run_directory_is_created() {
    let (root, base) = fixture("invalid");
    let direction = format!("[2.0, {}]", vec!["0.0"; 31].join(", "));
    let cases = [
        REGION.replace("tick = 1", "tick = 8"),
        REGION.replace("radius = 0.5", "radius = 8.1"),
        REGION.replace("amount = 1.0", "amount = -1.0"),
        REGION.replace("amount = 1.0", "amount = nan"),
        REGION.replace("amount = 1.0", "amount = 1.0\nunrecognized = true"),
        FIELD_REMOVAL.replace("fraction = 0.5", "fraction = -0.1"),
        FIELD_REMOVAL.replace("fraction = 0.5", "fraction = 1.1"),
        FIELD_REMOVAL.replace("fraction = 0.5", "fraction = nan"),
        FIELD_REMOVAL.replace("\"nutrient\"", "\"trail\""),
        FIELD_REMOVAL.replace("\"nutrient\"", "\"unknown\""),
        "[[conditions.interventions]]\nkind = \"inject-trail-region\"\ntick = 0\ncenter = [0.5, 0.5]\nradius = 1.0\namount = 1.0\ndirection = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]".into(),
        "[[conditions.interventions]]\nkind = \"inject-energy\"\ntick = 0\ncell = [16, 0]\namount = 1.0".into(),
        format!("[[conditions.interventions]]\nkind = \"inject-material\"\ntick = 0\ncell = [0, 0]\namount = 1.0\ndirection = {direction}"),
        format!("[[conditions.interventions]]\nkind = \"edit-source\"\ntick = 0\nsource = 2\npower = 0.0\ndirection = [{}]", vec!["0.0"; 32].join(", ")),
        "[[conditions.interventions]]\nkind = \"shift-source\"\ntick = 0\nsource = 2\ndisplacement = [1.0, 0.0]".into(),
        "[[conditions.interventions]]\nkind = \"shift-source\"\ntick = 0\nsource = 0\ndisplacement = [1.0, inf]".into(),
        "[[conditions.interventions]]\nkind = \"introduce-organisms\"\ntick = 0\ncell = [0, 0]\ncount = 0\nenergy = 1.0".into(),
        format!("{REGION}{REGION}\n[conditions.set]\n\"execution.command_queue_capacity\" = 1"),
    ];
    for (index, protocol) in cases.iter().enumerate() {
        let text = specification(&treatment(protocol), &[11], &[]);
        if let Ok(spec) = toml::from_str::<Spec>(&text) {
            assert!(
                Experiment::new(spec, &base).is_err(),
                "invalid protocol {index}"
            );
        }
        let path = save_spec(&root, &format!("invalid-{index}"), &text);
        assert!(
            Experiment::load(&path).is_err(),
            "load must preflight protocol {index}"
        );
        let out = root.join(format!("rejected-{index}"));
        let output = common::output(
            Command::new(env!("CARGO_BIN_EXE_flife"))
                .arg("experiment")
                .arg(&path)
                .arg("--out")
                .arg(&out)
                .args(["--controllers", "cpu", "--cpu-workers", "1"]),
        );
        assert!(
            !output.status.success(),
            "invalid protocol {index} must fail"
        );
        assert!(
            !out.exists(),
            "protocol {index} must fail before catalog creation"
        );
    }
}

#[test]
fn missing_donor_and_capacity_refusals_are_recorded_as_applied_zero_without_metrics() {
    let (root, base) = fixture("zero-outcomes");
    let protocol = r#"
[[conditions.interventions]]
kind = "introduce-clones"
tick = 0
donor = 999999
cell = [4, 5]
count = 2
energy = 2.5

[[conditions.interventions]]
kind = "introduce-organisms"
tick = 0
cell = [6, 7]
count = 4096
energy = 3.0
"#;
    let text = specification(&treatment(protocol), &[11], &[])
        .replace("metrics_every = 2", "metrics_every = 0");
    let experiment = resolve(&base, &text);
    let out = root.join("recorded");
    complete(&experiment, &out, &options(1));
    let rows = ExperimentCatalog::read(&out.join(EXPERIMENT_CATALOG_FILE))
        .expect("catalog")
        .runs()
        .expect("runs");
    assert_eq!(rows.len(), 2);
    let control: RunResult = serde_json::from_str(
        &rows
            .iter()
            .find(|row| row.condition == "control")
            .expect("control")
            .result,
    )
    .expect("control result");
    let row = rows
        .iter()
        .find(|row| row.condition == "treated")
        .expect("treatment");
    let result: RunResult = serde_json::from_str(&row.result).expect("treatment result");
    assert_eq!(result.status, "reached");
    assert_eq!(
        result.digest, control.digest,
        "refused introductions change no world state"
    );
    let manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
    let provenance = &manifest["provenance"];
    assert_eq!(provenance["interventions"], 2);
    let outcomes = provenance["intervention_outcomes"]
        .as_array()
        .expect("outcomes");
    assert_eq!(outcomes.len(), 2);
    for (index, outcome) in outcomes.iter().enumerate() {
        assert_eq!(outcome["id"], index + 1);
        assert_eq!(outcome["effective_tick"], 0);
        assert_eq!(outcome["status"]["state"], "applied");
        assert_eq!(outcome["status"]["published"], 1);
        assert_eq!(outcome["status"]["applied"], 0.0);
    }
    let records = fs::read_to_string(
        out.join(RUNS_DIR)
            .join(format!("run-{:06}.ndjson", row.ordinal)),
    )
    .expect("records");
    assert!(
        records
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).expect("record"))
            .all(|record| record["record"] != "metrics")
    );
}

#[test]
fn field_removal_protocols_match_direct_depletion_and_recovery_in_dual_carrier_worlds() {
    let (root, base) = fixture("trails");
    let mut raw = RunConfig::from_toml(&base).expect("configuration");
    raw.model = "field-ecology-v2".into();
    // Depletion must encounter nutrient energy independently of source locations.
    raw.field_initialization.energy_per_cell = 8.0;
    raw.v2 = Some(flife_core::V2Config {
        profile: "minimal".into(),
        enabled_features: vec!["dual-carrier-trails".into()],
        ..Default::default()
    });
    let base = validate(raw).expect("dual-carrier world").canonical_toml();
    let protocol = r#"
[[conditions.interventions]]
kind = "inject-trail-region"
tick = 1
center = [0.5, 0.5]
radius = 1.0
amount = 2.0
direction = [0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.8]

[[conditions.interventions]]
kind = "remove-field-region"
tick = 3
carrier = "trail"
center = [0.5, 0.5]
radius = 1.0
fraction = 1.0

[[conditions.interventions]]
kind = "remove-field-region"
tick = 4
carrier = "nutrient"
center = [0.5, 0.5]
radius = 1.0
fraction = 0.5

[[conditions.interventions]]
kind = "inject-trail-region"
tick = 6
center = [0.5, 0.5]
radius = 1.0
amount = 2.0
direction = [0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.8]
"#;
    let experiment = resolve(&base, &specification(&treatment(protocol), &[11], &[21]));
    let out = root.join("recorded");
    complete(&experiment, &out, &options(1));
    let rows = ExperimentCatalog::read(&out.join(EXPERIMENT_CATALOG_FILE))
        .expect("catalog")
        .runs()
        .expect("runs");
    assert_eq!(rows.len(), 4);
    for row in rows {
        let condition = experiment
            .conditions
            .iter()
            .position(|condition| condition.name == row.condition)
            .expect("condition");
        let config = experiment
            .configuration(condition, row.seed)
            .expect("configuration");
        let mut world = found(&config).expect("direct world");
        // Independent of ScheduledCommand and the experiment runner's adapter.
        let injection = Intervention::InjectTrailRegion {
            center: [0.5, 0.5],
            radius: 1.0,
            amount: 2.0,
            direction: [0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.8],
        };
        let actions = [
            (1, injection),
            (
                3,
                Intervention::RemoveFieldRegion {
                    carrier: FieldCarrier::Trail,
                    center: [0.5, 0.5],
                    radius: 1.0,
                    fraction: 1.0,
                },
            ),
            (
                4,
                Intervention::RemoveFieldRegion {
                    carrier: FieldCarrier::Nutrient,
                    center: [0.5, 0.5],
                    radius: 1.0,
                    fraction: 0.5,
                },
            ),
            (6, injection),
        ];
        let mut actual = Vec::new();
        for tick in 0..HORIZON {
            let commands: Vec<_> = actions
                .iter()
                .filter(|(at, _)| row.condition == "treated" && *at == tick)
                .map(|(_, command)| *command)
                .collect();
            let Stepped::Published(report) = world.step_with(&commands).expect("direct step")
            else {
                panic!("direct world paused");
            };
            if !commands.is_empty() {
                let applied = report.interventions[0].applied;
                assert!(applied > 0.0);
                if matches!(commands[0], Intervention::RemoveFieldRegion { .. }) {
                    assert_eq!(
                        report
                            .closure
                            .flow(flife_core::ledger::Flow::CommandRemoval),
                        applied
                    );
                } else {
                    assert!(applied <= 2.0);
                }
                actual.push((tick, applied));
            }
        }
        let result: RunResult = serde_json::from_str(&row.result).expect("result");
        assert_eq!(result.status, "reached");
        let digest = world.digest().to_hex();
        assert_eq!(result.digest.as_deref(), Some(digest.as_str()));
        let manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
        let provenance = &manifest["provenance"];
        if row.condition == "treated" {
            assert_eq!(actual.len(), 4);
            assert_eq!(
                provenance["scheduled_interventions"][0]["kind"],
                "inject-trail-region"
            );
            assert_eq!(
                provenance["scheduled_interventions"][0]["direction"]
                    .as_array()
                    .expect("channels")
                    .len(),
                8
            );
            assert_eq!(provenance["scheduled_interventions"][1]["carrier"], "trail");
            assert_eq!(provenance["scheduled_interventions"][1]["fraction"], 1.0);
            assert_eq!(
                provenance["scheduled_interventions"][2]["carrier"],
                "nutrient"
            );
            assert_eq!(provenance["scheduled_interventions"][2]["fraction"], 0.5);
            let outcomes = provenance["intervention_outcomes"]
                .as_array()
                .expect("outcomes");
            assert_eq!(outcomes.len(), actual.len());
            for (outcome, (tick, applied)) in outcomes.iter().zip(actual) {
                assert_eq!(outcome["status"]["tick"], tick);
                assert_eq!(outcome["status"]["applied"], applied);
            }
        } else {
            assert_eq!(provenance["interventions"], 0);
        }
    }
}
