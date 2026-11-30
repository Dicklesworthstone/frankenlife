//! Clone interventions cross the binary, checkpoints, retries and private branches.
#![allow(clippy::expect_used, reason = "integration test assertions")]

#[allow(dead_code)]
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use flife_cli::found;
use flife_core::ids::OrganismId;
use flife_core::{RunConfig, ValidatedConfig, validate};
use flife_engine::{Intervention, Stepped};
use serde_json::{Value, json};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");
const HORIZON: u64 = 12;

fn fixture(mode: &str) -> (PathBuf, PathBuf, ValidatedConfig, u64) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "flife-clone-{}-{stamp}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&root).expect("fixture directory");
    let mut cfg = RunConfig::from_toml(PRESET).expect("preset");
    cfg.world.width = 16.0;
    cfg.world.height = 16.0;
    cfg.world.grid_width = 16;
    cfg.world.grid_height = 16;
    cfg.population.initial_count = 8;
    cfg.population.maximum_count = 64;
    cfg.population.initial_energy = 10.0;
    cfg.sources.count = 2;
    cfg.sources.power_per_source = 12.0;
    cfg.sources.sigma_world_units = 1.5;
    cfg.reproduction.maximum_attempt_rate_per_second = 0.0;
    cfg.emission.maximum_fractional_rate_per_second = 0.0;
    cfg.costs.basal_energy_per_second = 0.0;
    cfg.execution.cpu_workers = 1;
    cfg.execution.command_durability = mode.into();
    let config = validate(cfg).expect("small valid world");
    let world = found(&config).expect("donor world");
    let donor = world.population().ids().next().expect("founder").get();
    let path = root.join("config.toml");
    fs::write(&path, config.canonical_toml()).expect("configuration");
    (root, path, config, donor)
}

fn text(path: &Path) -> &str {
    path.to_str().expect("UTF-8 fixture path")
}

fn cli(args: &[&str]) -> Vec<Value> {
    let output = common::output(Command::new(env!("CARGO_BIN_EXE_flife")).args(args));
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .expect("UTF-8 records")
        .lines()
        .map(|line| serde_json::from_str(line).expect("JSON record"))
        .collect()
}

fn one<'a>(rows: &'a [Value], kind: &str) -> &'a Value {
    let mut matching = rows.iter().filter(|row| row["record"] == kind);
    let row = matching.next().expect("requested record");
    assert!(matching.next().is_none(), "one {kind} record");
    row
}

fn saved(args: &[&str], extra: &[&str]) -> Vec<Value> {
    let mut args = args.to_vec();
    args.extend_from_slice(extra);
    args.extend([
        "--checkpoint-every",
        "0",
        "--checkpoint-durability",
        "process-crash",
        "--controllers",
        "cpu",
    ]);
    cli(&args)
}

fn run(config: &Path, dir: &Path, extra: &[&str]) -> Vec<Value> {
    saved(
        &["run", text(config), "--ticks", "3", "--run-dir", text(dir)],
        extra,
    )
}

fn resume(dir: &Path, extra: &[&str]) -> Vec<Value> {
    saved(&["resume", text(dir), "--until", "12"], extra)
}

fn clone_action(donor: u64, cell: [u32; 2], count: u32, energy: f64) -> Intervention {
    Intervention::IntroduceClones {
        donor: OrganismId::new(donor),
        cell,
        count,
        energy,
    }
}

/// The engine receives the declared intervention directly, without CLI parsing,
/// scheduling, journals or checkpoints. Those paths must reach this same world.
fn reference(config: &ValidatedConfig, scheduled: Option<(u64, Intervention)>) -> String {
    let mut world = found(config).expect("reference world");
    while world.tick().get() < HORIZON {
        let step = match scheduled {
            Some((tick, action)) if world.tick().get() == tick => world.step_with(&[action]),
            _ => world.step(),
        };
        assert!(matches!(step.expect("step"), Stepped::Published(_)));
    }
    world.digest().to_hex()
}

#[test]
fn future_clones_survive_checkpoints_and_report_their_exact_payload_and_outcome() {
    for mode in ["write-ahead-before-apply", "volatile-in-memory"] {
        let (root, config_path, config, donor) = fixture(mode);
        let dir = root.join("saved");
        let payload = format!("6:{donor}:4,5:2:2.5");
        let started = run(&config_path, &dir, &["--clone", &payload]);
        assert_eq!(one(&started, "end")["tick"], 3);
        let listing = cli(&["commands", text(&dir)]);
        let command = &listing[0]["commands"][0];
        assert_eq!(command["id"], 1);
        assert_eq!(command["effective_tick"], 6);
        assert_eq!(command["status"]["state"], "pending");
        assert_eq!(
            command["intervention"],
            json!({
                "kind": "introduce-clones", "donor": donor, "cell": [4, 5],
                "count": 2, "energy": 2.5,
            })
        );
        let continued = resume(&dir, &[]);
        assert_eq!(one(&continued, "end")["tick"], HORIZON);
        assert_eq!(
            one(&continued, "end")["digest"],
            reference(&config, Some((6, clone_action(donor, [4, 5], 2, 2.5))))
        );
        let listing = cli(&["commands", text(&dir)]);
        let applied = &listing[0]["commands"][0]["status"];
        assert_eq!(applied["state"], "applied");
        assert_eq!(applied["tick"], 6);
        assert_eq!(applied["published"], 7);
        assert_eq!(applied["applied"], 5.0);
        assert_eq!(listing[0]["admitted"], 1);
        assert_eq!(listing[0]["outcomes"], 1);
    }
}

#[test]
fn zero_step_clone_retries_and_cancellation_never_create_extra_organisms() {
    for mode in ["write-ahead-before-apply", "volatile-in-memory"] {
        let (root, config_path, config, donor) = fixture(mode);
        let dir = root.join("saved");
        let started = run(&config_path, &dir, &[]);
        let payload = format!("6:{donor}:4,5:2:2.5");
        let batch = [
            "step",
            text(&dir),
            "--ticks",
            "0",
            "--command-id-start",
            "40",
            "--clone",
            &payload,
        ];
        let accepted = saved(&batch, &[]);
        assert_eq!(one(&accepted, "command-accepted")["retry"], false);
        assert_eq!(one(&accepted, "checkpoint")["tick"], 3);
        assert_eq!(
            one(&accepted, "end")["digest"],
            one(&started, "end")["digest"]
        );
        let retry = saved(&batch, &[]);
        assert_eq!(one(&retry, "command-accepted")["retry"], true);
        let cancelled = saved(
            &["step", text(&dir), "--ticks", "0", "--cancel-command", "40"],
            &[],
        );
        assert_eq!(one(&cancelled, "command-cancelled")["boundary"], 3);
        let retry = saved(&batch, &[]);
        let receipt = one(&retry, "command-accepted");
        assert_eq!(receipt["retry"], true);
        assert_eq!(receipt["status"]["state"], "cancelled");
        // A different clone admitted on resume must apply once; the cancelled
        // two-organism command must remain absent from the resulting world.
        let replacement = format!("5:{donor}:8,9:1:3");
        let resumed = resume(&dir, &["--command-id-start", "41", "--clone", &replacement]);
        assert_eq!(one(&resumed, "command-accepted")["id"], 41);
        assert_eq!(
            one(&resumed, "end")["digest"],
            reference(&config, Some((5, clone_action(donor, [8, 9], 1, 3.0))))
        );
        let listing = cli(&["commands", text(&dir)]);
        assert_eq!(listing[0]["admitted"], 2);
        assert_eq!(listing[0]["outcomes"], 2);
        assert_eq!(listing[0]["commands"][0]["status"]["state"], "cancelled");
        assert_eq!(listing[0]["commands"][1]["status"]["published"], 6);
    }
}

#[test]
fn a_branch_clone_changes_only_its_own_world_and_history() {
    let (root, config_path, config, donor) = fixture("write-ahead-before-apply");
    let parent = root.join("parent");
    let child = root.join("child");
    run(&config_path, &parent, &[]);
    let payload = format!("6:{donor}:4,5:2:2.5");
    let branched = cli(&[
        "branch",
        text(&parent),
        text(&child),
        "--at",
        "3",
        "--clone",
        &payload,
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(one(&branched, "branch")["commands"], json!([1]));
    assert_eq!(
        one(&resume(&parent, &[]), "end")["digest"],
        reference(&config, None)
    );
    assert_eq!(
        one(&resume(&child, &[]), "end")["digest"],
        reference(&config, Some((6, clone_action(donor, [4, 5], 2, 2.5))))
    );
    let original = cli(&["commands", text(&parent)]);
    let private = cli(&["commands", text(&child)]);
    assert_eq!(original[0]["commands"], json!([]));
    assert_eq!(
        private[0]["commands"][0]["session"],
        one(&branched, "branch")["session"]
    );
    assert_eq!(private[0]["commands"][0]["status"]["applied"], 5.0);
}
