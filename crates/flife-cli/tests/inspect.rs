//! `flife inspect` (plan §14.6; FL-048's raw state): a run directory's
//! committed world at an exact tick, organism by organism and cell by
//! cell, and on demand an organism's whole controller (plan §14.2). The
//! oracle is a world founded and stepped directly in this process, never
//! the checkpoint the command restores.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers: a failure in one is a test failure"
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use flife_core::ValidatedConfig;
use flife_core::ids::OrganismId;
use flife_engine::{Stepped, World};
use serde_json::Value;

const PLAN: &str = include_str!("../../../COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md");

/// The 32 × 32 ecology of 48 founders the resume tests use, volatile.
fn ecology_text() -> String {
    let appendix = PLAN.find("## Appendix A").map_or("", |at| &PLAN[at..]);
    let start = appendix
        .find("```toml\n")
        .map_or(0, |at| at + "```toml\n".len());
    let length = appendix[start..].find("```").unwrap_or(0);
    let mut lines: Vec<String> = appendix[start..start + length]
        .lines()
        .map(str::to_owned)
        .collect();
    for (section, key, value) in [
        ("world", "width", "32.0"),
        ("world", "height", "32.0"),
        ("world", "grid_width", "32"),
        ("world", "grid_height", "32"),
        ("population", "initial_count", "48"),
        ("population", "maximum_count", "1024"),
        ("population", "initial_energy", "3.0"),
        ("sources", "count", "4"),
        ("sources", "power_per_source", "120.0"),
        ("sources", "sigma_world_units", "3.0"),
        ("sources", "path_direction_interval_seconds", "2.0"),
        ("chemistry", "uptake_capacity_per_second", "8.0"),
        ("costs", "basal_energy_per_second", "0.6"),
        (
            "reproduction",
            "minimum_parent_energy_before_attempt",
            "2.2",
        ),
        ("reproduction", "maximum_attempt_rate_per_second", "4.0"),
        ("reproduction", "cooldown_seconds", "0.25"),
        ("execution", "command_durability", "\"volatile-in-memory\""),
    ] {
        let header = format!("[{section}]");
        let first = lines
            .iter()
            .position(|line| line.trim() == header)
            .expect("a section");
        let line = lines[first + 1..]
            .iter()
            .take_while(|line| !line.starts_with('['))
            .position(|line| line.split('=').next().map(str::trim) == Some(key))
            .map(|offset| first + 1 + offset)
            .expect("a key");
        lines[line] = format!("{key} = {value}");
    }
    lines.join("\n")
}

fn scratch() -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("flife-inspect");
    fs::create_dir_all(&path).expect("creates the scratch directory");
    path
}

/// A path that does not exist yet.
fn fresh(name: &str) -> PathBuf {
    let path = scratch().join(name);
    if path.exists() {
        fs::remove_dir_all(&path).expect("clears the last run's directory");
    }
    path
}

/// The configuration, written through a uniquely named temporary file
/// renamed into place.
fn config_file() -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = scratch().join("ecology.toml");
    let temporary = path.with_extension(format!(
        "{}.{}.partial",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&temporary, ecology_text()).expect("writes the configuration");
    fs::rename(&temporary, &path).expect("renames it into place");
    path
}

fn text(path: &Path) -> &str {
    path.to_str().expect("UTF-8")
}

fn flife(args: &[&str]) -> (Option<i32>, Vec<Value>, Vec<Value>) {
    let output = Command::new(env!("CARGO_BIN_EXE_flife"))
        .args(args)
        .output()
        .expect("flife runs");
    let lines = |bytes: &[u8]| -> Vec<Value> {
        String::from_utf8_lossy(bytes)
            .lines()
            .map(|line| {
                serde_json::from_str(line).unwrap_or_else(|error| {
                    panic!(
                        "each line must be one JSON record: {error}; status: {}; stdout: {}; stderr: {}",
                        output.status,
                        String::from_utf8_lossy(&output.stdout),
                        String::from_utf8_lossy(&output.stderr)
                    )
                })
            })
            .collect()
    };
    (
        output.status.code(),
        lines(&output.stdout),
        lines(&output.stderr),
    )
}

/// The world of [`ecology_text`] stepped directly to `tick`.
fn direct(tick: u64) -> World {
    let config = ValidatedConfig::from_toml(&ecology_text()).expect("a valid configuration");
    let mut world = flife_cli::found(&config).expect("the world founds");
    while world.tick().get() < tick {
        match world.step().expect("the tick advances") {
            Stepped::Published(_) => {}
            Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
        }
    }
    world
}

/// The full birth history, independent of the engine's pruned ancestry
/// index and its checkpoint codec. The bool distinguishes births after
/// tracing began from the live population tracing started with.
type BirthHistory = BTreeMap<OrganismId, (Option<OrganismId>, bool)>;

fn begin_trace(world: &mut World) -> BirthHistory {
    world.trace_ancestry().expect("tracing starts");
    let population = world.population();
    population
        .iter()
        .map(|organism| {
            (
                organism.id,
                (
                    organism
                        .parent
                        .filter(|&parent| population.contains(parent)),
                    false,
                ),
            )
        })
        .collect()
}

fn advance_trace(world: &mut World, history: &mut BirthHistory, tick: u64) {
    while world.tick().get() < tick {
        let Stepped::Published(report) = world.step().expect("the world steps") else {
            panic!("the small world must not pause");
        };
        for birth in &report.births {
            assert!(
                history
                    .insert(birth.child, (Some(birth.parent), true))
                    .is_none()
            );
        }
        for introduction in &report.introductions {
            assert!(
                history
                    .insert(introduction.organism, (None, true))
                    .is_none()
            );
        }
    }
}

/// Query all live identities in reverse order and verify both the stored
/// ancestor path against a separately stepped world and every count by
/// walking unpruned parent chains. Nothing reconstructs expected values
/// from the checkpoint being inspected.
fn assert_ancestry(run_dir: &Path, at: Option<u64>, world: &World, history: &BirthHistory) {
    let mut ids: Vec<_> = world.population().ids().collect();
    ids.reverse();
    assert!(!ids.is_empty());
    assert!(ids.len() <= 256, "the test's complete query fits the limit");
    let mut args = vec!["inspect".to_owned(), text(run_dir).to_owned()];
    if let Some(tick) = at {
        args.extend(["--at".to_owned(), tick.to_string()]);
    }
    for id in &ids {
        args.extend(["--ancestry".to_owned(), id.get().to_string()]);
    }
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (status, records, err) = flife(&args);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(records[0]["tick"], world.tick().get());
    assert_eq!(records[0]["digest"], world.digest().to_hex());
    let since = world.ancestry_held().expect("traces ancestry").since.get();
    assert_eq!(records[0]["ancestry_since"], since);
    let ancestry: Vec<_> = records
        .iter()
        .filter(|record| record["record"] == "ancestry")
        .collect();
    assert_eq!(ancestry.len(), ids.len());
    for (record, id) in ancestry.iter().zip(ids) {
        let expected = world.descendants(id).expect("a traced live identity");
        assert_eq!(record["id"], id.get());
        assert_eq!(record["tick"], world.tick().get());
        assert_eq!(record["since"], since);
        let mut children_born = 0_u64;
        let mut children_living = 0_u64;
        let mut born = 0_u64;
        let mut living = 0_u64;
        for (&child, &(parent, counted)) in history {
            let alive = world.population().contains(child);
            if parent == Some(id) {
                children_born += u64::from(counted);
                children_living += u64::from(alive);
            }
            let mut ancestor = parent;
            while let Some(next) = ancestor {
                if next == id {
                    born += u64::from(counted);
                    living += u64::from(alive);
                    break;
                }
                ancestor = history[&next].0;
            }
        }
        assert_eq!(record["children_born"], children_born);
        assert_eq!(record["children_living"], children_living);
        assert_eq!(record["born"], born);
        assert_eq!(record["living"], living);
        assert_eq!(record["beyond"], expected.beyond);
        let path = record["path"].as_array().expect("an ancestor path");
        assert_eq!(path.len(), expected.path.len());
        for (record, ancestor) in path.iter().zip(&expected.path) {
            assert_eq!(record["organism"], ancestor.organism.get());
            assert_eq!(record["generation"], ancestor.generation.get());
            assert_eq!(record["birth_tick"], ancestor.birth_tick.get());
            assert_eq!(record["alive"], ancestor.alive);
            assert_eq!(record["born"], ancestor.born);
            assert_eq!(record["living"], ancestor.living);
        }
    }
}

#[test]
fn ancestry_survives_resume_branch_and_historical_inspection() {
    let config = config_file();
    let run_dir = fresh("ancestry-continuation");
    let (status, records, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "64",
        "--every",
        "0",
        "--controllers",
        "cpu",
        "--trace-ancestry",
        "--run-dir",
        text(&run_dir),
        "--checkpoint-every",
        "16",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let end = records
        .iter()
        .find(|record| record["record"] == "end")
        .expect("end");
    assert!(end["tally"]["births"].as_u64().expect("birth count") > 0);

    let mut world = direct(0);
    let mut history = begin_trace(&mut world);
    advance_trace(&mut world, &mut history, 63);
    // This tick is reconstructed from the retained tick-48 checkpoint.
    assert_ancestry(&run_dir, Some(63), &world, &history);
    advance_trace(&mut world, &mut history, 64);
    assert_ancestry(&run_dir, None, &world, &history);

    // Omitting the flag on resume must retain the earlier observation history.
    let (status, _, err) = flife(&[
        "resume",
        text(&run_dir),
        "--until",
        "96",
        "--every",
        "0",
        "--controllers",
        "cpu",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    advance_trace(&mut world, &mut history, 96);
    assert_ancestry(&run_dir, None, &world, &history);

    // Supplying the flag again is idempotent; it cannot reset since or counts.
    let (status, _, err) = flife(&[
        "step",
        text(&run_dir),
        "--ticks",
        "24",
        "--every",
        "0",
        "--controllers",
        "cpu",
        "--trace-ancestry",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    advance_trace(&mut world, &mut history, 120);
    assert_ancestry(&run_dir, None, &world, &history);

    let child = fresh("ancestry-branch");
    let (status, _, err) = flife(&[
        "branch",
        text(&run_dir),
        text(&child),
        "--at",
        "120",
        "--name",
        "ancestry-control",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_ancestry(&child, None, &world, &history);
    let (status, _, err) = flife(&[
        "step",
        text(&child),
        "--ticks",
        "8",
        "--every",
        "0",
        "--controllers",
        "cpu",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    // Branch continuation and inspection cannot mutate its parent's history.
    assert_ancestry(&run_dir, None, &world, &history);
    advance_trace(&mut world, &mut history, 128);
    assert_ancestry(&child, None, &world, &history);
    assert_eq!(
        world.digest(),
        direct(128).digest(),
        "observation is state-neutral"
    );
}

#[test]
fn ancestry_opt_in_is_saved_without_advancing_and_unavailable_history_is_explicit() {
    let config = config_file();
    let run_dir = fresh("ancestry-late-start");
    let (status, _, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "64",
        "--every",
        "0",
        "--controllers",
        "cpu",
        "--run-dir",
        text(&run_dir),
        "--checkpoint-every",
        "16",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let mut world = direct(64);
    let id = world
        .population()
        .ids()
        .next()
        .expect("live organisms")
        .get()
        .to_string();
    let manifest = fs::read(run_dir.join("manifest.json")).expect("manifest");
    let (status, out, err) = flife(&["inspect", text(&run_dir), "--ancestry", &id]);
    assert_eq!(status, Some(2));
    assert!(out.is_empty(), "refusals never print partial inspection");
    assert_eq!(err[0]["kind"], "missing-capability");
    assert_eq!(
        fs::read(run_dir.join("manifest.json")).expect("manifest"),
        manifest
    );

    let (status, records, err) = flife(&[
        "step",
        text(&run_dir),
        "--ticks",
        "0",
        "--trace-ancestry",
        "--controllers",
        "cpu",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert!(
        records
            .iter()
            .any(|record| record["record"] == "checkpoint")
    );
    let mut history = begin_trace(&mut world);
    assert_ancestry(&run_dir, None, &world, &history);
    assert_eq!(world.ancestry_held().expect("traces").since.get(), 64);

    let (status, _, err) = flife(&[
        "resume",
        text(&run_dir),
        "--until",
        "96",
        "--every",
        "0",
        "--controllers",
        "cpu",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    advance_trace(&mut world, &mut history, 96);
    assert_ancestry(&run_dir, None, &world, &history);
    let (status, out, err) = flife(&[
        "inspect",
        text(&run_dir),
        "--ancestry",
        &(1_u64 << 40).to_string(),
    ]);
    assert_eq!(status, Some(2));
    assert!(out.is_empty());
    assert_eq!(err[0]["kind"], "state-conflict");

    // Founding reconstruction can recover scientific state but cannot invent
    // an observation history that no retained checkpoint recorded.
    let (status, out, err) = flife(&["inspect", text(&run_dir), "--at", "1", "--ancestry", "0"]);
    assert_eq!(status, Some(2));
    assert!(out.is_empty());
    assert_eq!(err[0]["kind"], "missing-capability");
}

#[test]
fn ancestry_query_limit_is_checked_before_opening_a_run_directory() {
    let absent = fresh("ancestry-too-many-queries");
    let mut args = vec!["inspect".to_owned(), text(&absent).to_owned()];
    for id in 0..257 {
        args.extend(["--ancestry".to_owned(), id.to_string()]);
    }
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (status, out, err) = flife(&args);
    assert_eq!(status, Some(2));
    assert!(out.is_empty());
    assert_eq!(err[0]["kind"], "state-conflict", "{err:?}");
    assert!(!absent.exists());
}

/// A run to tick 30 checkpointed every 7 ticks keeps 14, 21, 28 and 30 (the
/// configuration retains four). Inspecting it reports the newest, or the
/// one asked for, exactly as a world stepped directly to that tick holds
/// it: every organism's identities, ancestry, position, velocity, energy,
/// topology, parameter count and affinity bit for bit, in identity order,
/// and with `--field` every cell's energy. A tick between checkpoints is
/// replayed, and a retired checkpoint can be reconstructed from founding.
/// The source checkpoint's provenance stays distinct from the inspected tick.
#[test]
fn inspection_reports_the_committed_world_as_a_direct_world_holds_it() {
    let config = config_file();
    let run_dir = fresh("run");
    let (status, out, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "30",
        "--every",
        "0",
        "--run-dir",
        text(&run_dir),
        "--checkpoint-every",
        "7",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let end = out
        .iter()
        .find(|record| record["record"] == "end")
        .expect("an end record");

    let (status, newest, err) = flife(&["inspect", text(&run_dir)]);
    assert_eq!(status, Some(0), "{err:?}");
    let header = &newest[0];
    assert_eq!(header["record"], "inspect");
    assert_eq!(header["schema"], flife_cli::INSPECT_SCHEMA);
    assert_eq!(header["tick"], 30);
    assert_eq!(header["checkpoint"]["tick"], 30);
    assert_eq!(header["digest"], end["digest"], "the run's last world");

    let (status, summary, err) = flife(&["inspect", text(&run_dir), "--summary"]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(summary, newest[..1]);

    for (tick, checkpoint_tick) in [
        (28_u64, Some(28)),
        (21, Some(21)),
        (29, Some(28)),
        (7, None),
        (0, None),
        (31, Some(30)),
    ] {
        let (status, records, err) = flife(&[
            "inspect",
            text(&run_dir),
            "--at",
            &tick.to_string(),
            "--field",
        ]);
        assert_eq!(status, Some(0), "{err:?}");
        let world = direct(tick);
        let header = &records[0];
        assert_eq!(header["tick"], tick);
        match checkpoint_tick {
            Some(source_tick) => {
                assert_eq!(header["checkpoint"]["tick"], source_tick);
                assert_eq!(
                    header["checkpoint"]["sha256"].as_str().expect("hash").len(),
                    64
                );
            }
            None => assert!(
                header["checkpoint"].is_null(),
                "founding has no stored checkpoint"
            ),
        }
        assert_eq!(header["digest"], world.digest().to_hex());
        assert_eq!(header["model"], world.config().config().model);
        let grid = world.field().grid();
        assert_eq!(header["world"]["width"], grid.world_width());
        assert_eq!(header["world"]["cells"][0], grid.cells_x());
        let organisms: Vec<&Value> = records
            .iter()
            .filter(|record| record["record"] == "organism")
            .collect();
        let population = world.population();
        assert_eq!(header["live"], organisms.len());
        assert_eq!(organisms.len(), population.iter().count());
        let mut energy = 0.0;
        for (record, organism) in organisms.iter().zip(population.iter()) {
            let genome = population.genome(organism.id).expect("a genome");
            let float = |value: &Value| value.as_f64().expect("a number").to_bits();
            assert_eq!(record["id"], organism.id.get());
            assert_eq!(record["genome"], organism.genome.get());
            assert_eq!(record["lineage"], organism.lineage.get());
            assert_eq!(record["generation"], organism.generation.get());
            assert_eq!(
                record["parent"].as_u64(),
                organism.parent.map(|parent| parent.get())
            );
            assert_eq!(record["birth_tick"], organism.birth_tick.get());
            for axis in 0..2 {
                assert_eq!(
                    float(&record["position"][axis]),
                    organism.position[axis].to_bits()
                );
                assert_eq!(
                    float(&record["velocity"][axis]),
                    organism.velocity[axis].to_bits()
                );
            }
            assert_eq!(float(&record["energy"]), organism.energy.to_bits());
            assert_eq!(record["topology"], genome.topology().index());
            assert_eq!(record["parameters"], genome.parameters().len());
            let affinity: Vec<u64> = record["affinity"]
                .as_array()
                .expect("a list")
                .iter()
                .map(float)
                .collect();
            let expected: Vec<u64> = genome
                .traits()
                .affinity()
                .iter()
                .map(|value| value.to_bits())
                .collect();
            assert_eq!(affinity, expected);
            let bits = |list: &Value| -> Vec<u64> {
                list.as_array().expect("a list").iter().map(float).collect()
            };
            let traits = genome.traits();
            assert_eq!(
                bits(&record["motion_response"]),
                traits
                    .motion_response()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                float(&record["sensing_scale"]),
                traits.sensing_scale().to_bits()
            );
            match (organism.held.outputs(), organism.held.evaluated_at()) {
                (Some(outputs), Some(tick)) => {
                    assert_eq!(record["held"]["evaluated_at"], tick.get());
                    let stored: Vec<u64> = outputs
                        .iter()
                        .map(|&value| f64::from(value).to_bits())
                        .collect();
                    assert_eq!(bits(&record["held"]["outputs"]), stored);
                }
                _ => assert!(record["held"].is_null(), "{}", record["held"]),
            }
            assert!(record.get("cadherin_tag").is_none());
            assert!(record.get("cohesiveness").is_none());
            energy += organism.energy;
        }
        assert_eq!(
            header["organism_energy"].as_f64().expect("a number"),
            energy
        );
        let field = records.last().expect("records");
        assert_eq!(field["record"], "field");
        if tick == 29 {
            // Select out of order and repeat an ID after checkpoint replay.
            // All global data must still match the unrestricted inspection.
            let first = organisms.first().expect("first organism");
            let last = organisms.last().expect("last organism");
            let a = first["id"].as_u64().expect("id").to_string();
            let b = last["id"].as_u64().expect("id").to_string();
            assert_ne!(a, b);
            let (status, selected, err) = flife(&[
                "inspect",
                text(&run_dir),
                "--at",
                "29",
                "--field",
                "--organism",
                &b,
                "--organism",
                &a,
                "--organism",
                &b,
            ]);
            assert_eq!(status, Some(0), "{err:?}");
            assert_eq!(
                selected.iter().collect::<Vec<_>>(),
                [header, *first, *last, field]
            );
            let (status, out, err) = flife(&[
                "inspect",
                text(&run_dir),
                "--at",
                "29",
                "--organism",
                &a,
                "--organism",
                "18446744073709551615",
            ]);
            assert_eq!(status, Some(2));
            assert!(out.is_empty());
            assert_eq!(err[0]["kind"], "state-conflict");
        }
        let cells: Vec<u32> = field["energy"]
            .as_array()
            .expect("a list")
            .iter()
            .map(|value| {
                // Each cell is an f32 widened exactly, so it narrows back.
                #[expect(clippy::cast_possible_truncation, reason = "exact by construction")]
                let cell = value.as_f64().expect("a number") as f32;
                cell.to_bits()
            })
            .collect();
        let expected: Vec<u32> = world
            .field()
            .energy()
            .iter()
            .map(|cell| cell.to_bits())
            .collect();
        assert_eq!(cells, expected, "every cell, row-major");
        assert_eq!(
            header["field_energy"].as_f64().expect("a number").to_bits(),
            world.field().energy_total().to_bits()
        );
    }
}

/// Carrier holdings survive saved checkpoints and historical replay, with
/// absence distinct from an enabled empty trail and from an injected trail.
#[test]
fn carrier_inspection_preserves_raw_holdings_through_checkpoint_replay() {
    for dual in [false, true] {
        let label = if dual { "dual" } else { "single" };
        let mut raw = flife_core::RunConfig::from_toml(&ecology_text()).expect("ecology");
        raw.world.width = 16.0;
        raw.world.height = 16.0;
        raw.world.grid_width = 16;
        raw.world.grid_height = 16;
        raw.population.initial_count = 8;
        raw.population.maximum_count = 16;
        raw.population.initial_energy = 10.0;
        raw.field_initialization.energy_per_cell = 0.5;
        raw.sources.count = 0;
        raw.sources.sigma_world_units = 1.5;
        raw.reproduction.maximum_attempt_rate_per_second = 0.0;
        raw.emission.maximum_fractional_rate_per_second = 0.0;
        raw.execution.cpu_workers = 1;
        if dual {
            raw.model = "field-ecology-v2".into();
            raw.v2 = Some(flife_core::V2Config {
                profile: "minimal".into(),
                enabled_features: vec!["dual-carrier-trails".into()],
                ..Default::default()
            });
        }
        let config = flife_core::validate(raw).expect("small carrier world");
        let path = scratch().join(format!("carrier-inspect-{label}.toml"));
        fs::write(&path, config.canonical_toml()).expect("configuration");
        let run_dir = fresh(&format!("carrier-inspect-{label}"));
        let mut args = vec![
            "run",
            text(&path),
            "--ticks",
            "4",
            "--every",
            "0",
            "--controllers",
            "cpu",
            "--run-dir",
            text(&run_dir),
            "--checkpoint-every",
            "2",
            "--checkpoint-durability",
            "process-crash",
        ];
        if dual {
            args.extend(["--inject-trail-region", "1:0.5,0.5:1:2:0=0"]);
        }
        let (status, records, err) = flife(&args);
        assert_eq!(status, Some(0), "{label}: {err:?}");
        assert!(
            records
                .iter()
                .any(|record| { record["record"] == "checkpoint" && record["tick"] == 2 })
        );

        let mut world = flife_cli::found(&config).expect("independent world");
        for tick in [0_u64, 2, 3] {
            while world.tick().get() < tick {
                let injection = [flife_engine::Intervention::InjectTrailRegion {
                    center: [0.5, 0.5],
                    radius: 1.0,
                    amount: 2.0,
                    direction: [0.0; 8],
                }];
                let commands = if dual && world.tick().get() == 1 {
                    injection.as_slice()
                } else {
                    &[]
                };
                assert!(matches!(
                    world.step_with(commands).expect("independent tick"),
                    Stepped::Published(_)
                ));
            }
            let at = tick.to_string();
            let (status, inspected, err) = flife(&["inspect", text(&run_dir), "--at", &at]);
            assert_eq!(status, Some(0), "{label} at {tick}: {err:?}");
            let header = &inspected[0];
            assert_eq!(header["tick"], tick);
            assert_eq!(header["digest"], world.digest().to_hex());
            if tick >= 2 {
                assert_eq!(header["checkpoint"]["tick"], 2);
            }
            // Sum the raw planes independently of the reporting API.
            let nutrient: f64 = world.field().energy().iter().map(|&v| f64::from(v)).sum();
            let trail = world
                .field()
                .trail_energy()
                .map(|plane| plane.iter().map(|&v| f64::from(v)).sum::<f64>());
            let carriers = &header["field_carriers"];
            assert_eq!(
                carriers["nutrient"].as_f64().expect("nutrient").to_bits(),
                nutrient.to_bits()
            );
            let reported_trail = carriers.get("trail").expect("explicit trail availability");
            match trail {
                Some(value) => {
                    assert_eq!(
                        reported_trail.as_f64().expect("trail").to_bits(),
                        value.to_bits()
                    );
                    if tick == 0 {
                        assert_eq!(value, 0.0);
                    } else {
                        assert!(value > 0.0, "the real injection remains observable");
                    }
                }
                None => assert!(reported_trail.is_null()),
            }
            let total = trail.map_or(nutrient, |value| nutrient + value);
            assert_eq!(
                header["field_energy"].as_f64().expect("total").to_bits(),
                total.to_bits()
            );
            let (status, summary, err) =
                flife(&["inspect", text(&run_dir), "--at", &at, "--summary"]);
            assert_eq!(status, Some(0), "{err:?}");
            assert_eq!(
                summary,
                inspected[..1],
                "summary preserves the complete header"
            );
            assert!(summary[0].get("region").is_none());
            // The brush touches cells across both periodic seams. The saved
            // world must expose its local response even in summary mode.
            let (status, local, err) = flife(&[
                "inspect",
                text(&run_dir),
                "--at",
                &at,
                "--summary",
                "--region",
                "0.5,0.5,1",
            ]);
            assert_eq!(status, Some(0), "{label} at {tick}: {err:?}");
            assert_eq!(local.len(), 1);
            assert_eq!(local[0]["digest"], header["digest"]);
            let disk = &local[0]["region"];
            let expected = world.measure_region([0.5, 0.5], 1.0).expect("disk");
            assert_eq!(disk["center"], serde_json::json!([0.5, 0.5]));
            assert_eq!(disk["radius"], 1.0);
            assert_eq!(disk["cells"], 5);
            assert_eq!(disk["organisms"], expected.organisms);
            assert_eq!(disk["lineages"], expected.lineages);
            assert_eq!(disk["organism_energy"], expected.organism_energy);
            assert_eq!(disk["field_energy"], expected.field_energy);
            assert_eq!(
                disk["field_carriers"]["nutrient"],
                expected.carrier_energy.nutrient
            );
            assert_eq!(
                disk["field_carriers"]["trail"].as_f64(),
                expected.carrier_energy.trail
            );
            assert_eq!(
                disk["total_energy"],
                expected.field_energy + expected.organism_energy
            );
        }
        let latest = flife(&[
            "inspect",
            text(&run_dir),
            "--summary",
            "--region",
            "0.5,0.5,1",
        ]);
        assert_eq!(latest.0, Some(0), "{:?}", latest.2);
        assert_eq!(latest.1.len(), 1);
        assert_eq!(latest.1[0]["tick"], 4);
        assert_eq!(latest.1[0]["region"]["cells"], 5);
        let (status, out, _) = flife(&[
            "inspect",
            text(&run_dir),
            "--summary",
            "--region",
            "0.5,0.5,-1",
        ]);
        assert_eq!(status, Some(2));
        assert!(out.is_empty());
    }
}

/// A directory that holds no run is refused and left as it was: no store
/// is created in it.
#[test]
fn a_directory_without_a_run_is_refused_untouched() {
    let empty = fresh("empty");
    fs::create_dir_all(&empty).expect("creates it");
    let (status, out, err) = flife(&["inspect", text(&empty)]);
    assert_ne!(status, Some(0), "{out:?}");
    assert!(!err.is_empty());
    assert_eq!(fs::read_dir(&empty).expect("lists").count(), 0);
}

/// Plan §14.2's on-demand weight dump: `--weights` prints each organism it
/// names after every other record, in the order named: its identity,
/// genome, topology and parameter count, and its layers (104 inputs into
/// the first, each fan-in the last fan-out, 36 outputs from the last), whose
/// rows of weights then biases, read back as `f32`, are its genome's
/// parameters in a world stepped directly to that tick, bit for bit. An
/// organism the inspected world's exact tick does not hold is refused.
#[test]
fn a_weight_dump_prints_an_organisms_whole_controller() {
    let config = config_file();
    let run_dir = fresh("weights");
    let (status, _, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "30",
        "--every",
        "0",
        "--run-dir",
        text(&run_dir),
        "--checkpoint-every",
        "7",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let world = direct(29);
    let population = world.population();
    let ids: Vec<_> = population.ids().collect();
    let named = [*ids.last().expect("organisms"), ids[0]];
    let (status, records, err) = flife(&[
        "inspect",
        text(&run_dir),
        "--at",
        "29",
        "--weights",
        &named[0].get().to_string(),
        "--weights",
        &named[1].get().to_string(),
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(
        records.len(),
        1 + ids.len() + 2,
        "header, organisms, two dumps"
    );
    let narrow = |value: &Value| {
        // Each parameter is an f32 written out exactly, so it reads back.
        #[expect(clippy::cast_possible_truncation, reason = "exact by construction")]
        let parameter = value.as_f64().expect("a number") as f32;
        parameter.to_bits()
    };
    for (dump, id) in records[1 + ids.len()..].iter().zip(named) {
        let genome = population.genome(id).expect("its genome");
        assert_eq!(dump["record"], "weights");
        assert_eq!(dump["id"], id.get());
        assert_eq!(
            dump["genome"],
            population.get(id).expect("lives").genome.get()
        );
        assert_eq!(dump["topology"], genome.topology().index());
        assert_eq!(dump["parameters"], genome.parameters().len());
        let mut fan_in = 104;
        let mut read = Vec::new();
        for layer in dump["layers"].as_array().expect("layers") {
            assert_eq!(layer["inputs"], fan_in);
            let outputs =
                usize::try_from(layer["outputs"].as_u64().expect("a width")).expect("a width");
            let rows = layer["weights"].as_array().expect("rows");
            assert_eq!(rows.len(), outputs);
            for row in rows {
                let row = row.as_array().expect("a row");
                assert_eq!(row.len(), fan_in);
                read.extend(row.iter().map(narrow));
            }
            let biases = layer["biases"].as_array().expect("biases");
            assert_eq!(biases.len(), outputs);
            read.extend(biases.iter().map(narrow));
            fan_in = outputs;
        }
        assert_eq!(fan_in, 36, "the raw outputs last");
        let stored: Vec<u32> = genome
            .parameters()
            .iter()
            .map(|parameter| parameter.to_bits())
            .collect();
        assert_eq!(read, stored, "every parameter, in the controller's layout");
    }

    let (status, out, err) = flife(&[
        "inspect",
        text(&run_dir),
        "--at",
        "29",
        "--weights",
        &(1_u64 << 40).to_string(),
    ]);
    assert_eq!(status, Some(2), "{out:?}");
    assert_eq!(err[0]["kind"], "state-conflict", "{err:?}");
}

/// FL-054 + V2-12 CLI end-to-end check: a recurrent world runs bit-identically
/// under `--controllers cpu`, `--controllers torch`, and `--controllers auto`,
/// checkpoints (`Held` v2), `flife inspect --weights` exposes carried
/// `recurrent_state` and `(104 + S) -> hidden -> (36 + 2S)` weight dimensions,
/// and `flife capabilities --config` reports `torch` (and `metal` on Metal
/// hosts) as available and matching the CPU reference.
#[test]
fn recurrent_run_inspects_carried_state_and_runs_batched_backends() {
    let mut cfg = ecology_text();
    cfg = cfg.replace(
        "family = \"independent-dense-mlp-v1\"",
        "family = \"independent-recurrent-mlp-v1\"\nrecurrent_state_width = 4",
    );
    cfg = cfg.replace(
        "catalog = \"dense-104-36-catalog-v1\"",
        "catalog = \"recurrent-104-36-catalog-v1\"",
    );
    cfg = cfg.replace("hidden_widths = [64, 32]", "hidden_widths = [8]");
    let config = scratch().join("recurrent-ecology.toml");
    fs::write(&config, &cfg).expect("writes recurrent config");

    // Explicit `--controllers cpu` reference baseline.
    let cpu_dir = fresh("recurrent-cpu");
    let (status, cpu_out, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "6",
        "--every",
        "0",
        "--controllers",
        "cpu",
        "--run-dir",
        text(&cpu_dir),
        "--checkpoint-every",
        "6",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(cpu_out[0]["controllers"], "cpu-reference");

    // Explicit `--controllers torch` runs recurrent controllers natively and
    // matches CPU reference bit-for-bit (`V2-12`).
    let torch_dir = fresh("recurrent-torch");
    let (status, torch_out, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "6",
        "--every",
        "0",
        "--controllers",
        "torch",
        "--run-dir",
        text(&torch_dir),
        "--checkpoint-every",
        "6",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{torch_out:?} {err:?}");
    assert_eq!(
        torch_out.last().expect("torch end")["digest"],
        cpu_out.last().expect("cpu end")["digest"],
        "recurrent torch backend must match cpu-reference bit-for-bit"
    );

    // Default `--controllers auto` runs cleanly, checkpoints, and matches CPU reference.
    let run_dir = fresh("recurrent-run");
    let (status, out, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "6",
        "--every",
        "0",
        "--run-dir",
        text(&run_dir),
        "--checkpoint-every",
        "6",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(
        out.last().expect("auto end")["digest"],
        cpu_out.last().expect("cpu end")["digest"],
        "recurrent auto backend must match cpu-reference bit-for-bit"
    );

    // `flife inspect --weights 1` reports carried recurrent_state and recurrent layer widths.
    let (status, records, err) = flife(&["inspect", text(&run_dir), "--weights", "1"]);
    assert_eq!(status, Some(0), "{err:?}");
    let org = records
        .iter()
        .find(|r| r["record"] == "organism" && r["id"] == 1)
        .expect("organism 1");
    let state = org["held"]["recurrent_state"]
        .as_array()
        .expect("recurrent_state array");
    assert_eq!(state.len(), 4);
    assert!(
        state
            .iter()
            .all(|v| v.as_f64().is_some_and(|x| (-1.0..=1.0).contains(&x)))
    );

    let weights = records
        .iter()
        .find(|r| r["record"] == "weights" && r["id"] == 1)
        .expect("weights 1");
    let layers = weights["layers"].as_array().expect("layers");
    assert_eq!(layers.first().expect("first")["inputs"], 108);
    assert_eq!(layers.last().expect("last")["outputs"], 44);

    // `flife capabilities --config` verifies torch (and metal on Metal hosts) match reference.
    let (status, cap, err) = flife(&["capabilities", "--config", text(&config), "--ticks", "2"]);
    assert_eq!(status, Some(0), "{err:?}");
    let routes = cap[0]["controllers"].as_array().expect("routes");
    assert_eq!(routes[0]["status"], "reference");
    assert_eq!(
        routes[1]["status"], "verified",
        "torch recurrent route: {routes:?}"
    );
    assert!(
        matches!(
            routes[2]["status"].as_str(),
            Some("verified" | "unavailable")
        ),
        "metal recurrent route must be verified (on Metal) or unavailable: {routes:?}"
    );
}

/// V2-13 CLI inspect check: `cadherin-4d` exposes `cadherin_tag` and
/// `cohesiveness` matching `World::organism_snapshot` bit-for-bit when
/// enabled, and omits both fields when `cadherin-4d` is disabled.
#[test]
fn v2_cadherin_inspect_reports_tag_and_cohesiveness_when_enabled() {
    let mut cfg = ecology_text().replace(
        "model = \"field-ecology-v1\"",
        "model = \"field-ecology-v2\"",
    );
    cfg.push_str(
        "\n[contact]\ndiameter = 0.25\nstiffness = 0.25\nadhesion = 0.1\nadhesion_range = 1.5\n\
         \n[v2]\nprofile = \"minimal\"\n\n[v2.contact.cadherin]\nenabled = true\n",
    );
    let config = scratch().join("v2-cadherin-ecology.toml");
    fs::write(&config, &cfg).expect("writes v2 cadherin config");

    let run_on = fresh("v2-cadherin-on");
    let (status, _, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "4",
        "--every",
        "0",
        "--controllers",
        "cpu",
        "--run-dir",
        text(&run_on),
        "--checkpoint-every",
        "4",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");

    let (status, records, err) = flife(&["inspect", text(&run_on)]);
    assert_eq!(status, Some(0), "{err:?}");
    let header = &records[0];
    assert_eq!(header["inv08_pure_field"], false);
    assert!(
        header["v2_features"]
            .as_array()
            .expect("v2_features")
            .iter()
            .any(|slug| slug == "cadherin-4d"),
        "{header}"
    );

    let validated = ValidatedConfig::from_toml(&cfg).expect("valid v2 cadherin config");
    let mut world = flife_cli::found(&validated).expect("founds v2 cadherin world");
    while world.tick().get() < 4 {
        match world.step().expect("steps") {
            Stepped::Published(_) => {}
            Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
        }
    }
    let organisms: Vec<&Value> = records
        .iter()
        .filter(|record| record["record"] == "organism")
        .collect();
    assert_eq!(organisms.len(), world.population().len());
    for (record, organism) in organisms.iter().zip(world.population().iter()) {
        let snap = world
            .organism_snapshot(organism.id)
            .expect("snapshot")
            .expect("live organism");
        let expected_tag = snap.cadherin_tag().expect("cadherin tag enabled");
        let expected_cohesiveness = snap.cohesiveness().expect("cohesiveness enabled");
        let got_tag: Vec<u64> = record["cadherin_tag"]
            .as_array()
            .expect("cadherin_tag array")
            .iter()
            .map(|value| value.as_f64().expect("f64").to_bits())
            .collect();
        let expected_bits: Vec<u64> = expected_tag.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_tag, expected_bits, "organism {}", organism.id.get());
        assert_eq!(
            record["cohesiveness"].as_f64().expect("f64").to_bits(),
            expected_cohesiveness.to_bits(),
            "organism {}",
            organism.id.get()
        );
    }

    let run_off = fresh("v2-cadherin-off");
    let (status, _, err) = flife(&[
        "run",
        text(&config),
        "--disable",
        "cadherin-4d",
        "--ticks",
        "4",
        "--every",
        "0",
        "--controllers",
        "cpu",
        "--run-dir",
        text(&run_off),
        "--checkpoint-every",
        "4",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");

    let (status, records_off, err) = flife(&["inspect", text(&run_off)]);
    assert_eq!(status, Some(0), "{err:?}");
    let organisms_off: Vec<&Value> = records_off
        .iter()
        .filter(|record| record["record"] == "organism")
        .collect();
    assert!(!organisms_off.is_empty());
    for record in organisms_off {
        assert!(record.get("cadherin_tag").is_none(), "{record}");
        assert!(record.get("cohesiveness").is_none(), "{record}");
    }
}

#[test]
fn inspected_weights_refuses_inconsistent_layer_shapes() {
    let validated = ValidatedConfig::from_toml(&ecology_text()).expect("valid ecology config");
    let world = flife_cli::found(&validated).expect("founds ecology world");
    let first = world
        .population()
        .iter()
        .next()
        .expect("at least one organism");
    let valid = world
        .organism_weights(first.id)
        .expect("organism weights")
        .expect("live organism");
    assert!(flife_cli::inspect::InspectedWeights::of(&valid).is_ok());

    // Extra weight in `weights..biases` (trailing weight not matching `outputs * inputs`)
    // must be refused instead of silently dropped by `chunks_exact`.
    let mut extra_weight = valid.clone();
    extra_weight.layers[0].biases += 1;
    assert!(matches!(
        flife_cli::inspect::InspectedWeights::of(&extra_weight),
        Err(flife_core::CoreError::StateConflict { .. })
    ));

    // Zero inputs must still be refused.
    let mut zero_inputs = valid.clone();
    zero_inputs.layers[0].inputs = 0;
    assert!(matches!(
        flife_cli::inspect::InspectedWeights::of(&zero_inputs),
        Err(flife_core::CoreError::StateConflict { .. })
    ));

    // Mismatched `outputs` (more rows than weight rows) must be refused.
    let mut wrong_outputs = valid;
    wrong_outputs.layers[0].outputs += 1;
    assert!(matches!(
        flife_cli::inspect::InspectedWeights::of(&wrong_outputs),
        Err(flife_core::CoreError::StateConflict { .. })
    ));
}

#[test]
fn cellular_checkpoint_inspect_and_v1_command_routing_refusal_end_to_end() {
    let presets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../presets");
    let v7_preset = presets.join("baffles-ecosystem-v7.toml");
    let dir = fresh("cellular_v7_e2e");
    fs::create_dir_all(&dir).expect("mkdir");
    let ckpt = dir.join("tiny_v7.flv7");

    // 1. Atomic V7 checkpoint creation via `flife v7 init-ckpt`
    let (status, out, err) = flife(&[
        "v7",
        "init-ckpt",
        text(&v7_preset),
        "--out",
        text(&ckpt),
        "--pop",
        "12",
        "--max-pop",
        "64",
        "--grid",
        "32",
        "--world",
        "64",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(out[0]["schema"], "frankenlife.v7.init_ckpt.v1");
    let has_tmp = fs::read_dir(&dir)
        .expect("read_dir")
        .filter_map(Result::ok)
        .any(|e| e.file_name().to_string_lossy().contains(".tmp."));
    assert!(!has_tmp, "atomic checkpoint write must leave no .tmp files");

    // 2. `flife inspect <ckpt> --weights 1` emits cellular schema with 20 genome traits + F16 weights
    let (status, out, err) = flife(&["inspect", text(&ckpt), "--weights", "1"]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(out.len(), 1);
    assert_eq!(out[0]["schema"], flife_cli::CELLULAR_INSPECT_SCHEMA);
    assert_eq!(out[0]["checkpoint_format"], "v10-flv7");
    assert_eq!(out[0]["population"], 12);
    let weights = out[0]["weights"].as_array().expect("weights array");
    assert_eq!(weights.len(), 1);
    assert_eq!(weights[0]["id"], 1);
    assert_eq!(
        weights[0]["genome_traits"]
            .as_array()
            .expect("traits")
            .len(),
        20
    );
    assert!(
        weights[0]["weights_f16_bits"]
            .as_array()
            .expect("bits")
            .len()
            >= 500
    );

    // 3. Unsupported V1/V2 flag `--field` on single-file cellular checkpoint refuses cleanly
    let (status, _out, err) = flife(&["inspect", text(&ckpt), "--field"]);
    assert_eq!(status, Some(2));
    assert_eq!(err[0]["schema"], flife_cli::ERROR_SCHEMA);

    // 4. Passing a V7 preset to top-level `flife run` refuses cleanly with routing guidance
    let (status, _out, err) = flife(&["run", text(&v7_preset), "--ticks", "1"]);
    assert_eq!(status, Some(2));
    assert_eq!(err[0]["schema"], flife_cli::ERROR_SCHEMA);
    assert_eq!(err[0]["kind"], "usage");
    assert!(
        err[0]["detail"]
            .as_str()
            .unwrap_or("")
            .contains("flife v7 run"),
        "expected v7 routing hint, got: {:?}",
        err[0]
    );

    // 5. `flife v7 batch-render --video` without ffmpeg on PATH fails fast with `missing-capability`
    //    BEFORE creating `out_dir` or rendering any PNG frame (FL-051 capability honesty).
    let no_ffmpeg_out = dir.join("v7_no_ffmpeg_frames");
    let no_ffmpeg_mp4 = dir.join("v7_no_ffmpeg.mp4");
    let output = Command::new(env!("CARGO_BIN_EXE_flife"))
        .env("PATH", "")
        .args([
            "v7",
            "batch-render",
            text(&ckpt),
            "--frames",
            "2",
            "--every",
            "1",
            "--size",
            "64",
            "--out-dir",
            text(&no_ffmpeg_out),
            "--video",
            text(&no_ffmpeg_mp4),
        ])
        .output()
        .expect("flife v7 batch-render runs");
    assert_eq!(output.status.code(), Some(2));
    let stderr_str = String::from_utf8_lossy(&output.stderr);
    let err_rec: Value = serde_json::from_str(
        stderr_str
            .lines()
            .last()
            .expect("missing-ffmpeg error record"),
    )
    .expect("valid error json");
    assert_eq!(err_rec["schema"], flife_cli::ERROR_SCHEMA);
    assert_eq!(err_rec["kind"], "missing-capability");
    assert!(
        !no_ffmpeg_out.exists(),
        "v7 batch-render --video must refuse missing ffmpeg before creating out_dir"
    );

    // 6. `flife v5 batch-render` discovers Studio `.flv5` checkpoints and writes `frames_json`
    //    atomically into a not-yet-existing nested directory.
    let v5_in = dir.join("v5_in");
    fs::create_dir_all(&v5_in).expect("v5_in mkdir");
    let v5_ckpt = v5_in.join("studio_v5_tick_00000000.flv5");
    let v5_preset = presets.join("genesis-v5.toml");
    let (status, _out, err) = flife(&[
        "v5",
        "init-ckpt",
        text(&v5_preset),
        "--out",
        text(&v5_ckpt),
        "--pop",
        "12",
        "--max-pop",
        "64",
        "--grid",
        "32",
        "--world",
        "64",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let v5_frames = dir.join("v5_frames");
    let v5_meta = dir.join("nested_meta/frames.json");
    let (status, out, err) = flife(&[
        "v5",
        "batch-render",
        text(&v5_in),
        "--out-dir",
        text(&v5_frames),
        "--size",
        "64",
        "--frames-json",
        text(&v5_meta),
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(out[0]["frames"], 1);
    assert!(v5_frames.join("frame_000000.png").is_file());
    assert!(v5_meta.is_file());
}
