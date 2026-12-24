//! FL-037 evidence (plan G3, §12.3, §16.3–§16.7, C.13, C.14): a run kept in
//! a run directory and stopped, by a damaged newest checkpoint or by
//! SIGKILL part way, resumes with `flife resume` to exactly the state of the
//! uninterrupted run: the same committed world digest and byte-identical
//! final checkpoint (world and command closure). The recovered checkpoint
//! holds controller outputs evaluated before it, cooldowns running across
//! it, newborn genomes and future commands; the RNG is addressed by tick and
//! identity (§16.2), so births and mutations after it reproduce only if the
//! restored state is exact.

#![cfg(unix)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers: a failure in one is a test failure"
)]

mod common;

use std::fs;
use std::io::{BufRead, BufReader};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use flife_core::ids::CommandId;
use flife_core::{Tick, ValidatedConfig};
use flife_engine::NumericalProfile;
use flife_runtime::{CommandStatus, Journal, Outcome, restore};
use flife_store::{CommandJournal, Durability};
use serde_json::{Value, json};

const PLAN: &str = include_str!("../../../COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md");

/// The ticks every run here reaches.
const HORIZON: u64 = 240;

/// Energy brushes at ticks 3, 66, 150 and 230: commands 1 to 4.
const INJECTIONS: [&str; 4] = ["3:5,6:2.0", "66:9,2:3.0", "150:20,11:4.0", "230:1,30:1.0"];

/// Appendix A with `extra` overrides.
fn appendix_a(extra: &[(&str, &str, &str)]) -> String {
    let appendix = PLAN.find("## Appendix A").map_or("", |at| &PLAN[at..]);
    let start = appendix
        .find("```toml\n")
        .map_or(0, |at| at + "```toml\n".len());
    let length = appendix[start..].find("```").unwrap_or(0);
    let mut lines: Vec<String> = appendix[start..start + length]
        .lines()
        .map(str::to_owned)
        .collect();
    for &(section, key, value) in extra {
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

/// A 32 × 32 ecology of 48 founders that breeds within the horizon, its
/// controllers evaluated every 4 ticks in per-organism phases, with
/// `durability` (Appendix A declares `write-ahead-before-apply`), written to
/// a file.
fn ecology(durability: &str) -> PathBuf {
    let text = appendix_a(&[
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
        ("controller", "evaluation_interval_ticks", "4"),
        (
            "execution",
            "command_durability",
            &format!("\"{durability}\""),
        ),
    ]);
    let config = ValidatedConfig::from_toml(&text).expect("a valid configuration");
    assert_eq!(config.config().execution.command_durability, durability);
    let path = scratch().join(format!("ecology-{durability}.toml"));
    write_whole(&path, &text);
    path
}

/// Write `text` to `path` through a uniquely named temporary file renamed
/// into place. Tests run in parallel and several write the same
/// configuration path: written in place, a `flife` started by another test
/// could read it truncated (seen on Linux: "missing field `schema`").
fn write_whole(path: &Path, text: &str) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let temporary = path.with_extension(format!(
        "{}.{}.partial",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&temporary, text).expect("writes the configuration");
    fs::rename(&temporary, path).expect("renames it into place");
}

fn scratch() -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("flife-resume");
    fs::create_dir_all(&path).expect("creates the scratch directory");
    path
}

/// A run directory path that does not exist yet.
fn fresh(name: &str) -> PathBuf {
    let path = scratch().join(name);
    if path.exists() {
        fs::remove_dir_all(&path).expect("clears the last run's directory");
    }
    path
}

fn text(path: &Path) -> &str {
    path.to_str().expect("UTF-8")
}

fn lines(bytes: &[u8]) -> Vec<Value> {
    String::from_utf8_lossy(bytes)
        .lines()
        .map(|line| serde_json::from_str(line).expect("each line is one JSON record"))
        .collect()
}

/// Run `flife` to completion: its status, stdout records and stderr
/// records.
fn flife(args: &[&str]) -> (Option<i32>, Vec<Value>, Vec<Value>) {
    let output = common::output(Command::new(env!("CARGO_BIN_EXE_flife")).args(args));
    (
        output.status.code(),
        lines(&output.stdout),
        lines(&output.stderr),
    )
}

/// `flife run` keeping a run directory, checkpointing every 7 ticks
/// (process-crash durability), with [`INJECTIONS`], to `ticks`.
fn run_args(config: &Path, run_dir: &Path, ticks: u64, every: u64) -> Vec<String> {
    let mut args = run_args_flushed(config, run_dir, ticks, every);
    args.extend([
        "--checkpoint-durability".to_owned(),
        "process-crash".to_owned(),
    ]);
    args
}

/// [`run_args`] with the default `power-loss` durability.
fn run_args_flushed(config: &Path, run_dir: &Path, ticks: u64, every: u64) -> Vec<String> {
    let mut args: Vec<String> = [
        "run",
        text(config),
        "--ticks",
        &ticks.to_string(),
        "--every",
        &every.to_string(),
        "--run-dir",
        text(run_dir),
        "--checkpoint-every",
        "7",
    ]
    .map(str::to_owned)
    .to_vec();
    for injection in INJECTIONS {
        args.extend(["--inject".to_owned(), injection.to_owned()]);
    }
    args
}

/// `flife resume` of `run_dir` to [`HORIZON`], checkpointing as the run did.
fn resume(run_dir: &Path) -> (Option<i32>, Vec<Value>, Vec<Value>) {
    flife(&[
        "resume",
        text(run_dir),
        "--until",
        &HORIZON.to_string(),
        "--every",
        "0",
        "--checkpoint-every",
        "7",
        "--checkpoint-durability",
        "process-crash",
    ])
}

fn strs(args: &[String]) -> Vec<&str> {
    args.iter().map(String::as_str).collect()
}

/// Every record of `kind`.
fn all<'a>(records: &'a [Value], kind: &str) -> Vec<&'a Value> {
    records
        .iter()
        .filter(|record| record["record"] == kind)
        .collect()
}

/// The one record of `kind`.
fn one<'a>(records: &'a [Value], kind: &str) -> &'a Value {
    let found = all(records, kind);
    assert_eq!(found.len(), 1, "one {kind} record in {records:?}");
    found[0]
}

/// The checkpoint record at `tick`.
fn checkpoint_at(records: &[Value], tick: u64) -> &Value {
    all(records, "checkpoint")
        .into_iter()
        .find(|record| record["tick"] == tick)
        .unwrap_or_else(|| panic!("a checkpoint at tick {tick}"))
}

/// What the uninterrupted write-ahead run reaches: its committed digest at
/// [`HORIZON`], its final checkpoint's SHA-256, and every checkpoint's tick
/// and SHA-256.
struct Uninterrupted {
    digest: Value,
    last: Value,
    checkpoints: Vec<(u64, Value)>,
}

/// Each checkpoint record's tick and SHA-256.
fn stored(records: &[Value]) -> Vec<(u64, Value)> {
    all(records, "checkpoint")
        .iter()
        .map(|record| {
            (
                record["tick"].as_u64().expect("a tick"),
                record["sha256"].clone(),
            )
        })
        .collect()
}

/// The catalog of `run_dir`, run with the configuration at `config`, indexes
/// every checkpoint `out` published, retired or not, under its sequence,
/// tick and SHA-256.
#[track_caller]
fn indexes_what_it_published(run_dir: &Path, config: &Path, out: &[Value]) {
    let mut catalog = CommandJournal::open(&run_dir.join("catalog.db")).expect("opens");
    let hash = ValidatedConfig::from_toml(&fs::read_to_string(config).expect("reads"))
        .expect("valid")
        .config_hash();
    catalog
        .open_run(flife_cli::RUN_SESSION, hash)
        .expect("the run is recorded under its configuration");
    let indexed: Vec<(u64, u64, String)> = catalog
        .checkpoints()
        .expect("lists")
        .iter()
        .map(|row| (row.sequence, row.tick.get(), row.digest.to_hex()))
        .collect();
    let published: Vec<(u64, u64, String)> = all(out, "checkpoint")
        .iter()
        .map(|record| {
            (
                record["sequence"].as_u64().expect("a sequence"),
                record["tick"].as_u64().expect("a tick"),
                record["sha256"].as_str().expect("a digest").to_owned(),
            )
        })
        .collect();
    assert_eq!(indexed, published);
}

fn uninterrupted() -> &'static Uninterrupted {
    static REFERENCE: OnceLock<Uninterrupted> = OnceLock::new();
    REFERENCE.get_or_init(|| {
        let config = ecology("write-ahead-before-apply");
        let run_dir = fresh("uninterrupted");
        let (status, out, err) = flife(&strs(&run_args(&config, &run_dir, HORIZON, 0)));
        assert_eq!(status, Some(0), "{err:?}");
        let end = one(&out, "end");
        assert_eq!(end["stop"]["end"], "reached");
        assert_eq!(end["tick"], HORIZON);
        assert!(
            end["tally"]["births"]
                .as_u64()
                .is_some_and(|births| births > 0),
            "the ecology breeds: {end}"
        );
        // The founding state (with its commands) and every multiple of 7
        // are published, then the end.
        let ticks: Vec<u64> = all(&out, "checkpoint")
            .iter()
            .map(|record| record["tick"].as_u64().expect("a tick"))
            .collect();
        let expected: Vec<u64> = (0..=HORIZON)
            .filter(|tick| tick.is_multiple_of(7))
            .chain([HORIZON])
            .collect();
        assert_eq!(ticks, expected);
        let persisted = &end["persisted"];
        assert_eq!(persisted["durability"], "write-ahead-before-apply");
        assert_eq!(persisted["journal"], json!({"admitted": 4, "outcomes": 4}));
        assert_eq!(persisted["checkpoint"]["tick"], HORIZON);
        // The configuration's retain_recent_checkpoints is 4.
        let store = common::open_store(run_dir.join("store"), Durability::ProcessCrash)
            .expect("the store opens");
        assert_eq!(store.sequences().expect("lists").len(), 4);
        indexes_what_it_published(&run_dir, &config, &out);
        Uninterrupted {
            digest: end["digest"].clone(),
            last: checkpoint_at(&out, HORIZON)["sha256"].clone(),
            checkpoints: stored(&out),
        }
    })
}

/// A resumed run checkpoints as the uninterrupted run did once past the
/// tick it resumed at: at every multiple of the `--checkpoint-every` it was
/// given (7, not the configuration's own interval) and at the horizon, each
/// byte for byte the uninterrupted run's; and never before that tick.
#[track_caller]
fn checkpoints_as_uninterrupted(out: &[Value], resumed: &Value, reference: &[(u64, Value)]) {
    let from = resumed["tick"].as_u64().expect("a tick");
    let past = |checkpoints: &[(u64, Value)]| -> Vec<(u64, Value)> {
        checkpoints
            .iter()
            .filter(|(tick, _)| *tick > from)
            .cloned()
            .collect()
    };
    let published = stored(out);
    assert!(
        published.iter().all(|(tick, _)| *tick >= from),
        "{published:?} from {from}"
    );
    assert_eq!(past(&published), past(reference));
}

/// A resumed run reached the uninterrupted run's state at the horizon: the
/// same digest and a byte-identical final checkpoint.
#[track_caller]
fn reaches_the_uninterrupted_state(out: &[Value], reference: (&Value, &Value)) {
    let end = one(out, "end");
    assert_eq!(end["stop"]["end"], "reached");
    assert_eq!(end["tick"], HORIZON);
    assert_eq!(&end["digest"], reference.0, "the committed world");
    assert_eq!(
        &checkpoint_at(out, HORIZON)["sha256"],
        reference.1,
        "the final checkpoint's bytes"
    );
}

/// Run `args` and SIGKILL the process once it has reported tick `tick`; its
/// records up to its death.
fn killed_after(args: &[&str], tick: u64) -> Vec<Value> {
    killed_when(args, tick, || ())
}

/// Run `args`, call `meanwhile` once the process has reported tick `tick`,
/// then SIGKILL it; its records up to its death.
fn killed_when(args: &[&str], tick: u64, meanwhile: impl FnOnce()) -> Vec<Value> {
    let mut child = common::spawn(
        Command::new(env!("CARGO_BIN_EXE_flife"))
            .args(args)
            .stdout(Stdio::piped()),
    );
    let stdout = child.stdout.take().expect("its output");
    let mut reader = BufReader::new(stdout).lines();
    let mut records = Vec::new();
    for line in reader.by_ref() {
        let record: Value = serde_json::from_str(&line.expect("a line")).expect("JSON");
        let reached = record["record"] == "progress" && record["tick"] == tick;
        records.push(record);
        if reached {
            break;
        }
    }
    meanwhile();
    child.kill().expect("SIGKILL");
    for line in reader {
        records.push(serde_json::from_str(&line.expect("a line")).expect("JSON"));
    }
    let status = child.wait().expect("reaped");
    assert_eq!(status.signal(), Some(9), "killed, not finished: {status:?}");
    assert!(all(&records, "end").is_empty(), "the run did not end");
    records
}

/// The deterministic case. A run stopped at tick 152 whose newest
/// checkpoint (152) is damaged resumes from the one before (147, between
/// controller evaluations, with cooldowns running, newborns, and commands 3
/// and 4 pending), replays command 3's journaled outcome at tick 150, and
/// continues to the uninterrupted state. The damaged checkpoint is reported
/// and passed over, not used.
#[test]
fn a_run_resumes_from_its_newest_restorable_checkpoint_to_the_uninterrupted_state() {
    let reference = uninterrupted();
    let config = ecology("write-ahead-before-apply");
    let run_dir = fresh("damaged-newest");
    let (status, out, err) = flife(&strs(&run_args(&config, &run_dir, 152, 0)));
    assert_eq!(status, Some(0), "{err:?}");
    let end = one(&out, "end");
    assert_eq!(end["tick"], 152);
    assert_eq!(
        end["persisted"]["journal"],
        json!({"admitted": 4, "outcomes": 3})
    );
    let newest = checkpoint_at(&out, 152)["sequence"]
        .as_u64()
        .expect("a sequence");
    let before = checkpoint_at(&out, 147)["sequence"]
        .as_u64()
        .expect("a sequence");

    {
        let store = common::open_store(run_dir.join("store"), Durability::ProcessCrash)
            .expect("the store opens");
        let bytes = store.load(before).expect("checkpoint 147 loads");
        let restored =
            restore(&bytes, NumericalProfile::reference_f32().expect("profile")).expect("restores");
        let at = Tick::new(147);
        assert_eq!(restored.world.tick(), at);
        let population: Vec<_> = restored.world.population().iter().collect();
        assert!(
            population.iter().any(|o| o
                .held
                .evaluated_at()
                .is_some_and(|evaluated| evaluated < at)),
            "controller outputs evaluated before the checkpoint are held across it"
        );
        assert!(
            population.iter().any(|o| o.cooldown_deadline > at),
            "a reproduction cooldown runs across it"
        );
        assert!(
            population.iter().any(|o| o.parent.is_some()),
            "newborn genomes cross it"
        );
        let status = |id: u64| restored.book.status(CommandId::new(id)).cloned();
        assert!(matches!(
            status(2),
            Some(CommandStatus::Terminal(Outcome::Applied { .. }))
        ));
        assert_eq!(status(3), Some(CommandStatus::Pending), "due at 150");
        assert_eq!(status(4), Some(CommandStatus::Pending), "due at 230");
        fs::write(store.manifest_path(newest), b"damaged").expect("damages the manifest");
    }

    let (status, out, err) = resume(&run_dir);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(out[0]["record"], "start");
    let resumed = one(&out, "resume");
    assert_eq!(
        resumed["checkpoint"],
        json!({"sequence": before, "tick": 147})
    );
    let skipped = resumed["skipped"].as_array().expect("a list");
    assert_eq!(skipped.len(), 1, "{resumed}");
    assert_eq!(skipped[0]["sequence"], newest);
    // The journal's outcome for command 3 is replayed past the checkpoint.
    assert_eq!(resumed["journal"], json!({"admitted": 4, "outcomes": 3}));
    assert!(
        resumed["tick"].as_u64().is_some_and(|tick| tick >= 150),
        "replayed past tick 150: {resumed}"
    );
    checkpoints_as_uninterrupted(&out, resumed, &reference.checkpoints);
    reaches_the_uninterrupted_state(&out, (&reference.digest, &reference.last));
    assert_eq!(
        one(&out, "end")["persisted"]["journal"],
        json!({"admitted": 4, "outcomes": 4})
    );
}

/// `flife step` of `run_dir` by `ticks`, checkpointing as the run did,
/// with `--every` if given.
fn step(run_dir: &Path, ticks: u64, every: Option<u64>) -> (Option<i32>, Vec<Value>, Vec<Value>) {
    let ticks = ticks.to_string();
    let mut args = vec![
        "step",
        text(run_dir),
        "--ticks",
        &ticks,
        "--checkpoint-every",
        "7",
        "--checkpoint-durability",
        "process-crash",
    ];
    let every = every.map(|every| every.to_string());
    if let Some(every) = &every {
        args.extend(["--every", every]);
    }
    flife(&args)
}

/// Publications and their index rows live in different durable stores. Exercise both
/// crash boundaries using real sealed manifests, including a retry at the same tick.
#[test]
fn checkpoint_catalog_recovers_orphan_publications_without_reusing_lost_sequences() {
    let config = ecology("write-ahead-before-apply");
    let revision = ValidatedConfig::from_toml(&fs::read_to_string(&config).expect("config"))
        .expect("valid")
        .config_hash();
    let run_dir = fresh("checkpoint-catalog-recovery");
    let args = run_args(&config, &run_dir, 8, 0);
    let (status, out, err) = flife(&strs(&args));
    assert_eq!(status, Some(0), "{err:?}");
    let expected = one(&out, "end")["digest"].clone();
    let checkpoint = checkpoint_at(&out, 8);
    let newest = checkpoint["sequence"].as_u64().expect("sequence");
    let orphan = newest + 1;
    let (indexed_path, orphan_path) = {
        let store = common::open_store(run_dir.join("store"), Durability::ProcessCrash)
            .expect("checkpoint store");
        let indexed = store.manifest_path(newest);
        let unindexed = store.manifest_path(orphan);
        fs::copy(&indexed, &unindexed).expect("published before indexing");
        (indexed, unindexed)
    };
    let index = || {
        let mut catalog = CommandJournal::open(&run_dir.join("catalog.db")).expect("catalog");
        catalog
            .bind_existing_run(flife_cli::RUN_SESSION, revision)
            .expect("bind");
        catalog.checkpoints().expect("checkpoint index")
    };
    let before = index();
    let (status, _, err) = flife(&["commands", text(&run_dir)]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(
        index(),
        before,
        "read-only command must leave the index alone"
    );
    for _ in 0..2 {
        let (status, records, err) = step(&run_dir, 0, None);
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(one(&records, "end")["digest"], expected);
        assert_eq!(one(&records, "resume")["checkpoint"]["sequence"], orphan);
        assert!(all(&records, "checkpoint").is_empty());
        let rows = index();
        assert_eq!(rows.len(), before.len() + 1);
        let row = rows
            .iter()
            .find(|row| row.sequence == orphan)
            .expect("repaired index row");
        assert_eq!(row.tick.get(), 8);
        assert_eq!(
            row.digest.to_hex(),
            checkpoint["sha256"].as_str().expect("digest")
        );
    }

    fs::remove_file(orphan_path).expect("lose the most recent manifest");
    fs::remove_file(indexed_path).expect("lose its duplicate");
    let (status, records, err) = step(&run_dir, 1, None);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(one(&records, "resume")["checkpoint"]["tick"], 7);
    assert_eq!(one(&records, "end")["digest"], expected);
    assert_eq!(checkpoint_at(&records, 8)["sequence"], orphan + 1);
}

/// Swapping two intact manifests must not silently relabel the world with an
/// indexed SHA from the old sequence, even on a zero-step resume.
#[test]
fn checkpoint_catalog_refuses_an_intact_manifest_with_conflicting_provenance() {
    let config = ecology("write-ahead-before-apply");
    let run_dir = fresh("conflicting-checkpoint-index");
    let args = run_args(&config, &run_dir, 8, 0);
    let (status, records, err) = flife(&strs(&args));
    assert_eq!(status, Some(0), "{err:?}");
    let earlier = checkpoint_at(&records, 7)["sequence"]
        .as_u64()
        .expect("earlier");
    let later = checkpoint_at(&records, 8)["sequence"]
        .as_u64()
        .expect("later");
    let manifest = fs::read(run_dir.join("manifest.json")).expect("run manifest");
    {
        let store = common::open_store(run_dir.join("store"), Durability::ProcessCrash)
            .expect("checkpoint store");
        fs::copy(store.manifest_path(earlier), store.manifest_path(later)).expect("swap contents");
    }
    let (status, _, errors) = step(&run_dir, 0, None);
    assert_ne!(status, Some(0));
    assert!(
        errors
            .iter()
            .any(|error| error.to_string().contains("indexed with other values")),
        "{errors:?}"
    );
    assert_eq!(
        fs::read(run_dir.join("manifest.json")).expect("unchanged run manifest"),
        manifest
    );
}

/// `flife step` advances a run past its newest durable tick, which only the
/// replay knows (plan §12.3, §14.6): a run stopped at tick 152 whose newest
/// checkpoint is damaged resumes from 147, replays command 3's outcome
/// past it, and steps two ticks from where the replay stopped, reporting
/// each by default. A second step resumes from the first one's final
/// checkpoint and reaches the uninterrupted run's state at the horizon. Zero
/// ticks preserves that boundary without a new tick or checkpoint.
#[test]
fn a_step_advances_from_the_newest_durable_tick() {
    let reference = uninterrupted();
    let config = ecology("write-ahead-before-apply");
    let run_dir = fresh("stepped");
    let (status, out, err) = flife(&strs(&run_args(&config, &run_dir, 152, 0)));
    assert_eq!(status, Some(0), "{err:?}");
    let newest = checkpoint_at(&out, 152)["sequence"]
        .as_u64()
        .expect("a sequence");
    {
        let store = common::open_store(run_dir.join("store"), Durability::ProcessCrash)
            .expect("the store opens");
        fs::write(store.manifest_path(newest), b"damaged").expect("damages the manifest");
    }

    let (status, out, err) = step(&run_dir, 2, None);
    assert_eq!(status, Some(0), "{err:?}");
    let resumed = one(&out, "resume");
    assert_eq!(resumed["checkpoint"]["tick"], 147, "{resumed}");
    let from = resumed["tick"].as_u64().expect("a tick");
    assert!(from >= 150, "replayed past tick 150: {resumed}");
    assert_eq!(one(&out, "start")["ticks"], from + 2);
    let progress: Vec<u64> = all(&out, "progress")
        .iter()
        .map(|record| record["tick"].as_u64().expect("a tick"))
        .collect();
    assert_eq!(
        progress,
        [from + 1, from + 2],
        "one record per committed tick"
    );
    let end = one(&out, "end");
    assert_eq!(end["stop"]["end"], "reached");
    assert_eq!(end["tick"], from + 2);
    let stepped = from + 2;
    assert_eq!(end["persisted"]["checkpoint"]["tick"], stepped);

    let (status, out, err) = step(&run_dir, HORIZON - stepped, Some(0));
    assert_eq!(status, Some(0), "{err:?}");
    let resumed = one(&out, "resume");
    assert_eq!(resumed["checkpoint"]["tick"], stepped, "{resumed}");
    assert_eq!(resumed["tick"], stepped);
    assert!(all(&out, "progress").is_empty());
    checkpoints_as_uninterrupted(&out, resumed, &reference.checkpoints);
    reaches_the_uninterrupted_state(&out, (&reference.digest, &reference.last));

    let (status, unchanged, err) = step(&run_dir, 0, None);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(one(&unchanged, "start")["ticks"], HORIZON);
    assert_eq!(one(&unchanged, "resume")["tick"], HORIZON);
    assert_eq!(one(&unchanged, "end")["tick"], HORIZON);
    assert_eq!(one(&unchanged, "end")["digest"], reference.digest);
    assert!(
        all(&unchanged, "progress").is_empty(),
        "no world tick published"
    );
    assert!(
        all(&unchanged, "checkpoint").is_empty(),
        "no new command state to save"
    );
}

/// A write-ahead run SIGKILLed part way (after reporting tick 70, wherever
/// it then is) resumes to the uninterrupted state.
#[test]
fn a_killed_write_ahead_run_resumes_to_the_uninterrupted_state() {
    let reference = uninterrupted();
    let config = ecology("write-ahead-before-apply");
    let run_dir = fresh("killed-write-ahead");
    // No horizon: the kill, not the tick count, ends it.
    let records = killed_after(&strs(&run_args(&config, &run_dir, 1_000_000, 1)), 70);
    let published = all(&records, "checkpoint").len();
    let (status, out, err) = resume(&run_dir);
    assert_eq!(status, Some(0), "{err:?}");
    let resumed = one(&out, "resume");
    eprintln!("killed after {published} checkpoints; resumed: {resumed}");
    assert!(
        resumed["checkpoint"]["tick"]
            .as_u64()
            .is_some_and(|tick| tick >= 63),
        "{resumed}"
    );
    assert_eq!(resumed["journal"]["admitted"], 4);
    publishes_after(&out, resumed);
    checkpoints_as_uninterrupted(&out, resumed, &reference.checkpoints);
    reaches_the_uninterrupted_state(&out, (&reference.digest, &reference.last));
}

/// [`run_args`] taking checkpoints `bounded-background` with a one-page
/// budget, so the encoder waits on the writer (FL-038).
fn in_background(mut args: Vec<String>) -> Vec<String> {
    args.extend(
        [
            "--checkpoint-mode",
            "bounded-background",
            "--checkpoint-retained-bytes",
            "1048576",
        ]
        .map(str::to_owned),
    );
    args
}

/// FL-038: the write-ahead run with its commands, its checkpoints taken
/// `bounded-background`, stores the checkpoints the `pause-and-stream` run
/// stores, byte for byte at the same ticks, each retaining at most its
/// budget of pages while the run steps on; it indexes every one in the
/// catalog (on the paused session, while its journal is idle) and reaches
/// the same state. SIGKILLed part way, with a checkpoint perhaps in flight,
/// it resumes to the uninterrupted state.
#[test]
fn a_bounded_background_run_stores_the_same_checkpoints_and_resumes_after_a_kill() {
    let reference = uninterrupted();
    let config = ecology("write-ahead-before-apply");
    let run_dir = fresh("background");
    let (status, out, err) = flife(&strs(&in_background(run_args(
        &config, &run_dir, HORIZON, 0,
    ))));
    assert_eq!(status, Some(0), "{err:?}");
    let admission = &one(&out, "start")["checkpoints"];
    assert_eq!(admission["admitted"], "bounded-background", "{admission}");
    assert_eq!(admission["retained_bytes"], 1_048_576);
    assert_eq!(stored(&out), reference.checkpoints);
    for record in all(&out, "checkpoint") {
        assert_eq!(record["mode"], "bounded-background");
        assert!(
            record["retained_peak"]
                .as_u64()
                .is_some_and(|peak| peak > 0 && peak <= 1_048_576),
            "{record}"
        );
    }
    let end = one(&out, "end");
    assert_eq!(end["digest"], reference.digest);
    assert_eq!(
        end["persisted"]["journal"],
        json!({"admitted": 4, "outcomes": 4})
    );
    indexes_what_it_published(&run_dir, &config, &out);

    let run_dir = fresh("killed-background");
    let records = killed_after(
        &strs(&in_background(run_args(&config, &run_dir, 1_000_000, 1))),
        70,
    );
    let published = all(&records, "checkpoint").len();
    let (status, out, err) = resume(&run_dir);
    assert_eq!(status, Some(0), "{err:?}");
    let resumed = one(&out, "resume");
    eprintln!("killed after {published} background checkpoint records; resumed: {resumed}");
    publishes_after(&out, resumed);
    checkpoints_as_uninterrupted(&out, resumed, &reference.checkpoints);
    reaches_the_uninterrupted_state(&out, (&reference.digest, &reference.last));
}

/// A resumed run publishes nothing at or before the checkpoint it recovered:
/// that one is already stored.
#[track_caller]
fn publishes_after(out: &[Value], resumed: &Value) {
    let recovered = resumed["checkpoint"]["tick"]
        .as_u64()
        .expect("a checkpoint");
    let first = all(out, "checkpoint")[0]["tick"].as_u64().expect("a tick");
    assert!(first > recovered, "{first} after {recovered}");
}

/// A `volatile-in-memory` run keeps no journal, but its commands are in the
/// founding checkpoint: SIGKILLed part way, it resumes to the state of the
/// same configuration run uninterrupted without a run directory, so keeping
/// one changes nothing. It publishes under the default `power-loss`
/// durability.
#[test]
fn a_killed_volatile_run_resumes_to_the_uninterrupted_state() {
    let config = ecology("volatile-in-memory");
    let mut args = vec![
        "run".to_owned(),
        text(&config).to_owned(),
        "--ticks".to_owned(),
        HORIZON.to_string(),
        "--every".to_owned(),
        "0".to_owned(),
    ];
    for injection in INJECTIONS {
        args.extend(["--inject".to_owned(), injection.to_owned()]);
    }
    let (status, plain, err) = flife(&strs(&args));
    assert_eq!(status, Some(0), "{err:?}");
    let plain = one(&plain, "end");
    assert!(plain.get("persisted").is_none());

    let run_dir = fresh("killed-volatile");
    killed_after(
        &strs(&run_args_flushed(&config, &run_dir, 1_000_000, 1)),
        70,
    );
    let (status, out, err) = resume(&run_dir);
    assert_eq!(status, Some(0), "{err:?}");
    let resumed = one(&out, "resume");
    assert!(resumed["journal"].is_null(), "{resumed}");
    publishes_after(&out, resumed);
    let end = one(&out, "end");
    assert_eq!(end["tick"], HORIZON);
    assert_eq!(end["digest"], plain["digest"]);
    assert_eq!(end["persisted"]["durability"], "volatile-in-memory");
}

#[track_caller]
fn refused(outcome: (Option<i32>, Vec<Value>, Vec<Value>), kind: &str, detail: &str) {
    let (status, out, err) = outcome;
    assert_eq!(status, Some(2), "{out:?} {err:?}");
    assert!(out.is_empty(), "nothing ran: {out:?}");
    assert_eq!(err[0]["kind"], kind, "{err:?}");
    assert!(
        err[0]["detail"]
            .as_str()
            .is_some_and(|text| text.contains(detail)),
        "{detail}: {err:?}"
    );
}

/// A run directory is created once and continued only by `flife resume`;
/// a directory that is not one, a configuration edited after the run began,
/// a tick the run has passed and a run another process holds are refused
/// before anything runs.
#[test]
fn run_directories_refuse_what_they_cannot_continue() {
    let config = ecology("write-ahead-before-apply");
    let config = text(&config);
    let run_dir = fresh("refusals");
    let (status, out, err) = flife(&["run", config, "--ticks", "10", "--run-dir", text(&run_dir)]);
    assert_eq!(status, Some(0), "{err:?}");
    // The configured interval, 30 simulated seconds (3,840 ticks): the
    // founding checkpoint and the last.
    let ticks: Vec<&Value> = all(&out, "checkpoint")
        .iter()
        .map(|record| &record["tick"])
        .collect();
    assert_eq!(ticks, [&json!(0), &json!(10)]);
    refused(
        flife(&["run", config, "--ticks", "10", "--run-dir", text(&run_dir)]),
        "state-conflict",
        "already holds a run",
    );
    refused(
        flife(&["resume", text(&run_dir), "--until", "5"]),
        "state-conflict",
        "already at tick 10",
    );

    let other = fresh("refusals-other");
    fs::create_dir_all(&other).expect("creates a directory");
    fs::write(other.join("notes.txt"), "not a run").expect("writes a file");
    refused(
        flife(&["run", config, "--ticks", "10", "--run-dir", text(&other)]),
        "state-conflict",
        "is not empty",
    );
    refused(
        flife(&["resume", text(&other), "--until", "20"]),
        "state-conflict",
        "is not a run directory",
    );

    let edited = fresh("refusals-edited");
    let (status, _, err) = flife(&["run", config, "--ticks", "10", "--run-dir", text(&edited)]);
    assert_eq!(status, Some(0), "{err:?}");
    let path = edited.join("config.toml");
    let canonical = fs::read_to_string(&path).expect("reads the configuration");
    assert!(canonical.contains("seed = 42\n"));
    fs::write(&path, canonical.replace("seed = 42\n", "seed = 43\n")).expect("edits it");
    refused(
        flife(&["resume", text(&edited), "--until", "20"]),
        "state-conflict",
        "is recorded running configuration",
    );

    let held = fresh("refusals-held");
    killed_when(
        &strs(&run_args(Path::new(config), &held, 1_000_000, 1)),
        20,
        || {
            refused(
                flife(&["resume", text(&held), "--until", "2000000"]),
                "state-conflict",
                "another writer holds",
            );
        },
    );
}

#[test]
fn resumed_and_stepped_interventions_match_an_uninterrupted_experiment() {
    let additions = [
        "--inject",
        "8:3,4:2.5",
        "--inject-material",
        "9:6,7:1.5:0=0.6,31=-0.8",
        "--remove",
        "10:8,8:3:recycle",
        "--introduce",
        "11:5,5:2:3",
        "--inject-region",
        "12:31,0:2:2.25",
        "--inject-material-region",
        "13:0,31:2:1.25:0=1",
        "--edit-source",
        "14:0:0:0=0",
    ];
    for durability in ["write-ahead-before-apply", "volatile-in-memory"] {
        let config = ecology(durability);
        let run_dir = fresh(&format!("resumed-commands-{durability}"));
        let control_dir = fresh(&format!("resumed-commands-control-{durability}"));
        let initial = ["--inject", "35:1,1:3"];
        let mut run = vec![
            "run",
            text(&config),
            "--ticks",
            "8",
            "--run-dir",
            text(&run_dir),
            "--checkpoint-every",
            "0",
            "--controllers",
            "cpu",
        ];
        run.extend(initial);
        let (status, _, err) = flife(&run);
        assert_eq!(status, Some(0), "{err:?}");

        let mut resume = vec![
            "resume",
            text(&run_dir),
            "--until",
            "16",
            "--controllers",
            "cpu",
            "--checkpoint-every",
            "0",
            "--metrics-every",
            "4",
            "--command-id-start",
            "40",
        ];
        resume.extend(additions);
        let (status, out, err) = flife(&resume);
        assert_eq!(status, Some(0), "{err:?}");
        let admitted = all(&out, "command-accepted");
        assert_eq!(admitted.len(), 7);
        for (offset, record) in admitted.iter().enumerate() {
            assert_eq!(record["id"], 40 + offset as u64);
            assert_eq!(record["order"], 1 + offset as u64);
            assert_eq!(record["effective_tick"], 8 + offset as u64);
            assert_eq!(record["retry"], false);
            assert_eq!(record["durability"], durability);
        }
        let (status, stepped, err) = flife(&[
            "step",
            text(&run_dir),
            "--ticks",
            "8",
            "--controllers",
            "cpu",
            "--inject",
            "16:4,5:7",
            "--checkpoint-every",
            "0",
        ]);
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(one(&stepped, "command-accepted")["id"], 47);
        assert_eq!(one(&stepped, "end")["tick"], 24);
        let (status, listed, err) = flife(&["commands", text(&run_dir)]);
        assert_eq!(status, Some(0), "{err:?}");
        let commands = listed[0]["commands"].as_array().expect("commands");
        assert_eq!(commands.len(), 9);
        assert_eq!(commands[0]["status"]["state"], "pending");
        for (offset, kind) in [
            "inject-energy",
            "inject-material",
            "remove-organisms",
            "introduce-organisms",
            "inject-energy-region",
            "inject-material-region",
            "edit-source",
        ]
        .iter()
        .enumerate()
        {
            let command = &commands[offset + 1];
            assert_eq!(command["id"], 40 + offset as u64);
            assert_eq!(command["intervention"]["kind"], *kind);
            assert_eq!(command["status"]["state"], "applied");
            assert_eq!(command["status"]["tick"], 8 + offset as u64);
            assert_eq!(command["content_sha256"].as_str().expect("hash").len(), 64);
        }
        assert_eq!(commands[2]["intervention"]["direction"][31], -0.8);
        assert_eq!(commands[3]["intervention"]["disposition"], "recycle");
        assert_eq!(commands[7]["intervention"]["source"], 0);

        let mut reference = vec![
            "run",
            text(&config),
            "--ticks",
            "24",
            "--run-dir",
            text(&control_dir),
            "--checkpoint-every",
            "0",
            "--controllers",
            "cpu",
            "--inject",
            "16:4,5:7",
        ];
        reference.extend(initial);
        reference.extend(additions);
        let (status, expected, err) = flife(&reference);
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(
            one(&stepped, "end")["digest"],
            one(&expected, "end")["digest"]
        );
        if durability == "write-ahead-before-apply" {
            assert_eq!(
                one(&stepped, "end")["persisted"]["journal"],
                json!({"admitted": 9, "outcomes": 8})
            );
        }
    }
}

#[test]
fn zero_step_resumed_commands_survive_and_retry_without_reapplication() {
    for durability in ["write-ahead-before-apply", "volatile-in-memory"] {
        let config = ecology(durability);
        let run_dir = fresh(&format!("resumed-command-retry-{durability}"));
        let (status, _, err) = flife(&[
            "run",
            text(&config),
            "--ticks",
            "10",
            "--run-dir",
            text(&run_dir),
            "--checkpoint-every",
            "0",
            "--controllers",
            "cpu",
        ]);
        assert_eq!(status, Some(0), "{err:?}");
        let batch = [
            "--command-id-start",
            "70",
            "--inject",
            "10:2,3:5",
            "--inject",
            "40:7,8:4",
        ];
        let mut accept = vec![
            "resume",
            text(&run_dir),
            "--until",
            "10",
            "--checkpoint-every",
            "0",
            "--controllers",
            "cpu",
        ];
        accept.extend(batch);
        let (status, accepted, err) = flife(&accept);
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(one(&accepted, "end")["tick"], 10);
        assert_eq!(
            one(&accepted, "checkpoint")["tick"],
            10,
            "new commands require a checkpoint even though the world did not step"
        );
        assert!(
            all(&accepted, "command-accepted")
                .iter()
                .all(|row| row["retry"] == false)
        );

        let (status, retry, err) = flife(&accept);
        assert_eq!(status, Some(0), "{err:?}");
        assert!(
            all(&retry, "command-accepted")
                .iter()
                .all(|row| row["retry"] == true)
        );
        assert!(
            all(&retry, "checkpoint").is_empty(),
            "unchanged retries need no new checkpoint"
        );
        let (status, progressed, err) = flife(&[
            "resume",
            text(&run_dir),
            "--until",
            "12",
            "--controllers",
            "cpu",
        ]);
        assert_eq!(status, Some(0), "{err:?}");
        let mut past_retry = vec![
            "resume",
            text(&run_dir),
            "--until",
            "12",
            "--controllers",
            "cpu",
        ];
        past_retry.extend(batch);
        let (status, retried, err) = flife(&past_retry);
        assert_eq!(
            status,
            Some(0),
            "matching IDs retry even past their boundary: {err:?}"
        );
        assert!(
            all(&retried, "command-accepted")
                .iter()
                .all(|row| row["retry"] == true)
        );
        assert_eq!(
            one(&retried, "end")["digest"],
            one(&progressed, "end")["digest"]
        );
        let retry_receipts = all(&retried, "command-accepted");
        assert_eq!(retry_receipts[0]["status"]["state"], "applied");
        assert_eq!(retry_receipts[0]["status"]["published"], 11);
        assert_eq!(retry_receipts[1]["status"]["state"], "pending");
        let recovered = {
            let store = common::open_store(run_dir.join("store"), Durability::ProcessCrash)
                .expect("commands survive reopening");
            let sequence = *store
                .sequences()
                .expect("lists")
                .last()
                .expect("checkpoint");
            let bytes = store.load(sequence).expect("loads");
            restore(&bytes, NumericalProfile::reference_f32().expect("profile")).expect("restores")
        };
        assert_eq!(recovered.book.admitted(), 2);
        assert_eq!(recovered.book.last_command(), Some(CommandId::new(71)));
        assert_eq!(
            recovered.book.status(CommandId::new(71)),
            Some(&CommandStatus::Pending)
        );
        assert!(matches!(
            recovered.book.status(CommandId::new(70)),
            Some(CommandStatus::Terminal(Outcome::Applied { tick, published, .. }))
                if *tick == Tick::new(10) && *published == Tick::new(11)
        ));
    }
}

#[test]
fn resumed_command_preflight_refuses_a_bad_batch_without_a_durable_prefix() {
    let config = ecology("write-ahead-before-apply");
    let run_dir = fresh("resumed-command-refusals");
    let (status, out, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "10",
        "--run-dir",
        text(&run_dir),
        "--inject",
        "30:1,1:1",
        "--checkpoint-every",
        "0",
        "--controllers",
        "cpu",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let reference_digest = one(&out, "end")["digest"].clone();
    let before = fs::read(run_dir.join("manifest.json")).expect("the saved manifest");
    let validated = ValidatedConfig::from_toml(&fs::read_to_string(&config).expect("config"))
        .expect("validated");
    let full_queue = (0..validated.config().execution.command_queue_capacity)
        .flat_map(|_| ["--inject", "11:1,2:3"])
        .collect();
    for flags in [
        vec!["--inject", "11:1,2:3", "--inject", "9:1,2:3"],
        vec!["--inject", "11:1,2:3", "--edit-source", "12:999:1:0=0"],
        vec!["--command-id-start", "1", "--inject", "30:1,1:2"],
        vec![
            "--command-id-start",
            "18446744073709551615",
            "--inject",
            "11:1,2:3",
            "--inject",
            "12:1,2:3",
        ],
        full_queue,
    ] {
        let mut request = vec![
            "resume",
            text(&run_dir),
            "--until",
            "20",
            "--controllers",
            "cpu",
        ];
        request.extend(flags);
        let (status, out, err) = flife(&request);
        assert_eq!(status, Some(2), "{request:?}: {err:?}");
        assert!(
            out.is_empty(),
            "refusal happens before start or any acceptance: {out:?}"
        );
        assert_eq!(
            fs::read(run_dir.join("manifest.json")).expect("still saved"),
            before
        );
        let mut catalog = CommandJournal::open(&run_dir.join("catalog.db")).expect("catalog");
        let history = catalog
            .open_run(flife_cli::RUN_SESSION, validated.config_hash())
            .expect("history");
        assert_eq!(history.accepted.len(), 1, "no valid prefix was admitted");
        assert!(history.outcomes.is_empty());
    }
    let (status, out, err) = flife(&[
        "resume",
        text(&run_dir),
        "--until",
        "10",
        "--controllers",
        "cpu",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(one(&out, "end")["digest"], reference_digest);
}

#[test]
fn resumed_ids_and_target_validation_use_the_replayed_journal_tail() {
    let config = ecology("write-ahead-before-apply");
    let run_dir = fresh("resumed-command-journal-tail");
    let (status, _, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "10",
        "--run-dir",
        text(&run_dir),
        "--checkpoint-every",
        "0",
        "--controllers",
        "cpu",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let (status, accepted, err) = flife(&[
        "resume",
        text(&run_dir),
        "--until",
        "12",
        "--command-id-start",
        "90",
        "--inject",
        "10:1,2:3",
        "--introduce",
        "40:2,3:2:4",
        "--checkpoint-every",
        "0",
        "--controllers",
        "cpu",
        "--metrics-every",
        "1",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let newest = one(&accepted, "checkpoint")["sequence"]
        .as_u64()
        .expect("sequence");
    {
        let store =
            common::open_store(run_dir.join("store"), Durability::ProcessCrash).expect("store");
        fs::write(store.manifest_path(newest), b"damaged latest checkpoint")
            .expect("fault injection");
    }
    let (status, out, err) = flife(&[
        "resume",
        text(&run_dir),
        "--until",
        "12",
        "--inject",
        "10:1,2:7",
        "--controllers",
        "cpu",
    ]);
    assert_eq!(
        status,
        Some(2),
        "replay already published boundary 10: {err:?}"
    );
    assert!(out.is_empty());
    let (status, out, err) = flife(&[
        "resume",
        text(&run_dir),
        "--until",
        "12",
        "--inject",
        "11:1,2:7",
        "--controllers",
        "cpu",
        "--checkpoint-every",
        "0",
        "--metrics-every",
        "1",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(one(&out, "resume")["checkpoint"]["tick"], 10);
    assert_eq!(one(&out, "resume")["tick"], 11);
    assert_eq!(
        one(&out, "start")["memory"]["render"],
        one(&accepted, "start")["memory"]["render"],
        "future journal-only introductions retain their observer memory allowance"
    );
    assert_eq!(
        one(&out, "command-accepted")["id"],
        92,
        "both applied and future journal-only identities are reserved"
    );
    assert_eq!(
        one(&out, "end")["persisted"]["journal"],
        json!({"admitted": 3, "outcomes": 2})
    );
}

/// A store holding another configuration's checkpoints is no starting point:
/// resume passes over each, naming why, and replays the journal from the
/// founding world to the same state as the run never interrupted.
#[test]
fn checkpoints_of_another_configuration_are_passed_over() {
    let config = ecology("write-ahead-before-apply");
    let foreign = ecology("volatile-in-memory");
    let own = fresh("foreign-own");
    let (status, _, err) = flife(&strs(&run_args(&config, &own, 14, 0)));
    assert_eq!(status, Some(0), "{err:?}");
    let other = fresh("foreign-other");
    let (status, _, err) = flife(&strs(&run_args(&foreign, &other, 14, 0)));
    assert_eq!(status, Some(0), "{err:?}");
    fs::rename(own.join("store"), own.join("store-own")).expect("sets the run's store aside");
    fs::rename(other.join("store"), own.join("store")).expect("moves the other store in");

    let (status, out, err) = flife(&[
        "resume",
        text(&own),
        "--until",
        "20",
        "--every",
        "0",
        "--checkpoint-every",
        "7",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let resumed = one(&out, "resume");
    assert!(resumed["checkpoint"].is_null(), "{resumed}");
    let skipped = resumed["skipped"].as_array().expect("a list");
    assert_eq!(skipped.len(), 3, "0, 7 and 14: {resumed}");
    for passed in skipped {
        assert_eq!(passed["kind"], "state-conflict");
        assert!(
            passed["reason"]
                .as_str()
                .is_some_and(|reason| reason.contains("another configuration")),
            "{passed}"
        );
    }
    assert_eq!(resumed["journal"], json!({"admitted": 4, "outcomes": 1}));

    let direct = fresh("foreign-direct");
    let (status, plain, err) = flife(&strs(&run_args(&config, &direct, 20, 0)));
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(one(&out, "end")["digest"], one(&plain, "end")["digest"]);
}

/// FL-022's removals at ticks 100 (a disk of radius 10 at the centre,
/// recycled) and 160 (radius 5 at the corner, across both seams,
/// dissipated): commands 5 and 6, after the injections.
const REMOVALS: [&str; 2] = ["100:16,16:10:recycle", "160:0.5,31.5:5:dissipate"];

/// [`run_args`] with [`REMOVALS`].
fn with_removals(config: &Path, run_dir: &Path, ticks: u64, every: u64) -> Vec<String> {
    let mut args = run_args(config, run_dir, ticks, every);
    for removal in REMOVALS {
        args.extend(["--remove".to_owned(), removal.to_owned()]);
    }
    args
}

/// FL-022: removals given on the command line are journaled, held pending
/// in checkpoints and replayed like any command. A run with them removes
/// organisms and ends elsewhere than the run without them. Stopped at tick
/// 102 with its newest checkpoint damaged, it resumes from tick 98, before
/// the first removal, replays that removal's journaled outcome at tick 100,
/// applies the second at 160 from the journal, and reaches the
/// uninterrupted state. SIGKILLed between the two, it does too.
#[test]
fn removals_are_journaled_checkpointed_and_replayed_like_any_command() {
    let reference = uninterrupted();
    let config = ecology("write-ahead-before-apply");
    let whole = fresh("removal-whole");
    let (status, out, err) = flife(&strs(&with_removals(&config, &whole, HORIZON, 0)));
    assert_eq!(status, Some(0), "{err:?}");
    let end = one(&out, "end");
    assert_eq!(
        end["persisted"]["journal"],
        json!({"admitted": 6, "outcomes": 6})
    );
    assert!(
        end["tally"]["deaths_by_stage"]["removed"]
            .as_u64()
            .is_some_and(|removed| removed > 0),
        "the removals removed organisms: {end}"
    );
    assert_ne!(end["digest"], reference.digest, "and changed the world");
    let removing = (
        end["digest"].clone(),
        checkpoint_at(&out, HORIZON)["sha256"].clone(),
    );

    let part = fresh("removal-damaged-newest");
    let (status, out, err) = flife(&strs(&with_removals(&config, &part, 102, 0)));
    assert_eq!(status, Some(0), "{err:?}");
    // Injections 1 and 2 and removal 5 are applied; 3, 4 and 6 are pending.
    assert_eq!(
        one(&out, "end")["persisted"]["journal"],
        json!({"admitted": 6, "outcomes": 3})
    );
    let newest = checkpoint_at(&out, 102)["sequence"]
        .as_u64()
        .expect("a sequence");
    let before = checkpoint_at(&out, 98)["sequence"]
        .as_u64()
        .expect("a sequence");
    {
        let store = common::open_store(part.join("store"), Durability::ProcessCrash)
            .expect("the store opens");
        let bytes = store.load(before).expect("checkpoint 98 loads");
        let restored =
            restore(&bytes, NumericalProfile::reference_f32().expect("profile")).expect("restores");
        let status = |id: u64| restored.book.status(CommandId::new(id)).cloned();
        assert_eq!(status(5), Some(CommandStatus::Pending), "due at 100");
        assert_eq!(status(6), Some(CommandStatus::Pending), "due at 160");
        fs::write(store.manifest_path(newest), b"damaged").expect("damages the manifest");
    }
    let (status, out, err) = resume(&part);
    assert_eq!(status, Some(0), "{err:?}");
    let resumed = one(&out, "resume");
    assert_eq!(
        resumed["checkpoint"],
        json!({"sequence": before, "tick": 98})
    );
    assert_eq!(resumed["journal"], json!({"admitted": 6, "outcomes": 3}));
    reaches_the_uninterrupted_state(&out, (&removing.0, &removing.1));
    assert_eq!(
        one(&out, "end")["persisted"]["journal"],
        json!({"admitted": 6, "outcomes": 6})
    );

    let killed = fresh("removal-killed");
    killed_after(&strs(&with_removals(&config, &killed, 1_000_000, 1)), 130);
    let (status, out, err) = resume(&killed);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(one(&out, "resume")["journal"]["admitted"], 6);
    reaches_the_uninterrupted_state(&out, (&removing.0, &removing.1));
}

/// FL-022's material brushes at ticks 100 (signed composition in channels
/// 0 and 1 at the centre) and 160 (channel 5 at a corner cell): commands 5
/// and 6, after the injections.
const MATERIALS: [&str; 2] = ["100:16,16:30:0=0.6,1=-0.8", "160:0,31:12:5=1"];

/// [`run_args`] with [`MATERIALS`].
fn with_materials(config: &Path, run_dir: &Path, ticks: u64, every: u64) -> Vec<String> {
    let mut args = run_args(config, run_dir, ticks, every);
    for material in MATERIALS {
        args.extend(["--inject-material".to_owned(), material.to_owned()]);
    }
    args
}

/// FL-022: material brushes given on the command line are journaled, held
/// pending in checkpoints and replayed like any command. A run with them
/// ends elsewhere than the run without them. Stopped at tick 102 with its
/// newest checkpoint damaged, it resumes from tick 98, before the first
/// material, replays that material's journaled outcome at tick 100,
/// applies the second at 160 from the journal, and reaches the
/// uninterrupted state.
#[test]
fn materials_are_journaled_checkpointed_and_replayed_like_any_command() {
    let reference = uninterrupted();
    let config = ecology("write-ahead-before-apply");
    let whole = fresh("material-whole");
    let (status, out, err) = flife(&strs(&with_materials(&config, &whole, HORIZON, 0)));
    assert_eq!(status, Some(0), "{err:?}");
    let end = one(&out, "end");
    assert_eq!(
        end["persisted"]["journal"],
        json!({"admitted": 6, "outcomes": 6})
    );
    assert_ne!(
        end["digest"], reference.digest,
        "the materials changed the world"
    );
    let brushed = (
        end["digest"].clone(),
        checkpoint_at(&out, HORIZON)["sha256"].clone(),
    );
    // The same energy as plain injections makes another world: the
    // composition reached the field.
    let energy = fresh("material-as-energy");
    let mut args = run_args(&config, &energy, HORIZON, 0);
    for injection in ["100:16,16:30", "160:0,31:12"] {
        args.extend(["--inject".to_owned(), injection.to_owned()]);
    }
    let (status, out, err) = flife(&strs(&args));
    assert_eq!(status, Some(0), "{err:?}");
    assert_ne!(
        one(&out, "end")["digest"],
        brushed.0,
        "composition is state"
    );

    let part = fresh("material-damaged-newest");
    let (status, out, err) = flife(&strs(&with_materials(&config, &part, 102, 0)));
    assert_eq!(status, Some(0), "{err:?}");
    // Injections 1 and 2 and material 5 are applied; 3, 4 and 6 are pending.
    assert_eq!(
        one(&out, "end")["persisted"]["journal"],
        json!({"admitted": 6, "outcomes": 3})
    );
    let newest = checkpoint_at(&out, 102)["sequence"]
        .as_u64()
        .expect("a sequence");
    let before = checkpoint_at(&out, 98)["sequence"]
        .as_u64()
        .expect("a sequence");
    {
        let store = common::open_store(part.join("store"), Durability::ProcessCrash)
            .expect("the store opens");
        let bytes = store.load(before).expect("checkpoint 98 loads");
        let restored =
            restore(&bytes, NumericalProfile::reference_f32().expect("profile")).expect("restores");
        let status = |id: u64| restored.book.status(CommandId::new(id)).cloned();
        assert_eq!(status(5), Some(CommandStatus::Pending), "due at 100");
        assert_eq!(status(6), Some(CommandStatus::Pending), "due at 160");
        fs::write(store.manifest_path(newest), b"damaged").expect("damages the manifest");
    }
    let (status, out, err) = resume(&part);
    assert_eq!(status, Some(0), "{err:?}");
    let resumed = one(&out, "resume");
    assert_eq!(
        resumed["checkpoint"],
        json!({"sequence": before, "tick": 98})
    );
    assert_eq!(resumed["journal"], json!({"admitted": 6, "outcomes": 3}));
    reaches_the_uninterrupted_state(&out, (&brushed.0, &brushed.1));
    assert_eq!(
        one(&out, "end")["persisted"]["journal"],
        json!({"admitted": 6, "outcomes": 6})
    );

    // A direction outside the unit ball is refused before any tick.
    let refused = fresh("material-refused");
    let (status, out, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "3",
        "--run-dir",
        text(&refused),
        "--inject-material",
        "1:1,1:1:0=1,1=1",
    ]);
    assert_eq!(status, Some(2), "{out:?} {err:?}");
    assert!(all(&out, "end").is_empty(), "nothing ran: {out:?}");
    assert!(
        err[0]["detail"]
            .as_str()
            .is_some_and(|text| text.contains("material direction")),
        "{err:?}"
    );
}

/// Source edits are full replacements at fixed boundaries. Recovery must
/// retain both an already-applied source control and a future replacement,
/// or reconstruct the first edit from the journal when its checkpoint is lost.
#[test]
fn source_edits_and_shifts_survive_kept_run_checkpoints_and_journal_recovery() {
    let config = ecology("write-ahead-before-apply");
    let with_edits = |run_dir: &Path, ticks| {
        let mut args = run_args(&config, run_dir, ticks, 0);
        args.extend([
            "--edit-source".to_owned(),
            "100:0:0:0=0".to_owned(),
            "--edit-source".to_owned(),
            "160:0:240:0=0.6,7=-0.0,31=-0.8".to_owned(),
            "--shift-source".to_owned(),
            "105:0:8,-4".to_owned(),
            "--shift-source".to_owned(),
            "155:1:-2.5,1.25".to_owned(),
        ]);
        args
    };
    let whole = fresh("source-edits-whole");
    let (status, out, err) = flife(&strs(&with_edits(&whole, HORIZON)));
    assert_eq!(status, Some(0), "{err:?}");
    let end = one(&out, "end");
    assert_eq!(
        end["persisted"]["journal"],
        json!({"admitted": 8, "outcomes": 8})
    );
    assert_ne!(
        end["digest"],
        uninterrupted().digest,
        "source controls affect the world"
    );
    let expected = (
        end["digest"].clone(),
        checkpoint_at(&out, HORIZON)["sha256"].clone(),
    );
    {
        let store =
            common::open_store(whole.join("store"), Durability::ProcessCrash).expect("store opens");
        let sequence = checkpoint_at(&out, HORIZON)["sequence"]
            .as_u64()
            .expect("sequence");
        let restored = restore(
            &store.load(sequence).expect("checkpoint loads"),
            NumericalProfile::reference_f32().expect("profile"),
        )
        .expect("restores");
        for (id, boundary) in [(5, 100), (6, 160), (7, 105), (8, 155)] {
            assert!(
                matches!(
                    restored.book.status(CommandId::new(id)),
                    Some(CommandStatus::Terminal(Outcome::Applied { tick, published, applied, .. }))
                        if tick.get() == boundary && published.get() == boundary + 1
                            && applied.to_bits() == 0.0_f64.to_bits()
                ),
                "an edit itself moves no energy"
            );
        }
    }

    for (name, stopped, damaged_from) in [
        ("source-edits-held", 122, None),
        ("source-edits-damaged-newest", 102, Some(98)),
    ] {
        let part = fresh(name);
        let (status, out, err) = flife(&strs(&with_edits(&part, stopped)));
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(
            one(&out, "end")["persisted"]["journal"],
            json!({"admitted": 8, "outcomes": if stopped > 105 { 4 } else { 3 }})
        );
        let from_tick = damaged_from.unwrap_or(stopped);
        let from = checkpoint_at(&out, from_tick)["sequence"]
            .as_u64()
            .expect("sequence");
        let newest = checkpoint_at(&out, stopped)["sequence"]
            .as_u64()
            .expect("sequence");
        {
            let store = common::open_store(part.join("store"), Durability::ProcessCrash)
                .expect("store opens");
            let restored = restore(
                &store.load(from).expect("checkpoint loads"),
                NumericalProfile::reference_f32().expect("profile"),
            )
            .expect("restores");
            if from_tick < 100 {
                assert_eq!(
                    restored.book.status(CommandId::new(5)),
                    Some(&CommandStatus::Pending)
                );
            } else {
                assert!(matches!(
                    restored.book.status(CommandId::new(5)),
                    Some(CommandStatus::Terminal(Outcome::Applied { applied, .. }))
                        if applied.to_bits() == 0.0_f64.to_bits()
                ));
            }
            assert_eq!(
                restored.book.status(CommandId::new(6)),
                Some(&CommandStatus::Pending)
            );
            let command = restored
                .book
                .command(CommandId::new(6))
                .expect("future edit");
            let flife_engine::Intervention::EditSource {
                source,
                power,
                direction,
            } = command.intervention
            else {
                panic!("a source replacement");
            };
            assert_eq!(source, 0);
            assert_eq!(power.to_bits(), 240.0_f64.to_bits());
            assert_eq!(direction[7].to_bits(), (-0.0_f64).to_bits());
            assert_eq!(direction[31].to_bits(), (-0.8_f64).to_bits());
            assert_eq!(
                restored
                    .book
                    .command(CommandId::new(8))
                    .expect("future shift")
                    .intervention,
                flife_engine::Intervention::ShiftSource {
                    source: 1,
                    displacement: [-2.5, 1.25]
                },
            );
            assert_eq!(
                restored
                    .world
                    .source_translation(flife_core::ids::SourceId::new(0)),
                Some(if from_tick > 105 {
                    [8.0, restored.world.config().config().world.height - 4.0]
                } else {
                    [0.0; 2]
                }),
            );
            if damaged_from.is_some() {
                fs::write(store.manifest_path(newest), b"damaged")
                    .expect("damages only the test checkpoint");
            }
        }
        let (status, out, err) = resume(&part);
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(
            one(&out, "resume")["checkpoint"],
            json!({"sequence": from, "tick": from_tick})
        );
        reaches_the_uninterrupted_state(&out, (&expected.0, &expected.1));
        assert_eq!(
            one(&out, "end")["persisted"]["journal"],
            json!({"admitted": 8, "outcomes": 8})
        );
    }
}

/// Source identity and the entire replacement are checked before a new
/// run directory or journal is created, including for a far-future edit.
#[test]
fn invalid_source_edits_are_refused_before_creating_a_run() {
    let config = ecology("write-ahead-before-apply");
    for (name, flag, edit, reason) in [
        (
            "source-id-refused",
            "--edit-source",
            "1000:4:1:0=0",
            "source identity",
        ),
        (
            "source-power-refused",
            "--edit-source",
            "1000:0:-1:0=0",
            "power",
        ),
        (
            "source-infinite-refused",
            "--edit-source",
            "1000:0:inf:0=0",
            "power",
        ),
        (
            "source-direction-refused",
            "--edit-source",
            "1000:0:1:0=1,1=1",
            "direction",
        ),
        (
            "source-shift-id-refused",
            "--shift-source",
            "1000:4:1,0",
            "source identity",
        ),
        (
            "source-shift-nan-refused",
            "--shift-source",
            "1000:0:0,nan",
            "source displacement",
        ),
    ] {
        let dir = fresh(name);
        let (status, out, err) = flife(&[
            "run",
            text(&config),
            "--ticks",
            "1",
            "--run-dir",
            text(&dir),
            flag,
            edit,
        ]);
        assert_eq!(status, Some(2), "{out:?} {err:?}");
        assert!(out.is_empty(), "no starting record or tick: {out:?}");
        assert!(
            !dir.exists(),
            "a refused source edit created a run directory"
        );
        assert!(
            err[0]["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains(reason)),
            "{err:?}"
        );
    }
}

/// Region energy and signed-material brushes survive a checkpoint before
/// application, a damaged newer checkpoint, and journal outcome replay.
/// The final checkpoint and world must equal the uninterrupted run exactly.
#[test]
fn region_brushes_are_journaled_checkpointed_and_replayed() {
    let config = ecology("write-ahead-before-apply");
    let with_regions = |run_dir: &Path, ticks| {
        let mut args = run_args(&config, run_dir, ticks, 0);
        args.extend([
            "--inject-region".to_owned(),
            "100:16,16:3:30".to_owned(),
            "--inject-material-region".to_owned(),
            "160:0,0:2:12:0=0.6,31=-0.8".to_owned(),
        ]);
        args
    };
    let whole = fresh("regions-whole");
    let (status, out, err) = flife(&strs(&with_regions(&whole, HORIZON)));
    assert_eq!(status, Some(0), "{err:?}");
    let end = one(&out, "end");
    assert_eq!(
        end["persisted"]["journal"],
        json!({"admitted": 6, "outcomes": 6})
    );
    assert_ne!(
        end["digest"],
        uninterrupted().digest,
        "brushes affect the world"
    );
    let expected = (
        end["digest"].clone(),
        checkpoint_at(&out, HORIZON)["sha256"].clone(),
    );

    let part = fresh("regions-damaged-newest");
    let (status, out, err) = flife(&strs(&with_regions(&part, 102)));
    assert_eq!(status, Some(0), "{err:?}");
    let newest = checkpoint_at(&out, 102)["sequence"]
        .as_u64()
        .expect("sequence");
    let before = checkpoint_at(&out, 98)["sequence"]
        .as_u64()
        .expect("sequence");
    {
        let store =
            common::open_store(part.join("store"), Durability::ProcessCrash).expect("store opens");
        let restored = restore(
            &store.load(before).expect("checkpoint loads"),
            NumericalProfile::reference_f32().expect("profile"),
        )
        .expect("restores");
        assert_eq!(
            restored.book.status(CommandId::new(5)),
            Some(&CommandStatus::Pending)
        );
        assert_eq!(
            restored.book.status(CommandId::new(6)),
            Some(&CommandStatus::Pending)
        );
        fs::write(store.manifest_path(newest), b"damaged").expect("damages only test checkpoint");
    }
    let (status, out, err) = resume(&part);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(
        one(&out, "resume")["checkpoint"],
        json!({"sequence": before, "tick": 98})
    );
    reaches_the_uninterrupted_state(&out, (&expected.0, &expected.1));
    assert_eq!(
        one(&out, "end")["persisted"]["journal"],
        json!({"admitted": 6, "outcomes": 6})
    );

    let refused_dir = fresh("regions-invalid-direction");
    let (status, out, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "1",
        "--run-dir",
        text(&refused_dir),
        "--inject-material-region",
        "0:1,1:2:4:0=1,1=1",
    ]);
    assert_eq!(status, Some(2), "{out:?} {err:?}");
    assert!(
        all(&out, "end").is_empty(),
        "invalid brush cannot publish a tick"
    );
}

/// FL-022's seeded introductions at ticks 100 (six organisms at the
/// centre) and 160 (three at a corner cell): commands 5 and 6, after the
/// injections.
const INTRODUCTIONS: [&str; 2] = ["100:16,16:6:2.5", "160:0,31:3:4.0"];

/// [`run_args`] with [`INTRODUCTIONS`].
fn with_introductions(config: &Path, run_dir: &Path, ticks: u64, every: u64) -> Vec<String> {
    let mut args = run_args(config, run_dir, ticks, every);
    for introduction in INTRODUCTIONS {
        args.extend(["--introduce".to_owned(), introduction.to_owned()]);
    }
    args
}

/// FL-022: seeded introductions given on the command line are journaled,
/// held pending in checkpoints and replayed like any command. A run with
/// them ends elsewhere than the run without them. Stopped at tick 102 with
/// its newest checkpoint damaged, it resumes from tick 98, before the
/// first introduction, replays that introduction's journaled outcome at
/// tick 100, applies the second at 160 from the journal, and reaches the
/// uninterrupted state: the introduced organisms, their genomes and
/// identities come back from checkpoint and journal alike.
#[test]
fn introductions_are_journaled_checkpointed_and_replayed_like_any_command() {
    let reference = uninterrupted();
    let config = ecology("write-ahead-before-apply");
    let whole = fresh("introduction-whole");
    let (status, out, err) = flife(&strs(&with_introductions(&config, &whole, HORIZON, 0)));
    assert_eq!(status, Some(0), "{err:?}");
    let end = one(&out, "end");
    assert_eq!(
        end["persisted"]["journal"],
        json!({"admitted": 6, "outcomes": 6})
    );
    assert_ne!(
        end["digest"], reference.digest,
        "the introductions changed the world"
    );
    let introduced = (
        end["digest"].clone(),
        checkpoint_at(&out, HORIZON)["sha256"].clone(),
    );

    let part = fresh("introduction-damaged-newest");
    let (status, out, err) = flife(&strs(&with_introductions(&config, &part, 102, 0)));
    assert_eq!(status, Some(0), "{err:?}");
    // Injections 1 and 2 and introduction 5 are applied; 3, 4 and 6 are
    // pending.
    assert_eq!(
        one(&out, "end")["persisted"]["journal"],
        json!({"admitted": 6, "outcomes": 3})
    );
    let newest = checkpoint_at(&out, 102)["sequence"]
        .as_u64()
        .expect("a sequence");
    let before = checkpoint_at(&out, 98)["sequence"]
        .as_u64()
        .expect("a sequence");
    {
        let store = common::open_store(part.join("store"), Durability::ProcessCrash)
            .expect("the store opens");
        let bytes = store.load(before).expect("checkpoint 98 loads");
        let restored =
            restore(&bytes, NumericalProfile::reference_f32().expect("profile")).expect("restores");
        let status = |id: u64| restored.book.status(CommandId::new(id)).cloned();
        assert_eq!(status(5), Some(CommandStatus::Pending), "due at 100");
        assert_eq!(status(6), Some(CommandStatus::Pending), "due at 160");
        fs::write(store.manifest_path(newest), b"damaged").expect("damages the manifest");
    }
    let (status, out, err) = resume(&part);
    assert_eq!(status, Some(0), "{err:?}");
    let resumed = one(&out, "resume");
    assert_eq!(
        resumed["checkpoint"],
        json!({"sequence": before, "tick": 98})
    );
    assert_eq!(resumed["journal"], json!({"admitted": 6, "outcomes": 3}));
    reaches_the_uninterrupted_state(&out, (&introduced.0, &introduced.1));
    assert_eq!(
        one(&out, "end")["persisted"]["journal"],
        json!({"admitted": 6, "outcomes": 6})
    );

    // An introduction of no organisms is refused before any tick.
    let refused = fresh("introduction-refused");
    let (status, out, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "3",
        "--run-dir",
        text(&refused),
        "--introduce",
        "1:1,1:0:1",
    ]);
    assert_eq!(status, Some(2), "{out:?} {err:?}");
    assert!(all(&out, "end").is_empty(), "nothing ran: {out:?}");
    assert!(
        err[0]["detail"]
            .as_str()
            .is_some_and(|text| text.contains("introduction count")),
        "{err:?}"
    );
}

/// A saved future intervention can be withdrawn without advancing the world.
/// Both durability modes retain the cancellation; retries keep one outcome
/// and cannot resurrect the command even when its original payload is retried.
#[test]
fn zero_step_cancellations_are_durable_idempotent_and_never_apply() {
    for durability in ["write-ahead-before-apply", "volatile-in-memory"] {
        let config = ecology(durability);
        let run_dir = fresh(&format!("saved-command-cancel-{durability}"));
        let control = fresh(&format!("saved-command-cancel-control-{durability}"));
        let (status, _, err) = flife(&[
            "run",
            text(&config),
            "--ticks",
            "6",
            "--run-dir",
            text(&run_dir),
            "--inject",
            "12:2,3:50",
            "--checkpoint-every",
            "0",
            "--controllers",
            "cpu",
        ]);
        assert_eq!(status, Some(0), "{err:?}");
        let (status, before, err) = flife(&["commands", text(&run_dir), "--pending"]);
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(before[0]["commands"][0]["status"]["state"], "pending");
        let content_hash = before[0]["commands"][0]["content_sha256"].clone();

        let cancel = [
            "step",
            text(&run_dir),
            "--ticks",
            "0",
            "--cancel-command",
            "1",
            "--checkpoint-every",
            "0",
            "--controllers",
            "cpu",
        ];
        let (status, cancelled, err) = flife(&cancel);
        assert_eq!(status, Some(0), "{err:?}");
        let receipt = one(&cancelled, "command-cancelled");
        assert_eq!(receipt["id"], 1);
        assert_eq!(receipt["boundary"], 6);
        assert_eq!(receipt["cursor"], 0);
        assert_eq!(receipt["retry"], false);
        assert_eq!(receipt["sealed"], false);
        assert_eq!(receipt["durability"], durability);
        assert_eq!(one(&cancelled, "checkpoint")["tick"], 6);
        let manifest = fs::read(run_dir.join("manifest.json")).expect("saved manifest");

        let (status, listed, err) = flife(&["commands", text(&run_dir), "--id", "1", "--id", "1"]);
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(listed.len(), 1);
        let listing = &listed[0];
        assert_eq!(listing["schema"], "frankenlife.commands.v1");
        assert_eq!(listing["tick"], 6);
        assert_eq!(listing["admitted"], 1);
        assert_eq!(listing["outcomes"], 1);
        assert_eq!(listing["unfinished"], 0);
        assert_eq!(listing["commands"].as_array().expect("commands").len(), 1);
        let command = &listing["commands"][0];
        assert_eq!(command["content_sha256"], content_hash);
        assert_eq!(
            command["target"],
            json!({"kind": "at", "tick": 12, "retarget": false})
        );
        assert_eq!(
            command["intervention"],
            json!({"kind": "inject-energy", "cell": [2, 3], "amount": 50.0})
        );
        assert_eq!(
            command["status"],
            json!({"state": "cancelled", "boundary": 6, "reason": "requested", "cursor": 0})
        );
        let (status, pending, err) = flife(&["commands", text(&run_dir), "--pending"]);
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(pending[0]["commands"], json!([]));
        let (status, out, err) = flife(&["commands", text(&run_dir), "--id", "999"]);
        assert_eq!(status, Some(2), "{err:?}");
        assert!(out.is_empty());
        assert_eq!(
            fs::read(run_dir.join("manifest.json")).expect("unchanged"),
            manifest,
            "a successful or refused query does not publish a manifest"
        );

        let (status, retried, err) = flife(&cancel);
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(one(&retried, "command-cancelled")["retry"], true);
        assert_eq!(
            one(&retried, "command-cancelled")["cursor"],
            receipt["cursor"]
        );
        assert!(
            all(&retried, "checkpoint").is_empty(),
            "no new outcome to checkpoint"
        );

        let (status, retried_payload, err) = flife(&[
            "step",
            text(&run_dir),
            "--ticks",
            "0",
            "--command-id-start",
            "1",
            "--inject",
            "12:2,3:50",
            "--controllers",
            "cpu",
        ]);
        assert_eq!(status, Some(0), "{err:?}");
        let acceptance = one(&retried_payload, "command-accepted");
        assert_eq!(acceptance["retry"], true);
        assert_eq!(acceptance["status"], command["status"]);
        assert!(all(&retried_payload, "checkpoint").is_empty());

        let (status, resumed, err) = flife(&[
            "resume",
            text(&run_dir),
            "--until",
            "14",
            "--controllers",
            "cpu",
        ]);
        assert_eq!(status, Some(0), "{err:?}");
        let (status, reference, err) = flife(&[
            "run",
            text(&config),
            "--ticks",
            "14",
            "--run-dir",
            text(&control),
            "--checkpoint-every",
            "0",
            "--controllers",
            "cpu",
        ]);
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(
            one(&resumed, "end")["digest"],
            one(&reference, "end")["digest"],
            "the cancelled energy never reaches the world"
        );
        let (status, final_listing, err) = flife(&["commands", text(&run_dir)]);
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(final_listing[0]["outcomes"], 1);
        assert_eq!(final_listing[0]["commands"][0]["status"], command["status"]);
    }
}

/// Cancelling a full queue's occupant admits its replacement at the same
/// boundary. Every validation failure is checked before even a valid
/// cancellation becomes durable.
#[test]
fn cancellation_batch_preflight_is_atomic_and_can_replace_a_full_queue() {
    let original = ecology("write-ahead-before-apply");
    let source = fs::read_to_string(&original).expect("configuration");
    let capacity_line = source
        .lines()
        .find(|line| line.trim_start().starts_with("command_queue_capacity ="))
        .expect("capacity declaration");
    let config = scratch().join("cancel-capacity-one.toml");
    write_whole(
        &config,
        &source.replace(capacity_line, "command_queue_capacity = 1"),
    );
    assert_eq!(
        ValidatedConfig::from_toml(&fs::read_to_string(&config).expect("config"))
            .expect("valid")
            .config()
            .execution
            .command_queue_capacity,
        1
    );
    let run_dir = fresh("saved-command-cancel-capacity");
    let (status, _, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "6",
        "--run-dir",
        text(&run_dir),
        "--inject",
        "20:2,3:50",
        "--checkpoint-every",
        "0",
        "--controllers",
        "cpu",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let manifest = fs::read(run_dir.join("manifest.json")).expect("manifest");
    for flags in [
        vec![
            "--cancel-command",
            "1",
            "--cancel-command",
            "999",
            "--inject",
            "6:1,2:3",
        ],
        vec!["--cancel-command", "1", "--inject", "5:1,2:3"],
        vec!["--cancel-command", "1", "--edit-source", "6:999:1:0=0"],
        vec![
            "--cancel-command",
            "1",
            "--inject",
            "6:1,2:3",
            "--inject",
            "7:1,2:3",
        ],
    ] {
        let mut request = vec![
            "step",
            text(&run_dir),
            "--ticks",
            "0",
            "--controllers",
            "cpu",
        ];
        request.extend(flags);
        let (status, out, err) = flife(&request);
        assert_eq!(status, Some(2), "{request:?}: {err:?}");
        assert!(out.is_empty(), "preflight precedes start and all receipts");
        assert_eq!(
            fs::read(run_dir.join("manifest.json")).expect("unchanged"),
            manifest
        );
        let (status, listed, err) = flife(&["commands", text(&run_dir)]);
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(listed[0]["admitted"], 1);
        assert_eq!(listed[0]["outcomes"], 0);
        assert_eq!(listed[0]["commands"][0]["status"]["state"], "pending");
    }

    let (status, replaced, err) = flife(&[
        "step",
        text(&run_dir),
        "--ticks",
        "0",
        "--cancel-command",
        "1",
        "--inject",
        "6:1,2:3",
        "--checkpoint-every",
        "0",
        "--controllers",
        "cpu",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(one(&replaced, "command-accepted")["id"], 2);
    assert_eq!(
        one(&replaced, "command-accepted")["status"]["state"],
        "pending"
    );
    let cancelled_at = replaced
        .iter()
        .position(|row| row["record"] == "command-cancelled");
    let accepted_at = replaced
        .iter()
        .position(|row| row["record"] == "command-accepted");
    assert!(cancelled_at.expect("cancellation") < accepted_at.expect("replacement"));
    let (status, _, err) = flife(&[
        "resume",
        text(&run_dir),
        "--until",
        "8",
        "--controllers",
        "cpu",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let manifest = fs::read(run_dir.join("manifest.json")).expect("manifest");
    let (status, out, err) = flife(&[
        "step",
        text(&run_dir),
        "--ticks",
        "0",
        "--cancel-command",
        "2",
        "--controllers",
        "cpu",
    ]);
    assert_eq!(status, Some(2), "publication already won: {err:?}");
    assert!(out.is_empty());
    assert_eq!(
        fs::read(run_dir.join("manifest.json")).expect("unchanged"),
        manifest
    );
    let (status, listed, err) = flife(&["commands", text(&run_dir), "--id", "2"]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(listed[0]["commands"][0]["status"]["state"], "applied");
    assert_eq!(listed[0]["commands"][0]["status"]["tick"], 6);
    assert_eq!(listed[0]["commands"][0]["status"]["published"], 7);
}

/// Query and cancellation include inherited identities and a journal tail
/// beyond the newest restorable checkpoint, without changing the parent.
#[test]
fn saved_command_queries_replay_cancellations_and_keep_branch_history_separate() {
    let config = ecology("write-ahead-before-apply");
    let parent = fresh("saved-commands-parent");
    let branch = fresh("saved-commands-branch");
    let (status, _, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "6",
        "--run-dir",
        text(&parent),
        "--inject",
        "12:2,3:50",
        "--checkpoint-every",
        "0",
        "--controllers",
        "cpu",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let (status, founded, err) = flife(&[
        "branch",
        text(&parent),
        text(&branch),
        "--name",
        "cancelled-treatment",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let branch_session = one(&founded, "branch")["session"].clone();
    let (status, out, err) = flife(&[
        "resume",
        text(&branch),
        "--until",
        "9",
        "--cancel-command",
        "1",
        "--inject",
        "6:3,4:7",
        "--checkpoint-every",
        "0",
        "--controllers",
        "cpu",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(one(&out, "command-cancelled")["session"], branch_session);
    let newest = one(&out, "checkpoint")["sequence"]
        .as_u64()
        .expect("sequence");
    {
        let store = common::open_store(branch.join("store"), Durability::ProcessCrash)
            .expect("branch store");
        fs::write(
            store.manifest_path(newest),
            b"damaged cancellation checkpoint",
        )
        .expect("fault injection");
    }
    let manifest = fs::read(branch.join("manifest.json")).expect("manifest");
    let (status, queried, err) = flife(&["commands", text(&branch)]);
    assert_eq!(status, Some(0), "{err:?}");
    let listing = &queried[0];
    assert_eq!(listing["session"], branch_session);
    assert_eq!(listing["checkpoint"]["tick"], 6);
    assert_eq!(
        listing["tick"], 7,
        "replay reaches the last recorded publication"
    );
    assert_eq!(listing["skipped"].as_array().expect("skipped").len(), 1);
    assert_eq!(listing["admitted"], 2);
    assert_eq!(listing["outcomes"], 2);
    assert_eq!(listing["unfinished"], 0);
    assert_eq!(
        listing["commands"][0]["session"],
        flife_cli::RUN_SESSION.get()
    );
    assert_eq!(listing["commands"][0]["status"]["state"], "cancelled");
    assert_eq!(listing["commands"][0]["status"]["boundary"], 6);
    assert_eq!(listing["commands"][1]["session"], branch_session);
    assert_eq!(listing["commands"][1]["status"]["state"], "applied");
    assert_eq!(listing["commands"][1]["status"]["published"], 7);
    assert_eq!(
        fs::read(branch.join("manifest.json")).expect("unchanged"),
        manifest
    );

    let (status, parent_commands, err) = flife(&["commands", text(&parent), "--pending"]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(parent_commands[0]["outcomes"], 0);
    assert_eq!(
        parent_commands[0]["commands"][0]["status"]["state"],
        "pending"
    );
    let (status, current, err) = flife(&[
        "step",
        text(&branch),
        "--ticks",
        "0",
        "--cancel-command",
        "1",
        "--controllers",
        "cpu",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(one(&current, "resume")["checkpoint"]["tick"], 6);
    assert_eq!(one(&current, "resume")["tick"], 7);
    assert_eq!(one(&current, "start")["ticks"], 7);
    assert_eq!(
        one(&current, "end")["tick"],
        7,
        "zero steps resolve after journal replay"
    );
    assert_eq!(one(&current, "command-cancelled")["retry"], true);
    assert!(all(&current, "progress").is_empty());
    let (status, replayed, err) = flife(&[
        "resume",
        text(&branch),
        "--until",
        "9",
        "--cancel-command",
        "1",
        "--controllers",
        "cpu",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(one(&replayed, "resume")["tick"], 7);
    assert_eq!(one(&replayed, "command-cancelled")["retry"], true);
    assert_eq!(one(&replayed, "end")["digest"], one(&out, "end")["digest"]);
}

#[test]
fn field_removal_regions_resume_and_retry_without_reapplying_injection_or_removal() {
    let source = ecology("write-ahead-before-apply");
    let mut raw =
        flife_core::RunConfig::from_toml(&fs::read_to_string(source).expect("base configuration"))
            .expect("configuration");
    raw.model = "field-ecology-v2".into();
    // Keep nutrient depletion independent of the seeded sources' footprints.
    raw.field_initialization.energy_per_cell = 8.0;
    raw.v2 = Some(flife_core::V2Config {
        profile: "minimal".into(),
        enabled_features: vec!["dual-carrier-trails".into()],
        ..Default::default()
    });
    raw.population.initial_count = 4;
    raw.population.maximum_count = 64;
    raw.reproduction.maximum_attempt_rate_per_second = 0.0;
    let config = scratch().join("trail-resume.toml");
    write_whole(
        &config,
        &flife_core::validate(raw)
            .expect("dual-carrier world")
            .canonical_toml(),
    );
    let control = fresh("trail-uninterrupted");
    let kept = fresh("trail-resumed");
    let brushes = [
        "--inject-trail-region",
        "3:0.5,0.5:1:2:0=0.6,7=-0.8",
        "--inject-trail-region",
        "6:31.5,0.5:1:1.25:0=0",
        "--remove-field-region",
        "4:trail:0.5,0.5:1:1",
        "--remove-field-region",
        "5:nutrient:0.5,0.5:1:0.5",
    ];
    let run = |directory: &Path, ticks: &str| {
        let mut args = vec![
            "run",
            text(&config),
            "--ticks",
            ticks,
            "--run-dir",
            text(directory),
            "--controllers",
            "cpu",
            "--checkpoint-every",
            "0",
            "--checkpoint-durability",
            "process-crash",
        ];
        args.extend(brushes);
        let (status, out, err) = flife(&args);
        assert_eq!(status, Some(0), "{err:?}");
        out
    };
    let expected = run(&control, "8");
    let partial = run(&kept, "2");
    assert_eq!(one(&partial, "end")["tick"], 2);
    let mut retry = vec![
        "step",
        text(&kept),
        "--ticks",
        "0",
        "--controllers",
        "cpu",
        "--command-id-start",
        "1",
        "--checkpoint-every",
        "0",
        "--checkpoint-durability",
        "process-crash",
    ];
    retry.extend(brushes);
    let (status, retried, err) = flife(&retry);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(one(&retried, "end")["tick"], 2);
    let accepted = all(&retried, "command-accepted");
    assert_eq!(accepted.len(), 4);
    for command in accepted {
        assert_eq!(command["retry"], true);
    }
    let (status, resumed, err) = flife(&[
        "resume",
        text(&kept),
        "--until",
        "8",
        "--controllers",
        "cpu",
        "--checkpoint-every",
        "0",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(
        one(&resumed, "end")["digest"],
        one(&expected, "end")["digest"]
    );
    assert_eq!(
        checkpoint_at(&resumed, 8)["sha256"],
        checkpoint_at(&expected, 8)["sha256"]
    );
    let (status, applied_retry, err) = flife(&retry);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(one(&applied_retry, "end")["tick"], 8);
    assert_eq!(
        one(&applied_retry, "end")["digest"],
        one(&expected, "end")["digest"]
    );
    let accepted = all(&applied_retry, "command-accepted");
    assert_eq!(accepted.len(), 4);
    assert!(accepted.iter().all(|command| command["retry"] == true));
    let (status, history, err) = flife(&["commands", text(&kept)]);
    assert_eq!(status, Some(0), "{err:?}");
    let commands = history[0]["commands"].as_array().expect("commands");
    assert_eq!(commands.len(), 4);
    for (command, tick) in commands[..2].iter().zip([3, 6]) {
        assert_eq!(command["intervention"]["kind"], "inject-trail-region");
        assert_eq!(
            command["intervention"]["direction"]
                .as_array()
                .expect("channels")
                .len(),
            8
        );
        assert_eq!(command["status"]["state"], "applied");
        assert_eq!(command["status"]["tick"], tick);
    }
    for (command, (carrier, fraction, tick)) in commands[2..]
        .iter()
        .zip([("trail", 1.0, 4), ("nutrient", 0.5, 5)])
    {
        assert_eq!(command["intervention"]["kind"], "remove-field-region");
        assert_eq!(command["intervention"]["carrier"], carrier);
        assert_eq!(command["intervention"]["fraction"], fraction);
        assert_eq!(command["status"]["state"], "applied");
        assert_eq!(command["status"]["tick"], tick);
        assert!(
            command["status"]["applied"]
                .as_f64()
                .expect("removed energy")
                > 0.0
        );
    }
}
