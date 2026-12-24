//! `flife render --run-dir` (plan §13.8's checkpoint replay export; FL-023,
//! G10): a run directory rendered from the state `flife resume` continues
//! it from, or an earlier requested tick, with commands applying at their
//! recorded boundaries and nothing written to it.
//!
//! - A branch with a brush renders from its own founding checkpoint to the
//!   world `flife resume` of the same branch reaches, frame by frame at the
//!   ticks asked for; its control renders to another world, the parent's.
//! - A write-ahead run whose newest checkpoint is damaged renders from the
//!   one before, its journal replayed past it, to the world the run never
//!   interrupted reaches.
//! - Historical intervals reproduce exact PNGs and absolute camera ticks;
//!   source and area commands replay from later checkpoint books or the WAL.
//! - A run another process holds, a directory holding no run, and a video
//!   without an encoder are refused before any frame, and the directory is
//!   left as it was.

#![cfg(unix)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers: a failure in one is a test failure"
)]

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use flife_cli::{ControllerChoice, RenderOptions, RenderRecord, Style, render_run, render_run_at};
use flife_core::canonical::Sha256Digest;
use flife_runtime::Journal as _;
use flife_store::{CommandJournal, Durability};
use serde_json::{Value, json};

const PLAN: &str = include_str!("../../../COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md");

/// The ticks every run here reaches.
const HORIZON: u64 = 240;

/// Energy brushes at ticks 3, 66, 150 and 230: commands 1 to 4.
const INJECTIONS: [&str; 4] = ["3:5,6:2.0", "66:9,2:3.0", "150:20,11:4.0", "230:1,30:1.0"];

/// Where the parent stops, and the checkpoint the branches start from.
const PARENT_TICKS: u64 = 120;
const FORK: u64 = 112;

/// The intervention branch's brush.
const BRUSH: &str = "130:9,2:30.0";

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

/// FL-037's 32 × 32 ecology of 48 founders, with `durability`, written to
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
    let path = scratch().join(format!("ecology-{durability}.toml"));
    write_whole(&path, &text);
    path
}

/// Write `text` to `path` through a uniquely named temporary file renamed
/// into place: tests run in parallel and write the same configurations.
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
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("flife-render-run");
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

fn text(path: &Path) -> &str {
    path.to_str().expect("UTF-8")
}

fn lines(bytes: &[u8]) -> Vec<Value> {
    String::from_utf8_lossy(bytes)
        .lines()
        .map(|line| serde_json::from_str(line).expect("each line is one JSON record"))
        .collect()
}

/// Run `flife` to completion with `path` as its `PATH` (inherited when
/// `None`): its status, stdout records and stderr records.
fn flife_on(args: &[&str], path: Option<&str>) -> (Option<i32>, Vec<Value>, Vec<Value>) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_flife"));
    command.args(args);
    if let Some(path) = path {
        command.env("PATH", path);
    }
    let output = common::output(&mut command);
    (
        output.status.code(),
        lines(&output.stdout),
        lines(&output.stderr),
    )
}

fn flife(args: &[&str]) -> (Option<i32>, Vec<Value>, Vec<Value>) {
    flife_on(args, None)
}

/// `flife run` of `config` to `ticks` in `run_dir` with [`INJECTIONS`],
/// checkpointing every 7 ticks: its records.
fn run(config: &Path, run_dir: &Path, ticks: u64) -> Vec<Value> {
    let ticks = ticks.to_string();
    let mut args = vec![
        "run",
        text(config),
        "--ticks",
        &ticks,
        "--every",
        "0",
        "--run-dir",
        text(run_dir),
        "--checkpoint-every",
        "7",
        "--checkpoint-durability",
        "process-crash",
    ];
    for injection in INJECTIONS {
        args.extend(["--inject", injection]);
    }
    let (status, out, err) = flife(&args);
    assert_eq!(status, Some(0), "{err:?}");
    out
}

/// `flife resume` of `run_dir` to `until`: its records.
fn resume(run_dir: &Path, until: u64) -> Vec<Value> {
    let (status, out, err) = flife(&[
        "resume",
        text(run_dir),
        "--until",
        &until.to_string(),
        "--every",
        "0",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    out
}

/// `flife branch` of `parent` at `at` into `run_dir` with `extra` flags.
fn branch(parent: &Path, run_dir: &Path, at: u64, extra: &[&str]) {
    let at = at.to_string();
    let mut args = vec![
        "branch",
        text(parent),
        text(run_dir),
        "--at",
        &at,
        "--checkpoint-durability",
        "process-crash",
    ];
    args.extend(extra);
    let (status, out, err) = flife(&args);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(out.len(), 1, "{out:?}");
}

/// `flife render --run-dir run_dir` of `ticks` ticks, a 48 × 48 frame every
/// `every` into `out`, with `extra` flags.
fn render_args(run_dir: &Path, out: &Path, ticks: u64, every: u64) -> Vec<String> {
    [
        "render",
        "--run-dir",
        text(run_dir),
        "--ticks",
        &ticks.to_string(),
        "--every",
        &every.to_string(),
        "--width",
        "48",
        "--height",
        "48",
        "--out",
        text(out),
    ]
    .map(str::to_owned)
    .to_vec()
}

fn strs(args: &[String]) -> Vec<&str> {
    args.iter().map(String::as_str).collect()
}

/// The one record of `kind`.
fn one<'a>(records: &'a [Value], kind: &str) -> &'a Value {
    let found: Vec<&Value> = records
        .iter()
        .filter(|record| record["record"] == kind)
        .collect();
    assert_eq!(found.len(), 1, "one {kind} record in {records:?}");
    found[0]
}

/// The committed digest a run or resume reached, checking it reached `tick`.
fn reached(records: &[Value], tick: u64) -> Value {
    let end = one(records, "end");
    assert_eq!(end["stop"]["end"], "reached", "{end}");
    assert_eq!(end["tick"], tick);
    end["digest"].clone()
}

/// Every file under `dir` by its path relative to it, with its contents'
/// digest.
fn files(dir: &Path) -> BTreeMap<String, Sha256Digest> {
    let mut found = BTreeMap::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry in fs::read_dir(&next).expect("lists the directory") {
            let path = entry.expect("an entry").path();
            if path.is_dir() {
                pending.push(path);
            } else {
                let name = path
                    .strip_prefix(dir)
                    .expect("under the directory")
                    .display()
                    .to_string();
                let bytes = fs::read(&path).expect("reads the file");
                found.insert(name, Sha256Digest::of(&bytes));
            }
        }
    }
    found
}

/// What `run_dir` holds: every file but the catalog's by its bytes, and the
/// catalog by its contents: its run, the run's journal and lineage, and the
/// checkpoints it indexes. Opening a catalog, as every reader of a run does,
/// lets FrankenSQLite rewrite the log files beside it; its contents do not
/// change.
fn held(run_dir: &Path) -> (BTreeMap<String, Sha256Digest>, String) {
    let files = files(run_dir)
        .into_iter()
        .filter(|(name, _)| !name.starts_with("catalog.db"))
        .collect();
    let mut catalog = CommandJournal::open(&run_dir.join("catalog.db")).expect("the catalog opens");
    let runs = catalog.runs().expect("its runs");
    let [(session, revision)] = runs[..] else {
        panic!("one run: {runs:?}");
    };
    let journal = catalog.open_run(session, revision).expect("its journal");
    let lineage = catalog.lineage().expect("its lineage");
    let checkpoints = catalog.checkpoints().expect("its checkpoints");
    (
        files,
        format!("{runs:?} {journal:?} {lineage:?} {checkpoints:?}"),
    )
}

/// The frame records' ticks, each frame checked to be a 48 × 48 PNG.
fn frame_ticks(records: &[Value]) -> Vec<u64> {
    records
        .iter()
        .filter(|record| record["record"] == "frame")
        .map(|record| {
            let png = fs::read(record["path"].as_str().expect("a path")).expect("the frame");
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
            assert_eq!(&png[16..24], &[0, 0, 0, 48, 0, 0, 0, 48]);
            record["tick"].as_u64().expect("a tick")
        })
        .collect()
}

/// A branch with a brush renders from its own founding checkpoint, the
/// brush and the inherited injections applying at their ticks, to the world
/// `flife resume` of the branch reaches; the control branch renders to the
/// parent's. Nothing is written to either directory, and a render after
/// the branch is resumed starts where the resume stopped.
#[test]
fn a_branch_renders_to_the_world_its_resume_reaches_and_is_left_as_it_was() {
    let config = ecology("volatile-in-memory");
    let parent = fresh("parent");
    run(&config, &parent, PARENT_TICKS);
    let control = fresh("control");
    branch(&parent, &control, FORK, &[]);
    let treated = fresh("treated");
    branch(&parent, &treated, FORK, &["--inject", BRUSH]);

    let mut rendered = BTreeMap::new();
    for (name, dir) in [("control", &control), ("treated", &treated)] {
        let before = held(dir);
        let frames = fresh(&format!("{name}-frames"));
        let (status, out, err) = flife(&strs(&render_args(dir, &frames, HORIZON - FORK, 32)));
        assert_eq!(status, Some(0), "{err:?}");
        assert_eq!(held(dir), before, "{name}: nothing is written to the run");
        let start = one(&out, "start");
        let from = &start["run"];
        assert_eq!(from["run_dir"], text(dir));
        assert_eq!(from["checkpoint"]["tick"], FORK, "{from}");
        assert_eq!(from["skipped"], json!([]));
        assert_eq!(from["journal"], Value::Null, "a volatile run");
        assert_eq!(from["tick"], FORK);
        assert!(
            from.get("requested_at").is_none(),
            "the latest record stays compatible"
        );
        assert!(from.get("history_checkpoint").is_none());
        assert_eq!(frame_ticks(&out), [112, 144, 176, 208, 240]);
        let end = one(&out, "end");
        assert_eq!((&end["frames"], &end["tick"]), (&json!(5), &json!(HORIZON)));
        rendered.insert(name, (from.clone(), end["digest"].clone()));
    }
    let (control_from, control_digest) = &rendered["control"];
    let (treated_from, treated_digest) = &rendered["treated"];
    // The parent's two injections still due at the fork, and the brush.
    assert_eq!(control_from["pending"], 2);
    assert_eq!(treated_from["pending"], 3);
    assert_eq!(
        control_from["digest"], treated_from["digest"],
        "the same world at the fork"
    );
    assert_ne!(control_digest, treated_digest, "the brush applied");

    // The render reaches the world resume reaches, branch by branch; the
    // control's is the parent's.
    assert_eq!(
        *treated_digest,
        reached(&resume(&treated, HORIZON), HORIZON)
    );
    assert_eq!(
        *control_digest,
        reached(&resume(&control, HORIZON), HORIZON)
    );
    assert_eq!(*control_digest, reached(&resume(&parent, HORIZON), HORIZON));

    // Resumed, the branch renders from where the resume stopped: a single
    // frame of the same world, and nothing pending.
    let frames = fresh("treated-after-resume");
    let (status, out, err) = flife(&strs(&render_args(&treated, &frames, 0, 1)));
    assert_eq!(status, Some(0), "{err:?}");
    let from = &one(&out, "start")["run"];
    assert_eq!(
        (&from["tick"], &from["pending"]),
        (&json!(HORIZON), &json!(0))
    );
    assert_eq!(frame_ticks(&out), [HORIZON]);
    assert_eq!(one(&out, "end")["digest"], *treated_digest);

    // The same branch can be rendered again from its historical fork after
    // it has been resumed. Its later checkpoint supplies the command history.
    let before = held(&treated);
    let historical_frames = fresh("treated-historical");
    let mut args = render_args(&treated, &historical_frames, HORIZON - FORK, 64);
    args.extend(["--at".to_owned(), FORK.to_string()]);
    let (status, historical, err) = flife(&strs(&args));
    assert_eq!(status, Some(0), "{err:?}");
    let from = &one(&historical, "start")["run"];
    assert_eq!(from["requested_at"], FORK);
    assert_eq!(from["checkpoint"]["tick"], FORK);
    assert_eq!(from["history_checkpoint"]["tick"], HORIZON);
    assert_eq!(frame_ticks(&historical), [112, 176, 240]);
    assert_eq!(one(&historical, "end")["digest"], *treated_digest);
    assert_eq!(held(&treated), before);

    // A branch has no state before its founding checkpoint to reconstruct.
    let refused_frames = fresh("treated-before-fork");
    let mut args = render_args(&treated, &refused_frames, 0, 1);
    args.extend(["--at".to_owned(), (FORK - 1).to_string()]);
    let (status, out, err) = flife(&strs(&args));
    assert_eq!(status, Some(1), "{out:?} {err:?}");
    assert!(out.is_empty(), "{out:?}");
    assert_eq!(err.len(), 1, "{err:?}");
    assert_eq!(err[0]["kind"], "state-conflict", "{err:?}");
    assert!(
        !refused_frames.exists(),
        "refusal creates no output directory"
    );
    assert_eq!(held(&treated), before);
}

/// A restored world draws the pixels the uninterrupted one does: the frame
/// of a run's newest checkpoint is byte for byte the frame a render of its
/// configuration draws at that tick, though that view was built at the
/// founding and this one at the checkpoint.
#[test]
fn a_restored_world_draws_the_frame_its_uninterrupted_render_draws() {
    let config = ecology("volatile-in-memory");
    let run_dir = fresh("plain");
    let (status, _, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "40",
        "--every",
        "0",
        "--run-dir",
        text(&run_dir),
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let restored = fresh("plain-restored");
    let (status, from_run, err) = flife(&strs(&render_args(&run_dir, &restored, 0, 1)));
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(frame_ticks(&from_run), [40]);
    let founded = fresh("plain-founded");
    let (status, from_config, err) = flife(&[
        "render",
        text(&config),
        "--ticks",
        "40",
        "--every",
        "40",
        "--width",
        "48",
        "--height",
        "48",
        "--out",
        text(&founded),
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(frame_ticks(&from_config), [0, 40]);
    assert_eq!(
        one(&from_run, "end")["digest"],
        one(&from_config, "end")["digest"]
    );
    let frame = |path: PathBuf| fs::read(path).expect("the frame");
    assert!(
        frame(restored.join("frame-000000.png")) == frame(founded.join("frame-000001.png")),
        "the same pixels"
    );
}

/// An earlier interval starts at the exact committed tick, with the same
/// pixels and camera as the uninterrupted render at each absolute tick.
#[test]
fn an_earlier_interval_draws_the_same_frames_at_the_same_absolute_camera_ticks() {
    let config = ecology("volatile-in-memory");
    let run_dir = fresh("historical-plain");
    let (status, run, err) = flife(&[
        "run",
        text(&config),
        "--ticks",
        "40",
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
    let reference_digest = reached(&run, 40);
    let before = held(&run_dir);
    let camera = scratch().join("historical-camera.json");
    write_whole(
        &camera,
        r#"{"keys":[{"tick":0,"center":[16,16],"zoom":1},{"tick":40,"center":[20,12],"zoom":2}]}"#,
    );
    let earlier = fresh("historical-plain-frames");
    let mut args = render_args(&run_dir, &earlier, 16, 8);
    args.extend(
        [
            "--recording",
            "--at",
            "24",
            "--camera",
            text(&camera),
            "--look",
            "raw",
            "--no-field",
        ]
        .map(str::to_owned),
    );
    let (status, historical, err) = flife(&strs(&args));
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(frame_ticks(&historical), [24, 32, 40]);
    let start = &one(&historical, "start")["run"];
    assert_eq!(start["requested_at"], 24);
    assert_eq!(start["checkpoint"]["tick"], 21);
    assert_eq!(start["history_checkpoint"]["tick"], 40);
    assert_eq!(start["tick"], 24);
    assert_eq!(start["journal"], Value::Null);
    assert_eq!(one(&historical, "end")["digest"], reference_digest);

    let founded = fresh("historical-plain-reference");
    let (status, uninterrupted, err) = flife(&[
        "render",
        text(&config),
        "--ticks",
        "40",
        "--every",
        "8",
        "--width",
        "48",
        "--height",
        "48",
        "--out",
        text(&founded),
        "--camera",
        text(&camera),
        "--look",
        "raw",
        "--no-field",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(frame_ticks(&uninterrupted), [0, 8, 16, 24, 32, 40]);
    assert_eq!(one(&uninterrupted, "end")["digest"], reference_digest);
    let historical_frames: Vec<_> = historical
        .iter()
        .filter(|record| record["record"] == "frame")
        .collect();
    let manifest_path = earlier.join("manifest.json");
    let bytes = fs::read(&manifest_path).expect("finished recording");
    let recording: Value = serde_json::from_slice(&bytes).expect("portable manifest");
    assert_eq!(recording["schema"], "frankenlife.render-recording.v1");
    assert_eq!(recording["mode"], "simulation-time");
    assert_eq!(recording["run"], *start);
    assert_eq!(recording["end_tick"], 40);
    assert_eq!(recording["digest"], reference_digest);
    assert_eq!(recording["frames"].as_array().expect("frames").len(), 3);
    for (i, frame) in historical_frames.iter().enumerate() {
        let row = &recording["frames"][i];
        assert_eq!(row["tick"], frame["tick"]);
        assert_eq!(row["camera_center"], frame["view"]["center"]);
        assert_eq!(row["camera_zoom"], frame["view"]["zoom"]);
        assert_eq!(row["wall_seconds"].as_f64(), Some(i as f64 / 30.0));
        assert_eq!(
            row["sim_seconds"].as_f64(),
            Some((24 + 8 * i) as f64 / 128.0)
        );
        assert_eq!(row["file"], format!("recording-{i:06}.png"));
        let png = fs::read(earlier.join(row["file"].as_str().expect("filename"))).expect("PNG");
        assert_eq!(row["sha256"], Sha256Digest::of(&png).to_hex());
    }
    // A second export cannot invalidate a published recording.
    let (status, _, _) = flife(&strs(&args));
    assert_eq!(status, Some(1));
    let mut regular = render_args(&run_dir, &earlier, 0, 1);
    regular.extend(["--look".to_owned(), "glow".to_owned()]);
    let (status, _, err) = flife(&strs(&regular));
    assert_eq!(status, Some(0), "{err:?}");
    let first = &recording["frames"][0];
    let png = fs::read(earlier.join("recording-000000.png")).expect("preserved PNG");
    assert_eq!(first["sha256"], Sha256Digest::of(&png).to_hex());
    assert_eq!(fs::read(manifest_path).expect("original manifest"), bytes);
    assert!(!founded.join("manifest.json").exists());
    let reference_frames: Vec<_> = uninterrupted
        .iter()
        .filter(|record| {
            record["record"] == "frame" && record["tick"].as_u64().is_some_and(|tick| tick >= 24)
        })
        .collect();
    for (historical, reference) in historical_frames.iter().zip(reference_frames) {
        assert_eq!(
            historical["view"], reference["view"],
            "absolute camera tick"
        );
        let read = |frame: &Value| {
            fs::read(frame["path"].as_str().expect("a frame path")).expect("the PNG")
        };
        assert!(
            read(historical) == read(reference),
            "the same pixels at tick {}",
            historical["tick"]
        );
    }
    assert_eq!(
        held(&run_dir),
        before,
        "historical export does not alter the run"
    );
}

/// Restoring an earlier checkpoint must retain later command history and
/// replay it during the interval, without first jumping to its last outcome.
#[test]
fn historical_intervals_replay_recorded_region_and_source_edits_in_both_durability_modes() {
    for durability in ["volatile-in-memory", "write-ahead-before-apply"] {
        let config = ecology(durability);
        let run_dir = fresh(&format!("historical-commands-{durability}"));
        let (status, run, err) = flife(&[
            "run",
            text(&config),
            "--ticks",
            "40",
            "--every",
            "0",
            "--run-dir",
            text(&run_dir),
            "--checkpoint-every",
            "7",
            "--checkpoint-durability",
            "process-crash",
            "--inject",
            "3:5,6:2.0",
            "--inject",
            "23:1,1:4.0",
            "--inject-region",
            "24:1,31:3:20",
            "--inject-material-region",
            "28:30,2:4:15:0=0.6,31=-0.8",
            "--edit-source",
            "32:0:0:0=0",
        ]);
        assert_eq!(status, Some(0), "{durability}: {err:?}");
        let reference = reached(&run, 40);
        let before = held(&run_dir);
        let mut records = Vec::new();
        let mut released = None;
        let output = fresh(&format!("historical-commands-frames-{durability}"));
        let export = RenderOptions {
            recording: true,
            ..options(output.clone(), 16, 8)
        };
        render_run_at(&run_dir, 24, &export, |record| {
            if released.is_none() && matches!(record, RenderRecord::Frame { .. }) {
                released = Some(
                    common::open_store(run_dir.join("store"), Durability::ProcessCrash)
                        .map(drop)
                        .map_err(|error| error.to_string()),
                );
            }
            records.push(record.clone());
        })
        .expect("renders the earlier interval");
        assert_eq!(
            released,
            Some(Ok(())),
            "the store is released before frames"
        );
        let Some(RenderRecord::Start {
            run: Some(from), ..
        }) = records.first()
        else {
            panic!("a start record: {records:?}");
        };
        assert_eq!(from.requested_at, Some(24));
        assert_eq!(from.tick, 24, "the journal must not advance to its tip");
        assert_eq!(from.checkpoint.map(|at| at.tick), Some(21));
        assert_eq!(from.pending, 3, "all three commands are still due");
        if durability == "volatile-in-memory" {
            assert_eq!(from.history_checkpoint.map(|at| at.tick), Some(40));
            assert!(from.journal.is_none());
        } else {
            assert!(from.history_checkpoint.is_none());
            let marks = from.journal.expect("a write-ahead journal");
            assert_eq!((marks.admitted, marks.outcomes), (5, 5));
        }
        let records: Vec<_> = records
            .iter()
            .map(|record| serde_json::to_value(record).expect("serializable record"))
            .collect();
        assert_eq!(frame_ticks(&records), [24, 32, 40]);
        assert_eq!(one(&records, "end")["digest"], reference);
        let manifest: Value = serde_json::from_slice(
            &fs::read(output.join("manifest.json")).expect("completed recording"),
        )
        .expect("recording manifest");
        let applied = manifest["applied"].as_array().expect("publication history");
        assert_eq!(
            applied
                .iter()
                .map(|row| (
                    row["tick"].as_u64(),
                    row["published"].as_u64(),
                    row["intervention"]["kind"].as_str()
                ))
                .collect::<Vec<_>>(),
            [
                (Some(23), Some(24), Some("inject-energy")),
                (Some(24), Some(25), Some("inject-energy-region")),
                (Some(28), Some(29), Some("inject-material-region")),
                (Some(32), Some(33), Some("edit-source")),
            ],
        );
        // The command carries the requested amount. The outcome records the
        // change the F32 field actually retained, including rounding.
        assert_eq!(applied[0]["intervention"]["amount"], 4.0);
        let saved = flife_cli::commands(&run_dir, &flife_cli::CommandsOptions::default())
            .expect("authoritative saved command history");
        for row in applied {
            let command = saved
                .commands
                .iter()
                .find(|command| row["command"].as_str() == Some(command.id.to_string().as_str()))
                .expect("original command");
            assert_eq!(row["session"], command.session.to_string());
            assert_eq!(row["content_sha256"], command.content_sha256);
            let flife_cli::CommandState::Applied {
                applied,
                cursor,
                epoch,
                ..
            } = &command.status
            else {
                panic!("a published command must have an applied outcome");
            };
            assert_eq!(
                row["energy"].as_f64().map(f64::to_bits),
                Some(applied.to_bits())
            );
            assert_eq!(row["cursor"], cursor.to_string());
            assert_eq!(row["epoch"], epoch.to_string());
        }
        assert_eq!(held(&run_dir), before, "{durability}: nothing is written");
    }
}

/// The options [`render_run`] is called with here: 48 × 48 frames every
/// `every` ticks into `out`, on the CPU controllers.
fn options(out: PathBuf, ticks: u64, every: u64) -> RenderOptions {
    RenderOptions {
        ticks,
        every,
        size: [48, 48],
        out,
        cpu_workers: NonZeroUsize::new(2),
        controllers: ControllerChoice::Cpu,
        render_threads: NonZeroUsize::MIN,
        video: None,
        recording: false,
        fps: 30,
        style: Style::default(),
        camera: None,
    }
}

/// A write-ahead run whose newest checkpoint is damaged renders from the one
/// before with its journal replayed past it, as `flife resume` recovers it,
/// to the world the uninterrupted run reaches.
#[test]
fn a_write_ahead_run_renders_past_its_checkpoint_through_its_journal() {
    let config = ecology("write-ahead-before-apply");
    let uninterrupted = fresh("uninterrupted");
    let reference = reached(&run(&config, &uninterrupted, HORIZON), HORIZON);

    let damaged = fresh("damaged-newest");
    let out = run(&config, &damaged, 152);
    let newest = out
        .iter()
        .find(|record| record["record"] == "checkpoint" && record["tick"] == 152)
        .and_then(|record| record["sequence"].as_u64())
        .expect("a checkpoint at 152");
    {
        let store = common::open_store(damaged.join("store"), Durability::ProcessCrash)
            .expect("the store opens");
        fs::write(store.manifest_path(newest), b"damaged").expect("damages the manifest");
    }
    let before = held(&damaged);

    let mut records = Vec::new();
    render_run(&damaged, &options(fresh("damaged-first"), 0, 1), |record| {
        records.push(record.clone());
    })
    .expect("renders the first frame");
    let Some(RenderRecord::Start {
        run: Some(from), ..
    }) = records.first()
    else {
        panic!("a start record with the run: {records:?}");
    };
    assert_eq!(from.checkpoint.map(|at| at.tick), Some(147));
    assert_eq!(from.skipped.len(), 1, "{from:?}");
    assert_eq!(from.skipped[0].sequence, newest);
    let journal = from.journal.expect("a write-ahead run's journal");
    assert_eq!((journal.admitted, journal.outcomes), (4, 3));
    // The journaled outcome of command 3, at tick 150, is replayed.
    assert!(from.tick > 150, "{from:?}");
    assert_eq!(from.pending, 1, "command 4, due at 230");
    let start = from.tick;

    let mut records = Vec::new();
    let mut released = None;
    render_run(
        &damaged,
        &options(fresh("damaged-frames"), HORIZON - start, 16),
        |record| {
            // The store is released before the first frame: another
            // writer can open it while the render runs.
            if released.is_none() && matches!(record, RenderRecord::Frame { .. }) {
                released = Some(
                    common::open_store(damaged.join("store"), Durability::ProcessCrash)
                        .map(drop)
                        .map_err(|error| error.to_string()),
                );
            }
            records.push(record.clone());
        },
    )
    .expect("renders");
    assert_eq!(released, Some(Ok(())), "the store is released");
    let Some(RenderRecord::End { tick, digest, .. }) = records.last() else {
        panic!("an end record: {records:?}");
    };
    assert_eq!(*tick, HORIZON);
    assert_eq!(json!(digest), reference);
    assert_eq!(held(&damaged), before, "nothing is written to the run");
}

/// A run another process holds, a directory holding no run, both a
/// configuration and a run directory, and a video with no encoder are
/// refused before any frame or record, and the run is left as it was.
#[test]
fn what_cannot_be_rendered_is_refused_before_the_first_frame() {
    let config = ecology("volatile-in-memory");
    let run_dir = fresh("refused");
    run(&config, &run_dir, 10);
    let before = held(&run_dir);

    let frames = fresh("refused-frames");
    let args = render_args(&run_dir, &frames, 4, 1);
    {
        let _held = common::open_store(run_dir.join("store"), Durability::ProcessCrash)
            .expect("the store opens");
        let (status, out, err) = flife(&strs(&args));
        assert_eq!(status, Some(1), "{out:?} {err:?}");
        assert!(out.is_empty(), "{out:?}");
        assert_eq!(err[0]["kind"], "state-conflict", "{err:?}");
        assert!(
            err[0]["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains("another writer holds")),
            "{err:?}"
        );
    }

    // Without ffmpeg on the PATH, a video is refused before the run is read.
    let mut video = args.clone();
    video.extend([
        "--video".to_owned(),
        text(&scratch().join("refused.mp4")).to_owned(),
    ]);
    let (status, out, err) = flife_on(&strs(&video), Some(""));
    assert_eq!(status, Some(1), "{out:?} {err:?}");
    assert!(out.is_empty(), "{out:?}");
    assert_eq!(err[0]["kind"], "missing-capability", "{err:?}");

    let empty = fresh("refused-empty");
    fs::create_dir_all(&empty).expect("creates a directory");
    let (status, out, err) = flife(&strs(&render_args(&empty, &frames, 4, 1)));
    assert_eq!(status, Some(2), "{out:?} {err:?}");
    assert!(out.is_empty(), "{out:?}");
    assert_eq!(err.len(), 1, "{err:?}");

    // Clap's usage error, in text.
    let both = common::output(Command::new(env!("CARGO_BIN_EXE_flife")).args([
        "render",
        text(&config),
        "--run-dir",
        text(&run_dir),
        "--out",
        text(&frames),
    ]));
    assert_eq!(both.status.code(), Some(2), "a usage error");
    assert!(both.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&both.stderr).contains("cannot be used with"),
        "{}",
        String::from_utf8_lossy(&both.stderr)
    );

    assert!(!frames.exists(), "no frame directory");
    assert_eq!(held(&run_dir), before, "the run is left as it was");

    // Released, the same render runs.
    let (status, out, err) = flife(&strs(&args));
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(frame_ticks(&out), [10, 11, 12, 13, 14]);
    assert_eq!(held(&run_dir), before);
}
