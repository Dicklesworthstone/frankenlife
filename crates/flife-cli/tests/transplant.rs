//! FL-042 evidence (plan §14.5): a discovery's local package grafted into
//! a founded host through the `flife` binary, as a run that resumes.
//!
//! - The record and `transplant.json` agree, and agree with this file's own
//!   oracle: the whole-cell offset and the centre it puts the disk at, the
//!   session, the organisms and lineages the package declares, the
//!   endowment, and the holdings identity (the host's, less what was
//!   displaced, plus the endowment).
//! - The founding checkpoint holds the grafted world: `flife inspect` at
//!   tick 0 reads the host's founders outside the disk and the package's
//!   organisms as new founders, placed by the oracle, with their energy.
//! - It resumes from that checkpoint, not from its configuration's founding
//!   world, and reproducibly: straight through and in two legs alike.
//! - With no checkpoint that restores, it is refused: it has no founding
//!   world to fall back to.
//! - Refusals write nothing.
//! - Its memory is admitted as a run's is, with the package as a term of
//!   its own (FL-043): a budget of exactly the terms' sum is admitted, and
//!   one byte fewer refused.

#![cfg(unix)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers: a failure in one is a test failure"
)]

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use flife_cli::{
    CHECKPOINT_FIXED_BYTES, GraftContents, RESERVE_BYTES, found, read_package, restore_checkpoint,
    transplant_session, transplant_session_with_contents,
};
use flife_core::ValidatedConfig;
use flife_core::canonical::Sha256Digest;
use flife_core::checkpoint::{CHECKPOINT_PAGE_BYTES, CheckpointManifest, ChunkFamily};
use flife_engine::NumericalProfile;
use flife_store::Durability;
use serde_json::Value;

const PLAN: &str = include_str!("../../../COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md");

/// The source run's tick, the discovery's checkpoint.
const SOURCE_TICKS: u64 = 60;

/// The discovered region.
const REGION: &str = "16,16,6";

/// Where the transplant puts the disk's centre: snapped to whole cells,
/// 8 cells west and 9 north of the source's (16, 16).
const AT: [f64; 2] = [8.3, 24.6];

/// The world's side, in world units: one field cell a unit.
const SIDE: f64 = 32.0;

/// Appendix A with `extra` overrides; an empty section names a top-level
/// key.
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
        let first = if section.is_empty() {
            0
        } else {
            let header = format!("[{section}]");
            lines
                .iter()
                .position(|line| line.trim() == header)
                .expect("a section")
                + 1
        };
        let line = lines[first..]
            .iter()
            .take_while(|line| !line.starts_with('['))
            .position(|line| line.split('=').next().map(str::trim) == Some(key))
            .map(|offset| first + offset)
            .expect("a key");
        lines[line] = format!("{key} = {value}");
    }
    lines.join("\n")
}

/// FL-037's 32 × 32 ecology of 48 founders with `extra` overrides, written
/// to `name`: its path and its validated configuration.
fn ecology(name: &str, extra: &[(&str, &str, &str)]) -> (PathBuf, ValidatedConfig) {
    let mut overrides = vec![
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
            "\"write-ahead-before-apply\"",
        ),
    ];
    overrides.extend_from_slice(extra);
    let text = appendix_a(&overrides);
    let config = ValidatedConfig::from_toml(&text).expect("a valid configuration");
    let path = scratch().join(name);
    write_whole(&path, &text);
    (path, config)
}

/// The host: the ecology founded from another seed.
fn host() -> (PathBuf, ValidatedConfig) {
    ecology("host.toml", &[("", "seed", "7")])
}

/// Write `text` to `path` through a uniquely named temporary file renamed
/// into place, so a `flife` another test starts never reads it truncated.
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
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("flife-transplant");
    fs::create_dir_all(&path).expect("creates the scratch directory");
    path
}

/// A directory path that does not exist yet.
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

/// The one record of `kind`.
fn one<'a>(records: &'a [Value], kind: &str) -> &'a Value {
    let found: Vec<&Value> = records
        .iter()
        .filter(|record| record["record"] == kind)
        .collect();
    assert_eq!(found.len(), 1, "one {kind} record in {records:?}");
    found[0]
}

fn copy_tree(from: &Path, to: &Path) {
    fs::create_dir_all(to).expect("creates the copy");
    for entry in fs::read_dir(from).expect("lists") {
        let entry = entry.expect("an entry");
        let target = to.join(entry.file_name());
        if entry.file_type().expect("a type").is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).expect("copies");
        }
    }
}

/// The package a discovery of [`REGION`] at [`SOURCE_TICKS`] holds, made
/// once.
fn package() -> &'static PathBuf {
    static PACKAGE: OnceLock<PathBuf> = OnceLock::new();
    PACKAGE.get_or_init(|| {
        let (config, _) = ecology("source.toml", &[]);
        let run_dir = fresh("source");
        let ticks = SOURCE_TICKS.to_string();
        let (status, _, err) = flife(&[
            "run",
            text(&config),
            "--ticks",
            &ticks,
            "--every",
            "0",
            "--run-dir",
            text(&run_dir),
            "--checkpoint-every",
            "10",
            "--checkpoint-durability",
            "process-crash",
        ]);
        assert_eq!(status, Some(0), "{err:?}");
        let bundle = fresh("bundle");
        let (status, _, err) = flife(&[
            "discover",
            text(&run_dir),
            text(&bundle),
            "--at",
            &ticks,
            "--region",
            REGION,
            "--no-world",
            "--width",
            "64",
            "--height",
            "36",
            "--render-threads",
            "2",
            "--checkpoint-durability",
            "process-crash",
        ]);
        assert_eq!(status, Some(0), "{err:?}");
        bundle.join("package")
    })
}

/// `flife transplant` of [`package`] into a host of `config` at `at`, named
/// `name`, into `run_dir`.
fn transplant(
    config: &Path,
    run_dir: &Path,
    at: &str,
    name: &str,
) -> (Option<i32>, Vec<Value>, Vec<Value>) {
    flife(&[
        "transplant",
        text(package()),
        text(run_dir),
        "--config",
        text(config),
        "--at",
        at,
        "--name",
        name,
        "--checkpoint-durability",
        "process-crash",
    ])
}

fn transplant_contents(
    config: &Path,
    run_dir: &Path,
    at: &str,
    name: &str,
    contents: &str,
) -> (Option<i32>, Vec<Value>, Vec<Value>) {
    flife(&[
        "transplant",
        text(package()),
        text(run_dir),
        "--config",
        text(config),
        "--at",
        at,
        "--name",
        name,
        "--contents",
        contents,
        "--checkpoint-durability",
        "process-crash",
    ])
}

fn run_manifest(run_dir: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(run_dir.join("manifest.json")).expect("manifest"))
        .expect("manifest parses")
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
        "--checkpoint-every",
        "5",
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    let end = one(&out, "end");
    assert_eq!(end["stop"]["end"], "reached");
    assert_eq!(end["tick"], until);
    out
}

fn number(value: &Value) -> f64 {
    value.as_f64().expect("a number")
}

/// The minimum-image component `to − from` on a period of [`SIDE`].
fn wrapped(from: f64, to: f64) -> f64 {
    (to - from + SIDE / 2.0).rem_euclid(SIDE) - SIDE / 2.0
}

/// The transplant's record, `transplant.json` and the founding checkpoint
/// agree with the oracle; the run resumes from that checkpoint,
/// reproducibly.
#[test]
fn a_transplant_is_a_run_that_resumes_from_the_grafted_world() {
    let (host_path, host_config) = host();
    let run_dir = fresh("transplanted");
    let (status, out, err) = transplant(&host_path, &run_dir, "8.3,24.6", "t1");
    assert_eq!(status, Some(0), "{err:?}");
    let record = one(&out, "transplant");
    let kept: Value = serde_json::from_str(
        &fs::read_to_string(run_dir.join("transplant.json")).expect("the record is kept"),
    )
    .expect("parses");
    assert_eq!(&kept, record, "transplant.json is the record");

    // The package as it declares itself, and as it restores.
    let manifest: Value = serde_json::from_str(
        &fs::read_to_string(package().join("package.json")).expect("a manifest"),
    )
    .expect("parses");
    let profile = NumericalProfile::reference_f32().expect("profile");
    let (declared, crop) = read_package(package(), profile).expect("the package verifies");
    let center = declared.crop.disk().center;
    assert_eq!(center, [16.0, 16.0]);
    assert!(declared.organisms > 0, "the package holds organisms");

    // The offset, the centre and the session.
    let offset = [0, 1].map(|axis| (AT[axis] - center[axis]).round() as i64);
    assert_eq!(offset, [-8, 9]);
    let graft = &record["graft"];
    assert_eq!(graft["contents"], "whole", "the legacy default");
    assert_eq!(graft["offset"], serde_json::json!(offset));
    assert_eq!(graft["at"], serde_json::json!(AT));
    let placed = [0, 1].map(|axis| (center[axis] + offset[axis] as f64).rem_euclid(SIDE));
    assert_eq!(graft["center"], serde_json::json!(placed));
    let session = transplant_session(
        &declared.world.sha256,
        host_config.config_hash(),
        offset,
        "t1",
    );
    assert_eq!(record["session"], session.get());
    assert_ne!(session.get(), 1, "never a founded run's session");
    assert_eq!(record["name"], "t1");
    assert_eq!(record["package"]["sha256"], manifest["world"]["sha256"]);
    assert_eq!(record["package"]["source"], manifest["source"]);
    assert_eq!(
        record["host"]["config_hash"],
        host_config.config_hash().to_hex()
    );
    assert_eq!(record["checkpoint"]["tick"], 0);

    // What it grafted, as the package declares, and the holdings identity.
    assert_eq!(graft["organisms"], manifest["organisms"]);
    assert_eq!(graft["lineages"], manifest["lineages"]);
    for key in ["field", "organisms", "total"] {
        let (granted, declared) = (
            number(&graft["endowment"][key]),
            number(&manifest["endowment"][key]),
        );
        assert!(
            (granted - declared).abs() <= 1e-12 * declared.abs(),
            "{key}"
        );
    }
    let expected = number(&graft["before"]["total"])
        - number(&graft["displaced_field"])
        - number(&graft["displaced_organism_energy"])
        + number(&graft["endowment"]["total"]);
    let after = number(&graft["after"]["total"]);
    assert!((after - expected).abs() <= 1e-9 * expected, "{graft}");

    // The same graft made here reaches the record's digest.
    let mut grafted = found(&host_config).expect("founds");
    assert_eq!(record["host"]["digest"], grafted.digest().to_hex());
    let founders = grafted.population().len() as u64;
    assert_eq!(record["host"]["founders"], founders);
    // The newest identity the host issued: the newcomers' come after it.
    let latest = grafted.population().latest().expect("founders").get();
    grafted
        .graft(&crop, center, declared.crop.disk().radius, offset)
        .expect("grafts");
    assert_eq!(record["digest"], grafted.digest().to_hex());

    // The run's store holds the founding checkpoint, and only it.
    let store = common::open_store(run_dir.join("store"), Durability::ProcessCrash)
        .expect("the store opens");
    let recovered = store
        .latest_valid(|_, bytes| Ok(Sha256Digest::of(bytes).to_hex()))
        .expect("lists");
    assert!(recovered.skipped.is_empty());
    let (sequence, sha256) = recovered.latest.expect("a checkpoint");
    assert_eq!(record["checkpoint"]["sequence"], sequence);
    assert_eq!(record["sha256"], sha256);
    drop(store);

    // The founding checkpoint: the host's founders outside the disk, then
    // the package's organisms as founders, placed and endowed.
    let (status, inspected, err) = flife(&["inspect", text(&run_dir), "--at", "0"]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_eq!(one(&inspected, "inspect")["digest"], record["digest"]);
    assert_eq!(
        one(&inspected, "inspect")["checkpoint"]["sha256"],
        record["sha256"]
    );
    let organisms: Vec<&Value> = inspected
        .iter()
        .filter(|record| record["record"] == "organism")
        .collect();
    let displaced = graft["displaced_organisms"].as_u64().expect("a count");
    assert_eq!(
        organisms.len() as u64,
        founders - displaced + declared.organisms
    );
    let newcomers = &organisms[(founders - displaced) as usize..];
    let packed: Vec<_> = crop.population().iter().collect();
    for (index, (new, old)) in newcomers.iter().zip(&packed).enumerate() {
        assert_eq!(new["id"], latest + 1 + index as u64);
        assert_eq!(new["generation"], 0);
        assert!(new["parent"].is_null());
        assert_eq!(new["birth_tick"], 0);
        assert_eq!(number(&new["energy"]).to_bits(), old.energy.to_bits());
        for axis in 0..2 {
            let want = (placed[axis] + wrapped(center[axis], old.position[axis])).rem_euclid(SIDE);
            let got = number(&new["position"][axis]);
            assert!(
                (got - want).abs() < 1e-9,
                "{} at {got}, not {want}",
                new["id"]
            );
        }
    }
    for organism in &organisms[..(founders - displaced) as usize] {
        let id = organism["id"].as_u64().expect("an id");
        assert!(id <= latest, "a host founder");
        let dx = wrapped(placed[0], number(&organism["position"][0]));
        let dy = wrapped(placed[1], number(&organism["position"][1]));
        let radius = declared.crop.disk().radius;
        assert!(
            dx * dx + dy * dy > radius * radius,
            "{id} is outside the disk"
        );
    }

    // It resumes from the grafted world, straight through and in two legs
    // alike, and not as its configuration's founding world would.
    let straight = scratch().join("straight");
    let legs = scratch().join("legs");
    for copy in [&straight, &legs] {
        if copy.exists() {
            fs::remove_dir_all(copy).expect("clears the last copy");
        }
        copy_tree(&run_dir, copy);
    }
    let through = resume(&straight, 30);
    let from = one(&through, "resume");
    assert_eq!(from["checkpoint"]["tick"], 0);
    assert_eq!(from["digest"], record["digest"]);
    resume(&legs, 13);
    let second = resume(&legs, 30);
    assert_eq!(one(&second, "resume")["checkpoint"]["tick"], 13);
    assert_eq!(
        one(&second, "end")["digest"],
        one(&through, "end")["digest"]
    );
    let plain_dir = fresh("plain");
    let (status, plain, err) = flife(&[
        "run",
        text(&host_path),
        "--ticks",
        "30",
        "--every",
        "0",
        "--run-dir",
        text(&plain_dir),
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(0), "{err:?}");
    assert_ne!(
        one(&plain, "end")["digest"],
        one(&through, "end")["digest"],
        "the host alone runs otherwise"
    );
}

/// A transplant none of whose checkpoints restores is refused: its world
/// is not the one its configuration founds.
#[test]
fn a_transplant_without_a_checkpoint_that_restores_is_refused() {
    let (host_path, _) = host();
    let run_dir = fresh("damaged");
    let (status, _, err) = transplant(&host_path, &run_dir, "20,20", "damaged");
    assert_eq!(status, Some(0), "{err:?}");
    fs::write(
        run_dir.join("store/checkpoints/0000000000000001.manifest"),
        b"x",
    )
    .expect("damages the manifest");
    let (status, out, err) = flife(&["resume", text(&run_dir), "--until", "10", "--every", "0"]);
    assert_eq!(status, Some(2), "{out:?}");
    assert_eq!(err[0]["kind"], "state-conflict", "{err:?}");
    let detail = err[0]["detail"].as_str().expect("a detail");
    assert!(
        detail.contains("no founding world to fall back to"),
        "{detail}"
    );
}

/// The error record of a refused `flife transplant` of `package` into a
/// host of `config` at `at`, named `name`, into `run_dir`: exit status 2,
/// nothing on standard output, one error of `kind` whose detail holds
/// `why`.
fn refused_with(
    package: &Path,
    config: &Path,
    run_dir: &Path,
    (at, name): (&str, &str),
    (kind, why): (&str, &str),
) {
    let (status, out, err) = flife(&[
        "transplant",
        text(package),
        text(run_dir),
        "--config",
        text(config),
        "--at",
        at,
        "--name",
        name,
        "--checkpoint-durability",
        "process-crash",
    ]);
    assert_eq!(status, Some(2), "{why}: {out:?}");
    assert!(out.is_empty(), "{why}: {out:?}");
    assert_eq!(err.len(), 1, "{why}: {err:?}");
    assert_eq!(err[0]["kind"], kind, "{why}: {err:?}");
    let detail = err[0]["detail"].as_str().expect("a detail");
    assert!(detail.contains(why), "{why}: {detail}");
}

/// Refusals: each before anything is written.
#[test]
fn refused_transplants_write_nothing() {
    let (host_path, _) = host();
    let run_dir = fresh("refused");
    let refused = |config: &Path, at: &str, name: &str, kind: &str, why: &str| {
        refused_with(package(), config, &run_dir, (at, name), (kind, why));
        assert!(!run_dir.exists(), "{why}: nothing is written");
    };
    refused(
        &host_path,
        "32,5",
        "outside",
        "state-conflict",
        "outside the host",
    );
    refused(
        &host_path,
        "5,5",
        "",
        "state-conflict",
        "a transplant name is 1 to",
    );
    let (finer, _) = ecology(
        "finer.toml",
        &[
            ("world", "grid_width", "64"),
            ("world", "grid_height", "64"),
        ],
    );
    refused(
        &finer,
        "5,5",
        "finer",
        "state-conflict",
        "the package's cells are",
    );

    // A host that cannot take the organisms that arrive.
    let (full_path, full) = ecology(
        "full.toml",
        &[("", "seed", "7"), ("population", "maximum_count", "48")],
    );
    let profile = NumericalProfile::reference_f32().expect("profile");
    let (declared, _) = read_package(package(), profile).expect("verifies");
    let target = [5.0, 5.0];
    let leaving = found(&full)
        .expect("founds")
        .measure_region(target, declared.crop.disk().radius)
        .expect("measures")
        .organisms;
    assert!(leaving < declared.organisms, "more arrive than leave");
    refused(
        &full_path,
        "5,5",
        "full",
        "budget-exhausted",
        "live population budget exhausted",
    );

    // Founders' motion responses lie on the sphere of the configured norm,
    // 1 in the source: a host allowing a hundredth of it founds its own
    // founders and refuses the package's.
    let (timid, _) = ecology(
        "timid.toml",
        &[
            ("", "seed", "7"),
            ("chemistry", "motion_response_norm_limit", "0.01"),
        ],
    );
    refused(
        &timid,
        "5,5",
        "timid",
        "numerical-invalid",
        "motion response",
    );

    // A package that does not verify, and a directory that is not one.
    let damaged = scratch().join("damaged-package");
    if damaged.exists() {
        fs::remove_dir_all(&damaged).expect("clears the last copy");
    }
    copy_tree(package(), &damaged);
    let container = damaged.join("world.ckpt");
    let mut bytes = fs::read(&container).expect("reads");
    let middle = bytes.len() / 2;
    bytes[middle] ^= 0x01;
    fs::write(&container, bytes).expect("writes");
    refused_with(
        &damaged,
        &host_path,
        &run_dir,
        ("5,5", "damaged"),
        ("state-conflict", "SHA-256"),
    );
    assert!(!run_dir.exists());
    let bundle = package().parent().expect("the bundle");
    refused_with(
        bundle,
        &host_path,
        &run_dir,
        ("5,5", "bundle"),
        ("state-conflict", "is not a package directory"),
    );
    assert!(!run_dir.exists());

    // A directory that already holds a run: refused before the package is
    // read, its record left as it was.
    let (status, _, err) = transplant(&host_path, &run_dir, "5,5", "first");
    assert_eq!(status, Some(0), "{err:?}");
    let first = fs::read(run_dir.join("transplant.json")).expect("the first's record");
    assert!(!run_dir.join("transplant.json.partial").exists());
    refused_with(
        &damaged,
        &host_path,
        &run_dir,
        ("6,6", "second"),
        ("state-conflict", "already holds a run"),
    );
    assert_eq!(
        fs::read(run_dir.join("transplant.json")).expect("the first's record"),
        first
    );
}

/// Memory is admitted as a run's is (FL-043): the host's terms, its
/// streamed founding checkpoint's and the package's restored world with what
/// its restore held, against the host's `maximum_total_bytes`. A budget of
/// exactly their sum is admitted; one byte fewer is refused before anything
/// is written, though it holds the host alone.
#[test]
fn a_transplant_is_admitted_with_its_package_or_refused() {
    // The host's terms, added up here: the allocated genome quota, the
    // founded world's state, field, scratch and staging, the streamed
    // checkpoint's fixed heap and the reserve. The package's: its restored
    // world, the retained chunks and the larger of the two read windows, and
    // the graft's parts. No term depends on the budget.
    let (_, probe) = ecology("budget-probe.toml", &[("", "seed", "7")]);
    let world = found(&probe).expect("founds");
    let footprint = world.footprint();
    let profile = NumericalProfile::reference_f32().expect("profile");
    let (declared, crop) = read_package(package(), profile).expect("verifies");
    let graft = world.graft_bytes(&crop);
    assert!(
        graft > world.quota().allocated_bytes() + crop.quota().allocated_bytes(),
        "the graft rebuilds both worlds' genomes in a second population"
    );
    let container = fs::read(package().join(&declared.world.path)).expect("package container");
    let manifest = CheckpointManifest::parse(&container).expect("manifest");
    let chunk_length = |family| {
        manifest
            .entries()
            .iter()
            .find(|entry| entry.family == family)
            .expect("chunk")
            .length
    };
    let field = chunk_length(ChunkFamily::Field);
    let genomes = chunk_length(ChunkFamily::Genomes);
    let window = field.max(genomes).min(CHECKPOINT_PAGE_BYTES as u64);
    assert_eq!(
        crop.restored_bytes(),
        declared.world.bytes - field - genomes + window
    );
    assert!(crop.restored_bytes() < declared.world.bytes);
    let package_term = crop.held_bytes() + crop.restored_bytes() + graft;
    drop((world, crop));
    let host_terms = probe.config().execution.maximum_allocated_genome_bytes
        + footprint.state
        + footprint.field
        + footprint.scratch
        + footprint.staging
        + CHECKPOINT_FIXED_BYTES
        + RESERVE_BYTES;
    let needed = host_terms + package_term;

    let budgeted = |name: &str, budget: u64| {
        ecology(
            name,
            &[
                ("", "seed", "7"),
                ("execution", "maximum_total_bytes", &budget.to_string()),
            ],
        )
        .0
    };
    let run_dir = fresh("budgeted");
    refused_with(
        package(),
        &budgeted("short.toml", needed - 1),
        &run_dir,
        ("5,5", "short"),
        ("budget-exhausted", "peak memory (maximum_total_bytes)"),
    );
    assert!(!run_dir.exists(), "nothing is written");

    let (status, out, err) = transplant(&budgeted("exact.toml", needed), &run_dir, "5,5", "exact");
    assert_eq!(status, Some(0), "{err:?}");
    let memory = &one(&out, "transplant")["memory"];
    let term = |name: &str| memory[name].as_u64().expect("a count");
    assert_eq!(term("package"), package_term, "{memory}");
    assert_eq!(term("checkpoint"), CHECKPOINT_FIXED_BYTES, "{memory}");
    assert_eq!(term("render"), 0, "{memory}");
    assert_eq!(term("backend"), 0, "{memory}");
    assert_eq!(term("budget_bytes"), needed, "{memory}");
    assert_eq!(term("peak_bytes"), needed, "{memory}");
    assert!(run_dir.join("transplant.json").exists());
}

/// Selective transfers are inspected from their committed checkpoints.
/// Expectations come from the independently founded host and source crop,
/// never from invoking the graft implementation again.
#[test]
fn selective_transplants_preserve_the_unselected_host_state_and_resume() {
    let (host_path, config) = ecology(
        "selective-host.toml",
        &[
            ("", "seed", "7"),
            ("field_initialization", "energy_per_cell", "1.25"),
        ],
    );
    let before = found(&config).expect("host founds");
    let (declared, crop) = read_package(
        package(),
        NumericalProfile::reference_f32().expect("profile"),
    )
    .expect("package verifies");
    let source_rows: Vec<_> = crop.population().iter().collect();
    let host_rows: Vec<_> = before.population().iter().collect();
    assert!(!source_rows.is_empty());
    assert!(crop.field().energy_total() > 0.0);
    let offset = [-8_i64, 9];
    let center = [8.0, 25.0];
    let disk = declared.crop.disk();
    assert_eq!(disk.center, [16.0, 16.0]);
    assert_eq!(disk.radius, 6.0);
    let inside = |origin: [f64; 2], position: [f64; 2]| {
        wrapped(origin[0], position[0]).powi(2) + wrapped(origin[1], position[1]).powi(2)
            <= disk.radius.powi(2)
    };
    let survivors: Vec<_> = host_rows
        .iter()
        .copied()
        .filter(|row| !inside(center, row.position))
        .collect();
    assert!(!survivors.is_empty());
    assert!(
        survivors.len() < host_rows.len(),
        "the disk displaces founders"
    );

    // This fixture has one cell per unit. Translate each selected source
    // cell by the declared integer offset, with independent torus wrapping.
    let mut cells = BTreeMap::new();
    assert_eq!(crop.field().grid().cells_x(), 32);
    assert_eq!(crop.field().grid().cells_y(), 32);
    for y in 0..32_usize {
        for x in 0..32_usize {
            if inside(disk.center, [x as f64 + 0.5, y as f64 + 0.5]) {
                let hx = (x as i64 + offset[0]).rem_euclid(32) as usize;
                let hy = (y as i64 + offset[1]).rem_euclid(32) as usize;
                assert!(cells.insert(hy * 32 + hx, y * 32 + x).is_none());
            }
        }
    }
    assert!(!cells.is_empty());
    let mut sessions = Vec::new();
    let mut resumed_digests = Vec::new();
    for (contents, label) in [
        (GraftContents::Organisms, "organisms"),
        (GraftContents::Field, "field"),
    ] {
        let run_dir = fresh(&format!("selected-{label}"));
        let (status, out, err) =
            transplant_contents(&host_path, &run_dir, "8.3,24.6", "selected", label);
        assert_eq!(status, Some(0), "{label}: {err:?}");
        let record = one(&out, "transplant");
        let kept: Value = serde_json::from_str(
            &fs::read_to_string(run_dir.join("transplant.json")).expect("kept record"),
        )
        .expect("record parses");
        assert_eq!(&kept, record);
        assert_eq!(record["graft"]["contents"], label);
        assert_eq!(
            run_manifest(&run_dir)["identity"]["parent"]["contents"],
            label
        );
        assert_eq!(record["package"]["sha256"], declared.world.sha256);
        assert_eq!(record["host"]["digest"], before.digest().to_hex());
        let session = transplant_session_with_contents(
            &declared.world.sha256,
            config.config_hash(),
            offset,
            "selected",
            contents,
        );
        assert_eq!(record["session"], session.get());
        assert_ne!(
            session,
            transplant_session(
                &declared.world.sha256,
                config.config_hash(),
                offset,
                "selected"
            )
        );
        sessions.push(session);
        let sequence = record["checkpoint"]["sequence"].as_u64().expect("sequence");
        let actual = restore_checkpoint(&run_dir, &config, sequence).expect("saved graft restores");
        assert_eq!(actual.digest().to_hex(), record["digest"]);
        let graft = &record["graft"];
        let rows: Vec<_> = actual.population().iter().collect();

        // Every field plane is checked bit-for-bit, including moments;
        // cells outside the selected disk must always remain the host's.
        assert_eq!(actual.field().planes(), before.field().planes());
        assert_eq!(actual.field().planes(), crop.field().planes());
        let mut changed_cells = 0;
        for plane in 0..actual.field().planes() {
            let old = before.field().plane(plane).expect("host plane");
            let source = crop.field().plane(plane).expect("package plane");
            for (index, &value) in actual
                .field()
                .plane(plane)
                .expect("saved plane")
                .iter()
                .enumerate()
            {
                let expected = if contents == GraftContents::Field {
                    cells
                        .get(&index)
                        .map_or(old[index], |&source_index| source[source_index])
                } else {
                    old[index]
                };
                assert_eq!(
                    value.to_bits(),
                    expected.to_bits(),
                    "{label} plane {plane}, cell {index}"
                );
                changed_cells += usize::from(value.to_bits() != old[index].to_bits());
            }
        }
        if contents == GraftContents::Field {
            assert!(
                changed_cells > 0,
                "the field transfer changes the nonzero host field"
            );
            assert_eq!(
                rows, host_rows,
                "every host identity and organism state survives"
            );
            for row in &host_rows {
                assert_eq!(
                    actual.population().genome(row.id),
                    before.population().genome(row.id)
                );
            }
            assert_eq!(actual.population().latest(), before.population().latest());
            assert_eq!(
                actual.quota().logical_bytes(),
                before.quota().logical_bytes()
            );
            assert_eq!(
                actual.quota().allocated_bytes(),
                before.quota().allocated_bytes()
            );
            assert_eq!(graft["cells"], cells.len() as u64);
            for key in ["organisms", "lineages", "displaced_organisms"] {
                assert_eq!(graft[key], 0, "{key} is not selected");
            }
            assert_eq!(number(&graft["displaced_organism_energy"]), 0.0);
            assert_eq!(number(&graft["endowment"]["organisms"]), 0.0);
            assert_eq!(
                number(&graft["endowment"]["field"]),
                crop.field().energy_total()
            );
            assert_eq!(number(&graft["displaced_field"]), cells.len() as f64 * 1.25);
        } else {
            assert_eq!(changed_cells, 0);
            assert_eq!(&rows[..survivors.len()], survivors.as_slice());
            for row in &survivors {
                assert_eq!(
                    actual.population().genome(row.id),
                    before.population().genome(row.id)
                );
            }
            let newcomers = &rows[survivors.len()..];
            assert_eq!(newcomers.len(), source_rows.len());
            let first = before.population().latest().expect("founders").get() + 1;
            for (index, (new, old)) in newcomers.iter().zip(&source_rows).enumerate() {
                assert_eq!(new.id.get(), first + index as u64);
                assert_eq!(
                    (new.parent, new.generation.get(), new.birth_tick.get()),
                    (None, 0, 0)
                );
                assert_eq!(new.energy.to_bits(), old.energy.to_bits());
                assert_eq!(new.velocity, old.velocity);
                for axis in 0..2 {
                    let expected = (center[axis] + wrapped(disk.center[axis], old.position[axis]))
                        .rem_euclid(SIDE);
                    assert!((new.position[axis] - expected).abs() < 1e-9);
                }
                let genome = actual.population().genome(new.id).expect("new genome");
                let original = crop.population().genome(old.id).expect("source genome");
                assert_eq!(genome.parent(), None);
                assert_eq!(genome.topology(), original.topology());
                assert_eq!(genome.traits(), original.traits());
                assert_eq!(genome.parameters(), original.parameters());
            }
            assert_eq!(graft["organisms"], declared.organisms);
            assert_eq!(graft["lineages"], declared.lineages);
            assert_eq!(
                graft["displaced_organisms"],
                (host_rows.len() - survivors.len()) as u64
            );
            assert_eq!(
                number(&graft["displaced_organism_energy"]),
                (host_rows.len() - survivors.len()) as f64 * 3.0
            );
            assert_eq!(graft["cells"], 0);
            assert_eq!(number(&graft["displaced_field"]), 0.0);
            assert_eq!(number(&graft["endowment"]["field"]), 0.0);
            assert_eq!(
                number(&graft["endowment"]["organisms"]),
                crop.ledger().holdings().organisms()
            );
        }
        let expected = before.ledger().holdings().total()
            - number(&graft["displaced_field"])
            - number(&graft["displaced_organism_energy"])
            + number(&graft["endowment"]["total"]);
        assert!((number(&graft["after"]["total"]) - expected).abs() <= 1e-9 * expected);
        assert_eq!(
            number(&graft["after"]["total"]),
            actual.ledger().holdings().total()
        );
        drop(actual);

        let straight = fresh(&format!("selected-{label}-straight"));
        let legs = fresh(&format!("selected-{label}-legs"));
        copy_tree(&run_dir, &straight);
        copy_tree(&run_dir, &legs);
        let uninterrupted = resume(&straight, 10);
        resume(&legs, 4);
        let restarted = resume(&legs, 10);
        let digest = &one(&uninterrupted, "end")["digest"];
        assert_eq!(digest, &one(&restarted, "end")["digest"]);
        resumed_digests.push(digest.clone());
        for path in [&straight, &legs] {
            assert_eq!(run_manifest(path)["identity"]["parent"]["contents"], label);
        }
    }
    assert_ne!(
        sessions[0], sessions[1],
        "selection is part of session identity"
    );
    assert_ne!(
        resumed_digests[0], resumed_digests[1],
        "the different saved grafts survive resume"
    );
}

/// Field-only transfer must not make unused package genomes part of host
/// admission, even when the host has no genome or population headroom and
/// uses another controller ABI and parameter representation.
#[test]
fn field_only_transplants_ignore_unselected_genomes_and_full_host_quotas() {
    let (_, probe) = ecology(
        "field-only-probe.toml",
        &[
            ("", "seed", "7"),
            ("population", "maximum_count", "48"),
            ("field_initialization", "energy_per_cell", "1.25"),
        ],
    );
    let mut raw = probe.config().clone();
    raw.controller.family = "independent-recurrent-mlp-v1".to_owned();
    raw.controller.recurrent_state_width = Some(2);
    raw.controller.canonical_weight_dtype = "f16".to_owned();
    raw.architecture_mutation.catalog = "recurrent-104-36-catalog-v1".to_owned();
    let unbounded = flife_core::validate(raw.clone()).expect("recurrent host validates");
    let probe = found(&unbounded).expect("recurrent host founds");
    raw.execution.maximum_logical_genome_bytes = probe.quota().logical_bytes();
    raw.execution.maximum_allocated_genome_bytes = probe
        .quota()
        .allocated_bytes()
        .max(probe.quota().logical_bytes());
    drop(probe);
    let config = flife_core::validate(raw).expect("exact founder quota validates");
    let host_path = scratch().join("field-only-full-recurrent.toml");
    write_whole(&host_path, &config.canonical_toml());
    let before = found(&config).expect("founders fit exactly");
    assert_eq!(before.population().len(), 48);
    assert_eq!(
        before.quota().logical_bytes(),
        config.config().execution.maximum_logical_genome_bytes
    );

    let run_dir = fresh("field-only-full-recurrent");
    let (status, out, err) =
        transplant_contents(&host_path, &run_dir, "8.3,24.6", "full-field", "field");
    assert_eq!(status, Some(0), "{err:?}");
    let record = one(&out, "transplant");
    assert_eq!(record["graft"]["contents"], "field");
    assert_eq!(record["graft"]["organisms"], 0);
    assert_eq!(record["graft"]["displaced_organisms"], 0);
    let actual = restore_checkpoint(
        &run_dir,
        &config,
        record["checkpoint"]["sequence"].as_u64().expect("sequence"),
    )
    .expect("field-only checkpoint restores with its host ABI");
    assert_eq!(
        actual.population().iter().collect::<Vec<_>>(),
        before.population().iter().collect::<Vec<_>>()
    );
    for row in before.population().iter() {
        assert_eq!(
            actual.population().genome(row.id),
            before.population().genome(row.id)
        );
    }
    assert_eq!(actual.population().latest(), before.population().latest());
    assert_eq!(
        actual.quota().logical_bytes(),
        before.quota().logical_bytes()
    );
    assert_eq!(
        actual.quota().allocated_bytes(),
        before.quota().allocated_bytes()
    );
    assert_ne!(
        actual.field().energy(),
        before.field().energy(),
        "the selected field was transferred"
    );
    for contents in ["whole", "organisms"] {
        let refused = fresh(&format!("incompatible-genomes-{contents}"));
        let (status, out, err) =
            transplant_contents(&host_path, &refused, "8.3,24.6", "full-field", contents);
        assert_eq!(status, Some(2), "{contents}: {err:?}");
        assert!(out.is_empty());
        assert_eq!(err.len(), 1);
        assert_eq!(err[0]["kind"], "state-conflict");
        assert!(
            !refused.exists(),
            "incompatible selected genomes publish no run"
        );
    }
}

#[test]
fn explicit_whole_transplants_keep_the_legacy_default_world_and_identity() {
    let (host_path, _) = host();
    let default_dir = fresh("contents-default");
    let explicit_dir = fresh("contents-whole");
    let (status, default, err) = transplant(&host_path, &default_dir, "8.3,24.6", "same-inputs");
    assert_eq!(status, Some(0), "{err:?}");
    let (status, explicit, err) = transplant_contents(
        &host_path,
        &explicit_dir,
        "8.3,24.6",
        "same-inputs",
        "whole",
    );
    assert_eq!(status, Some(0), "{err:?}");
    let default = one(&default, "transplant");
    let explicit = one(&explicit, "transplant");
    for key in ["session", "digest", "graft"] {
        assert_eq!(default[key], explicit[key], "{key}");
    }
    assert_eq!(default["graft"]["contents"], "whole");
    assert_eq!(
        run_manifest(&default_dir)["identity"]["parent"]["contents"],
        "whole"
    );
}

/// The session derives from every input: the package, the host, the
/// offset and the name.
#[test]
fn a_transplant_session_names_its_inputs() {
    let host = Sha256Digest::of(b"host");
    let base = transplant_session("aa", host, [1, 2], "n");
    // Independent fixture for the legacy v1 SHA-256 preimage; implicit
    // and explicit Whole mode keep that identity.
    assert_eq!(base.get(), 10_355_458_845_768_206_344);
    assert_eq!(
        transplant_session_with_contents("aa", host, [1, 2], "n", GraftContents::Whole),
        base
    );
    let organisms =
        transplant_session_with_contents("aa", host, [1, 2], "n", GraftContents::Organisms);
    let field = transplant_session_with_contents("aa", host, [1, 2], "n", GraftContents::Field);
    assert_ne!(organisms, base);
    assert_ne!(field, base);
    assert_ne!(organisms, field);
    for other in [
        transplant_session("ab", host, [1, 2], "n"),
        transplant_session("aa", Sha256Digest::of(b"other"), [1, 2], "n"),
        transplant_session("aa", host, [2, 1], "n"),
        transplant_session("aa", host, [1, 2], "m"),
    ] {
        assert_ne!(other, base);
    }
    assert_eq!(transplant_session("aa", host, [1, 2], "n"), base);
}
