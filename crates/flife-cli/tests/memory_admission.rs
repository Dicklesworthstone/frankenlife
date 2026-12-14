//! FL-043 evidence (plan §7.5, §19.3, §19.4, INV-12, INV-15): the
//! peak-memory preflight, measured by a counting global allocator.
//!
//! - The preset is admitted term by term: the allocated genome quota, the
//!   founded world's footprint, the batched path's lists, the step's
//!   staging, the checkpoint's peak and the reserve, with what they leave
//!   granted to the controller backend; installing the backend reserves
//!   exactly the lists charged for it.
//! - A budget below those terms is refused before anything is created.
//! - Under a budget that leaves the backend little room, it holds no more,
//!   defers what does not fit, and the run reaches the reference's digest.
//! - A full population's run, stepped on the CPU backend, holds no more
//!   heap than its admitted terms, with its genomes at their actual bytes.
//! - A filling introduction, and a tick in which every live organism
//!   attempts to reproduce, stay within the staging term.
//! - A headless run holds no more than the reserve beyond its world: the
//!   runtime's, the session's and the records' heap.
//! - A transplant's package (FL-042) is read within its term, the restored
//!   world and its container, and keeps its `held_bytes`; a whole
//!   transplant holds no more heap than its admitted terms, with the
//!   host's genomes at their actual bytes.
//! - A branch streams its founding checkpoint: it holds no more heap than
//!   restoring the parent's checkpoint does, and one stream's fixed bytes.
//! - A package streams its container: it holds no more heap than cropping
//!   its disk does, and one stream's fixed bytes; the file is the crop's
//!   checkpoint encoded whole.
//! - A restore streams its genome chunk: it holds the world it builds, the
//!   rest of the checkpoint, one window and its temporaries, not the
//!   container. A resume admits what its restore held as a phase of its
//!   own, below the run's on the preset, so a budget of the run's phase
//!   admits it.

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    clippy::cast_precision_loss,
    reason = "test helpers: a failure in one is a test failure; figures are printed"
)]

use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use flife_cli::memory::admit;
use flife_cli::{
    BranchOptions, CHECKPOINT_FIXED_BYTES, CheckpointMode, ControllerChoice, Disk, MemoryAdmission,
    PACKAGE_WORLD_FILE, PackageSource, Persistence, RESERVE_BYTES, Record, RenderOptions,
    RenderRecord, ResumeOptions, RunOptions, StoreDurability, Style, TransplantOptions, Until,
    branch, configure, encoding_bytes, found, read_package, render, restore_checkpoint, resume,
    run_with, transplant, write_package,
};
use flife_core::checkpoint::{
    CHECKPOINT_PAGE_BYTES, CheckpointManifest, CheckpointWriter, ChunkFamily,
};
use flife_core::{CoreError, Sha256Digest, ValidatedConfig};
use flife_engine::{Intervention, NumericalProfile, Stepped};
use flife_store::ChunkStore;
use peak_alloc::PeakAlloc;
use serde_json::Value;

#[global_allocator]
static ALLOC: PeakAlloc = PeakAlloc;

/// The allocator's counters are global: one measured test at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The preset with each `key = value` replaced.
fn preset_with(pairs: &[(&str, u64)]) -> ValidatedConfig {
    let mut lines: Vec<String> = PRESET.lines().map(str::to_owned).collect();
    for &(key, value) in pairs {
        let line = lines
            .iter()
            .position(|line| line.split('=').next().map(str::trim) == Some(key))
            .expect("the key is in the preset");
        lines[line] = format!("{key} = {value}");
    }
    ValidatedConfig::from_toml(&lines.join("\n")).expect("still valid")
}

/// The preset with each `key = value` replaced, the values as written.
fn preset_with_values(pairs: &[(&str, &str)]) -> ValidatedConfig {
    let mut lines: Vec<String> = PRESET.lines().map(str::to_owned).collect();
    for &(key, value) in pairs {
        let line = lines
            .iter()
            .position(|line| line.split('=').next().map(str::trim) == Some(key))
            .expect("the key is in the preset");
        lines[line] = format!("{key} = {value}");
    }
    ValidatedConfig::from_toml(&lines.join("\n")).expect("still valid")
}

fn preset() -> ValidatedConfig {
    preset_with(&[])
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

fn scratch() -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("flife-memory-admission");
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

fn options(ticks: u64, controllers: ControllerChoice) -> RunOptions {
    RunOptions {
        ticks,
        every: 0,
        cpu_workers: None,
        controllers,
        metrics_every: 0,
        trace_ancestry: false,
    }
}

/// Run `config` headlessly; its records as JSON.
fn records(config: &ValidatedConfig, options: RunOptions) -> Vec<Value> {
    let held = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&held);
    run_with(config, options, &[], None, move |record: &Record| {
        sink.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(serde_json::to_value(record).expect("a record serializes"));
    })
    .expect("the run ends");
    held.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

fn record<'a>(records: &'a [Value], kind: &str) -> &'a Value {
    records
        .iter()
        .find(|record| record["record"] == kind)
        .unwrap_or_else(|| panic!("a {kind} record"))
}

fn number(value: &Value) -> u64 {
    value
        .as_u64()
        .unwrap_or_else(|| panic!("{value} is a count"))
}

/// The preset's admission on `choice`, from a founded world.
fn admitted(config: &ValidatedConfig, choice: ControllerChoice) -> MemoryAdmission {
    let mut world = found(config).expect("the preset founds");
    configure(&mut world, None, choice, None).expect("admitted")
}

fn print(admission: &MemoryAdmission) {
    println!(
        "budget {:.1} MiB: genomes {:.1} ({} logical parameters), state {:.2}, field {:.2}, \
         scratch {:.2}, births {:.2}, render {:.2}, checkpoint {:.2}, package {:.2}, restore \
         {:.2}, reserve {:.1}, backend {:.1}; peak {:.1} MiB",
        mib(admission.budget_bytes),
        mib(admission.genomes),
        admission.logical_parameters,
        mib(admission.state),
        mib(admission.field),
        mib(admission.scratch),
        mib(admission.births),
        mib(admission.render),
        mib(admission.checkpoint),
        mib(admission.package),
        mib(admission.restore),
        mib(admission.reserve),
        mib(admission.backend),
        mib(admission.peak_bytes),
    );
}

/// The preset's terms are the configuration's quotas and the founded
/// world's own footprint, they add up to the peak, and the backend gets
/// what the rest leaves. The CPU reference has no backend term and no
/// batched lists; installing a backend reserves exactly the lists charged.
#[test]
fn the_preset_is_admitted_term_by_term() {
    let _serial = serial();
    let config = preset();
    let execution = &config.config().execution;
    let mut world = found(&config).expect("the preset founds");
    let footprint = world.footprint();
    let batched = world.flat_f32_batched_bytes();
    assert!(
        batched < world.batched_bytes(),
        "flat-F32 staging ({batched}) must be strictly smaller than legacy ({})",
        world.batched_bytes()
    );
    let reference = admit(&world, ControllerChoice::Cpu, None, 0).expect("admitted");
    print(&reference);
    assert_eq!(reference.budget_bytes, execution.maximum_total_bytes);
    assert_eq!(reference.genomes, execution.maximum_allocated_genome_bytes);
    assert_eq!(
        reference.logical_genome_bytes,
        execution.maximum_logical_genome_bytes
    );
    assert_eq!(
        reference.logical_parameters * 4,
        execution.maximum_logical_genome_bytes
    );
    assert_eq!(
        [
            reference.state,
            reference.field,
            reference.scratch,
            reference.births
        ],
        [
            footprint.state,
            footprint.field,
            footprint.scratch,
            footprint.staging
        ]
    );
    assert_eq!(
        (reference.render, reference.checkpoint, reference.reserve),
        (0, 0, RESERVE_BYTES)
    );
    assert_eq!(reference.backend, 0, "the reference has no backend");
    let fixed = reference.genomes
        + reference.state
        + reference.field
        + reference.scratch
        + reference.births
        + reference.reserve;
    assert_eq!(reference.peak_bytes, fixed);

    let torch = admit(&world, ControllerChoice::Torch, None, 0).expect("admitted");
    print(&torch);
    assert!(batched > 0);
    assert_eq!(torch.scratch, footprint.scratch + batched);
    assert_eq!(torch.backend, torch.budget_bytes - (fixed + batched));
    assert_eq!(torch.peak_bytes, torch.budget_bytes);

    // Installing the backend reserves exactly what was charged for it.
    let configured = configure(&mut world, None, ControllerChoice::Torch, None).expect("admitted");
    assert_eq!(configured, torch);
    assert_eq!(world.footprint().scratch, torch.scratch);
    assert_eq!(world.allocated().scratch, torch.scratch);
}

/// A budget the terms other than the backend's exceed is refused, naming
/// the shortfall, before the run directory exists.
#[test]
fn a_budget_below_the_terms_is_refused_before_anything_is_created() {
    let _serial = serial();
    let base = preset();
    let genomes = base.config().execution.maximum_allocated_genome_bytes;
    // Room for a checkpoint (FL-038's admission passes) and not the rest.
    let config = preset_with(&[
        ("maximum_total_bytes", genomes + (8 << 20)),
        ("checkpoint_retained_bytes", 4 << 20),
    ]);
    let run_dir = fresh("refused");
    let mut persistence = Persistence::new(&run_dir, &config);
    persistence.mode = CheckpointMode::PauseAndStream;
    let result = run_with(
        &config,
        options(4, ControllerChoice::Cpu),
        &[],
        Some(&persistence),
        |_: &Record| {},
    );
    match result {
        Err(CoreError::BudgetExhausted {
            budget,
            required,
            available,
        }) => {
            println!("refused: {budget}: {required} > {available}");
            assert!(budget.starts_with("peak memory"), "{budget}");
            assert_eq!(available, genomes + (8 << 20));
            assert!(required > available);
        }
        other => panic!("expected a peak-memory refusal, got {other:?}"),
    }
    assert!(!run_dir.exists(), "nothing is created before admission");
}

/// With the budget leaving the CPU backend 48 MiB, about four shards of the
/// preset's 4,096 genomes, it holds no more than that, defers the rest to
/// the reference, and the run reaches the reference's digest. The start
/// record carries the admission and the end record the backend's peak.
#[test]
fn a_small_backend_budget_defers_and_never_changes_the_run() {
    let _serial = serial();
    let roomy = admitted(&preset(), ControllerChoice::Torch);
    let fixed = roomy.peak_bytes - roomy.backend;
    let grant = 48 << 20;
    let config = preset_with(&[("maximum_total_bytes", fixed + grant)]);
    let ticks = 24;

    let reference = records(&config, options(ticks, ControllerChoice::Cpu));
    let tight = records(&config, options(ticks, ControllerChoice::Torch));
    let memory = &record(&tight, "start")["memory"];
    let end = record(&tight, "end");
    let controllers = &end["controllers"];
    println!("memory {memory}\ncontrollers {controllers}");
    assert_eq!(number(&memory["backend"]), grant);
    assert_eq!(number(&memory["peak_bytes"]), fixed + grant);
    let peak = number(&controllers["resident_peak_bytes"]);
    assert!(peak <= grant, "the backend held {peak} of {grant}");
    assert!(peak > grant / 2, "the backend filled its budget: {peak}");
    assert!(number(&controllers["deferred"]) > 0, "{controllers}");
    assert!(number(&controllers["batched"]) > 0, "{controllers}");
    assert_eq!(controllers["failure"], Value::Null);
    assert_eq!(
        end["digest"],
        record(&reference, "end")["digest"],
        "the budget changed the run"
    );
    // The reference run's record says it has no backend term.
    assert_eq!(number(&record(&reference, "start")["memory"]["backend"]), 0);
}

/// A full population (capacity 4,096, the founders) stepped on the CPU
/// backend: the most heap the world and its backend hold, from founding
/// through 48 ticks, is within the admitted terms with the genomes at the
/// most bytes they actually held. Neither the reserve nor the checkpoint
/// term is counted, so the bound is the world's and the backend's own.
#[test]
fn a_full_population_holds_no_more_heap_than_its_terms() {
    let _serial = serial();
    let config = preset_with(&[("maximum_count", 4_096)]);
    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let mut world = found(&config).expect("founds");
    let admission = configure(&mut world, None, ControllerChoice::Torch, None).expect("admitted");
    let founded = world.allocated();
    let mut genomes = world.quota().allocated_bytes();
    for _ in 0..48 {
        match world.step().expect("steps") {
            Stepped::Published(_) => {}
            Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
        }
        genomes = genomes.max(world.quota().allocated_bytes());
        // Nothing reserved for the full population grows.
        let now = world.allocated();
        assert_eq!(now.field, founded.field);
        assert_eq!(now.scratch, founded.scratch);
        assert!(now.state <= admission.state);
    }
    let peak = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
    let bound = admission.state
        + admission.field
        + admission.scratch
        + admission.births
        + genomes
        + admission
            .backend
            .min(world.controller_report().resident_peak_bytes);
    print(&admission);
    println!(
        "live {}: heap peak {:.1} MiB; bound {:.1} MiB (genomes {:.1}, backend held {:.1})",
        world.population().len(),
        mib(peak),
        mib(bound),
        mib(genomes),
        mib(world.controller_report().resident_peak_bytes),
    );
    assert_eq!(
        world.population().len(),
        4_096,
        "the population stayed full"
    );
    assert!(
        peak <= bound,
        "heap peak {peak} above the admitted terms {bound}"
    );
}

/// What a restore holds for a moment beyond the world it builds and the
/// container it reads: the configuration's parse and the restored
/// organisms' entrant and genome lists. No term counts it; like every
/// restore's (resume, branch, inspect), it is the reserve's. Declared here
/// at 1 MiB; 0.39 MiB was measured for the package below.
const RESTORE_ALLOWANCE: u64 = 1 << 20;

/// What a restore holds for a moment for each organism it restores: its
/// entries in the genome and entrant lists, and the population built from
/// them. Like [`RESTORE_ALLOWANCE`], the reserve's. Declared here at 640
/// bytes: fitted to two restores (the preset's 4,096 organisms at tick 8,
/// 2.23 MiB beyond the world and what was held of the checkpoint, and the
/// package's 469, 0.37 MiB), it is about 538 bytes an organism and
/// 0.13 MiB besides.
const RESTORED_ORGANISM_BYTES: u64 = 640;

/// A transplant's package term (FL-042): its restored world and what its
/// restore held beside it. The preset's world, 8 ticks on, cropped to a
/// disk of radius 24 about its centre and written as a package, is read
/// back. The restore holds the retained chunks and one field or genome
/// window (FL-043). The reading's peak
/// is within the term and the restore's allowance. The restored world keeps
/// its `held_bytes` to within 1%, and the manifest.
#[test]
fn a_package_is_read_within_its_term_and_keeps_its_held_bytes() {
    let _serial = serial();
    let dir = preset_package();
    let profile = NumericalProfile::reference_f32().expect("profile");
    let container = fs::read(dir.join(PACKAGE_WORLD_FILE)).expect("reads the container");
    let streamed: u64 = CheckpointManifest::parse(&container)
        .expect("a sealed prefix")
        .entries()
        .iter()
        .filter(|entry| matches!(entry.family, ChunkFamily::Genomes | ChunkFamily::Field))
        .map(|entry| entry.length)
        .sum();
    drop(container);
    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let (package, crop) = read_package(&dir, profile).expect("verifies");
    let reading = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
    let kept = u64::try_from(ALLOC.current_usage().saturating_sub(base)).expect("fits");
    let held = crop.held_bytes();
    let restored = crop.restored_bytes();
    let term = held + restored;
    println!(
        "a package of {} organisms: reading held {:.2} MiB at its peak against a term of {:.2} \
         (world {:.2}, restore {:.2} of its {:.2} MiB container); the world kept {:.2} MiB",
        crop.population().len(),
        mib(reading),
        mib(term),
        mib(held),
        mib(restored),
        mib(package.world.bytes),
        mib(kept),
    );
    assert!(!crop.population().is_empty(), "the disk holds organisms");
    assert_eq!(
        restored,
        package.world.bytes - streamed + CHECKPOINT_PAGE_BYTES as u64,
        "the restore held the retained chunks and one window"
    );
    assert!(
        reading <= term + RESTORE_ALLOWANCE,
        "reading held {reading} > its term {term} and the restore's allowance"
    );
    assert!(
        kept <= held + RESTORE_ALLOWANCE,
        "the world kept {kept} > its held bytes {held}"
    );
    assert!(
        kept >= held - held / 100,
        "the world kept {kept}, more than 1% under its held bytes {held}"
    );
}

/// A whole transplant (FL-042, FL-043) of [`preset_package`] into the
/// preset's host of 4,096 founders: the heap from reading the package to
/// the published record is within its admitted terms. The host's genomes
/// are counted at their actual bytes, not the quota's ceiling: its
/// founders' and the package's, which the graft rebuilds. The bound keeps
/// the reserve, which holds the store's and the catalog's heap and the
/// restore's temporaries. Its founding checkpoint is streamed: encoded
/// whole, it would hold the founders' parameters again, about 160 MiB.
#[test]
fn a_transplant_holds_no_more_heap_than_its_terms() {
    let _serial = serial();
    let dir = preset_package();
    let host = preset();
    let profile = NumericalProfile::reference_f32().expect("profile");
    let packaged = read_package(&dir, profile)
        .expect("verifies")
        .1
        .quota()
        .allocated_bytes();
    let founders = found(&host).expect("founds").quota().allocated_bytes();
    let run_dir = fresh("transplanted");
    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let record = transplant(
        &dir,
        &host,
        &run_dir,
        &TransplantOptions {
            at: [40.0, 88.0],
            contents: flife_cli::GraftContents::Whole,
            name: None,
            durability: StoreDurability::ProcessCrash,
        },
    )
    .expect("transplants");
    let peak = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
    let Record::Transplant { memory, .. } = record else {
        panic!("a transplant record");
    };
    print(&memory);
    let bound = memory.fixed_bytes() - memory.genomes + founders + packaged;
    println!(
        "a transplant held {:.1} MiB at its peak; bound {:.1} MiB (package {:.1}, genomes {:.1} of {:.1})",
        mib(peak),
        mib(bound),
        mib(memory.package),
        mib(founders + packaged),
        mib(memory.genomes),
    );
    assert!(
        peak <= bound,
        "heap peak {peak} above the admitted terms {bound}"
    );
}

/// The preset's run directory, 8 ticks on, checkpointed at ticks 0 and 8,
/// once: the directory and the tick-8 checkpoint's sequence number.
fn preset_run() -> (PathBuf, u64) {
    static RUN: std::sync::OnceLock<(PathBuf, u64)> = std::sync::OnceLock::new();
    RUN.get_or_init(|| {
        let config = preset();
        let run_dir = fresh("preset-run");
        let mut persistence = Persistence::new(&run_dir, &config);
        persistence.checkpoint_every = 8;
        persistence.durability = StoreDurability::ProcessCrash;
        let held = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&held);
        run_with(
            &config,
            options(8, ControllerChoice::Cpu),
            &[],
            Some(&persistence),
            move |record: &Record| {
                sink.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(serde_json::to_value(record).expect("a record serializes"));
            },
        )
        .expect("the run ends");
        let records = held.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let last = records
            .iter()
            .rev()
            .find(|record| record["record"] == "checkpoint")
            .expect("a checkpoint record");
        assert_eq!(number(&last["tick"]), 8);
        (run_dir, number(&last["sequence"]))
    })
    .clone()
}

/// A branch (FL-039) streams its founding checkpoint (FL-043): from opening
/// the parent to its record, it holds no more heap than restoring the
/// parent's checkpoint does (the restored world, and what the restore held
/// of the checkpoint: all but its field and genome chunks, and one window)
/// and one stream's fixed bytes. Encoded whole, the founding checkpoint held
/// a second container beside the world, and its encoder's genome chunk
/// buffer grown by doubling: 696.7 MiB against a restore, which then held
/// its container whole, of 438.6 MiB. The parent's chunks are still linked,
/// not copied.
#[test]
fn a_branch_holds_no_more_heap_than_its_restore() {
    let _serial = serial();
    let config = preset();
    let (run_dir, sequence) = preset_run();
    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let world = restore_checkpoint(&run_dir, &config, sequence).expect("restores");
    let restoring = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
    let (held, restored) = (world.held_bytes(), world.restored_bytes());
    drop(world);

    let out = fresh("branched");
    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let record = branch(
        &run_dir,
        &out,
        &BranchOptions {
            at: Some(8),
            name: None,
            commands: Vec::new(),
            durability: StoreDurability::ProcessCrash,
        },
    )
    .expect("branches");
    let branching = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
    let Record::Branch { chunks, bytes, .. } = record else {
        panic!("a branch record");
    };
    println!(
        "a restore held {:.2} MiB at its peak (the world {:.2}, {:.2} of its {:.2} MiB \
         container); a branch {:.2} MiB, {} chunks linked and {} written",
        mib(restoring),
        mib(held),
        mib(restored),
        mib(bytes),
        mib(branching),
        chunks.linked,
        chunks.written,
    );
    assert!(chunks.linked > 0, "the parent's chunks are linked");
    assert!(
        branching <= restoring + CHECKPOINT_FIXED_BYTES,
        "a branch's heap peak {branching} above its restore's {restoring} and a stream's fixed \
         bytes"
    );
}

/// A package (FL-042) streams its container to its file (FL-043): cutting a
/// disk of radius 64 about the centre of the preset's world, 8 ticks on,
/// holds no more heap than cropping that disk does, and one stream's fixed
/// bytes. Cropping, and the crop it makes, hold no more than
/// `World::crop_bytes`, which discover admits before it crops. Encoded whole, the container was held twice beside the crop (each
/// chunk in its own buffer, then all of them copied into it): `flife
/// discover` of that disk with its package peaked at 775.3 MiB against a
/// restore of 438.6 MiB. The file is, byte for byte, the crop's checkpoint
/// encoded whole, and the manifest names its size and SHA-256.
#[test]
fn a_package_holds_no_more_heap_than_its_crop() {
    let _serial = serial();
    let config = preset();
    let (run_dir, sequence) = preset_run();
    let world = restore_checkpoint(&run_dir, &config, sequence).expect("restores");
    let disk = Disk {
        center: [64.0, 64.0],
        radius: 64.0,
    };
    let bound = world
        .crop_bytes(disk.center, disk.radius)
        .expect("bounds the crop");
    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let (crop, _) = world.cropped(disk.center, disk.radius).expect("crops");
    let cropping = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
    let held = crop.held_bytes();
    assert!(
        cropping <= bound && held <= bound,
        "cropping's heap peak {cropping}, or the crop's {held}, above World::crop_bytes's {bound}"
    );
    let mut whole = CheckpointWriter::new(&crop.config().config().model);
    crop.write_checkpoint(&mut whole).expect("encodes");
    let expected = whole.finish().expect("encodes whole");
    drop(crop);
    let dir = fresh("package-r64");
    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let package = write_package(
        &dir,
        &world,
        disk,
        PackageSource {
            run_dir: "memory-admission".into(),
            session: 1,
            sequence,
            tick: world.tick().get(),
            checkpoint_sha256: String::new(),
            config_sha256: config.config_hash().to_hex(),
        },
        StoreDurability::ProcessCrash,
    )
    .expect("writes the package");
    let packaging = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
    println!(
        "a package of {} organisms: cropping held {:.2} MiB at its peak (the crop {:.2}, \
         its bound {:.2}); packaging {:.2} MiB, its container {:.2}",
        package.organisms,
        mib(cropping),
        mib(held),
        mib(bound),
        mib(packaging),
        mib(package.world.bytes),
    );
    assert!(
        packaging <= cropping + CHECKPOINT_FIXED_BYTES,
        "packaging's heap peak {packaging} above cropping's {cropping} and a stream's fixed bytes"
    );
    let written = fs::read(dir.join(PACKAGE_WORLD_FILE)).expect("reads the container");
    assert!(
        written == expected,
        "the container is the crop's checkpoint encoded whole"
    );
    assert_eq!(package.world.bytes, written.len() as u64);
    assert_eq!(package.world.sha256, Sha256Digest::of(&written).to_hex());
}

/// What [`resumed`] returns.
struct Resumed {
    run_dir: PathBuf,
    /// The resume's records, or its refusal.
    outcome: Result<Vec<Value>, CoreError>,
}

/// The preset's run under `config` to tick 8, checkpointed at 0 and 8 with
/// `pause-and-stream`, in a new directory `name`; then resumed to tick 9.
fn resumed(config: &ValidatedConfig, name: &str) -> Resumed {
    let run_dir = fresh(name);
    let mut persistence = Persistence::new(&run_dir, config);
    persistence.checkpoint_every = 8;
    persistence.durability = StoreDurability::ProcessCrash;
    persistence.mode = CheckpointMode::PauseAndStream;
    run_with(
        config,
        options(8, ControllerChoice::Cpu),
        &[],
        Some(&persistence),
        |_| {},
    )
    .expect("the run ends");
    let held = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&held);
    let resumed = resume(
        &run_dir,
        &ResumeOptions {
            until: Until::Tick(9),
            every: 0,
            cpu_workers: None,
            controllers: ControllerChoice::Cpu,
            checkpoint_every: None,
            durability: StoreDurability::ProcessCrash,
            checkpoint_mode: None,
            retained_bytes: None,
            metrics_every: 0,
            trace_ancestry: false,
        },
        move |record: &Record| {
            sink.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(serde_json::to_value(record).expect("a record serializes"));
        },
    );
    let records = held.lock().unwrap_or_else(PoisonError::into_inner).clone();
    Resumed {
        run_dir,
        outcome: resumed.map(|_| records),
    }
}

/// Checkpoint `sequence` in `run_dir`'s store: its length whole, and
/// without the field and genome chunks.
fn stored_lengths(run_dir: &Path, sequence: u64) -> (u64, u64) {
    let store = ChunkStore::open(
        run_dir.join(flife_cli::STORE_DIR),
        StoreDurability::ProcessCrash,
    )
    .expect("opens the store");
    let container = store.load(sequence).expect("loads the checkpoint").len() as u64;
    let (held, _) = store
        .load_streams(sequence, &[ChunkFamily::Field, ChunkFamily::Genomes])
        .expect("loads retained chunks");
    (container, held.len() as u64)
}

/// A resumed run's restore (FL-043) streams its field and genome chunks, and is
/// admitted, as a phase of its own, for what it held: the checkpoint
/// without those chunks and one page-sized window (each of the preset's
/// genome records is smaller than a page), not the container. The preset's
/// run, checkpointed at tick 8 with `pause-and-stream`, is resumed under its
/// own budget: the start record's `restore` is exactly that, the restore's
/// phase is smaller than the run's, and the run's phase is the peak. Held
/// whole, the container would have made the restore's phase the peak, about
/// 100 MiB above the run's. At a budget of exactly the run's phase, which
/// such a restore exceeded, the resume is admitted.
#[test]
fn a_resume_streams_its_genomes_and_admits_what_it_held() {
    let _serial = serial();
    // No term depends on the budget, and every budget here has as many
    // digits as the preset's, so the container (which holds the
    // configuration's text) is as long under each.
    let probe = resumed(&preset(), "restore-probe");
    let records = probe.outcome.expect("resumes");
    let resumed_from = &record(&records, "resume")["checkpoint"];
    assert_eq!(number(&resumed_from["tick"]), 8, "{resumed_from}");
    let (container, held) = stored_lengths(&probe.run_dir, number(&resumed_from["sequence"]));
    let window = CHECKPOINT_PAGE_BYTES as u64;
    let memory = &record(&records, "start")["memory"];
    let term = |name: &str| number(&memory[name]);
    assert_eq!(term("restore"), held + window, "{memory}");
    let restoring = term("genomes")
        + term("state")
        + term("field")
        + term("scratch")
        + term("restore")
        + term("reserve");
    let running = term("genomes")
        + term("state")
        + term("field")
        + term("scratch")
        + term("births")
        + term("render")
        + term("checkpoint")
        + term("package")
        + term("reserve");
    let whole = restoring - term("restore") + container;
    println!(
        "a resume of the preset at tick 8: restoring {:.2} MiB ({:.2} held and a {:.2} window of \
         a {:.2} MiB container; {:.2} had it held the container), running {:.2} MiB",
        mib(restoring),
        mib(held),
        mib(window),
        mib(container),
        mib(whole),
        mib(running),
    );
    assert!(restoring < running, "{memory}");
    assert_eq!(term("peak_bytes"), running, "{memory}");
    assert!(
        running < whole,
        "the whole container would have been the peak"
    );
    let digits = |budget: u64| budget.to_string().len();
    assert_eq!(digits(running), digits(term("budget_bytes")));

    let exact = resumed(
        &preset_with(&[("maximum_total_bytes", running)]),
        "restore-exact",
    );
    let records = exact.outcome.expect("resumes at its run's phase");
    let memory = &record(&records, "start")["memory"];
    let term = |name: &str| number(&memory[name]);
    assert_eq!(term("restore"), held + window, "{memory}");
    assert_eq!(
        (term("budget_bytes"), term("peak_bytes")),
        (running, running),
        "{memory}"
    );
}

/// A restore streams its field and genome chunks (FL-043): restoring the preset's
/// checkpoint at tick 8 holds the world it builds, what it held of the
/// checkpoint (all but those chunks, and one window: the world's
/// `restored_bytes`) and the restore's temporaries, not the container,
/// which it held whole before: 438.58 MiB, the world's 274.05 and the
/// container's 161.30.
#[test]
fn a_restore_holds_its_world_and_one_window_not_its_container() {
    let _serial = serial();
    let config = preset();
    let (run_dir, sequence) = preset_run();
    let (container, held) = stored_lengths(&run_dir, sequence);
    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let world = restore_checkpoint(&run_dir, &config, sequence).expect("restores");
    let restoring = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
    let (built, restored) = (world.held_bytes(), world.restored_bytes());
    let organisms = world.population().len() as u64;
    let rest = restoring.saturating_sub(built + restored);
    println!(
        "a restore of {organisms} organisms held {:.2} MiB at its peak: the world {:.2}, {:.2} of \
         the checkpoint (of {:.2}) and the rest {:.2} ({} bytes an organism)",
        mib(restoring),
        mib(built),
        mib(restored),
        mib(container),
        mib(rest),
        rest / organisms,
    );
    assert_eq!(restored, held + CHECKPOINT_PAGE_BYTES as u64);
    let allowance = RESTORE_ALLOWANCE + organisms * RESTORED_ORGANISM_BYTES;
    assert!(
        restoring <= built + restored + allowance,
        "a restore's heap peak {restoring} above its world {built}, what it held of the \
         checkpoint {restored} and the restore's allowance {allowance}"
    );
}

/// The preset's world, 8 ticks on, cropped to a disk of radius 24 about its
/// centre and written as a package, once.
fn preset_package() -> PathBuf {
    static PACKAGE: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    PACKAGE.get_or_init(write_preset_package).clone()
}

fn write_preset_package() -> PathBuf {
    let config = preset();
    let mut world = found(&config).expect("founds");
    for _ in 0..8 {
        match world.step().expect("steps") {
            Stepped::Published(_) => {}
            Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
        }
    }
    let dir = fresh("package");
    write_package(
        &dir,
        &world,
        Disk {
            center: [64.0, 64.0],
            radius: 24.0,
        },
        PackageSource {
            run_dir: "memory-admission".into(),
            session: 1,
            sequence: 1,
            tick: world.tick().get(),
            checkpoint_sha256: String::new(),
            config_sha256: config.config_hash().to_hex(),
        },
        StoreDurability::ProcessCrash,
    )
    .expect("writes the package");
    dir
}

/// The staging term against the heaviest tick a test can make: 512 founders
/// of a capacity of 4,096, and at tick 0 an introduction of the other 3,584,
/// which stages an entrant and an event for each. What the step holds above
/// what the world held before it is at most the staging term, the
/// introduced genomes' parameters (charged to the genome quota) and the
/// state's room to grow to its bound.
#[test]
fn a_filling_introduction_stays_within_the_staging_term() {
    let _serial = serial();
    let config = preset_with(&[("initial_count", 512), ("maximum_count", 4_096)]);
    let mut world = found(&config).expect("founds");
    configure(&mut world, None, ControllerChoice::Cpu, None).expect("admitted");
    let footprint = world.footprint();
    let state = world.allocated().state;
    let genomes = world.quota().allocated_bytes();
    let introduce = Intervention::IntroduceOrganisms {
        cell: [0, 0],
        count: 3_584,
        energy: 2.0,
    };
    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let report = match world.step_with(&[introduce]).expect("steps") {
        Stepped::Published(report) => report,
        Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    };
    let held = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
    assert_eq!(report.introductions.len(), 3_584, "the population filled");
    assert!(
        report.deaths.is_empty() && report.births.is_empty(),
        "tick 0 only introduces"
    );
    let introduced = world.quota().allocated_bytes() - genomes;
    let room = footprint.state - state;
    println!(
        "a filling introduction held {:.2} MiB above the world: staging {:.2}, introduced genomes {:.2}, \
         state room {:.2}",
        mib(held),
        mib(footprint.staging),
        mib(introduced),
        mib(room),
    );
    assert!(
        held <= footprint.staging + introduced + room,
        "the step held {held} > staging {} + genomes {introduced} + state room {room}",
        footprint.staging
    );
}

/// The staging term against the heaviest ticks of births a test can make:
/// 2,048 founders of a capacity of 4,096, each with 64 energy, no cooldown
/// and an attempt rate so high that an attempt's probability rounds to
/// one, so every founder attempts in the first tick with attempts. Each
/// attempt stages its request, its mutation candidates and its records at
/// once. With the preset's mutation every attempt is a birth; with
/// mutation all but off every candidate is an effective no-op, so every
/// attempt tries all its candidates and is rejected. What that step holds above
/// what the world held before it is at most the staging term, the
/// children's genomes' parameters (charged to the genome quota) and the
/// state's room to grow to its bound, on one worker and on eight, whose
/// lanes run the tick's parallel phases; the eight workers' world is the
/// one worker's, digest for digest.
#[test]
fn a_tick_of_births_stays_within_the_staging_term() {
    let _serial = serial();
    let crowded = [
        ("initial_count", "2048"),
        ("maximum_count", "4096"),
        ("initial_energy", "64.0"),
        ("maximum_attempt_rate_per_second", "1.0e9"),
        ("cooldown_seconds", "0.0"),
    ];
    // Validation refuses a mutation no operator can change a genome with,
    // so one is left on at a rate no draw reaches.
    let unmutated = [
        ("probability_per_birth", "0.0"),
        ("weight_probability", "0.0"),
        ("replacement_probability", "1.0e-300"),
        ("chemistry_standard_deviation", "0.0"),
        ("sensing_log_scale_standard_deviation", "0.0"),
    ];
    let mut digests = Vec::new();
    for (rejecting, workers) in [(false, 1), (true, 1), (false, 8), (true, 8)] {
        let mut pairs = crowded.to_vec();
        if rejecting {
            pairs.extend(unmutated);
        }
        let config = preset_with_values(&pairs);
        let candidates = config
            .config()
            .mutation
            .maximum_candidate_proposals_per_birth;
        let mut world = found(&config).expect("founds");
        configure(
            &mut world,
            NonZeroUsize::new(workers),
            ControllerChoice::Cpu,
            None,
        )
        .expect("admitted");
        assert_eq!(world.cpu_workers(), workers);
        let footprint = world.footprint();
        let mut stepped = false;
        for _ in 0..16 {
            let state = world.allocated().state;
            let genomes = world.quota().allocated_bytes();
            let live = world.population().len();
            let base = ALLOC.current_usage();
            ALLOC.reset_peak_usage();
            let report = match world.step().expect("steps") {
                Stepped::Published(report) => report,
                Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
            };
            let held = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
            if report.attempted == 0 {
                continue;
            }
            assert!(report.deaths.is_empty(), "no founder dies with 64 energy");
            let born = world.quota().allocated_bytes() - genomes;
            let room = footprint.state - state;
            println!(
                "{workers} workers: {} births and {} rejected of {live} live ({} attempted, up to \
                 {candidates} candidates each) held {:.2} MiB above the world: staging {:.2}, \
                 children's genomes {:.2}, state room {:.2}",
                report.births.len(),
                report.rejected.len(),
                report.attempted,
                mib(held),
                mib(footprint.staging),
                mib(born),
                mib(room),
            );
            let (made, unmade) = if rejecting {
                (report.rejected.len(), report.births.len())
            } else {
                (report.births.len(), report.rejected.len())
            };
            assert!(
                made == live && unmade == 0,
                "{} births and {} rejected of {live}: not the heaviest tick",
                report.births.len(),
                report.rejected.len()
            );
            assert!(
                held <= footprint.staging + born + room,
                "the step held {held} > staging {} + genomes {born} + state room {room}",
                footprint.staging
            );
            stepped = true;
            break;
        }
        assert!(stepped, "no attempts in 16 ticks");
        digests.push((rejecting, workers, world.tick(), world.digest()));
    }
    for (rejecting, workers, tick, digest) in &digests[2..] {
        assert!(
            digests[..2].contains(&(*rejecting, 1, *tick, *digest)),
            "{workers} workers (rejecting {rejecting}) left a different world at {tick:?}"
        );
    }
}

/// What `flife render`'s observers hold: the most heap a render of the
/// preset holds is at most what the same world, stepped the same ticks
/// without observers, holds plus the admitted render term.
#[test]
fn a_render_holds_no_more_heap_than_a_plain_run_and_its_render_term() {
    let _serial = serial();
    let config = preset();
    let ticks = 8;
    let workers = NonZeroUsize::new(4);

    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    {
        let mut world = found(&config).expect("founds");
        configure(&mut world, workers, ControllerChoice::Cpu, None).expect("admitted");
        for _ in 0..ticks {
            assert!(matches!(
                world.step().expect("steps"),
                Stepped::Published(_)
            ));
        }
    }
    let plain = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");

    for (size, style) in [
        ([1280, 720], Style::default()),
        (
            [1280, 720],
            Style {
                particles: flife_cli::Particles::Density,
                field: true,
                ..Style::default()
            },
        ),
    ] {
        let options = RenderOptions {
            ticks,
            every: 2,
            size,
            out: fresh("render-frames"),
            cpu_workers: workers,
            controllers: ControllerChoice::Cpu,
            render_threads: NonZeroUsize::new(4).expect("four"),
            video: None,
            recording: false,
            fps: 30,
            style,
            camera: None,
        };
        let mut admitted = None;
        let base = ALLOC.current_usage();
        ALLOC.reset_peak_usage();
        render(&config, &options, |record| {
            if let RenderRecord::Start { memory, .. } = record {
                admitted = Some(memory.render);
            }
        })
        .expect("renders");
        let peak = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
        let term = admitted.expect("a start record");
        println!(
            "{size:?} {}: render heap peak {:.2} MiB; plain run {:.2} MiB + render term {:.2} MiB \
             = {:.2} MiB; observers held {:.2} MiB above the plain run",
            style.particles.name(),
            mib(peak),
            mib(plain),
            mib(term),
            mib(plain + term),
            mib(peak.saturating_sub(plain)),
        );
        assert!(
            peak <= plain + term,
            "render held {peak} > plain run {plain} + render term {term}"
        );
    }
}

/// The reserve (FL-043), measured: what `flife run` holds beyond its world.
/// The preset run headless on the CPU reference, with its records kept,
/// holds at most [`RESERVE_BYTES`] more heap than the same world founded,
/// admitted and stepped the same ticks directly. The difference is the
/// runtime's, the session's and the records'. A Metal driver's own heap is
/// not in it: the driver allocates outside Rust's allocator.
#[test]
fn a_runs_own_heap_beyond_its_world_is_within_the_reserve() {
    let _serial = serial();
    let config = preset();
    for ticks in [8, 64] {
        let base = ALLOC.current_usage();
        ALLOC.reset_peak_usage();
        let digest = {
            let mut world = found(&config).expect("founds");
            configure(&mut world, None, ControllerChoice::Cpu, None).expect("admitted");
            for _ in 0..ticks {
                assert!(matches!(
                    world.step().expect("steps"),
                    Stepped::Published(_)
                ));
            }
            world.digest().to_hex()
        };
        let world = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");

        let base = ALLOC.current_usage();
        ALLOC.reset_peak_usage();
        let records = records(&config, options(ticks, ControllerChoice::Cpu));
        let run = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
        assert_eq!(record(&records, "end")["digest"], digest.as_str());
        let beyond = run.saturating_sub(world);
        println!(
            "{ticks} ticks: the run's heap peak {:.2} MiB, its world's {:.2} MiB: {:.2} MiB beyond, \
             of a {:.0} MiB reserve ({} records)",
            mib(run),
            mib(world),
            mib(beyond),
            mib(RESERVE_BYTES),
            records.len()
        );
        assert!(
            beyond <= RESERVE_BYTES,
            "the run held {beyond} beyond its world, past the reserve"
        );
    }
}

/// One frame being encoded holds no more than its allowance: on noise,
/// which leaves the compressor no match and so the most tokens and the
/// longest stream, and on a flat frame, from 96 x 64 to 1920 x 1080. The
/// frame's own pixels are counted with the encoder's working set.
#[test]
fn a_frames_encoding_holds_no_more_than_its_allowance() {
    let _serial = serial();
    for size in [[96_u32, 64_u32], [640, 360], [1280, 720], [1920, 1080]] {
        let [width, height] = size;
        let pixels = u64::from(width) * u64::from(height);
        let mut noise = vec![0_u8; usize::try_from(pixels * 4).expect("fits")];
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for byte in &mut noise {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = state.to_le_bytes()[3];
        }
        let flat = vec![7_u8; noise.len()];
        for (name, rgba) in [("noise", &noise), ("flat", &flat)] {
            let base = ALLOC.current_usage();
            ALLOC.reset_peak_usage();
            let png = fmn_codec::png::encode_rgba8(
                width,
                height,
                rgba,
                fmn_codec::CompressionLevel::Fast,
            );
            let held =
                u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits") + pixels * 4;
            let allowance = encoding_bytes(size, 1);
            println!(
                "{width}x{height} {name}: held {held} B ({:.1} B/px), allowance {allowance} B, png {} B",
                held as f64 / pixels as f64,
                png.len()
            );
            assert!(
                held <= allowance,
                "{width}x{height} {name}: {held} > {allowance}"
            );
        }
    }
}

/// Render's observer term is its feed's slots, its view's buffers, one
/// frame's job, the CPU route's frame buffers and the frames being encoded.
/// A budget with room for only two encoders gets two, and one short of
/// room for one is refused.
#[test]
fn a_renders_term_is_its_observers_and_a_short_budget_encodes_fewer_frames() {
    let _serial = serial();
    let size = [320, 180];
    let threads = NonZeroUsize::new(2).expect("two");
    // The observers render makes, made the same way.
    let world = found(&preset()).expect("founds");
    let publisher = flife_render::Publisher::new(&world, 3, || {}).expect("a publisher");
    let lease = publisher
        .feed()
        .viewer(1)
        .expect("a viewer")
        .latest()
        .expect("the founding epoch");
    let mut view = flife_manim::WorldView::for_epoch(&lease, size, [0, 0, 0]).expect("a view");
    // As render configures it: the preset's bloom (FL-019), whose row sums
    // the CPU route holds.
    let config = preset();
    let presentation = &config.config().presentation;
    assert!(presentation.bloom_enabled);
    view.set_bloom(Some(presentation.bloom_strength))
        .expect("the preset's bloom");
    assert_eq!(view.bloom_bytes(size), 320 * 180 * 16);
    let drawing = publisher.reserved_bytes()
        + view.reserved_bytes()
        + view.frame_bytes()
        + view.offline_bytes(threads.get());
    drop(lease);

    let start = |config: &ValidatedConfig| {
        let options = RenderOptions {
            ticks: 0,
            every: 1,
            size,
            out: fresh("render-term"),
            cpu_workers: None,
            controllers: ControllerChoice::Cpu,
            render_threads: threads,
            video: None,
            recording: false,
            fps: 30,
            style: Style::default(),
            camera: None,
        };
        let mut admitted = None;
        render(config, &options, |record| {
            if let RenderRecord::Start {
                memory, encoders, ..
            } = record
            {
                admitted = Some((memory.clone(), *encoders));
            }
        })
        .map(|()| admitted.expect("a start record"))
    };
    let (memory, encoders) = start(&preset()).expect("admitted");
    print(&memory);
    assert_eq!(encoders, flife_cli::ENCODERS);
    assert_eq!(memory.render, drawing + encoding_bytes(size, encoders));
    let others = memory.fixed_bytes() - memory.render;

    let two = preset_with(&[(
        "maximum_total_bytes",
        others + drawing + encoding_bytes(size, 2),
    )]);
    let (memory, encoders) = start(&two).expect("admitted with fewer encoders");
    assert_eq!(encoders, 2);
    assert_eq!(memory.render, drawing + encoding_bytes(size, 2));
    assert_eq!(memory.peak_bytes, memory.budget_bytes);

    let short = preset_with(&[(
        "maximum_total_bytes",
        others + drawing + encoding_bytes(size, 1) - 1,
    )]);
    match start(&short) {
        Err(CoreError::BudgetExhausted { budget, .. }) => {
            assert!(budget.starts_with("peak memory"), "{budget}");
        }
        other => panic!("expected a peak-memory refusal, got {other:?}"),
    }
}

/// The preset at its population ceiling (16,384), as the view sees it.
fn full_epoch() -> flife_render::Epoch {
    let config = preset_with(&[("initial_count", 16_384), ("maximum_count", 16_384)]);
    let world = found(&config).expect("founds");
    let epoch = flife_render::Epoch::standalone(&world).expect("an epoch");
    assert_eq!(epoch.len(), 16_384);
    epoch
}

/// The view's own buffers, measured: made for a full world, shown in
/// points and then in density (so each texture is built while the last
/// one is held), a view holds no more heap than its reserved bytes.
#[test]
fn a_views_own_buffers_hold_no_more_heap_than_its_reserved_bytes() {
    let _serial = serial();
    let epoch = full_epoch();
    for size in [[1280, 720], [3840, 2160]] {
        let base = ALLOC.current_usage();
        ALLOC.reset_peak_usage();
        let mut view = flife_manim::WorldView::for_epoch(&epoch, size, [0, 0, 0]).expect("a view");
        view.show(&epoch).expect("shows");
        view.show(&epoch).expect("shows again");
        view.set_style(Style {
            particles: flife_cli::Particles::Density,
            ..Style::default()
        });
        view.show(&epoch).expect("shows the density");
        view.show(&epoch).expect("shows the density again");
        let held = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
        let reserved = view.reserved_bytes();
        println!(
            "{size:?}: the view held {:.2} MiB of its {:.2} MiB",
            mib(held),
            mib(reserved)
        );
        assert!(
            held <= reserved,
            "{size:?}: the view held {held} > {reserved}"
        );
    }
}

/// FL-024: a view that draws text, measured as the Studio uses it: the
/// longest overlay laid out and shown, laid out again and shown in its
/// place (so one text is built while the last is held), and the view
/// zoomed twice (so its meshes are rebuilt while the last are held), at
/// two pixels a point. The view and the texts hold no more heap than its
/// reserved bytes; the font book is the host's, made before.
#[test]
fn a_view_that_draws_text_holds_no_more_heap_than_its_reserved_bytes() {
    let _serial = serial();
    let epoch = full_epoch();
    let font = flife_manim::HudFont::bundled().expect("the bundled fonts");
    // The Studio's longest overlay: the motion key (FL-019), and the
    // inspector panel (FL-021) with every count the largest written in full,
    // what the field offers the organism where it stands, what it sensed, its
    // activations and its recent transactions included.
    let longest = concat!(
        "running · tick 999,999,999,999\n",
        "99999 ticks/s · 99999.99× real time · 99999 fps\n",
        "motion ■ east ■ north ■ west ■ south ■ still, greyer is slower\n",
        "introduction brush · organism 999,999,999,999\n",
        "read at tick 999,999,999,999 · lineage 999,999,999,999 · generation 4,294,967,295\n",
        "energy 99999.99 · -99999.999/s · age 999,999,999,999 ticks\n",
        "speed 99999.99/s · heading 315°\n",
        "here: η -1.000 to +1.000 · gain 1.000 · toxicity 99999.999 a unit · asks 99999.9999 a tick\n",
        "hidden 128, 96 · 29,316 parameters\n",
        "reproduction 100.0% a tick · emission gate 1.00\n",
        "sensed at tick 999,999,999,999 · scale 99999.99 · field -99999.999\n",
        "gradient 99999.050 toward 315° · affinity·Z -99999.999\n",
        "activations at tick 999,999,999,999 · max |a| 1.00, 1.00 · mean |a| 1.00, 1.00
",
        "last 128 steps: uptake -99999.999 · maintenance -99999.999 · motion -99999.999
",
        "emission -99999.999 · 127 births -99999.999 · net -99999.999 · cooling to tick ",
        "999,999,999,999"
    );
    let swatches: Vec<_> = flife_manim::ColorMapping::Motion
        .legend(&[])
        .swatches
        .into_iter()
        .map(flife_manim::linear)
        .collect();
    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let mut view =
        flife_manim::WorldView::for_epoch(&epoch, [3840, 2160], [0, 0, 0]).expect("a view");
    view.set_pixels_per_point(2.0).expect("2x");
    view.enable_overlay();
    view.show(&epoch).expect("shows");
    let em = flife_manim::HUD_TEXT_POINTS * 2.0;
    let text = font
        .text_with_swatches(longest, em, &swatches)
        .expect("text");
    assert_eq!(text.left_out(), 0);
    view.set_overlay(Some(text)).expect("shows the text");
    let again = font
        .text_with_swatches(longest, em, &swatches)
        .expect("text again");
    view.set_overlay(Some(again)).expect("shows it again");
    for zoom in [3.0, 16.0] {
        let viewport = view
            .viewport()
            .zoomed_about([1500.0, 900.0], zoom)
            .expect("zooms");
        view.set_view(viewport).expect("looks");
    }
    view.show(&epoch).expect("shows again");
    let held = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
    let reserved = view.reserved_bytes();
    println!(
        "with text: the view held {:.2} MiB of its {:.2} MiB",
        mib(held),
        mib(reserved)
    );
    assert!(held <= reserved, "the view held {held} > {reserved}");
}

/// FL-033: a pan or zoom of the shown epoch keeps the field's and the
/// density's textures and moves only their quads, so a placement allocates
/// less than the smaller texture, the field's. A full world at 3840 x 2160,
/// in points and in density, through a zoom of 3, a pan and a zoom of 16.
#[test]
fn a_pan_or_zoom_allocates_no_layer_texture() {
    let _serial = serial();
    let epoch = full_epoch();
    let [x, y] = epoch.field().texels().map(u64::from);
    let field_texture = x * y * 16;
    for particles in [flife_cli::Particles::Points, flife_cli::Particles::Density] {
        let mut view =
            flife_manim::WorldView::for_epoch(&epoch, [3840, 2160], [0, 0, 0]).expect("a view");
        view.set_style(Style {
            particles,
            ..Style::default()
        });
        view.show(&epoch).expect("shows");
        for step in 0..3 {
            let viewport = view.viewport();
            let moved = match step {
                0 => viewport.zoomed_about([1500.0, 900.0], 3.0),
                1 => viewport.panned([17.0, -9.0]),
                _ => viewport.zoomed_about([900.0, 400.0], 16.0),
            }
            .expect("moves");
            view.set_view(moved).expect("looks");
            let base = ALLOC.current_usage();
            ALLOC.reset_peak_usage();
            view.place(&epoch).expect("places");
            let grew = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
            println!(
                "{particles:?}, move {step}: the placement allocated at most {grew} bytes \
                 (the field's texture is {field_texture})"
            );
            assert!(
                grew < field_texture,
                "{particles:?}, move {step}: {grew} bytes, a texture rebuilt"
            );
        }
    }
}

/// One frame on the CPU route, measured: a full world at 3840 x 2160 in
/// points and in density, and in points with the preset's bloom (FL-019),
/// on four threads, holds no more heap above the view than the view's
/// frame and offline bytes, which `flife render` and `flife discover`
/// charge together. A frame without a dot cloud keeps within each term:
/// its job within the frame's, its rendering within the offline term. A
/// cloud's dots are compiled when the frame is rendered, not in its job
/// (FrankenManim `DotCloudDraw`, FL-033), so the bytes the frame term
/// charges for them are held while rendering: such a frame is checked
/// against the two terms' sum.
#[test]
fn a_cpu_frame_holds_no_more_heap_than_the_views_frame_terms() {
    let _serial = serial();
    let epoch = full_epoch();
    for (particles, bloom) in [
        (flife_cli::Particles::Points, None),
        (flife_cli::Particles::Density, None),
        (flife_cli::Particles::Points, Some(0.15)),
    ] {
        let mut view =
            flife_manim::WorldView::for_epoch(&epoch, [3840, 2160], [0, 0, 0]).expect("a view");
        view.set_style(Style {
            particles,
            ..Style::default()
        });
        view.set_bloom(bloom).expect("a bloom");
        view.show(&epoch).expect("shows");
        let base = ALLOC.current_usage();
        ALLOC.reset_peak_usage();
        let draws = view.draws().expect("draws");
        let listed = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
        let clouds = draws
            .iter()
            .any(|draw| matches!(draw, fmn_render::ThreeDDraw::DotCloud(_)));
        drop(draws);
        assert!(
            listed <= view.frame_bytes() - view.preparation_limit(),
            "{}: the draw list held {listed} beyond the preparation's limit",
            particles.name()
        );
        let base = ALLOC.current_usage();
        ALLOC.reset_peak_usage();
        let job = view.job().expect("a job");
        let compiled = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
        drop(job);
        let base = ALLOC.current_usage();
        ALLOC.reset_peak_usage();
        let rgba = view.render_rgba8(4).expect("renders");
        let held = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
        drop(rgba);
        let offline = view.offline_bytes(4);
        println!(
            "{} (bloom {bloom:?}, clouds {clouds}): a 4K frame's draw list held {:.2} MiB; the frame \
             {:.2} of {:.2} MiB, its job {:.2} of {:.2} MiB, the rest {:.2} of {:.2} MiB",
            particles.name(),
            mib(listed),
            mib(held),
            mib(view.frame_bytes() + offline),
            mib(compiled),
            mib(view.frame_bytes()),
            mib(held - compiled),
            mib(offline),
        );
        assert!(
            compiled <= view.frame_bytes(),
            "{}: the job held {compiled}",
            particles.name()
        );
        assert!(
            held <= view.frame_bytes() + offline,
            "{}: the frame held {held} > {} + {offline}",
            particles.name(),
            view.frame_bytes()
        );
        if !clouds {
            assert!(
                held - compiled <= offline,
                "{}: rendering held {} above its job > {offline}",
                particles.name(),
                held - compiled
            );
        }
    }
}

/// FL-043: `flife branch` and `flife inspect` admit their restored worlds
/// against `[execution] maximum_total_bytes` (with `branch` also charging its
/// streamed founding checkpoint and refusing before creating the branch
/// directory).
#[test]
fn branch_and_inspect_refuse_over_budget_without_creating_files() {
    let _serial = serial();
    // Measure a 64-founder world's admission at 1 worker (used during the
    // initial run via CLI override) vs 16 workers (declared in config.toml and
    // used when `inspect`/`branch` restore it).
    let probe_config = preset_with(&[
        ("initial_count", 64),
        ("maximum_count", 128),
        ("cpu_workers", 16),
    ]);
    let probe_dir = fresh("branch-inspect-admit-probe");
    let mut probe_opts = options(4, ControllerChoice::Cpu);
    probe_opts.cpu_workers = NonZeroUsize::new(1);
    let mut probe_persist = Persistence::new(&probe_dir, &probe_config);
    probe_persist.checkpoint_every = 4;
    probe_persist.durability = StoreDurability::ProcessCrash;
    let _ =
        run_with(&probe_config, probe_opts, &[], Some(&probe_persist), |_| {}).expect("probe runs");

    // Restore at 16 workers (default from config) and measure exact peaks.
    let restored_16 = restore_checkpoint(&probe_dir, &probe_config, 1).expect("restores");
    let inspect_peak = restored_16
        .admit_memory(false, 0, 0)
        .expect("probe inspect fits")
        .peak_bytes;
    let branch_peak = restored_16
        .admit_memory(false, CHECKPOINT_FIXED_BYTES, 0)
        .expect("probe branch fits")
        .peak_bytes;
    let mut restored_1 = restore_checkpoint(&probe_dir, &probe_config, 1).expect("restores");
    restored_1
        .set_cpu_workers(NonZeroUsize::new(1).expect("1"))
        .expect("sets 1 worker");
    let run_1_peak = restored_1
        .admit_memory(false, CHECKPOINT_FIXED_BYTES, 0)
        .expect("probe 1-worker run fits")
        .peak_bytes;
    assert!(
        run_1_peak < branch_peak && inspect_peak < branch_peak,
        "1-worker run ({run_1_peak}) and inspect ({inspect_peak}) must sit below 16-worker branch ({branch_peak})"
    );

    // Case 1: budget = branch_peak - 1 (still >= run_1_peak and >= inspect_peak):
    // `run_with` on 1 worker succeeds, `inspect` succeeds, `branch` refuses
    // with BudgetExhausted and creates no run directory.
    let tight_branch_cfg = preset_with(&[
        ("initial_count", 64),
        ("maximum_count", 128),
        ("cpu_workers", 16),
        ("maximum_total_bytes", branch_peak - 1),
    ]);
    let tight_branch_dir = fresh("branch-inspect-admit-tight-branch");
    let mut opts = options(4, ControllerChoice::Cpu);
    opts.cpu_workers = NonZeroUsize::new(1);
    let mut persist = Persistence::new(&tight_branch_dir, &tight_branch_cfg);
    persist.checkpoint_every = 4;
    persist.durability = StoreDurability::ProcessCrash;
    let _ = run_with(&tight_branch_cfg, opts, &[], Some(&persist), |_| {})
        .expect("1-worker parent runs");

    let inspected = flife_cli::inspect(&tight_branch_dir, flife_cli::InspectOptions::default())
        .expect("inspect fits below branch_peak");
    assert_eq!(inspected.inspected.tick, 4);

    let child_dir = fresh("branch-inspect-admit-child");
    let branch_err = branch(
        &tight_branch_dir,
        &child_dir,
        &BranchOptions {
            at: Some(4),
            name: Some("too-tight".into()),
            commands: Vec::new(),
            durability: StoreDurability::ProcessCrash,
        },
    )
    .expect_err("branch one byte under peak must refuse");
    assert!(
        matches!(branch_err, CoreError::BudgetExhausted { .. }),
        "expected BudgetExhausted for branch, got {branch_err:?}"
    );
    assert!(
        !child_dir.exists(),
        "refused branch must not create its run directory"
    );

    // Case 2: budget = inspect_peak - 1 (still >= run_1_peak when 16-worker
    // scratch exceeds CHECKPOINT_FIXED_BYTES, or bump cpu_workers to 64 so
    // inspect_peak > run_1_peak): verify `inspect` also refuses at peak - 1.
    let wide_cfg = preset_with(&[
        ("initial_count", 64),
        ("maximum_count", 128),
        ("cpu_workers", 64),
    ]);
    let mut wide_world = found(&wide_cfg).expect("founds");
    let wide_inspect_peak = wide_world
        .admit_memory(false, 0, 0)
        .expect("wide inspect fits")
        .peak_bytes;
    wide_world
        .set_cpu_workers(NonZeroUsize::new(1).expect("1"))
        .expect("1 worker");
    let wide_run_1_peak = wide_world
        .admit_memory(false, CHECKPOINT_FIXED_BYTES, 0)
        .expect("wide 1-worker run fits")
        .peak_bytes;
    assert!(
        wide_run_1_peak < wide_inspect_peak,
        "64-worker inspect ({wide_inspect_peak}) must exceed 1-worker run ({wide_run_1_peak})"
    );
    let tight_inspect_cfg = preset_with(&[
        ("initial_count", 64),
        ("maximum_count", 128),
        ("cpu_workers", 64),
        ("maximum_total_bytes", wide_inspect_peak - 1),
    ]);
    let tight_inspect_dir = fresh("branch-inspect-admit-tight-inspect");
    let mut opts = options(4, ControllerChoice::Cpu);
    opts.cpu_workers = NonZeroUsize::new(1);
    let mut persist = Persistence::new(&tight_inspect_dir, &tight_inspect_cfg);
    persist.checkpoint_every = 4;
    persist.durability = StoreDurability::ProcessCrash;
    let _ = run_with(&tight_inspect_cfg, opts, &[], Some(&persist), |_| {})
        .expect("1-worker parent runs");

    let inspect_err = flife_cli::inspect(&tight_inspect_dir, flife_cli::InspectOptions::default())
        .expect_err("inspect one byte under peak must refuse");
    assert!(
        matches!(inspect_err, CoreError::BudgetExhausted { .. }),
        "expected BudgetExhausted for inspect, got {inspect_err:?}"
    );
}

/// The optional ancestry observer is charged before the run directory is
/// created. An insufficient observer budget refuses the invocation; it never
/// changes scientific population/genome quotas to make the observer fit.
#[test]
fn ancestry_is_charged_before_creating_a_run_directory() {
    let _serial = serial();
    let config = preset_with(&[("initial_count", 16), ("maximum_count", 128)]);
    let checkpointing = flife_cli::admit(
        &config,
        CheckpointMode::PauseAndStream,
        config.config().execution.checkpoint_retained_bytes,
    )
    .expect("checkpoint admission");
    let mut world = found(&config).expect("founds");
    let plain =
        admit(&world, ControllerChoice::Cpu, Some(&checkpointing), 0).expect("untraced world fits");
    world.trace_ancestry().expect("trace begins");
    let traced =
        admit(&world, ControllerChoice::Cpu, Some(&checkpointing), 0).expect("traced world fits");
    let bytes = world.ancestry_held().expect("index").bytes;
    assert!(bytes > 0);
    assert_eq!(traced.state, plain.state + bytes);
    assert!(traced.peak_bytes > plain.peak_bytes);

    let tight = preset_with(&[
        ("initial_count", 16),
        ("maximum_count", 128),
        ("maximum_total_bytes", traced.peak_bytes - 1),
    ]);
    let refused_dir = fresh("ancestry-admission-refused");
    let mut persistence = Persistence::new(&refused_dir, &tight);
    persistence.mode = CheckpointMode::PauseAndStream;
    persistence.durability = StoreDurability::ProcessCrash;
    let mut traced_options = options(0, ControllerChoice::Cpu);
    traced_options.trace_ancestry = true;
    let error = run_with(&tight, traced_options, &[], Some(&persistence), |_| {})
        .expect_err("one byte under the observer's peak must refuse");
    assert!(
        matches!(error, CoreError::BudgetExhausted { .. }),
        "{error:?}"
    );
    assert!(
        !refused_dir.exists(),
        "the refusal creates no run directory"
    );

    let finished = run_with(
        &tight,
        options(0, ControllerChoice::Cpu),
        &[],
        Some(&persistence),
        |_| {},
    )
    .expect("the identical configuration fits with the optional observer off");
    assert!(finished.closed.world.ancestry_held().is_none());
    assert_eq!(finished.closed.world.population().len(), 16);
}

/// FL-043: `--metrics-every > 0` charges `Tracker::bound_bytes` in
/// `MemoryAdmission::render` on `flife run` and `flife resume`, reduces the
/// controller backend grant accordingly, refuses one byte short before
/// creating a run directory, and bounds the tracker's actual measured heap
/// (including `Tracker::sample`) on a full population with introductions.
#[test]
fn metrics_tracker_is_charged_in_preflight_and_stays_within_its_term() {
    let _serial = serial();
    let config = preset();
    let world = found(&config).expect("the preset founds");
    let plain_cpu = admit(&world, ControllerChoice::Cpu, None, 0).expect("plain cpu fits");
    let plain_torch = admit(&world, ControllerChoice::Torch, None, 0).expect("plain torch fits");
    let tracker_term = flife_cli::Tracker::bound_bytes(&world, 0);
    assert!(tracker_term > 0, "tracker term must be nonzero");

    // 1. A run with metrics_every > 0 reports `render = tracker_term` and
    // reduces the backend grant by the exact same amount.
    let mut torch_opts = options(4, ControllerChoice::Torch);
    torch_opts.metrics_every = 2;
    let with_metrics = records(&config, torch_opts);
    let mem = &record(&with_metrics, "start")["memory"];
    assert_eq!(number(&mem["render"]), tracker_term);
    assert_eq!(
        number(&mem["backend"]),
        plain_torch.backend - tracker_term,
        "backend grant must shrink by the tracker's observer charge"
    );

    // 2. One byte under peak_with_metrics refuses `run_with --metrics-every`
    // before creating `run_dir`, while plain `metrics_every = 0` succeeds.
    let run_peak_with_metrics = plain_cpu.peak_bytes + tracker_term;
    let tight_run_cfg = preset_with(&[("maximum_total_bytes", run_peak_with_metrics - 1)]);
    let refused_dir = fresh("metrics-admit-refused-run");
    let mut refused_persist = Persistence::new(&refused_dir, &tight_run_cfg);
    refused_persist.checkpoint_every = 4;
    refused_persist.durability = StoreDurability::ProcessCrash;
    let mut refused_opts = options(4, ControllerChoice::Cpu);
    refused_opts.metrics_every = 2;
    let err = run_with(
        &tight_run_cfg,
        refused_opts,
        &[],
        Some(&refused_persist),
        |_| {},
    )
    .expect_err("run with metrics one byte short must refuse");
    assert!(
        matches!(err, CoreError::BudgetExhausted { .. }),
        "expected BudgetExhausted, got {err:?}"
    );
    assert!(
        !refused_dir.exists(),
        "refused metrics run must not create run_dir"
    );

    // 3. Same refusal gate on `resume --metrics-every`: a run saved without
    // metrics under a budget equal to `resume_peak_with_metrics - 1` succeeds
    // on plain resume and refuses with BudgetExhausted on metrics resume.
    let ckpt_admit = flife_cli::admit(
        &config,
        CheckpointMode::PauseAndStream,
        config.config().execution.checkpoint_retained_bytes,
    )
    .expect("checkpoint admits");
    let resume_plain = admit(&world, ControllerChoice::Cpu, Some(&ckpt_admit), 0).expect("fits");
    let resume_with_metrics = admit(
        &world,
        ControllerChoice::Cpu,
        Some(&ckpt_admit),
        tracker_term,
    )
    .expect("fits");
    assert_eq!(
        resume_with_metrics.peak_bytes,
        resume_plain.peak_bytes + tracker_term
    );
    let tight_resume_cfg =
        preset_with(&[("maximum_total_bytes", resume_with_metrics.peak_bytes - 1)]);
    let resume_dir = fresh("metrics-admit-tight-resume");
    let mut persist = Persistence::new(&resume_dir, &tight_resume_cfg);
    persist.checkpoint_every = 2;
    persist.mode = CheckpointMode::PauseAndStream;
    persist.durability = StoreDurability::ProcessCrash;
    let _ = run_with(
        &tight_resume_cfg,
        options(2, ControllerChoice::Cpu),
        &[],
        Some(&persist),
        |_| {},
    )
    .expect("plain run fits below resume_with_metrics");

    let resume_err = resume(
        &resume_dir,
        &ResumeOptions {
            until: Until::Tick(4),
            every: 0,
            cpu_workers: None,
            controllers: ControllerChoice::Cpu,
            checkpoint_every: Some(2),
            durability: StoreDurability::ProcessCrash,
            checkpoint_mode: Some(CheckpointMode::PauseAndStream),
            retained_bytes: None,
            metrics_every: 2,
            trace_ancestry: false,
        },
        |_| {},
    )
    .expect_err("resume with metrics one byte short must refuse");
    assert!(
        matches!(resume_err, CoreError::BudgetExhausted { .. }),
        "expected BudgetExhausted on resume, got {resume_err:?}"
    );

    // 4. Counting-allocator measurement: a full 4,096-organism population with
    // extra introduced lineages holds strictly less heap in `Tracker` +
    // `Tracker::sample` than `Tracker::bound_bytes`.
    let full_cfg = preset_with(&[("initial_count", 4_096), ("maximum_count", 4_096)]);
    let mut full_world = found(&full_cfg).expect("full world founds");
    let bound = flife_cli::Tracker::bound_bytes(&full_world, 0);
    let publisher = flife_render::Publisher::new(&full_world, 2, || {}).expect("publisher");
    let viewer = publisher.feed().viewer(1).expect("viewer");
    let epoch = viewer.latest().expect("epoch");

    let base = ALLOC.current_usage();
    ALLOC.reset_peak_usage();
    let mut tracker = flife_cli::Tracker::new(&full_world, 2).expect("tracker");
    let after_new = u64::try_from(ALLOC.current_usage().saturating_sub(base)).expect("fits");
    for _ in 0..4 {
        let Stepped::Published(report) = full_world.step().expect("step") else {
            panic!("expected published tick");
        };
        tracker.record(&report).expect("record");
    }
    let _ = tracker.sample(&epoch).expect("sample");
    let peak = u64::try_from(ALLOC.peak_usage().saturating_sub(base)).expect("fits");
    drop(tracker);
    println!(
        "metrics Tracker on 4,096 full population: init {:.2} MiB, peak with sample() {:.2} MiB \
         against bound {:.2} MiB",
        mib(after_new),
        mib(peak),
        mib(bound),
    );
    assert!(
        after_new <= bound,
        "tracker init held {after_new} > bound {bound}"
    );
    assert!(
        peak <= bound,
        "tracker + sample held {peak} > bound {bound}"
    );
}
