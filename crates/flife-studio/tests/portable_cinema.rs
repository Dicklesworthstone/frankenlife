//! A moved recording source replays the exact saved world. Source identity is
//! checked before export publication, independently of its path and tick.
//! Simulation-time export uses the CPU renderer when Metal is unavailable.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "native integration fixtures: unexpected refusals are test failures"
)]

use std::fs;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use flife_cli::{
    CheckpointMode, ControllerChoice, Injection, Persistence, RunOptions, STORE_DIR,
    ScheduledCommand, StoreDurability, run_with,
};
use flife_core::checkpoint::{CheckpointManifest, ChunkFamily};
use flife_core::{CoreError, RunConfig, Sha256Digest, ValidatedConfig, validate};
use flife_engine::{Arrangement, Intervention, NumericalProfile, Stepped, World};
use flife_store::ChunkStore;
use flife_studio::{
    AppliedCommand, CinemaOptions, Exact, ExportMode, Style, TimelineCheckpoint,
    TimelineIntervention, TimelineRecord, TimelineStart, export_cinema, write_timeline_record,
};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");
const OPENED: u64 = 4;
const END: u64 = 8;

struct Source {
    directory: PathBuf,
    checkpoint: TimelineCheckpoint,
    digest: String,
}

fn save_source(config: &ValidatedConfig, directory: &Path, energy: f64) -> Source {
    let persistence = Persistence {
        checkpoint_every: 0,
        durability: StoreDurability::ProcessCrash,
        mode: CheckpointMode::PauseAndStream,
        ..Persistence::new(directory, config)
    };
    let finished = run_with(
        config,
        RunOptions {
            ticks: OPENED,
            every: 0,
            cpu_workers: NonZeroUsize::new(1),
            controllers: ControllerChoice::Cpu,
            metrics_every: 0,
            trace_ancestry: false,
        },
        &[ScheduledCommand::Inject(Injection {
            tick: 1,
            cell: [1, 2],
            amount: energy,
        })],
        Some(&persistence),
        |_| {},
    )
    .expect("native saved source with an applied intervention");
    assert_eq!(finished.closed.world.tick().get(), OPENED);
    let digest = finished.closed.world.digest().to_hex();
    drop(finished);
    let mut store = ChunkStore::open(directory.join(STORE_DIR), StoreDurability::ProcessCrash)
        .expect("native checkpoint store");
    let sequences = store.sequences().expect("source checkpoints");
    assert_eq!(sequences.len(), 1, "final-only source checkpoint");
    let sequence = sequences[0];
    let sha256 = store
        .verify(sequence)
        .expect("source container hash")
        .to_hex();
    let holder = Sha256Digest::of(b"portable Cinema recording fixture");
    store
        .pin(sequence, &holder)
        .expect("recording pins its source");
    Source {
        directory: fs::canonicalize(directory).expect("absolute source location"),
        checkpoint: TimelineCheckpoint {
            sequence,
            tick: OPENED,
            pin: holder.to_hex(),
            sha256: Some(sha256),
        },
        digest,
    }
}

fn found(config: &ValidatedConfig) -> World {
    World::found(
        config,
        Arrangement::FreeList,
        NumericalProfile::reference_f32().expect("reference profile"),
    )
    .expect("independent native world")
}

fn text(records: &[TimelineRecord]) -> String {
    let mut bytes = Vec::new();
    for record in records {
        write_timeline_record(&mut bytes, record).expect("timeline record");
    }
    String::from_utf8(bytes).expect("UTF-8 timeline")
}

fn options() -> CinemaOptions {
    CinemaOptions {
        cpu_workers: NonZeroUsize::new(2),
        resolution: Some([64, 64]),
        pixels_per_point: Some(1.0),
        ..CinemaOptions::cinema_1080p(
            NonZeroU32::new(30).expect("frame rate"),
            NonZeroU64::new(2).expect("sample cadence"),
        )
    }
}

struct Fixture {
    root: PathBuf,
    config: ValidatedConfig,
    source: Source,
    records: Vec<TimelineRecord>,
    ending: String,
}

impl Fixture {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "portable-cinema-{label}-{}-{}",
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
        config.execution.cpu_workers = 1;
        config.execution.command_durability = "volatile-in-memory".into();
        let config = validate(config).expect("small native configuration");
        let source = save_source(&config, &root.join("source"), 3.0);
        // The expected closing state uses only engine steps, including a new
        // command after the saved boundary. It never calls timeline replay.
        let pulses = [(1, [1, 2], 3.0), (5, [2, 3], 7.0)];
        let mut world = found(&config);
        while world.tick().get() < END {
            let interventions: Vec<_> = pulses
                .iter()
                .filter(|(tick, _, _)| *tick == world.tick().get())
                .map(|&(_, cell, amount)| Intervention::InjectEnergy { cell, amount })
                .collect();
            assert!(matches!(
                world
                    .step_with(&interventions)
                    .expect("independent native tick"),
                Stepped::Published(_)
            ));
            if world.tick().get() == OPENED {
                assert_eq!(world.digest().to_hex(), source.digest);
            }
        }
        let ending = world.digest().to_hex();
        let mut header = TimelineRecord::header(&config, [64, 64], Style::default());
        let TimelineRecord::Header { from, .. } = &mut header else {
            panic!("timeline header");
        };
        *from = Some(TimelineStart {
            run_dir: source.directory.display().to_string(),
            checkpoint: Some(source.checkpoint.clone()),
            tick: OPENED,
        });
        let applied = pulses
            .into_iter()
            .zip(1_u64..)
            .map(|((tick, cell, amount), command)| AppliedCommand {
                command,
                tick,
                published: tick + 1,
                energy: Exact(amount),
                intervention: TimelineIntervention::from(&Intervention::InjectEnergy {
                    cell,
                    amount,
                }),
            })
            .collect();
        let records = vec![
            header,
            TimelineRecord::Show {
                prior: None,
                current: OPENED,
                fraction: Exact(1.0),
            },
            TimelineRecord::Draw {
                frame: 0,
                tick: OPENED,
                wall_seconds: Exact(0.0),
            },
            TimelineRecord::Show {
                prior: Some(END - 1),
                current: END,
                fraction: Exact(1.0),
            },
            TimelineRecord::Draw {
                frame: 1,
                tick: END,
                wall_seconds: Exact(0.25),
            },
            TimelineRecord::End {
                tick: END,
                digest: ending.clone(),
                applied,
            },
        ];
        Self {
            root,
            config,
            source,
            records,
            ending,
        }
    }

    fn refused(
        &self,
        records: &[TimelineRecord],
        options: &CinemaOptions,
        label: &str,
    ) -> CoreError {
        let out = self.root.join(label);
        let error = export_cinema(&self.config, &text(records), options, &out)
            .expect_err("invalid source must refuse");
        assert!(!out.exists(), "source refusal precedes export publication");
        error
    }
}

#[test]
fn moved_source_replays_identical_frames_and_preserves_recorded_provenance() {
    let fixture = Fixture::new("move");
    let original_text = text(&fixture.records);
    let original_hash = Sha256Digest::of(original_text.as_bytes()).to_hex();
    let original_out = fixture.root.join("original-export");
    let baseline = export_cinema(&fixture.config, &original_text, &options(), &original_out)
        .expect("original native replay");
    assert_eq!(baseline.digest, fixture.ending);
    assert_eq!(
        baseline
            .frames
            .iter()
            .map(|frame| frame.tick)
            .collect::<Vec<_>>(),
        [4, 6, 8]
    );
    assert_eq!(baseline.timeline_sha256, original_hash);
    assert_eq!(baseline.replay_source_run, None);
    assert_eq!(baseline.commands, 2);

    let moved = fixture.root.join("moved-source");
    fs::rename(&fixture.source.directory, &moved).expect("move the complete saved run");
    fixture.refused(&fixture.records, &options(), "missing-original-export");
    let relocated_options = CinemaOptions {
        source_run: Some(moved.clone()),
        ..options()
    };
    let relocated_out = fixture.root.join("relocated-export");
    let relocated = export_cinema(
        &fixture.config,
        &original_text,
        &relocated_options,
        &relocated_out,
    )
    .expect("content-verified relocated source");
    assert_eq!(relocated.digest, fixture.ending);
    assert_eq!(relocated.frames, baseline.frames);
    assert_eq!(relocated.ticks, baseline.ticks);
    assert_eq!(relocated.end_tick, END);
    assert_eq!(relocated.from, baseline.from);
    assert_eq!(relocated.timeline_sha256, original_hash);
    assert_eq!(text(&fixture.records), original_text);
    assert_eq!(
        relocated.replay_source_run,
        Some(
            fs::canonicalize(&moved)
                .expect("moved source")
                .display()
                .to_string()
        )
    );
    for frame in &relocated.frames {
        let pixels = fs::read(relocated_out.join(&frame.file)).expect("relocated PNG");
        assert_eq!(
            pixels,
            fs::read(original_out.join(&frame.file)).expect("original PNG")
        );
        assert_eq!(Sha256Digest::of(&pixels).to_hex(), frame.sha256);
    }
    let clip_options = CinemaOptions {
        mode: ExportMode::SimulationInterval {
            start_tick: 5,
            end_tick: 7,
            every_ticks: NonZeroU64::MIN,
        },
        ..relocated_options
    };
    let clip = export_cinema(
        &fixture.config,
        &original_text,
        &clip_options,
        &fixture.root.join("clip"),
    )
    .expect("relocated clip still verifies the complete timeline");
    assert_eq!(
        clip.frames
            .iter()
            .map(|frame| frame.tick)
            .collect::<Vec<_>>(),
        [5, 6, 7]
    );
    assert_eq!(clip.digest, fixture.ending);
    assert_eq!(clip.end_tick, END);
    assert_eq!(clip.from, baseline.from);
    assert_eq!(clip.timeline_sha256, original_hash);
}

#[test]
fn replacement_world_and_damaged_source_are_refused_before_any_export() {
    let fixture = Fixture::new("integrity");
    let other = save_source(&fixture.config, &fixture.root.join("different-world"), 13.0);
    assert_eq!(
        other.checkpoint.sequence,
        fixture.source.checkpoint.sequence
    );
    assert_eq!(other.checkpoint.tick, fixture.source.checkpoint.tick);
    assert_ne!(other.digest, fixture.source.digest);
    assert_ne!(other.checkpoint.sha256, fixture.source.checkpoint.sha256);
    let wrong = CinemaOptions {
        source_run: Some(other.directory),
        ..options()
    };
    let error = fixture.refused(&fixture.records, &wrong, "wrong-world-export");
    assert!(matches!(error, CoreError::StateConflict { .. }), "{error}");

    for (label, sha256) in [
        ("short-sha-export", "ab".repeat(31)),
        ("nonhex-sha-export", "z".repeat(64)),
    ] {
        let mut malformed = fixture.records.clone();
        let TimelineRecord::Header {
            from: Some(start), ..
        } = &mut malformed[0]
        else {
            panic!("resumed header");
        };
        start
            .checkpoint
            .as_mut()
            .expect("recorded checkpoint")
            .sha256 = Some(sha256);
        let error = fixture.refused(&malformed, &options(), label);
        assert!(matches!(error, CoreError::StateConflict { .. }), "{error}");
    }

    let store = ChunkStore::open(
        fixture.source.directory.join(STORE_DIR),
        StoreDurability::ProcessCrash,
    )
    .expect("saved source");
    let prefix =
        fs::read(store.manifest_path(fixture.source.checkpoint.sequence)).expect("sealed manifest");
    let manifest = CheckpointManifest::parse(&prefix).expect("native checkpoint manifest");
    let field = manifest
        .entries()
        .iter()
        .find(|entry| entry.family == ChunkFamily::Field)
        .expect("field chunk");
    let path = store.chunk_path(&field.digest);
    drop(store);
    let mut bytes = fs::read(&path).expect("native field bytes");
    *bytes.last_mut().expect("nonempty field") ^= 1;
    fs::write(path, bytes).expect("damage the stored field without changing its length");
    fixture.refused(&fixture.records, &options(), "damaged-default-export");
    let relocated = CinemaOptions {
        source_run: Some(fixture.source.directory.clone()),
        ..options()
    };
    fixture.refused(&fixture.records, &relocated, "damaged-override-export");
}

#[test]
fn legacy_timeline_keeps_default_playback_but_requires_identity_for_relocation() {
    let fixture = Fixture::new("legacy");
    let mut legacy = fixture.records.clone();
    let TimelineRecord::Header {
        from: Some(start), ..
    } = &mut legacy[0]
    else {
        panic!("resumed header");
    };
    start
        .checkpoint
        .as_mut()
        .expect("recorded checkpoint")
        .sha256 = None;
    let legacy_text = text(&legacy);
    let header: serde_json::Value =
        serde_json::from_str(legacy_text.lines().next().expect("header")).expect("header JSON");
    assert!(header["from"]["checkpoint"].get("sha256").is_none());
    let exported = export_cinema(
        &fixture.config,
        &legacy_text,
        &options(),
        &fixture.root.join("legacy-export"),
    )
    .expect("old timelines still replay at their original source");
    assert_eq!(exported.digest, fixture.ending);
    assert_eq!(
        exported.timeline_sha256,
        Sha256Digest::of(legacy_text.as_bytes()).to_hex()
    );
    assert_eq!(exported.replay_source_run, None);
    let override_source = CinemaOptions {
        source_run: Some(fixture.source.directory.clone()),
        ..options()
    };
    let error = fixture.refused(&legacy, &override_source, "unbound-legacy-export");
    assert!(matches!(error, CoreError::StateConflict { .. }), "{error}");

    let fresh = [
        TimelineRecord::header(&fixture.config, [64, 64], Style::default()),
        TimelineRecord::End {
            tick: 0,
            digest: found(&fixture.config).digest().to_hex(),
            applied: Vec::new(),
        },
    ];
    let error = fixture.refused(&fresh, &override_source, "no-checkpoint-export");
    assert!(matches!(error, CoreError::StateConflict { .. }), "{error}");
}
