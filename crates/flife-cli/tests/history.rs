//! Historical state uses a suitable old checkpoint and the complete known
//! command history, including commands admitted after that checkpoint.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test assertions"
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use flife_cli::{
    BranchOptions, CATALOG_FILE, InspectOptions, RUN_SESSION, STORE_DIR, StoreDurability, branch,
    create, found, inspect, recover_at,
};
use flife_core::ids::CommandId;
use flife_core::{CoreError, RunConfig, Sha256Digest, Tick, ValidatedConfig, validate};
use flife_engine::{Intervention, Stepped, World};
use flife_runtime::{
    Admission, Cancellation, Command, CommandBook, CommandStatus, Durability, Journal as _,
    JournalContents, JournalRecord, Outcome, SessionConfig, Target, checkpoint,
};
use flife_store::{ChunkStore, CommandJournal, IndexedCheckpoint};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");
const SAVED: u64 = 12;
const CONTINUED: u64 = 20;

fn fresh(name: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "flife-history-{name}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

fn config(mode: Durability) -> ValidatedConfig {
    let mut cfg = RunConfig::from_toml(PRESET).expect("preset");
    cfg.world.width = 16.0;
    cfg.world.height = 16.0;
    cfg.world.grid_width = 16;
    cfg.world.grid_height = 16;
    cfg.population.initial_count = 8;
    cfg.population.maximum_count = 64;
    cfg.population.initial_energy = 3.0;
    cfg.sources.count = 2;
    cfg.sources.power_per_source = 12.0;
    cfg.sources.sigma_world_units = 1.5;
    cfg.execution.cpu_workers = 1;
    cfg.execution.command_durability = match mode {
        Durability::Volatile => "volatile-in-memory",
        Durability::WriteAhead => "write-ahead-before-apply",
    }
    .into();
    cfg.persistence.retain_recent_checkpoints = 16;
    validate(cfg).expect("small historical world")
}

fn direction(first: f64) -> [f64; 32] {
    let mut values = [0.0; 32];
    values[0] = first;
    values
}

fn admit(
    world: &World,
    book: &mut CommandBook,
    journal: &mut CommandJournal,
    id: u64,
    tick: u64,
    intervention: Intervention,
) {
    world
        .check_intervention(&intervention)
        .expect("valid intervention");
    let command = Command {
        session: RUN_SESSION,
        id: CommandId::new(id),
        target: Target::At {
            tick: Tick::new(tick),
            retarget: false,
        },
        expected_revision: Some(world.config().config_hash()),
        intervention,
    };
    let Admission::Accepted {
        accepted,
        retry: false,
        ..
    } = book.admit(command, world.tick(), world.field().grid(), false)
    else {
        panic!("command {id} must be accepted");
    };
    if book.durability() == Durability::WriteAhead {
        journal
            .append(&JournalRecord::Accepted { command, accepted })
            .expect("durable acceptance");
    }
}

fn append_outcomes(book: &CommandBook, journal: &mut CommandJournal, from: u64) {
    if book.durability() == Durability::WriteAhead {
        for cursor in from..book.outcome_cursor() {
            let (id, outcome) = book.outcome_at(cursor).expect("terminal outcome");
            journal
                .append(&JournalRecord::Ended {
                    id,
                    outcome: outcome.clone(),
                })
                .expect("durable outcome");
        }
    }
}

fn advance(world: &mut World, book: &mut CommandBook) {
    let sealed = book.seal(world.tick()).expect("seal");
    let interventions: Vec<_> = sealed
        .iter()
        .map(|(_, intervention)| *intervention)
        .collect();
    let Stepped::Published(report) = world.step_with(&interventions).expect("step") else {
        panic!("small world must not pause");
    };
    book.published(&report, &sealed).expect("publish commands");
}

struct Recorded {
    dir: PathBuf,
    config: ValidatedConfig,
    digests: BTreeMap<u64, Sha256Digest>,
    checkpoints: BTreeMap<u64, u64>,
    continued: JournalContents,
}

/// Persist through tick 12, then continue privately to tick 20. Checkpoints
/// at 4 and 8 deliberately precede later command acceptances. Command 3 is
/// cancelled at 7; command 5 remains pending at the saved end.
fn recorded(mode: Durability, checkpoint_ticks: &[u64]) -> Recorded {
    let config = config(mode);
    let dir = fresh("run");
    create(&dir, &config).expect("run directory");
    let limits = SessionConfig::from_config(RUN_SESSION, &config).expect("limits");
    let mut world = found(&config).expect("world");
    let mut book = CommandBook::new(RUN_SESSION, config.config_hash(), limits.command_capacity);
    book.set_durability(mode);
    let mut journal = CommandJournal::open(&dir.join(CATALOG_FILE)).expect("catalog");
    journal
        .open_run(RUN_SESSION, config.config_hash())
        .expect("run");
    let mut store =
        ChunkStore::open(dir.join(STORE_DIR), StoreDurability::ProcessCrash).expect("store");
    admit(
        &world,
        &mut book,
        &mut journal,
        1,
        2,
        Intervention::InjectEnergy {
            cell: [4, 4],
            amount: 8.0,
        },
    );
    // Every checkpoint after tick three carries environment v5. Historical
    // inspection must use that nearest checkpoint, not silently fall back
    // to founding because it only recognizes older environment versions.
    admit(
        &world,
        &mut book,
        &mut journal,
        6,
        3,
        Intervention::ShiftSource {
            source: 1,
            displacement: [3.5, -2.0],
        },
    );
    let mut digests = BTreeMap::new();
    let mut checkpoints = BTreeMap::new();
    for tick in 0..=CONTINUED {
        assert_eq!(world.tick(), Tick::new(tick));
        digests.insert(tick, world.digest());
        if checkpoint_ticks.contains(&tick) {
            let bytes = checkpoint(&world, &book).expect("checkpoint");
            let publication = store.publish(&bytes).expect("publish checkpoint");
            let digest = store.verify(publication.sequence).expect("verify");
            journal
                .index_checkpoint(IndexedCheckpoint {
                    sequence: publication.sequence,
                    tick: world.tick(),
                    epoch: world.epoch(),
                    digest,
                })
                .expect("index checkpoint");
            checkpoints.insert(tick, publication.sequence);
        }
        if tick == 4 {
            admit(
                &world,
                &mut book,
                &mut journal,
                2,
                6,
                Intervention::EditSource {
                    source: 0,
                    power: 0.0,
                    direction: direction(-0.5),
                },
            );
            admit(
                &world,
                &mut book,
                &mut journal,
                3,
                9,
                Intervention::InjectEnergy {
                    cell: [5, 5],
                    amount: 128.0,
                },
            );
        }
        if tick == 7 {
            let cursor = book.outcome_cursor();
            assert!(matches!(
                book.cancel(CommandId::new(3), world.tick()),
                Cancellation::Cancelled { .. }
            ));
            append_outcomes(&book, &mut journal, cursor);
        }
        if tick == 8 {
            admit(
                &world,
                &mut book,
                &mut journal,
                4,
                10,
                Intervention::InjectEnergyRegion {
                    center: [15.5, 0.5],
                    radius: 2.0,
                    amount: 12.0,
                },
            );
            admit(
                &world,
                &mut book,
                &mut journal,
                5,
                16,
                Intervention::EditSource {
                    source: 0,
                    power: 24.0,
                    direction: direction(0.75),
                },
            );
        }
        if tick == CONTINUED {
            break;
        }
        let cursor = book.outcome_cursor();
        advance(&mut world, &mut book);
        if tick < SAVED {
            append_outcomes(&book, &mut journal, cursor);
        }
    }
    Recorded {
        dir,
        config,
        digests,
        checkpoints,
        continued: book.history(),
    }
}

fn damage(recorded: &Recorded, tick: u64) -> u64 {
    let sequence = recorded.checkpoints[&tick];
    let store = ChunkStore::open(recorded.dir.join(STORE_DIR), StoreDurability::ProcessCrash)
        .expect("store");
    fs::write(store.manifest_path(sequence), b"damaged checkpoint").expect("damage fixture");
    sequence
}

/// Compare durable logical contents; SQLite may rotate its physical WAL
/// while a reader opens the catalog.
fn held(recorded: &Recorded) -> (String, Vec<(u64, Sha256Digest)>) {
    let mut journal = CommandJournal::open(&recorded.dir.join(CATALOG_FILE)).expect("catalog");
    let history = journal
        .open_run(RUN_SESSION, recorded.config.config_hash())
        .expect("run");
    let catalog = format!(
        "{:?} {:?} {:?} {:?}",
        journal.runs().expect("runs"),
        history,
        journal.lineage().expect("lineage"),
        journal.checkpoints().expect("index"),
    );
    let store = ChunkStore::open(recorded.dir.join(STORE_DIR), StoreDurability::ProcessCrash)
        .expect("store");
    let checkpoints = store
        .sequences()
        .expect("sequences")
        .into_iter()
        .map(|sequence| (sequence, store.verify(sequence).expect("intact checkpoint")))
        .collect();
    (catalog, checkpoints)
}

#[test]
fn exact_history_and_continued_cursor_preserve_late_commands_and_cancellations() {
    for mode in [Durability::Volatile, Durability::WriteAhead] {
        let recorded = recorded(mode, &[0, 4, 8, 12]);
        let before = held(&recorded);
        for tick in [0, 2, 3, 5, 6, 7, 9, 10, 11, 12, 20] {
            let recovered = recover_at(&recorded.dir, tick).expect("exact historical state");
            assert_eq!(recovered.world.tick(), Tick::new(tick));
            assert_eq!(
                recovered.world.digest(),
                recorded.digests[&tick],
                "{mode:?} tick {tick}"
            );
            assert_eq!(recovered.book.durability(), mode);
            if mode == Durability::Volatile {
                assert_eq!(
                    recovered.history_from.expect("history checkpoint").tick,
                    SAVED
                );
                assert!(recovered.journal.is_none());
            } else {
                assert!(recovered.history_from.is_none());
                let marks = recovered.journal.expect("journal marks");
                assert_eq!((marks.admitted, marks.outcomes), (6, 5));
            }
        }

        let mut recovered = recover_at(&recorded.dir, 5).expect("start at five");
        assert_eq!(recovered.from.expect("old checkpoint").tick, 4);
        assert_eq!(
            recovered.book.status(CommandId::new(2)),
            Some(&CommandStatus::Pending)
        );
        assert_eq!(
            recovered.book.status(CommandId::new(3)),
            Some(&CommandStatus::Pending)
        );
        // Retaining the cursor matters: a future cancellation must remain
        // pending until seven, and commands accepted after checkpoint four
        // must still apply at six, ten, and sixteen.
        for tick in [6, 7, 9, 10, 11, 12, 20] {
            recovered
                .replay
                .advance_to(&mut recovered.world, &mut recovered.book, Tick::new(tick))
                .expect("continue historical interval");
            assert_eq!(recovered.world.digest(), recorded.digests[&tick]);
            if tick >= 7 {
                assert!(matches!(
                    recovered.book.status(CommandId::new(3)),
                    Some(CommandStatus::Terminal(Outcome::Cancelled { boundary, .. }))
                        if *boundary == Tick::new(7)
                ));
            }
        }
        assert_eq!(recovered.book.history(), recorded.continued);
        assert_eq!(
            held(&recorded),
            before,
            "historical reads do not change the saved run"
        );
    }
}

#[test]
fn inspection_replays_late_commands_and_cancellations_without_changing_saved_run() {
    for mode in [Durability::Volatile, Durability::WriteAhead] {
        let recorded = recorded(mode, &[0, 4, 8, 12]);
        let before = held(&recorded);
        for (tick, source_tick) in [(5, 4), (9, 8), (11, 8), (20, 12)] {
            let inspected = inspect(
                &recorded.dir,
                InspectOptions {
                    at: Some(tick),
                    field: true,
                    ..InspectOptions::default()
                },
            )
            .expect("inspect an exact historical state");
            assert_eq!(inspected.inspected.tick, tick);
            assert_eq!(inspected.inspected.digest, recorded.digests[&tick].to_hex());
            let checkpoint = inspected.inspected.checkpoint.expect("source checkpoint");
            let source_sequence = recorded.checkpoints[&source_tick];
            assert_eq!(
                (checkpoint.sequence, checkpoint.tick),
                (source_sequence, source_tick)
            );
            let source_hash = before
                .1
                .iter()
                .find(|(sequence, _)| *sequence == source_sequence)
                .expect("source checkpoint hash")
                .1;
            assert_eq!(checkpoint.sha256, source_hash.to_hex());
            assert_eq!(inspected.field.expect("field plane").energy.len(), 16 * 16);
        }
        assert_eq!(
            held(&recorded),
            before,
            "inspection leaves saved state and commands untouched"
        );
    }
}

#[test]
fn volatile_replay_uses_the_newest_intact_book_and_the_nearest_eligible_world() {
    let recorded = recorded(Durability::Volatile, &[0, 4, 8, 12]);
    let broken = damage(&recorded, 12);
    let newest = recorded.checkpoints[&8];
    for (target, state_tick, skipped) in [(7, 4, vec![broken, newest]), (9, 8, vec![broken])] {
        let recovered = recover_at(&recorded.dir, target).expect("replays known commands");
        assert_eq!(recovered.world.digest(), recorded.digests[&target]);
        assert_eq!(recovered.history_from.expect("history").sequence, newest);
        assert_eq!(recovered.from.expect("state").tick, state_tick);
        assert_eq!(recovered.book.admitted(), 4);
        assert_eq!(
            recovered
                .skipped
                .iter()
                .map(|entry| entry.sequence)
                .collect::<Vec<_>>(),
            skipped
        );
    }
}

#[test]
fn inspection_identifies_the_streamed_container_and_rejects_damaged_genomes() {
    use flife_core::checkpoint::{CheckpointManifest, ChunkFamily};

    let recorded = recorded(Durability::Volatile, &[8]);
    let sequence = recorded.checkpoints[&8];
    let store_path = recorded.dir.join(STORE_DIR);
    let store = ChunkStore::open(&store_path, StoreDurability::ProcessCrash).expect("store");
    let expected = store
        .verify(sequence)
        .expect("independent container digest");
    let sealed = fs::read(store.manifest_path(sequence)).expect("sealed manifest");
    let manifest = CheckpointManifest::parse(&sealed).expect("valid manifest");
    let genome = manifest
        .entries()
        .iter()
        .find(|entry| entry.family == ChunkFamily::Genomes)
        .expect("genome entry");
    let path = store.chunk_path(&genome.digest);
    drop(store);
    let inspected = inspect(&recorded.dir, InspectOptions::default()).expect("latest state");
    assert_eq!(
        inspected.inspected.checkpoint.expect("source").sha256,
        expected.to_hex()
    );
    assert_eq!(
        recover_at(&recorded.dir, 8)
            .expect("exact tick")
            .from_sha256,
        Some(expected)
    );

    let mut bytes = fs::read(&path).expect("genome bytes");
    *bytes.last_mut().expect("genomes of live founders") ^= 1;
    fs::write(path, bytes).expect("same-length damage");
    assert!(inspect(&recorded.dir, InspectOptions::default()).is_err());
    assert!(recover_at(&recorded.dir, 8).is_err());
}

// An ineligible checkpoint can contain gigabytes of field and genome data.
// Its environment alone decides whether any of that payload is needed.
#[test]
fn replay_skips_a_future_field_and_validates_it_when_eligible() {
    use flife_core::checkpoint::{CheckpointManifest, ChunkFamily};

    let recorded = recorded(Durability::WriteAhead, &[0, 4, 8, 12]);
    let sequence = recorded.checkpoints[&12];
    let store = ChunkStore::open(recorded.dir.join(STORE_DIR), StoreDurability::ProcessCrash)
        .expect("store");
    let sealed = fs::read(store.manifest_path(sequence)).expect("sealed manifest");
    let manifest = CheckpointManifest::parse(&sealed).expect("valid manifest");
    let field = manifest
        .entries()
        .iter()
        .find(|entry| entry.family == ChunkFamily::Field)
        .expect("field");
    let path = store.chunk_path(&field.digest);
    let mut payload = fs::read(&path).expect("field payload");
    // Flip a mantissa bit in the first field value, leaving its shape valid.
    payload[12] ^= 1;
    fs::write(&path, payload).expect("same-length damage");
    drop(store);

    let earlier = recover_at(&recorded.dir, 7).expect("historical tick");
    assert_eq!(earlier.world.digest(), recorded.digests[&7]);
    assert_eq!(earlier.skipped[0].sequence, sequence);
    assert!(earlier.skipped[0].reason.contains("after requested tick"));
    let latest = recover_at(&recorded.dir, 12).expect("earlier valid state plus replay");
    assert_eq!(latest.world.digest(), recorded.digests[&12]);
    assert_eq!(latest.from.expect("fallback checkpoint").tick, 8);
    assert!(latest.skipped[0].reason.contains("hash mismatch"));
}

#[test]
fn damaged_old_state_falls_back_without_losing_newer_history() {
    for mode in [Durability::Volatile, Durability::WriteAhead] {
        let recorded = recorded(mode, &[0, 4, 8, 12]);
        let damaged = damage(&recorded, 4);
        let recovered = recover_at(&recorded.dir, 5).expect("fallback through older checkpoint");
        assert_eq!(recovered.from.expect("tick zero checkpoint").tick, 0);
        assert_eq!(recovered.world.digest(), recorded.digests[&5]);
        assert!(
            recovered
                .skipped
                .iter()
                .any(|entry| entry.sequence == damaged)
        );
        let sequences: Vec<_> = recovered
            .skipped
            .iter()
            .map(|entry| entry.sequence)
            .collect();
        assert!(sequences.windows(2).all(|pair| pair[0] > pair[1]));
        let inspected = inspect(
            &recorded.dir,
            InspectOptions {
                at: Some(5),
                ..InspectOptions::default()
            },
        )
        .expect("inspect through an older intact checkpoint");
        assert_eq!(inspected.inspected.tick, 5);
        assert_eq!(inspected.inspected.digest, recorded.digests[&5].to_hex());
        assert_eq!(
            inspected
                .inspected
                .checkpoint
                .expect("source checkpoint")
                .tick,
            0
        );
    }
}

#[test]
fn founded_history_can_precede_retained_checkpoints_but_a_branch_cannot() {
    for mode in [Durability::Volatile, Durability::WriteAhead] {
        let recorded = recorded(mode, &[8, 12]);
        let recovered = recover_at(&recorded.dir, 5).expect("reconstruct founded run");
        assert!(recovered.from.is_none());
        assert_eq!(recovered.world.digest(), recorded.digests[&5]);
        let inspected = inspect(
            &recorded.dir,
            InspectOptions {
                at: Some(5),
                ..InspectOptions::default()
            },
        )
        .expect("inspect reconstructed founding history");
        assert!(inspected.inspected.checkpoint.is_none());
        assert_eq!(inspected.inspected.digest, recorded.digests[&5].to_hex());
        let branch_dir = fresh("branch");
        branch(
            &recorded.dir,
            &branch_dir,
            &BranchOptions {
                at: Some(8),
                name: Some("historical-boundary".into()),
                commands: Vec::new(),
                durability: StoreDurability::ProcessCrash,
            },
        )
        .expect("branch");
        assert!(matches!(
            recover_at(&branch_dir, 7),
            Err(CoreError::StateConflict { .. })
        ));
        assert!(matches!(
            inspect(
                &branch_dir,
                InspectOptions {
                    at: Some(7),
                    ..InspectOptions::default()
                }
            ),
            Err(CoreError::StateConflict { .. })
        ));
        let recovered = recover_at(&branch_dir, 8).expect("branch founding boundary");
        assert_eq!(recovered.world.digest(), recorded.digests[&8]);
        assert_eq!(recovered.from.expect("branch checkpoint").tick, 8);
    }
}

#[test]
fn write_ahead_history_survives_missing_checkpoints_and_volatile_history_requires_one() {
    let durable = recorded(Durability::WriteAhead, &[]);
    let recovered = recover_at(&durable.dir, 11).expect("journal alone reconstructs history");
    assert!(recovered.from.is_none());
    assert_eq!(recovered.world.digest(), durable.digests[&11]);

    let durable = recorded(Durability::WriteAhead, &[0, 4, 8, 12]);
    damage(&durable, 12);
    let recovered = recover_at(&durable.dir, 11).expect("damaged newer checkpoint");
    assert_eq!(recovered.from.expect("checkpoint eight").tick, 8);
    assert_eq!(recovered.world.digest(), durable.digests[&11]);

    let volatile = recorded(Durability::Volatile, &[]);
    assert!(matches!(
        recover_at(&volatile.dir, 5),
        Err(CoreError::StateConflict { .. })
    ));

    let volatile = recorded(Durability::Volatile, &[12]);
    damage(&volatile, 12);
    assert!(matches!(
        recover_at(&volatile.dir, 5),
        Err(CoreError::StateConflict { .. })
    ));
}

#[test]
fn a_live_writer_refuses_historical_reconstruction() {
    let recorded = recorded(Durability::WriteAhead, &[0, 12]);
    let held = ChunkStore::open(recorded.dir.join(STORE_DIR), StoreDurability::ProcessCrash)
        .expect("hold store");
    assert!(matches!(
        recover_at(&recorded.dir, 5),
        Err(CoreError::StateConflict { .. })
    ));
    assert!(matches!(
        inspect(
            &recorded.dir,
            InspectOptions {
                at: Some(5),
                ..InspectOptions::default()
            }
        ),
        Err(CoreError::StateConflict { .. })
    ));
    drop(held);
    assert_eq!(
        recover_at(&recorded.dir, 5)
            .expect("writer released")
            .world
            .digest(),
        recorded.digests[&5]
    );
}
