//! Exact historical boundaries reconstructed from retained command outcomes.
//! The replay cursor must preserve future cancellations across frame requests.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test assertions"
)]

mod common;

use std::num::NonZeroUsize;

use common::{SESSION, advance, at, command, ecology, found, inject};
use flife_core::ids::CommandId;
use flife_core::{CoreError, Sha256Digest, Tick, ValidatedConfig};
use flife_engine::{Intervention, NumericalProfile, Stepped};
use flife_runtime::{
    Admission, Cancellation, Command, CommandBook, CommandStatus, Durability, JournalContents,
    JournalReplay, Outcome, checkpoint, replay_journal, restore,
};

fn direction(first: f64) -> [f64; 32] {
    let mut direction = [0.0; 32];
    direction[0] = first;
    direction
}

fn admit(world: &flife_engine::World, book: &mut CommandBook, command: Command) {
    assert!(matches!(
        book.admit(command, world.tick(), world.field().grid(), false),
        Admission::Accepted { retry: false, .. }
    ));
}

struct Recorded {
    config: ValidatedConfig,
    history: JournalContents,
    middle: Vec<u8>,
    digests: Vec<Sha256Digest>,
    continued: JournalContents,
}

fn recorded(mode: Durability) -> Recorded {
    let config = ecology(&[]);
    let mut world = found(&config);
    let mut book = CommandBook::new(SESSION, config.config_hash(), 32);
    book.set_durability(mode);
    for command in [
        command(1, at(0), inject([4, 4], 8.0)),
        command(
            2,
            at(2),
            Intervention::EditSource {
                source: 0,
                power: 0.0,
                direction: direction(-0.75),
            },
        ),
        command(3, at(6), inject([5, 5], 128.0)),
        command(
            4,
            at(9),
            Intervention::EditSource {
                source: 0,
                power: 240.0,
                direction: direction(0.5),
            },
        ),
        command(5, at(14), inject([7, 7], 32.0)),
        command(7, at(11), inject([6, 6], 64.0)),
        command(8, at(2), inject([8, 8], 12.0)),
        command(
            9,
            at(2),
            Intervention::InjectMaterialRegion {
                center: [16.0, 16.0],
                radius: 2.0,
                amount: 16.0,
                direction: direction(-0.25),
            },
        ),
        command(
            10,
            at(3),
            Intervention::ShiftSource {
                source: 0,
                displacement: [3.5, -2.0],
            },
        ),
    ] {
        admit(&world, &mut book, command);
    }
    let mut digests = vec![world.digest()];
    let mut middle = None;
    let mut history = None;
    for tick in 0..16 {
        if tick == 2 {
            for id in [3, 8] {
                assert!(matches!(
                    book.cancel(CommandId::new(id), world.tick()),
                    Cancellation::Cancelled { .. }
                ));
            }
        }
        if tick == 6 {
            assert!(matches!(
                book.cancel(CommandId::new(7), world.tick()),
                Cancellation::Cancelled { .. }
            ));
        }
        if tick == 7 {
            // This receipt is absent from the older checkpoint, while its
            // terminal outcome is present in the complete retained history.
            admit(&world, &mut book, command(6, at(8), inject([9, 9], 24.0)));
        }
        if tick == 4 {
            middle = Some(checkpoint(&world, &book).expect("middle checkpoint"));
        }
        if tick == 12 {
            history = Some(book.history());
        }
        advance(&mut world, &mut book);
        digests.push(world.digest());
    }
    Recorded {
        config,
        history: history.expect("recorded history"),
        middle: middle.expect("middle checkpoint"),
        digests,
        continued: book.history(),
    }
}

#[test]
fn historical_frames_keep_future_cancellations_and_apply_at_exact_boundaries() {
    let recorded = recorded(Durability::WriteAhead);
    let mut world = found(&recorded.config);
    let mut book = CommandBook::new(SESSION, recorded.config.config_hash(), 32);
    book.set_durability(Durability::WriteAhead);
    let mut replay = JournalReplay::new(&world, &mut book, &recorded.history).expect("cursor");
    assert_eq!(world.tick(), Tick::new(0));
    assert_eq!(book.outcome_cursor(), 0);
    assert_eq!(
        book.status(CommandId::new(3)),
        Some(&CommandStatus::Pending)
    );
    for target in [0, 2, 2, 3, 5, 6, 9, 10, 12, 14, 16] {
        replay
            .advance_to(&mut world, &mut book, Tick::new(target))
            .expect("historical frame");
        assert_eq!(world.tick(), Tick::new(target));
        assert_eq!(world.digest(), recorded.digests[target as usize]);
        if target == 2 {
            assert_eq!(
                book.status(CommandId::new(2)),
                Some(&CommandStatus::Pending)
            );
            assert!(matches!(
                book.status(CommandId::new(3)),
                Some(CommandStatus::Terminal(Outcome::Cancelled { boundary, .. }))
                    if *boundary == Tick::new(2)
            ));
            assert!(matches!(
                book.status(CommandId::new(8)),
                Some(CommandStatus::Terminal(Outcome::Cancelled { boundary, .. }))
                    if *boundary == Tick::new(2)
            ));
            assert_eq!(
                book.status(CommandId::new(7)),
                Some(&CommandStatus::Pending)
            );
        }
        if target == 3 {
            for id in [2, 9] {
                assert!(matches!(
                    book.status(CommandId::new(id)),
                    Some(CommandStatus::Terminal(Outcome::Applied { tick, published, .. }))
                        if *tick == Tick::new(2) && *published == Tick::new(3)
                ));
            }
        }
        if target == 6 {
            assert!(matches!(
                book.status(CommandId::new(7)),
                Some(CommandStatus::Terminal(Outcome::Cancelled { boundary, .. }))
                    if *boundary == Tick::new(6)
            ));
        }
        if target == 12 {
            assert_eq!(book.history(), recorded.history);
        }
        if target == 14 {
            assert_eq!(
                book.status(CommandId::new(5)),
                Some(&CommandStatus::Pending)
            );
        }
    }
    assert_eq!(book.history(), recorded.continued);
}

#[test]
fn a_checkpoint_cursor_matches_one_jump_and_preserves_volatile_receipts() {
    for mode in [Durability::Volatile, Durability::WriteAhead] {
        let recorded = recorded(mode);
        let restored = restore(
            &recorded.middle,
            NumericalProfile::reference_f32().expect("profile"),
        )
        .expect("middle restores");
        let (mut world, mut book) = (restored.world, restored.book);
        // Checkpoints retain individual receipts; the owning run supplies
        // the book's operating mode when opening it.
        book.set_durability(mode);
        world
            .set_cpu_workers(NonZeroUsize::new(4).expect("four"))
            .expect("workers");
        let mut replay = JournalReplay::new(&world, &mut book, &recorded.history).expect("cursor");
        assert_eq!(book.durability(), mode);
        replay
            .advance_to(&mut world, &mut book, Tick::new(12))
            .expect("jump across later receipt and cancellation");
        assert_eq!(world.digest(), recorded.digests[12]);
        assert_eq!(book.history(), recorded.history);
        assert_eq!(book.durability(), mode);

        replay
            .advance_to(&mut world, &mut book, Tick::new(16))
            .expect("continue pending work beyond recorded tail");
        assert_eq!(world.digest(), recorded.digests[16]);
        assert_eq!(book.history(), recorded.continued);
    }
}

#[test]
fn finishing_keeps_full_tail_recovery_semantics_without_running_pending_work() {
    let recorded = recorded(Durability::WriteAhead);
    let mut expected = found(&recorded.config);
    let mut expected_book = CommandBook::new(SESSION, recorded.config.config_hash(), 32);
    replay_journal(&mut expected, &mut expected_book, &recorded.history).expect("full recovery");
    assert_eq!(
        expected.tick(),
        Tick::new(10),
        "the last outcome publishes tick 10"
    );
    assert_eq!(expected.digest(), recorded.digests[10]);
    assert_eq!(expected_book.durability(), Durability::WriteAhead);

    let mut world = found(&recorded.config);
    let mut book = CommandBook::new(SESSION, recorded.config.config_hash(), 32);
    book.set_durability(Durability::WriteAhead);
    let mut replay = JournalReplay::new(&world, &mut book, &recorded.history).expect("cursor");
    replay
        .advance_to(&mut world, &mut book, Tick::new(2))
        .expect("early frame");
    replay
        .finish(&mut world, &mut book)
        .expect("remaining tail");
    assert_eq!(world.digest(), expected.digest());
    assert_eq!(book.history(), expected_book.history());
    replay
        .finish(&mut world, &mut book)
        .expect("idempotent finish");
    assert_eq!(world.tick(), Tick::new(10));
    assert_eq!(
        book.status(CommandId::new(5)),
        Some(&CommandStatus::Pending)
    );
}

#[test]
fn a_lost_suffix_of_a_published_tick_is_reconstructed_after_the_retained_prefix() {
    let recorded = recorded(Durability::WriteAhead);
    let mut prefix = recorded.history.clone();
    // The later admission was not present at the crash. The source edit
    // and material brush were committed together, but only the edit's
    // outcome reached the journal.
    prefix
        .accepted
        .retain(|(command, _)| command.id != CommandId::new(6));
    let cut = prefix
        .outcomes
        .iter()
        .position(|(id, _)| *id == CommandId::new(2))
        .expect("source edit outcome");
    prefix.outcomes.truncate(cut + 1);
    let mut world = found(&recorded.config);
    let mut book = CommandBook::new(SESSION, recorded.config.config_hash(), 32);
    replay_journal(&mut world, &mut book, &prefix).expect("recover the atomic publication");
    assert_eq!(world.tick(), Tick::new(3));
    assert_eq!(world.digest(), recorded.digests[3]);
    assert_eq!(book.outcome_cursor(), prefix.outcomes.len() as u64 + 1);
    assert!(matches!(
        book.status(CommandId::new(9)),
        Some(CommandStatus::Terminal(Outcome::Applied { tick, .. })) if *tick == Tick::new(2)
    ));

    let mut corrupt = prefix;
    if let Outcome::Applied { applied, .. } = &mut corrupt.outcomes[cut].1 {
        *applied = 1.0;
    }
    let mut world = found(&recorded.config);
    let mut book = CommandBook::new(SESSION, recorded.config.config_hash(), 32);
    assert!(matches!(
        replay_journal(&mut world, &mut book, &corrupt),
        Err(CoreError::StateConflict { .. })
    ));
}

#[test]
fn malformed_future_history_is_refused_before_the_book_or_mode_changes() {
    let recorded = recorded(Durability::WriteAhead);
    let mut cases = Vec::new();
    let mut invalid_source = recorded.history.clone();
    invalid_source.accepted[1].0.intervention = Intervention::EditSource {
        source: recorded.config.config().sources.count,
        power: 0.0,
        direction: direction(0.0),
    };
    cases.push(invalid_source);
    let mut invalid_order = recorded.history.clone();
    invalid_order.accepted[1].1.order += 1;
    cases.push(invalid_order);
    let mut invalid_cursor = recorded.history.clone();
    if let Outcome::Applied { cursor, .. } = &mut invalid_cursor.outcomes[0].1 {
        *cursor = 7;
    }
    cases.push(invalid_cursor);
    for history in cases {
        let mut world = found(&recorded.config);
        let digest = world.digest();
        let mut book = CommandBook::new(SESSION, recorded.config.config_hash(), 32);
        let before = book.history();
        assert!(JournalReplay::new(&world, &mut book, &history).is_err());
        assert_eq!(book.history(), before);
        assert_eq!(book.durability(), Durability::Volatile);
        assert_eq!(world.digest(), digest);
        assert!(replay_journal(&mut world, &mut book, &history).is_err());
        assert_eq!(book.history(), before);
        assert_eq!(book.durability(), Durability::Volatile);
        assert_eq!(world.digest(), digest);
    }
}

#[test]
fn backwards_requests_and_changes_outside_the_cursor_are_refused() {
    let recorded = recorded(Durability::WriteAhead);
    let mut world = found(&recorded.config);
    let mut book = CommandBook::new(SESSION, recorded.config.config_hash(), 32);
    let mut replay = JournalReplay::new(&world, &mut book, &recorded.history).expect("cursor");
    replay
        .advance_to(&mut world, &mut book, Tick::new(5))
        .expect("frame");
    let digest = world.digest();
    let history = book.history();
    assert!(matches!(
        replay.advance_to(&mut world, &mut book, Tick::new(4)),
        Err(CoreError::StateConflict { .. })
    ));
    assert_eq!(world.digest(), digest);
    assert_eq!(book.history(), history);

    admit(&world, &mut book, command(20, at(40), inject([1, 1], 1.0)));
    assert!(matches!(
        replay.advance_to(&mut world, &mut book, Tick::new(6)),
        Err(CoreError::StateConflict { .. })
    ));
    assert_eq!(world.digest(), digest);

    let mut world = found(&recorded.config);
    let mut book = CommandBook::new(SESSION, recorded.config.config_hash(), 32);
    let mut replay = JournalReplay::new(&world, &mut book, &recorded.history).expect("cursor");
    assert!(matches!(
        world.step().expect("external advance"),
        Stepped::Published(_)
    ));
    let digest = world.digest();
    assert!(matches!(
        replay.advance_to(&mut world, &mut book, Tick::new(2)),
        Err(CoreError::StateConflict { .. })
    ));
    assert_eq!(world.digest(), digest);
}

#[test]
fn a_future_failure_does_not_poison_an_earlier_requested_frame() {
    let config = ecology(&[
        ("sources", "count", "1"),
        ("sources", "power_per_source", "1.0e40"),
        ("sources", "sigma_world_units", "0.5"),
    ]);
    let mut failed = found(&config);
    let mut failed_book = CommandBook::new(SESSION, config.config_hash(), 8);
    failed_book.set_durability(Durability::WriteAhead);
    for id in [1, 2] {
        admit(
            &failed,
            &mut failed_book,
            command(id, at(50 + id * 10), inject([2, 2], 1.0)),
        );
    }
    loop {
        assert!(
            failed.tick() < Tick::new(60),
            "the real fault precedes the commands"
        );
        let sealed = failed_book.seal(failed.tick()).expect("seal");
        let interventions: Vec<_> = sealed
            .iter()
            .map(|&(_, intervention)| intervention)
            .collect();
        match failed.step_with(&interventions) {
            Ok(Stepped::Published(report)) => {
                failed_book.published(&report, &sealed).expect("published");
            }
            Err(CoreError::NumericalInvalid { .. }) => {
                let fault = failed.fault().expect("stopped");
                let detail = format!(
                    "the run stopped under stop-and-preserve advancing tick {}: {}",
                    fault.tick.get(),
                    fault.error
                );
                failed_book.fail_unfinished(&detail);
                break;
            }
            other => panic!("unexpected step: {other:?}"),
        }
    }
    let history = failed_book.history();
    let mut world = found(&config);
    let mut book = CommandBook::new(SESSION, config.config_hash(), 8);
    book.set_durability(Durability::WriteAhead);
    let mut replay = JournalReplay::new(&world, &mut book, &history).expect("cursor");
    replay
        .advance_to(&mut world, &mut book, failed.tick())
        .expect("the last committed frame remains available");
    assert_eq!(world.digest(), failed.digest());
    assert!(
        world.fault().is_none(),
        "no lookahead past the requested frame"
    );
    assert_eq!(book.outcome_cursor(), 0);
    let target = failed.tick().next().expect("next");
    assert!(matches!(
        replay.advance_to(&mut world, &mut book, target),
        Err(CoreError::StateConflict { .. })
    ));
    assert_eq!(world.tick(), failed.tick());
    assert_eq!(world.digest(), failed.digest());
    assert!(world.fault().is_some());
    assert_eq!(book.history(), history);

    for retained in 1..=history.outcomes.len() {
        let mut prefix = history.clone();
        prefix.outcomes.truncate(retained);
        let mut recovered = found(&config);
        let mut recovered_book = CommandBook::new(SESSION, config.config_hash(), 8);
        replay_journal(&mut recovered, &mut recovered_book, &prefix)
            .expect("fault recovery, including a lost terminal suffix");
        assert_eq!(recovered.digest(), failed.digest());
        assert!(recovered.fault().is_some());
        assert_eq!(recovered_book.history(), history);
    }
}

#[test]
fn a_capacity_pause_keeps_the_last_reconstructible_frame_unchanged() {
    let config = ecology(&[("population", "maximum_count", "48")]);
    let mut reference = found(&config);
    let pause = loop {
        assert!(
            reference.tick() < Tick::new(512),
            "the fixture reaches capacity"
        );
        match reference.step().expect("advance") {
            Stepped::Published(_) => {}
            Stepped::Paused(_) => break reference.tick(),
        }
    };
    let mut world = found(&config);
    let mut book = CommandBook::new(SESSION, config.config_hash(), 8);
    let history = book.history();
    let mut replay = JournalReplay::new(&world, &mut book, &history).expect("cursor");
    replay
        .advance_to(&mut world, &mut book, pause)
        .expect("last frame");
    assert_eq!(world.digest(), reference.digest());
    assert!(matches!(
        replay.advance_to(&mut world, &mut book, pause.next().expect("next")),
        Err(CoreError::StateConflict { .. })
    ));
    assert_eq!(world.tick(), pause);
    assert_eq!(world.digest(), reference.digest());
    assert!(world.fault().is_none());
}
