//! Source edits are admitted against the world's immutable source identities,
//! before the command book or write-ahead journal can accept them.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers: a failure is a test failure"
)]

mod common;

use common::{SESSION, at, command, cx, ecology, found, lab, reference};
use flife_core::checkpoint::CheckpointWriter;
use flife_core::ids::SessionId;
use flife_core::{CoreError, Sha256Digest, Tick};
use flife_engine::{Intervention, MATERIAL_CHANNELS, NumericalProfile};
use flife_runtime::{
    Admission, Command, CommandBook, CommandStatus, Rejection, RunEnd, SessionConfig, checkpoint,
    open_restored, replay_journal, restore,
};

const fn edit(source: u32) -> Intervention {
    Intervention::EditSource {
        source,
        power: 0.0,
        direction: [0.0; MATERIAL_CHANNELS],
    }
}

const fn shift(source: u32) -> Intervention {
    Intervention::ShiftSource {
        source,
        displacement: [3.5, -2.0],
    }
}

#[test]
fn source_shifts_reject_bad_identity_and_nonfinite_coordinates_before_acceptance() {
    let config = ecology(&[]);
    let expected = reference(&config, 3, &[(0, shift(0))]);
    for seed in 0..4 {
        let outside = config.config().sources.count;
        let (_, closed) = lab(seed, &config, move |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                for intervention in [
                    shift(outside),
                    Intervention::ShiftSource {
                        source: 0,
                        displacement: [f64::NAN, 0.0],
                    },
                    Intervention::ShiftSource {
                        source: 0,
                        displacement: [0.0, f64::INFINITY],
                    },
                ] {
                    let invalid = command(1, at(0), intervention);
                    assert!(matches!(
                        handle.submit(&cx, invalid).await.expect("answered"),
                        Admission::Rejected(Rejection::Invalid(_))
                    ));
                    assert_eq!(handle.status(&cx, invalid.id).await.expect("status"), None);
                }
                let valid = command(1, at(0), shift(0));
                assert!(matches!(
                    handle.submit(&cx, valid).await.expect("accepted"),
                    Admission::Accepted { retry: false, .. }
                ));
                assert!(matches!(
                    handle.submit(&cx, valid).await.expect("retry"),
                    Admission::Accepted { retry: true, .. }
                ));
                let run = handle.start(&cx, Some(Tick::new(3))).await.expect("start");
                assert!(matches!(
                    run.ended(&cx).await.expect("run"),
                    RunEnd::Reached(_)
                ));
                handle.close(&cx).await.expect("close");
            })]
        });
        assert_eq!(closed.book.admitted(), 1);
        assert_eq!(closed.book.outcome_cursor(), 1);
        assert_eq!(closed.world.digest(), expected.digest(), "Lab seed {seed}");
    }
}

#[test]
fn sessions_refuse_unknown_sources_without_reserving_command_identities() {
    let config = ecology(&[]);
    let invalid = command(1, at(0), edit(config.config().sources.count));
    let valid = Command {
        intervention: edit(config.config().sources.count - 1),
        ..invalid
    };
    let expected = reference(&config, 3, &[(0, valid.intervention)]);
    for seed in 0..8 {
        let (_, closed) = lab(seed, &config, |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                let wrong_session = Command {
                    session: SessionId::new(SESSION.get() + 1),
                    ..invalid
                };
                assert!(matches!(
                    handle.submit(&cx, wrong_session).await.expect("answered"),
                    Admission::Rejected(Rejection::WrongSession { .. })
                ));
                let wrong_revision = Command {
                    expected_revision: Some(Sha256Digest::of(b"another configuration")),
                    ..invalid
                };
                assert!(matches!(
                    handle.submit(&cx, wrong_revision).await.expect("answered"),
                    Admission::Rejected(Rejection::RevisionMismatch { .. })
                ));
                assert!(matches!(
                    handle.submit(&cx, invalid).await.expect("answered"),
                    Admission::Rejected(Rejection::Invalid(CoreError::NumericalInvalid {
                        quantity: "source identity",
                        ..
                    }))
                ));
                assert_eq!(handle.status(&cx, invalid.id).await.expect("status"), None);
                let snapshot = handle.inspect(&cx).await.expect("inspect");
                assert_eq!((snapshot.admitted, snapshot.unfinished), (0, 0));

                let first = handle.submit(&cx, valid).await.expect("corrected");
                assert!(matches!(
                    first,
                    Admission::Accepted { accepted, retry: false, .. } if accepted.order == 0
                ));
                assert!(matches!(
                    handle.submit(&cx, valid).await.expect("retry"),
                    Admission::Accepted { retry: true, .. }
                ));
                assert!(matches!(
                    handle.submit(&cx, invalid).await.expect("conflict"),
                    Admission::Rejected(Rejection::ConflictingReuse { .. })
                ));
                assert!(matches!(
                    handle
                        .submit(&cx, wrong_session)
                        .await
                        .expect("wrong session"),
                    Admission::Rejected(Rejection::WrongSession { .. })
                ));

                // Admission remains available while the owner can hold a
                // prepared candidate's mutable borrow of the world.
                let running = handle.start(&cx, Some(Tick::new(3))).await.expect("start");
                assert!(matches!(
                    handle
                        .submit(&cx, command(2, at(50), edit(u32::MAX)))
                        .await
                        .expect("answered while running"),
                    Admission::Rejected(Rejection::Invalid(_))
                ));
                assert!(matches!(
                    running.ended(&cx).await.expect("run"),
                    RunEnd::Reached(boundary) if boundary.tick == Tick::new(3)
                ));
                handle.close(&cx).await.expect("close");
            })]
        });
        assert_eq!(closed.book.admitted(), 1);
        assert_eq!(closed.book.outcome_cursor(), 1);
        assert_eq!(closed.world.digest(), expected.digest(), "Lab seed {seed}");
    }
}

#[test]
fn future_source_edits_are_validated_when_restoring_or_replaying() {
    let config = ecology(&[]);
    for intervention in [
        edit(config.config().sources.count),
        edit(u32::MAX),
        shift(config.config().sources.count),
        shift(u32::MAX),
    ] {
        let mut world = found(&config);
        let digest = world.digest();
        let invalid = command(1, at(1000), intervention);
        let mut book = CommandBook::new(SESSION, config.config_hash(), 16);
        // This low-level book API only has a grid. Construct a structurally
        // valid persisted closure whose source does not exist in the world.
        assert!(matches!(
            book.admit(invalid, world.tick(), world.field().grid(), false),
            Admission::Accepted { retry: false, .. }
        ));
        assert!(matches!(
            checkpoint(&world, &book),
            Err(CoreError::StateConflict { .. })
        ));
        let mut writer = CheckpointWriter::new(&config.config().model);
        world.write_checkpoint(&mut writer).expect("world chunks");
        book.write_checkpoint(&mut writer).expect("command chunks");
        let bytes = writer.finish().expect("valid container and chunk hashes");
        assert!(matches!(
            restore(&bytes, NumericalProfile::reference_f32().expect("profile")),
            Err(CoreError::IncompatibleCheckpoint { reason }) if reason.contains("source")
        ));
        assert!(matches!(
            open_restored(
                found(&config),
                book.clone(),
                SessionConfig::from_config(SESSION, &config).expect("limits"),
            ),
            Err(CoreError::StateConflict { .. })
        ));

        let mut restored_book = CommandBook::new(SESSION, config.config_hash(), 16);
        let before = restored_book.history();
        let durability = restored_book.durability();
        let mut journal = book.history();
        assert!(
            journal.outcomes.is_empty(),
            "the invalid command is in the future"
        );
        assert!(matches!(
            replay_journal(&mut world, &mut restored_book, &journal),
            Err(CoreError::StateConflict { .. })
        ));
        assert_eq!(world.digest(), digest);
        assert_eq!(restored_book.history(), before);
        assert_eq!(restored_book.durability(), durability);
        assert!(world.fault().is_none());

        // Recovery remains usable after refusal; an existing source at the
        // same future boundary is accepted without stepping the world.
        journal.accepted[0].0.intervention = edit(0);
        replay_journal(&mut world, &mut restored_book, &journal).expect("valid recovery");
        assert_eq!(restored_book.admitted(), 1);
        assert_eq!(
            restored_book.status(invalid.id),
            Some(&CommandStatus::Pending)
        );
        assert_eq!(
            restored_book
                .command(invalid.id)
                .expect("held")
                .intervention,
            edit(0)
        );
        assert_eq!(world.digest(), digest);
    }
}
