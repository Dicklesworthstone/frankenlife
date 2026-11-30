//! FL-022 evidence (plan §12.3, §14.3): a seeded introduction is a command
//! like an injection. Its canonical record is its own tag, the cell, the
//! count and the energy, and it round-trips; a truncated, extended or
//! misnamed record is refused. The book admits an introduction within the
//! rules, refuses one outside them, and applies it at its boundary. The
//! expected world comes from a world stepped directly with the same
//! intervention, never from the book.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers: a failure in one is a test failure"
)]

mod common;

use common::{SESSION, advance, at, command, ecology, found, inject, reference};
use flife_core::ids::{CommandId, OrganismId};
use flife_core::{CoreError, Tick};
use flife_engine::Intervention;
use flife_runtime::{
    Admission, Command, CommandBook, CommandStatus, Outcome, Rejection, checkpoint, restore,
};

const fn introduce(cell: [u32; 2], count: u32, energy: f64) -> Intervention {
    Intervention::IntroduceOrganisms {
        cell,
        count,
        energy,
    }
}

/// The payload is `introduce-organisms`, NUL, the cell, the count and the
/// energy's bits; it decodes to the same command, and every field is
/// content.
#[test]
fn an_introduction_record_is_its_tag_cell_count_and_energy() {
    let introducing = command(4, at(7), introduce([3, 9], 12, 1.5));
    let bytes = introducing.canonical_bytes();
    let mut tail = b"introduce-organisms\0".to_vec();
    tail.extend_from_slice(&3_u32.to_le_bytes());
    tail.extend_from_slice(&9_u32.to_le_bytes());
    tail.extend_from_slice(&12_u32.to_le_bytes());
    tail.extend_from_slice(&1.5_f64.to_bits().to_le_bytes());
    assert!(bytes.ends_with(&tail));
    // The prefix is the injection's: the schema through the revision.
    let energy = command(4, at(7), inject([3, 9], 1.5)).canonical_bytes();
    let prefix = energy.len() - (b"inject-energy\0".len() + 4 + 4 + 8);
    assert_eq!(bytes[..prefix], energy[..prefix]);
    assert_eq!(bytes.len(), prefix + tail.len());
    assert_eq!(
        Command::from_canonical_bytes(&bytes).expect("decodes"),
        introducing
    );
    let hash = introducing.content_hash();
    for other in [
        introduce([9, 3], 12, 1.5),
        introduce([3, 9], 13, 1.5),
        introduce([3, 9], 12, 1.25),
    ] {
        assert_ne!(command(4, at(7), other).content_hash(), hash, "{other:?}");
    }
}

/// A record missing its energy's last byte, with a byte more, or with its
/// tag misspelled is refused.
#[test]
fn truncated_extended_or_misnamed_introduction_records_are_refused() {
    let bytes = command(2, at(5), introduce([1, 1], 2, 2.0)).canonical_bytes();
    let mut extended = bytes.clone();
    extended.push(0);
    let tag = bytes
        .windows(b"introduce-organisms".len())
        .position(|window| window == b"introduce-organisms")
        .expect("the tag");
    let mut misnamed = bytes.clone();
    misnamed[tag] = b'I';
    for refused in [bytes[..bytes.len() - 1].to_vec(), extended, misnamed] {
        assert!(
            matches!(
                Command::from_canonical_bytes(&refused),
                Err(CoreError::IncompatibleCheckpoint { .. })
            ),
            "{} bytes",
            refused.len()
        );
    }
}

/// The book refuses an introduction of no organisms, admits one within the
/// rules for an exact boundary and applies it there: the outcome is the
/// endowments it added, and the world equals one stepped directly with the
/// same introduction.
#[test]
fn the_book_applies_an_introduction_at_its_boundary() {
    let config = ecology(&[]);
    let mut world = found(&config);
    let grid = *world.field().grid();
    let mut book = CommandBook::new(SESSION, config.config_hash(), 16);
    assert!(matches!(
        book.admit(
            command(1, at(9), introduce([8, 8], 0, 5.0)),
            world.tick(),
            &grid,
            false
        ),
        Admission::Rejected(_)
    ));
    let intervention = introduce([8, 8], 7, 2.25);
    let admitted = book.admit(command(2, at(9), intervention), world.tick(), &grid, false);
    assert!(
        matches!(admitted, Admission::Accepted { retry: false, .. }),
        "{admitted:?}"
    );
    let mut reported = None;
    while world.tick().get() < 20 {
        let report = advance(&mut world, &mut book);
        if report.from == Tick::new(9) {
            let [applied] = report.interventions.as_slice() else {
                panic!("one intervention: {:?}", report.interventions);
            };
            assert_eq!(applied.intervention, intervention);
            assert_eq!(applied.introduced, 7);
            reported = Some(applied.applied);
        }
    }
    let reported = reported.expect("applied at tick 9");
    assert_eq!(reported.to_bits(), (7.0_f64 * 2.25).to_bits());
    let Some(CommandStatus::Terminal(Outcome::Applied { tick, applied, .. })) =
        book.status(CommandId::new(2)).cloned()
    else {
        panic!("applied");
    };
    assert_eq!(tick, Tick::new(9));
    assert_eq!(applied.to_bits(), reported.to_bits());
    assert_eq!(
        world.digest(),
        reference(&config, 20, &[(9, intervention)]).digest()
    );
}

/// A clone record retains the full stable donor identity before its cell,
/// count and endowment. Changing any component changes idempotency content.
#[test]
fn clone_introduction_records_preserve_donor_identity_and_exact_energy() {
    let donor = OrganismId::new(0x0102_0304_0506_0708);
    let intervention = Intervention::IntroduceClones {
        donor,
        cell: [3, 9],
        count: 12,
        energy: 1.5,
    };
    let cloning = command(4, at(7), intervention);
    let bytes = cloning.canonical_bytes();
    let mut tail = b"introduce-clones\0".to_vec();
    tail.extend_from_slice(&[8, 7, 6, 5, 4, 3, 2, 1]);
    tail.extend_from_slice(&[3, 0, 0, 0, 9, 0, 0, 0, 12, 0, 0, 0]);
    tail.extend_from_slice(&[0, 0, 0, 0, 0, 0, 248, 63]);
    let energy = command(4, at(7), inject([3, 9], 1.5)).canonical_bytes();
    let prefix = energy.len() - (b"inject-energy\0".len() + 4 + 4 + 8);
    assert_eq!(bytes[..prefix], energy[..prefix]);
    assert_eq!(&bytes[prefix..], tail.as_slice());
    assert_eq!(
        Command::from_canonical_bytes(&bytes).expect("decodes"),
        cloning
    );

    let hash = cloning.content_hash();
    for other in [
        Intervention::IntroduceClones {
            donor: OrganismId::new(donor.get() + 1),
            cell: [3, 9],
            count: 12,
            energy: 1.5,
        },
        Intervention::IntroduceClones {
            donor,
            cell: [9, 3],
            count: 12,
            energy: 1.5,
        },
        Intervention::IntroduceClones {
            donor,
            cell: [3, 9],
            count: 13,
            energy: 1.5,
        },
        Intervention::IntroduceClones {
            donor,
            cell: [3, 9],
            count: 12,
            energy: 1.25,
        },
        introduce([3, 9], 12, 1.5),
    ] {
        assert_ne!(command(4, at(7), other).content_hash(), hash, "{other:?}");
    }
    let mut extended = bytes.clone();
    extended.push(0);
    let mut misnamed = bytes.clone();
    misnamed[prefix] = b'I';
    for refused in [bytes[..bytes.len() - 1].to_vec(), extended, misnamed] {
        assert!(matches!(
            Command::from_canonical_bytes(&refused),
            Err(CoreError::IncompatibleCheckpoint { .. })
        ));
    }
}

/// Pending clone introductions survive an actual checkpoint and apply once,
/// matching a directly stepped world before and after an idempotent retry.
#[test]
fn pending_clone_introduction_restores_and_applies_once_at_its_boundary() {
    let config = ecology(&[
        ("population", "initial_energy", "10.0"),
        ("reproduction", "maximum_attempt_rate_per_second", "0.0"),
    ]);
    let mut world = found(&config);
    let donor = world.population().ids().next().expect("a living donor");
    let grid = *world.field().grid();
    let intervention = Intervention::IntroduceClones {
        donor,
        cell: [8, 8],
        count: 3,
        energy: 2.25,
    };
    let cloning = command(11, at(7), intervention);
    let mut book = CommandBook::new(SESSION, config.config_hash(), 16);
    assert!(matches!(
        book.admit(cloning, world.tick(), &grid, false),
        Admission::Accepted { retry: false, .. }
    ));
    while world.tick().get() < 3 {
        advance(&mut world, &mut book);
    }
    let bytes = checkpoint(&world, &book).expect("checkpoint with pending clones");
    let mut restored = restore(&bytes, world.profile()).expect("restore pending clones");
    assert_eq!(restored.world.digest(), world.digest());
    assert_eq!(
        restored.book.status(cloning.id),
        Some(&CommandStatus::Pending)
    );
    assert_eq!(
        checkpoint(&restored.world, &restored.book).expect("canonical checkpoint"),
        bytes
    );
    assert!(matches!(
        restored
            .book
            .admit(cloning, restored.world.tick(), &grid, false),
        Admission::Accepted {
            retry: true,
            status: CommandStatus::Pending,
            ..
        }
    ));

    let mut applications = 0;
    while world.tick().get() < 12 {
        let report = advance(&mut world, &mut book);
        let replayed = advance(&mut restored.world, &mut restored.book);
        assert_eq!(report, replayed);
        if report.from == Tick::new(7) {
            let [applied] = report.interventions.as_slice() else {
                panic!("one clone introduction: {:?}", report.interventions);
            };
            assert_eq!(applied.intervention, intervention);
            assert_eq!(applied.introduced, 3);
            assert_eq!(applied.applied.to_bits(), 6.75_f64.to_bits());
            applications += 1;
        } else {
            assert!(report.interventions.is_empty());
        }
    }
    assert_eq!(applications, 1);
    assert_eq!(restored.book.unfinished(), 0);
    assert_eq!(restored.world.digest(), world.digest());
    assert_eq!(
        world.digest(),
        reference(&config, 12, &[(7, intervention)]).digest()
    );
    assert!(matches!(
        restored
            .book
            .admit(cloning, restored.world.tick(), &grid, false),
        Admission::Accepted {
            retry: true,
            status: CommandStatus::Terminal(Outcome::Applied { .. }),
            ..
        }
    ));
    let mut conflicting = cloning;
    conflicting.intervention = Intervention::IntroduceClones {
        donor: OrganismId::new(donor.get() + 1),
        cell: [8, 8],
        count: 3,
        energy: 2.25,
    };
    assert!(matches!(
        restored
            .book
            .admit(conflicting, restored.world.tick(), &grid, false),
        Admission::Rejected(Rejection::ConflictingReuse { .. })
    ));
    assert_eq!(restored.book.outcome_stream(), book.outcome_stream());
}
