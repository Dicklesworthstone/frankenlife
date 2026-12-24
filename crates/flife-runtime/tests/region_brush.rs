//! FL-022: region brushes retain their exact world-space payload through
//! admission, cancellation, checkpoints and journal replay. The direct
//! world is the oracle for the command protocol's resulting scientific state.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers: a failure is a test failure"
)]

mod common;

use common::{SESSION, advance, at, command, cx, ecology, found, lab, reference};
use flife_core::{CoreError, Tick, ValidatedConfig, validate};
use flife_engine::{
    FieldCarrier, Intervention, MATERIAL_CHANNELS, NumericalProfile, TRAIL_CHANNELS,
};
use flife_runtime::{
    Admission, Cancellation, Command, CommandBook, CommandStatus, Outcome, Rejection, RunEnd,
    checkpoint, replay_journal, restore,
};

const fn energy(center: [f64; 2], radius: f64, amount: f64) -> Intervention {
    Intervention::InjectEnergyRegion {
        center,
        radius,
        amount,
    }
}

fn material(center: [f64; 2], radius: f64, amount: f64) -> Intervention {
    let mut direction = [0.0; MATERIAL_CHANNELS];
    direction[0] = 0.6;
    direction[7] = -0.0;
    direction[31] = -0.8;
    Intervention::InjectMaterialRegion {
        center,
        radius,
        amount,
        direction,
    }
}

/// An independently written complete canonical record pins both tags,
/// every scalar's order, and the signed-zero component. Malformed records
/// must not acquire a different interpretation on replay.
#[test]
fn region_records_preserve_every_payload_bit_and_refuse_damage() {
    for (intervention, tag, composition) in [
        (energy([0.25, 1.5], 2.5, 7.0), "inject-energy-region", false),
        (
            material([0.25, 1.5], 2.5, 7.0),
            "inject-material-region",
            true,
        ),
    ] {
        let brushing = command(4, at(7), intervention);
        let mut expected = b"frankenlife.command.v1\0".to_vec();
        expected.extend_from_slice(&7_u64.to_le_bytes()); // session
        expected.extend_from_slice(&4_u64.to_le_bytes()); // command
        expected.push(1); // exact target
        expected.extend_from_slice(&7_u64.to_le_bytes()); // boundary
        expected.extend_from_slice(&[0, 0]); // no retargeting or revision
        let tag_at = expected.len();
        expected.extend_from_slice(tag.as_bytes());
        expected.push(0);
        for number in [0.25_f64, 1.5, 2.5, 7.0] {
            expected.extend_from_slice(&number.to_le_bytes());
        }
        if composition {
            for channel in 0..MATERIAL_CHANNELS {
                let component = match channel {
                    0 => 0.6_f64,
                    7 => -0.0,
                    31 => -0.8,
                    _ => 0.0,
                };
                expected.extend_from_slice(&component.to_le_bytes());
            }
        }
        assert_eq!(brushing.canonical_bytes(), expected);
        let decoded = Command::from_canonical_bytes(&expected).expect("decodes");
        assert_eq!(decoded.canonical_bytes(), expected);
        assert_eq!(decoded.content_hash(), brushing.content_hash());

        let mut extended = expected.clone();
        extended.push(0);
        let mut misnamed = expected.clone();
        misnamed[tag_at] = b'I';
        for damaged in [expected[..expected.len() - 1].to_vec(), extended, misnamed] {
            assert!(matches!(
                Command::from_canonical_bytes(&damaged),
                Err(CoreError::IncompatibleCheckpoint { .. })
            ));
        }
    }
    let original = command(4, at(7), material([0.25, 1.5], 2.5, 7.0));
    let mut other_direction = [0.0; MATERIAL_CHANNELS];
    other_direction[0] = 0.6;
    other_direction[31] = -0.8;
    for changed in [
        material([0.5, 1.5], 2.5, 7.0),
        material([0.25, 1.5], 3.0, 7.0),
        material([0.25, 1.5], 2.5, 8.0),
        energy([0.25, 1.5], 2.5, 7.0),
        Intervention::InjectMaterialRegion {
            center: [0.25, 1.5],
            radius: 2.5,
            amount: 7.0,
            direction: other_direction,
        },
    ] {
        assert_ne!(
            command(4, at(7), changed).content_hash(),
            original.content_hash(),
            "geometry, total energy, kind and every direction bit are command content"
        );
    }
}

/// Invalid regions never enter the schedule. Retrying the same identity
/// with valid content is a first admission, not a retry of a rejected brush.
#[test]
fn admission_refuses_invalid_regions_without_reserving_the_identity() {
    let config = ecology(&[]);
    let world = found(&config);
    let mut book = CommandBook::new(SESSION, config.config_hash(), 16);
    let mut direction = [0.0; MATERIAL_CHANNELS];
    direction[0] = 1.0;
    direction[1] = 0.1;
    for invalid in [
        energy([32.0, 0.0], 1.0, 1.0),
        energy([0.0, f64::NAN], 1.0, 1.0),
        energy([0.0, 0.0], 0.0, 1.0),
        energy([0.0, 0.0], 16.1, 1.0),
        energy([0.0, 0.0], 1.0, f64::INFINITY),
        Intervention::InjectMaterialRegion {
            center: [0.0, 0.0],
            radius: 1.0,
            amount: 1.0,
            direction,
        },
    ] {
        assert!(matches!(
            book.admit(
                command(1, at(0), invalid),
                world.tick(),
                world.field().grid(),
                false
            ),
            Admission::Rejected(Rejection::Invalid(_))
        ));
    }
    assert_eq!(book.admitted(), 0);
    assert_eq!(book.unfinished(), 0);
    assert!(matches!(
        book.admit(
            command(1, at(0), material([0.0, 0.0], 1.0, 1.0)),
            world.tick(),
            world.field().grid(),
            false
        ),
        Admission::Accepted { retry: false, .. }
    ));
}

/// A checkpoint after the earlier-applied brush still contains the brush
/// admitted first for a later tick. Replay also reproduces a cancellation
/// made after that checkpoint, without applying or forgetting either one.
#[test]
fn pending_regions_and_cancellations_replay_once_from_a_checkpoint() {
    let config = ecology(&[]);
    let mut world = found(&config);
    let grid = *world.field().grid();
    let mut book = CommandBook::new(SESSION, config.config_hash(), 16);
    let late = command(1, at(20), material([0.0, 0.0], 2.0, 7.5));
    let early = command(2, at(3), energy([15.5, 7.5], 1.0, 12.0));
    let cancelled = command(3, at(12), material([16.0, 16.0], 3.0, 100.0));
    for command in [late, early, cancelled] {
        assert!(matches!(
            book.admit(command, world.tick(), &grid, false),
            Admission::Accepted { retry: false, .. }
        ));
    }
    while world.tick().get() < 5 {
        advance(&mut world, &mut book);
    }
    let bytes = checkpoint(&world, &book).expect("checkpoint");
    let mut restored =
        restore(&bytes, NumericalProfile::reference_f32().expect("profile")).expect("restore");
    assert_eq!(restored.world.digest(), world.digest());
    assert_eq!(restored.book.status(late.id), Some(&CommandStatus::Pending));
    assert_eq!(
        restored.book.status(cancelled.id),
        Some(&CommandStatus::Pending)
    );
    assert_eq!(
        checkpoint(&restored.world, &restored.book).expect("re-encode"),
        bytes
    );

    assert!(matches!(
        book.cancel(cancelled.id, world.tick()),
        Cancellation::Cancelled { sealed: false, .. }
    ));
    while world.tick().get() < 21 {
        advance(&mut world, &mut book);
    }
    replay_journal(&mut restored.world, &mut restored.book, &book.history()).expect("replay");
    let direct = reference(
        &config,
        21,
        &[(3, early.intervention), (20, late.intervention)],
    );
    assert_eq!(world.digest(), direct.digest());
    assert_eq!(restored.world.digest(), direct.digest());
    assert_eq!(restored.book.outcome_stream(), book.outcome_stream());
    assert_eq!(
        restored.book.outcome_stream(),
        &[early.id, cancelled.id, late.id]
    );
    for command in [early, late, cancelled] {
        assert_eq!(restored.book.status(command.id), book.status(command.id));
        assert!(matches!(
            restored
                .book
                .admit(command, restored.world.tick(), &grid, false),
            Admission::Accepted { retry: true, .. }
        ));
    }
    let changed = Command {
        intervention: material([0.0, 0.0], 2.5, 7.5),
        ..late
    };
    assert!(matches!(
        restored
            .book
            .admit(changed, restored.world.tick(), &grid, false),
        Admission::Rejected(Rejection::ConflictingReuse { .. })
    ));
    let next = advance(&mut world, &mut book);
    let replayed = advance(&mut restored.world, &mut restored.book);
    assert_eq!(next, replayed);
    assert!(
        next.interventions.is_empty(),
        "retries never repeat a brush"
    );
}

/// The real session owner admits both region kinds while paused, cancels a
/// future brush, and publishes only the two surviving commands at their
/// exact boundaries, across independently scheduled Lab runs.
#[test]
fn the_session_applies_regions_at_their_boundaries_and_honors_cancellation() {
    let config = ecology(&[]);
    let early = command(1, at(0), energy([0.0, 0.0], 1.0, 4.0));
    let late = command(2, at(3), material([31.75, 0.25], 2.0, 9.0));
    let cancelled = command(3, at(1), energy([16.0, 16.0], 4.0, 1000.0));
    let expected = reference(
        &config,
        5,
        &[(0, early.intervention), (3, late.intervention)],
    );
    for seed in [1, 7, 41] {
        let (_, closed) = lab(seed, &config, |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                for command in [early, late, cancelled] {
                    assert!(matches!(
                        handle.submit(&cx, command).await.expect("submit"),
                        Admission::Accepted { retry: false, .. }
                    ));
                }
                assert!(matches!(
                    handle.cancel(&cx, cancelled.id).await.expect("cancel"),
                    Cancellation::Cancelled { .. }
                ));
                assert!(matches!(
                    handle.run_until(&cx, Tick::new(5)).await.expect("run"),
                    RunEnd::Reached(boundary) if boundary.tick == Tick::new(5)
                ));
                for command in [early, late] {
                    assert!(matches!(
                        handle.submit(&cx, command).await.expect("retry"),
                        Admission::Accepted {
                            retry: true,
                            status: CommandStatus::Terminal(Outcome::Applied { .. }),
                            ..
                        }
                    ));
                }
                handle.close(&cx).await.expect("close");
            })]
        });
        assert_eq!(closed.world.digest(), expected.digest(), "Lab seed {seed}");
        assert_eq!(closed.book.outcome_cursor(), 3);
        for (command, tick) in [(early, 0), (late, 3)] {
            assert!(matches!(
                closed.book.status(command.id),
                Some(CommandStatus::Terminal(Outcome::Applied { tick: at, applied, .. }))
                    if *at == Tick::new(tick) && *applied > 0.0
                    && *applied <= command.intervention.declared_energy()
            ));
        }
    }
}

fn trail_config() -> ValidatedConfig {
    let mut config = ecology(&[]).config().clone();
    config.model = "field-ecology-v2".into();
    config.v2 = Some(flife_core::V2Config {
        profile: "minimal".into(),
        enabled_features: vec!["dual-carrier-trails".into()],
        ..Default::default()
    });
    validate(config).expect("dual-carrier ecology")
}

fn trail(center: [f64; 2], radius: f64, amount: f64) -> Intervention {
    let mut direction = [0.0; TRAIL_CHANNELS];
    direction[0] = 0.6;
    direction[1] = -0.0;
    direction[7] = -0.8;
    Intervention::InjectTrailRegion {
        center,
        radius,
        amount,
        direction,
    }
}

#[test]
fn trail_command_records_pin_the_carrier_and_all_eight_local_components() {
    let brushing = command(4, at(7), trail([0.25, 1.5], 2.5, 7.0));
    let mut expected = b"frankenlife.command.v1\0".to_vec();
    expected.extend_from_slice(&7_u64.to_le_bytes());
    expected.extend_from_slice(&4_u64.to_le_bytes());
    expected.push(1);
    expected.extend_from_slice(&7_u64.to_le_bytes());
    expected.extend_from_slice(&[0, 0]);
    expected.extend_from_slice(b"inject-trail-region\0");
    for number in [
        0.25_f64, 1.5, 2.5, 7.0, 0.6, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.8,
    ] {
        expected.extend_from_slice(&number.to_le_bytes());
    }
    assert_eq!(brushing.canonical_bytes(), expected);
    let decoded = Command::from_canonical_bytes(&expected).expect("decode");
    assert_eq!(decoded.canonical_bytes(), expected);
    assert_eq!(decoded.content_hash(), brushing.content_hash());
    assert_ne!(
        brushing.content_hash(),
        command(4, at(7), material([0.25, 1.5], 2.5, 7.0)).content_hash()
    );
    let mut extended = expected.clone();
    extended.push(0);
    for malformed in [expected[..expected.len() - 1].to_vec(), extended] {
        assert!(matches!(
            Command::from_canonical_bytes(&malformed),
            Err(CoreError::IncompatibleCheckpoint { .. })
        ));
    }
}

#[test]
fn session_trail_admission_requires_carrier_one_without_reserving_a_rejected_id() {
    let single = ecology(&[]);
    let invalid = command(1, at(0), trail([0.0, 0.0], 1.0, 4.0));
    let ordinary = command(1, at(0), energy([0.0, 0.0], 1.0, 4.0));
    for seed in [1, 41] {
        let (_, closed) = lab(seed, &single, |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                assert!(matches!(
                    handle.submit(&cx, invalid).await.expect("answer"),
                    Admission::Rejected(Rejection::Invalid(CoreError::MissingCapability { .. }))
                ));
                assert_eq!(handle.status(&cx, invalid.id).await.expect("status"), None);
                assert!(matches!(
                    handle.submit(&cx, ordinary).await.expect("corrected"),
                    Admission::Accepted { retry: false, .. }
                ));
                assert!(matches!(
                    handle.run_until(&cx, Tick::new(2)).await.expect("run"),
                    RunEnd::Reached(_)
                ));
                handle.close(&cx).await.expect("close");
            })]
        });
        assert_eq!(closed.book.admitted(), 1);
        assert_eq!(
            closed.world.digest(),
            reference(&single, 2, &[(0, ordinary.intervention)]).digest()
        );
    }

    let dual = trail_config();
    let later = command(2, at(3), trail([31.75, 0.25], 2.0, 9.0));
    let cancelled = command(3, at(1), trail([16.0, 16.0], 4.0, 1000.0));
    let expected = reference(
        &dual,
        5,
        &[(0, invalid.intervention), (3, later.intervention)],
    );
    for seed in [1, 41] {
        let (_, closed) = lab(seed, &dual, |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                for command in [invalid, later, cancelled] {
                    assert!(matches!(
                        handle.submit(&cx, command).await.expect("submit"),
                        Admission::Accepted { retry: false, .. }
                    ));
                }
                assert!(matches!(
                    handle.cancel(&cx, cancelled.id).await.expect("cancel"),
                    Cancellation::Cancelled { .. }
                ));
                assert!(matches!(
                    handle.run_until(&cx, Tick::new(5)).await.expect("run"),
                    RunEnd::Reached(_)
                ));
                assert!(matches!(
                    handle.submit(&cx, invalid).await.expect("retry"),
                    Admission::Accepted { retry: true, .. }
                ));
                handle.close(&cx).await.expect("close");
            })]
        });
        assert_eq!(closed.world.digest(), expected.digest());
        assert_eq!(closed.book.outcome_cursor(), 3);
    }
}

#[test]
fn pending_trail_commands_and_cancellations_replay_from_a_checkpoint() {
    let config = trail_config();
    let mut world = found(&config);
    let mut book = CommandBook::new(SESSION, config.config_hash(), 16);
    let early = command(1, at(0), trail([0.0, 0.0], 2.0, 7.5));
    let late = command(2, at(5), trail([15.5, 7.5], 1.0, 12.0));
    let cancelled = command(3, at(3), trail([16.0, 16.0], 3.0, 100.0));
    for command in [early, late, cancelled] {
        world
            .check_intervention(&command.intervention)
            .expect("supported");
        assert!(matches!(
            book.admit(command, world.tick(), world.field().grid(), false),
            Admission::Accepted { retry: false, .. }
        ));
    }
    while world.tick().get() < 2 {
        advance(&mut world, &mut book);
    }
    let bytes = checkpoint(&world, &book).expect("checkpoint");
    let mut restored =
        restore(&bytes, NumericalProfile::reference_f32().expect("profile")).expect("restore");
    assert_eq!(restored.book.status(late.id), Some(&CommandStatus::Pending));
    assert_eq!(
        checkpoint(&restored.world, &restored.book).expect("re-encode"),
        bytes
    );
    assert!(matches!(
        book.cancel(cancelled.id, world.tick()),
        Cancellation::Cancelled { sealed: false, .. }
    ));
    while world.tick().get() < 6 {
        advance(&mut world, &mut book);
    }
    replay_journal(&mut restored.world, &mut restored.book, &book.history()).expect("replay");
    let expected = reference(
        &config,
        6,
        &[(0, early.intervention), (5, late.intervention)],
    );
    assert_eq!(world.digest(), expected.digest());
    assert_eq!(restored.world.digest(), expected.digest());
    assert_eq!(restored.book.outcome_stream(), book.outcome_stream());
    assert_eq!(restored.book.history(), book.history());
}

fn field_removal(carrier: FieldCarrier, fraction: f64) -> Intervention {
    Intervention::RemoveFieldRegion {
        center: [-0.0, 1.5],
        radius: 2.5,
        fraction,
        carrier,
    }
}

#[test]
fn field_removal_records_pin_carrier_fraction_and_signed_zero() {
    for (carrier, tag) in [
        (FieldCarrier::Nutrient, "nutrient"),
        (FieldCarrier::Trail, "trail"),
    ] {
        let removing = command(4, at(7), field_removal(carrier, -0.0));
        let mut expected = b"frankenlife.command.v1\0".to_vec();
        expected.extend_from_slice(&7_u64.to_le_bytes());
        expected.extend_from_slice(&4_u64.to_le_bytes());
        expected.push(1);
        expected.extend_from_slice(&7_u64.to_le_bytes());
        expected.extend_from_slice(&[0, 0]);
        expected.extend_from_slice(b"remove-field-region\0");
        let carrier_at = expected.len();
        expected.extend_from_slice(tag.as_bytes());
        expected.push(0);
        for scalar in [-0.0_f64, 1.5, 2.5, -0.0] {
            expected.extend_from_slice(&scalar.to_le_bytes());
        }
        assert_eq!(removing.canonical_bytes(), expected);
        let decoded = Command::from_canonical_bytes(&expected).expect("decode");
        assert_eq!(decoded.canonical_bytes(), expected);
        assert_eq!(decoded.content_hash(), removing.content_hash());
        assert_ne!(
            removing.content_hash(),
            command(4, at(7), field_removal(carrier, 0.0)).content_hash(),
            "a retry preserves the sign bit even when both fractions are no-ops"
        );
        let mut unknown_carrier = expected.clone();
        unknown_carrier[carrier_at] = b'X';
        let mut extended = expected.clone();
        extended.push(0);
        for damaged in [
            expected[..expected.len() - 1].to_vec(),
            unknown_carrier,
            extended,
        ] {
            assert!(matches!(
                Command::from_canonical_bytes(&damaged),
                Err(CoreError::IncompatibleCheckpoint { .. })
            ));
        }
    }
    assert_ne!(
        command(4, at(7), field_removal(FieldCarrier::Nutrient, 0.5)).content_hash(),
        command(4, at(7), field_removal(FieldCarrier::Trail, 0.5)).content_hash()
    );
}

#[test]
fn session_field_removal_refuses_unsupported_carriers_without_reserving_the_id() {
    let mut raw = ecology(&[]).config().clone();
    raw.population.initial_count = 8;
    raw.population.maximum_count = 64;
    let config = validate(raw).expect("small ecology");
    let valid = command(1, at(0), field_removal(FieldCarrier::Nutrient, 0.5));
    for seed in [1, 41] {
        let (_, closed) = lab(seed, &config, |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                for fraction in [0.0, 1.0] {
                    let invalid = command(1, at(0), field_removal(FieldCarrier::Trail, fraction));
                    assert!(matches!(
                        handle
                            .submit(&cx, invalid)
                            .await
                            .expect("submit unsupported"),
                        Admission::Rejected(Rejection::Invalid(
                            CoreError::MissingCapability { .. }
                        ))
                    ));
                }
                assert_eq!(handle.status(&cx, valid.id).await.expect("status"), None);
                assert!(matches!(
                    handle
                        .submit(&cx, valid)
                        .await
                        .expect("submit nutrient removal"),
                    Admission::Accepted { retry: false, .. }
                ));
                assert!(matches!(
                    handle.run_until(&cx, Tick::new(2)).await.expect("run"),
                    RunEnd::Reached(_)
                ));
                assert!(matches!(
                    handle.submit(&cx, valid).await.expect("retry"),
                    Admission::Accepted { retry: true, .. }
                ));
                handle.close(&cx).await.expect("close");
            })]
        });
        assert_eq!(closed.book.admitted(), 1);
        assert_eq!(closed.book.outcome_cursor(), 1);
        assert_eq!(
            closed.world.digest(),
            reference(&config, 2, &[(0, valid.intervention)]).digest()
        );
    }
}

#[test]
fn field_removal_pending_commands_cancel_and_replay_once_from_checkpoints() {
    for (base, carrier, injection) in [
        (
            ecology(&[]),
            FieldCarrier::Nutrient,
            energy([0.25, 1.5], 2.5, 8.0),
        ),
        (
            trail_config(),
            FieldCarrier::Trail,
            trail([0.25, 1.5], 2.5, 8.0),
        ),
    ] {
        let mut raw = base.config().clone();
        raw.population.initial_count = 8;
        raw.population.maximum_count = 64;
        let config = validate(raw).expect("small ecology");
        let mut world = found(&config);
        let mut book = CommandBook::new(SESSION, config.config_hash(), 16);
        let inject = command(1, at(0), injection);
        let early = command(2, at(0), field_removal(carrier, 0.25));
        let late = command(3, at(5), field_removal(carrier, 1.0));
        let cancelled = command(4, at(3), field_removal(carrier, 0.75));
        for command in [inject, early, late, cancelled] {
            world
                .check_intervention(&command.intervention)
                .expect("supported");
            assert!(matches!(
                book.admit(command, world.tick(), world.field().grid(), false),
                Admission::Accepted { retry: false, .. }
            ));
        }
        while world.tick().get() < 2 {
            advance(&mut world, &mut book);
        }
        let bytes = checkpoint(&world, &book).expect("checkpoint");
        let mut restored =
            restore(&bytes, NumericalProfile::reference_f32().expect("profile")).expect("restore");
        assert_eq!(
            checkpoint(&restored.world, &restored.book).expect("re-encode"),
            bytes
        );
        assert!(matches!(
            book.cancel(cancelled.id, world.tick()),
            Cancellation::Cancelled { .. }
        ));
        while world.tick().get() < 6 {
            advance(&mut world, &mut book);
        }
        replay_journal(&mut restored.world, &mut restored.book, &book.history()).expect("replay");
        let expected = reference(
            &config,
            6,
            &[
                (0, inject.intervention),
                (0, early.intervention),
                (5, late.intervention),
            ],
        );
        assert_eq!(world.digest(), expected.digest());
        assert_eq!(restored.world.digest(), expected.digest());
        assert_eq!(restored.book.history(), book.history());
        for removing in [early, late, cancelled] {
            assert!(matches!(
                restored.book.admit(
                    removing,
                    restored.world.tick(),
                    restored.world.field().grid(),
                    false
                ),
                Admission::Accepted { retry: true, .. }
            ));
        }
        let next = advance(&mut world, &mut book);
        let replayed = advance(&mut restored.world, &mut restored.book);
        assert_eq!(next, replayed);
        assert!(next.interventions.is_empty());
    }
}
