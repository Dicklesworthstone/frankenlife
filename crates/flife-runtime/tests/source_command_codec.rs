//! FL-022: source edits preserve their exact replacement power and
//! composition in command identity, journals and checkpoints. This tests
//! the record grammar; admission separately validates the source index
//! and physical quantities against the world.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers: a failure is a test failure"
)]

use flife_core::CoreError;
use flife_core::ids::{CommandId, SessionId};
use flife_engine::{Intervention, MATERIAL_CHANNELS};
use flife_runtime::{Command, Target};

fn command(intervention: Intervention) -> Command {
    Command {
        session: SessionId::new(7),
        id: CommandId::new(4),
        target: Target::NextAdmissible,
        expected_revision: None,
        intervention,
    }
}

fn direction() -> [f64; MATERIAL_CHANNELS] {
    let mut direction = [0.0; MATERIAL_CHANNELS];
    direction[0] = 0.6;
    direction[7] = -0.0;
    direction[31] = -0.8;
    direction
}

fn prefix() -> Vec<u8> {
    let mut bytes = b"frankenlife.command.v1\0".to_vec();
    bytes.extend_from_slice(&7_u64.to_le_bytes());
    bytes.extend_from_slice(&4_u64.to_le_bytes());
    bytes.extend_from_slice(&[2, 0]); // next admissible, no expected revision
    bytes
}

#[test]
fn source_edit_records_pin_the_tag_index_power_and_every_direction_bit() {
    let edit = command(Intervention::EditSource {
        source: 3,
        power: 123.25,
        direction: direction(),
    });
    let mut expected = prefix();
    let tag_at = expected.len();
    expected.extend_from_slice(b"edit-source\0");
    expected.extend_from_slice(&[3, 0, 0, 0]);
    expected.extend_from_slice(&123.25_f64.to_le_bytes());
    for channel in 0..MATERIAL_CHANNELS {
        let component = match channel {
            0 => 0.6_f64,
            7 => -0.0,
            31 => -0.8,
            _ => 0.0,
        };
        expected.extend_from_slice(&component.to_le_bytes());
    }
    assert_eq!(edit.canonical_bytes(), expected);
    let decoded = Command::from_canonical_bytes(&expected).expect("decodes");
    assert_eq!(decoded.canonical_bytes(), expected);
    assert_eq!(decoded.content_hash(), edit.content_hash());

    let mut extended = expected.clone();
    extended.extend_from_slice(&0.0_f64.to_le_bytes());
    let mut misnamed = expected.clone();
    misnamed[tag_at] = b'E';
    for damaged in [
        expected[..expected.len() - 1].to_vec(),
        expected[..expected.len() - 8].to_vec(),
        extended,
        misnamed,
    ] {
        assert!(matches!(
            Command::from_canonical_bytes(&damaged),
            Err(CoreError::IncompatibleCheckpoint { .. })
        ));
    }

    // The new tag does not reinterpret an old single-cell command.
    let mut legacy = prefix();
    legacy.extend_from_slice(b"inject-energy\0");
    legacy.extend_from_slice(&[1, 0, 0, 0, 2, 0, 0, 0]);
    legacy.extend_from_slice(&7.0_f64.to_le_bytes());
    assert_eq!(
        command(Intervention::InjectEnergy {
            cell: [1, 2],
            amount: 7.0,
        })
        .canonical_bytes(),
        legacy
    );
    assert_eq!(
        Command::from_canonical_bytes(&legacy)
            .expect("a legacy command")
            .canonical_bytes(),
        legacy
    );
}

#[test]
fn source_edit_identity_includes_every_replacement_bit() {
    let original = command(Intervention::EditSource {
        source: 3,
        power: 123.25,
        direction: direction(),
    });
    let mut positive_zero = direction();
    positive_zero[7] = 0.0;
    for (source, power, direction) in [
        (2, 123.25, direction()),
        (3, f64::from_bits(123.25_f64.to_bits() + 1), direction()),
        (3, 123.25, positive_zero),
    ] {
        assert_ne!(
            command(Intervention::EditSource {
                source,
                power,
                direction,
            })
            .content_hash(),
            original.content_hash()
        );
    }
    // Turning a source off is a full edit, and even signed-zero power
    // survives exactly rather than being normalized by the codec.
    for power in [0.0_f64, -0.0] {
        let off = command(Intervention::EditSource {
            source: 0,
            power,
            direction: direction(),
        });
        let restored = Command::from_canonical_bytes(&off.canonical_bytes()).expect("decodes");
        let Intervention::EditSource {
            source,
            power: restored_power,
            direction: restored_direction,
        } = restored.intervention
        else {
            panic!("the source edit variant");
        };
        assert_eq!(source, 0);
        assert_eq!(restored_power.to_bits(), power.to_bits());
        assert_eq!(
            restored_direction.map(f64::to_bits),
            direction().map(f64::to_bits)
        );
    }
}

#[test]
fn source_shift_records_preserve_signed_displacement_bits_and_reject_bad_lengths() {
    let shift = command(Intervention::ShiftSource {
        source: 3,
        displacement: [123.25, -0.0],
    });
    let mut expected = prefix();
    expected.extend_from_slice(b"shift-source\0");
    expected.extend_from_slice(&3_u32.to_le_bytes());
    expected.extend_from_slice(&123.25_f64.to_le_bytes());
    expected.extend_from_slice(&(-0.0_f64).to_le_bytes());
    assert_eq!(shift.canonical_bytes(), expected);
    assert_eq!(
        Command::from_canonical_bytes(&expected)
            .expect("source translation")
            .canonical_bytes(),
        expected
    );
    for intervention in [
        Intervention::ShiftSource {
            source: 2,
            displacement: [123.25, -0.0],
        },
        Intervention::ShiftSource {
            source: 3,
            displacement: [123.25, 0.0],
        },
        Intervention::ShiftSource {
            source: 3,
            displacement: [f64::from_bits(123.25_f64.to_bits() + 1), -0.0],
        },
    ] {
        assert_ne!(command(intervention).content_hash(), shift.content_hash());
    }
    let mut extended = expected.clone();
    extended.push(0);
    for damaged in [expected[..expected.len() - 1].to_vec(), extended] {
        assert!(matches!(
            Command::from_canonical_bytes(&damaged),
            Err(CoreError::IncompatibleCheckpoint { .. })
        ));
    }
}
