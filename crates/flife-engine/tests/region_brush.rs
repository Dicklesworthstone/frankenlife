//! FL-022 area energy, material and trail interventions: canonical toroidal regions,
//! committed-tick atomicity, worker neutrality and complete checkpoint replay.

#![allow(clippy::expect_used, clippy::panic, reason = "test failures")]

use std::num::NonZeroUsize;

use flife_core::checkpoint::{CheckpointReader, CheckpointWriter};
use flife_core::{CoreError, Flow, RunConfig, ValidatedConfig, validate};
use flife_engine::{
    Advance, Arrangement, FieldCarrier, Intervention, MATERIAL_CHANNELS, NumericalProfile, Stepped,
    TRAIL_CHANNELS, TickReport, WORLD_CHECKPOINT_CHUNKS, World,
};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");

fn ecology() -> ValidatedConfig {
    let mut config = RunConfig::from_toml(PRESET).expect("preset");
    config.world.width = 32.0;
    config.world.height = 32.0;
    config.world.grid_width = 32;
    config.world.grid_height = 32;
    config.population.initial_count = 256;
    config.population.maximum_count = 1024;
    config.sources.count = 4;
    config.sources.power_per_source = 120.0;
    config.sources.sigma_world_units = 3.0;
    validate(config).expect("small ecology")
}

fn trail_ecology() -> ValidatedConfig {
    let mut config = ecology().config().clone();
    config.model = "field-ecology-v2".into();
    config.v2 = Some(flife_core::V2Config {
        profile: "minimal".into(),
        enabled_features: vec!["dual-carrier-trails".into()],
        ..Default::default()
    });
    validate(config).expect("dual-carrier ecology")
}

fn profile() -> NumericalProfile {
    NumericalProfile::reference_f32().expect("profile")
}

fn found(config: &ValidatedConfig, workers: usize) -> World {
    let mut world = World::found(config, Arrangement::FreeList, profile()).expect("world");
    world
        .set_cpu_workers(NonZeroUsize::new(workers).expect("workers"))
        .expect("set workers");
    world
}

fn published(stepped: Stepped) -> TickReport {
    match stepped {
        Stepped::Published(report) => *report,
        Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    }
}

fn brush(direction: Option<[f64; MATERIAL_CHANNELS]>) -> Intervention {
    match direction {
        Some(direction) => Intervention::InjectMaterialRegion {
            center: [0.0, 31.75],
            radius: 3.5,
            amount: 37.5,
            direction,
        },
        None => Intervention::InjectEnergyRegion {
            center: [0.0, 31.75],
            radius: 3.5,
            amount: 37.5,
        },
    }
}

fn trail(direction: [f64; TRAIL_CHANNELS]) -> Intervention {
    Intervention::InjectTrailRegion {
        center: [0.0, 31.75],
        radius: 3.5,
        amount: 37.5,
        direction,
    }
}

#[test]
fn neutral_region_material_is_the_energy_brush_at_every_worker_count() {
    let config = ecology();
    let mut energy = found(&config, 1);
    let mut material = found(&config, 4);
    for tick in 0..32 {
        let commands_a = if matches!(tick, 0 | 7 | 19) {
            vec![brush(None)]
        } else {
            vec![]
        };
        let commands_b = if commands_a.is_empty() {
            vec![]
        } else {
            vec![brush(Some([0.0; MATERIAL_CHANNELS]))]
        };
        let a = published(energy.step_with(&commands_a).expect("energy tick"));
        let b = published(material.step_with(&commands_b).expect("material tick"));
        assert_eq!(energy.digest(), material.digest(), "tick {tick}");
        assert_eq!(a.closure, b.closure);
        if !commands_a.is_empty() {
            let injected = a.interventions[0].applied;
            assert!(injected > 37.49 && injected <= 37.5);
            assert_eq!(injected, a.closure.flow(Flow::CommandInjection));
            assert_eq!(b.interventions[0].applied, injected);
        }
    }
}

#[test]
fn region_brush_candidates_cancel_cleanly_and_resume_with_the_same_world() {
    let mut direction = [0.0; MATERIAL_CHANNELS];
    direction[0] = 0.6;
    direction[3] = -0.8;
    cancellation_and_replay(&ecology(), [brush(Some(direction)), brush(None)]);
}

#[test]
fn trail_brush_candidates_cancel_cleanly_and_replay_across_workers_and_checkpoints() {
    let mut direction = [0.0; TRAIL_CHANNELS];
    direction[0] = 0.6;
    direction[7] = -0.8;
    cancellation_and_replay(
        &trail_ecology(),
        [trail(direction), trail([0.0; TRAIL_CHANNELS])],
    );
}

#[test]
fn field_removal_candidates_cancel_and_replay_with_both_carriers() {
    for (base, carrier, injection) in [
        (ecology(), FieldCarrier::Nutrient, brush(None)),
        (
            trail_ecology(),
            FieldCarrier::Trail,
            trail([0.0; TRAIL_CHANNELS]),
        ),
    ] {
        let mut raw = base.config().clone();
        raw.population.initial_count = 8;
        raw.population.maximum_count = 64;
        let config = validate(raw).expect("small removal ecology");
        cancellation_and_replay(
            &config,
            [
                injection,
                Intervention::RemoveFieldRegion {
                    center: [0.0, 31.75],
                    radius: 3.5,
                    fraction: 0.5,
                    carrier,
                },
            ],
        );
    }
}

fn cancellation_and_replay(config: &ValidatedConfig, commands: [Intervention; 2]) {
    let mut direct = found(config, 1);
    let mut cancelled = found(config, 4);
    for _ in 0..8 {
        published(direct.step().expect("step"));
        published(cancelled.step().expect("step"));
    }
    let before = cancelled.digest();
    match cancelled.advance_with(&commands).expect("candidate") {
        Advance::Ready(candidate) => drop(candidate),
        Advance::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    }
    assert_eq!(
        cancelled.digest(),
        before,
        "dropping a candidate changes no scientific state"
    );
    let expected = published(direct.step_with(&commands).expect("direct tick"));
    let actual = published(cancelled.step_with(&commands).expect("retried tick"));
    assert_eq!(actual, expected);
    assert_eq!(cancelled.digest(), direct.digest());
    for (flow, removal) in [
        (Flow::CommandInjection, false),
        (Flow::CommandRemoval, true),
    ] {
        assert_eq!(
            actual.closure.flow(flow),
            actual
                .interventions
                .iter()
                .filter(|record| {
                    matches!(record.intervention, Intervention::RemoveFieldRegion { .. }) == removal
                })
                .map(|record| record.applied)
                .sum::<f64>()
        );
    }
    for record in &actual.interventions {
        assert!(record.applied > 0.0);
        if !matches!(record.intervention, Intervention::RemoveFieldRegion { .. }) {
            assert!(record.applied <= record.intervention.declared_energy());
        }
    }

    let mut writer = CheckpointWriter::new(&config.config().model);
    cancelled.write_checkpoint(&mut writer).expect("checkpoint");
    let bytes = writer.finish().expect("seal");
    let reader = CheckpointReader::parse(&bytes, &WORLD_CHECKPOINT_CHUNKS).expect("parse");
    let mut resumed = World::read_checkpoint(&reader, profile()).expect("resume");
    assert_eq!(resumed.digest(), direct.digest());
    for tick in 0..24 {
        let commands: &[Intervention] = if tick == 5 { &commands } else { &[] };
        let expected = published(direct.step_with(commands).expect("direct step"));
        let actual = published(resumed.step_with(commands).expect("resumed step"));
        assert_eq!(actual, expected, "continued tick {tick}");
        assert_eq!(resumed.digest(), direct.digest(), "continued tick {tick}");
    }
}

#[test]
fn trail_capability_and_payload_refusals_leave_the_world_running() {
    let command = trail([0.0; TRAIL_CHANNELS]);
    let mut single = found(&ecology(), 1);
    let before = single.digest();
    assert!(matches!(
        single.advance_with(&[command]),
        Err(CoreError::MissingCapability { .. })
    ));
    assert_eq!(single.digest(), before);
    published(
        single
            .step()
            .expect("capability refusal does not stop the run"),
    );

    let mut dual = found(&trail_ecology(), 1);
    let before = dual.digest();
    let mut invalid = vec![
        trail([1.0; TRAIL_CHANNELS]),
        trail([f64::NAN; TRAIL_CHANNELS]),
        trail([f64::INFINITY; TRAIL_CHANNELS]),
    ];
    for (center, radius, amount) in [
        ([32.0, 0.0], 1.0, 1.0),
        ([f64::NAN, 0.0], 1.0, 1.0),
        ([0.0, 0.0], 0.0, 1.0),
        ([0.0, 0.0], 16.1, 1.0),
        ([0.0, 0.0], f64::INFINITY, 1.0),
        ([0.0, 0.0], 1.0, 0.0),
        ([0.0, 0.0], 1.0, f64::INFINITY),
    ] {
        invalid.push(Intervention::InjectTrailRegion {
            center,
            radius,
            amount,
            direction: [0.0; TRAIL_CHANNELS],
        });
    }
    for intervention in invalid {
        assert!(matches!(
            dual.advance_with(&[intervention]),
            Err(CoreError::NumericalInvalid { .. })
        ));
        assert_eq!(dual.digest(), before);
    }
    let report = published(
        dual.step_with(&[command])
            .expect("valid trail after refusal"),
    );
    assert!(report.interventions[0].applied > 0.0);
    assert_eq!(
        report.closure.flow(Flow::CommandInjection),
        report.interventions[0].applied
    );
}

#[test]
fn field_removal_refusals_and_zero_fraction_leave_the_world_running() {
    let mut raw = ecology().config().clone();
    raw.population.initial_count = 8;
    raw.population.maximum_count = 64;
    let config = validate(raw).expect("small removal ecology");
    let mut world = found(&config, 1);
    let before = world.digest();
    for fraction in [0.0, 1.0] {
        assert!(matches!(
            world.advance_with(&[Intervention::RemoveFieldRegion {
                center: [0.0, 0.0],
                radius: 1.0,
                fraction,
                carrier: FieldCarrier::Trail,
            }]),
            Err(CoreError::MissingCapability { .. })
        ));
        assert_eq!(world.digest(), before);
    }
    for fraction in [-f64::EPSILON, 1.0_f64.next_up(), f64::NAN, f64::INFINITY] {
        assert!(matches!(
            world.advance_with(&[Intervention::RemoveFieldRegion {
                center: [0.0, 0.0],
                radius: 1.0,
                fraction,
                carrier: FieldCarrier::Nutrient,
            }]),
            Err(CoreError::NumericalInvalid { .. })
        ));
        assert_eq!(world.digest(), before);
    }
    let mut control = found(&config, 1);
    let expected = published(control.step().expect("control"));
    let actual = published(
        world
            .step_with(&[Intervention::RemoveFieldRegion {
                center: [0.0, 0.0],
                radius: 1.0,
                fraction: -0.0,
                carrier: FieldCarrier::Nutrient,
            }])
            .expect("zero removal"),
    );
    assert_eq!(world.digest(), control.digest());
    assert_eq!(actual.closure, expected.closure);
    assert_eq!(actual.interventions[0].applied, 0.0);
    let report = published(
        world
            .step_with(&[
                Intervention::InjectEnergyRegion {
                    center: [0.0, 0.0],
                    radius: 1.0,
                    amount: 8.0,
                },
                Intervention::RemoveFieldRegion {
                    center: [0.0, 0.0],
                    radius: 1.0,
                    fraction: 1.0,
                    carrier: FieldCarrier::Nutrient,
                },
            ])
            .expect("full nutrient removal after refusals"),
    );
    assert!(report.interventions[1].applied > 0.0);
    assert_eq!(
        report.closure.flow(Flow::CommandRemoval),
        report.interventions[1].applied
    );
}

#[test]
fn invalid_region_geometry_or_composition_is_refused_before_preparation() {
    let config = ecology();
    let mut world = found(&config, 1);
    let before = world.digest();
    let mut commands = Vec::new();
    for (center, radius, amount) in [
        ([32.0, 0.0], 1.0, 1.0),
        ([f64::NAN, 0.0], 1.0, 1.0),
        ([0.0, 0.0], 0.0, 1.0),
        ([0.0, 0.0], 16.1, 1.0),
        ([0.0, 0.0], f64::INFINITY, 1.0),
        ([0.0, 0.0], 1.0, 0.0),
        ([0.0, 0.0], 1.0, f64::INFINITY),
    ] {
        commands.push(Intervention::InjectEnergyRegion {
            center,
            radius,
            amount,
        });
        commands.push(Intervention::InjectMaterialRegion {
            center,
            radius,
            amount,
            direction: [0.0; MATERIAL_CHANNELS],
        });
    }
    commands.push(brush(Some([1.0; MATERIAL_CHANNELS])));
    commands.push(brush(Some([f64::NAN; MATERIAL_CHANNELS])));
    for command in commands {
        assert!(matches!(
            world.advance_with(&[command]),
            Err(CoreError::NumericalInvalid { .. })
        ));
        assert_eq!(world.digest(), before);
    }
    published(
        world
            .step_with(&[brush(None)])
            .expect("refusal does not stop the run"),
    );
}
