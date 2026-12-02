//! Parameter controls begin from evolved state, retain its complete
//! checkpoint closure, and change only subsequent ecological dynamics.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test assertions"
)]

use flife_core::checkpoint::{CheckpointReader, CheckpointWriter, ChunkFamily};
use flife_core::{
    CoreError, FeatureOverride, Flow, RunConfig, ValidatedConfig, apply_feature_overrides, validate,
};
use flife_engine::{
    Arrangement, NumericalProfile, Stepped, TickReport, WORLD_CHECKPOINT_CHUNKS, World,
};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");

fn config(v2: bool, recurrent: bool, dtype: &str) -> ValidatedConfig {
    let mut config = RunConfig::from_toml(PRESET).expect("preset");
    config.world.width = 32.0;
    config.world.height = 32.0;
    config.world.grid_width = 32;
    config.world.grid_height = 32;
    config.world.tick_denominator = 32;
    config.population.initial_count = 48;
    config.population.maximum_count = 256;
    config.population.initial_energy = 6.0;
    config.sources.count = 4;
    config.sources.power_per_source = 120.0;
    config.sources.sigma_world_units = 3.0;
    config.sources.path_direction_interval_seconds = 2.0;
    config.chemistry.uptake_capacity_per_second = 8.0;
    // Maintenance assigns the rounding remainder after basal and sensor
    // payments to the controller flow. A dyadic basal term and zero sensor
    // bill isolate the controller-cost control without that unrelated
    // attribution residue, so its zero-flow oracle is exact.
    config.costs.basal_energy_per_second = 0.5;
    config.costs.sensor_energy_per_second_at_unit_scale = 0.0;
    config.reproduction.minimum_parent_energy_before_attempt = 2.2;
    config.reproduction.maximum_attempt_rate_per_second = 4.0;
    config.reproduction.cooldown_seconds = 0.25;
    config.controller.hidden_widths = vec![8];
    config.controller.evaluation_interval_ticks = 2;
    config.controller.canonical_weight_dtype = dtype.into();
    config.architecture_mutation.enabled = false;
    if recurrent {
        config.controller.family = "independent-recurrent-mlp-v1".into();
        config.controller.recurrent_state_width = Some(2);
        config.architecture_mutation.catalog = "recurrent-104-36-catalog-v1".into();
    }
    if v2 {
        config.model = "field-ecology-v2".into();
        apply_feature_overrides(
            &mut config,
            &[
                FeatureOverride::V1Compat,
                FeatureOverride::Enable("excitable-relay".into()),
            ],
        )
        .expect("v2 emission feature");
    }
    validate(config).expect("small ecology")
}

fn found(config: &ValidatedConfig) -> World {
    World::found(
        config,
        Arrangement::FreeList,
        NumericalProfile::reference_f32().expect("profile"),
    )
    .expect("world")
}

fn step(world: &mut World) -> TickReport {
    match world.step().expect("step") {
        Stepped::Published(report) => *report,
        Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    }
}

fn checkpoint(world: &World) -> Vec<u8> {
    let mut writer = CheckpointWriter::new(&world.config().config().model);
    world.write_checkpoint(&mut writer).expect("checkpoint");
    writer.finish().expect("seal")
}

fn restore(bytes: &[u8]) -> World {
    let reader = CheckpointReader::parse(bytes, &WORLD_CHECKPOINT_CHUNKS).expect("reader");
    World::read_checkpoint(&reader, NumericalProfile::reference_f32().expect("profile"))
        .expect("restore")
}

#[test]
fn evolved_branches_keep_genomes_held_state_and_ledger_then_apply_the_new_rates() {
    for (v2, recurrent, dtype) in [
        (false, false, "f32"),
        (false, true, "f16"),
        (true, true, "f32"),
    ] {
        let config = config(v2, recurrent, dtype);
        let mut world = found(&config);
        for _ in 0..24 {
            step(&mut world);
        }
        assert!(
            world
                .population()
                .iter()
                .any(|organism| organism.parent.is_some()),
            "the fork contains descendants"
        );
        if recurrent {
            assert!(
                world.population().iter().any(|organism| {
                    organism
                        .held
                        .recurrent_state()
                        .iter()
                        .any(|value| *value != 0.0)
                }),
                "the fork carries evolved recurrent state"
            );
        }
        let parent = checkpoint(&world);
        let digest = world.digest();
        let epoch = world.epoch();
        let events = world.events();
        let mut target = config.config().clone();
        target.emission.maximum_fractional_rate_per_second = 0.0;
        target.costs.neural_energy_per_parameter_evaluation = 0.0;
        let target = validate(target).expect("branch controls");
        assert_eq!(
            world.reconfigure_branch(&target).expect("reconfigure"),
            [
                "costs.neural_energy_per_parameter_evaluation",
                "emission.maximum_fractional_rate_per_second",
            ]
        );
        assert_eq!(world.digest(), digest);
        assert_eq!(world.epoch(), epoch);
        assert_eq!(world.events(), events);
        assert_eq!(world.config().config_hash(), target.config_hash());

        let child = checkpoint(&world);
        let parent_reader =
            CheckpointReader::parse(&parent, &WORLD_CHECKPOINT_CHUNKS).expect("parent reader");
        let child_reader =
            CheckpointReader::parse(&child, &WORLD_CHECKPOINT_CHUNKS).expect("child reader");
        for family in WORLD_CHECKPOINT_CHUNKS {
            let same = parent_reader.chunk(family).expect("parent chunk").bytes
                == child_reader.chunk(family).expect("child chunk").bytes;
            assert_eq!(
                same,
                family != ChunkFamily::Configuration,
                "{family:?}, {v2}/{recurrent}/{dtype}"
            );
        }
        let mut resumed = restore(&child);
        assert_eq!(checkpoint(&resumed), child, "canonical branch checkpoint");
        let mut control = restore(&parent);
        let mut paid_control = 0.0;
        for _ in 0..12 {
            paid_control += step(&mut control).closure.flow(Flow::ControllerCost);
            let report = step(&mut world);
            assert_eq!(report.closure.flow(Flow::ControllerCost), 0.0);
            assert_eq!(report.emitted, 0);
            step(&mut resumed);
            assert_eq!(world.digest(), resumed.digest(), "branch resumes exactly");
        }
        assert!(
            paid_control > 0.0,
            "the original rates are active in the control"
        );
        assert_ne!(
            world.digest(),
            control.digest(),
            "the changed rates affect future state"
        );
    }
}

#[test]
fn refused_and_identical_reconfigurations_leave_the_complete_world_unchanged() {
    let config = config(false, true, "f32");
    let mut world = found(&config);
    for _ in 0..5 {
        step(&mut world);
    }
    let original = checkpoint(&world);
    assert!(
        world
            .reconfigure_branch(&config)
            .expect("identical config")
            .is_empty()
    );
    assert_eq!(checkpoint(&world), original);
    let mut incompatible = config.config().clone();
    incompatible.controller.evaluation_interval_ticks = 3;
    incompatible.emission.maximum_fractional_rate_per_second = 0.0;
    let incompatible = validate(incompatible).expect("valid founding config");
    assert!(matches!(
        world.reconfigure_branch(&incompatible),
        Err(CoreError::StateConflict { .. })
    ));
    assert_eq!(checkpoint(&world), original);
    let mut unchanged = restore(&original);
    for _ in 0..4 {
        step(&mut world);
        step(&mut unchanged);
        assert_eq!(
            world.digest(),
            unchanged.digest(),
            "refusal leaves the old derived rules active"
        );
    }
}
