//! Parameter controls begin from evolved state, retain its complete
//! checkpoint closure, and change only subsequent ecological dynamics.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test assertions"
)]

use std::collections::BTreeMap;

use flife_core::checkpoint::{CheckpointReader, CheckpointWriter, ChunkFamily};
use flife_core::model::{
    FIELD_ECOLOGY_V1, FIELD_ECOLOGY_V1_CHEMISTRY_ONLY, FIELD_ECOLOGY_V1_FRESH_OFFSPRING,
    FIELD_ECOLOGY_V1_FROZEN_DECISIONS, FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS,
    FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE, FIELD_ECOLOGY_V1_UNGATED_MOTION, FIELD_ECOLOGY_V2,
    FIELD_ECOLOGY_V2_CHEMISTRY_ONLY, FIELD_ECOLOGY_V2_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V2_FROZEN_DECISIONS, FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS,
};
use flife_core::rng::SemanticRng;
use flife_core::{
    CoreError, FeatureOverride, Flow, RunConfig, ValidatedConfig, apply_feature_overrides, validate,
};
use flife_engine::{
    Advance, Arrangement, NumericalProfile, Stepped, TickReport, WORLD_CHECKPOINT_CHUNKS, World,
};
use flife_genome::{GenomeQuota, TopologyCatalog, TraitLimits, founder, initial_scale};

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
    incompatible.model = FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS.into();
    incompatible.controller.evaluation_interval_ticks = 3;
    incompatible.emission.maximum_fractional_rate_per_second = 0.0;
    let incompatible = validate(incompatible).expect("valid founding config");
    assert!(matches!(
        world.reconfigure_branch(&incompatible),
        Err(CoreError::StateConflict { .. })
    ));
    assert_eq!(checkpoint(&world), original);
    let mut incompatible = config.config().clone();
    incompatible.model = FIELD_ECOLOGY_V1_UNGATED_MOTION.into();
    incompatible.costs.neural_energy_per_parameter_evaluation = 0.0;
    let incompatible = validate(incompatible).expect("valid incompatible model and rate");
    assert!(matches!(
        world.reconfigure_branch(&incompatible),
        Err(CoreError::StateConflict { .. })
    ));
    assert_eq!(
        checkpoint(&world),
        original,
        "refused rules publish nothing"
    );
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

fn control_config(v2: bool, reproduction: bool) -> ValidatedConfig {
    let mut cfg = config(v2, true, "f16").config().clone();
    cfg.population.initial_count = if reproduction { 4 } else { 8 };
    cfg.population.maximum_count = 64;
    cfg.population.initial_energy = 100.0;
    cfg.population.capacity_policy = "refuse-excess-births-v1".into();
    cfg.controller.evaluation_interval_ticks = 4;
    cfg.emission.maximum_fractional_rate_per_second = 0.0;
    cfg.reproduction.maximum_attempt_rate_per_second = if reproduction { 1_000_000.0 } else { 0.0 };
    cfg.reproduction.cooldown_seconds = 0.125;
    cfg.execution.cpu_workers = 1;
    if v2 {
        apply_feature_overrides(&mut cfg, &[FeatureOverride::Enable("so2-motor".into())])
            .expect("wider active V2 action layout");
    }
    validate(cfg).expect("bounded recurrent scientific-control world")
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Model identity changes the rules, never the inherited scientific state.
fn switch_control(world: &mut World, model: &str) {
    let parent = checkpoint(world);
    let digest = world.digest();
    let epoch = world.epoch();
    let events = world.events();
    let mut cfg = world.config().config().clone();
    cfg.model = model.into();
    let cfg = validate(cfg).expect("compatible model configuration");
    assert_eq!(
        world.reconfigure_branch(&cfg).expect("control branch"),
        ["model"]
    );
    assert_eq!(world.digest(), digest);
    assert_eq!(world.epoch(), epoch);
    assert_eq!(world.events(), events);
    assert_eq!(world.config().config_hash(), cfg.config_hash());
    let child = checkpoint(world);
    let parent_reader = CheckpointReader::parse(&parent, &WORLD_CHECKPOINT_CHUNKS).expect("parent");
    let child_reader = CheckpointReader::parse(&child, &WORLD_CHECKPOINT_CHUNKS).expect("child");
    for family in WORLD_CHECKPOINT_CHUNKS {
        assert_eq!(
            parent_reader.chunk(family).expect("parent chunk").bytes
                == child_reader.chunk(family).expect("child chunk").bytes,
            family != ChunkFamily::Configuration,
            "{model}: {family:?}",
        );
    }
}

#[test]
fn evolved_action_controls_share_the_exact_fork_and_keep_own_recurrent_computation() {
    for (v2, chemistry, frozen, shuffled) in [
        (
            false,
            FIELD_ECOLOGY_V1_CHEMISTRY_ONLY,
            FIELD_ECOLOGY_V1_FROZEN_DECISIONS,
            FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS,
        ),
        (
            true,
            FIELD_ECOLOGY_V2_CHEMISTRY_ONLY,
            FIELD_ECOLOGY_V2_FROZEN_DECISIONS,
            FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS,
        ),
    ] {
        let cfg = control_config(v2, false);
        let mut original = found(&cfg);
        original
            .trace_ancestry()
            .expect("ancestry is part of the inherited closure");
        step(&mut original);
        let first: BTreeMap<_, _> = original
            .population()
            .iter()
            .map(|o| (o.id, o.held))
            .collect();
        let due = loop {
            step(&mut original);
            let next = original.tick().get() + 1;
            let due: Vec<_> = original
                .population()
                .iter()
                .filter(|o| u64::from(o.phase) == next % 4)
                .map(|o| o.id)
                .collect();
            if original.tick().get() >= 8 && due.len() >= 2 {
                break due;
            }
            assert!(
                original.tick().get() < 12,
                "eight founders have a non-singleton phase"
            );
        };
        let held: BTreeMap<_, _> = original
            .population()
            .iter()
            .map(|o| (o.id, o.held))
            .collect();
        assert!(
            held.iter()
                .any(|(id, now)| bits(now.outputs().expect("held"))
                    != bits(first[id].outputs().expect("first"))),
            "freeze entry must differ from lifetime-first actions"
        );
        assert!(
            held.values()
                .any(|held| held.recurrent_state().iter().any(|value| *value != 0.0))
        );
        let fork = checkpoint(&original);
        let mut normal = restore(&fork);
        let normal_report = step(&mut normal);
        assert_eq!(normal_report.evaluated, due.len());
        let normal_actions: Vec<_> = due
            .iter()
            .map(|id| {
                bits(
                    normal
                        .population()
                        .get(*id)
                        .expect("normal organism")
                        .held
                        .outputs()
                        .expect("normal output"),
                )
            })
            .collect();
        let mut expected_cohort = normal_actions.clone();
        expected_cohort.sort();
        for model in [chemistry, frozen, shuffled] {
            let mut branch = restore(&fork);
            switch_control(&mut branch, model);
            branch.watch(Some(due[0]));
            let child = checkpoint(&branch);
            let mut resumed = restore(&child);
            assert_eq!(
                checkpoint(&resumed),
                child,
                "model branch is a canonical checkpoint"
            );
            let Advance::Ready(candidate) = branch.advance().expect("prepare controlled tick")
            else {
                panic!("unexpected capacity pause");
            };
            let prepared = candidate.report().clone();
            candidate.cancel();
            assert_eq!(checkpoint(&branch), child, "cancel preserves the full fork");
            let report = step(&mut branch);
            assert_eq!(report, prepared);
            assert_eq!(report, step(&mut resumed));
            assert_eq!(branch.digest(), resumed.digest());
            assert_eq!(report.evaluated, normal_report.evaluated);
            assert_eq!(
                report.closure.flow(Flow::ControllerCost).to_bits(),
                normal_report.closure.flow(Flow::ControllerCost).to_bits()
            );
            let mut actual_cohort = Vec::new();
            for organism in branch.population().iter() {
                let own = normal
                    .population()
                    .get(organism.id)
                    .expect("same live identities");
                assert_eq!(
                    bits(organism.held.recurrent_state()),
                    bits(own.held.recurrent_state()),
                    "{model}: the organism's own recurrent computation"
                );
                assert_eq!(organism.held.evaluated_at(), own.held.evaluated_at());
                if due.contains(&organism.id) {
                    let raw = bits(organism.held.outputs().expect("selected actions"));
                    if model == frozen {
                        assert_eq!(
                            raw,
                            bits(held[&organism.id].outputs().expect("fork actions"))
                        );
                    } else if model == chemistry {
                        assert_eq!(raw, bits(own.held.outputs().expect("own computed actions")));
                    }
                    actual_cohort.push(raw);
                } else {
                    assert_eq!(
                        organism.held, held[&organism.id],
                        "off-phase outputs and state stay held"
                    );
                }
                if model == chemistry {
                    let decoded = branch
                        .organism_snapshot(organism.id)
                        .expect("inspect chemistry control")
                        .expect("live organism")
                        .decoded
                        .expect("decoded actions");
                    assert_eq!(decoded.child_fraction, 0.5);
                    assert_eq!(decoded.emission_gate, 0.5);
                }
            }
            if model == shuffled {
                assert_ne!(
                    actual_cohort, normal_actions,
                    "the control must change action ownership"
                );
                actual_cohort.sort();
                assert_eq!(
                    actual_cohort, expected_cohort,
                    "exact due-cohort action multiset"
                );
            }
            let digest = branch.digest();
            let inspected = branch
                .organism_snapshot(due[0])
                .expect("own trace remains inspectable")
                .expect("watched organism");
            assert_eq!(
                inspected.activations.as_ref().map(|trace| trace.tick),
                inspected.organism.held.evaluated_at()
            );
            assert_eq!(branch.digest(), digest, "inspection is read-only");
            for _ in 0..4 {
                assert_eq!(step(&mut branch), step(&mut resumed));
                assert_eq!(
                    branch.digest(),
                    resumed.digest(),
                    "new model and state resume together"
                );
            }
        }
    }
}

#[test]
fn entering_and_leaving_controls_preserves_raw_actions_and_read_only_watch_history() {
    for (v2, baseline, chemistry, frozen, shuffled) in [
        (
            false,
            FIELD_ECOLOGY_V1,
            FIELD_ECOLOGY_V1_CHEMISTRY_ONLY,
            FIELD_ECOLOGY_V1_FROZEN_DECISIONS,
            FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS,
        ),
        (
            true,
            FIELD_ECOLOGY_V2,
            FIELD_ECOLOGY_V2_CHEMISTRY_ONLY,
            FIELD_ECOLOGY_V2_FROZEN_DECISIONS,
            FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS,
        ),
    ] {
        let mut world = found(&control_config(v2, false));
        let id = world.population().ids().next().expect("founder");
        world.watch(Some(id));
        for _ in 0..9 {
            step(&mut world);
        }
        switch_control(&mut world, chemistry);
        for _ in 0..4 {
            step(&mut world);
        }
        let chemical = world
            .organism_snapshot(id)
            .expect("chemical trace")
            .expect("founder");
        assert_eq!(
            chemical.decoded.expect("zero decisions").child_fraction,
            0.5
        );
        let raw = chemical.organism.held;
        assert!(
            raw.outputs()
                .expect("own raw output")
                .iter()
                .any(|value| *value != 0.0)
        );
        switch_control(&mut world, frozen);
        let entered = world
            .organism_snapshot(id)
            .expect("frozen entry")
            .expect("founder");
        assert_eq!(
            entered.organism.held, raw,
            "freeze the held raw actions, not chemistry-only's decoded zero"
        );
        assert_ne!(
            entered.decoded.expect("selected actions").child_fraction,
            0.5
        );
        assert_eq!(entered.sensed, chemical.sensed);
        assert_eq!(entered.transactions, chemical.transactions);
        for _ in 0..4 {
            step(&mut world);
        }
        let frozen_held = world.population().get(id).expect("founder").held;
        assert_eq!(
            bits(frozen_held.outputs().expect("frozen")),
            bits(raw.outputs().expect("fork raw"))
        );
        assert_ne!(
            bits(frozen_held.recurrent_state()),
            bits(raw.recurrent_state()),
            "state continues evolving"
        );

        for previous in [frozen, shuffled] {
            if previous == shuffled {
                switch_control(&mut world, shuffled);
                for _ in 0..4 {
                    step(&mut world);
                }
            }
            let before = world
                .organism_snapshot(id)
                .expect("control trace")
                .expect("founder");
            assert!(before.activations.is_some(), "watch saw a due evaluation");
            switch_control(&mut world, baseline);
            let digest = world.digest();
            let after = world
                .organism_snapshot(id)
                .expect("stale control trace cannot fault baseline inspection")
                .expect("founder");
            assert_eq!(world.watched(), Some(id));
            assert_eq!(after.organism, before.organism);
            assert_eq!(after.sensed, before.sensed);
            assert_eq!(after.transactions, before.transactions);
            assert!(
                after.activations.is_none(),
                "drop only the no-longer-verifiable evaluation cache"
            );
            assert_eq!(world.digest(), digest);
            let mut observed_new_trace = false;
            for _ in 0..4 {
                step(&mut world);
                let digest = world.digest();
                let current = world
                    .organism_snapshot(id)
                    .expect("baseline trace")
                    .expect("founder");
                observed_new_trace |= current.activations.is_some();
                assert_eq!(world.digest(), digest);
            }
            assert!(
                observed_new_trace,
                "normal due evaluation repopulates the inspector trace"
            );
        }
    }
}

#[test]
fn evolved_inheritance_controls_apply_to_new_births_and_preserve_newborn_cadence() {
    for (v2, model) in [
        (false, FIELD_ECOLOGY_V1_FRESH_OFFSPRING),
        (false, FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE),
        (true, FIELD_ECOLOGY_V2_FIXED_CONTROLLER),
    ] {
        let cfg = control_config(v2, true);
        let mut world = found(&cfg);
        // Founders start with a cooldown deadline, too. Publish their
        // first eligible birth, then let those descendants evaluate once.
        for _ in 0..cfg.report().cooldown_ticks.get() + 2 {
            step(&mut world);
        }
        assert!(
            world.population().iter().any(|o| o.parent.is_some()),
            "inherit evolved descendants"
        );
        let fork = checkpoint(&world);
        let fork_tick = world.tick();
        let mut normal = restore(&fork);
        switch_control(&mut world, model);
        let mut resumed = restore(&checkpoint(&world));
        let mut checked_births = 0;
        let mut forced_newborns = 0;
        let mut oracle_quota = GenomeQuota::from_config(world.config()).expect("oracle quota");
        let catalog = TopologyCatalog::from_config(world.config()).expect("catalog");
        let limits = TraitLimits::from_config(world.config()).expect("limits");
        let rng = SemanticRng::from_config(world.config()).expect("semantic rng");
        for _ in 0..8 {
            let previous: BTreeMap<_, _> = world.population().iter().map(|o| (o.id, o)).collect();
            let next = world.tick().get() + 1;
            let expected = previous
                .values()
                .filter(|o| !o.held.is_valid() || u64::from(o.phase) == next % 4)
                .count();
            let normal_report = step(&mut normal);
            let report = step(&mut world);
            assert_eq!(report, step(&mut resumed));
            assert_eq!(
                world.digest(),
                resumed.digest(),
                "inherited model and newborn state resume exactly"
            );
            assert_eq!(report.evaluated, expected);
            for organism in world.population().iter() {
                if let Some(prior) = previous.get(&organism.id) {
                    if !prior.held.is_valid() {
                        assert_eq!(
                            organism.held.evaluated_at().map(|tick| tick.get()),
                            Some(next)
                        );
                        if organism.birth_tick > fork_tick && u64::from(organism.phase) != next % 4
                        {
                            forced_newborns += 1;
                        }
                    } else if u64::from(organism.phase) != next % 4 {
                        assert_eq!(organism.held, prior.held);
                    }
                }
            }
            if checked_births == 0 && !report.births.is_empty() {
                assert_eq!(report.births.len(), normal_report.births.len());
                assert_eq!(
                    report.closure, normal_report.closure,
                    "inheritance changes no first-cohort birth budget"
                );
                let mut normal_cohort = Vec::new();
                let mut actual_cohort = Vec::new();
                let mut differs = false;
                for (birth, original) in report.births.iter().zip(&normal_report.births) {
                    assert_eq!(birth.parent, original.parent);
                    assert_eq!(birth.child, original.child);
                    let child = world
                        .population()
                        .genome(birth.child)
                        .expect("child genome");
                    let ordinary = normal
                        .population()
                        .genome(birth.child)
                        .expect("normal child genome");
                    let actual: Vec<_> = child.parameters().iter().map(f32::to_bits).collect();
                    let expected: Vec<_> = ordinary.parameters().iter().map(f32::to_bits).collect();
                    differs |= actual != expected;
                    actual_cohort.push(actual);
                    normal_cohort.push(expected);
                    if model == FIELD_ECOLOGY_V1_FRESH_OFFSPRING {
                        let oracle = founder(
                            &rng,
                            birth.child,
                            birth.genome,
                            &catalog,
                            &mut oracle_quota,
                            &limits,
                            initial_scale(world.config()),
                        )
                        .expect("founder genome oracle");
                        assert_eq!(
                            child, &oracle,
                            "only new children receive founder-drawn genomes"
                        );
                    } else if model == FIELD_ECOLOGY_V2_FIXED_CONTROLLER {
                        let parent = world
                            .population()
                            .genome(birth.parent)
                            .expect("parent genome");
                        assert_eq!(child.topology(), parent.topology());
                        assert!(
                            child.parameters().bits().eq(parent.parameters().bits()),
                            "keep the evolved parent's weights"
                        );
                    }
                    let newborn = world.population().get(birth.child).expect("newborn");
                    assert!(
                        !newborn.held.is_valid(),
                        "newborns never inherit held actions"
                    );
                    checked_births += 1;
                }
                assert!(
                    differs,
                    "the control must change future genetic inheritance"
                );
                if model == FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE {
                    actual_cohort.sort();
                    normal_cohort.sort();
                    assert_eq!(
                        actual_cohort, normal_cohort,
                        "exact normally mutated genome cohort"
                    );
                }
                // Capture children before their forced first evaluation,
                // including a shuffled organism/genome identity mapping.
                resumed = restore(&checkpoint(&world));
            }
            if checked_births > 0 && forced_newborns > 0 {
                break;
            }
        }
        assert!(
            checked_births > 0 && forced_newborns > 0,
            "exercise new children away from their normal phase"
        );
    }
}
