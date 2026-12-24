//! A checkpoint branch can vary explicit ecological controls while every
//! other part of its reconstruction closure remains fixed.

#![allow(clippy::expect_used, reason = "test configuration assertions")]

use flife_core::config::ContactConfig;
use flife_core::model::{
    FIELD_ECOLOGY_V1, FIELD_ECOLOGY_V1_CHEMISTRY_ONLY, FIELD_ECOLOGY_V1_CONTACT,
    FIELD_ECOLOGY_V1_CONTACT_CHEMISTRY_ONLY, FIELD_ECOLOGY_V1_CONTACT_FRESH_OFFSPRING,
    FIELD_ECOLOGY_V1_CONTACT_INHIBITION, FIELD_ECOLOGY_V1_CONTACT_INHIBITION_CHEMISTRY_ONLY,
    FIELD_ECOLOGY_V1_CONTACT_INHIBITION_FRESH_OFFSPRING, FIELD_ECOLOGY_V1_CONTACT_SORTING,
    FIELD_ECOLOGY_V1_CONTACT_SORTING_CHEMISTRY_ONLY,
    FIELD_ECOLOGY_V1_CONTACT_SORTING_FRESH_OFFSPRING, FIELD_ECOLOGY_V1_FRESH_OFFSPRING,
    FIELD_ECOLOGY_V1_FROZEN_DECISIONS, FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS,
    FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE, FIELD_ECOLOGY_V1_UNGATED_MOTION, FIELD_ECOLOGY_V2,
    FIELD_ECOLOGY_V2_CHEMISTRY_ONLY, FIELD_ECOLOGY_V2_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V2_FRESH_OFFSPRING, FIELD_ECOLOGY_V2_FROZEN_DECISIONS,
    FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS, FIELD_ECOLOGY_V2_SHUFFLED_INHERITANCE,
};
use flife_core::{
    BRANCH_PARAMETER_KEYS, CoreError, FeatureOverride, RunConfig, ValidatedConfig,
    apply_feature_overrides, branch_config_changes, validate,
};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");

fn parent(v2: bool) -> ValidatedConfig {
    let mut config = RunConfig::from_toml(PRESET).expect("preset");
    if v2 {
        config.model = "field-ecology-v2".into();
        apply_feature_overrides(&mut config, &[FeatureOverride::V1Compat]).expect("v2 profile");
    }
    validate(config).expect("parent config")
}

#[test]
fn ecological_controls_report_only_the_changed_parameters() {
    for v2 in [false, true] {
        let parent = parent(v2);
        assert!(
            branch_config_changes(&parent, &parent)
                .expect("same config")
                .is_empty()
        );
        let mut config = parent.config().clone();
        config.architecture_mutation.enabled = false;
        config.architecture_mutation.probability_per_birth = 0.02;
        config.costs.basal_energy_per_second = 0.4;
        config.costs.birth_energy = 0.01;
        config.costs.motion_energy_per_speed_squared_second = 0.001;
        config.costs.neural_energy_per_parameter_evaluation = 0.0;
        config.costs.sensor_energy_per_second_at_unit_scale = 0.002;
        config.emission.maximum_fractional_rate_per_second = 0.0;
        config.emission.transfer_efficiency = 1.0;
        config.mutation.chemistry_standard_deviation = 0.02;
        config.mutation.replacement_probability = 0.0;
        config.mutation.sensing_log_scale_standard_deviation = 0.01;
        config.mutation.weight_probability = 0.0;
        config.mutation.weight_standard_deviation = 0.01;
        let child = validate(config).expect("valid controls");
        let expected: Vec<String> = BRANCH_PARAMETER_KEYS
            .iter()
            .map(|key| (*key).into())
            .collect();
        assert_eq!(
            branch_config_changes(&parent, &child).expect("admitted"),
            expected
        );
        assert_eq!(
            branch_config_changes(&child, &parent).expect("reversible controls"),
            expected
        );
        assert_ne!(parent.config_hash(), child.config_hash());
    }
}

#[test]
fn changes_to_identity_abi_state_and_unlisted_rules_are_refused() {
    type ConfigChange = (&'static str, fn(&mut RunConfig));

    let parent = parent(false);
    let changes: &[ConfigChange] = &[
        ("name", |config| config.name = "renamed".into()),
        ("seed", |config| config.seed += 1),
        ("model", |config| {
            config.model = FIELD_ECOLOGY_V1_UNGATED_MOTION.into()
        }),
        ("world.grid_width", |config| config.world.grid_width *= 2),
        ("world.tick_denominator", |config| {
            config.world.tick_denominator *= 2
        }),
        ("controller.evaluation_interval_ticks", |config| {
            config.controller.evaluation_interval_ticks = 2
        }),
        ("controller.hidden_widths", |config| {
            config.controller.hidden_widths = vec![8]
        }),
        ("controller.canonical_weight_dtype", |config| {
            config.controller.canonical_weight_dtype = "f16".into()
        }),
        ("architecture_mutation.maximum_parameters", |config| {
            config.architecture_mutation.maximum_parameters += 1000
        }),
        ("sensors.maximum_scale_world_units", |config| {
            config.sensors.maximum_scale_world_units *= 2.0
        }),
        ("sources.power_per_source", |config| {
            config.sources.power_per_source += 1.0
        }),
        ("execution.cpu_workers", |config| {
            config.execution.cpu_workers = 2
        }),
        ("population.maximum_count", |config| {
            config.population.maximum_count += 1
        }),
        ("mutation.reject_effective_noop", |config| {
            config.mutation.reject_effective_noop = false
        }),
        ("costs.sensor_scale_cost_exponent", |config| {
            config.costs.sensor_scale_cost_exponent = 2.0
        }),
        ("emission.gate_threshold", |config| {
            config.emission.gate_threshold = 0.6
        }),
    ];
    for (key, change) in changes {
        let mut config = parent.config().clone();
        // Neither an admitted scientific control nor an admitted rate may
        // conceal a second, incompatible change.
        config.model = FIELD_ECOLOGY_V1_CHEMISTRY_ONLY.into();
        change(&mut config);
        // An admitted change cannot conceal a second, incompatible one.
        config.emission.maximum_fractional_rate_per_second = 0.0;
        let child = validate(config).expect("independently valid config");
        let refused = branch_config_changes(&parent, &child);
        assert!(
            matches!(&refused, Err(CoreError::StateConflict { detail, .. }) if detail.contains(key)),
            "{key}: {refused:?}"
        );
    }
}

#[test]
fn model_controls_are_symmetric_only_within_the_five_explicit_state_families() {
    let families: &[&[&str]] = &[
        &[
            FIELD_ECOLOGY_V1,
            FIELD_ECOLOGY_V1_CHEMISTRY_ONLY,
            FIELD_ECOLOGY_V1_FRESH_OFFSPRING,
            FIELD_ECOLOGY_V1_FROZEN_DECISIONS,
            FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS,
            FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE,
        ],
        &[
            FIELD_ECOLOGY_V1_CONTACT,
            FIELD_ECOLOGY_V1_CONTACT_CHEMISTRY_ONLY,
            FIELD_ECOLOGY_V1_CONTACT_FRESH_OFFSPRING,
        ],
        &[
            FIELD_ECOLOGY_V1_CONTACT_INHIBITION,
            FIELD_ECOLOGY_V1_CONTACT_INHIBITION_CHEMISTRY_ONLY,
            FIELD_ECOLOGY_V1_CONTACT_INHIBITION_FRESH_OFFSPRING,
        ],
        &[
            FIELD_ECOLOGY_V1_CONTACT_SORTING,
            FIELD_ECOLOGY_V1_CONTACT_SORTING_CHEMISTRY_ONLY,
            FIELD_ECOLOGY_V1_CONTACT_SORTING_FRESH_OFFSPRING,
        ],
        &[
            FIELD_ECOLOGY_V2,
            FIELD_ECOLOGY_V2_CHEMISTRY_ONLY,
            FIELD_ECOLOGY_V2_FRESH_OFFSPRING,
            FIELD_ECOLOGY_V2_FIXED_CONTROLLER,
            FIELD_ECOLOGY_V2_FROZEN_DECISIONS,
            FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS,
            FIELD_ECOLOGY_V2_SHUFFLED_INHERITANCE,
        ],
        &[FIELD_ECOLOGY_V1_UNGATED_MOTION],
    ];
    let configs: Vec<Vec<_>> = families
        .iter()
        .enumerate()
        .map(|(family, models)| {
            models
                .iter()
                .map(|model| {
                    let mut config = parent(family == 4).config().clone();
                    config.model = (*model).into();
                    if (1..=3).contains(&family) {
                        config.contact = Some(ContactConfig {
                            diameter: 1.0,
                            stiffness: 0.5,
                            adhesion: 0.1,
                            adhesion_range: 2.0,
                            sweeps: (family == 2).then_some(2),
                            inhibition: (family == 2).then_some(0.5),
                            repulsion: (family == 3).then_some(0.5),
                        });
                    }
                    validate(config).expect("registered model's valid configuration")
                })
                .collect()
        })
        .collect();
    for (family, members) in configs.iter().enumerate() {
        for source in members {
            for target in members {
                assert_eq!(source.v2_abi(), target.v2_abi());
                let expected = if source.config().model == target.config().model {
                    Vec::<String>::new()
                } else {
                    vec!["model".into()]
                };
                assert_eq!(
                    branch_config_changes(source, target).expect("state-compatible control"),
                    expected,
                    "{} -> {}",
                    source.config().model,
                    target.config().model,
                );
                let mut with_rate = target.config().clone();
                with_rate.emission.maximum_fractional_rate_per_second = 0.0;
                let with_rate = validate(with_rate).expect("control and rate");
                let mut expected = expected;
                expected.insert(0, "emission.maximum_fractional_rate_per_second".into());
                assert_eq!(
                    branch_config_changes(source, &with_rate).expect("compatible mixed controls"),
                    expected,
                );
            }
            for (other, candidates) in configs.iter().enumerate() {
                if family == other {
                    continue;
                }
                assert!(
                    matches!(
                        branch_config_changes(source, &candidates[0]),
                        Err(CoreError::StateConflict { .. })
                    ),
                    "{} must not enter {}",
                    source.config().model,
                    candidates[0].config().model
                );
            }
        }
    }
}

#[test]
fn v2_feature_changes_are_refused_even_when_the_controller_abi_is_equal() {
    let parent = parent(true);
    let mut config = parent.config().clone();
    apply_feature_overrides(
        &mut config,
        &[FeatureOverride::Enable("surplus-emission".into())],
    )
    .expect("feature override");
    let child = validate(config).expect("valid feature config");
    assert_eq!(parent.v2_abi(), child.v2_abi());
    assert!(matches!(
        branch_config_changes(&parent, &child),
        Err(CoreError::StateConflict { .. })
    ));
}
