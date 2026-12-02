//! A checkpoint branch can vary explicit ecological controls while every
//! other part of its reconstruction closure remains fixed.

#![allow(clippy::expect_used, reason = "test configuration assertions")]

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
            config.model = "field-ecology-v1-chemistry-only".into()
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
