//! Contract tests for `field-ecology-v4` multicellular biophysics config schema,
//! 4-aligned ABI, feature bitmask, validation guards, and `v1`/`v2`/`v3` isolation.

use flife_core::model::{
    FIELD_ECOLOGY_V1, FIELD_ECOLOGY_V2, FIELD_ECOLOGY_V3, FIELD_ECOLOGY_V4,
    FIELD_ECOLOGY_V4_CHEMISTRY_ONLY, FIELD_ECOLOGY_V4_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V4_FRESH_OFFSPRING, V4_ACTION_WIDTH, V4_EREG_PARAMS, V4_FIELD_PLANES,
    V4_MOMENT_CHANNELS, V4_MORPHOGEN_CHANNELS, V4_RECURRENT_WIDTH, V4_SENSOR_WIDTH, is_v4_model,
    v4_brain_parameter_count,
};
use flife_core::{ModelDescriptor, RunConfig, V4Abi, V4Config, V4Feature, validate};

const STARTER_V1_TOML: &str = include_str!("../../../presets/reference-small-world.toml");

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn make_v4_config(model: &str) -> RunConfig {
    let mut cfg = RunConfig::from_toml(STARTER_V1_TOML).expect("starter toml");
    cfg.model = model.to_owned();
    cfg.world.moment_channels = V4_MOMENT_CHANNELS;
    cfg.sensors.schema = "contact-quadrant-28-v4".to_owned();
    cfg.controller.family = "independent-cellular-recurrent-mlp-v4".to_owned();
    cfg.controller.input_width = V4_SENSOR_WIDTH;
    cfg.controller.output_width = V4_ACTION_WIDTH;
    cfg.controller.hidden_widths = vec![16];
    cfg.controller.recurrent_state_width = Some(V4_RECURRENT_WIDTH);
    cfg.architecture_mutation.enabled = false;
    cfg.architecture_mutation.catalog = "cellular-28-16-catalog-v4".to_owned();
    cfg.architecture_mutation.maximum_parameters = 2048;
    cfg.presentation.color_mapping = "expressed-v4".to_owned();
    cfg.v4 = Some(V4Config::default());
    cfg
}

#[test]
fn v4_abi_and_cellular_brain_parameter_counts_are_exact() {
    let abi = V4Abi::canonical();
    assert_eq!(abi.conserved_moment_channels, 4);
    assert_eq!(abi.morphogen_channels, 2);
    assert_eq!(abi.field_planes, 8);
    assert_eq!(abi.input_width, 28);
    assert_eq!(abi.recurrent_state_width, 4);
    assert_eq!(abi.raw_output_width, 16);
    assert_eq!(abi.ereg_params, 16);
    assert_eq!(abi.conserved_moment_channels, V4_MOMENT_CHANNELS);
    assert_eq!(abi.morphogen_channels, V4_MORPHOGEN_CHANNELS);
    assert_eq!(abi.field_planes, V4_FIELD_PLANES);
    assert_eq!(abi.input_width, V4_SENSOR_WIDTH);
    assert_eq!(abi.raw_output_width, V4_ACTION_WIDTH);
    assert_eq!(abi.ereg_params, V4_EREG_PARAMS);

    // 28 -> 16 -> 16 + E_reg[4x4] = 29*16 + 17*16 + 16 = 464 + 272 + 16 = 752
    assert_eq!(v4_brain_parameter_count(16).expect("h16"), 752);
    assert_eq!(v4_brain_parameter_count(24).expect("h24"), 1_112);
    assert_eq!(v4_brain_parameter_count(32).expect("h32"), 1_472);
    assert!(v4_brain_parameter_count(0).is_err());
}

#[test]
fn all_four_v4_models_validate_and_scope_presentation_separately() {
    for model in [
        FIELD_ECOLOGY_V4,
        FIELD_ECOLOGY_V4_CHEMISTRY_ONLY,
        FIELD_ECOLOGY_V4_FRESH_OFFSPRING,
        FIELD_ECOLOGY_V4_FIXED_CONTROLLER,
    ] {
        assert!(is_v4_model(model));
        let validated = validate(make_v4_config(model)).expect("v4 config validates");
        assert!(validated.is_v4_feature_enabled(V4Feature::CellAdhesion));
        assert!(validated.is_v4_feature_enabled(V4Feature::PlanarPolarity));
        assert!(validated.is_v4_feature_enabled(V4Feature::GapJunctions));
        assert!(validated.is_v4_feature_enabled(V4Feature::ContactPredation));
        // Multicellular biophysics explicitly lifts baseline INV-08 pure-field restriction:
        assert!(!validated.config().inv08_pure_field());

        let desc_a = ModelDescriptor::of(&validated);

        // Changing presentation-only fields must preserve ModelDescriptor hash (INV-09):
        let mut vis_changed = make_v4_config(model);
        if let Some(v4) = vis_changed.v4.as_mut() {
            v4.visual.style = "cellular".to_owned();
            v4.visual.color_mode = "lineage".to_owned();
            v4.visual.voronoi_min_radius_px = 6.0;
        }
        let validated_b = validate(vis_changed).expect("visual change validates");
        let desc_b = ModelDescriptor::of(&validated_b);
        assert_eq!(
            desc_a.digest(),
            desc_b.digest(),
            "INV-09 presentation must not alter model identity"
        );
    }
}

#[test]
fn v4_rejects_unphysical_conservation_and_alignment_violations() {
    // predation_efficiency + detritus_fraction > 1.0 violates INV-03:
    let mut bad_pred = make_v4_config(FIELD_ECOLOGY_V4);
    bad_pred
        .v4
        .as_mut()
        .expect("v4")
        .trophics
        .predation_efficiency = 0.80;
    bad_pred.v4.as_mut().expect("v4").trophics.detritus_fraction = 0.30;
    assert!(validate(bad_pred).is_err());

    // bite_range_diameters > adhesion.range_diameters breaks single spatial hash:
    let mut bad_range = make_v4_config(FIELD_ECOLOGY_V4);
    bad_range
        .v4
        .as_mut()
        .expect("v4")
        .trophics
        .bite_range_diameters = 3.0;
    assert!(validate(bad_range).is_err());

    // non-4-aligned hidden width violates F16 coalescing contract:
    let mut bad_h = make_v4_config(FIELD_ECOLOGY_V4);
    bad_h.controller.hidden_widths = vec![14];
    assert!(validate(bad_h).is_err());

    // [v4] rejected on v1/v2/v3:
    for older in [FIELD_ECOLOGY_V1, FIELD_ECOLOGY_V2, FIELD_ECOLOGY_V3] {
        let mut cfg = RunConfig::from_toml(STARTER_V1_TOML).expect("starter");
        cfg.model = older.to_owned();
        cfg.v4 = Some(V4Config::default());
        assert!(validate(cfg).is_err());
    }
}
