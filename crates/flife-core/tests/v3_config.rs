//! `V3-01` contract tests: `field-ecology-v3` config schema, 4-aligned ABI,
//! `Flow::Signaling` ledger accounting, `ModelDescriptor` scoping, refusal of
//! invalid combinations, and byte-identical preservation of `v1` and `v2`.

use flife_core::clock::Tick;
use flife_core::ledger::{
    Flow, FlowClass, Holdings, Ledger, LedgerLog, ResidualBudget, TickLedger,
};
use flife_core::model::{
    FIELD_ECOLOGY_V1, FIELD_ECOLOGY_V2, FIELD_ECOLOGY_V3, FIELD_ECOLOGY_V3_CHEMISTRY_ONLY,
    FIELD_ECOLOGY_V3_FIXED_CONTROLLER, FIELD_ECOLOGY_V3_FRESH_OFFSPRING, V3_ACTION_WIDTH,
    V3_FIELD_PLANES, V3_MOMENT_CHANNELS, V3_OBSERVATION_WIDTH, V3_RAW_OUTPUT_WIDTH,
    V3_RECURRENT_WIDTH, V3_SENSOR_WIDTH, V3_SKIP_OUTPUT_WIDTH, is_v3_model,
    skip_recurrent_parameter_count,
};
use flife_core::{ModelDescriptor, RunConfig, V3Abi, V3Feature, ValidatedConfig, validate};

fn starter_v1_toml() -> &'static str {
    include_str!("../../../presets/reference-small-world.toml")
}

fn starter_v2_toml() -> &'static str {
    include_str!("../../../presets/living-ecosystem-v2.toml")
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn make_v3_config(model: &str) -> RunConfig {
    let mut cfg = RunConfig::from_toml(starter_v1_toml()).expect("parse starter v1");
    cfg.model = model.to_owned();
    cfg.world.moment_channels = V3_MOMENT_CHANNELS;
    cfg.sensors.schema = "body-frame-multiscale-64-v3".to_owned();
    cfg.controller.family = "independent-skip-recurrent-mlp-v1".to_owned();
    cfg.controller.input_width = V3_OBSERVATION_WIDTH;
    cfg.controller.output_width = V3_ACTION_WIDTH;
    cfg.controller.hidden_widths = vec![24];
    cfg.controller.recurrent_state_width = Some(V3_RECURRENT_WIDTH);
    cfg.controller.canonical_weight_dtype = "f16".to_owned();
    cfg.architecture_mutation.catalog = "skip-recurrent-64-36-catalog-v1".to_owned();
    cfg.architecture_mutation.maximum_parameters = 8_192;
    cfg.sources.count = 0;
    cfg.presentation.color_mapping = "cellular-v3".to_owned();
    cfg
}

#[test]
fn v3_abi_and_parameter_counts_are_four_aligned_and_exact() {
    let abi_skip = V3Abi::canonical(true);
    assert!(abi_skip.is_four_aligned());
    assert_eq!(abi_skip.conserved_moment_channels, 8);
    assert_eq!(abi_skip.morphogen_channels, 8);
    assert_eq!(abi_skip.field_planes, V3_FIELD_PLANES);
    assert_eq!(abi_skip.observation_width, 56);
    assert_eq!(abi_skip.recurrent_state_width, 8);
    assert_eq!(abi_skip.input_width, 64);
    assert_eq!(abi_skip.action_width, 36);
    assert_eq!(abi_skip.raw_output_width, 52);
    assert_eq!(abi_skip.skip_output_width, 12);

    let abi_no_skip = V3Abi::canonical(false);
    assert!(abi_no_skip.is_four_aligned());
    assert_eq!(abi_no_skip.skip_output_width, 0);

    // H=16: 64*16 + 16 + 16*52 + 52 + 64*12 = 1024 + 16 + 832 + 52 + 768 = 2692
    assert_eq!(
        skip_recurrent_parameter_count(
            V3_SENSOR_WIDTH,
            16,
            V3_RAW_OUTPUT_WIDTH,
            V3_SKIP_OUTPUT_WIDTH
        )
        .expect("h=16"),
        2_692
    );
    // H=24: 64*24 + 24 + 24*52 + 52 + 64*12 = 1536 + 24 + 1248 + 52 + 768 = 3628
    assert_eq!(
        skip_recurrent_parameter_count(
            V3_SENSOR_WIDTH,
            24,
            V3_RAW_OUTPUT_WIDTH,
            V3_SKIP_OUTPUT_WIDTH
        )
        .expect("h=24"),
        3_628
    );
    // H=32: 64*32 + 32 + 32*52 + 52 + 64*12 = 2048 + 32 + 1664 + 52 + 768 = 4564
    assert_eq!(
        skip_recurrent_parameter_count(
            V3_SENSOR_WIDTH,
            32,
            V3_RAW_OUTPUT_WIDTH,
            V3_SKIP_OUTPUT_WIDTH
        )
        .expect("h=32"),
        4_564
    );
    // Without skip: H=24 -> 2860
    assert_eq!(
        skip_recurrent_parameter_count(V3_SENSOR_WIDTH, 24, V3_RAW_OUTPUT_WIDTH, 0)
            .expect("no skip"),
        2_860
    );
    // Overflow & invalid skip width refused
    assert!(skip_recurrent_parameter_count(64, 24, 52, 53).is_err());
    assert!(skip_recurrent_parameter_count(64, 0, 52, 12).is_err());
}

#[test]
fn all_four_v3_models_validate_round_trip_and_scope_presentation() {
    for model in [
        FIELD_ECOLOGY_V3,
        FIELD_ECOLOGY_V3_CHEMISTRY_ONLY,
        FIELD_ECOLOGY_V3_FRESH_OFFSPRING,
        FIELD_ECOLOGY_V3_FIXED_CONTROLLER,
    ] {
        assert!(is_v3_model(model));
        let validated = validate(make_v3_config(model)).expect("v3 config validates");
        assert!(validated.inv08_pure_field());
        assert_eq!(validated.report().default_parameter_count, 3_628);
        assert_eq!(validated.v3_abi(), Some(V3Abi::canonical(true)));
        assert!(validated.is_v3_feature_enabled(V3Feature::Morphogens));
        assert!(validated.is_v3_feature_enabled(V3Feature::ViscousFluid));
        assert_ne!(validated.v3_feature_bitmask(), 0);

        let canonical = validated.canonical_toml();
        let reparsed = ValidatedConfig::from_toml(&canonical).expect("canonical v3 round-trips");
        assert_eq!(reparsed.config_hash(), validated.config_hash());
        assert_eq!(
            ModelDescriptor::of(&reparsed).digest(),
            ModelDescriptor::of(&validated).digest()
        );
    }

    // Pure presentation changes in [v3.visual] must NOT alter ModelDescriptor (INV-09).
    let base = validate(make_v3_config(FIELD_ECOLOGY_V3)).expect("base v3");
    let mut visual_changed = base.config().clone();
    visual_changed.v3.as_mut().expect("v3").visual.style = "vorticity".to_owned();
    visual_changed
        .v3
        .as_mut()
        .expect("v3")
        .visual
        .voronoi_sharpness = 12.0;
    let visual_validated = validate(visual_changed).expect("visual change validates");
    assert_eq!(
        ModelDescriptor::of(&base).digest(),
        ModelDescriptor::of(&visual_validated).digest(),
        "v3.visual changes must stay in Scope::Presentation"
    );
    assert_ne!(
        base.config_hash(),
        visual_validated.config_hash(),
        "config hash still tracks effective presentation settings"
    );

    // Scientific feature toggle MUST alter ModelDescriptor.
    let mut no_fluid = base.config().clone();
    no_fluid.v3.as_mut().expect("v3").fluid.enabled = false;
    let no_fluid_validated = validate(no_fluid).expect("no-fluid validates");
    assert_ne!(
        ModelDescriptor::of(&base).digest(),
        ModelDescriptor::of(&no_fluid_validated).digest()
    );
}

#[test]
fn v3_validation_refuses_invalid_combinations_and_preserves_v1_v2_verbatim() {
    // v1 and v2 stay 100% untouched with v3 == None and no [v3] emitted.
    let v1 = ValidatedConfig::from_toml(starter_v1_toml()).expect("v1 validates");
    assert!(v1.v3_abi().is_none());
    assert_eq!(v1.v3_feature_bitmask(), 0);
    assert!(!v1.canonical_toml().contains("[v3"));

    let v2 = ValidatedConfig::from_toml(starter_v2_toml()).expect("v2 validates");
    assert!(v2.v3_abi().is_none());
    assert_eq!(v2.v3_feature_bitmask(), 0);
    assert!(!v2.canonical_toml().contains("[v3"));
    assert_eq!(v1.config().model, FIELD_ECOLOGY_V1);
    assert_eq!(v2.config().model, FIELD_ECOLOGY_V2);

    // Refusing [v3] on v1 model.
    let mut v1_with_v3 = v1.config().clone();
    v1_with_v3.v3 = Some(flife_core::V3Config::default());
    assert!(validate(v1_with_v3).is_err());

    // Refusing [contact] on v3 model (INV-08 pure-field guarantee).
    let mut v3_with_contact = make_v3_config(FIELD_ECOLOGY_V3);
    v3_with_contact.contact = Some(flife_core::config::ContactConfig {
        diameter: 1.0,
        stiffness: 0.5,
        adhesion: 0.0,
        adhesion_range: 1.5,
        sweeps: None,
        inhibition: None,
        repulsion: None,
    });
    assert!(validate(v3_with_contact).is_err());

    // Refusing unaligned hidden width (not multiple of 4).
    let mut bad_hidden = make_v3_config(FIELD_ECOLOGY_V3);
    bad_hidden.controller.hidden_widths = vec![22];
    assert!(validate(bad_hidden).is_err());

    // Refusing negative-inflow ambient modulation (|grad| + amp > 0.98).
    let mut bad_ambient = make_v3_config(FIELD_ECOLOGY_V3);
    let mut v3_cfg = flife_core::V3Config::default();
    v3_cfg.ambient.spatial_gradient_y = 0.7;
    v3_cfg.ambient.wave_amplitude = 0.5;
    bad_ambient.v3 = Some(v3_cfg);
    assert!(validate(bad_ambient).is_err());

    // Refusing unknown layout string.
    let mut bad_layout = make_v3_config(FIELD_ECOLOGY_V3);
    let mut v3_cfg = flife_core::V3Config::default();
    v3_cfg.environment.layout = "hexagons".to_owned();
    bad_layout.v3 = Some(v3_cfg);
    assert!(validate(bad_layout).is_err());
}

#[test]
fn signaling_flow_closes_energy_ledger_and_replays_in_parallel() {
    assert_eq!(Flow::Signaling.class(), FlowClass::Dissipation);
    assert_eq!(Flow::Signaling.name(), "signaling");

    let opening = Holdings::new(100.0, 50.0).expect("opening");
    let budget = ResidualBudget::new(1e-12, 1e-12, 1e-12).expect("budget");
    let mut tick = TickLedger::open(Tick::ZERO, opening, budget);
    let mut log0 = LedgerLog::default();
    let mut log1 = LedgerLog::default();
    log0.record(Flow::Signaling, 3.25).expect("log0");
    log1.record(Flow::Signaling, 1.75).expect("log1");
    let mut logs: [&mut LedgerLog; 2] = [&mut log0, &mut log1];
    tick.replay_logs_with_on(&mut logs, 2, &mut [] as &mut [()], |_| {})
        .expect("replay");

    let closing = Holdings::new(100.0, 45.0).expect("closing");
    let closure = tick.close(closing).expect("ledger closes cleanly");
    assert_eq!(closure.flow(Flow::Signaling), 5.0);
    assert_eq!(closure.dissipated(), 5.0);
    assert_eq!(closure.residual(), 0.0);
}

#[test]
fn all_five_flagship_v3_presets_validate_and_round_trip() {
    for (name, toml) in [
        (
            "biosphere-v3",
            include_str!("../../../presets/biosphere-v3.toml"),
        ),
        (
            "chambers-v3",
            include_str!("../../../presets/chambers-v3.toml"),
        ),
        (
            "fluid-membranes-v3",
            include_str!("../../../presets/fluid-membranes-v3.toml"),
        ),
        (
            "giant-3m-v3",
            include_str!("../../../presets/giant-3m-v3.toml"),
        ),
        (
            "multicellular-colonies-v3",
            include_str!("../../../presets/multicellular-colonies-v3.toml"),
        ),
    ] {
        let validated = ValidatedConfig::from_toml(toml)
            .unwrap_or_else(|e| panic!("preset {name} failed validation: {e}"));
        assert!(
            validated.inv08_pure_field(),
            "{name} must be INV-08 pure-field"
        );
        let reparsed = ValidatedConfig::from_toml(&validated.canonical_toml())
            .unwrap_or_else(|e| panic!("preset {name} canonical round-trip failed: {e}"));
        assert_eq!(validated.config_hash(), reparsed.config_hash());
    }
}
