//! `V4-01` contract tests: `field-ecology-v4` config schema, 16-aligned ABI,
//! `Transfer::LyticRelease` + `Flow::Remodeling` parallel ledger replay,
//! `INV-08` scoping, `ModelDescriptor` purity, refusal of invalid combinations,
//! and byte-identical preservation of `v1`, `v2`, and `v3`.

use flife_core::clock::Tick;
use flife_core::ledger::{
    Flow, FlowClass, Holdings, Ledger, LedgerLog, ResidualBudget, TickLedger, Transfer,
};
use flife_core::model::{
    FIELD_ECOLOGY_V1, FIELD_ECOLOGY_V2, FIELD_ECOLOGY_V3, FIELD_ECOLOGY_V4,
    FIELD_ECOLOGY_V4_CHEMISTRY_ONLY, FIELD_ECOLOGY_V4_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V4_FRESH_OFFSPRING, V4_ACTION_WIDTH, V4_EREG_PARAMS, V4_FIELD_PLANES,
    V4_MOMENT_CHANNELS, V4_MORPHOGEN_CHANNELS, V4_RECURRENT_WIDTH, V4_SENSOR_WIDTH, is_v4_model,
    v4_brain_parameter_count,
};
use flife_core::{ModelDescriptor, RunConfig, V4Abi, V4Config, V4Feature, ValidatedConfig, validate};

fn starter_v1_toml() -> &'static str {
    include_str!("../../../presets/reference-small-world.toml")
}

fn starter_v2_toml() -> &'static str {
    include_str!("../../../presets/living-ecosystem-v2.toml")
}

fn starter_v3_toml() -> &'static str {
    include_str!("../../../presets/biosphere-v3.toml")
}

fn make_v4_config(model: &str) -> RunConfig {
    let mut cfg = RunConfig::from_toml(starter_v1_toml()).expect("parse starter v1");
    cfg.model = model.to_owned();
    cfg.world.moment_channels = V4_MOMENT_CHANNELS;
    cfg.sensors.schema = "geometric-retina-128-v4".to_owned();
    cfg.controller.family = "independent-two-layer-recurrent-mlp-v4".to_owned();
    cfg.controller.input_width = V4_SENSOR_WIDTH;
    cfg.controller.output_width = V4_ACTION_WIDTH;
    cfg.controller.hidden_widths = vec![48, 32];
    cfg.controller.recurrent_state_width = Some(V4_RECURRENT_WIDTH);
    cfg.controller.canonical_weight_dtype = "f16".to_owned();
    cfg.architecture_mutation.catalog = "two-layer-128-48-catalog-v4".to_owned();
    cfg.architecture_mutation.maximum_parameters = 16_384;
    cfg.sources.count = 0;
    cfg.presentation.color_mapping = "expressed-v4".to_owned();
    cfg.execution.maximum_logical_genome_bytes = 128 * 1024 * 1024;
    cfg.execution.maximum_allocated_genome_bytes = 256 * 1024 * 1024;
    cfg.execution.maximum_total_bytes = 512 * 1024 * 1024;
    cfg
}

#[test]
fn v4_abi_and_two_layer_brain_parameter_counts_are_exact() {
    let abi = V4Abi::canonical();
    assert_eq!(abi.conserved_moment_channels, 8);
    assert_eq!(abi.morphogen_channels, 8);
    assert_eq!(abi.field_planes, V4_FIELD_PLANES);
    assert_eq!(abi.input_width, 128);
    assert_eq!(abi.recurrent_state_width, 8);
    assert_eq!(abi.raw_output_width, 48);
    assert_eq!(abi.ereg_params, V4_EREG_PARAMS);
    assert_eq!(abi.conserved_moment_channels, V4_MOMENT_CHANNELS);
    assert_eq!(abi.morphogen_channels, V4_MORPHOGEN_CHANNELS);

    // 128->48->32->48 + E_reg(64): (129*48) + (49*32) + (33*48) + 64 = 6192 + 1568 + 1584 + 64 = 9408
    assert_eq!(v4_brain_parameter_count(48, 32).expect("48x32"), 9_408);
    // 128->32->24->48 + E_reg(64): (129*32) + (33*24) + (25*48) + 64 = 4128 + 792 + 1200 + 64 = 6184
    assert_eq!(v4_brain_parameter_count(32, 24).expect("32x24"), 6_184);
    // 128->16->16->48 + E_reg(64): (129*16) + (17*16) + (17*48) + 64 = 2064 + 272 + 816 + 64 = 3216
    assert_eq!(v4_brain_parameter_count(16, 16).expect("16x16"), 3_216);

    assert!(v4_brain_parameter_count(0, 32).is_err());
    assert!(v4_brain_parameter_count(48, 0).is_err());
}

#[test]
fn all_four_v4_models_validate_round_trip_and_scope_presentation_and_inv08() {
    for model in [
        FIELD_ECOLOGY_V4,
        FIELD_ECOLOGY_V4_CHEMISTRY_ONLY,
        FIELD_ECOLOGY_V4_FRESH_OFFSPRING,
        FIELD_ECOLOGY_V4_FIXED_CONTROLLER,
    ] {
        assert!(is_v4_model(model));
        let validated = validate(make_v4_config(model)).expect("v4 config validates");
        assert!(
            validated.inv08_pure_field(),
            "default subgrid-field mode must be strictly INV-08 pure-field"
        );
        assert_eq!(validated.report().default_parameter_count, 9_408);
        assert_eq!(validated.v4_abi(), Some(V4Abi::canonical()));
        assert!(validated.is_v4_feature_enabled(V4Feature::GeometricRetina));
        assert!(validated.is_v4_feature_enabled(V4Feature::OverdampedMechanics));
        assert!(validated.is_v4_feature_enabled(V4Feature::SubgridSterics));
        assert!(!validated.is_v4_feature_enabled(V4Feature::HardCoreSterics));
        assert!(validated.is_v4_feature_enabled(V4Feature::BidirectionalMorphogens));
        assert!(validated.is_v4_feature_enabled(V4Feature::ExtracellularDigestion));
        assert!(validated.is_v4_feature_enabled(V4Feature::ProteaseEnzyme));
        assert!(validated.is_v4_feature_enabled(V4Feature::EpigeneticDifferentiation));
        assert_ne!(validated.v4_feature_bitmask(), 0);

        let canonical = validated.canonical_toml();
        let reparsed = ValidatedConfig::from_toml(&canonical).expect("canonical v4 round-trips");
        assert_eq!(reparsed.config_hash(), validated.config_hash());
        assert_eq!(
            ModelDescriptor::of(&reparsed).digest(),
            ModelDescriptor::of(&validated).digest()
        );
    }

    // Pure presentation changes in [v4.visual] MUST NOT alter ModelDescriptor (INV-09).
    let base = validate(make_v4_config(FIELD_ECOLOGY_V4)).expect("base v4");
    let mut visual_changed = base.config().clone();
    visual_changed.v4.as_mut().expect("v4").visual.style = "protease".to_owned();
    visual_changed.v4.as_mut().expect("v4").visual.color_mode = "lineage".to_owned();
    visual_changed.v4.as_mut().expect("v4").visual.voronoi_sharpness = 11.0;
    let visual_validated = validate(visual_changed).expect("visual change validates");
    assert_eq!(
        ModelDescriptor::of(&base).digest(),
        ModelDescriptor::of(&visual_validated).digest(),
        "v4.visual must stay strictly in Scope::Presentation"
    );
    assert_ne!(base.config_hash(), visual_validated.config_hash());

    // Option B steric mode (`hard-core`) explicitly flips INV-08 pure-field flag & ModelDescriptor.
    let mut hard_core = base.config().clone();
    hard_core.v4.as_mut().expect("v4").sterics.mode = "hard-core".to_owned();
    let hard_core_validated = validate(hard_core).expect("hard-core validates");
    assert!(!hard_core_validated.inv08_pure_field());
    assert!(hard_core_validated.is_v4_feature_enabled(V4Feature::HardCoreSterics));
    assert!(!hard_core_validated.is_v4_feature_enabled(V4Feature::SubgridSterics));
    assert_ne!(
        ModelDescriptor::of(&base).digest(),
        ModelDescriptor::of(&hard_core_validated).digest()
    );

    // Scientific Option B ablation (`pinhole` retina) MUST change ModelDescriptor.
    let mut pinhole = base.config().clone();
    pinhole.v4.as_mut().expect("v4").retina.mode = "pinhole".to_owned();
    let pinhole_validated = validate(pinhole).expect("pinhole validates");
    assert!(!pinhole_validated.is_v4_feature_enabled(V4Feature::GeometricRetina));
    assert_ne!(
        ModelDescriptor::of(&base).digest(),
        ModelDescriptor::of(&pinhole_validated).digest()
    );
}

#[test]
fn v4_validation_refuses_invalid_combinations_and_preserves_v1_v2_v3_verbatim() {
    // v1, v2, and v3 stay 100% untouched with v4 == None and no [v4] emitted.
    let v1 = ValidatedConfig::from_toml(starter_v1_toml()).expect("v1");
    assert!(v1.v4_abi().is_none());
    assert_eq!(v1.v4_feature_bitmask(), 0);
    assert!(!v1.canonical_toml().contains("[v4"));
    assert_eq!(v1.config().model, FIELD_ECOLOGY_V1);

    let v2 = ValidatedConfig::from_toml(starter_v2_toml()).expect("v2");
    assert!(v2.v4_abi().is_none());
    assert_eq!(v2.v4_feature_bitmask(), 0);
    assert!(!v2.canonical_toml().contains("[v4"));
    assert_eq!(v2.config().model, FIELD_ECOLOGY_V2);

    let v3 = ValidatedConfig::from_toml(starter_v3_toml()).expect("v3");
    assert!(v3.v4_abi().is_none());
    assert_eq!(v3.v4_feature_bitmask(), 0);
    assert!(!v3.canonical_toml().contains("[v4"));
    assert_eq!(v3.config().model, FIELD_ECOLOGY_V3);

    // Refuse [v4] on v1/v3 models.
    let mut v1_with_v4 = v1.config().clone();
    v1_with_v4.v4 = Some(V4Config::default());
    assert!(validate(v1_with_v4).is_err());

    let mut v3_with_v4 = v3.config().clone();
    v3_with_v4.v4 = Some(V4Config::default());
    assert!(validate(v3_with_v4).is_err());

    // Refuse [contact] on v4 model.
    let mut v4_with_contact = make_v4_config(FIELD_ECOLOGY_V4);
    v4_with_contact.contact = Some(flife_core::config::ContactConfig {
        diameter: 1.0,
        stiffness: 0.5,
        adhesion: 0.0,
        adhesion_range: 1.5,
        sweeps: None,
        inhibition: None,
        repulsion: None,
    });
    assert!(validate(v4_with_contact).is_err());

    // Refuse 1 hidden layer or unaligned hidden widths on v4.
    let mut one_layer = make_v4_config(FIELD_ECOLOGY_V4);
    one_layer.controller.hidden_widths = vec![32];
    assert!(validate(one_layer).is_err());

    let mut unaligned = make_v4_config(FIELD_ECOLOGY_V4);
    unaligned.controller.hidden_widths = vec![30, 24];
    assert!(validate(unaligned).is_err());

    // Refuse outer_radius <= inner_radius.
    let mut bad_retina = make_v4_config(FIELD_ECOLOGY_V4);
    let mut v4_cfg = V4Config::default();
    v4_cfg.retina.inner_radius = 4.0;
    v4_cfg.retina.outer_radius = 4.0;
    bad_retina.v4 = Some(v4_cfg);
    assert!(validate(bad_retina).is_err());

    // Refuse |spatial_gradient_y| + wave_amplitude > 0.98.
    let mut bad_ambient = make_v4_config(FIELD_ECOLOGY_V4);
    let mut v4_cfg = V4Config::default();
    v4_cfg.ambient.spatial_gradient_y = 0.6;
    v4_cfg.ambient.wave_amplitude = 0.5;
    bad_ambient.v4 = Some(v4_cfg);
    assert!(validate(bad_ambient).is_err());

    // Refuse unknown steric mode.
    let mut bad_steric = make_v4_config(FIELD_ECOLOGY_V4);
    let mut v4_cfg = V4Config::default();
    v4_cfg.sterics.mode = "springs".to_owned();
    bad_steric.v4 = Some(v4_cfg);
    assert!(validate(bad_steric).is_err());
}

#[test]
fn lytic_release_and_remodeling_match_bit_for_bit_between_serial_and_parallel_replay() {
    assert_eq!(Flow::Remodeling.class(), FlowClass::Dissipation);
    assert_eq!(Flow::Remodeling.name(), "remodeling");
    assert_eq!(Transfer::LyticRelease.loss(), Flow::Toxicity);
    assert_eq!(Transfer::LyticRelease.name(), "lytic-release");

    // Populate > 8,192 entries across two logs so `replay_logs_with_on` runs the
    // multi-worker disjoint-lane parallel path, and compare bit-for-bit against serial replay.
    let mut serial_a = LedgerLog::default();
    let mut serial_b = LedgerLog::default();
    let mut parallel_a = LedgerLog::default();
    let mut parallel_b = LedgerLog::default();

    let mut total_remodel = 0.0_f64;
    let mut total_tox_direct = 0.0_f64;
    let mut total_lytic_debit = 0.0_f64;
    let mut total_lytic_credit = 0.0_f64;

    for i in 0..3_000_u32 {
        let remod = 0.001 + f64::from(i % 7) * 0.00025;
        let tox = 0.002 + f64::from(i % 5) * 0.0005;
        let debit = 0.125 + f64::from(i % 11) * 0.01;
        let credit = debit * 0.8;

        for log in [&mut serial_a, &mut parallel_a] {
            log.record(Flow::Remodeling, remod).expect("remodel");
            log.record(Flow::Toxicity, tox).expect("tox");
            log.transfer(Transfer::LyticRelease, debit, credit)
                .expect("lytic");
        }
        for log in [&mut serial_b, &mut parallel_b] {
            log.transfer(Transfer::LyticRelease, debit * 0.5, credit * 0.5)
                .expect("lytic b");
            log.record(Flow::Remodeling, remod * 0.5).expect("remodel b");
        }

        total_remodel += remod * 1.5;
        total_tox_direct += tox;
        total_lytic_debit += debit * 1.5;
        total_lytic_credit += credit * 1.5;
    }

    let opening = Holdings::new(1_000.0, 2_000.0).expect("opening");
    let total_dissipated =
        total_remodel + total_tox_direct + (total_lytic_debit - total_lytic_credit);
    let closing = Holdings::new(
        1_000.0 + total_lytic_credit,
        2_000.0 - total_remodel - total_tox_direct - total_lytic_debit,
    )
    .expect("closing");
    let budget = ResidualBudget::new(1e-9, 1e-11, 1e-11).expect("budget");

    let mut serial_ledger = TickLedger::open(Tick::ZERO, opening, budget);
    serial_a.replay(&mut serial_ledger).expect("serial a");
    serial_b.replay(&mut serial_ledger).expect("serial b");
    let serial_closure = serial_ledger.close(closing).expect("serial close");

    let mut parallel_ledger = TickLedger::open(Tick::ZERO, opening, budget);
    let mut par_logs: [&mut LedgerLog; 2] = [&mut parallel_a, &mut parallel_b];
    parallel_ledger
        .replay_logs_with_on(&mut par_logs, 4, &mut [] as &mut [()], |_| {})
        .expect("parallel replay");
    let parallel_closure = parallel_ledger.close(closing).expect("parallel close");

    assert_eq!(
        serial_closure.flow(Flow::Remodeling).to_bits(),
        parallel_closure.flow(Flow::Remodeling).to_bits(),
        "Flow::Remodeling must be 0-ULP bit-identical across serial & parallel replay"
    );
    assert_eq!(
        serial_closure.flow(Flow::Toxicity).to_bits(),
        parallel_closure.flow(Flow::Toxicity).to_bits(),
        "Flow::Toxicity (direct + LyticRelease loss) must be 0-ULP bit-identical"
    );
    assert_eq!(
        serial_closure.debited(Transfer::LyticRelease).to_bits(),
        parallel_closure.debited(Transfer::LyticRelease).to_bits(),
    );
    assert_eq!(
        serial_closure.credited(Transfer::LyticRelease).to_bits(),
        parallel_closure.credited(Transfer::LyticRelease).to_bits(),
    );
    assert!((serial_closure.dissipated() - total_dissipated).abs() < 1e-8);
    assert!(serial_closure.residual().abs() < 1e-9);
}
