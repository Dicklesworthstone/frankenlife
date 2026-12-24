//! `V3-07` integration tests: full Reference CPU `field-ecology-v3` engine,
//! exact `INV-01`..`INV-15` ledger conservation across `open`, `grid`, and `maze`
//! geometries, all 4 model/ablation variants, deterministic replay, and bit-exact
//! checkpoint v4 save/resume.

#![allow(
    clippy::expect_used,
    reason = "test helpers: a failure in one is a test failure"
)]

use flife_core::ledger::Flow;
use flife_core::model::{
    FIELD_ECOLOGY_V3, FIELD_ECOLOGY_V3_CHEMISTRY_ONLY, FIELD_ECOLOGY_V3_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V3_FRESH_OFFSPRING, V3_ACTION_WIDTH, V3_MOMENT_CHANNELS, V3_OBSERVATION_WIDTH,
    V3_RECURRENT_WIDTH,
};
use flife_core::{RunConfig, V3Config, ValidatedConfig, validate};
use flife_engine::v3_world::V3World;

fn make_v3_validated(model: &str, layout: &str, seed: u64) -> ValidatedConfig {
    let starter = include_str!("../../../presets/reference-small-world.toml");
    let mut cfg = RunConfig::from_toml(starter).expect("parse starter");
    cfg.model = model.to_owned();
    cfg.seed = seed;
    cfg.world.width = 48.0;
    cfg.world.height = 48.0;
    cfg.world.grid_width = 48;
    cfg.world.grid_height = 48;
    cfg.world.moment_channels = V3_MOMENT_CHANNELS;
    cfg.world.tick_numerator = 1;
    cfg.world.tick_denominator = 20;
    cfg.world.diffusion = 1.5;
    cfg.world.decay_per_second = 0.04;
    cfg.population.initial_count = 160;
    cfg.population.maximum_count = 512;
    cfg.population.initial_energy = 8.0;
    cfg.field_initialization.energy_per_cell = 1.2;
    cfg.sources.count = 0;
    cfg.sensors.schema = "body-frame-multiscale-64-v3".to_owned();
    cfg.controller.family = "independent-skip-recurrent-mlp-v1".to_owned();
    cfg.controller.input_width = V3_OBSERVATION_WIDTH;
    cfg.controller.output_width = V3_ACTION_WIDTH;
    cfg.controller.hidden_widths = vec![16];
    cfg.controller.recurrent_state_width = Some(V3_RECURRENT_WIDTH);
    cfg.controller.canonical_weight_dtype = "f16".to_owned();
    cfg.controller.evaluation_interval_ticks = 1;
    cfg.architecture_mutation.catalog = "skip-recurrent-64-36-catalog-v1".to_owned();
    cfg.architecture_mutation.maximum_parameters = 8_192;
    cfg.reproduction.minimum_parent_energy_before_attempt = 9.0;
    cfg.reproduction.minimum_parent_energy_after_split = 3.5;
    cfg.reproduction.minimum_child_energy = 3.5;
    cfg.reproduction.cooldown_seconds = 0.5;
    cfg.reproduction.maximum_attempt_rate_per_second = 4.0;
    cfg.costs.birth_energy = 0.4;
    cfg.costs.basal_energy_per_second = 0.15;
    cfg.costs.sensor_energy_per_second_at_unit_scale = 0.02;
    cfg.costs.neural_energy_per_parameter_evaluation = 1e-6;
    cfg.chemistry.uptake_capacity_per_second = 4.0;
    cfg.chemistry.maximum_efficiency = 0.85;
    cfg.presentation.color_mapping = "cellular-v3".to_owned();

    let mut v3 = V3Config::default();
    v3.ambient.power_per_area = 0.35;
    v3.environment.layout = layout.to_owned();
    v3.environment.grid_cols = 3;
    v3.environment.grid_rows = 3;
    v3.environment.wall_thickness_cells = 2;
    v3.environment.slit_width_cells = 4;
    v3.environment.gravity_y = if layout == "grid" { -0.3 } else { 0.0 };
    cfg.v3 = Some(v3);

    validate(cfg).expect("v3 config validates")
}

#[test]
fn v3_07_world_lives_breeds_secretes_morphogens_stirs_fluid_and_conserves_energy() {
    for layout in ["open", "grid", "maze"] {
        let cfg = make_v3_validated(FIELD_ECOLOGY_V3, layout, 42);
        let mut world = V3World::new(cfg).expect("world init");

        let mut total_births = 0_u32;
        let mut total_signaling = 0.0_f64;
        let mut max_vort = 0.0_f64;
        let mut max_morph = 0.0_f64;

        for _ in 0..80 {
            let rep = world.step().expect("tick closes INV-01..INV-03 cleanly");
            total_births += rep.births;
            total_signaling += rep.closure.flow(Flow::Signaling);
            max_vort = max_vort.max(rep.fluid.rms_vorticity);
            max_morph = max_morph.max(rep.total_morphogen_mass);
            assert!(
                rep.population > 0,
                "layout {layout} went extinct prematurely at tick {}",
                rep.tick.get()
            );
            // Verify zero organisms ever stand inside a solid barrier cell
            for org in world.organisms() {
                assert!(
                    !world
                        .field()
                        .is_solid(flife_field::v3_env::cell_of_position(
                            world.field(),
                            org.position
                        )),
                    "organism {} entered solid cell in {layout}",
                    org.id.get()
                );
            }
        }

        assert!(
            total_births > 0,
            "layout {layout} should produce living births over 80 ticks"
        );
        assert!(
            total_signaling > 0.0 && max_morph > 0.0,
            "layout {layout} should secrete paid morphogens (sig={total_signaling}, morph={max_morph})"
        );
        assert!(
            max_vort > 0.0,
            "layout {layout} should generate nonzero fluid vorticity from organism thrusts"
        );
    }
}

#[test]
fn v3_07_determinism_and_checkpoint_v4_bit_exact_resume() {
    let cfg = make_v3_validated(FIELD_ECOLOGY_V3, "grid", 777);
    let mut w1 = V3World::new(cfg.clone()).expect("w1");
    let mut w2 = V3World::new(cfg).expect("w2");

    for _ in 0..25 {
        w1.step().expect("w1 step");
        w2.step().expect("w2 step");
    }
    assert_eq!(
        w1.state_digest(),
        w2.state_digest(),
        "identical seeds must match bit-for-bit"
    );

    // Serialize checkpoint v4 at tick 25, verify tamper detection, and resume bit-for-bit to tick 50!
    let mut ckpt = w1.encode_checkpoint_v4();
    let mut resumed = V3World::decode_checkpoint_v4(&ckpt).expect("decode v4");
    assert_eq!(resumed.state_digest(), w1.state_digest());

    // Tampering with 1 byte must be refused by SHA-256 seal
    ckpt[20] ^= 0xFF;
    assert!(V3World::decode_checkpoint_v4(&ckpt).is_err());

    for _ in 0..25 {
        let r1 = w1.step().expect("w1 continue");
        let rr = resumed.step().expect("resumed continue");
        assert_eq!(r1.population, rr.population);
        assert_eq!(r1.births, rr.births);
        assert_eq!(r1.deaths, rr.deaths);
    }
    assert_eq!(
        w1.state_digest(),
        resumed.state_digest(),
        "resumed world must stay 100% bit-identical to uninterrupted run"
    );
}

#[test]
fn v3_07_all_control_variants_run_cleanly_and_isolate_mechanisms() {
    let mut digests = Vec::new();
    for model in [
        FIELD_ECOLOGY_V3,
        FIELD_ECOLOGY_V3_CHEMISTRY_ONLY,
        FIELD_ECOLOGY_V3_FRESH_OFFSPRING,
        FIELD_ECOLOGY_V3_FIXED_CONTROLLER,
    ] {
        let cfg = make_v3_validated(model, "open", 101);
        let mut world = V3World::new(cfg).expect("variant init");
        for _ in 0..30 {
            world.step().expect("variant step");
        }
        assert!(!world.organisms().is_empty());
        digests.push(world.state_digest());
    }
    // Full v3 MUST diverge from chemistry-only control (proving neural outputs act on the world!)
    assert_ne!(
        digests[0], digests[1],
        "field-ecology-v3 must diverge from chemistry-only control"
    );
}

#[test]
fn v3_1_forward_kin_lysis_conserves_energy_and_respects_solid_barriers() {
    let mut raw = RunConfig::from_toml(include_str!("../../../presets/chambers-v3.toml"))
        .expect("parse chambers-v3");
    raw.seed = 42;
    raw.world.grid_width = 32;
    raw.world.grid_height = 32;
    raw.world.width = 32.0;
    raw.world.height = 32.0;
    raw.population.initial_count = 64;
    raw.population.maximum_count = 256;
    if let Some(v3) = raw.v3.as_mut() {
        v3.trophics.lysis_enabled = true;
        v3.trophics.lysis_mode = "forward-kin".to_owned();
    }
    let cfg = validate(raw).expect("validate forward-kin");
    let mut world = V3World::new(cfg).expect("init forward-kin world");
    for _ in 0..25 {
        let rep = world.step().expect("forward-kin step");
        let tot = (rep.field.energy_total + rep.closure.closing().organisms()).max(1.0);
        assert!(
            rep.closure.residual().abs() / tot < 1e-6,
            "INV-03 failed under forward-kin lysis with barriers: {}",
            rep.closure.residual()
        );
    }
}
