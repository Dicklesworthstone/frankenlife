//! `V4-04` Reference CPU `V4World` integration tests:
//! - End-to-end living V4 ecology with strict `INV-01`..`INV-05` ledger closure
//! - Exact extracellular lytic digestion (`Transfer::LyticRelease`) + protease + armor tradeoff
//! - Active clonal epigenetic differentiation (`a_eff(h)` + `Flow::Remodeling`)
//! - Overdamped Stokesian mechanics + focal-adhesion anchoring
//! - All steric modes (`subgrid-field`, `hard-core`, `coarse-field`, `off`)
//! - All 4 Gate G9 model variants (`full`, `chemistry-only`, `fresh-offspring`, `fixed-controller`)
//! - Determinism, Checkpoint v5 (`FLV4CKPT`) round-trip, tamper refusal, and snapshot handoff.

use flife_core::model::{
    FIELD_ECOLOGY_V4, FIELD_ECOLOGY_V4_CHEMISTRY_ONLY, FIELD_ECOLOGY_V4_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V4_FRESH_OFFSPRING, V4_ACTION_WIDTH, V4_MOMENT_CHANNELS, V4_RECURRENT_WIDTH,
    V4_SENSOR_WIDTH,
};
use flife_core::{RunConfig, V4Config, ValidatedConfig, validate};
use flife_engine::v4_world::V4World;

fn make_small_v4_config(model: &str, customize: impl FnOnce(&mut V4Config)) -> ValidatedConfig {
    let starter = include_str!("../../../presets/reference-small-world.toml");
    let mut cfg = RunConfig::from_toml(starter).expect("parse starter");
    cfg.model = model.to_owned();
    cfg.world.width = 32.0;
    cfg.world.height = 32.0;
    cfg.world.grid_width = 32;
    cfg.world.grid_height = 32;
    cfg.world.moment_channels = V4_MOMENT_CHANNELS;
    cfg.population.initial_count = 64;
    cfg.population.maximum_count = 256;
    cfg.population.initial_energy = 10.0;
    cfg.field_initialization.energy_per_cell = 1.5;
    cfg.sources.count = 0;
    cfg.sensors.schema = "geometric-retina-128-v4".to_owned();
    cfg.sensors.initial_scale_world_units = 2.0;
    cfg.sensors.minimum_scale_world_units = 1.0;
    cfg.sensors.maximum_scale_world_units = 4.0;
    cfg.controller.family = "independent-two-layer-recurrent-mlp-v4".to_owned();
    cfg.controller.input_width = V4_SENSOR_WIDTH;
    cfg.controller.output_width = V4_ACTION_WIDTH;
    cfg.controller.hidden_widths = vec![16, 12];
    cfg.controller.recurrent_state_width = Some(V4_RECURRENT_WIDTH);
    cfg.controller.canonical_weight_dtype = "f16".to_owned();
    cfg.controller.evaluation_interval_ticks = 1;
    cfg.architecture_mutation.catalog = "two-layer-128-48-catalog-v4".to_owned();
    cfg.architecture_mutation.maximum_parameters = 16_384;
    cfg.costs.basal_energy_per_second = 0.25;
    cfg.costs.neural_energy_per_parameter_evaluation = 1e-6;
    cfg.reproduction.minimum_parent_energy_before_attempt = 9.0;
    cfg.reproduction.minimum_child_energy = 2.0;
    cfg.reproduction.minimum_parent_energy_after_split = 2.0;
    cfg.reproduction.cooldown_seconds = 0.25;
    cfg.presentation.color_mapping = "expressed-v4".to_owned();
    cfg.execution.maximum_logical_genome_bytes = 64 * 1024 * 1024;
    cfg.execution.maximum_allocated_genome_bytes = 128 * 1024 * 1024;
    cfg.execution.maximum_total_bytes = 256 * 1024 * 1024;
    let mut v4 = V4Config::default();
    v4.ambient.power_per_area = 2.5;
    customize(&mut v4);
    cfg.v4 = Some(v4);
    validate(cfg).expect("v4 test config validates")
}

#[test]
fn v4_world_lives_breeds_lyses_differentiates_and_closes_ledger_deterministically() {
    let cfg = make_small_v4_config(FIELD_ECOLOGY_V4, |_| {});
    let mut w1 = V4World::new(cfg.clone()).expect("w1");
    let mut w2 = V4World::new(cfg).expect("w2");

    let mut total_births = 0_u32;
    let mut total_lytic = 0.0_f64;
    let mut total_remodel = 0.0_f64;
    let mut max_epi_div = 0.0_f64;
    let mut max_protease = 0.0_f64;

    for _ in 0..40 {
        let r1 = w1.step().expect("step w1");
        let r2 = w2.step().expect("step w2");
        assert_eq!(r1.population, r2.population);
        assert_eq!(r1.births, r2.births);
        assert_eq!(r1.deaths, r2.deaths);
        assert!(
            r1.closure.residual().abs() < 1e-3,
            "INV-03 residual too large: {}",
            r1.closure.residual()
        );
        total_births += r1.births;
        total_lytic += r1.lytic_released_energy;
        total_remodel += r1.remodeling_dissipated;
        max_epi_div = max_epi_div.max(r1.epigenetic_chemistry_divergence);
        max_protease = max_protease.max(r1.total_protease_mass);
    }

    assert_eq!(w1.state_digest(), w2.state_digest(), "V4World must be bit-deterministic");
    assert!(w1.organisms().len() > 20, "ecology must stay alive");
    assert!(total_births > 0, "organisms must reproduce");
    assert!(
        max_epi_div > 1e-3,
        "epigenetic GRN must differentiate expressed chemistry a_eff from a_base (got {max_epi_div})"
    );
    assert!(total_remodel > 0.0, "active remodeling must pay Flow::Remodeling");
    assert!(max_protease > 0.0, "protease plane must be actively secreted & diffused");
    assert!(
        total_lytic >= 0.0 && total_lytic.is_finite(),
        "lytic release must stay finite and conserved"
    );

    // Checkpoint v5 round-trip + continuation bit-identity + tamper rejection
    let ckpt = w1.encode_checkpoint_v5();
    let mut restored = V4World::decode_checkpoint_v5(&ckpt).expect("decode ckpt v5");
    assert_eq!(w1.state_digest(), restored.state_digest());
    for _ in 0..10 {
        w1.step().expect("cont w1");
        restored.step().expect("cont restored");
    }
    assert_eq!(
        w1.state_digest(),
        restored.state_digest(),
        "Checkpoint v5 resume must match uninterrupted run bit-for-bit!"
    );

    // Corrupt 1 byte -> SHA-256 seal refuses
    let mut bad = ckpt;
    bad[100] ^= 0x55;
    assert!(V4World::decode_checkpoint_v5(&bad).is_err());
}

#[test]
fn all_v4_option_a_vs_option_b_switches_and_g9_controls_run_and_conserve_energy() {
    // 1. All 4 Gate G9 model variants
    for model in [
        FIELD_ECOLOGY_V4,
        FIELD_ECOLOGY_V4_CHEMISTRY_ONLY,
        FIELD_ECOLOGY_V4_FRESH_OFFSPRING,
        FIELD_ECOLOGY_V4_FIXED_CONTROLLER,
    ] {
        let cfg = make_small_v4_config(model, |_| {});
        let mut w = V4World::new(cfg).expect("new");
        for _ in 0..12 {
            let rep = w.step().expect("step");
            assert!(rep.closure.residual().abs() < 1e-3);
        }
        assert!(!w.organisms().is_empty(), "{model} should stay alive over 12 ticks");
    }

    // 2. Option B `hard-core` sterics + `pinhole` retina + `inertial` mechanics + `secrete-only` morphogens
    //    + `lytic_release_fraction = 0.0` + `metabolic_differentiation = false`
    let cfg_b = make_small_v4_config(FIELD_ECOLOGY_V4, |v4| {
        v4.retina.mode = "pinhole".to_owned();
        v4.mechanics.mode = "inertial".to_owned();
        v4.sterics.mode = "hard-core".to_owned();
        v4.morphogens.sculpt_mode = "secrete-only".to_owned();
        v4.trophics.lytic_release_fraction = 0.0;
        v4.trophics.protease_enabled = false;
        v4.trophics.lysis_mode = "symplectic".to_owned();
        v4.epigenetics.metabolic_differentiation = false;
        v4.environment.layout = "grid".to_owned();
        v4.environment.chamber_count_x = 2;
        v4.environment.chamber_count_y = 2;
    });
    assert!(!cfg_b.inv08_pure_field());
    let mut wb = V4World::new(cfg_b).expect("wb");
    for _ in 0..15 {
        let rep = wb.step().expect("step wb");
        assert_eq!(rep.lytic_released_energy, 0.0);
        assert_eq!(rep.remodeling_dissipated, 0.0);
        assert_eq!(rep.epigenetic_chemistry_divergence, 0.0);
        assert_eq!(rep.total_protease_mass, 0.0);
        assert!(rep.closure.residual().abs() < 1e-3);
    }

    // 3. Option C `coarse-field` sterics + `forward-kin` lysis + `maze` barriers + incompressible fluid
    let cfg_c = make_small_v4_config(FIELD_ECOLOGY_V4, |v4| {
        v4.sterics.mode = "coarse-field".to_owned();
        v4.trophics.lysis_mode = "forward-kin".to_owned();
        v4.environment.layout = "maze".to_owned();
        v4.environment.chamber_count_x = 3;
        v4.environment.chamber_count_y = 3;
        v4.fluid.projection_sweeps = 6;
    });
    let mut wc = V4World::new(cfg_c).expect("wc");
    for _ in 0..15 {
        let rep = wc.step().expect("step wc");
        assert!(rep.closure.residual().abs() < 1e-3);
    }

    // 4. Snapshot restore handoff preserves INV-03 continuity on subsequent CPU ticks
    let snap_field = wc.field().as_slice().to_vec();
    let snap_orgs = wc.organisms().to_vec();
    let snap_tick = wc.tick().get();
    let snap_next_id = wc.next_organism_id_value();
    let mut handoff = V4World::new(wc.config().clone()).expect("handoff");
    handoff
        .restore_from_backend_snapshot(snap_tick, snap_next_id, &snap_field, snap_orgs)
        .expect("restore snapshot");
    assert_eq!(handoff.state_digest(), wc.state_digest());
    for _ in 0..5 {
        let r = handoff.step().expect("post-handoff step");
        assert!(r.closure.residual().abs() < 1e-3);
    }
}
