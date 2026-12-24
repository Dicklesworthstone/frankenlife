//! Integration tests for `flife_field::v4` (8-plane 4-channel conserved chemical
//! field, 2-channel scent morphogens, impermeable barriers, and drifting blooms).

use flife_core::clock::{Tick, TimeStep};
use flife_core::model::{
    FIELD_ECOLOGY_V4, V4_ACTION_WIDTH, V4_MOMENT_CHANNELS, V4_RECURRENT_WIDTH, V4_SENSOR_WIDTH,
};
use flife_core::{RunConfig, V4Config, ValidatedConfig, validate};
use flife_field::footprint::BufferLimits;
use flife_field::invariants::ConeTolerance;
use flife_field::v4::{V4_PLANES, V4FieldState};

const STARTER: &str = include_str!("../../../presets/reference-small-world.toml");

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn make_validated(chambers: bool, blooms: u32) -> ValidatedConfig {
    let mut cfg = RunConfig::from_toml(STARTER).expect("starter");
    cfg.model = FIELD_ECOLOGY_V4.to_owned();
    cfg.world.width = 64.0;
    cfg.world.height = 64.0;
    cfg.world.grid_width = 32;
    cfg.world.grid_height = 32;
    cfg.world.moment_channels = V4_MOMENT_CHANNELS;
    cfg.sensors.schema = "contact-quadrant-28-v4".to_owned();
    cfg.sensors.minimum_scale_world_units = 2.0;
    cfg.sensors.initial_scale_world_units = 2.0;
    cfg.controller.family = "independent-cellular-recurrent-mlp-v4".to_owned();
    cfg.controller.input_width = V4_SENSOR_WIDTH;
    cfg.controller.output_width = V4_ACTION_WIDTH;
    cfg.controller.hidden_widths = vec![16];
    cfg.controller.recurrent_state_width = Some(V4_RECURRENT_WIDTH);
    cfg.architecture_mutation.enabled = false;
    cfg.architecture_mutation.catalog = "cellular-28-16-catalog-v4".to_owned();
    cfg.architecture_mutation.maximum_parameters = 2048;
    cfg.presentation.color_mapping = "expressed-v4".to_owned();
    let mut v4 = V4Config::default();
    v4.ambient.bloom_count = blooms;
    v4.ambient.bloom_radius = 6.0;
    v4.ambient.bloom_speed = 2.0;
    v4.ambient.canopy_shading = 0.0;
    if chambers {
        v4.environment.enabled = true;
        v4.environment.layout = "chambers".to_owned();
        v4.environment.chamber_count_x = 2;
        v4.environment.chamber_count_y = 2;
        v4.environment.wall_thickness_cells = 1;
        v4.environment.slit_width_cells = 4;
    }
    cfg.v4 = Some(v4);
    validate(cfg).expect("validate v4")
}

#[test]
fn v4_field_eight_planes_drifting_blooms_and_barriers_preserve_invariants() {
    let val = make_validated(true, 4);
    let cfg = val.config();
    let v4 = cfg.v4.as_ref().expect("v4");
    let dt = TimeStep::new(1, 32).expect("dt");
    let mut field = V4FieldState::from_validated(&val, BufferLimits::host()).expect("field");
    assert_eq!(field.raw_planes().len(), V4_PLANES * field.cell_count());
    assert!(field.open_cell_count() < field.cell_count());
    assert!(field.is_solid_position([0.5, 0.5]));
    assert!(!field.is_solid_position([16.0, 16.0]));

    let zeros = vec![0.0_f32; field.cell_count()];
    for step in 0..10_u64 {
        let e0 = field.conserved_energy_total();
        let inj = field.inject_ambient_blooms(Tick::new(step), dt, &v4.ambient, &zeros);
        let e1 = field.conserved_energy_total();
        assert!(((e1 - e0) - inj).abs() < 1e-3);

        let dep = field.deposit_conserved_cic([16.0, 16.0], 0.5, &[0.5, 0.5, 0.5, 0.5]);
        assert!((dep - 0.5).abs() < 1e-3);
        field.deposit_morphogen_cic(0, [16.0, 16.0], 0.3);

        let dec = field
            .step_transport(dt, 0.5, 0.04, &v4.morphogens)
            .expect("transport");
        let e2 = field.conserved_energy_total();
        assert!(((e1 + dep - e2) - dec).abs() < 1e-3);
        field
            .check_invariants(ConeTolerance::new(1e-5, 1e-5).expect("tol"))
            .expect("INV-01/INV-02");
    }
    assert!(field.total_morphogen_mass() > 0.0);
}
