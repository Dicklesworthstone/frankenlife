//! Biophysical correctness, conservation (`INV-01`..`INV-07`, `INV-11`),
//! Newton's 3rd law, gap-junction conduction, contact predation + armor
//! shielding, and Checkpoint v6 tests for `field-ecology-v4`.

#![allow(
    clippy::expect_used,
    reason = "test helpers: a failure in one is a test failure"
)]

use flife_core::clock::Tick;
use flife_core::ids::{LineageId, OrganismId};
use flife_core::model::{
    FIELD_ECOLOGY_V4, FIELD_ECOLOGY_V4_CHEMISTRY_ONLY, V4_ACTION_WIDTH, V4_MOMENT_CHANNELS,
    V4_RECURRENT_WIDTH, V4_SENSOR_WIDTH,
};
use flife_core::{RunConfig, V4Config, ValidatedConfig, validate};
use flife_engine::v4_world::{V4Organism, V4World, founder_v4_genome};

const STARTER: &str = include_str!("../../../presets/reference-small-world.toml");

fn make_v4_validated(
    model: &str,
    grid: u32,
    world_sz: f64,
    pop: u32,
    customize: impl FnOnce(&mut V4Config),
) -> ValidatedConfig {
    let mut cfg = RunConfig::from_toml(STARTER).expect("starter");
    cfg.model = model.to_owned();
    cfg.seed = 4242;
    cfg.world.width = world_sz;
    cfg.world.height = world_sz;
    cfg.world.grid_width = grid;
    cfg.world.grid_height = grid;
    cfg.world.tick_numerator = 1;
    cfg.world.tick_denominator = 32;
    cfg.world.moment_channels = V4_MOMENT_CHANNELS;
    cfg.world.diffusion = 0.4;
    cfg.world.decay_per_second = 0.04;
    cfg.population.initial_count = pop;
    cfg.population.maximum_count = pop.max(64) * 4;
    cfg.population.initial_energy = 6.0;
    cfg.field_initialization.energy_per_cell = 1.5;
    cfg.sensors.schema = "contact-quadrant-28-v4".to_owned();
    let cell_w = (world_sz / f64::from(grid)).max(1.0);
    cfg.sensors.minimum_scale_world_units = cell_w;
    cfg.sensors.initial_scale_world_units = cell_w;
    cfg.controller.family = "independent-cellular-recurrent-mlp-v4".to_owned();
    cfg.controller.input_width = V4_SENSOR_WIDTH;
    cfg.controller.output_width = V4_ACTION_WIDTH;
    cfg.controller.hidden_widths = vec![16];
    cfg.controller.recurrent_state_width = Some(V4_RECURRENT_WIDTH);
    cfg.architecture_mutation.enabled = false;
    cfg.architecture_mutation.catalog = "cellular-28-16-catalog-v4".to_owned();
    cfg.architecture_mutation.maximum_parameters = 2048;
    cfg.presentation.color_mapping = "expressed-v4".to_owned();
    cfg.reproduction.minimum_parent_energy_before_attempt = 5.0;
    cfg.reproduction.minimum_child_energy = 1.5;
    cfg.reproduction.minimum_parent_energy_after_split = 1.5;
    cfg.reproduction.cooldown_seconds = 0.2;
    let mut v4 = V4Config::default();
    v4.ambient.bloom_count = 4;
    v4.ambient.bloom_radius = 6.0;
    v4.ambient.bloom_speed = 1.2;
    v4.ambient.power_per_area = 0.85;
    customize(&mut v4);
    cfg.v4 = Some(v4);
    validate(cfg).expect("validate v4")
}

#[test]
fn multicellular_v4_conservation_adhesion_gap_predation_births_and_determinism() {
    let val_a = make_v4_validated(FIELD_ECOLOGY_V4, 32, 32.0, 192, |_| {});
    let val_b = make_v4_validated(FIELD_ECOLOGY_V4, 32, 32.0, 192, |_| {});
    let mut wa = V4World::new(val_a).expect("world a");
    let mut wb = V4World::new(val_b).expect("world b");

    let mut total_births = 0_u64;
    let mut total_gap = 0.0_f64;
    let mut total_pred = 0.0_f64;
    let mut max_residual = 0.0_f64;

    for _ in 0..35 {
        let ma = wa.step().expect("step a");
        let mb = wb.step().expect("step b");
        assert_eq!(ma.population, mb.population);
        assert_eq!(ma.births, mb.births);
        assert_eq!(ma.deaths, mb.deaths);
        total_births += ma.births;
        total_gap += ma.gap_energy_flow;
        total_pred += ma.predation_energy_flow;
        max_residual = max_residual.max(ma.ledger_residual);
        assert!(
            ma.ledger_residual < 1e-3,
            "INV-03 ledger residual too large: {}",
            ma.ledger_residual
        );
    }

    assert_eq!(
        wa.state_digest(),
        wb.state_digest(),
        "INV-11 deterministic replay must be bit-identical"
    );
    assert!(total_births > 0, "expected active mitosis births, got 0");
    assert!(total_gap > 0.0, "expected active gap-junction ATP flow");
    assert!(total_pred > 0.0, "expected active contact predation flow");
    assert!(
        wa.last_metrics().mean_contacts > 0.3,
        "expected adhesive cellular clustering, got mean_contacts={}",
        wa.last_metrics().mean_contacts
    );
}

#[test]
fn newtons_third_law_momentum_conservation_across_adhesion_contraction_shear_and_viscosity() {
    let val = make_v4_validated(FIELD_ECOLOGY_V4_CHEMISTRY_ONLY, 16, 32.0, 2, |v4| {
        v4.ambient.enabled = false;
        v4.gap_junctions.enabled = false;
        v4.trophics.predation_enabled = false;
        v4.epigenetics.enabled = false;
        v4.morphogens.enabled = false;
        v4.mechanics.drag_per_second = 0.0;
        v4.mechanics.active_work_cost = 0.0;
        v4.adhesion.stiffness = 20.0;
        v4.mechanics.contractile_gain = 12.0;
        v4.mechanics.shear_crawl_gain = 10.0;
        v4.mechanics.viscous_coupling = 5.0;
    });
    let mut world = V4World::new(val).expect("world");
    // Zero field so uptake is zero
    world.field_mut().raw_planes_mut().fill(0.0);

    let shape = world.shape();
    let v4 = world.v4_config().clone();
    let mut g1 = founder_v4_genome(42, OrganismId::new(1), shape, &v4).expect("g1");
    g1.base_chem = [1.0, 0.0, 0.0, 0.0];
    g1.hetero_affinity = 0.0;
    g1.base_adhesion = 0.9;
    let g2 = g1.clone();

    let o1 = V4Organism {
        id: OrganismId::new(1),
        lineage: LineageId::new(1),
        position: [15.2, 16.0],
        velocity: [0.6, -0.4],
        heading: 0.4,
        energy: 10.0,
        prev_energy: 10.0,
        age_ticks: 0,
        cooldown_until: Tick::new(999),
        recurrent: [0.0; 4],
        expressed_chem: [1.0, 0.0, 0.0, 0.0],
        adhesion: 0.9,
        contractile: 0.7,
        shear_crawl: 0.8,
        armor: 0.0,
        bite: 0.0,
        polarity_strength: 0.6,
        wedge: 0.15,
        contact_count: 0.0,
        genome: g1,
    };
    let o2 = V4Organism {
        id: OrganismId::new(2),
        lineage: LineageId::new(1),
        position: [16.8, 16.0], // distance = 1.6 in [d0=1.0, R_adh=2.2]
        velocity: [-0.6, 0.4],  // exact zero total momentum!
        heading: 0.9,
        energy: 10.0,
        prev_energy: 10.0,
        age_ticks: 0,
        cooldown_until: Tick::new(999),
        recurrent: [0.0; 4],
        expressed_chem: [1.0, 0.0, 0.0, 0.0],
        adhesion: 0.9,
        contractile: -0.3,
        shear_crawl: -0.5,
        armor: 0.0,
        bite: 0.0,
        polarity_strength: 0.6,
        wedge: 0.15,
        contact_count: 0.0,
        genome: g2,
    };
    world
        .replace_state(Tick::new(0), 3, vec![o1, o2])
        .expect("replace");

    let d_before = (world.organisms()[1].position[0] - world.organisms()[0].position[0]).abs();
    world.step().expect("step");
    let orgs = world.organisms();
    assert_eq!(orgs.len(), 2);
    let px_tot = orgs[0].velocity[0] + orgs[1].velocity[0];
    let py_tot = orgs[0].velocity[1] + orgs[1].velocity[1];
    assert!(
        px_tot.abs() < 1e-10 && py_tot.abs() < 1e-10,
        "Newton's 3rd law violated: net momentum = ({px_tot:.3e}, {py_tot:.3e})"
    );
    let d_after = (orgs[1].position[0] - orgs[0].position[0]).abs();
    assert!(
        d_after < d_before,
        "adhesion + contraction must pull pair closer: before={d_before}, after={d_after}"
    );
}

#[test]
fn gap_junctions_conduct_atp_and_armor_shields_against_contact_predation() {
    // Part A: Gap-junction ATP conduction from rich cell to starved bonded kin
    let val_gap = make_v4_validated(FIELD_ECOLOGY_V4_CHEMISTRY_ONLY, 16, 32.0, 2, |v4| {
        v4.ambient.enabled = false;
        v4.trophics.predation_enabled = false;
        v4.epigenetics.enabled = false;
        v4.morphogens.enabled = false;
        v4.gap_junctions.enabled = true;
        v4.gap_junctions.conductance_per_second = 8.0;
        v4.gap_junctions.conduction_loss_fraction = 0.05;
    });
    let mut w_gap = V4World::new(val_gap).expect("gap world");
    w_gap.field_mut().raw_planes_mut().fill(0.0);
    let shape = w_gap.shape();
    let v4 = w_gap.v4_config().clone();
    let mut g = founder_v4_genome(7, OrganismId::new(1), shape, &v4).expect("g");
    g.base_chem = [1.0, 0.0, 0.0, 0.0];
    g.base_adhesion = 0.95;

    let donor = V4Organism {
        id: OrganismId::new(1),
        lineage: LineageId::new(1),
        position: [15.5, 16.0],
        velocity: [0.0, 0.0],
        heading: 0.0,
        energy: 9.0,
        prev_energy: 9.0,
        age_ticks: 0,
        cooldown_until: Tick::new(999),
        recurrent: [0.0; 4],
        expressed_chem: [1.0, 0.0, 0.0, 0.0],
        adhesion: 0.95,
        contractile: 0.0,
        shear_crawl: 0.0,
        armor: 0.0,
        bite: 0.0,
        polarity_strength: 0.0,
        wedge: 0.0,
        contact_count: 0.0,
        genome: g.clone(),
    };
    let mut receiver = donor.clone();
    receiver.id = OrganismId::new(2);
    receiver.position = [16.7, 16.0];
    receiver.energy = 1.0;
    receiver.prev_energy = 1.0;
    w_gap
        .replace_state(Tick::new(0), 3, vec![donor.clone(), receiver.clone()])
        .expect("r");
    let m_gap = w_gap.step().expect("step gap");
    assert!(
        m_gap.gap_energy_flow > 0.1,
        "expected ATP transfer via gap junction"
    );
    assert!(
        w_gap.organisms()[1].energy > 1.1,
        "starved bonded neighbor must gain ATP via gap junction, got {}",
        w_gap.organisms()[1].energy
    );
    assert!(m_gap.ledger_residual < 1e-6);

    // Part B: Contact predation extracts energy from naked non-kin, blocked by armor, zero on kin
    let run_pred_case = |prey_chem: [f32; 4], prey_armor: f32| -> (f64, f64) {
        let val = make_v4_validated(FIELD_ECOLOGY_V4_CHEMISTRY_ONLY, 16, 32.0, 2, |v4| {
            v4.ambient.enabled = false;
            v4.gap_junctions.enabled = false;
            v4.adhesion.enabled = false;
            v4.epigenetics.enabled = false;
            v4.morphogens.enabled = false;
            v4.trophics.predation_enabled = true;
            v4.trophics.bite_rate_per_second = 12.0;
            v4.trophics.armor_damage_reduction = 0.88;
        });
        let mut w = V4World::new(val).expect("w");
        w.field_mut().raw_planes_mut().fill(0.0);
        let mut pred = donor.clone();
        pred.position = [15.6, 16.0];
        pred.energy = 4.0;
        pred.bite = 1.0;
        pred.armor = 0.0;
        let mut prey = donor.clone();
        prey.id = OrganismId::new(2);
        prey.lineage = LineageId::new(2);
        prey.position = [16.4, 16.0]; // d = 0.8 < R_bite = 1.45
        prey.energy = 5.0;
        prey.bite = 0.0;
        prey.armor = prey_armor;
        prey.expressed_chem = prey_chem;
        prey.genome.base_chem = prey_chem;
        w.replace_state(Tick::new(0), 3, vec![pred, prey])
            .expect("rep");
        let m = w.step().expect("step");
        assert!(
            m.ledger_residual < 1e-5,
            "predation ledger residual {}",
            m.ledger_residual
        );
        (m.predation_energy_flow, w.organisms()[0].energy - 4.0)
    };

    let (flow_naked, gain_naked) = run_pred_case([-1.0, 0.0, 0.0, 0.0], 0.0);
    let (flow_armored, _gain_armored) = run_pred_case([-1.0, 0.0, 0.0, 0.0], 1.0);
    let (flow_kin, _gain_kin) = run_pred_case([1.0, 0.0, 0.0, 0.0], 0.0);

    assert!(
        flow_naked > 0.05 && gain_naked > 0.03,
        "predator must gain energy from naked non-kin: flow_naked={flow_naked}, gain_naked={gain_naked}"
    );
    assert!(
        flow_armored < flow_naked * 0.20,
        "full armor must block >=80% of contact predation: naked={flow_naked}, armored={flow_armored}"
    );
    assert!(
        flow_kin == 0.0,
        "clonal kin must never be cannibalized: kin flow={flow_kin}"
    );
}

#[test]
fn checkpoint_v6_roundtrip_and_corrupt_payload_rejection_and_barrier_budding() {
    let val = make_v4_validated(FIELD_ECOLOGY_V4, 32, 32.0, 64, |v4| {
        v4.environment.enabled = true;
        v4.environment.layout = "chambers".to_owned();
        v4.environment.chamber_count_x = 2;
        v4.environment.chamber_count_y = 2;
        v4.environment.wall_thickness_cells = 1;
        v4.environment.slit_width_cells = 4;
    });
    let mut world = V4World::new(val).expect("world");
    for _ in 0..15 {
        world.step().expect("step");
        for o in world.organisms() {
            assert!(
                !world.field().is_solid_position(o.position),
                "organism {} tunneled into solid barrier at {:?}",
                o.id.get(),
                o.position
            );
        }
    }

    let bytes = world.encode_checkpoint_v6();
    let mut restored = V4World::decode_checkpoint_v6(&bytes).expect("decode v6");
    assert_eq!(world.state_digest(), restored.state_digest());

    // Continue stepping both: must remain bit-identical
    for _ in 0..5 {
        world.step().expect("step orig");
        restored.step().expect("step restored");
    }
    assert_eq!(world.state_digest(), restored.state_digest());

    // Corrupt header n_orgs -> must be rejected cleanly without OOM
    let mut bad_count = bytes.clone();
    bad_count[44..48].copy_from_slice(&999_999_u32.to_le_bytes());
    assert!(V4World::decode_checkpoint_v6(&bad_count).is_err());

    // Truncated payload -> must be rejected
    assert!(V4World::decode_checkpoint_v6(&bytes[..bytes.len() - 4]).is_err());
}
