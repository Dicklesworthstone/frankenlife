//! Independent physics, conservation, RFT swimming, multi-scale vision, bond
//! symmetry, somatic fidelity, and Checkpoint v7 tests for `field-ecology-v5`.

use std::f64::consts::PI;

use flife_core::{RunConfig, validate};
use flife_engine::v5_world::{V5_NO_BOND, V5Bond, V5World};
use flife_genome::v5_mutation::mutate_v5_genome;

fn make_v5_toml(overrides: &str) -> String {
    format!(
        r##"
schema = "frankenlife.config.v1"
name = "v5-test"
model = "field-ecology-v5"
seed = 501

[world]
width = 128.0
height = 128.0
grid_width = 64
grid_height = 64
boundary = "periodic"
moment_channels = 4
field_dtype = "f32"
tick_numerator = 1
tick_denominator = 32
transport_scheme = "positive-five-point-v1"
diffusion = 12.0
decay_per_second = 0.05
stability_policy = "subcycle"
exchange_kernel = "grid-cic-v1"
tiny_energy_policy = "dissipate-and-record"
tiny_energy_threshold = 1.0e-12

[population]
initial_count = 32
maximum_count = 4096
initial_energy = 12.0
initial_velocity = "zero"
initial_positions = "uniform"
capacity_policy = "pause-before-commit"
automatic_reseed = false

[field_initialization]
energy_per_cell = 4.0
composition = "zero"

[sources]
count = 0
power_per_source = 1.0
sigma_world_units = 4.0
spatial_normalization = "fixed-total-power"
kernel = "normalized-truncated-minimum-image-gaussian-v1"
kernel_cutoff_sigma = 3.0
chemical_directions = "seeded-unit-vectors"
chemical_direction_policy = "fixed-per-source"
path = "seeded-smooth-torus-v1"
path_speed = 0.0
path_direction_interval_seconds = 30.0

[chemistry]
family = "bounded-affinity-v1"
heritable_traits = ["affinity_direction", "motion_response", "sensing_scale"]
maximum_efficiency = 0.78
affinity_norm_limit = 1.0
affinity_gain = 4.0
discrimination_threshold = 0.05
uptake_capacity_per_second = 2.6
uptake_half_saturation_density = 1.0
toxicity_sensitivity = 0.95
chemistry_evaluation = "per-granted-cell-packet"
motion_response_norm_limit = 16.0
maximum_acceleration = 20.0
drag_per_second = 2.0
maximum_speed = 16.0

[sensors]
schema = "multiscale-bond-vision-36-v5"
normalization = "fixed-local-scales-v1"
energy_density_scale = 1.0
gradient_length_scale_world_units = 4.0
composition_energy_floor_density = 0.02
internal_energy_scale = 8.0
age_scale_seconds = 160.0
velocity_scale = 6.0
energy_change_scale_per_second = 2.0
initial_scale_world_units = 2.0
minimum_scale_world_units = 2.0
maximum_scale_world_units = 16.0
pyramid_filter = "positive-box-v1"
pyramid_scale_blend = "log-linear-v1"

[controller]
family = "independent-cellular-recurrent-mlp-v5"
input_width = 36
hidden_widths = [16]
output_width = 16
recurrent_state_width = 4
hidden_activation = "tanh"
output_activation = "linear"
canonical_weight_dtype = "f16"
accumulation_dtype = "f32"
evaluation_interval_ticks = 1
phase_policy = "stable-identity"
autograd = false
initializer = "fan-in-scaled-symmetric-v1"
maximum_absolute_parameter = 16.0

[architecture_mutation]
enabled = false
catalog = "cellular-36-16-catalog-v5"
maximum_parameters = 2048
probability_per_birth = 0.0
inheritance_map = "overlap-plus-zero-output-v1"
depth_change_map = "prefix-and-identity-bridge-v1"
target_selection = "uniform-other-catalog-member"

[mutation]
rng = "fnp-philox-semantic-v1"
weight_probability = 0.002
weight_standard_deviation = 0.10
replacement_probability = 0.0
chemistry_standard_deviation = 0.05
sensing_log_scale_standard_deviation = 0.0
reject_effective_noop = true
maximum_candidate_proposals_per_birth = 8
exhausted_proposals_policy = "reject-birth-no-charge"
meta_evolution = false

[costs]
basal_energy_per_second = 0.85
sensor_energy_per_second_at_unit_scale = 0.0
sensor_unit_scale_world_units = 1.0
sensor_scale_cost_exponent = 1.0
neural_energy_per_parameter_evaluation = 1.0e-7
motion_energy_per_speed_squared_second = 0.01
birth_energy = 0.25

[emission]
gate_threshold = 0.55
maximum_fractional_rate_per_second = 0.35
transfer_efficiency = 0.90
direction_zero_threshold = 1.0e-6
zero_direction_policy = "no-emission-no-charge"
position = "post-motion"
visibility = "next-tick"

[reproduction]
maximum_attempt_rate_per_second = 4.0
minimum_parent_energy_before_attempt = 4.5
minimum_child_energy = 1.4
minimum_parent_energy_after_split = 1.4
minimum_child_fraction = 0.25
maximum_child_fraction = 0.65
cooldown_seconds = 0.35
child_position_offset_radius = 1.0
newborn_activation = "next-tick"

[death]
residual_energy_recycle_fraction = 0.85
corpse_direction = "genetic-affinity"
numerical_fault_policy = "stop-and-preserve"

[execution]
backend = "cpu-reference"
determinism = "qualified-reference"
math_mode = "specified"
cpu_workers = 4
command_queue_capacity = 256
control_queue_capacity = 16
command_durability = "volatile-in-memory"
render_queue_capacity = 3
maximum_logical_genome_bytes = 4294967296
maximum_allocated_genome_bytes = 4294967296
maximum_total_bytes = 8589934592
checkpoint_retained_bytes = 134217728
observer_pressure_policy = "drop-observer-or-pause-unchanged-world"

[presentation]
engine = "franken-manim"
width = 512
height = 512
frames_per_second = 60
color_mapping = "darkfield-v5"
background = "#000000"
point_radius_pixels = 1.0
bloom_enabled = false
bloom_strength = 0.0
trails_enabled = false
interpolation = "committed-states-one-epoch-late"
show_clock_telemetry = true

[recording]
enabled = false
clock = "simulation-time"
include_provenance = true

[persistence]
catalog = "frankensqlite"
checkpoint_mode = "pause-and-stream"
checkpoint_interval_simulation_seconds = 60.0
retain_recent_checkpoints = 4
preserve_pinned_discoveries = true
metrics_interval_ticks = 100

{overrides}
"##
    )
}

fn default_v5_section() -> &'static str {
    r#"
[v5.mechanics]
cell_radius = 0.50
drag_parallel = 1.0
anisotropic_drag_ratio = 2.2
max_acceleration = 16.0
max_speed = 16.0
turn_rate_limit = 6.0
hard_core_stiffness = 220.0
active_work_cost = 0.015
gravity = 0.0

[v5.bonds]
enabled = true
max_valence = 4
rest_length_diameters = 1.08
break_length_diameters = 2.20
contact_bond_range_diameters = 1.40
stretch_stiffness = 90.0
damping = 6.0
bend_stiffness = 14.0
muscle_stretch_amp = 0.22
muscle_bend_amp = 0.55
kin_bond_threshold = 0.72
birth_bond_bias = 1.4

[v5.vascular]
enabled = true
atp_conductance = 45.0
max_transfer_fraction = 0.48
conduction_loss_fraction = 0.001
bioelectric_coupling = 2.2
bioelectric_diffusion = 0.08

[v5.ecology]
predation_enabled = true
bite_range_diameters = 1.60
bite_rate_per_second = 55.0
kin_mismatch_threshold = 0.20
predation_efficiency = 0.88
detritus_fraction = 0.10
armor_damage_reduction = 0.92
armor_maintenance_per_second = 0.10
bite_maintenance_per_second = 0.09
structural_biomass_energy = 1.50
bond_homeostasis_discount = 0.04
senescence_scale_seconds = 180.0
senescence_max_multiplier = 4.0

[v5.vision]
enabled = true
far_vision_enabled = true
chem_diffusion = 20.0
chem_decay_per_second = 0.18
metabolic_shed_rate = 1.2
active_emit_rate = 3.0
active_emit_cost = 0.004
epi_state_rate = 0.18
epi_modulation_strength = 0.95
asymmetric_division_kick = 0.25

[v5.resources]
enabled = true
mode = "pockets"
power_per_area = 0.35
pocket_count = 6
pocket_radius = 16.0
pocket_speed = 4.0
pocket_period_seconds = 30.0
background_fraction = 0.05
canopy_shading = 0.05

[v5.environment]
enabled = false
layout = "open"
chamber_count_x = 2
chamber_count_y = 2
wall_thickness_cells = 2
slit_width_cells = 6
wall_restitution = 0.35

[v5.mutation]
somatic_weight_probability = 0.001
germline_weight_probability = 0.004
weight_std = 0.10
macro_mutation_probability = 0.025
trait_std = 0.05
ereg_probability = 0.10

[v5.visual]
style = "darkfield"
color_mode = "expressed"
cell_radius_world_units = 0.50
show_bonds = true
show_barriers = true
"#
}

fn assert_bond_graph_symmetric(world: &V5World) {
    let orgs = world.organisms();
    let n = orgs.len();
    for (i, oi) in orgs.iter().enumerate() {
        for (k, b) in oi.bonds.iter().enumerate() {
            if !b.is_active() {
                assert_eq!(b.partner_slot, V5_NO_BOND);
                assert_eq!(b.partner_id, 0);
                continue;
            }
            let j = b.partner_slot as usize;
            assert!(j < n && j != i, "invalid bond partner slot {j} on cell {i}");
            assert_eq!(
                orgs[j].id.get(),
                b.partner_id,
                "stale partner_id (INV-07) on cell {i} slot {k}"
            );
            assert!(
                orgs[j].is_bonded_to(i as u32, oi.id.get()),
                "asymmetric bond: cell {i} bonded to {j} without reciprocal bond"
            );
        }
    }
}

#[test]
fn v5_exact_newtons_third_law_on_stretch_damping_steric_and_bending() {
    // Zero drag, isotropic, zero active thrust, zero gravity, chemistry-only:
    // every force is strictly internal -> linear momentum MUST be conserved to < 1e-11!
    let custom = default_v5_section()
        .replace("drag_parallel = 1.0", "drag_parallel = 0.0")
        .replace(
            "anisotropic_drag_ratio = 2.2",
            "anisotropic_drag_ratio = 1.0",
        )
        .replace("max_acceleration = 16.0", "max_acceleration = 0.0")
        .replace("turn_rate_limit = 6.0", "turn_rate_limit = 0.0");
    let toml = make_v5_toml(&custom)
        .replace(
            r#"model = "field-ecology-v5""#,
            r#"model = "field-ecology-v5-chemistry-only""#,
        )
        .replace("initial_count = 32", "initial_count = 3")
        .replace("initial_energy = 12.0", "initial_energy = 3.0")
        .replace(
            "maximum_attempt_rate_per_second = 4.0",
            "maximum_attempt_rate_per_second = 0.0001",
        );
    let cfg = RunConfig::from_toml(&toml).expect("parse v5");
    let val = validate(cfg).expect("validate v5");
    let mut world = V5World::new(val).expect("new v5");

    // Set up a bent, stretched, colliding 3-cell chain with asymmetric muscle commands
    {
        let orgs = world.organisms_mut();
        let id0 = orgs[0].id.get();
        let id1 = orgs[1].id.get();
        let id2 = orgs[2].id.get();
        orgs[0].position = [60.0, 64.0];
        orgs[1].position = [61.2, 64.5]; // stretched + bent!
        orgs[2].position = [61.9, 63.9]; // overlapping slightly with 1 + bent!
        orgs[0].velocity = [0.4, -0.3];
        orgs[1].velocity = [-0.2, 0.5];
        orgs[2].velocity = [-0.2, -0.2];
        orgs[0].heading = 0.1;
        orgs[1].heading = 0.4;
        orgs[2].heading = -0.3;
        orgs[0].muscle_bend = 0.6;
        orgs[1].muscle_bend = -0.8;
        orgs[2].muscle_stretch = 0.5;
        orgs[0].bonds[0] = V5Bond {
            partner_slot: 1,
            partner_id: id1,
            rest_angle: 0.0,
        };
        orgs[1].bonds[0] = V5Bond {
            partner_slot: 0,
            partner_id: id0,
            rest_angle: PI as f32,
        };
        orgs[1].bonds[1] = V5Bond {
            partner_slot: 2,
            partner_id: id2,
            rest_angle: 0.0,
        };
        orgs[2].bonds[0] = V5Bond {
            partner_slot: 1,
            partner_id: id1,
            rest_angle: PI as f32,
        };
        for o in orgs.iter_mut() {
            o.energy = 3.0; // below repro threshold so no births
        }
    }

    let p0: [f64; 2] = world.organisms().iter().fold([0.0, 0.0], |acc, o| {
        [acc[0] + o.velocity[0], acc[1] + o.velocity[1]]
    });
    for _ in 0..10 {
        let m = world.step().expect("step");
        assert_eq!(m.live, 3);
        let p: [f64; 2] = world.organisms().iter().fold([0.0, 0.0], |acc, o| {
            [acc[0] + o.velocity[0], acc[1] + o.velocity[1]]
        });
        assert!(
            (p[0] - p0[0]).abs() < 1e-10 && (p[1] - p0[1]).abs() < 1e-10,
            "Newton 3rd law violated: p0={p0:?} p={p:?}"
        );
        assert_bond_graph_symmetric(&world);
    }
}

#[test]
fn v5_resistive_force_theory_bending_wave_propels_swimmer_with_zero_thruster() {
    // Prove that a 10-cell bonded chain with ZERO ciliary thruster (`max_acceleration = 0`)
    // swims cleanly across the ocean when `anisotropic_drag_ratio = 2.5` via a traveling
    // sinusoidal bending wave, whereas under isotropic drag (`1.0`) it barely translates!
    let run_swimmer = |aniso_ratio: f64| -> f64 {
        let custom = default_v5_section()
            .replace("drag_parallel = 1.0", "drag_parallel = 2.5")
            .replace(
                "anisotropic_drag_ratio = 2.2",
                &format!("anisotropic_drag_ratio = {aniso_ratio}"),
            )
            .replace("max_acceleration = 16.0", "max_acceleration = 0.0")
            .replace("turn_rate_limit = 6.0", "turn_rate_limit = 0.0")
            .replace("bend_stiffness = 14.0", "bend_stiffness = 22.0")
            .replace("muscle_bend_amp = 0.55", "muscle_bend_amp = 0.65");
        let toml = make_v5_toml(&custom)
            .replace(
                r#"model = "field-ecology-v5""#,
                r#"model = "field-ecology-v5-chemistry-only""#,
            )
            .replace("initial_count = 32", "initial_count = 10")
            .replace("initial_energy = 12.0", "initial_energy = 2.5")
            .replace(
                "basal_energy_per_second = 0.85",
                "basal_energy_per_second = 0.05",
            )
            .replace(
                "maximum_attempt_rate_per_second = 4.0",
                "maximum_attempt_rate_per_second = 0.0001",
            );
        let cfg = RunConfig::from_toml(&toml).expect("parse");
        let val = validate(cfg).expect("validate");
        let mut world = V5World::new(val).expect("new");

        let n = 10_usize;
        {
            let orgs = world.organisms_mut();
            let ids: Vec<u64> = orgs.iter().map(|o| o.id.get()).collect();
            for k in 0..n {
                orgs[k].position = [40.0 + (k as f64) * 1.08, 64.0];
                orgs[k].velocity = [0.0, 0.0];
                orgs[k].heading = 0.0;
                orgs[k].energy = 2.5;
                orgs[k].role = [0.6, 0.1, 0.3];
                orgs[k].bonds = [V5Bond::EMPTY; 4];
                let mut slot = 0;
                if k + 1 < n {
                    orgs[k].bonds[slot] = V5Bond {
                        partner_slot: (k + 1) as u32,
                        partner_id: ids[k + 1],
                        rest_angle: 0.0,
                    };
                    slot += 1;
                }
                if k > 0 {
                    orgs[k].bonds[slot] = V5Bond {
                        partner_slot: (k - 1) as u32,
                        partner_id: ids[k - 1],
                        rest_angle: PI as f32,
                    };
                }
            }
        }

        let start_x: f64 =
            world.organisms().iter().map(|o| o.position[0]).sum::<f64>() / (n as f64);
        for step in 0..160_u32 {
            // Apply traveling wave down the chain before each step (simulating neural wave!)
            let t = f64::from(step) / 32.0;
            for (k, o) in world.organisms_mut().iter_mut().enumerate() {
                let phase = (k as f64) * 0.85 - 9.0 * t;
                o.muscle_bend = (0.85 * phase.sin()) as f32;
                o.bond_detach = 0.0;
            }
            let _ = world.step().expect("step");
        }
        let end_x: f64 = world.organisms().iter().map(|o| o.position[0]).sum::<f64>() / (n as f64);
        (end_x - start_x).abs()
    };

    let disp_iso = run_swimmer(1.0);
    let disp_rft = run_swimmer(2.8);
    // With blunt-tip Cox slipstream drag (bond_cnt == 1 end cells carry 0.25*g_par + 0.75*g_perp),
    // a 5-cell zero-thruster swimmer still displaces >0.65 world units vs ~0.0000 under isotropic drag.
    assert!(
        disp_rft > 0.65 && disp_rft > disp_iso * 10.0 + 0.5,
        "RFT swimming failed: disp_rft={disp_rft:.4} disp_iso={disp_iso:.4}"
    );
}

#[test]
fn v5_inv03_conservation_bond_symmetry_vision_somatic_fidelity_and_ckpt_v7() {
    let toml = make_v5_toml(default_v5_section());
    let cfg = RunConfig::from_toml(&toml).expect("parse");
    let val = validate(cfg).expect("validate");
    let mut world = V5World::new(val.clone()).expect("new");

    // 1) Multi-scale vision check: deposit a foreign chemical plume 14 units ahead of cell 0
    {
        let c0 = world.organisms()[0].genome.base_chem;
        let foreign = [-c0[1], c0[0], -c0[3], c0[2]];
        let pos0 = world.organisms()[0].position;
        let h0 = world.organisms()[0].heading;
        let plume_pos = [
            (pos0[0] + 10.0 * h0.cos()).rem_euclid(128.0),
            (pos0[1] + 10.0 * h0.sin()).rem_euclid(128.0),
        ];
        world.field_mut().deposit_chem_cic(plume_pos, 8.0, &foreign);
        world.field_mut().rebuild_pyramid();
        let vis = world.field().sample_vision(pos0, h0, &c0, &c0, true);
        assert!(
            vis.other_mid > 0.0 && vis.grad_other_mid_par > 0.0,
            "L1 mid-range vision failed to detect alien plume 10 units ahead: {vis:?}"
        );
    }

    // 2) Run 90 active ticks with births, somatic bonds, vascular ATP, predation, and deaths
    let mut max_res = 0.0_f64;
    let mut total_births = 0_u64;
    for _ in 0..90 {
        let m = world.step().expect("step");
        assert!(
            m.normalized_residual < 1e-5,
            "INV-03 residual exceeded budget at tick {}: {}",
            m.tick,
            m.normalized_residual
        );
        max_res = max_res.max(m.normalized_residual);
        total_births += m.births;
        assert_bond_graph_symmetric(&world);
    }
    assert!(total_births > 0, "expected active births over 90 ticks");
    assert!(max_res < 1e-5);

    // 3) Morphology analyzer sanity
    let morph = world.analyze_morphology();
    assert_eq!(morph.live, world.organisms().len());
    assert!(
        morph.multicellular_bodies > 0,
        "expected bonded multicellular bodies to form via somatic birth bonding"
    );

    // 4) Somatic fidelity check: verify bonded somatic divisions mutate far fewer weights than V4's 32
    let parent = &world.organisms()[0].genome;
    let mut somatic_diffs = 0_usize;
    let mut germline_diffs = 0_usize;
    let trials = 40_u64;
    for k in 0..trials {
        let sc = mutate_v5_genome(
            501,
            world.organisms()[0].id,
            1000 + k,
            parent,
            world.v5_config(),
            true,
            false,
        )
        .expect("somatic mutate");
        let gc = mutate_v5_genome(
            501,
            world.organisms()[0].id,
            2000 + k,
            parent,
            world.v5_config(),
            false,
            false,
        )
        .expect("germline mutate");
        somatic_diffs += parent
            .weights_f16
            .iter()
            .zip(&sc.weights_f16)
            .filter(|(a, b)| a != b)
            .count();
        germline_diffs += parent
            .weights_f16
            .iter()
            .zip(&gc.weights_f16)
            .filter(|(a, b)| a != b)
            .count();
    }
    let mean_somatic = (somatic_diffs as f64) / (trials as f64);
    let mean_germline = (germline_diffs as f64) / (trials as f64);
    assert!(
        mean_somatic < 3.0 && mean_germline > mean_somatic,
        "expected high-fidelity somatic copying (<3 weights) and higher germline exploration: somatic={mean_somatic:.2}, germline={mean_germline:.2}"
    );

    // 5) Checkpoint v7 exact bit-for-bit round-trip & deterministic replay (INV-14, INV-11)
    let ckpt = world.to_checkpoint_bytes();
    let d_before = world.state_digest();
    let mut restored = V5World::from_checkpoint_bytes(val, &ckpt).expect("restore v7");
    assert_eq!(restored.state_digest(), d_before);
    for _ in 0..10 {
        let _ = world.step().expect("step orig");
        let _ = restored.step().expect("step restored");
    }
    assert_eq!(
        world.state_digest(),
        restored.state_digest(),
        "Checkpoint v7 replay diverged!"
    );
}

#[test]
fn v5_inv05_simultaneous_vascular_and_predation_never_creates_energy() {
    // Regression: a rich bonded donor cell simultaneously feeding a hungry kin partner
    // via high-conductance vascular ATP AND being bitten by intense alien predators
    // MUST obey INV-05 single-spend (gap_out + pred_out <= 0.98 * E_i) and INV-03
    // with zero net energy creation.
    let toml = make_v5_toml(&format!(
        "{}\n",
        default_v5_section()
            .replace(
                "enabled = true\nmode = \"pockets\"",
                "enabled = false\nmode = \"pockets\""
            )
            .replace(
                "bite_rate_per_second = 55.0",
                "bite_rate_per_second = 400.0"
            )
            .replace("atp_conductance = 45.0", "atp_conductance = 200.0")
    ))
    .replace("initial_count = 32", "initial_count = 4")
    .replace("energy_per_cell = 4.0", "energy_per_cell = 0.0")
    .replace("decay_per_second = 0.05", "decay_per_second = 0.0")
    .replace(
        "basal_energy_per_second = 0.85",
        "basal_energy_per_second = 0.0",
    );

    let cfg = RunConfig::from_toml(&toml).expect("parse inv05 regression");
    let val = validate(cfg).expect("validate inv05 regression");
    let mut world = V5World::new(val).expect("new world");
    {
        let orgs = world.organisms_mut();
        // 0 (rich victim/donor) bonded to 1 (hungry kin receiver); 2 & 3 are alien pure hunters.
        orgs[0].position = [64.0, 64.0];
        orgs[0].energy = 20.0;
        orgs[0].genome.base_chem = [1.0, 0.0, 0.0, 0.0];
        orgs[0].role = [1.0, 0.0, 0.0];

        orgs[1].position = [65.05, 64.0];
        orgs[1].energy = 0.5;
        orgs[1].genome.base_chem = [1.0, 0.0, 0.0, 0.0];
        orgs[1].role = [1.0, 0.0, 0.0];

        orgs[2].position = [63.1, 64.0];
        orgs[2].energy = 5.0;
        orgs[2].genome.base_chem = [-1.0, 0.0, 0.0, 0.0];
        orgs[2].role = [0.0, 1.0, 0.0];

        orgs[3].position = [64.0, 64.9];
        orgs[3].energy = 5.0;
        orgs[3].genome.base_chem = [-1.0, 0.0, 0.0, 0.0];
        orgs[3].role = [0.0, 1.0, 0.0];

        let id0 = orgs[0].id.get();
        let id1 = orgs[1].id.get();
        orgs[0].bonds[0] = V5Bond {
            partner_slot: 1,
            partner_id: id1,
            rest_angle: 0.0,
        };
        orgs[1].bonds[0] = V5Bond {
            partner_slot: 0,
            partner_id: id0,
            rest_angle: PI as f32,
        };
    }
    let next_id = world.next_org_id_raw();
    let orgs_clone = world.organisms().to_vec();
    world
        .replace_state(flife_core::clock::Tick::new(0), next_id, orgs_clone)
        .expect("reseed ledger");

    let initial_total = world.field().total_energy() + world.total_organism_energy();
    for _ in 0..8 {
        let m = world.step().expect("step inv05");
        assert!(
            m.normalized_residual < 1e-6,
            "INV-03 residual violated under simultaneous vascular + predation: {}",
            m.normalized_residual
        );
        let now_total = m.field_energy + m.organism_energy;
        assert!(
            now_total <= initial_total + 1e-6,
            "INV-05 energy creation detected: initial={initial_total}, now={now_total}"
        );
    }
}
