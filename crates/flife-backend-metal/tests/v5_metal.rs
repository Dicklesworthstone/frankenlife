//! Gate G4 CPU-vs-Apple-Metal parity & bond-symmetry proof for `field-ecology-v5`.

#![allow(
    clippy::expect_used,
    reason = "test helpers: a failure in one is a test failure"
)]

use flife_backend_metal::v5::{V5MetalBond, V5MetalOrganism, V5MetalWorld};
use flife_core::{RunConfig, validate};
use flife_engine::v5_world::{V5_NO_BOND, V5World};

fn make_v5_parity_toml(layout: &str, gravity: f64) -> String {
    let env_en = layout != "open";
    let res_mode = if layout == "benthic" {
        "sunlight"
    } else {
        "pockets"
    };
    format!(
        r##"
schema = "frankenlife.config.v1"
name = "v5-parity"
model = "field-ecology-v5"
seed = 517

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
diffusion = 14.0
decay_per_second = 0.04
stability_policy = "subcycle"
exchange_kernel = "grid-cic-v1"
tiny_energy_policy = "dissipate-and-record"
tiny_energy_threshold = 1.0e-12

[population]
initial_count = 48
maximum_count = 4096
initial_energy = 11.0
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
maximum_acceleration = 18.0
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
maximum_attempt_rate_per_second = 3.8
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

[v5.mechanics]
cell_radius = 0.50
drag_parallel = 1.0
anisotropic_drag_ratio = 2.2
max_acceleration = 16.0
max_speed = 16.0
turn_rate_limit = 6.0
hard_core_stiffness = 220.0
active_work_cost = 0.015
gravity = {gravity}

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
mode = "{res_mode}"
power_per_area = 0.35
pocket_count = 6
pocket_radius = 16.0
pocket_speed = 4.0
pocket_period_seconds = 30.0
background_fraction = 0.05
canopy_shading = 0.05

[v5.environment]
enabled = {env_en}
layout = "{layout}"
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
"##
    )
}

fn to_metal_orgs(cpu: &V5World) -> Vec<V5MetalOrganism> {
    cpu.organisms()
        .iter()
        .map(|o| V5MetalOrganism {
            id: o.id.get(),
            lineage: o.lineage.get(),
            generation: o.generation,
            age_ticks: o.age_ticks,
            cooldown_until: o.cooldown_until.get(),
            position: o.position,
            velocity: o.velocity,
            heading: o.heading,
            energy: o.energy,
            prev_energy: o.prev_energy,
            structural_energy: o.structural_energy,
            recurrent: o.recurrent,
            expressed_chem: o.expressed_chem,
            base_chem: o.genome.base_chem,
            epigenetic_kick: o.genome.epigenetic_kick,
            base_bud_angle: o.genome.base_bud_angle,
            base_valence: o.genome.base_valence,
            base_bond_bias: o.genome.base_bond_bias,
            base_role_bias: o.genome.base_role_bias,
            muscle_stretch: o.muscle_stretch,
            muscle_bend: o.muscle_bend,
            role: o.role,
            bond_desire: o.bond_desire,
            bond_detach: o.bond_detach,
            bonds: o.bonds.map(|b| V5MetalBond {
                partner_slot: b.partner_slot,
                partner_id: b.partner_id,
                rest_angle: b.rest_angle,
            }),
            weights_f16: o.genome.weights_f16.clone(),
        })
        .collect()
}

fn run_parity_case(layout: &str, gravity: f64, ticks: u64) {
    let toml = make_v5_parity_toml(layout, gravity);
    let cfg = RunConfig::from_toml(&toml).expect("parse v5");
    let val = validate(cfg).expect("validate v5");
    let mut cpu = V5World::new(val.clone()).expect("cpu v5");
    let init_orgs = to_metal_orgs(&cpu);
    let mut gpu = V5MetalWorld::new(
        val,
        cpu.tick().get(),
        cpu.next_org_id_raw(),
        cpu.field().raw_planes(),
        cpu.field().pockets(),
        &init_orgs,
    )
    .expect("metal v5");

    let mut cpu_last = Default::default();
    for _ in 0..ticks {
        cpu_last = cpu.step().expect("cpu step");
    }
    gpu.step_many(ticks).expect("gpu step_many");

    let gpu_sum = gpu.download_summary().expect("gpu summary");
    let (_gtick, _gnid, _gfield, gorgs) = gpu.download_full_snapshot().expect("gpu full");
    if let Some(sample) = gorgs.first() {
        let single = gpu
            .inspect_organism_weights(sample.id)
            .expect("v5 inspect_organism_weights")
            .expect("living v5 org must resolve");
        assert_eq!(single.id, sample.id);
        assert_eq!(single.lineage, sample.lineage);
        assert_eq!(single.base_chem, sample.base_chem);
        assert_eq!(single.weights_f16, sample.weights_f16);
    }
    assert!(
        gpu.inspect_organism_weights(u64::MAX)
            .expect("absent v5 id")
            .is_none()
    );

    // Verify 100% bond symmetry & INV-07 on GPU readback!
    let gn = gorgs.len();
    for (i, oi) in gorgs.iter().enumerate() {
        for b in &oi.bonds {
            if b.partner_slot == V5_NO_BOND {
                assert_eq!(b.partner_id, 0);
                continue;
            }
            let j = b.partner_slot as usize;
            assert!(j < gn && j != i, "GPU invalid bond slot {j} on cell {i}");
            assert_eq!(gorgs[j].id, b.partner_id, "GPU stale partner_id (INV-07)");
            assert!(
                gorgs[j]
                    .bonds
                    .iter()
                    .any(|rb| rb.partner_slot == i as u32 && rb.partner_id == oi.id),
                "GPU asymmetric bond {i} -> {j}"
            );
        }
    }

    let cpu_tot = cpu_last.field_energy + cpu_last.organism_energy;
    let gpu_tot = gpu_sum.field_energy + gpu_sum.organism_energy;
    let tot_rel = (cpu_tot - gpu_tot).abs() / cpu_tot.max(1.0);
    let fe_rel =
        (cpu_last.field_energy - gpu_sum.field_energy).abs() / cpu_last.field_energy.max(1.0);
    let pop_rel = (cpu_last.live as f64 - f64::from(gpu_sum.population)).abs()
        / (cpu_last.live.max(1) as f64);

    eprintln!(
        "V5 G4 parity ({layout}, g={gravity}): cpu_pop={} gpu_pop={} (rel={pop_rel:.3e}) | cpu_tot={cpu_tot:.2} gpu_tot={gpu_tot:.2} (rel={tot_rel:.3e}) | fe_rel={fe_rel:.3e} | gpu_bonds={:.2} gpu_bodies={} gpu_com_spd={:.2}",
        cpu_last.live,
        gpu_sum.population,
        gpu_sum.mean_bonds,
        gpu_sum.multicellular_bodies,
        gpu_sum.cohesive_com_speed
    );

    assert!(
        tot_rel < 5e-3,
        "total energy parity mismatch ({layout}): {tot_rel}"
    );
    assert!(
        fe_rel < 5e-3,
        "field energy parity mismatch ({layout}): {fe_rel}"
    );
    assert!(
        pop_rel < 0.08,
        "population parity mismatch ({layout}): {pop_rel}"
    );
    assert!(
        gpu_sum.multicellular_bodies > 0,
        "expected bonded bodies on GPU ({layout})"
    );
}

#[test]
fn v5_gate_g4_cpu_vs_metal_open_ocean_and_benthic_gravity_parity() {
    run_parity_case("open", 0.0, 96);
    run_parity_case("benthic", 6.0, 96);
    run_parity_case("chambers", 0.0, 96);
}
