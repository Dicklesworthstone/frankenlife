//! Gate G4 Apple Metal 3.0 parity & multi-tick batching tests for `field-ecology-v6`.

use std::time::Instant;

use flife_backend_metal::v6::{V6MetalOrganism, V6MetalWorld};
use flife_core::ValidatedConfig;
use flife_engine::v6_world::V6World;

fn v6_test_toml(
    seed: u64,
    initial_count: u32,
    max_count: u32,
    layout: &str,
    res_mode: &str,
) -> String {
    let gravity = if layout == "benthic" { 0.4 } else { 0.0 };
    format!(
        r##"
schema = "frankenlife.config.v1"
name = "v6-metal-g4"
model = "field-ecology-v6"
seed = {seed}

[world]
width = 96.0
height = 96.0
grid_width = 48
grid_height = 48
boundary = "periodic"
moment_channels = 8
field_dtype = "f32"
tick_numerator = 1
tick_denominator = 20
transport_scheme = "positive-five-point-v1"
diffusion = 2.0
decay_per_second = 0.03
stability_policy = "subcycle"
exchange_kernel = "grid-cic-v1"
tiny_energy_policy = "dissipate-and-record"
tiny_energy_threshold = 1.0e-12

[population]
initial_count = {initial_count}
maximum_count = {max_count}
initial_energy = 14.0
initial_velocity = "zero"
initial_positions = "uniform"
capacity_policy = "pause-before-commit"
automatic_reseed = false

[field_initialization]
energy_per_cell = 0.85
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
maximum_efficiency = 0.85
affinity_norm_limit = 1.0
affinity_gain = 4.0
discrimination_threshold = 0.05
uptake_capacity_per_second = 3.2
uptake_half_saturation_density = 0.80
toxicity_sensitivity = 0.95
chemistry_evaluation = "per-granted-cell-packet"
motion_response_norm_limit = 16.0
maximum_acceleration = 20.0
drag_per_second = 1.6
maximum_speed = 20.0

[sensors]
schema = "protoplasm-multiscale-40-v6"
normalization = "fixed-local-scales-v1"
energy_density_scale = 0.8
gradient_length_scale_world_units = 4.0
composition_energy_floor_density = 0.01
internal_energy_scale = 8.0
age_scale_seconds = 200.0
velocity_scale = 8.0
energy_change_scale_per_second = 2.0
initial_scale_world_units = 2.0
minimum_scale_world_units = 2.0
maximum_scale_world_units = 32.0
pyramid_filter = "positive-box-v1"
pyramid_scale_blend = "log-linear-v1"

[controller]
family = "independent-protoplasm-mlp-v6"
input_width = 40
hidden_widths = [24]
output_width = 28
recurrent_state_width = 8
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
catalog = "protoplasm-40-28-catalog-v6"
maximum_parameters = 8192
probability_per_birth = 0.0
inheritance_map = "overlap-plus-zero-output-v1"
depth_change_map = "prefix-and-identity-bridge-v1"
target_selection = "uniform-other-catalog-member"

[mutation]
rng = "fnp-philox-semantic-v1"
weight_probability = 0.004
weight_standard_deviation = 0.08
replacement_probability = 0.0
chemistry_standard_deviation = 0.02
sensing_log_scale_standard_deviation = 0.0
reject_effective_noop = true
maximum_candidate_proposals_per_birth = 8
exhausted_proposals_policy = "reject-birth-no-charge"
meta_evolution = false

[costs]
basal_energy_per_second = 0.25
sensor_energy_per_second_at_unit_scale = 0.0
sensor_unit_scale_world_units = 1.0
sensor_scale_cost_exponent = 1.0
neural_energy_per_parameter_evaluation = 1.0e-7
motion_energy_per_speed_squared_second = 0.01
birth_energy = 1.2

[emission]
gate_threshold = 0.55
maximum_fractional_rate_per_second = 0.35
transfer_efficiency = 0.90
direction_zero_threshold = 1.0e-6
zero_direction_policy = "no-emission-no-charge"
position = "post-motion"
visibility = "next-tick"

[reproduction]
maximum_attempt_rate_per_second = 1.2
minimum_parent_energy_before_attempt = 13.0
minimum_child_energy = 3.5
minimum_parent_energy_after_split = 4.0
minimum_child_fraction = 0.35
maximum_child_fraction = 0.55
cooldown_seconds = 1.0
child_position_offset_radius = 1.2
newborn_activation = "next-tick"

[death]
residual_energy_recycle_fraction = 1.0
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
color_mapping = "protoplasm-v6"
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

[v6.tissue]
base_radius = 0.95
min_radius_mult = 0.60
max_radius_mult = 2.60
radius_growth_rate = 0.25
struct_energy_base = 1.5
repulsion_stiffness = 28.0
adhesion_enabled = true
adhesion_range_mult = 1.55
adhesion_kin_strength = 10.0
adhesion_hetero_strength = 4.0
viscoelastic_damping = 4.5
atp_conductance = 1.2
max_transfer_fraction = 0.20
h_diffusion = 0.14
h_update_rate = 0.18
epi_modulation_strength = 0.55
asymmetric_division_kick = 0.35

[v6.fluid]
layout = "{layout}"
chamber_count_x = 2
chamber_count_y = 2
wall_thickness_cells = 2
slit_width_cells = 6
fluid_enabled = true
fluid_viscosity = 1.4
fluid_damping = 0.45
fluid_coupling = 0.35
field_advection = 0.9
drag_rate = 3.0
max_acceleration = 4.5
max_speed = 4.0
turn_rate_limit = 3.0
active_work_cost = 0.06
gravity = {gravity}
chem_enabled = true
chem_diffusion = 3.2
chem_decay_per_second = 0.12
chem_force_strength = 3.5
chem_toxicity_rate = 0.45
chem_toxicity_threshold = 0.35
metabolic_shed_rate = 0.70
active_emit_energy_rate = 0.35
emit_signal_per_energy = 1.8
far_vision_enabled = true

[v6.ecology]
resource_mode = "{res_mode}"
power_per_area = 0.045
plume_count = 3
plume_radius = 18.0
plume_speed = 0.45
background_fraction = 0.25
canopy_shading = 0.45
organic_decay_per_second = 0.015
organic_uptake_multiplier = 1.45
interior_basal_fraction = 0.32
predation_enabled = true
bite_rate_per_second = 2.2
kin_mismatch_threshold = 0.35
predation_efficiency = 0.72
armor_damage_reduction = 0.75
armor_maintenance_per_second = 0.06
bite_maintenance_per_second = 0.18
senescence_scale_seconds = 300.0
senescence_max_multiplier = 4.0
somatic_weight_probability = 0.0015
germline_weight_probability = 0.006
weight_std = 0.08
macro_mutation_probability = 0.04
trait_std = 0.03

[v6.visual]
style = "protoplasm"
color_mode = "expressed"
show_barriers = true
field_overlay_alpha = 0.35
"##
    )
}

fn cpu_to_metal_orgs(cpu: &V6World) -> Vec<V6MetalOrganism> {
    cpu.organisms()
        .iter()
        .map(|o| V6MetalOrganism {
            id: o.id.get(),
            lineage: o.lineage.get(),
            generation: o.generation,
            age_ticks: o.age_ticks,
            cooldown_ticks: o.cooldown_ticks,
            pos: o.pos,
            vel: o.vel,
            heading: o.heading,
            radius: o.radius,
            energy: o.energy,
            struct_energy: o.struct_energy,
            last_de: o.last_de,
            last_contacts: o.last_contacts,
            last_armor: o.last_armor,
            last_bite: o.last_bite,
            h: o.h,
            expressed_chem: o.expressed_chem,
            base_chem: o.genome.base_chem,
            affinity: o.genome.affinity,
            base_radius_gene: o.genome.base_radius_gene,
            epigenetic_kick: o.genome.epigenetic_kick,
            weights_f16: o.genome.weights_f16.clone(),
        })
        .collect()
}

#[test]
fn v6_gate_g4_cpu_metal_parity_across_layouts_and_batching() {
    for &(layout, res_mode, seed) in &[
        ("open", "broad-plumes", 101_u64),
        ("benthic", "sunlight", 202_u64),
        ("chambers", "uniform-sparse", 303_u64),
    ] {
        let cfg = ValidatedConfig::from_toml(&v6_test_toml(seed, 320, 4096, layout, res_mode))
            .expect("validate v6");
        let mut cpu = V6World::new(cfg.clone()).expect("cpu v6");
        let init_orgs = cpu_to_metal_orgs(&cpu);
        let mut gpu = V6MetalWorld::new(
            cfg.clone(),
            cpu.tick().get(),
            cpu.next_org_id_raw(),
            &cpu.field.planes,
            &cpu.field.barrier,
            &init_orgs,
        )
        .expect("metal v6");

        let ticks = 48_u64;
        for _ in 0..ticks {
            cpu.step().expect("cpu step");
        }
        // Exercise batched multi-tick GPU execution (`16 + 16 + 16 = 48`)!
        gpu.step_n(ticks).expect("metal step_n");

        let cpu_fe = cpu.field.total_conserved_energy();
        let cpu_oe = cpu.total_organism_energy();
        let (gpu_fe, gpu_rms) = gpu.field_energy_and_fluid_rms().expect("gpu field stats");
        let gpu_cells = gpu.snapshot_render_cells().expect("gpu render cells");
        let gpu_oe: f64 = gpu_cells
            .iter()
            .map(|c| f64::from(c.energy) + f64::from(c.struct_energy))
            .sum();

        let rel_fe = (cpu_fe - gpu_fe).abs() / cpu_fe.max(1.0);
        let rel_oe = (cpu_oe - gpu_oe).abs() / cpu_oe.max(1.0);
        let rel_tot = ((cpu_fe + cpu_oe) - (gpu_fe + gpu_oe)).abs() / (cpu_fe + cpu_oe).max(1.0);
        let pop_diff = cpu.organisms().len().abs_diff(gpu.population());

        eprintln!(
            "[G4 {layout}/{res_mode}] pop cpu={} gpu={} | fe cpu={cpu_fe:.3} gpu={gpu_fe:.3} (rel={rel_fe:.2e}) | oe cpu={cpu_oe:.3} gpu={gpu_oe:.3} (rel={rel_oe:.2e}) | tot_rel={rel_tot:.2e} | u_rms={gpu_rms:.4}",
            cpu.organisms().len(),
            gpu.population()
        );

        assert_eq!(gpu.tick(), cpu.tick().get());
        assert!(
            pop_diff <= 2,
            "layout {layout}/{res_mode}: pop diverged cpu={} gpu={}",
            cpu.organisms().len(),
            gpu.population()
        );
        assert!(
            rel_tot < 2.0e-3,
            "layout {layout}/{res_mode}: total energy parity failed rel_tot={rel_tot:.3e}"
        );
        assert!(
            rel_fe < 2.0e-3,
            "layout {layout}/{res_mode}: field energy parity failed rel_fe={rel_fe:.3e}"
        );
        assert!(
            rel_oe < 5.0e-3,
            "layout {layout}/{res_mode}: organism energy parity failed rel_oe={rel_oe:.3e}"
        );

        // Full snapshot roundtrip sanity & targeted inspect_organism_weights bit-exactness
        let (_planes, next_id, full_orgs) = gpu.snapshot_full().expect("snapshot_full");
        assert_eq!(full_orgs.len(), gpu.population());
        assert!(next_id >= 321);
        for o in &full_orgs {
            assert!(o.energy.is_finite() && o.energy > 0.0);
            assert!(o.radius.is_finite() && o.radius > 0.0);
            assert_eq!(o.weights_f16.len(), 1684);
        }
        if let Some(sample) = full_orgs.first() {
            let single = gpu
                .inspect_organism_weights(sample.id)
                .expect("inspect_organism_weights")
                .expect("living v6 org must resolve");
            assert_eq!(single.id, sample.id);
            assert_eq!(single.lineage, sample.lineage);
            assert_eq!(single.base_chem, sample.base_chem);
            assert_eq!(single.weights_f16, sample.weights_f16);
        }
        assert!(
            gpu.inspect_organism_weights(u64::MAX)
                .expect("absent id")
                .is_none()
        );
    }
}

#[test]
fn v6_metal_m5_ultra_throughput_probe() {
    let mut toml = v6_test_toml(777, 40_000, 120_000, "open", "broad-plumes");
    toml = toml.replace("width = 96.0", "width = 512.0");
    toml = toml.replace("height = 96.0", "height = 512.0");
    toml = toml.replace("grid_width = 48", "grid_width = 256");
    toml = toml.replace("grid_height = 48", "grid_height = 256");
    let cfg = ValidatedConfig::from_toml(&toml).expect("validate bench");
    let cpu = V6World::new(cfg.clone()).expect("cpu init");
    let init_orgs = cpu_to_metal_orgs(&cpu);
    let mut gpu = V6MetalWorld::new(
        cfg,
        cpu.tick().get(),
        cpu.next_org_id_raw(),
        &cpu.field.planes,
        &cpu.field.barrier,
        &init_orgs,
    )
    .expect("metal init");

    // Warmup
    gpu.step_n(16).expect("warmup");
    let t0 = Instant::now();
    gpu.step_n(160).expect("bench");
    let elapsed = t0.elapsed().as_secs_f64();
    let tps = 160.0 / elapsed;
    eprintln!(
        "[V6 Metal Bench] device={} pop={} grid=256x256x12 H=24 => 160 ticks in {:.3}s ({:.1} tps)",
        gpu.device_name(),
        gpu.population(),
        elapsed,
        tps
    );
    assert!(gpu.population() > 10_000);
}
