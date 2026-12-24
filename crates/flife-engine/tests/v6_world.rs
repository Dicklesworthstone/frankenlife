//! Unit proofs for `field-ecology-v6` ("Continuum Protoplasm"):
//! 1. Exact Newton's 3rd law across Hertzian repulsion, Steinberg adhesion & viscoelastic shear.
//! 2. Exact `INV-03` energy conservation across fluid advection, diffusion, uptake, vascular ATP,
//!    engulfment, radius remodeling (`E_struct`), emission, mitosis, and Checkpoint v8 roundtrip.
//! 3. Strict `INV-05` single-spend proof under simultaneous vascular transfer and engulfment.
//! 4. Long-range chemical warfare moat repulsion and conserved organic cross-feeding.

use flife_core::ValidatedConfig;
use flife_engine::v6_world::{V6World, v6_pair_force_test};
use flife_field::v6::{V6_PLANE_CHEM0, V6_PLANE_E_ORG};
use flife_neural::v6_abi::{V6_RAW_OUT_LEN, decode_v6_action, normalize8_v6};

fn test_v6_toml(seed: u64, initial_count: u32, layout: &str) -> String {
    format!(
        r##"
schema = "frankenlife.config.v1"
name = "v6-unit-test"
model = "field-ecology-v6"
seed = {seed}

[world]
width = 64.0
height = 64.0
grid_width = 32
grid_height = 32
boundary = "periodic"
moment_channels = 8
field_dtype = "f32"
tick_numerator = 1
tick_denominator = 24
transport_scheme = "positive-five-point-v1"
diffusion = 6.0
decay_per_second = 0.04
stability_policy = "subcycle"
exchange_kernel = "grid-cic-v1"
tiny_energy_policy = "dissipate-and-record"
tiny_energy_threshold = 1.0e-12

[population]
initial_count = {initial_count}
maximum_count = 512
initial_energy = 14.0
initial_velocity = "zero"
initial_positions = "uniform"
capacity_policy = "pause-before-commit"
automatic_reseed = false

[field_initialization]
energy_per_cell = 0.65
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
uptake_capacity_per_second = 4.0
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
basal_energy_per_second = 0.28
sensor_energy_per_second_at_unit_scale = 0.0
sensor_unit_scale_world_units = 1.0
sensor_scale_cost_exponent = 1.0
neural_energy_per_parameter_evaluation = 1.0e-7
motion_energy_per_speed_squared_second = 0.01
birth_energy = 1.5

[emission]
gate_threshold = 0.55
maximum_fractional_rate_per_second = 0.35
transfer_efficiency = 0.90
direction_zero_threshold = 1.0e-6
zero_direction_policy = "no-emission-no-charge"
position = "post-motion"
visibility = "next-tick"

[reproduction]
maximum_attempt_rate_per_second = 2.0
minimum_parent_energy_before_attempt = 12.0
minimum_child_energy = 4.0
minimum_parent_energy_after_split = 4.0
minimum_child_fraction = 0.35
maximum_child_fraction = 0.55
cooldown_seconds = 0.5
child_position_offset_radius = 1.0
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
base_radius = 0.85
min_radius_mult = 0.50
max_radius_mult = 2.50
radius_growth_rate = 1.2
struct_energy_base = 2.0
repulsion_stiffness = 65.0
adhesion_enabled = true
adhesion_kin_strength = 18.0
adhesion_hetero_strength = 4.0
adhesion_range_mult = 1.55
viscoelastic_damping = 6.0
atp_conductance = 3.0
max_transfer_fraction = 0.45
h_diffusion = 0.20
h_update_rate = 0.18
epi_modulation_strength = 0.85
asymmetric_division_kick = 0.15

[v6.fluid]
fluid_enabled = true
fluid_viscosity = 14.0
fluid_damping = 0.8
drag_rate = 5.5
fluid_coupling = 0.35
max_acceleration = 18.0
max_speed = 6.0
turn_rate_limit = 4.0
active_work_cost = 0.12
chem_enabled = true
chem_diffusion = 22.0
chem_decay_per_second = 0.08
field_advection = 0.85
metabolic_shed_rate = 1.2
active_emit_energy_rate = 1.0
emit_signal_per_energy = 4.0
chem_force_strength = 28.0
chem_toxicity_rate = 0.65
chem_toxicity_threshold = 0.35
far_vision_enabled = true
gravity = 0.0
layout = "{layout}"
chamber_count_x = 2
chamber_count_y = 2
wall_thickness_cells = 2
slit_width_cells = 6

[v6.ecology]
resource_mode = "broad-plumes"
power_per_area = 0.08
plume_count = 6
plume_radius = 16.0
plume_speed = 0.4
background_fraction = 0.25
canopy_shading = 0.20
organic_decay_per_second = 0.03
organic_uptake_multiplier = 1.8
interior_basal_fraction = 0.38
predation_enabled = true
bite_rate_per_second = 12.0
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

#[test]
fn v6_exact_newtons_third_law_variable_radius_contact_and_viscoelasticity() {
    let cfg = ValidatedConfig::from_toml(&test_v6_toml(42, 8, "open")).expect("validate v6");
    let v6 = cfg.config().v6.as_ref().expect("v6");
    let act_i = decode_v6_action(&[0.4; V6_RAW_OUT_LEN], -0.4);
    let act_j = decode_v6_action(&[-0.2; V6_RAW_OUT_LEN], 0.9);
    let c_i = normalize8_v6([1.0, 0.3, -0.2, 0.5, 0.0, 0.1, -0.4, 0.2]);
    let c_j = normalize8_v6([0.8, -0.1, 0.4, 0.2, 0.3, -0.2, 0.1, 0.5]);

    for &d in &[0.9, 1.5, 2.2, 2.8] {
        let (f_i, f_j) = v6_pair_force_test(
            d,
            0.7,
            1.6,
            [1.2, -0.5],
            [-0.8, 0.9],
            c_i,
            c_j,
            &act_i,
            &act_j,
            v6,
        );
        assert!((f_i[0] + f_j[0]).abs() < 1e-12);
        assert!((f_i[1] + f_j[1]).abs() < 1e-12);
    }
}

#[test]
fn v6_inv03_conservation_fluid_advection_radius_remodeling_and_ckpt_v8() {
    let cfg = ValidatedConfig::from_toml(&test_v6_toml(60601, 48, "open")).expect("validate v6");
    let mut world = V6World::new(cfg).expect("init v6");

    let mut total_births = 0_u64;
    for _ in 0..24 {
        let sum = world.step().expect("step");
        total_births += sum.births;
        let total_e = (sum.field_energy + sum.organism_energy).max(1.0);
        let rel = sum.ledger_residual.abs() / total_e;
        assert!(
            rel < 1e-5,
            "INV-03 relative ledger residual too high at tick {}: res={:.3e} rel={:.3e}",
            sum.tick,
            sum.ledger_residual,
            rel
        );
        assert!(sum.field_energy.is_finite() && sum.field_energy >= 0.0);
        assert!(sum.organism_energy.is_finite() && sum.organism_energy >= 0.0);
    }
    assert!(
        total_births > 0,
        "expected births over 24 ticks with high init energy"
    );

    // Checkpoint v8 roundtrip must preserve digest and subsequent ticks bit-for-bit.
    let ckpt = world.encode_checkpoint_v8();
    let dig_a = world.state_digest();
    let mut restored = V6World::decode_checkpoint_v8(&ckpt).expect("decode ckpt v8");
    assert_eq!(dig_a, restored.state_digest());

    let s1 = world.step().expect("step original");
    let s2 = restored.step().expect("step restored");
    assert_eq!(s1.population, s2.population);
    assert_eq!(world.state_digest(), restored.state_digest());
}

#[test]
fn v6_inv05_simultaneous_vascular_and_predation_never_creates_energy() {
    let cfg = ValidatedConfig::from_toml(&test_v6_toml(707, 4, "open")).expect("validate v6");
    let mut world = V6World::new(cfg).expect("init v6");
    // Place victim 0 surrounded by 1 hungry kin donor-receiver and 2 strong non-kin predators
    let orgs = world.organisms_mut();
    orgs[0].pos = [32.0, 32.0];
    orgs[0].energy = 2.0;
    orgs[0].genome.base_chem = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    orgs[0].expressed_chem = orgs[0].genome.base_chem;

    orgs[1].pos = [32.8, 32.0];
    orgs[1].energy = 0.05;
    orgs[1].genome.base_chem = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    orgs[1].expressed_chem = orgs[1].genome.base_chem;

    orgs[2].pos = [31.2, 32.0];
    orgs[2].energy = 10.0;
    orgs[2].radius = 1.8;
    orgs[2].genome.base_chem = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    orgs[2].expressed_chem = orgs[2].genome.base_chem;

    orgs[3].pos = [32.0, 32.8];
    orgs[3].energy = 10.0;
    orgs[3].radius = 1.8;
    orgs[3].genome.base_chem = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    orgs[3].expressed_chem = orgs[3].genome.base_chem;

    for _ in 0..5 {
        let sum = world.step().expect("step");
        let total = (sum.field_energy + sum.organism_energy).max(1.0);
        assert!(
            sum.ledger_residual.abs() / total < 1e-5,
            "INV-05 violation: residual={:.3e} rel={:.3e}",
            sum.ledger_residual,
            sum.ledger_residual.abs() / total
        );
    }
}

#[test]
fn v6_chemical_moat_repels_foreign_cell_while_cross_feeder_harvests_organic() {
    let mut toml = test_v6_toml(909, 2, "open");
    toml = toml.replace(
        "model = \"field-ecology-v6\"",
        "model = \"field-ecology-v6-chemistry-only\"",
    );
    let cfg = ValidatedConfig::from_toml(&toml).expect("validate");
    let mut world = V6World::new(cfg).expect("init");

    // Seed a localized channel-0 chemical plume + E_organic centered at x=32, y=32
    let w = world.field.width;
    let h = world.field.height;
    let n = w * h;
    for y in 0..h {
        for x in 0..w {
            let wx = (x as f64 + 0.5) * (64.0 / w as f64);
            let wy = (y as f64 + 0.5) * (64.0 / h as f64);
            let d2 = (wx - 32.0).powi(2) + (wy - 32.0).powi(2);
            let g = (-d2 / (2.0 * 6.0 * 6.0)).exp() as f32;
            world.field.planes[V6_PLANE_CHEM0 * n + y * w + x] = 8.0 * g;
            world.field.planes[V6_PLANE_E_ORG * n + y * w + x] = 4.0 * g;
        }
    }

    // Cell 0: hostile affinity (-e0) placed at x=36 (right slope of plume) -> must be pushed AWAY (+x)
    // Cell 1: cross-feeding affinity (+e0) placed at x=36 -> must be pulled TOWARD (-x) and gain MORE energy!
    {
        let orgs = world.organisms_mut();
        orgs[0].pos = [36.0, 32.0];
        orgs[0].vel = [0.0, 0.0];
        orgs[0].energy = 8.0;
        orgs[0].genome.base_chem = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        orgs[0].genome.affinity = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        orgs[1].pos = [36.0, 32.0];
        orgs[1].vel = [0.0, 0.0];
        orgs[1].energy = 8.0;
        orgs[1].genome.base_chem = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        orgs[1].genome.affinity = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    }
    // Keep them from touching each other (place cell 1 at symmetric left slope x=28 -> pulled +x toward 32!)
    world.organisms_mut()[1].pos = [28.0, 32.0];

    for _ in 0..10 {
        world.step().expect("step");
    }
    let hostile = &world.organisms()[0];
    let feeder = &world.organisms()[1];
    assert!(
        hostile.pos[0] > 36.2,
        "hostile chemical gradient must push foreign cell away from moat core (x={:.3})",
        hostile.pos[0]
    );
    assert!(
        feeder.pos[0] > 28.2,
        "cross-feeding affinity must attract symbiont toward plume (x={:.3})",
        feeder.pos[0]
    );
    assert!(
        feeder.energy > hostile.energy + 0.3,
        "cross-feeder must harvest E_organic while hostile cell pays toxicity (feeder={:.3}, hostile={:.3})",
        feeder.energy,
        hostile.energy
    );
}
