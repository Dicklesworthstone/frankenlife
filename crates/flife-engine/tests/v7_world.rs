//! Known-answer, conservation (`INV-01..07`, `INV-12`), asymmetric Particle-Life,
//! directional predation, and Checkpoint v10 tests for `field-ecology-v7`.

use flife_core::{RunConfig, validate};
use flife_engine::v7_world::{V7_LYSIS_ENERGY_FLOOR, V7World};
use flife_neural::v7_abi::interact_affinity_v7;

fn test_v7_toml(layout: &str, resource_mode: &str, initial_count: u32) -> String {
    format!(
        r##"schema = "frankenlife.config.v1"
name = "test-v7-{layout}"
model = "field-ecology-v7"
seed = 70701

[world]
width = 64.0
height = 64.0
grid_width = 32
grid_height = 32
boundary = "periodic"
moment_channels = 4
field_dtype = "f32"
tick_numerator = 1
tick_denominator = 20
transport_scheme = "positive-five-point-v1"
diffusion = 2.0
decay_per_second = 0.02
stability_policy = "subcycle"
exchange_kernel = "grid-cic-v1"
tiny_energy_policy = "dissipate-and-record"
tiny_energy_threshold = 1.0e-12

[population]
initial_count = {initial_count}
maximum_count = 4096
initial_energy = 8.0
initial_velocity = "zero"
initial_positions = "uniform"
capacity_policy = "pause-before-commit"
automatic_reseed = false

[field_initialization]
energy_per_cell = 0.5
composition = "zero"

[sources]
count = 0
power_per_source = 1.0
sigma_world_units = 8.0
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
uptake_capacity_per_second = 5.0
uptake_half_saturation_density = 0.8
toxicity_sensitivity = 0.95
chemistry_evaluation = "per-granted-cell-packet"
motion_response_norm_limit = 16.0
maximum_acceleration = 20.0
drag_per_second = 2.0
maximum_speed = 20.0

[sensors]
schema = "equivariant-particle-nca-32-v7"
normalization = "fixed-local-scales-v1"
energy_density_scale = 0.8
gradient_length_scale_world_units = 4.0
composition_energy_floor_density = 0.01
internal_energy_scale = 8.0
age_scale_seconds = 200.0
velocity_scale = 8.0
energy_change_scale_per_second = 2.0
initial_scale_world_units = 3.0
minimum_scale_world_units = 3.0
maximum_scale_world_units = 32.0
pyramid_filter = "positive-box-v1"
pyramid_scale_blend = "log-linear-v1"

[controller]
family = "independent-excitable-mlp-v7"
input_width = 32
hidden_widths = [12]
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
catalog = "excitable-28-12-catalog-v7"
maximum_parameters = 2048
probability_per_birth = 0.0
inheritance_map = "overlap-plus-zero-output-v1"
depth_change_map = "prefix-and-identity-bridge-v1"
target_selection = "uniform-other-catalog-member"

[mutation]
rng = "fnp-philox-semantic-v1"
weight_probability = 0.01
weight_standard_deviation = 0.1
replacement_probability = 0.0
chemistry_standard_deviation = 0.05
sensing_log_scale_standard_deviation = 0.0
reject_effective_noop = true
maximum_candidate_proposals_per_birth = 8
exhausted_proposals_policy = "reject-birth-no-charge"
meta_evolution = false

[costs]
basal_energy_per_second = 0.8
sensor_energy_per_second_at_unit_scale = 0.0
sensor_unit_scale_world_units = 1.0
sensor_scale_cost_exponent = 1.0
neural_energy_per_parameter_evaluation = 1.0e-7
motion_energy_per_speed_squared_second = 0.01
birth_energy = 0.5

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
minimum_parent_energy_before_attempt = 6.0
minimum_child_energy = 2.0
minimum_parent_energy_after_split = 2.0
minimum_child_fraction = 0.40
maximum_child_fraction = 0.50
cooldown_seconds = 0.5
child_position_offset_radius = 0.7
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
maximum_logical_genome_bytes = 1073741824
maximum_allocated_genome_bytes = 1073741824
maximum_total_bytes = 2147483648
checkpoint_retained_bytes = 268435456
observer_pressure_policy = "drop-observer-or-pause-unchanged-world"

[presentation]
engine = "franken-manim"
width = 1024
height = 1024
frames_per_second = 60
color_mapping = "darkfield-v7"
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
metrics_interval_ticks = 200

[v7.physics]
cell_radius = 0.55
interaction_radius = 2.8
repulsion_stiffness = 140.0
particle_life_enabled = true
particle_life_strength = 28.0
kin_cohesion_bias = 2.0
polarity_alignment = 1.2
drag_rate = 4.5
max_acceleration = 32.0
max_speed = 14.0
turn_rate_limit = 6.0
active_work_cost = 0.008
state_update_rate = 0.35
excitable_signaling = true
gravity = 0.0

[v7.field]
layout = "{layout}"
chamber_count_x = 2
chamber_count_y = 2
wall_thickness_cells = 2
slit_width_cells = 8
energy_diffusion = 4.0
energy_decay_per_second = 0.04
organic_decay_per_second = 0.02
scent_diffusion = 18.0
scent_decay_per_second = 0.35
scent_emit_rate = 0.8
scent_force_strength = 0.0

[v7.ecology]
resource_mode = "{resource_mode}"
power_per_area = 0.08
source_count = 4
source_radius = 12.0
source_speed = 2.0
oasis_period_seconds = 30.0
background_fraction = 0.05
canopy_shading = 0.65
organic_uptake_multiplier = 2.5
share_conductance = 6.0
max_share_fraction = 0.30
predation_enabled = true
bite_rate_per_second = 14.0
kin_mismatch_threshold = 0.25
predation_efficiency = 0.78
contact_shield_strength = 0.60
senescence_scale_seconds = 35.0
senescence_max_multiplier = 6.0
somatic_weight_probability = 0.002
germline_weight_probability = 0.025
germline_split_probability = 0.15
crossover_probability = 0.15
weight_std = 0.12
interact_k_std = 0.14
gene_id_std = 0.06
asymmetric_state_kick = 0.35

[v7.visual]
style = "darkfield"
color_mode = "bioelectric"
show_barriers = true
exposure = 1.0
"##
    )
}

#[test]
fn v7_inv03_conservation_and_ckpt_v9_roundtrip_across_layouts() {
    for (layout, mode) in [
        ("open", "oases"),
        ("benthic", "sunlight"),
        ("chambers", "plumes"),
        ("baffles", "oases"),
    ] {
        let cfg = RunConfig::from_toml(&test_v7_toml(layout, mode, 160)).expect("parse");
        let val = validate(cfg).expect("validate");
        let mut world = V7World::new(val).expect("world");
        let mut total_births = 0_u64;
        for _ in 0..30 {
            let s = world.step().expect("step");
            total_births += s.births;
            let tot = s.field_energy + s.organism_energy;
            let rel = s.ledger_residual.abs() / tot.max(1.0);
            assert!(
                rel < 1e-4,
                "INV-03 residual too large on {layout}: rel={rel:.3e}, res={:.3e}",
                s.ledger_residual
            );
            for o in world.organisms() {
                assert!(o.energy > V7_LYSIS_ENERGY_FLOOR && o.energy.is_finite());
            }
        }
        assert!(total_births > 0, "expected births on {layout}");

        // Checkpoint v10 roundtrip & bit-exact continuation
        let tmp = std::env::temp_dir().join(format!("test_v7_{layout}_ckpt.flv7"));
        let digest_before = world.state_digest();
        world.save_checkpoint_file(&tmp).expect("save ckpt");
        let mut loaded = V7World::load_checkpoint_file(&tmp).expect("load ckpt");
        assert_eq!(loaded.state_digest(), digest_before);
        let s1 = world.step().expect("step orig");
        let s2 = loaded.step().expect("step loaded");
        assert_eq!(s1.population, s2.population);
        assert_eq!(world.state_digest(), loaded.state_digest());
        let _ = std::fs::remove_file(&tmp);
    }
}

#[test]
fn v7_asymmetric_particle_life_drives_non_reciprocal_chaser_runner_motion() {
    let mut k_chaser = [0.0_f32; 16];
    k_chaser[1] = 1.5; // row 0, column 1: state 0 chases state 1
    k_chaser[4] = -1.5; // row 1, column 0: state 1 flees state 0
    let s0 = [1.0_f32, 0.0, 0.0, 0.0];
    let s1 = [0.0_f32, 1.0, 0.0, 0.0];
    assert!(interact_affinity_v7(s0, &k_chaser, s1) > 1.0);
    assert!(interact_affinity_v7(s1, &k_chaser, s0) < -1.0);
}

#[test]
fn v7_inv05_simultaneous_sharing_and_directional_predation_conserves_energy() {
    let mut toml = test_v7_toml("open", "uniform-sparse", 6);
    toml = toml.replace("power_per_area = 0.08", "power_per_area = 0.0");
    toml = toml.replace(
        "energy_decay_per_second = 0.04",
        "energy_decay_per_second = 0.0",
    );
    toml = toml.replace(
        "organic_decay_per_second = 0.02",
        "organic_decay_per_second = 0.0",
    );
    let cfg = RunConfig::from_toml(&toml).expect("parse");
    let val = validate(cfg).expect("validate");
    let mut world = V7World::new(val).expect("world");
    // Place victim surrounded by 5 predators facing inward + kin donor
    {
        let orgs = world.organisms_mut();
        orgs[0].pos = [32.0, 32.0];
        orgs[0].energy = 2.0;
        orgs[0].genome.gene_id = [1.0, 0.0, 0.0, 0.0];
        for (k, org) in (1_u32..).zip(&mut orgs[1..6]) {
            let ang = f64::from(k) * 1.25;
            org.pos = [32.0 + 0.95 * ang.cos(), 32.0 + 0.95 * ang.sin()];
            org.heading = ang + core::f64::consts::PI; // facing directly at victim 0!
            org.energy = 10.0;
            org.genome.gene_id = if k == 1 {
                [1.0, 0.0, 0.0, 0.0] // kin donor
            } else {
                [0.0, -1.0, 0.0, 0.0] // cyclic RPS non-kin predator (omega(gj, gi) = +1.0)
            };
        }
    }
    let summary = world.step().expect("step");
    let rel =
        summary.ledger_residual.abs() / (summary.field_energy + summary.organism_energy).max(1.0);
    assert!(rel < 1e-6, "INV-05/INV-03 violation: rel={rel:.3e}");
    assert!(
        summary.predation_flow > 0.0,
        "expected active directional predation"
    );
    assert!(
        summary.share_flow > 0.0,
        "expected active gap-junction sharing"
    );
}

#[test]
fn v7_inv03_conserves_energy_when_bin_exceeds_max_scan_singularity() {
    // Regression test: 120 organisms stacked on a single bin (> V7_MAX_SCAN = 80) with active
    // gap-junction sharing and directional predation must NEVER create energy out of thin air!
    let mut toml = test_v7_toml("open", "uniform-sparse", 120);
    toml = toml.replace("power_per_area = 0.08", "power_per_area = 0.0");
    toml = toml.replace(
        "energy_decay_per_second = 0.04",
        "energy_decay_per_second = 0.0",
    );
    toml = toml.replace(
        "organic_decay_per_second = 0.02",
        "organic_decay_per_second = 0.0",
    );
    let cfg = RunConfig::from_toml(&toml).expect("parse");
    let val = validate(cfg).expect("validate");
    let mut world = V7World::new(val).expect("world");
    {
        let orgs = world.organisms_mut();
        for (idx, o) in orgs.iter_mut().enumerate() {
            o.pos = [
                32.0 + (idx % 5) as f64 * 0.01,
                32.0 + (idx / 5) as f64 * 0.005,
            ];
            o.energy = if idx % 3 == 0 { 15.0 } else { 3.0 };
            o.genome.gene_id = if idx % 2 == 0 {
                [1.0, 0.0, 0.0, 0.0]
            } else {
                [0.0, -1.0, 0.0, 0.0]
            };
        }
    }
    let e_start = world.field.total_energy() + world.total_organism_energy();
    for _ in 0..10 {
        let s = world.step().expect("step");
        let total = s.field_energy + s.organism_energy;
        let rel = s.ledger_residual.abs() / total.max(1.0);
        assert!(
            rel < 1e-6,
            "INV-03 violated under >80-cell bin overflow: rel={rel:.3e}"
        );
        assert!(
            total <= e_start + 1e-3,
            "energy grew above closed-system start ({total} > {e_start})"
        );
    }
}

#[test]
fn v7_inv12_capacity_ceiling_is_strictly_enforced_on_cpu() {
    // Regression test: `initial_count == maximum_count` (and `maximum_count - 2`) with high energy
    // must NEVER exceed `maximum_count` on any tick (`INV-12`), and must refuse excess births cleanly.
    for (init_n, max_n) in [(64_u32, 64_u32), (62_u32, 64_u32)] {
        let mut toml = test_v7_toml("open", "oases", init_n);
        toml = toml.replace("maximum_count = 4096", &format!("maximum_count = {max_n}"));
        toml = toml.replace("initial_energy = 8.0", "initial_energy = 18.0");
        toml = toml.replace(
            "maximum_attempt_rate_per_second = 4.0",
            "maximum_attempt_rate_per_second = 40.0",
        );
        let cfg = RunConfig::from_toml(&toml).expect("parse");
        let val = validate(cfg).expect("validate");
        let mut world = V7World::new(val).expect("world");
        let mut total_refused = 0_u64;
        for _ in 0..8 {
            let s = world.step().expect("step");
            total_refused += s.refused_births;
            assert!(
                s.population <= max_n as usize,
                "INV-12 violated: pop={} > max_pop={max_n}",
                s.population
            );
            let tot = s.field_energy + s.organism_energy;
            let rel = s.ledger_residual.abs() / tot.max(1.0);
            assert!(
                rel < 1e-5,
                "INV-03 violated at capacity ceiling: rel={rel:.3e}"
            );
        }
        assert!(
            total_refused > 0,
            "expected explicit INV-12 birth refusals at ceiling ({init_n}/{max_n})"
        );
    }
}

#[test]
fn v7_inv08_pure_field_and_validation_cover_all_rebuilt_parameters() {
    // `style = "auto"` must be accepted by validation.
    let auto_toml =
        test_v7_toml("open", "oases", 16).replace("style = \"darkfield\"", "style = \"auto\"");
    let auto_cfg = RunConfig::from_toml(&auto_toml).expect("parse auto");
    validate(auto_cfg).expect("auto style must validate");

    // Negative new V7 parameters must be rejected.
    let mut bad = RunConfig::from_toml(&test_v7_toml("open", "oases", 16)).expect("parse");
    bad.v7.as_mut().expect("v7").physics.adhesion_strength = -1.0;
    assert!(
        validate(bad).is_err(),
        "negative adhesion_strength must be rejected"
    );

    let mut bad_tox = RunConfig::from_toml(&test_v7_toml("open", "oases", 16)).expect("parse");
    bad_tox.v7.as_mut().expect("v7").ecology.halo_toxicity_rate = f64::NAN;
    assert!(
        validate(bad_tox).is_err(),
        "NaN halo_toxicity_rate must be rejected"
    );

    // `inv08_pure_field` must be false if ANY pairwise law (including polarity_alignment or adhesion) is active.
    let mut cfg = RunConfig::from_toml(&test_v7_toml("open", "oases", 16)).expect("parse");
    let v7 = cfg.v7.as_mut().expect("v7");
    v7.physics.particle_life_enabled = false;
    v7.physics.repulsion_stiffness = 0.0;
    v7.ecology.predation_enabled = false;
    v7.ecology.share_conductance = 0.0;
    // Still has positive polarity_alignment and adhesion_strength -> NOT pure field!
    assert!(!v7.inv08_pure_field());
    v7.physics.polarity_alignment = 0.0;
    v7.physics.adhesion_strength = 0.0;
    v7.physics.kin_cohesion_bias = 0.0;
    v7.physics.aniso_membrane_strength = 0.0;
    assert!(v7.inv08_pure_field());
}

#[test]
fn v7_checkpoint_v10_rejects_oversized_organism_count_without_oom() {
    let cfg = RunConfig::from_toml(&test_v7_toml("open", "oases", 8)).expect("parse");
    let val = validate(cfg).expect("validate");
    let world = V7World::new(val).expect("world");
    let tmp = std::env::temp_dir().join("test_v7_corrupt_n_org.flv7");
    world.save_checkpoint_file(&tmp).expect("save");
    let mut raw = std::fs::read(&tmp).expect("read");
    // Locate inner payload right after 20-byte outer header + TOML
    let toml_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let payload_off = 20 + toml_len;
    // Patch n_org (bytes 48..56 of inner payload) to absurdly huge value 10_000_000 and re-sign SHA-256
    raw[payload_off + 48..payload_off + 56].copy_from_slice(&(10_000_000_u64).to_le_bytes());
    let body_len = raw.len() - 32;
    let digest = flife_core::canonical::Sha256Digest::of(&raw[..body_len]);
    raw[body_len..].copy_from_slice(digest.as_bytes());
    std::fs::write(&tmp, &raw).expect("rewrite");
    let err = V7World::load_checkpoint_file(&tmp).expect_err("must reject oversized n_org");
    let msg = err.to_string();
    assert!(
        msg.contains("maximum_count"),
        "expected maximum_count refusal, got: {msg}"
    );
    let _ = std::fs::remove_file(&tmp);
}
