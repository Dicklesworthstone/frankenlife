//! Gate G4 Apple Metal 3.0 parity, high-scale throughput, and `INV-09` GPU render
//! tests for `field-ecology-v7` ("Overdamped Equivariant Particle-NCA").

use std::time::Instant;

use flife_backend_metal::v7::{
    V7ColorMode, V7MetalOrganism, V7MetalWorld, V7RenderStyle,
};
use flife_core::ValidatedConfig;
use flife_engine::v7_world::{V7Organism, V7World};
use flife_genome::v7_mutation::V7Genome;

fn v7_test_toml(
    seed: u64,
    width: f64,
    grid: u32,
    initial_count: u32,
    max_count: u32,
    layout: &str,
    res_mode: &str,
) -> String {
    let gravity = if layout == "benthic" { 0.4 } else { 0.0 };
    format!(
        r##"
schema = "frankenlife.config.v1"
name = "v7-metal-g4"
model = "field-ecology-v7"
seed = {seed}

[world]
width = {width}
height = {width}
grid_width = {grid}
grid_height = {grid}
boundary = "periodic"
moment_channels = 4
field_dtype = "f32"
tick_numerator = 1
tick_denominator = 20
transport_scheme = "positive-five-point-v1"
diffusion = 1.6
decay_per_second = 0.03
stability_policy = "subcycle"
exchange_kernel = "grid-cic-v1"
tiny_energy_policy = "dissipate-and-record"
tiny_energy_threshold = 1.0e-12

[population]
initial_count = {initial_count}
maximum_count = {max_count}
initial_energy = 10.2
initial_velocity = "zero"
initial_positions = "uniform"
capacity_policy = "pause-before-commit"
automatic_reseed = false

[field_initialization]
energy_per_cell = 0.8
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
uptake_capacity_per_second = 2.6
uptake_half_saturation_density = 0.8
toxicity_sensitivity = 0.9
chemistry_evaluation = "per-granted-cell-packet"
motion_response_norm_limit = 16.0
maximum_acceleration = 20.0
drag_per_second = 1.6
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
initial_scale_world_units = 4.0
minimum_scale_world_units = 4.0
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
basal_energy_per_second = 0.28
sensor_energy_per_second_at_unit_scale = 0.0
sensor_unit_scale_world_units = 1.0
sensor_scale_cost_exponent = 1.0
neural_energy_per_parameter_evaluation = 1.0e-7
motion_energy_per_speed_squared_second = 0.01
birth_energy = 0.70

[emission]
gate_threshold = 0.55
maximum_fractional_rate_per_second = 0.35
transfer_efficiency = 0.90
direction_zero_threshold = 1.0e-6
zero_direction_policy = "no-emission-no-charge"
position = "post-motion"
visibility = "next-tick"

[reproduction]
maximum_attempt_rate_per_second = 1.0
minimum_parent_energy_before_attempt = 9.5
minimum_child_energy = 3.5
minimum_parent_energy_after_split = 3.5
minimum_child_fraction = 0.46
maximum_child_fraction = 0.50
cooldown_seconds = 1.5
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
maximum_logical_genome_bytes = 2147483648
maximum_allocated_genome_bytes = 2147483648
maximum_total_bytes = 4294967296
checkpoint_retained_bytes = 268435456
observer_pressure_policy = "drop-observer-or-pause-unchanged-world"

[presentation]
engine = "franken-manim"
width = 1080
height = 1080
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

[v7]
[v7.physics]
cell_radius = 0.55
interaction_radius = 3.2
repulsion_stiffness = 30.0
particle_life_enabled = true
particle_life_strength = 10.0
kin_cohesion_bias = 0.35
polarity_alignment = 1.4
drag_rate = 1.8
max_acceleration = 26.0
max_speed = 16.0
turn_rate_limit = 5.0
active_work_cost = 0.0005
excitable_signaling = true
state_update_rate = 0.30
gravity = {gravity}

[v7.field]
layout = "{layout}"
chamber_count_x = 2
chamber_count_y = 2
wall_thickness_cells = 2
slit_width_cells = 6
energy_diffusion = 1.6
energy_decay_per_second = 0.03
organic_decay_per_second = 0.015
scent_diffusion = 2.8
scent_decay_per_second = 0.45
scent_emit_rate = 0.65
scent_force_strength = 0.8

[v7.ecology]
resource_mode = "{res_mode}"
power_per_area = 0.14
source_count = 6
source_radius = 12.0
source_speed = 0.6
oasis_period_seconds = 60.0
background_fraction = 0.12
canopy_shading = 0.35
organic_uptake_multiplier = 2.2
share_conductance = 1.0
max_share_fraction = 0.25
predation_enabled = true
bite_rate_per_second = 2.4
kin_mismatch_threshold = 0.30
predation_efficiency = 0.72
contact_shield_strength = 0.65
senescence_scale_seconds = 320.0
senescence_max_multiplier = 6.0
somatic_weight_probability = 0.008
germline_weight_probability = 0.08
germline_split_probability = 0.22
crossover_probability = 0.25
weight_std = 0.09
interact_k_std = 0.12
gene_id_std = 0.04
asymmetric_state_kick = 0.12
"##
    )
}

fn to_metal_orgs(orgs: &[V7Organism]) -> Vec<V7MetalOrganism> {
    orgs.iter()
        .map(|o| V7MetalOrganism {
            id: o.id.get(),
            lineage: o.lineage.get(),
            generation: o.generation,
            age_ticks: o.age_ticks,
            cooldown_ticks: o.cooldown_ticks,
            pos: o.pos,
            vel: o.vel,
            heading: o.heading,
            energy: o.energy,
            last_de: o.last_de,
            last_contacts: o.last_contacts,
            last_kin_contacts: o.last_kin_contacts,
            last_bite: o.last_bite,
            last_share: o.last_share,
            state: o.state,
            prev_state: o.prev_state,
            gene_id: o.genome.gene_id,
            interact_k: o.genome.interact_k,
            weights_f16: o.genome.weights_f16.clone(),
        })
        .collect()
}

fn from_metal_orgs(orgs: Vec<V7MetalOrganism>) -> Vec<V7Organism> {
    orgs.into_iter()
        .map(|o| V7Organism {
            id: flife_core::ids::OrganismId::new(o.id),
            lineage: flife_core::ids::LineageId::new(o.lineage),
            generation: o.generation,
            age_ticks: o.age_ticks,
            cooldown_ticks: o.cooldown_ticks,
            pos: o.pos,
            vel: o.vel,
            heading: o.heading,
            energy: o.energy,
            last_de: o.last_de,
            last_contacts: o.last_contacts,
            last_kin_contacts: o.last_kin_contacts,
            last_bite: o.last_bite,
            last_share: o.last_share,
            state: o.state,
            prev_state: o.prev_state,
            genome: V7Genome {
                gene_id: o.gene_id,
                interact_k: o.interact_k,
                weights_f16: o.weights_f16,
            },
        })
        .collect()
}

#[test]
fn v7_gate_g4_cpu_metal_parity_across_all_four_layouts() {
    for &(layout, res_mode) in &[
        ("open", "oases"),
        ("benthic", "sunlight"),
        ("chambers", "plumes"),
        ("baffles", "oases"),
    ] {
        let toml = v7_test_toml(7701, 96.0, 48, 320, 2048, layout, res_mode);
        let validated = ValidatedConfig::from_toml(&toml).expect("valid v7 config");
        let mut cpu = V7World::new(validated.clone()).expect("cpu v7 world");
        let m_orgs = to_metal_orgs(cpu.organisms());
        let mut gpu = V7MetalWorld::new(
            validated,
            cpu.tick().get(),
            cpu.next_org_id_raw(),
            &cpu.field.planes,
            &cpu.field.barrier,
            &m_orgs,
        )
        .expect("metal v7 world");

        // 1. Single-tick tight Gate G4 parity (exact before multi-birth branching diverges)
        let s1 = cpu.step().expect("cpu tick 1");
        gpu.step().expect("gpu tick 1");
        let (gpu_planes_1, _, gpu_orgs_1) = gpu.snapshot_full().expect("gpu snap 1");
        let gpu_fe_1: f64 = gpu_planes_1[..(2 * 48 * 48)]
            .iter()
            .map(|&v| f64::from(v))
            .sum();
        let gpu_oe_1: f64 = gpu_orgs_1.iter().map(|o| o.energy).sum();

        assert_eq!(
            gpu.population(),
            s1.population,
            "layout={layout}/{res_mode} tick 1 pop mismatch"
        );
        let rel_fe1 = (gpu_fe_1 - s1.field_energy).abs() / s1.field_energy.max(1.0);
        let rel_oe1 = (gpu_oe_1 - s1.organism_energy).abs() / s1.organism_energy.max(1.0);
        assert!(
            rel_fe1 < 2e-4 && rel_oe1 < 2e-4,
            "layout={layout}/{res_mode} tick 1 parity failed: rel_fe={rel_fe1:.3e} rel_oe={rel_oe1:.3e}"
        );

        // 2. Multi-tick batched parity (24 more ticks -> tick 25)
        for _ in 0..24 {
            cpu.step().expect("cpu step");
        }
        gpu.step_n(24).expect("gpu step_n 24");

        let (gpu_planes_25, _, gpu_orgs_25) = gpu.snapshot_full().expect("gpu snap 25");
        let gpu_fe_25: f64 = gpu_planes_25[..(2 * 48 * 48)]
            .iter()
            .map(|&v| f64::from(v))
            .sum();
        let gpu_oe_25: f64 = gpu_orgs_25.iter().map(|o| o.energy).sum();
        let cpu_fe_25 = cpu.field.total_energy();
        let cpu_oe_25 = cpu.total_organism_energy();
        let cpu_tot = cpu_fe_25 + cpu_oe_25;
        let gpu_tot = gpu_fe_25 + gpu_oe_25;
        let rel_tot = (gpu_tot - cpu_tot).abs() / cpu_tot.max(1.0);
        let pop_diff = (gpu.population() as isize - cpu.organisms().len() as isize).unsigned_abs();
        let counters = gpu.read_counters().expect("gpu counters");

        eprintln!(
            "[G4 v7 {layout}/{res_mode}] tick=25 cpu_pop={} gpu_pop={} cpu_E={cpu_tot:.2} gpu_E={gpu_tot:.2} rel_E={rel_tot:.3e} births={} deaths={} refused={}",
            cpu.organisms().len(),
            gpu.population(),
            counters.births,
            counters.deaths,
            counters.refused_births
        );
        assert_eq!(counters.refused_births, 0);
        assert!(
            rel_tot < 2e-3,
            "layout={layout}/{res_mode} tick 25 total energy mismatch: rel={rel_tot:.3e}"
        );
        assert!(
            pop_diff <= 16,
            "layout={layout}/{res_mode} tick 25 pop diverged too far: cpu={} gpu={}",
            cpu.organisms().len(),
            gpu.population()
        );
        assert!(
            counters.births > 0,
            "layout={layout}/{res_mode} Gate G4 should exercise active births"
        );
    }
}

#[test]
fn v7_metal_high_scale_throughput_and_gpu_render_inv09() {
    // 250,000 live independent neural organisms in a spacious 800x800 ocean on Apple Silicon Metal 3.0!
    let toml = v7_test_toml(7709, 800.0, 256, 250_000, 400_000, "baffles", "oases");
    let validated = ValidatedConfig::from_toml(&toml).expect("valid high-scale v7 config");
    let mut cpu = V7World::new(validated.clone()).expect("cpu init 250k");
    let m_orgs = to_metal_orgs(cpu.organisms());
    let mut gpu = V7MetalWorld::new(
        validated,
        cpu.tick().get(),
        cpu.next_org_id_raw(),
        &cpu.field.planes,
        &cpu.field.barrier,
        &m_orgs,
    )
    .expect("metal init 250k");

    // Warmup 16 ticks, then benchmark 64 ticks
    gpu.step_n(16).expect("warmup 16");
    let t0 = Instant::now();
    gpu.step_n(64).expect("bench 64");
    let sim_dt = t0.elapsed().as_secs_f64();
    let tps = 64.0 / sim_dt;

    // Capture canonical state digest BEFORE rendering (`INV-09`)
    let (planes_before, next_id_before, orgs_before) = gpu.snapshot_full().expect("snap before");
    cpu.replace_state(
        flife_core::clock::Tick::new(gpu.tick()),
        next_id_before,
        planes_before,
        from_metal_orgs(orgs_before),
    )
    .expect("sync before");
    let digest_before = cpu.state_digest();

    // Benchmark all 3 GPU-native render modes at 1080x1080
    let tr0 = Instant::now();
    let df_rgba = gpu
        .render_frame_rgba8(
            1080,
            1080,
            400.0,
            400.0,
            1.0,
            V7RenderStyle::Darkfield,
            V7ColorMode::Bioelectric,
            true,
            1.35,
        )
        .expect("darkfield render");
    let df_ms = tr0.elapsed().as_secs_f64() * 1e3;

    let tr1 = Instant::now();
    let vor_rgba = gpu
        .render_frame_rgba8(
            1080,
            1080,
            400.0,
            400.0,
            24.0,
            V7RenderStyle::OrganicVoronoi,
            V7ColorMode::Bioelectric,
            true,
            1.15,
        )
        .expect("voronoi render");
    let vor_ms = tr1.elapsed().as_secs_f64() * 1e3;

    let tr2 = Instant::now();
    let raw_rgba = gpu
        .render_frame_rgba8(
            1080,
            1080,
            400.0,
            400.0,
            1.0,
            V7RenderStyle::RawEnergy,
            V7ColorMode::Bioelectric,
            true,
            1.0,
        )
        .expect("raw render");
    let raw_ms = tr2.elapsed().as_secs_f64() * 1e3;

    // Verify INV-09 bit-for-bit identical scientific state after rendering all 3 modes!
    let (planes_after, next_id_after, orgs_after) = gpu.snapshot_full().expect("snap after");
    cpu.replace_state(
        flife_core::clock::Tick::new(gpu.tick()),
        next_id_after,
        planes_after,
        from_metal_orgs(orgs_after),
    )
    .expect("sync after");
    let digest_after = cpu.state_digest();
    assert_eq!(
        digest_before, digest_after,
        "INV-09 violation: GPU rendering altered committed scientific state!"
    );

    // Check darkfield has both pitch-black void and luminous non-black organisms
    assert_eq!(df_rgba.len(), 1080 * 1080 * 4);
    assert_eq!(vor_rgba.len(), 1080 * 1080 * 4);
    assert_eq!(raw_rgba.len(), 1080 * 1080 * 4);
    let df_lit = df_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 20 || px[1] > 20 || px[2] > 20)
        .count();
    let df_black = df_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] == 0 && px[1] == 0 && px[2] == 0)
        .count();
    let vor_lit = vor_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 15 || px[1] > 15 || px[2] > 15)
        .count();

    eprintln!(
        "[V7 METAL 250k BENCH on {}] pop={} tps={tps:.1} steps/s ({:.2} ms/step) | 1080p GPU render: darkfield={df_ms:.1}ms (lit={df_lit}, black={df_black}), voronoi24x={vor_ms:.1}ms (lit={vor_lit}), raw={raw_ms:.1}ms | INV-09=EXACT",
        gpu.device_name(),
        gpu.population(),
        1e3 / tps
    );
    assert!(df_lit > 10_000 && df_black > 10_000);
    assert!(vor_lit > 100);
}

#[test]
fn v7_metal_multi_tick_explosive_growth_and_source_limit_refusal() {
    // 1. Explosive multi-tick growth (>2x inside a single 32-tick GPU command buffer) must never
    // under-dispatch organisms, leak genome slots, or exceed `maximum_count` (`INV-12`).
    let mut toml = v7_test_toml(7717, 96.0, 48, 200, 2048, "open", "oases");
    toml = toml.replace("initial_energy = 10.2", "initial_energy = 24.0");
    toml = toml.replace("cooldown_seconds = 1.5", "cooldown_seconds = 0.25");
    toml = toml.replace(
        "maximum_attempt_rate_per_second = 1.0",
        "maximum_attempt_rate_per_second = 40.0",
    );
    let validated = ValidatedConfig::from_toml(&toml).expect("valid growth config");
    let cpu = V7World::new(validated.clone()).expect("cpu init");
    let m_orgs = to_metal_orgs(cpu.organisms());
    let mut gpu = V7MetalWorld::new(
        validated,
        cpu.tick().get(),
        cpu.next_org_id_raw(),
        &cpu.field.planes,
        &cpu.field.barrier,
        &m_orgs,
    )
    .expect("metal init");
    gpu.step_n(32).expect("gpu step_n 32");
    assert!(
        gpu.population() > 400,
        "expected >2x population doubling inside single 32-tick chunk, got {}",
        gpu.population()
    );
    assert!(gpu.population() <= 2048);
    let (_, _, orgs) = gpu.snapshot_full().expect("snap full");
    assert_eq!(orgs.len(), gpu.population());
    for o in &orgs {
        assert!(o.energy.is_finite() && o.energy > 0.35);
    }

    // 2. Explicit refusal when `source_count > 64` (never silently truncate sources on Metal!).
    let over_src_toml = v7_test_toml(7718, 96.0, 48, 32, 128, "open", "oases")
        .replace("source_count = 6", "source_count = 65");
    let over_val = ValidatedConfig::from_toml(&over_src_toml).expect("valid cpu config");
    let cpu_over = V7World::new(over_val.clone()).expect("cpu over");
    let m_over = to_metal_orgs(cpu_over.organisms());
    let res = V7MetalWorld::new(
        over_val,
        0,
        cpu_over.next_org_id_raw(),
        &cpu_over.field.planes,
        &cpu_over.field.barrier,
        &m_over,
    );
    assert!(
        res.is_err(),
        "V7MetalWorld::new must refuse source_count > 64 rather than silently truncating"
    );
}

#[test]
fn v7_metal_64bit_id_wrap_and_widescreen_viewport_render() {
    // 1. Cross the exact 2^32 OrganismId boundary inside one batched GPU step: every born
    // organism must get a strictly unique 64-bit ID (`INV-07`, zero carry race).
    let mut toml = v7_test_toml(7721, 96.0, 48, 120, 2048, "open", "oases");
    toml = toml.replace("initial_energy = 10.2", "initial_energy = 24.0");
    toml = toml.replace("cooldown_seconds = 1.5", "cooldown_seconds = 0.25");
    toml = toml.replace(
        "maximum_attempt_rate_per_second = 1.0",
        "maximum_attempt_rate_per_second = 40.0",
    );
    let validated = ValidatedConfig::from_toml(&toml).expect("valid wrap config");
    let cpu = V7World::new(validated.clone()).expect("cpu init");
    let m_orgs = to_metal_orgs(cpu.organisms());
    let start_next_id = u64::from(u32::MAX) - 12;
    let mut gpu = V7MetalWorld::new(
        validated,
        0,
        start_next_id,
        &cpu.field.planes,
        &cpu.field.barrier,
        &m_orgs,
    )
    .expect("metal init near 2^32");
    gpu.step_n(16).expect("step across 2^32 boundary");
    let (_, next_id_after, orgs) = gpu.snapshot_full().expect("snapshot after wrap");
    assert!(
        next_id_after > u64::from(u32::MAX) + 8,
        "expected births to cross 2^32 cleanly, next_id={next_id_after}"
    );
    let mut seen = std::collections::HashSet::with_capacity(orgs.len());
    for o in &orgs {
        assert!(
            seen.insert(o.id),
            "INV-07 violated across 2^32 wrap: duplicate organism id {}",
            o.id
        );
    }

    // 2. Widescreen 16:9 viewport render (`render_frame_viewport_rgba8`) with square pixels.
    let wide_vor = gpu
        .render_frame_viewport_rgba8(
            640,
            360,
            48.0,
            48.0,
            64.0,
            36.0,
            V7RenderStyle::OrganicVoronoi,
            V7ColorMode::Bioelectric,
            true,
            1.35,
        )
        .expect("widescreen 16:9 voronoi");
    assert_eq!(wide_vor.len(), 640 * 360 * 4);
    let lit = wide_vor
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 4 || px[1] > 4 || px[2] > 4)
        .count();
    assert!(lit > 500, "widescreen voronoi must render lit cells, got {lit}");

    // 3. Benthic (`clamp_y`) out-of-bounds darkfield & voronoi must return pure black void (no wall smear).
    let benthic_toml = v7_test_toml(7722, 96.0, 48, 64, 512, "benthic", "sunlight");
    let benthic_val = ValidatedConfig::from_toml(&benthic_toml).expect("valid benthic");
    let b_cpu = V7World::new(benthic_val.clone()).expect("benthic cpu");
    let b_orgs = to_metal_orgs(b_cpu.organisms());
    let mut b_gpu = V7MetalWorld::new(
        benthic_val,
        0,
        b_cpu.next_org_id_raw(),
        &b_cpu.field.planes,
        &b_cpu.field.barrier,
        &b_orgs,
    )
    .expect("benthic metal");
    for style in [V7RenderStyle::Darkfield, V7RenderStyle::OrganicVoronoi] {
        // Camera centered on y = 0.0 -> top half of frame has wy_raw < 0 (strictly out of bounds).
        let rgba = b_gpu
            .render_frame_viewport_rgba8(
                256,
                256,
                48.0,
                0.0,
                48.0,
                48.0,
                style,
                V7ColorMode::Bioelectric,
                true,
                1.35,
            )
            .expect("benthic oob render");
        let top_row = &rgba[0..256 * 4];
        assert!(
            top_row
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| px[0] == 0 && px[1] == 0 && px[2] == 0),
            "benthic out-of-bounds top row must be pure black void in {style:?}"
        );
    }

    // 4. `render_frame_rgba8` on a 16:9 widescreen frame preserves square pixels, and non-finite
    //    camera centers are refused with `CoreError::NumericalInvalid`.
    let wide_iso = gpu
        .render_frame_rgba8(
            640,
            360,
            48.0,
            48.0,
            2.0,
            V7RenderStyle::OrganicVoronoi,
            V7ColorMode::Bioelectric,
            true,
            1.35,
        )
        .expect("16:9 render_frame_rgba8 must succeed with square pixels");
    assert_eq!(wide_iso.len(), 640 * 360 * 4);
    assert!(
        wide_iso
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 4 || px[1] > 4 || px[2] > 4)
            .count()
            > 500
    );
    let nan_err = gpu
        .render_frame_viewport_rgba8(
            64,
            64,
            f32::NAN,
            48.0,
            48.0,
            48.0,
            V7RenderStyle::Darkfield,
            V7ColorMode::Bioelectric,
            true,
            1.35,
        )
        .expect_err("non-finite cam_x must be refused");
    assert!(matches!(nan_err, flife_core::CoreError::NumericalInvalid { .. }));

    // 5. Widescreen 16:9 at zoom=1.0 on a square `baffles` world must leave pure black void in
    //    the pillarbox margins (zero ghost granite walls or duplicated torus strips!).
    let baffles_toml = v7_test_toml(7723, 96.0, 48, 64, 512, "baffles", "oases");
    let baffles_val = ValidatedConfig::from_toml(&baffles_toml).expect("valid baffles");
    let bf_cpu = V7World::new(baffles_val.clone()).expect("baffles cpu");
    let bf_orgs = to_metal_orgs(bf_cpu.organisms());
    let mut bf_gpu = V7MetalWorld::new(
        baffles_val,
        0,
        bf_cpu.next_org_id_raw(),
        &bf_cpu.field.planes,
        &bf_cpu.field.barrier,
        &bf_orgs,
    )
    .expect("baffles metal");
    for style in [
        V7RenderStyle::Darkfield,
        V7RenderStyle::OrganicVoronoi,
        V7RenderStyle::RawEnergy,
    ] {
        let frame = bf_gpu
            .render_frame_rgba8(
                320,
                180,
                48.0,
                48.0,
                1.0,
                style,
                V7ColorMode::Bioelectric,
                true,
                1.35,
            )
            .expect("16:9 zoom=1.0 baffles render");
        // Leftmost 20 columns and rightmost 20 columns are strictly outside [-ww/2, +ww/2]
        // (180x180 centered inside 320x180 leaves 70px pillarboxes on each side).
        for y in 0..180 {
            for x in (0..20).chain(300..320) {
                let off = (y * 320 + x) * 4;
                assert_eq!(
                    &frame[off..off + 3],
                    &[0, 0, 0],
                    "pillarbox pixel ({x},{y}) must be pure black void in {style:?}"
                );
            }
        }
    }
}

#[test]
fn v7_metal_inspect_nearest_seam_benthic_and_lineage_handoff() {
    // 1. Toroidal seam-wrap pick + deterministic tie-break + lineage-heir handoff.
    let toml = v7_test_toml(7731, 64.0, 32, 8, 64, "open", "oases");
    let val = ValidatedConfig::from_toml(&toml).expect("valid open");
    let cpu = V7World::new(val.clone()).expect("cpu open");
    let mut orgs = to_metal_orgs(cpu.organisms());
    // Place org 0 right inside the right seam (x=63.9, y=63.9), org 1 & 2 tied at (20.0, 20.0),
    // and org 3 & 4 sharing lineage 9001 with distinct energies (org 4 higher energy).
    orgs[0].id = 100;
    orgs[0].pos = [63.9, 63.9];
    orgs[1].id = 205;
    orgs[1].pos = [20.0, 20.0];
    orgs[2].id = 201;
    orgs[2].pos = [20.0, 20.0];
    orgs[3].id = 301;
    orgs[3].lineage = 9001;
    orgs[3].energy = 6.0;
    orgs[3].pos = [32.0, 32.0];
    orgs[4].id = 302;
    orgs[4].lineage = 9001;
    orgs[4].energy = 14.5;
    orgs[4].pos = [35.0, 35.0];
    // Move remaining orgs away from the probe points.
    for (idx, o) in orgs.iter_mut().enumerate().skip(5) {
        o.id = 500 + idx as u64;
        o.lineage = 500 + idx as u64;
        o.pos = [48.0, 48.0];
    }

    let gpu = V7MetalWorld::new(
        val,
        0,
        1000,
        &cpu.field.planes,
        &cpu.field.barrier,
        &orgs,
    )
    .expect("open metal");

    // Toroidal wrap pick: query (0.05, 0.05) is sqrt(0.15^2 + 0.15^2) ~= 0.212 away from (63.9, 63.9)!
    let picked = gpu
        .inspect_nearest_organism(0.05, 0.05, 0.5)
        .expect("toroidal seam pick")
        .expect("must find org across toroidal seam");
    assert_eq!(picked.id, 100);

    // Deterministic tie-break: org 201 beats org 205 at identical position (20.0, 20.0).
    let tied = gpu
        .inspect_nearest_organism(20.0, 20.0, 0.25)
        .expect("tie pick")
        .expect("must pick tied org");
    assert_eq!(tied.id, 201);

    // Out-of-radius query returns None cleanly.
    assert!(
        gpu.inspect_nearest_organism(10.0, 10.0, 0.5)
            .expect("empty pick")
            .is_none()
    );

    // Non-finite or negative radius query is refused explicitly.
    assert!(gpu.inspect_nearest_organism(f32::NAN, 10.0, 1.0).is_err());
    assert!(gpu.inspect_nearest_organism(10.0, 10.0, -0.1).is_err());

    // Exact lookup by ID returns handed_off == false.
    let (exact, handed_off) = gpu
        .inspect_organism_by_id(301, Some(9001))
        .expect("exact lookup")
        .expect("must find 301");
    assert_eq!(exact.id, 301);
    assert!(!handed_off);

    // Missing ID with no lineage fallback returns None.
    assert!(
        gpu.inspect_organism_by_id(999_999, None)
            .expect("missing lookup")
            .is_none()
    );

    // Missing ID WITH lineage fallback hands off to highest-energy living heir (id=302, E=14.5).
    let (heir, handed) = gpu
        .inspect_organism_by_id(999_999, Some(9001))
        .expect("heir handoff")
        .expect("must hand off to living lineage heir");
    assert_eq!(heir.id, 302);
    assert_eq!(heir.lineage, 9001);
    assert!(handed);

    // Targeted weight dump matches full snapshot bit-for-bit, and absent ID returns None.
    let dumped = gpu
        .inspect_organism_weights(302)
        .expect("inspect weights 302")
        .expect("must dump weights for living org 302");
    assert_eq!(dumped.id, 302);
    assert_eq!(dumped.weights_f16, orgs[4].weights_f16);
    assert_eq!(dumped.gene_id, orgs[4].gene_id);
    assert_eq!(dumped.interact_k, orgs[4].interact_k);
    assert!(
        gpu.inspect_organism_weights(999_999)
            .expect("missing weight dump")
            .is_none()
    );

    // 2. Benthic layout must NOT wrap Y across top/bottom void boundaries.
    let benthic_toml = v7_test_toml(7732, 64.0, 32, 4, 32, "benthic", "sunlight");
    let bval = ValidatedConfig::from_toml(&benthic_toml).expect("valid benthic");
    let bcpu = V7World::new(bval.clone()).expect("cpu benthic");
    let mut borgs = to_metal_orgs(bcpu.organisms());
    borgs[0].id = 401;
    borgs[0].pos = [32.0, 63.8];
    for (idx, o) in borgs.iter_mut().enumerate().skip(1) {
        o.id = 402 + idx as u64;
        o.pos = [32.0, 32.0];
    }
    let bgpu = V7MetalWorld::new(
        bval,
        0,
        1000,
        &bcpu.field.planes,
        &bcpu.field.barrier,
        &borgs,
    )
    .expect("benthic metal");
    assert!(
        bgpu.inspect_nearest_organism(32.0, 0.1, 1.0)
            .expect("benthic no Y wrap")
            .is_none(),
        "benthic layout must NOT wrap Y across top/bottom boundary"
    );
    assert_eq!(
        bgpu.inspect_nearest_organism(32.0, 63.6, 1.0)
            .expect("benthic local pick")
            .expect("must find benthic org locally")
            .id,
        401
    );
}
