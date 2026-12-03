//! Headless `field-ecology-v7` ("Overdamped Equivariant Particle-NCA") CLI orchestration:
//! - Checkpoint v10 (`FLV7FILE` / `FLV7CK10`) creation, resumption & `--ab KEY=VALUE` switchboard
//! - Reference CPU & 100% GPU-resident Apple Silicon Metal 3.0 execution (`150+` steps/s at `400k` cells)
//! - GPU-native `INV-09` darkfield bioluminescence, organic Voronoi microscopy, raw-field PNGs &
//!   zero-intermediate-disk piped `ffmpeg` 1080p60 / 4K60 MP4 encoding
//! - Un-gameable Deterministic 4-Axis Emergence Scorecard (with true topological hollow-lumen
//!   cavity detection, thin-membrane vs solid-blob discrimination, chemotaxis, internal tissue
//!   streaming, and clonal bioelectric wave excitability)
//! - Head-to-Head Neutral-Arena Darwinian Survival Tournament (`early.flv7` vs `late.flv7`)

use std::collections::{BTreeMap, VecDeque};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, Stdio};
use std::time::Instant;

use flife_backend_metal::v7::{
    V7ColorMode, V7MetalOrganism, V7MetalRenderCell, V7MetalWorld, V7RenderStyle,
};
use flife_core::clock::Tick;
use flife_core::ids::{LineageId, OrganismId};
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v7::V7Config;
use flife_core::{ConfigIssue, CoreError, RunConfig, ValidatedConfig, validate};
use flife_engine::v7_world::{V7_LYSIS_ENERGY_FLOOR, V7Organism, V7World};
use flife_genome::v7_mutation::V7Genome;
use fmn_codec::CompressionLevel;
use serde::Serialize;

use crate::camera::CameraPath;

const V7_PLANE_E_AMB: usize = 0;
const V7_PLANE_E_ORG: usize = 1;
const V7_STATE_LEN: usize = 4;

#[inline]
fn dot4_v7(a: [f32; V7_STATE_LEN], b: [f32; V7_STATE_LEN]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// Founding overrides and modular `--ab KEY=VALUE` experiment switches for `v7`.
#[derive(Debug, Clone, Default)]
pub struct V7InitOverrides {
    /// Override model (`field-ecology-v7`, `-chemistry-only`, `-fresh-offspring`, `-fixed-controller`).
    pub model: Option<String>,
    /// Override world seed.
    pub seed: Option<u64>,
    /// Override initial organism count.
    pub initial_count: Option<u32>,
    /// Override maximum organism count.
    pub maximum_count: Option<u32>,
    /// Override square grid resolution (`G_x = G_y`).
    pub grid_size: Option<u32>,
    /// Override square world side (`W = H`).
    pub world_size: Option<f64>,
    /// Override barrier layout (`open`, `benthic`, `chambers`, `baffles`).
    pub layout: Option<String>,
    /// Repeatable modular A/B switches (`KEY=VALUE`).
    pub ab_switches: Vec<String>,
}

impl V7InitOverrides {
    /// True when no overrides were provided.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.model.is_none()
            && self.seed.is_none()
            && self.initial_count.is_none()
            && self.maximum_count.is_none()
            && self.grid_size.is_none()
            && self.world_size.is_none()
            && self.layout.is_none()
            && self.ab_switches.is_empty()
    }
}

/// Top macro-colony summary for camera targeting & inspection.
#[derive(Debug, Clone, Serialize)]
pub struct V7TopBody {
    /// Number of touching kin cells in this body.
    pub size: usize,
    /// Periodic center of mass `[x, y]` in world units.
    pub com: [f64; 2],
    /// Collective center-of-mass speed (`world_units / s`).
    pub com_speed: f64,
    /// Fraction of cells in this body that lie on thin 1–2 cell membranes/filaments (`1..=4` kin contacts).
    pub thin_membrane_frac: f64,
    /// Within-body bioelectric state differentiation (`mean std(s[0..4])`).
    pub state_std: f64,
    /// Mean internal velocity shear (`RMS(|v_i - v_com|)`) measuring fluid streaming vs rigid marbles.
    pub internal_shear: f64,
    /// Dominant founder lineage ID in this body.
    pub dominant_lineage: u64,
    /// Mean mitotic generation inside this body.
    pub mean_generation: f64,
}

/// Un-gameable Deterministic 4-Axis Emergence & Morphology Scorecard (`INV-09` pure read-only).
#[derive(Debug, Clone, Serialize)]
pub struct V7EmergenceScorecard {
    /// Record schema tag.
    pub schema: &'static str,
    /// Model name.
    pub model: String,
    /// World seed.
    pub seed: u64,
    /// Committed simulation tick.
    pub tick: u64,
    /// Canonical SHA-256 world digest (`""` on live GPU probes).
    pub digest: String,
    /// Total live organisms.
    pub population: usize,

    // ── Axis 1: Hollow-Lumen & Thin-Membrane Morphology ──
    /// Cohesive kin bodies with `size >= 50`.
    pub body_count_ge_50: usize,
    /// Cohesive kin bodies with `size >= 300`.
    pub body_count_ge_300: usize,
    /// Cohesive kin bodies with `size >= 2000`.
    pub body_count_ge_2000: usize,
    /// Largest single cohesive kin body (cells).
    pub max_body_size: usize,
    /// Fraction of live cells in bodies of `size >= 50`.
    pub frac_biomass_ge_50: f64,
    /// Fraction of clustered cells with `kin_contacts` in `1..=4` (thin membranes / filaments).
    pub thin_membrane_frac: f64,
    /// Fraction of clustered cells with `kin_contacts >= 6` (jammed solid interior penalty).
    pub solid_interior_frac: f64,
    /// Number of topologically enclosed hollow lumens / vacuoles surrounded by living walls.
    pub enclosed_lumen_count: usize,
    /// Fraction of world area inside enclosed hollow lumens.
    pub enclosed_lumen_area_frac: f64,
    /// Fraction of world area that is dark empty ocean (`occ == 0` outside organisms).
    pub empty_ocean_frac: f64,

    // ── Axis 2: Locomotion, Chemotaxis & Internal Tissue Streaming ──
    /// Mean instantaneous organism speed (`world_units / s`).
    pub mean_speed: f64,
    /// 90th-percentile instantaneous speed (`world_units / s`).
    pub p90_speed: f64,
    /// Biomass-weighted center-of-mass speed of bodies with `size >= 50`.
    pub body_com_speed: f64,
    /// Mean cosine alignment `dot(v_hat, grad(E)_hat)` measuring active food-gradient pursuit.
    pub food_grad_alignment: f64,
    /// Local kin velocity cosine coherence (distinguishes coordinated motion from Brownian noise).
    pub local_vel_coherence: f64,
    /// Mean internal velocity shear inside bodies (`size >= 50`) — living cellular streaming.
    pub internal_shear_rms: f64,

    // ── Axis 3: Excitable Bioelectric Differentiation & Waves ──
    /// Mean within-clonal-body `std(state[0..4])` (epigenetic cell-type specialization).
    pub clonal_state_std: f64,
    /// Temporal bioelectric wave excitability `RMS(state - prev_state)`.
    pub state_rms_delta: f64,
    /// Mean genetic identity purity inside bodies (`size >= 50`, guards against confetti foam).
    pub body_gene_coherence: f64,

    // ── Axis 4: Trophic Ecology & Evolutionary Depth ──
    /// Surviving distinct founder lineages.
    pub active_lineages: usize,
    /// Shannon entropy of surviving lineage distribution (bits).
    pub lineage_shannon_entropy: f64,
    /// Active hunters (`bite_gate > 0.55`).
    pub active_predator_frac: f64,
    /// Active gap-junction sharers (`share_gate > 0.55`).
    pub active_sharer_frac: f64,
    /// Mean evolutionary generation.
    pub mean_generation: f64,
    /// Maximum evolutionary generation.
    pub max_generation: u32,
    /// Total conserved field energy (`E_amb + E_org`).
    pub field_energy: f64,
    /// Total conserved organism energy.
    pub organism_energy: f64,

    // ── Sub-scores (`0..100`) & Overall Anti-Gaming Verdict ──
    /// Axis 1 morphology score (`0..100`).
    pub morphology_score: f64,
    /// Axis 2 agency & flow score (`0..100`).
    pub agency_flow_score: f64,
    /// Axis 3 excitable bioelectric differentiation score (`0..100`).
    pub bioelectric_score: f64,
    /// Axis 4 trophic ecology & depth score (`0..100`).
    pub ecology_score: f64,
    /// Composite un-gameable lifelike score (`0..100`).
    pub total_score: f64,
    /// Anti-gaming diagnosis (`PASS_FRASER_LIFELIKE`, `DEVELOPING_TISSUE`, `SOLID_BLOB_TRAP`, `UNIFORM_DUST`, `FROZEN_STATE`, `CONFETTI_FOAM`, `EXTINCT`).
    pub verdict: &'static str,
    /// Top 12 macro-bodies sorted by size (for inspection & camera dive targeting).
    pub top_bodies: Vec<V7TopBody>,
}

/// Result of a Head-to-Head Neutral-Arena Darwinian Survival Tournament (`early` vs `late`).
#[derive(Debug, Clone, Serialize)]
pub struct V7TournamentReport {
    /// Record schema tag.
    pub schema: &'static str,
    /// Early ancestor checkpoint path.
    pub early_ckpt: String,
    /// Late evolved checkpoint path.
    pub late_ckpt: String,
    /// Early checkpoint source tick.
    pub early_source_tick: u64,
    /// Early checkpoint mean generation.
    pub early_source_mean_gen: f64,
    /// Late checkpoint source tick.
    pub late_source_tick: u64,
    /// Late checkpoint mean generation.
    pub late_source_mean_gen: f64,
    /// Equal sampled headcount per cohort at arena tick 0.
    pub sampled_per_cohort: usize,
    /// Neutral arena ticks simulated.
    pub arena_ticks: u64,
    /// Backend used (`metal` or `cpu`).
    pub backend: String,
    /// Final headcount of early ancestors.
    pub early_final_pop: usize,
    /// Final headcount of late evolved descendants.
    pub late_final_pop: usize,
    /// Final total energy biomass of early ancestors.
    pub early_final_biomass: f64,
    /// Final total energy biomass of late evolved descendants.
    pub late_final_biomass: f64,
    /// Late cohort's share of total surviving population (`0..1`).
    pub late_pop_share: f64,
    /// Late cohort's share of total surviving biomass (`0..1`).
    pub late_biomass_share: f64,
    /// Capacity-refused births during tournament (`INV-12` — must be `0`).
    pub refused_births: u64,
    /// Wall clock seconds for the tournament.
    pub wall_seconds: f64,
    /// Objective verdict (`DARWINIAN_DOMINANCE`, `DARWINIAN_ADVANTAGE`, `NEUTRAL_OR_DRIFT`, `EARLY_WON`).
    pub verdict: &'static str,
}

/// Options for `flife v7 run`.
#[derive(Debug, Clone)]
pub struct V7RunOptions {
    /// Execution backend (`"metal"` or `"cpu"`).
    pub backend: String,
    /// Number of ticks to advance.
    pub ticks: u64,
    /// Telemetry / scorecard print interval (`0` = only at end).
    pub report_every: u64,
    /// Optional output Checkpoint v10 path written at completion.
    pub out_ckpt: Option<PathBuf>,
    /// Optional periodic Checkpoint v10 directory (`ckpt_{tick:08}.flv7`).
    pub snapshot_dir: Option<PathBuf>,
    /// Interval in ticks between periodic checkpoints.
    pub snapshot_every: u64,
    /// Optional periodic GPU PNG preview directory (`preview_{tick:08}.png`).
    pub render_dir: Option<PathBuf>,
    /// Interval in ticks between GPU PNG previews.
    pub render_every: u64,
    /// Preview render size (square pixels).
    pub render_size: u32,
    /// Preview render style.
    pub render_style: V7RenderStyle,
    /// Preview color mode.
    pub color_mode: V7ColorMode,
    /// Preview HDR exposure.
    pub exposure: f32,
    /// Show Neumann barriers in renders.
    pub show_barriers: bool,
}

/// Summary returned when `flife v7 run` completes.
#[derive(Debug, Clone, Serialize)]
pub struct V7RunSummary {
    /// Backend used.
    pub backend: String,
    /// Device name (`Apple M5 Ultra` or `cpu-reference`).
    pub device: String,
    /// Starting tick.
    pub start_tick: u64,
    /// Ending tick.
    pub end_tick: u64,
    /// Wall clock duration in seconds.
    pub wall_seconds: f64,
    /// Sustained simulation throughput (`ticks / wall_seconds`).
    pub ticks_per_second: f64,
    /// Cumulative births during run.
    pub births: u64,
    /// Cumulative somatic births during run.
    pub somatic_births: u64,
    /// Cumulative deaths during run.
    pub deaths: u64,
    /// Cumulative refused births (`INV-12`).
    pub refused_births: u64,
    /// Final emergence scorecard.
    pub scorecard: V7EmergenceScorecard,
}

/// Per-frame telemetry record emitted by `flife v7 batch-render`.
#[derive(Debug, Clone, Serialize)]
pub struct V7FrameRecord {
    /// Zero-based video frame index.
    pub frame: usize,
    /// Simulation tick of this frame.
    pub tick: u64,
    /// Live organism count.
    pub live: usize,
    /// Camera center `[x, y]` in world units.
    pub center: [f64; 2],
    /// Camera zoom factor.
    pub zoom: f64,
}

/// Parse V7 render style slug (`auto`, `darkfield`, `organic-voronoi`, `voronoi`, `raw-energy`, `raw-scent`).
///
/// # Errors
/// Returns [`CoreError`] on unknown style name.
pub fn parse_v7_style(raw: &str) -> Result<V7RenderStyle, CoreError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(V7RenderStyle::Auto),
        "darkfield" | "dark" => Ok(V7RenderStyle::Darkfield),
        "organic-voronoi" | "voronoi" | "microscope" => Ok(V7RenderStyle::OrganicVoronoi),
        "raw-energy" | "energy" => Ok(V7RenderStyle::RawEnergy),
        "raw-scent" | "scent" => Ok(V7RenderStyle::RawScent),
        other => Err(CoreError::StateConflict {
            operation: "parse v7 style",
            detail: format!(
                "unknown style `{other}`, expected auto|darkfield|organic-voronoi|raw-energy|raw-scent"
            ),
        }),
    }
}

/// Parse V7 color mode slug (`bioelectric`, `genome`, `trophic`, `velocity`).
///
/// # Errors
/// Returns [`CoreError`] on unknown color mode.
pub fn parse_v7_color(raw: &str) -> Result<V7ColorMode, CoreError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bioelectric" | "state" | "default" => Ok(V7ColorMode::Bioelectric),
        "genome" | "lineage" | "kin" => Ok(V7ColorMode::Genome),
        "trophic" | "role" => Ok(V7ColorMode::Trophic),
        "velocity" | "flow" => Ok(V7ColorMode::Velocity),
        other => Err(CoreError::StateConflict {
            operation: "parse v7 color",
            detail: format!("unknown color mode `{other}`, expected bioelectric|genome|trophic|velocity"),
        }),
    }
}

/// Apply founding overrides and `--ab KEY=VALUE` switches to a parsed `RunConfig`.
///
/// # Errors
/// Returns [`CoreError`] on invalid key/value syntax or failed validation.
pub fn apply_v7_overrides(
    cfg: &mut RunConfig,
    overrides: &V7InitOverrides,
) -> Result<ValidatedConfig, CoreError> {
    if let Some(ref m) = overrides.model {
        cfg.model.clone_from(m);
    }
    if let Some(s) = overrides.seed {
        cfg.seed = s;
    }
    if let Some(n) = overrides.initial_count {
        cfg.population.initial_count = n;
        if cfg.population.maximum_count < n {
            cfg.population.maximum_count = n.saturating_mul(2);
        }
    }
    if let Some(m) = overrides.maximum_count {
        cfg.population.maximum_count = m;
    }
    if let Some(g) = overrides.grid_size {
        cfg.world.grid_width = g;
        cfg.world.grid_height = g;
    }
    if let Some(w) = overrides.world_size {
        cfg.world.width = w;
        cfg.world.height = w;
    }
    // Keep legacy sensor scale valid when world_size/grid_size changes
    if cfg.world.grid_width > 0
        && cfg.world.grid_height > 0
        && cfg.world.width.is_finite()
        && cfg.world.height.is_finite()
        && cfg.world.width > 0.0
        && cfg.world.height > 0.0
    {
        let cell_size = (cfg.world.width / f64::from(cfg.world.grid_width))
            .max(cfg.world.height / f64::from(cfg.world.grid_height));
        if cfg.sensors.minimum_scale_world_units < cell_size {
            cfg.sensors.minimum_scale_world_units = (cell_size * 1.1).ceil();
        }
        if cfg.sensors.initial_scale_world_units < cfg.sensors.minimum_scale_world_units {
            cfg.sensors.initial_scale_world_units = cfg.sensors.minimum_scale_world_units;
        }
        if cfg.sensors.maximum_scale_world_units < cfg.sensors.initial_scale_world_units {
            cfg.sensors.maximum_scale_world_units = cfg.sensors.initial_scale_world_units * 4.0;
        }
    }

    let v7 = cfg.v7.as_mut().ok_or_else(|| CoreError::StateConflict {
        operation: "v7 overrides",
        detail: "preset does not contain a [v7] section".into(),
    })?;
    if let Some(ref l) = overrides.layout {
        v7.field.layout.clone_from(l);
    }

    for raw in &overrides.ab_switches {
        let Some((k, v)) = raw.split_once('=') else {
            return Err(CoreError::InvalidConfig(vec![ConfigIssue {
                path: "ab".into(),
                problem: format!("expected KEY=VALUE, got `{raw}`"),
            }]));
        };
        apply_v7_ab_switch(cfg, k.trim(), v.trim())?;
    }

    validate(cfg.clone())
}

#[expect(
    clippy::too_many_lines,
    reason = "complete modular A/B switchboard covers every V7 physics, field, and ecology knob"
)]
fn apply_v7_ab_switch(cfg: &mut RunConfig, key: &str, val: &str) -> Result<(), CoreError> {
    let parse_f64 = |s: &str| -> Result<f64, CoreError> {
        s.parse::<f64>().map_err(|_| {
            CoreError::InvalidConfig(vec![ConfigIssue {
                path: format!("ab.{key}"),
                problem: format!("expected float, got `{s}`"),
            }])
        })
    };
    let parse_u32 = |s: &str| -> Result<u32, CoreError> {
        s.parse::<u32>().map_err(|_| {
            CoreError::InvalidConfig(vec![ConfigIssue {
                path: format!("ab.{key}"),
                problem: format!("expected integer, got `{s}`"),
            }])
        })
    };
    let parse_bool = |s: &str| -> Result<bool, CoreError> {
        match s.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Ok(true),
            "false" | "0" | "no" | "off" => Ok(false),
            _ => Err(CoreError::InvalidConfig(vec![ConfigIssue {
                path: format!("ab.{key}"),
                problem: format!("expected bool, got `{s}`"),
            }])),
        }
    };

    let v7: &mut V7Config = cfg.v7.as_mut().ok_or_else(|| CoreError::StateConflict {
        operation: "v7 ab switch",
        detail: "missing [v7] section".into(),
    })?;

    match key {
        // Physics
        "cell_radius" | "r0" => v7.physics.cell_radius = parse_f64(val)?,
        "interaction_radius" | "r_int" => v7.physics.interaction_radius = parse_f64(val)?,
        "repulsion_stiffness" | "k_rep" => v7.physics.repulsion_stiffness = parse_f64(val)?,
        "particle_life_enabled" | "pl" => v7.physics.particle_life_enabled = parse_bool(val)?,
        "particle_life_strength" | "k_pl" => v7.physics.particle_life_strength = parse_f64(val)?,
        "kin_cohesion_bias" | "kin_bias" => v7.physics.kin_cohesion_bias = parse_f64(val)?,
        "adhesion_strength" | "adhesion" => v7.physics.adhesion_strength = parse_f64(val)?,
        "aniso_membrane_strength" | "aniso" => {
            v7.physics.aniso_membrane_strength = parse_f64(val)?;
        }
        "chem_taxis_speed" | "chem_spd" => v7.physics.chem_taxis_speed = parse_f64(val)?,
        "polarity_alignment" | "align" => v7.physics.polarity_alignment = parse_f64(val)?,
        "drag_rate" | "drag" => v7.physics.drag_rate = parse_f64(val)?,
        "max_acceleration" | "max_acc" => v7.physics.max_acceleration = parse_f64(val)?,
        "max_speed" | "max_spd" => v7.physics.max_speed = parse_f64(val)?,
        "turn_rate_limit" | "turn" => v7.physics.turn_rate_limit = parse_f64(val)?,
        "active_work_cost" | "work_cost" => v7.physics.active_work_cost = parse_f64(val)?,
        "excitable_signaling" | "excite" => v7.physics.excitable_signaling = parse_bool(val)?,
        "state_update_rate" | "s_rate" => v7.physics.state_update_rate = parse_f64(val)?,
        "gravity" => v7.physics.gravity = parse_f64(val)?,

        // Field
        "layout" => v7.field.layout = val.to_owned(),
        "chamber_count_x" => v7.field.chamber_count_x = parse_u32(val)?,
        "chamber_count_y" => v7.field.chamber_count_y = parse_u32(val)?,
        "wall_thickness_cells" => v7.field.wall_thickness_cells = parse_u32(val)?,
        "slit_width_cells" => v7.field.slit_width_cells = parse_u32(val)?,
        "energy_diffusion" => v7.field.energy_diffusion = parse_f64(val)?,
        "energy_decay" | "energy_decay_per_second" => {
            v7.field.energy_decay_per_second = parse_f64(val)?;
        }
        "organic_decay" | "organic_decay_per_second" => {
            v7.field.organic_decay_per_second = parse_f64(val)?;
        }
        "scent_diffusion" => v7.field.scent_diffusion = parse_f64(val)?,
        "scent_decay" | "scent_decay_per_second" => {
            v7.field.scent_decay_per_second = parse_f64(val)?;
        }
        "scent_emit_rate" => v7.field.scent_emit_rate = parse_f64(val)?,
        "scent_force_strength" | "scent_force" => {
            v7.field.scent_force_strength = parse_f64(val)?;
        }

        // Ecology
        "resource_mode" => v7.ecology.resource_mode = val.to_owned(),
        "power_per_area" | "power" => v7.ecology.power_per_area = parse_f64(val)?,
        "source_count" => v7.ecology.source_count = parse_u32(val)?,
        "source_radius" => v7.ecology.source_radius = parse_f64(val)?,
        "source_speed" => v7.ecology.source_speed = parse_f64(val)?,
        "oasis_period" | "oasis_period_seconds" => {
            v7.ecology.oasis_period_seconds = parse_f64(val)?;
        }
        "background_fraction" | "bg" => v7.ecology.background_fraction = parse_f64(val)?,
        "canopy_shading" => v7.ecology.canopy_shading = parse_f64(val)?,
        "organic_uptake_multiplier" | "org_mult" => {
            v7.ecology.organic_uptake_multiplier = parse_f64(val)?;
        }
        "share_conductance" | "share" => v7.ecology.share_conductance = parse_f64(val)?,
        "max_share_fraction" => v7.ecology.max_share_fraction = parse_f64(val)?,
        "predation_enabled" | "predation" => v7.ecology.predation_enabled = parse_bool(val)?,
        "bite_rate" | "bite_rate_per_second" => v7.ecology.bite_rate_per_second = parse_f64(val)?,
        "kin_mismatch_threshold" | "mhc" => v7.ecology.kin_mismatch_threshold = parse_f64(val)?,
        "predation_efficiency" => v7.ecology.predation_efficiency = parse_f64(val)?,
        "contact_shield_strength" | "shield" => {
            v7.ecology.contact_shield_strength = parse_f64(val)?;
        }
        "senescence_scale_seconds" | "senescence" => {
            v7.ecology.senescence_scale_seconds = parse_f64(val)?;
        }
        "senescence_max_multiplier" => v7.ecology.senescence_max_multiplier = parse_f64(val)?,
        "somatic_weight_probability" => v7.ecology.somatic_weight_probability = parse_f64(val)?,
        "germline_weight_probability" => v7.ecology.germline_weight_probability = parse_f64(val)?,
        "germline_split_probability" => v7.ecology.germline_split_probability = parse_f64(val)?,
        "crossover_probability" | "crossover" => v7.ecology.crossover_probability = parse_f64(val)?,
        "weight_std" => v7.ecology.weight_std = parse_f64(val)?,
        "interact_k_std" | "k_std" => v7.ecology.interact_k_std = parse_f64(val)?,
        "gene_id_std" | "g_std" => v7.ecology.gene_id_std = parse_f64(val)?,
        "asymmetric_state_kick" | "kick" => v7.ecology.asymmetric_state_kick = parse_f64(val)?,
        "surface_crowding_penalty" | "crowd_pen" => {
            v7.ecology.surface_crowding_penalty = parse_f64(val)?;
        }
        "halo_toxicity_rate" | "halo_tox" => v7.ecology.halo_toxicity_rate = parse_f64(val)?,

        // Core ecology knobs
        "basal" | "basal_energy_per_second" => cfg.costs.basal_energy_per_second = parse_f64(val)?,
        "birth_energy" => cfg.costs.birth_energy = parse_f64(val)?,
        "uptake" | "uptake_capacity_per_second" => {
            cfg.chemistry.uptake_capacity_per_second = parse_f64(val)?;
        }
        "km" | "uptake_km" | "uptake_half_saturation_density" => {
            cfg.chemistry.uptake_half_saturation_density = parse_f64(val)?;
        }
        "min_parent_e" => {
            cfg.reproduction.minimum_parent_energy_before_attempt = parse_f64(val)?;
        }
        "min_child_e" => cfg.reproduction.minimum_child_energy = parse_f64(val)?,
        "min_after_e" => cfg.reproduction.minimum_parent_energy_after_split = parse_f64(val)?,
        "repro_rate" => cfg.reproduction.maximum_attempt_rate_per_second = parse_f64(val)?,
        "cooldown" => cfg.reproduction.cooldown_seconds = parse_f64(val)?,
        "hidden" => {
            let h = parse_u32(val)?;
            cfg.controller.hidden_widths = vec![h];
        }
        _ => {
            return Err(CoreError::InvalidConfig(vec![ConfigIssue {
                path: format!("ab.{key}"),
                problem: format!("unknown V7 --ab switch `{key}`"),
            }]));
        }
    }
    Ok(())
}

/// Load either a V7 TOML preset (applying overrides) or a sealed Checkpoint v10 (`.flv7`).
///
/// # Errors
/// Returns [`CoreError`] on I/O, TOML/config validation, or checkpoint decode errors.
pub fn load_v7_world(input: &Path, overrides: &V7InitOverrides) -> Result<V7World, CoreError> {
    let bytes = std::fs::read(input).map_err(|e| CoreError::StateConflict {
        operation: "read v7 input",
        detail: format!("{}: {e}", input.display()),
    })?;
    if bytes.starts_with(&flife_engine::v7_world::V7_FILE_MAGIC) {
        if !overrides.is_empty() {
            return Err(CoreError::StateConflict {
                operation: "resume v7 checkpoint",
                detail: "INV-14: founding overrides/--ab switches are forbidden when resuming a sealed Checkpoint v10".into(),
            });
        }
        return V7World::load_checkpoint_file(input);
    }
    let text = String::from_utf8(bytes).map_err(|e| CoreError::StateConflict {
        operation: "read v7 preset utf8",
        detail: format!("{}: {e}", input.display()),
    })?;
    let mut cfg: RunConfig = toml::from_str(&text).map_err(|e| CoreError::StateConflict {
        operation: "parse v7 preset toml",
        detail: format!("{}: {e}", input.display()),
    })?;
    let validated = apply_v7_overrides(&mut cfg, overrides)?;
    V7World::new(validated)
}

/// Create a sealed initial Checkpoint v10 (`FLV7FILE`) from a V7 TOML preset.
///
/// # Errors
/// Returns [`CoreError`] on preset validation or disk write failure.
pub fn init_v7_checkpoint(
    preset: &Path,
    out: &Path,
    overrides: &V7InitOverrides,
) -> Result<V7World, CoreError> {
    let world = load_v7_world(preset, overrides)?;
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| CoreError::StateConflict {
            operation: "v7 init_ckpt mkdir",
            detail: format!("{e}"),
        })?;
    }
    world.save_checkpoint_file(out)?;
    Ok(world)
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

/// Convert Metal V7 readback rows back into CPU [`V7Organism`] records for Checkpoint v10 persistence.
#[must_use]
pub fn from_metal_orgs(orgs: Vec<V7MetalOrganism>) -> Vec<V7Organism> {
    orgs.into_iter()
        .map(|o| V7Organism {
            id: OrganismId::new(o.id),
            lineage: LineageId::new(o.lineage),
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

fn render_cells_from_world(world: &V7World) -> Vec<V7MetalRenderCell> {
    world
        .organisms()
        .iter()
        .map(|o| V7MetalRenderCell {
            id: o.id.get(),
            lineage: o.lineage.get(),
            generation: o.generation,
            age_ticks: o.age_ticks,
            pos: [o.pos[0] as f32, o.pos[1] as f32],
            vel: [o.vel[0] as f32, o.vel[1] as f32],
            heading: o.heading as f32,
            energy: o.energy as f32,
            contacts: o.last_contacts,
            kin_contacts: o.last_kin_contacts,
            bite: o.last_bite,
            share: o.last_share,
            state: o.state,
            prev_state: o.prev_state,
            gene_id: o.genome.gene_id,
        })
        .collect()
}

fn write_rgba8_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), CoreError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| CoreError::StateConflict {
            operation: "v7 png mkdir",
            detail: format!("{e}"),
        })?;
    }
    let png = fmn_codec::png::encode_rgba8(width, height, rgba, CompressionLevel::Fast);
    std::fs::write(path, &png).map_err(|e| CoreError::StateConflict {
        operation: "v7 png write",
        detail: format!("{e}"),
    })
}

/// Compute the Un-gameable Deterministic 4-Axis Emergence Scorecard over live cells & 6-plane field (`INV-09`).
#[expect(
    clippy::too_many_lines,
    reason = "complete topological lumen flood-fill, union-find body clustering, and chemotaxis metrics"
)]
#[must_use]
pub fn score_v7_snapshot(
    cfg: &RunConfig,
    v7: &V7Config,
    tick: u64,
    digest: String,
    planes: &[f32],
    cells: &[V7MetalRenderCell],
) -> V7EmergenceScorecard {
    let gw = cfg.world.grid_width as usize;
    let gh = cfg.world.grid_height as usize;
    let n_grid = gw * gh;
    let ww = cfg.world.width;
    let wh = cfg.world.height;
    let clamp_y = v7.field.layout == "benthic";
    let r0 = v7.physics.cell_radius;

    let mut field_energy = 0.0_f64;
    if planes.len() >= 2 * n_grid {
        for c in 0..n_grid {
            field_energy += f64::from(planes[V7_PLANE_E_AMB * n_grid + c])
                + f64::from(planes[V7_PLANE_E_ORG * n_grid + c]);
        }
    }

    let n = cells.len();
    if n == 0 {
        return V7EmergenceScorecard {
            schema: "frankenlife.v7.scorecard.v1",
            model: cfg.model.clone(),
            seed: cfg.seed,
            tick,
            digest,
            population: 0,
            body_count_ge_50: 0,
            body_count_ge_300: 0,
            body_count_ge_2000: 0,
            max_body_size: 0,
            frac_biomass_ge_50: 0.0,
            thin_membrane_frac: 0.0,
            solid_interior_frac: 0.0,
            enclosed_lumen_count: 0,
            enclosed_lumen_area_frac: 0.0,
            empty_ocean_frac: 1.0,
            mean_speed: 0.0,
            p90_speed: 0.0,
            body_com_speed: 0.0,
            food_grad_alignment: 0.0,
            local_vel_coherence: 0.0,
            internal_shear_rms: 0.0,
            clonal_state_std: 0.0,
            state_rms_delta: 0.0,
            body_gene_coherence: 0.0,
            active_lineages: 0,
            lineage_shannon_entropy: 0.0,
            active_predator_frac: 0.0,
            active_sharer_frac: 0.0,
            mean_generation: 0.0,
            max_generation: 0,
            field_energy,
            organism_energy: 0.0,
            morphology_score: 0.0,
            agency_flow_score: 0.0,
            bioelectric_score: 0.0,
            ecology_score: 0.0,
            total_score: 0.0,
            verdict: "EXTINCT",
            top_bodies: Vec::new(),
        };
    }

    // 1. Basic per-cell statistics + lineage histogram + food-gradient chemotaxis
    let mut organism_energy = 0.0_f64;
    let mut speeds = Vec::with_capacity(n);
    let mut ds2_sum = 0.0_f64;
    let mut pred_cnt = 0_usize;
    let mut share_cnt = 0_usize;
    let mut gen_sum = 0_u64;
    let mut max_gen = 0_u32;
    let mut lin_counts: BTreeMap<u64, usize> = BTreeMap::new();
    let mut food_align_sum = 0.0_f64;
    let mut food_align_n = 0_usize;

    let sample_e = |gx: isize, gy: isize| -> f64 {
        let ix = gx.rem_euclid(gw as isize) as usize;
        let iy = if clamp_y {
            gy.clamp(0, gh as isize - 1) as usize
        } else {
            gy.rem_euclid(gh as isize) as usize
        };
        let idx = iy * gw + ix;
        f64::from(planes[V7_PLANE_E_AMB * n_grid + idx])
            + f64::from(planes[V7_PLANE_E_ORG * n_grid + idx])
    };

    for c in cells {
        organism_energy += f64::from(c.energy);
        let vx = f64::from(c.vel[0]);
        let vy = f64::from(c.vel[1]);
        let spd = (vx * vx + vy * vy).sqrt();
        speeds.push(spd);

        let mut d2 = 0.0_f64;
        for k in 0..V7_STATE_LEN {
            let ds = f64::from(c.state[k] - c.prev_state[k]);
            d2 += ds * ds;
        }
        ds2_sum += d2 / (V7_STATE_LEN as f64);

        if c.bite > 0.55 {
            pred_cnt += 1;
        }
        if c.share > 0.55 {
            share_cnt += 1;
        }
        gen_sum += u64::from(c.generation);
        if c.generation > max_gen {
            max_gen = c.generation;
        }
        *lin_counts.entry(c.lineage).or_insert(0) += 1;

        if spd > 0.20 && planes.len() >= 2 * n_grid {
            let gx = ((f64::from(c.pos[0]) / ww).rem_euclid(1.0) * (gw as f64)).floor() as isize;
            let gy = if clamp_y {
                ((f64::from(c.pos[1]) / wh).clamp(0.0, 1.0 - 1e-6) * (gh as f64)).floor() as isize
            } else {
                ((f64::from(c.pos[1]) / wh).rem_euclid(1.0) * (gh as f64)).floor() as isize
            };
            let egx = sample_e(gx + 2, gy) - sample_e(gx - 2, gy);
            let egy = sample_e(gx, gy + 2) - sample_e(gx, gy - 2);
            let gn = (egx * egx + egy * egy).sqrt();
            if gn > 1e-4 {
                food_align_sum += (vx * egx + vy * egy) / (spd * gn);
                food_align_n += 1;
            }
        }
    }

    speeds.sort_by(|a, b| a.total_cmp(b));
    let mean_speed = speeds.iter().sum::<f64>() / (n as f64);
    let p90_speed = speeds[(n * 9 / 10).min(n - 1)];
    let food_grad_alignment = if food_align_n > 0 {
        food_align_sum / (food_align_n as f64)
    } else {
        0.0
    };
    let state_rms_delta = (ds2_sum / (n as f64)).sqrt();
    let mean_generation = (gen_sum as f64) / (n as f64);

    let active_lineages = lin_counts.len();
    let mut lineage_shannon_entropy = 0.0_f64;
    for &cnt in lin_counts.values() {
        let p = (cnt as f64) / (n as f64);
        if p > 0.0 {
            lineage_shannon_entropy -= p * p.log2();
        }
    }

    // 2. Spatial Hash + Kin Union-Find + Local Velocity Coherence + Thin-vs-Solid Contact Audit
    let link_r = 2.8 * r0;
    let link_r2 = link_r * link_r;
    let bx = ((ww / link_r).floor() as usize).clamp(4, 512);
    let by = ((wh / link_r).floor() as usize).clamp(4, 512);
    let mut head = vec![usize::MAX; bx * by];
    let mut next = vec![usize::MAX; n];
    for (i, c) in cells.iter().enumerate() {
        let ix = ((f64::from(c.pos[0]) / ww).rem_euclid(1.0) * (bx as f64)).floor() as usize % bx;
        let iy = if clamp_y {
            (((f64::from(c.pos[1]) / wh).clamp(0.0, 1.0 - 1e-6) * (by as f64)).floor() as usize)
                .min(by - 1)
        } else {
            ((f64::from(c.pos[1]) / wh).rem_euclid(1.0) * (by as f64)).floor() as usize % by
        };
        let b = iy * bx + ix;
        next[i] = head[b];
        head[b] = i;
    }

    let mut parent: Vec<usize> = (0..n).collect();
    let mut rank = vec![0_u8; n];
    let find = |p: &mut [usize], mut x: usize| -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    };

    let mut kin_deg = vec![0_u16; n];
    let mut vel_coh_sum = 0.0_f64;
    let mut vel_coh_n = 0_usize;

    for i in 0..n {
        let ci = &cells[i];
        let ix0 = (((f64::from(ci.pos[0]) / ww) * (bx as f64)).floor() as isize)
            .rem_euclid(bx as isize);
        let iy0 = if clamp_y {
            (((f64::from(ci.pos[1]) / wh) * (by as f64)).floor() as isize).clamp(0, by as isize - 1)
        } else {
            (((f64::from(ci.pos[1]) / wh) * (by as f64)).floor() as isize).rem_euclid(by as isize)
        };
        let vi = [f64::from(ci.vel[0]), f64::from(ci.vel[1])];
        let si = (vi[0] * vi[0] + vi[1] * vi[1]).sqrt();

        for dy_b in -1_isize..=1 {
            let ny = if clamp_y {
                let y = iy0 + dy_b;
                if y < 0 || y >= by as isize {
                    continue;
                }
                y as usize
            } else {
                (iy0 + dy_b).rem_euclid(by as isize) as usize
            };
            for dx_b in -1_isize..=1 {
                let nx = (ix0 + dx_b).rem_euclid(bx as isize) as usize;
                let mut j = head[ny * bx + nx];
                let mut scanned = 0_u32;
                while j != usize::MAX && scanned < 32 {
                    scanned += 1;
                    if j > i {
                        let cj = &cells[j];
                        let mut dx = f64::from(cj.pos[0] - ci.pos[0]);
                        if dx > 0.5 * ww {
                            dx -= ww;
                        } else if dx < -0.5 * ww {
                            dx += ww;
                        }
                        let mut dy = f64::from(cj.pos[1] - ci.pos[1]);
                        if !clamp_y {
                            if dy > 0.5 * wh {
                                dy -= wh;
                            } else if dy < -0.5 * wh {
                                dy += wh;
                            }
                        }
                        if dx * dx + dy * dy < link_r2 {
                            let q_kin = dot4_v7(ci.gene_id, cj.gene_id);
                            if q_kin > 0.45 {
                                kin_deg[i] = kin_deg[i].saturating_add(1);
                                kin_deg[j] = kin_deg[j].saturating_add(1);
                                let ri = find(&mut parent, i);
                                let rj = find(&mut parent, j);
                                if ri != rj {
                                    if rank[ri] < rank[rj] {
                                        parent[ri] = rj;
                                    } else if rank[ri] > rank[rj] {
                                        parent[rj] = ri;
                                    } else {
                                        parent[rj] = ri;
                                        rank[ri] = rank[ri].saturating_add(1);
                                    }
                                }
                                let vj = [f64::from(cj.vel[0]), f64::from(cj.vel[1])];
                                let sj = (vj[0] * vj[0] + vj[1] * vj[1]).sqrt();
                                if si > 0.15 && sj > 0.15 {
                                    vel_coh_sum += (vi[0] * vj[0] + vi[1] * vj[1]) / (si * sj);
                                    vel_coh_n += 1;
                                }
                            }
                        }
                    }
                    j = next[j];
                }
            }
        }
    }

    let local_vel_coherence = if vel_coh_n > 0 {
        vel_coh_sum / (vel_coh_n as f64)
    } else {
        0.0
    };

    let mut clustered_cnt = 0_usize;
    let mut thin_cnt = 0_usize;
    let mut solid_cnt = 0_usize;
    for &deg in &kin_deg {
        if deg >= 1 {
            clustered_cnt += 1;
            if deg <= 4 {
                thin_cnt += 1;
            }
            if deg >= 6 {
                solid_cnt += 1;
            }
        }
    }
    let thin_membrane_frac = if clustered_cnt > 0 {
        (thin_cnt as f64) / (clustered_cnt as f64)
    } else {
        0.0
    };
    let solid_interior_frac = if clustered_cnt > 0 {
        (solid_cnt as f64) / (clustered_cnt as f64)
    } else {
        0.0
    };

    // Group cohesive bodies
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        let root = find(&mut parent, i);
        groups.entry(root).or_default().push(i);
    }

    let mut body_count_ge_50 = 0_usize;
    let mut body_count_ge_300 = 0_usize;
    let mut body_count_ge_2000 = 0_usize;
    let mut max_body_size = 0_usize;
    let mut bio_ge_50 = 0_usize;
    let mut com_spd_wsum = 0.0_f64;
    let mut shear_wsum = 0.0_f64;
    let mut state_std_wsum = 0.0_f64;
    let mut gene_coh_wsum = 0.0_f64;
    let mut top_bodies = Vec::new();

    for members in groups.values() {
        let sz = members.len();
        if sz > max_body_size {
            max_body_size = sz;
        }
        if sz < 50 {
            continue;
        }
        body_count_ge_50 += 1;
        if sz >= 300 {
            body_count_ge_300 += 1;
        }
        if sz >= 2000 {
            body_count_ge_2000 += 1;
        }
        bio_ge_50 += sz;

        let mut cx_c = 0.0_f64;
        let mut sx_c = 0.0_f64;
        let mut cy_c = 0.0_f64;
        let mut sy_c = 0.0_f64;
        let mut y_lin = 0.0_f64;
        let mut vx_sum = 0.0_f64;
        let mut vy_sum = 0.0_f64;
        let mut s_mean = [0.0_f64; V7_STATE_LEN];
        let mut g_mean = [0.0_f64; V7_STATE_LEN];
        let mut b_thin = 0_usize;
        let mut b_gen_sum = 0_u64;
        let mut b_lin: BTreeMap<u64, usize> = BTreeMap::new();

        for &idx in members {
            let c = &cells[idx];
            let ax = (f64::from(c.pos[0]) / ww) * core::f64::consts::TAU;
            cx_c += ax.cos();
            sx_c += ax.sin();
            if clamp_y {
                y_lin += f64::from(c.pos[1]);
            } else {
                let ay = (f64::from(c.pos[1]) / wh) * core::f64::consts::TAU;
                cy_c += ay.cos();
                sy_c += ay.sin();
            }
            vx_sum += f64::from(c.vel[0]);
            vy_sum += f64::from(c.vel[1]);
            for k in 0..V7_STATE_LEN {
                s_mean[k] += f64::from(c.state[k]);
                g_mean[k] += f64::from(c.gene_id[k]);
            }
            if kin_deg[idx] >= 1 && kin_deg[idx] <= 4 {
                b_thin += 1;
            }
            b_gen_sum += u64::from(c.generation);
            *b_lin.entry(c.lineage).or_insert(0) += 1;
        }

        let inv_sz = (sz as f64).recip();
        let com_x = (sx_c.atan2(cx_c).rem_euclid(core::f64::consts::TAU) / core::f64::consts::TAU) * ww;
        let com_y = if clamp_y {
            y_lin * inv_sz
        } else {
            (sy_c.atan2(cy_c).rem_euclid(core::f64::consts::TAU) / core::f64::consts::TAU) * wh
        };
        let v_com_x = vx_sum * inv_sz;
        let v_com_y = vy_sum * inv_sz;
        let com_speed = (v_com_x * v_com_x + v_com_y * v_com_y).sqrt();

        for k in 0..V7_STATE_LEN {
            s_mean[k] *= inv_sz;
            g_mean[k] *= inv_sz;
        }
        let g_norm = (g_mean[0] * g_mean[0]
            + g_mean[1] * g_mean[1]
            + g_mean[2] * g_mean[2]
            + g_mean[3] * g_mean[3])
            .sqrt()
            .max(1e-6);

        let mut shear2 = 0.0_f64;
        let mut s_var = 0.0_f64;
        let mut g_coh = 0.0_f64;
        for &idx in members {
            let c = &cells[idx];
            let dvx = f64::from(c.vel[0]) - v_com_x;
            let dvy = f64::from(c.vel[1]) - v_com_y;
            shear2 += dvx * dvx + dvy * dvy;
            for k in 0..V7_STATE_LEN {
                let ds = f64::from(c.state[k]) - s_mean[k];
                s_var += ds * ds;
                g_coh += f64::from(c.gene_id[k]) * (g_mean[k] / g_norm);
            }
        }
        let internal_shear = (shear2 * inv_sz).sqrt();
        let state_std = (s_var * inv_sz / (V7_STATE_LEN as f64)).sqrt();
        let body_g_coh = g_coh * inv_sz;

        com_spd_wsum += com_speed * (sz as f64);
        shear_wsum += internal_shear * (sz as f64);
        state_std_wsum += state_std * (sz as f64);
        gene_coh_wsum += body_g_coh * (sz as f64);

        let dominant_lineage = b_lin
            .into_iter()
            .max_by_key(|&(_, count)| count)
            .map_or(0, |(lin, _)| lin);

        top_bodies.push(V7TopBody {
            size: sz,
            com: [com_x, com_y],
            com_speed,
            thin_membrane_frac: (b_thin as f64) * inv_sz,
            state_std,
            internal_shear,
            dominant_lineage,
            mean_generation: (b_gen_sum as f64) * inv_sz,
        });
    }
    top_bodies.sort_by_key(|a| std::cmp::Reverse(a.size));
    top_bodies.truncate(12);

    let frac_biomass_ge_50 = (bio_ge_50 as f64) / (n as f64);
    let body_com_speed = if bio_ge_50 > 0 {
        com_spd_wsum / (bio_ge_50 as f64)
    } else {
        0.0
    };
    let internal_shear_rms = if bio_ge_50 > 0 {
        shear_wsum / (bio_ge_50 as f64)
    } else {
        0.0
    };
    let clonal_state_std = if bio_ge_50 > 0 {
        state_std_wsum / (bio_ge_50 as f64)
    } else {
        0.0
    };
    let body_gene_coherence = if bio_ge_50 > 0 {
        gene_coh_wsum / (bio_ge_50 as f64)
    } else {
        0.0
    };

    // 3. True Topological Hollow-Lumen Cavity Detection on a 512x512 Occupancy Grid!
    // Solid marble blobs have ZERO enclosed lumens; thin membranes/rings/vesicles enclose cavities.
    const OCC_N: usize = 512;
    let mut occ = vec![0_u8; OCC_N * OCC_N];
    let cell_wu = ww / (OCC_N as f64);
    let stamp_r = ((1.45 * r0) / cell_wu).round().clamp(1.0, 4.0) as isize;
    for c in cells {
        let cx = ((f64::from(c.pos[0]) / ww).rem_euclid(1.0) * (OCC_N as f64)).floor() as isize;
        let cy = if clamp_y {
            ((f64::from(c.pos[1]) / wh).clamp(0.0, 1.0 - 1e-6) * (OCC_N as f64)).floor() as isize
        } else {
            ((f64::from(c.pos[1]) / wh).rem_euclid(1.0) * (OCC_N as f64)).floor() as isize
        };
        for dy in -stamp_r..=stamp_r {
            let ny = if clamp_y {
                let y = cy + dy;
                if !(0..OCC_N as isize).contains(&y) {
                    continue;
                }
                y as usize
            } else {
                (cy + dy).rem_euclid(OCC_N as isize) as usize
            };
            for dx in -stamp_r..=stamp_r {
                if dx * dx + dy * dy > stamp_r * stamp_r + 1 {
                    continue;
                }
                let nx = (cx + dx).rem_euclid(OCC_N as isize) as usize;
                occ[ny * OCC_N + nx] = 1;
            }
        }
    }

    let empty_total = occ.iter().filter(|&&v| v == 0).count();
    let empty_ocean_frac = (empty_total as f64) / ((OCC_N * OCC_N) as f64);

    // Flood-fill all empty connected components (4-connected) to isolate enclosed hollow lumens
    let mut visited = vec![0_u8; OCC_N * OCC_N];
    let mut comp_sizes = Vec::new();
    let mut queue = VecDeque::new();
    for start in 0..(OCC_N * OCC_N) {
        if occ[start] != 0 || visited[start] != 0 {
            continue;
        }
        visited[start] = 1;
        queue.push_back(start);
        let mut sz = 0_usize;
        while let Some(u) = queue.pop_front() {
            sz += 1;
            let x = u % OCC_N;
            let y = u / OCC_N;
            let xl = if x == 0 { OCC_N - 1 } else { x - 1 };
            let xr = if x + 1 == OCC_N { 0 } else { x + 1 };
            let mut nbs = [y * OCC_N + xl, y * OCC_N + xr, usize::MAX, usize::MAX];
            if y > 0 {
                nbs[2] = (y - 1) * OCC_N + x;
            } else if !clamp_y {
                nbs[2] = (OCC_N - 1) * OCC_N + x;
            }
            if y + 1 < OCC_N {
                nbs[3] = (y + 1) * OCC_N + x;
            } else if !clamp_y {
                nbs[3] = x;
            }
            for nb in nbs {
                if nb != usize::MAX && occ[nb] == 0 && visited[nb] == 0 {
                    visited[nb] = 1;
                    queue.push_back(nb);
                }
            }
        }
        comp_sizes.push(sz);
    }
    // Largest empty component is the exterior darkfield ocean; remaining components >= 8 cells are true lumens!
    comp_sizes.sort_unstable_by(|a, b| b.cmp(a));
    let mut enclosed_lumen_count = 0_usize;
    let mut enclosed_lumen_cells = 0_usize;
    for &sz in comp_sizes.iter().skip(1) {
        if (8..=(OCC_N * OCC_N) / 5).contains(&sz) {
            enclosed_lumen_count += 1;
            enclosed_lumen_cells += sz;
        }
    }
    let enclosed_lumen_area_frac = (enclosed_lumen_cells as f64) / ((OCC_N * OCC_N) as f64);

    // 4. Un-gameable 4-Axis Scoring (`0..100`)
    let scale_s = (frac_biomass_ge_50 / 0.65).clamp(0.0, 1.0) * 28.0
        + ((body_count_ge_300 as f64) / 8.0).clamp(0.0, 1.0) * 14.0;
    let thin_s = (thin_membrane_frac / 0.55).clamp(0.0, 1.0) * 24.0;
    let lumen_s = ((enclosed_lumen_count as f64) / 12.0).clamp(0.0, 1.0) * 24.0
        + (enclosed_lumen_area_frac / 0.03).clamp(0.0, 1.0) * 10.0;
    // Explicit solid-blob penalty when > 55% of tissue is packed 6-neighbor solid marbles!
    let blob_penalty = ((solid_interior_frac - 0.50).max(0.0) / 0.35).clamp(0.0, 1.0) * 28.0;
    // Ocean-framing bonus/penalty: sweet spot 0.25..0.85 empty black void
    let ocean_mult = if !(0.12..=0.95).contains(&empty_ocean_frac) {
        0.55
    } else {
        1.0
    };
    let morphology_score = ((scale_s + thin_s + lumen_s - blob_penalty).max(0.0) * ocean_mult).min(100.0);

    let spd_s = (mean_speed / 2.2).clamp(0.0, 1.0) * 22.0 + (body_com_speed / 0.8).clamp(0.0, 1.0) * 18.0;
    let chemo_s = ((food_grad_alignment - 0.02).max(0.0) / 0.22).clamp(0.0, 1.0) * 26.0;
    let coh_s = (local_vel_coherence.max(0.0) / 0.45).clamp(0.0, 1.0) * 16.0;
    let stream_s = (internal_shear_rms / 1.2).clamp(0.0, 1.0) * 18.0;
    let agency_flow_score = (spd_s + chemo_s + coh_s + stream_s).min(100.0);

    let kin_gate = ((body_gene_coherence - 0.55).max(0.0) / 0.35).clamp(0.0, 1.0);
    let diff_s = (clonal_state_std / 0.32).clamp(0.0, 1.0) * 55.0 * kin_gate;
    let wave_s = (state_rms_delta / 0.08).clamp(0.0, 1.0) * 45.0;
    let bioelectric_score = (diff_s + wave_s).min(100.0);

    let active_predator_frac = (pred_cnt as f64) / (n as f64);
    let active_sharer_frac = (share_cnt as f64) / (n as f64);
    let div_s = (lineage_shannon_entropy / 3.5).clamp(0.0, 1.0) * 40.0;
    let trophic_s = ((active_predator_frac / 0.12).clamp(0.0, 1.0) * 25.0)
        + ((active_sharer_frac / 0.25).clamp(0.0, 1.0) * 15.0);
    let depth_s = (mean_generation / 25.0).clamp(0.0, 1.0) * 20.0;
    let ecology_score = (div_s + trophic_s + depth_s).min(100.0);

    let total_score = 0.34 * morphology_score
        + 0.28 * agency_flow_score
        + 0.22 * bioelectric_score
        + 0.16 * ecology_score;

    let verdict = if frac_biomass_ge_50 < 0.15 {
        "UNIFORM_DUST"
    } else if body_gene_coherence < 0.55 {
        "CONFETTI_FOAM"
    } else if solid_interior_frac > 0.62 && enclosed_lumen_count < 3 {
        "SOLID_BLOB_TRAP"
    } else if state_rms_delta < 0.004 && mean_speed < 0.25 {
        "FROZEN_STATE"
    } else if total_score >= 70.0
        && morphology_score >= 62.0
        && agency_flow_score >= 55.0
        && bioelectric_score >= 45.0
    {
        "PASS_FRASER_LIFELIKE"
    } else {
        "DEVELOPING_TISSUE"
    };

    V7EmergenceScorecard {
        schema: "frankenlife.v7.scorecard.v1",
        model: cfg.model.clone(),
        seed: cfg.seed,
        tick,
        digest,
        population: n,
        body_count_ge_50,
        body_count_ge_300,
        body_count_ge_2000,
        max_body_size,
        frac_biomass_ge_50,
        thin_membrane_frac,
        solid_interior_frac,
        enclosed_lumen_count,
        enclosed_lumen_area_frac,
        empty_ocean_frac,
        mean_speed,
        p90_speed,
        body_com_speed,
        food_grad_alignment,
        local_vel_coherence,
        internal_shear_rms,
        clonal_state_std,
        state_rms_delta,
        body_gene_coherence,
        active_lineages,
        lineage_shannon_entropy,
        active_predator_frac,
        active_sharer_frac,
        mean_generation,
        max_generation: max_gen,
        field_energy,
        organism_energy,
        morphology_score,
        agency_flow_score,
        bioelectric_score,
        ecology_score,
        total_score,
        verdict,
        top_bodies,
    }
}

/// Score a sealed Checkpoint v10 (`.flv7`) deterministically (`INV-09` read-only).
///
/// # Errors
/// Returns [`CoreError`] on checkpoint load failure.
pub fn score_v7_checkpoint(ckpt: &Path) -> Result<V7EmergenceScorecard, CoreError> {
    let world = V7World::load_checkpoint_file(ckpt)?;
    let cells = render_cells_from_world(&world);
    Ok(score_v7_snapshot(
        world.validated().config(),
        world.v7_config(),
        world.tick().get(),
        world.state_digest().to_hex(),
        &world.field.planes,
        &cells,
    ))
}

/// Run `field-ecology-v7` on Apple Silicon Metal 3.0 (`metal`, default) or Reference CPU (`cpu`).
///
/// # Errors
/// Returns [`CoreError`] on load, Metal execution, or I/O failure.
#[expect(
    clippy::too_many_lines,
    reason = "orchestrates Metal/CPU stepping, periodic checkpoints, GPU previews, and live scorecard streaming"
)]
pub fn run_v7_world<F>(
    input: &Path,
    overrides: &V7InitOverrides,
    opts: &V7RunOptions,
    mut on_progress: F,
) -> Result<V7RunSummary, CoreError>
where
    F: FnMut(&V7EmergenceScorecard),
{
    let mut cpu_world = load_v7_world(input, overrides)?;
    let start_tick = cpu_world.tick().get();
    let t0 = Instant::now();

    if opts.backend == "cpu" && opts.render_dir.is_some() {
        return Err(CoreError::MissingCapability {
            capability: "V7 periodic PNG preview rendering (`--render-dir`) requires `--backend metal`".into(),
        });
    }
    if let Some(ref sdir) = opts.snapshot_dir {
        std::fs::create_dir_all(sdir).map_err(|e| CoreError::StateConflict {
            operation: "v7 snapshot mkdir",
            detail: format!("{e}"),
        })?;
    }
    if let Some(ref rdir) = opts.render_dir {
        std::fs::create_dir_all(rdir).map_err(|e| CoreError::StateConflict {
            operation: "v7 render_dir mkdir",
            detail: format!("{e}"),
        })?;
    }

    if opts.backend == "cpu" {
        let mut total_births = 0_u64;
        let mut total_som = 0_u64;
        let mut total_deaths = 0_u64;
        let mut total_refused = 0_u64;

        for step_idx in 1..=opts.ticks {
            let sum = cpu_world.step()?;
            total_births += sum.births;
            total_som += sum.somatic_births;
            total_deaths += sum.deaths;
            total_refused += sum.refused_births;

            if opts.report_every > 0 && step_idx % opts.report_every == 0 {
                let cells = render_cells_from_world(&cpu_world);
                let sc = score_v7_snapshot(
                    cpu_world.validated().config(),
                    cpu_world.v7_config(),
                    cpu_world.tick().get(),
                    String::new(),
                    &cpu_world.field.planes,
                    &cells,
                );
                on_progress(&sc);
            }
            if let Some(ref sdir) = opts.snapshot_dir
                && opts.snapshot_every > 0
                && step_idx % opts.snapshot_every == 0
            {
                let p = sdir.join(format!("ckpt_{:08}.flv7", cpu_world.tick().get()));
                cpu_world.save_checkpoint_file(&p)?;
            }
        }
        if let Some(ref out) = opts.out_ckpt {
            if let Some(parent) = out.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| CoreError::StateConflict {
                    operation: "v7 out_ckpt mkdir",
                    detail: format!("{e}"),
                })?;
            }
            cpu_world.save_checkpoint_file(out)?;
        }
        let cells = render_cells_from_world(&cpu_world);
        let sc = score_v7_snapshot(
            cpu_world.validated().config(),
            cpu_world.v7_config(),
            cpu_world.tick().get(),
            cpu_world.state_digest().to_hex(),
            &cpu_world.field.planes,
            &cells,
        );
        let wall = t0.elapsed().as_secs_f64();
        return Ok(V7RunSummary {
            backend: "cpu".into(),
            device: "cpu-reference".into(),
            start_tick,
            end_tick: cpu_world.tick().get(),
            wall_seconds: wall,
            ticks_per_second: if wall > 0.0 {
                (opts.ticks as f64) / wall
            } else {
                0.0
            },
            births: total_births,
            somatic_births: total_som,
            deaths: total_deaths,
            refused_births: total_refused,
            scorecard: sc,
        });
    }

    // Apple Silicon Metal 3.0 GPU path
    let m_orgs = to_metal_orgs(cpu_world.organisms());
    let mut gpu = V7MetalWorld::new(
        cpu_world.validated().clone(),
        cpu_world.tick().get(),
        cpu_world.next_org_id_raw(),
        &cpu_world.field.planes,
        &cpu_world.field.barrier,
        &m_orgs,
    )?;
    let device_name = gpu.device_name();
    let ww = cpu_world.validated().config().world.width as f32;
    let wh = cpu_world.validated().config().world.height as f32;

    let mut done = 0_u64;
    while done < opts.ticks {
        // Choose next event boundary for zero-overhead multi-tick GPU batching
        let mut next_stop = opts.ticks;
        if let Some(q) = done.checked_div(opts.report_every) {
            next_stop = next_stop.min((q + 1) * opts.report_every);
        }
        if opts.snapshot_dir.is_some()
            && let Some(q) = done.checked_div(opts.snapshot_every)
        {
            next_stop = next_stop.min((q + 1) * opts.snapshot_every);
        }
        if opts.render_dir.is_some()
            && let Some(q) = done.checked_div(opts.render_every)
        {
            next_stop = next_stop.min((q + 1) * opts.render_every);
        }
        let span = next_stop - done;
        gpu.step_n(span)?;
        done = next_stop;

        if opts.report_every > 0 && done.is_multiple_of(opts.report_every) && done < opts.ticks {
            let planes = gpu.snapshot_field()?;
            let cells = gpu.snapshot_render_cells()?;
            let sc = score_v7_snapshot(
                gpu.config().config(),
                gpu.v7_config(),
                gpu.tick(),
                String::new(),
                &planes,
                &cells,
            );
            on_progress(&sc);
        }
        if let Some(ref sdir) = opts.snapshot_dir
            && opts.snapshot_every > 0
            && done.is_multiple_of(opts.snapshot_every)
        {
            let (planes, next_id, orgs) = gpu.snapshot_full()?;
            cpu_world.replace_state(
                Tick::new(gpu.tick()),
                next_id,
                planes,
                from_metal_orgs(orgs),
            )?;
            let p = sdir.join(format!("ckpt_{:08}.flv7", gpu.tick()));
            cpu_world.save_checkpoint_file(&p)?;
        }
        if let Some(ref rdir) = opts.render_dir
            && opts.render_every > 0
            && done.is_multiple_of(opts.render_every)
        {
            let rgba = gpu.render_frame_rgba8(
                opts.render_size,
                opts.render_size,
                0.5 * ww,
                0.5 * wh,
                1.0,
                opts.render_style,
                opts.color_mode,
                opts.show_barriers,
                opts.exposure,
            )?;
            let p = rdir.join(format!("preview_{:08}.png", gpu.tick()));
            write_rgba8_png(&p, opts.render_size, opts.render_size, &rgba)?;
        }
    }

    let counters = gpu.read_counters()?;
    let (planes, next_id, orgs) = gpu.snapshot_full()?;
    cpu_world.replace_state(
        Tick::new(gpu.tick()),
        next_id,
        planes,
        from_metal_orgs(orgs),
    )?;
    if let Some(ref out) = opts.out_ckpt {
        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| CoreError::StateConflict {
                operation: "v7 out_ckpt mkdir",
                detail: format!("{e}"),
            })?;
        }
        cpu_world.save_checkpoint_file(out)?;
    }
    let cells = render_cells_from_world(&cpu_world);
    let sc = score_v7_snapshot(
        cpu_world.validated().config(),
        cpu_world.v7_config(),
        cpu_world.tick().get(),
        cpu_world.state_digest().to_hex(),
        &cpu_world.field.planes,
        &cells,
    );
    let wall = t0.elapsed().as_secs_f64();
    Ok(V7RunSummary {
        backend: "metal".into(),
        device: device_name,
        start_tick,
        end_tick: cpu_world.tick().get(),
        wall_seconds: wall,
        ticks_per_second: if wall > 0.0 {
            (opts.ticks as f64) / wall
        } else {
            0.0
        },
        births: counters.births,
        somatic_births: counters.somatic_births,
        deaths: counters.deaths,
        refused_births: counters.refused_births,
        scorecard: sc,
    })
}

/// Run an un-gameable Head-to-Head Neutral-Arena Darwinian Survival Tournament pitting equal
/// cohorts from `early_ckpt` (`lineage = 1`) against `late_ckpt` (`lineage = 2`).
///
/// # Errors
/// Returns [`CoreError`] on checkpoint load, empty cohort, or simulation error.
#[expect(
    clippy::too_many_lines,
    reason = "samples balanced cohorts, constructs neutral interleaved arena, and reports biomass share"
)]
pub fn run_v7_tournament(
    early_ckpt: &Path,
    late_ckpt: &Path,
    arena_ticks: u64,
    max_per_cohort: usize,
    seed: u64,
    backend: &str,
) -> Result<V7TournamentReport, CoreError> {
    let t0 = Instant::now();
    let early = V7World::load_checkpoint_file(early_ckpt)?;
    let late = V7World::load_checkpoint_file(late_ckpt)?;
    let n_early = early.organisms().len();
    let n_late = late.organisms().len();
    let sample_k = n_early.min(n_late).min(max_per_cohort);
    if sample_k == 0 {
        return Err(CoreError::StateConflict {
            operation: "v7 tournament",
            detail: format!("cannot run tournament with empty cohort (early={n_early}, late={n_late})"),
        });
    }

    let early_mean_gen = early
        .organisms()
        .iter()
        .map(|o| f64::from(o.generation))
        .sum::<f64>()
        / (n_early as f64);
    let late_mean_gen = late
        .organisms()
        .iter()
        .map(|o| f64::from(o.generation))
        .sum::<f64>()
        / (n_late as f64);

    if early.shape().hidden != late.shape().hidden {
        return Err(CoreError::LayoutMismatch {
            buffer: "v7 tournament checkpoints",
            detail: format!(
                "incompatible controller hidden widths: early H={} vs late H={}",
                early.shape().hidden,
                late.shape().hidden
            ),
        });
    }

    // Build neutral fresh arena using the late checkpoint's validated world config & seed
    let mut arena_cfg = late.validated().config().clone();
    arena_cfg.seed = seed;
    let init_cnt = u32::try_from(sample_k.checked_mul(2).ok_or(CoreError::Overflow {
        quantity: "v7 tournament initial_count",
    })?)
    .map_err(|_| CoreError::Overflow {
        quantity: "v7 tournament initial_count",
    })?;
    let min_cap = u32::try_from(sample_k.checked_mul(8).ok_or(CoreError::Overflow {
        quantity: "v7 tournament maximum_count",
    })?)
    .map_err(|_| CoreError::Overflow {
        quantity: "v7 tournament maximum_count",
    })?;
    arena_cfg.population.initial_count = init_cnt;
    arena_cfg.population.maximum_count = arena_cfg.population.maximum_count.max(min_cap);
    let arena_validated = validate(arena_cfg)?;
    let mut arena = V7World::new(arena_validated.clone())?;
    let ww = arena.field.ww;
    let wh = arena.field.wh;
    let gw = arena.field.gw;
    let gh = arena.field.gh;
    let clamp_y = arena.field.clamp_y;
    let init_e = arena_validated
        .config()
        .population
        .initial_energy
        .max(V7_LYSIS_ENERGY_FLOOR + 1.0);

    let rng = SemanticRng::new(seed ^ 0x5637_544F_5552_0007_u64);
    let pos_lane = Lane::new(0, LaneKind::Position, 0)?;

    // Sample deterministically with uniform stride and spatially interleave early (lin=1) & late (lin=2)
    let mut arena_orgs = Vec::with_capacity(sample_k * 2);
    let mut next_id = 1_u64;
    for slot in 0..sample_k {
        let e_idx = (slot * n_early) / sample_k;
        let l_idx = (slot * n_late) / sample_k;
        for (lineage_num, src) in [(1_u64, &early.organisms()[e_idx]), (2_u64, &late.organisms()[l_idx])] {
            let id = OrganismId::new(next_id);
            next_id += 1;
            let [mut px, mut py] = arena.field.first_open_world_pos();
            let mut heading = 0.0_f64;
            for attempt in 0..32_u64 {
                let blk = rng.block(Address {
                    stream: Stream::Founders,
                    entity: id.get(),
                    ordinal: 0,
                    lane: pos_lane,
                    draw: attempt,
                });
                let cx = half_open_unit(blk[0]) * ww;
                let cy = if clamp_y {
                    let m = (wh / gh as f64) * 1.5;
                    m + half_open_unit(blk[1]) * (wh - 2.0 * m).max(1.0)
                } else {
                    half_open_unit(blk[1]) * wh
                };
                let gx = ((cx / ww) * (gw as f64)).floor() as usize % gw;
                let gy = (((cy / wh) * (gh as f64)).floor() as usize).min(gh - 1);
                if arena.field.barrier[gy * gw + gx] == 0 {
                    px = cx;
                    py = cy;
                    heading = (half_open_unit(blk[2]) - 0.5) * core::f64::consts::TAU;
                    break;
                }
            }
            let s_init = src.genome.gene_id;
            arena_orgs.push(V7Organism {
                id,
                lineage: LineageId::new(lineage_num),
                generation: 0,
                age_ticks: 0,
                cooldown_ticks: 0,
                pos: [px, py],
                vel: [0.0, 0.0],
                heading,
                energy: init_e,
                last_de: 0.0,
                last_contacts: 0,
                last_kin_contacts: 0,
                last_bite: 0.0,
                last_share: 0.0,
                state: s_init,
                prev_state: s_init,
                genome: src.genome.clone(),
            });
        }
    }

    let planes_init = arena.field.planes.clone();
    arena.replace_state(Tick::ZERO, next_id, planes_init, arena_orgs)?;

    let (final_cells, refused_births) = if backend == "cpu" {
        let mut refused = 0_u64;
        for _ in 0..arena_ticks {
            let s = arena.step()?;
            refused += s.refused_births;
        }
        (render_cells_from_world(&arena), refused)
    } else {
        let m_orgs = to_metal_orgs(arena.organisms());
        let mut gpu = V7MetalWorld::new(
            arena.validated().clone(),
            0,
            arena.next_org_id_raw(),
            &arena.field.planes,
            &arena.field.barrier,
            &m_orgs,
        )?;
        gpu.step_n(arena_ticks)?;
        let c = gpu.read_counters()?;
        (gpu.snapshot_render_cells()?, c.refused_births)
    };

    let mut early_pop = 0_usize;
    let mut late_pop = 0_usize;
    let mut early_bio = 0.0_f64;
    let mut late_bio = 0.0_f64;
    for cell in &final_cells {
        if cell.lineage == 1 {
            early_pop += 1;
            early_bio += f64::from(cell.energy);
        } else if cell.lineage == 2 {
            late_pop += 1;
            late_bio += f64::from(cell.energy);
        }
    }
    let tot_pop = early_pop + late_pop;
    let tot_bio = early_bio + late_bio;
    let late_pop_share = if tot_pop > 0 {
        (late_pop as f64) / (tot_pop as f64)
    } else {
        0.0
    };
    let late_biomass_share = if tot_bio > 0.0 {
        late_bio / tot_bio
    } else {
        0.0
    };

    let verdict = if late_biomass_share >= 0.65 {
        "DARWINIAN_DOMINANCE"
    } else if late_biomass_share >= 0.55 {
        "DARWINIAN_ADVANTAGE"
    } else if late_biomass_share >= 0.45 {
        "NEUTRAL_OR_DRIFT"
    } else {
        "EARLY_WON"
    };

    Ok(V7TournamentReport {
        schema: "frankenlife.v7.tournament.v1",
        early_ckpt: early_ckpt.display().to_string(),
        late_ckpt: late_ckpt.display().to_string(),
        early_source_tick: early.tick().get(),
        early_source_mean_gen: early_mean_gen,
        late_source_tick: late.tick().get(),
        late_source_mean_gen: late_mean_gen,
        sampled_per_cohort: sample_k,
        arena_ticks,
        backend: backend.to_owned(),
        early_final_pop: early_pop,
        late_final_pop: late_pop,
        early_final_biomass: early_bio,
        late_final_biomass: late_bio,
        late_pop_share,
        late_biomass_share,
        refused_births,
        wall_seconds: t0.elapsed().as_secs_f64(),
        verdict,
    })
}

/// Render one Checkpoint v10 (`.flv7`) directly on Apple Silicon Metal 3.0 to PNG (`INV-09` pure).
///
/// # Errors
/// Returns [`CoreError`] on load, Metal render, or PNG write failure.
#[expect(
    clippy::too_many_arguments,
    reason = "camera center, zoom, dimensions, style, color mode, barrier visibility, and exposure stay explicit"
)]
pub fn render_v7_ckpt_png(
    ckpt: &Path,
    out_png: &Path,
    width: u32,
    height: u32,
    center: Option<[f32; 2]>,
    zoom: f32,
    style: V7RenderStyle,
    color_mode: V7ColorMode,
    show_barriers: bool,
    exposure: f32,
) -> Result<(u64, usize), CoreError> {
    let world = V7World::load_checkpoint_file(ckpt)?;
    let cfg = world.validated().config();
    let m_orgs = to_metal_orgs(world.organisms());
    let mut gpu = V7MetalWorld::new(
        world.validated().clone(),
        world.tick().get(),
        world.next_org_id_raw(),
        &world.field.planes,
        &world.field.barrier,
        &m_orgs,
    )?;
    let [cx, cy] = center.unwrap_or([0.5 * (cfg.world.width as f32), 0.5 * (cfg.world.height as f32)]);
    let rgba = gpu.render_frame_rgba8(
        width,
        height,
        cx,
        cy,
        zoom,
        style,
        color_mode,
        show_barriers,
        exposure,
    )?;
    write_rgba8_png(out_png, width, height, &rgba)?;
    Ok((gpu.tick(), gpu.population()))
}

/// Step a Checkpoint v10 directly on Apple Silicon Metal 3.0 and stream GPU-rendered `RGBA8`
/// frames directly to an `ffmpeg` MP4 pipe (and/or optional PNG directory) with zero intermediate
/// disk bloat (`INV-09` pure).
///
/// # Errors
/// Returns [`CoreError`] on load, Metal execution, PNG write, or `ffmpeg` encoding failure.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single GPU-resident step-and-encode loop avoids gigabytes of disk I/O"
)]
pub fn batch_render_v7_video(
    ckpt: &Path,
    frames: usize,
    steps_per_frame: u64,
    width: u32,
    height: u32,
    fps: u32,
    style: V7RenderStyle,
    color_mode: V7ColorMode,
    show_barriers: bool,
    exposure: f32,
    center: Option<[f32; 2]>,
    zoom: f32,
    camera_path: Option<&CameraPath>,
    out_dir: Option<&Path>,
    video: Option<&Path>,
    crf: u32,
    frames_json: Option<&Path>,
) -> Result<Vec<V7FrameRecord>, CoreError> {
    if frames == 0 {
        return Err(CoreError::StateConflict {
            operation: "v7 batch-render",
            detail: "frames must be >= 1".into(),
        });
    }
    if video.is_some() {
        if fps == 0 {
            return Err(CoreError::InvalidConfig(vec![ConfigIssue {
                path: "fps".into(),
                problem: "video fps must be >= 1".into(),
            }]));
        }
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(CoreError::InvalidConfig(vec![ConfigIssue {
                path: "size".into(),
                problem: format!(
                    "yuv420p video encoding requires positive even dimensions, got {width}x{height}"
                ),
            }]));
        }
    }
    let world = V7World::load_checkpoint_file(ckpt)?;
    let cfg = world.validated().config();
    let extent = [cfg.world.width, cfg.world.height];
    let default_center = [0.5 * extent[0], 0.5 * extent[1]];
    let m_orgs = to_metal_orgs(world.organisms());
    let mut gpu = V7MetalWorld::new(
        world.validated().clone(),
        world.tick().get(),
        world.next_org_id_raw(),
        &world.field.planes,
        &world.field.barrier,
        &m_orgs,
    )?;

    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir).map_err(|e| CoreError::StateConflict {
            operation: "v7 batch-render mkdir",
            detail: format!("{e}"),
        })?;
    }

    struct FfmpegPipe(Option<std::process::Child>);
    impl Drop for FfmpegPipe {
        fn drop(&mut self) {
            if let Some(mut child) = self.0.take() {
                drop(child.stdin.take());
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    let mut ffmpeg_pipe = if let Some(vid) = video {
        if let Some(parent) = vid.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| CoreError::StateConflict {
                operation: "v7 video mkdir",
                detail: format!("{e}"),
            })?;
        }
        let child = ProcessCommand::new("ffmpeg")
            .args([
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "-s",
                &format!("{width}x{height}"),
                "-r",
                &fps.to_string(),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                &crf.to_string(),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                &vid.to_string_lossy(),
            ])
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| CoreError::StateConflict {
                operation: "v7 ffmpeg spawn",
                detail: format!("{e}"),
            })?;
        FfmpegPipe(Some(child))
    } else {
        FfmpegPipe(None)
    };

    let mut records = Vec::with_capacity(frames);

    for f_idx in 0..frames {
        if f_idx > 0 && steps_per_frame > 0 {
            gpu.step_n(steps_per_frame)?;
        }
        let t = gpu.tick();
        let (cam_c, cam_z) = if let Some(cp) = camera_path {
            let v = cp.at(t, extent);
            (v.center, v.zoom)
        } else {
            let c = center.map_or(default_center, |[x, y]| [f64::from(x), f64::from(y)]);
            (c, f64::from(zoom))
        };

        let rgba = gpu.render_frame_rgba8(
            width,
            height,
            cam_c[0] as f32,
            cam_c[1] as f32,
            cam_z as f32,
            style,
            color_mode,
            show_barriers,
            exposure,
        )?;

        if let Some(dir) = out_dir {
            let out_png = dir.join(format!("frame_{f_idx:06}.png"));
            write_rgba8_png(&out_png, width, height, &rgba)?;
        }
        if let Some(ref mut child) = ffmpeg_pipe.0
            && let Some(ref mut stdin) = child.stdin
        {
            stdin.write_all(&rgba).map_err(|e| CoreError::StateConflict {
                operation: "v7 ffmpeg write frame",
                detail: format!("frame {f_idx}: {e}"),
            })?;
        }

        records.push(V7FrameRecord {
            frame: f_idx,
            tick: t,
            live: gpu.population(),
            center: cam_c,
            zoom: cam_z,
        });
    }

    if let Some(mut child) = ffmpeg_pipe.0.take() {
        drop(child.stdin.take());
        let status = child.wait().map_err(|e| CoreError::StateConflict {
            operation: "v7 ffmpeg wait",
            detail: format!("{e}"),
        })?;
        if !status.success() {
            return Err(CoreError::StateConflict {
                operation: "v7 ffmpeg encode",
                detail: format!("ffmpeg exited with status {status}"),
            });
        }
    }

    if let Some(fj) = frames_json {
        if let Some(parent) = fj.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| CoreError::StateConflict {
                operation: "v7 frames_json mkdir",
                detail: format!("{e}"),
            })?;
        }
        let encoded = serde_json::to_string_pretty(&records).map_err(|e| CoreError::StateConflict {
            operation: "v7 frames_json serialize",
            detail: format!("{e}"),
        })?;
        std::fs::write(fj, format!("{encoded}\n")).map_err(|e| CoreError::StateConflict {
            operation: "v7 frames_json write",
            detail: format!("{e}"),
        })?;
    }

    Ok(records)
}
