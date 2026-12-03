//! Headless `field-ecology-v6` ("Continuum Protoplasm") CLI orchestration:
//! Checkpoint v8 (`FLV6FILE` / `FLV6CK08`) creation/resumption, Reference CPU &
//! Apple Silicon Metal 3.0 GPU execution, modular `--ab KEY=VALUE` sweep switchboard,
//! pure `INV-09` Power-Diagram frame/batch/video rendering, and the deterministic
//! 5-Axis Emergence & Darwinian Scorecard (`#![forbid(unsafe_code)]`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command as ProcessCommand;
use std::time::Instant;

use flife_backend_metal::v6::{V6MetalOrganism, V6MetalRenderCell, V6MetalWorld};
use flife_core::clock::Tick;
use flife_core::ids::{LineageId, OrganismId};
use flife_core::model::V6_CHEM_CHANNELS;
use flife_core::v6::V6Config;
use flife_core::{ConfigIssue, CoreError, RunConfig, ValidatedConfig, validate};
use flife_engine::v6_world::{V6_FILE_MAGIC, V6Organism, V6World};
use flife_genome::v6_mutation::V6Genome;
use flife_manim::v6_protoplasm::{
    V6CameraStyle, V6RenderStyle, render_v6_rgba8, render_v6_rgba8_with_threads,
};
use flife_render::v6_projection::{
    V6_EPOCH_MAGIC, V6RenderCell, V6RenderEpoch, v6_organism_rgb,
};

const V6_CHEM: usize = V6_CHEM_CHANNELS as usize;
const V6_PLANE_E_AMB: usize = 0;
const V6_PLANE_E_ORG: usize = 1;
const V6_PLANE_CHEM0: usize = 2;
const V6_PLANE_UX: usize = 10;
const V6_PLANE_UY: usize = 11;

#[inline]
fn dot8_v6(a: [f32; V6_CHEM], b: [f32; V6_CHEM]) -> f32 {
    a[0] * b[0]
        + a[1] * b[1]
        + a[2] * b[2]
        + a[3] * b[3]
        + a[4] * b[4]
        + a[5] * b[5]
        + a[6] * b[6]
        + a[7] * b[7]
}
use fmn_codec::CompressionLevel;
use serde::Serialize;

use crate::camera::CameraPath;

/// Founding overrides and modular `--ab KEY=VALUE` experiment switches for `v6`.
#[derive(Debug, Clone, Default)]
pub struct V6InitOverrides {
    /// Override model (`field-ecology-v6`, `-chemistry-only`, `-fresh-offspring`, `-fixed-controller`).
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
    /// Override barrier layout (`open`, `benthic`, `chambers`).
    pub layout: Option<String>,
    /// Repeatable modular A/B switches (`KEY=VALUE`).
    pub ab_switches: Vec<String>,
}

impl V6InitOverrides {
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

/// Top macro-organism summary for camera targeting & inspection.
#[derive(Debug, Clone, Serialize)]
pub struct V6TopBody {
    /// Number of touching kin cells in this cohesive tissue body.
    pub size: usize,
    /// Circular/periodic center of mass `[x, y]` in world units.
    pub com: [f64; 2],
    /// Collective center-of-mass speed (`world_units / s`).
    pub com_speed: f64,
    /// Mean cell radius inside this body.
    pub mean_radius: f64,
    /// Radius polymorphism (`p95 / p05`) inside this body.
    pub radius_ratio: f64,
    /// Radial layering correlation (`|corr(contacts, armor/radius/c_eff)|`) inside this body.
    pub radial_layering: f64,
    /// Dominant founder lineage ID in this body.
    pub dominant_lineage: u64,
    /// Mean mitotic generation inside this body.
    pub mean_generation: f64,
}

/// Deterministic 5-Axis Emergence & Darwinian Scorecard (`INV-09` pure read-only).
#[derive(Debug, Clone, Serialize)]
pub struct V6EmergenceScorecard {
    /// Record schema tag.
    pub schema: &'static str,
    /// Model name.
    pub model: String,
    /// World seed.
    pub seed: u64,
    /// Committed simulation tick.
    pub tick: u64,
    /// Authoritative SHA-256 world state digest when scored from a Checkpoint v8 (`""` on live GPU probes).
    pub digest: String,
    /// Total live organisms.
    pub population: usize,

    // ── Axis 1: Macro-Organism Scale & Polymorphism ──
    /// Cohesive tissue bodies with `size >= 20`.
    pub body_count_ge_20: usize,
    /// Cohesive tissue bodies with `size >= 100`.
    pub body_count_ge_100: usize,
    /// Cohesive tissue bodies with `size >= 500`.
    pub body_count_ge_500: usize,
    /// Cohesive tissue bodies with `size >= 2000`.
    pub body_count_ge_2000: usize,
    /// Largest single cohesive tissue body (cells).
    pub max_body_size: usize,
    /// Biomass-weighted body size `sum(size_k^2) / sum(size_k)`.
    pub biomass_weighted_body_size: f64,
    /// Fraction of live cells in bodies of size `>= 100`.
    pub frac_biomass_ge_100: f64,
    /// Fraction of live cells in bodies of size `>= 500`.
    pub frac_biomass_ge_500: f64,
    /// 5th-percentile cell radius (`world_units`).
    pub radius_p05: f64,
    /// Median cell radius (`world_units`).
    pub radius_p50: f64,
    /// 95th-percentile cell radius (`world_units`).
    pub radius_p95: f64,
    /// Cell size polymorphism ratio `p95 / p05`.
    pub radius_polymorphism_ratio: f64,

    // ── Axis 2: Exclusion Moats, Figure-Ground & Non-Circular Contours ──
    /// Open-space void fraction on `128x128` occupancy grid (`target: 0.30..0.82`).
    pub void_fraction: f64,
    /// Sharpness of occupied-to-void boundary transitions.
    pub boundary_sharpness: f64,
    /// Moat suppression contrast (`1 - moat_ring_density / mean_occupied_density`).
    pub moat_contrast: f64,
    /// Mean isoperimetric complexity `P^2 / (4*pi*A)` across bodies `>= 50` (`> 1.8` = non-circular lobes/chambers).
    pub mean_isoperimetric_ratio: f64,

    // ── Axis 3: Viscous Protoplasmic Motion Coherence & Active Locomotion ──
    /// Mean individual cell speed (`world_units / s`).
    pub mean_cell_speed: f64,
    /// Mean cosine velocity alignment across touching neighbors (`>= 0.70` = laminar protoplasmic flow).
    pub neighbor_velocity_alignment: f64,
    /// Biomass-weighted center-of-mass speed across bodies `>= 50`.
    pub macro_com_speed: f64,
    /// Ratio `macro_com_speed / mean_cell_speed` (coordinated translation vs in-place jitter).
    pub com_to_cell_speed_ratio: f64,
    /// RMS velocity magnitude of the 2D viscous fluid velocity field.
    pub fluid_rms_speed: f64,

    // ── Axis 4: Clonal Layered Anatomy & Division of Labor ──
    /// Mean within-body genetic kinship `||mean(c_base)||` across bodies `>= 50` (`~0.9+` clonal vs `<0.4` confetti).
    pub within_body_genetic_kinship: f64,
    /// Mean within-body phenotype dispersion (`c_eff`, armor, bite, radius) for bodies `>= 50`.
    pub within_body_phenotype_std: f64,
    /// Mean radial layering correlation `|corr(contacts, armor/radius/c_eff)|` for bodies `>= 50`.
    pub radial_layering_corr: f64,
    /// Ecological trophic/size/chemical guild Shannon entropy.
    pub trophic_niche_entropy: f64,
    /// Population mean dermal armor `[0, 1]`.
    pub mean_armor: f64,
    /// Population mean engulfment bite effort `[0, 1]`.
    pub mean_bite: f64,

    // ── Axis 5: Darwinian Evolutionary Depth & Ecological Fitness ──
    /// Mean mitotic generation across live population.
    pub mean_generation: f64,
    /// 90th-percentile mitotic generation.
    pub p90_generation: u32,
    /// Maximum mitotic generation.
    pub max_generation: u32,
    /// Surviving distinct founder lineages.
    pub distinct_lineages: usize,
    /// Shannon entropy across surviving lineages.
    pub lineage_entropy: f64,
    /// Total conserved field energy (`E_amb + E_org`).
    pub field_energy: f64,
    /// Total conserved organism energy (`sum(E + E_struct)`).
    pub organism_energy: f64,
    /// Biomass energy capture efficiency `org_E / (org_E + field_E)`.
    pub energy_capture_efficiency: f64,
    /// RMS norm of the 8-channel chemical warfare/signaling field `||M||_2`.
    pub chem_field_rms: f64,

    // ── Deterministic Axis Scores (0..100) & Composite Verdict ──
    /// Axis 1 score (`0..100`).
    pub axis1_scale_score: f64,
    /// Axis 2 score (`0..100`).
    pub axis2_moat_contour_score: f64,
    /// Axis 3 score (`0..100`).
    pub axis3_locomotion_score: f64,
    /// Axis 4 score (`0..100`).
    pub axis4_anatomy_score: f64,
    /// Axis 5 score (`0..100`).
    pub axis5_darwinian_score: f64,
    /// Overall composite life-like emergence score (`0..100`).
    pub composite_lifelike_score: f64,
    /// Diagnostic flags highlighting any weak axes (or `["PASS_LIFELIKE"]`).
    pub flags: Vec<String>,
    /// Top 8 largest cohesive macro-organisms for automatic camera inspection.
    pub top_bodies: Vec<V6TopBody>,
}

/// NDJSON progress record emitted by `flife v6 run`.
#[derive(Debug, Clone, Serialize)]
pub struct V6RunRecord {
    /// Record schema tag.
    pub schema: &'static str,
    /// Committed tick.
    pub tick: u64,
    /// Live organism count.
    pub population: u32,
    /// Births since last report.
    pub births_window: u64,
    /// Somatic interior births since last report.
    pub somatic_births_window: u64,
    /// Deaths since last report.
    pub deaths_window: u64,
    /// Capacity-refused births since last report (`INV-12`).
    pub refused_window: u64,
    /// Measured throughput over window (`ticks / s`).
    pub ticks_per_second: f64,
    /// Conserved field energy.
    pub field_energy: f64,
    /// Conserved organism energy.
    pub organism_energy: f64,
    /// Biomass-weighted cohesive body size.
    pub biomass_weighted_body_size: f64,
    /// Largest single cohesive body size.
    pub max_body_size: usize,
    /// Radius polymorphism `p95 / p05`.
    pub radius_polymorphism_ratio: f64,
    /// Open-space void fraction.
    pub void_fraction: f64,
    /// Touching-neighbor velocity alignment (`cos`).
    pub neighbor_velocity_alignment: f64,
    /// Radial layering correlation inside large bodies.
    pub radial_layering_corr: f64,
    /// Mean mitotic generation.
    pub mean_generation: f64,
    /// Composite 5-axis life-like score (`0..100`).
    pub composite_lifelike_score: f64,
}

/// Options for [`run_v6_world`].
#[derive(Debug, Clone)]
pub struct V6RunOptions {
    /// Execution backend (`"metal"` or `"cpu"`).
    pub backend: String,
    /// Number of ticks to advance.
    pub ticks: u64,
    /// NDJSON reporting interval in ticks.
    pub every: u64,
    /// Optional final Checkpoint v8 output path.
    pub out_ckpt: Option<PathBuf>,
    /// Optional periodic checkpoint directory (for longitudinal Darwinian tracking!).
    pub ckpt_dir: Option<PathBuf>,
    /// Periodic checkpoint stride (`0` = disabled).
    pub ckpt_every: u64,
    /// Optional `.v6epoch` export directory.
    pub epoch_dir: Option<PathBuf>,
    /// Optional PNG frame export directory.
    pub render_dir: Option<PathBuf>,
    /// Frame/epoch export stride (`0` = disabled).
    pub render_every: u64,
    /// Presentation color mapping (`expressed`, `genome`, `layer`, `size`, `trophic`).
    pub color_mode: String,
    /// Camera & visual style.
    pub camera: V6CameraStyle,
}

/// Parse a CLI V6 render style string.
///
/// # Errors
/// Returns [`CoreError::InvalidConfig`] on unrecognized style names.
pub fn parse_v6_style(name: &str) -> Result<V6RenderStyle, CoreError> {
    V6RenderStyle::from_name(name).ok_or_else(|| {
        CoreError::InvalidConfig(vec![ConfigIssue {
            path: "style".into(),
            problem: format!(
                "unrecognized v6 style `{name}`; expected `protoplasm`, `field-overlay`, `raw-energy`, or `raw-fluid`"
            ),
        }])
    })
}

fn apply_v6_overrides(cfg: &mut RunConfig, ov: &V6InitOverrides) -> Result<(), CoreError> {
    if let Some(m) = &ov.model {
        cfg.model = m.clone();
    }
    if let Some(s) = ov.seed {
        cfg.seed = s;
    }
    if let Some(n) = ov.initial_count {
        cfg.population.initial_count = n;
    }
    if let Some(m) = ov.maximum_count {
        cfg.population.maximum_count = m;
    }
    if let Some(g) = ov.grid_size {
        cfg.world.grid_width = g;
        cfg.world.grid_height = g;
    }
    if let Some(w) = ov.world_size {
        cfg.world.width = w;
        cfg.world.height = w;
    }
    let Some(v6) = cfg.v6.as_mut() else {
        return Err(CoreError::InvalidConfig(vec![ConfigIssue {
            path: "v6".into(),
            problem: "preset is missing [v6] section".into(),
        }]));
    };
    if let Some(l) = &ov.layout {
        v6.fluid.layout = l.clone();
    }
    for raw in &ov.ab_switches {
        let Some((k, v)) = raw.split_once('=') else {
            return Err(CoreError::InvalidConfig(vec![ConfigIssue {
                path: "--ab".into(),
                problem: format!("expected KEY=VALUE, got `{raw}`"),
            }]));
        };
        apply_v6_ab_switch(cfg, k.trim(), v.trim())?;
    }
    Ok(())
}

fn parse_bool_sw(k: &str, v: &str) -> Result<bool, CoreError> {
    match v {
        "on" | "true" | "1" => Ok(true),
        "off" | "false" | "0" => Ok(false),
        _ => Err(CoreError::InvalidConfig(vec![ConfigIssue {
            path: format!("--ab {k}"),
            problem: format!("expected on/off/true/false, got `{v}`"),
        }])),
    }
}

fn parse_f64_sw(k: &str, v: &str) -> Result<f64, CoreError> {
    v.parse::<f64>().map_err(|_| {
        CoreError::InvalidConfig(vec![ConfigIssue {
            path: format!("--ab {k}"),
            problem: format!("expected float, got `{v}`"),
        }])
    })
}

fn parse_u32_sw(k: &str, v: &str) -> Result<u32, CoreError> {
    v.parse::<u32>().map_err(|_| {
        CoreError::InvalidConfig(vec![ConfigIssue {
            path: format!("--ab {k}"),
            problem: format!("expected uint, got `{v}`"),
        }])
    })
}

fn apply_v6_ab_switch(cfg: &mut RunConfig, key: &str, val: &str) -> Result<(), CoreError> {
    let Some(v6) = cfg.v6.as_mut() else {
        return Err(CoreError::InvalidConfig(vec![ConfigIssue {
            path: "v6".into(),
            problem: "missing [v6] config".into(),
        }]));
    };
    match key {
        "adhesion" => v6.tissue.adhesion_enabled = parse_bool_sw(key, val)?,
        "adh_kin" => v6.tissue.adhesion_kin_strength = parse_f64_sw(key, val)?,
        "adh_het" => v6.tissue.adhesion_hetero_strength = parse_f64_sw(key, val)?,
        "adh_range" => v6.tissue.adhesion_range_mult = parse_f64_sw(key, val)?,
        "repulsion" => v6.tissue.repulsion_stiffness = parse_f64_sw(key, val)?,
        "visco" => v6.tissue.viscoelastic_damping = parse_f64_sw(key, val)?,
        "atp_cond" => v6.tissue.atp_conductance = parse_f64_sw(key, val)?,
        "r_base" => v6.tissue.base_radius = parse_f64_sw(key, val)?,
        "r_min" => v6.tissue.min_radius_mult = parse_f64_sw(key, val)?,
        "r_max" => v6.tissue.max_radius_mult = parse_f64_sw(key, val)?,
        "r_grow" => v6.tissue.radius_growth_rate = parse_f64_sw(key, val)?,
        "struct_e" => v6.tissue.struct_energy_base = parse_f64_sw(key, val)?,
        "h_diff" => v6.tissue.h_diffusion = parse_f64_sw(key, val)?,
        "h_rate" => v6.tissue.h_update_rate = parse_f64_sw(key, val)?,
        "epi_mod" => v6.tissue.epi_modulation_strength = parse_f64_sw(key, val)?,
        "kick" => v6.tissue.asymmetric_division_kick = parse_f64_sw(key, val)?,
        "fluid" => v6.fluid.fluid_enabled = parse_bool_sw(key, val)?,
        "fluid_visc" => v6.fluid.fluid_viscosity = parse_f64_sw(key, val)?,
        "fluid_damp" => v6.fluid.fluid_damping = parse_f64_sw(key, val)?,
        "fluid_coup" => v6.fluid.fluid_coupling = parse_f64_sw(key, val)?,
        "advection" => v6.fluid.field_advection = parse_f64_sw(key, val)?,
        "drag" => v6.fluid.drag_rate = parse_f64_sw(key, val)?,
        "max_acc" => v6.fluid.max_acceleration = parse_f64_sw(key, val)?,
        "max_speed" => v6.fluid.max_speed = parse_f64_sw(key, val)?,
        "gravity" => v6.fluid.gravity = parse_f64_sw(key, val)?,
        "chem" => v6.fluid.chem_enabled = parse_bool_sw(key, val)?,
        "chem_diff" => v6.fluid.chem_diffusion = parse_f64_sw(key, val)?,
        "chem_decay" => v6.fluid.chem_decay_per_second = parse_f64_sw(key, val)?,
        "chem_force" => v6.fluid.chem_force_strength = parse_f64_sw(key, val)?,
        "chem_tox" => v6.fluid.chem_toxicity_rate = parse_f64_sw(key, val)?,
        "chem_tox_th" => v6.fluid.chem_toxicity_threshold = parse_f64_sw(key, val)?,
        "meta_shed" => v6.fluid.metabolic_shed_rate = parse_f64_sw(key, val)?,
        "emit_rate" => v6.fluid.active_emit_energy_rate = parse_f64_sw(key, val)?,
        "emit_sig" => v6.fluid.emit_signal_per_energy = parse_f64_sw(key, val)?,
        "far_vision" => v6.fluid.far_vision_enabled = parse_bool_sw(key, val)?,
        "res_mode" => v6.ecology.resource_mode = val.to_owned(),
        "power" => v6.ecology.power_per_area = parse_f64_sw(key, val)?,
        "plume_count" => v6.ecology.plume_count = parse_u32_sw(key, val)?,
        "plume_radius" => v6.ecology.plume_radius = parse_f64_sw(key, val)?,
        "plume_speed" => v6.ecology.plume_speed = parse_f64_sw(key, val)?,
        "bg_frac" => v6.ecology.background_fraction = parse_f64_sw(key, val)?,
        "canopy" => v6.ecology.canopy_shading = parse_f64_sw(key, val)?,
        "org_decay" => v6.ecology.organic_decay_per_second = parse_f64_sw(key, val)?,
        "org_mult" => v6.ecology.organic_uptake_multiplier = parse_f64_sw(key, val)?,
        "int_basal" => v6.ecology.interior_basal_fraction = parse_f64_sw(key, val)?,
        "pred" => v6.ecology.predation_enabled = parse_bool_sw(key, val)?,
        "bite_rate" => v6.ecology.bite_rate_per_second = parse_f64_sw(key, val)?,
        "mhc_th" => v6.ecology.kin_mismatch_threshold = parse_f64_sw(key, val)?,
        "pred_eff" => v6.ecology.predation_efficiency = parse_f64_sw(key, val)?,
        "armor_red" => v6.ecology.armor_damage_reduction = parse_f64_sw(key, val)?,
        "som_p" => v6.ecology.somatic_weight_probability = parse_f64_sw(key, val)?,
        "germ_p" => v6.ecology.germline_weight_probability = parse_f64_sw(key, val)?,
        "w_std" => v6.ecology.weight_std = parse_f64_sw(key, val)?,
        "macro_p" => v6.ecology.macro_mutation_probability = parse_f64_sw(key, val)?,
        "t_std" => v6.ecology.trait_std = parse_f64_sw(key, val)?,
        "sen_scale" => v6.ecology.senescence_scale_seconds = parse_f64_sw(key, val)?,
        "basal" => cfg.costs.basal_energy_per_second = parse_f64_sw(key, val)?,
        "birth_e" => cfg.costs.birth_energy = parse_f64_sw(key, val)?,
        "uptake" => cfg.chemistry.uptake_capacity_per_second = parse_f64_sw(key, val)?,
        "cooldown" => cfg.reproduction.cooldown_seconds = parse_f64_sw(key, val)?,
        "diff_e" => cfg.world.diffusion = parse_f64_sw(key, val)?,
        "decay_e" => cfg.world.decay_per_second = parse_f64_sw(key, val)?,
        "hidden" => {
            let h = parse_u32_sw(key, val)?;
            cfg.controller.hidden_widths = vec![h];
        }
        other => {
            return Err(CoreError::InvalidConfig(vec![ConfigIssue {
                path: format!("--ab {other}"),
                problem: format!("unrecognized v6 A/B switch `{other}`"),
            }]));
        }
    }
    Ok(())
}

/// Load either a `field-ecology-v6*` TOML preset (with overrides) or a sealed Checkpoint v8 (`.flv6`).
///
/// # Errors
/// Returns [`CoreError`] on read, TOML/config validation, or checkpoint decode errors.
pub fn load_v6_world_from_path(
    input: &Path,
    overrides: &V6InitOverrides,
) -> Result<V6World, CoreError> {
    let bytes = std::fs::read(input).map_err(|e| {
        CoreError::InvalidConfig(vec![ConfigIssue {
            path: input.display().to_string(),
            problem: format!("failed to read input: {e}"),
        }])
    })?;
    if bytes.len() >= 8 && bytes[..8] == V6_FILE_MAGIC {
        if !overrides.is_empty() {
            return Err(CoreError::StateConflict {
                operation: "v6 resume",
                detail: "INV-14 refusal: founding overrides / --ab switches cannot mutate a sealed Checkpoint v8".into(),
            });
        }
        return V6World::decode_checkpoint_v8(&bytes);
    }
    let text = String::from_utf8(bytes).map_err(|e| {
        CoreError::InvalidConfig(vec![ConfigIssue {
            path: input.display().to_string(),
            problem: format!("invalid UTF-8 TOML: {e}"),
        }])
    })?;
    let mut cfg: RunConfig = toml::from_str(&text).map_err(|e| {
        CoreError::InvalidConfig(vec![ConfigIssue {
            path: input.display().to_string(),
            problem: format!("TOML parse error: {e}"),
        }])
    })?;
    apply_v6_overrides(&mut cfg, overrides)?;
    let validated = validate(cfg)?;
    V6World::new(validated)
}

/// Initialize a sealed Checkpoint v8 (`FLV6FILE`) from a `v6` preset + optional overrides.
///
/// # Errors
/// Returns [`CoreError`] on config, init, or I/O failure.
pub fn init_v6_checkpoint(
    preset: &Path,
    out: &Path,
    overrides: &V6InitOverrides,
) -> Result<(u64, usize, String), CoreError> {
    let world = load_v6_world_from_path(preset, overrides)?;
    let bytes = world.encode_checkpoint_v8();
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| CoreError::StateConflict {
            operation: "v6 init-ckpt mkdir",
            detail: format!("{e}"),
        })?;
    }
    std::fs::write(out, &bytes).map_err(|e| CoreError::StateConflict {
        operation: "v6 init-ckpt write",
        detail: format!("{e}"),
    })?;
    Ok((
        world.tick().get(),
        world.organisms().len(),
        world.state_digest().to_hex(),
    ))
}

/// Internal lightweight cell view shared by CPU and Metal scorecard computation.
struct ScoreCell {
    lineage: u64,
    generation: u32,
    pos: [f32; 2],
    vel: [f32; 2],
    radius: f32,
    energy: f32,
    struct_energy: f32,
    contacts: u16,
    armor: f32,
    bite: f32,
    c_eff: [f32; V6_CHEM],
    c_base: [f32; V6_CHEM],
}

#[inline]
fn wrap_delta_f64(d: f64, span: f64) -> f64 {
    let half = 0.5 * span;
    if d > half {
        d - span
    } else if d < -half {
        d + span
    } else {
        d
    }
}

fn pearson_abs(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    if n < 8 {
        return 0.0;
    }
    let nf = n as f64;
    let mx = xs.iter().sum::<f64>() / nf;
    let my = ys.iter().sum::<f64>() / nf;
    let mut sxy = 0.0_f64;
    let mut sxx = 0.0_f64;
    let mut syy = 0.0_f64;
    for i in 0..n {
        let dx = xs[i] - mx;
        let dy = ys[i] - my;
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    if sxx <= 1e-12 || syy <= 1e-12 {
        return 0.0;
    }
    (sxy / (sxx * syy).sqrt()).abs().clamp(0.0, 1.0)
}

#[expect(
    clippy::too_many_lines,
    reason = "complete 5-axis deterministic emergence scorecard stays transparent in one function"
)]
fn compute_v6_scorecard(
    validated: &ValidatedConfig,
    v6: &V6Config,
    tick: u64,
    planes: &[f32],
    barrier: &[u8],
    cells: &[ScoreCell],
) -> V6EmergenceScorecard {
    let cfg = validated.config();
    let ww = cfg.world.width;
    let wh = cfg.world.height;
    let gw = cfg.world.grid_width as usize;
    let gh = cfg.world.grid_height as usize;
    let n_grid = gw * gh;
    let clamp_y = v6.fluid.layout == "benthic";
    let n = cells.len();

    // Field stats
    let mut field_energy = 0.0_f64;
    let mut u2_sum = 0.0_f64;
    let mut c2_sum = 0.0_f64;
    let mut open_grid = 0_usize;
    for i in 0..n_grid {
        if barrier[i] == 0 {
            open_grid += 1;
            field_energy += f64::from(planes[V6_PLANE_E_AMB * n_grid + i])
                + f64::from(planes[V6_PLANE_E_ORG * n_grid + i]);
            let ux = f64::from(planes[V6_PLANE_UX * n_grid + i]);
            let uy = f64::from(planes[V6_PLANE_UY * n_grid + i]);
            u2_sum += ux * ux + uy * uy;
            let mut m2 = 0.0_f64;
            for c in 0..V6_CHEM {
                let v = f64::from(planes[(V6_PLANE_CHEM0 + c) * n_grid + i]);
                m2 += v * v;
            }
            c2_sum += m2;
        }
    }
    let open_f = open_grid.max(1) as f64;
    let fluid_rms_speed = (u2_sum / open_f).sqrt();
    let chem_field_rms = (c2_sum / open_f).sqrt();

    if n == 0 {
        return V6EmergenceScorecard {
            schema: "frankenlife.v6.scorecard.v1",
            model: cfg.model.clone(),
            seed: cfg.seed,
            tick,
            digest: String::new(),
            population: 0,
            body_count_ge_20: 0,
            body_count_ge_100: 0,
            body_count_ge_500: 0,
            body_count_ge_2000: 0,
            max_body_size: 0,
            biomass_weighted_body_size: 0.0,
            frac_biomass_ge_100: 0.0,
            frac_biomass_ge_500: 0.0,
            radius_p05: 0.0,
            radius_p50: 0.0,
            radius_p95: 0.0,
            radius_polymorphism_ratio: 1.0,
            void_fraction: 1.0,
            boundary_sharpness: 0.0,
            moat_contrast: 0.0,
            mean_isoperimetric_ratio: 0.0,
            mean_cell_speed: 0.0,
            neighbor_velocity_alignment: 0.0,
            macro_com_speed: 0.0,
            com_to_cell_speed_ratio: 0.0,
            fluid_rms_speed,
            within_body_genetic_kinship: 0.0,
            within_body_phenotype_std: 0.0,
            radial_layering_corr: 0.0,
            trophic_niche_entropy: 0.0,
            mean_armor: 0.0,
            mean_bite: 0.0,
            mean_generation: 0.0,
            p90_generation: 0,
            max_generation: 0,
            distinct_lineages: 0,
            lineage_entropy: 0.0,
            field_energy,
            organism_energy: 0.0,
            energy_capture_efficiency: 0.0,
            chem_field_rms,
            axis1_scale_score: 0.0,
            axis2_moat_contour_score: 0.0,
            axis3_locomotion_score: 0.0,
            axis4_anatomy_score: 0.0,
            axis5_darwinian_score: 0.0,
            composite_lifelike_score: 0.0,
            flags: vec!["EXTINCT".into()],
            top_bodies: Vec::new(),
        };
    }

    // Spatial hash for O(N) cohesive tissue BFS + velocity alignment
    let r_max = v6.tissue.base_radius * v6.tissue.max_radius_mult;
    let adh_mult = v6.tissue.adhesion_range_mult;
    let bin_size = (2.0 * r_max * adh_mult).max(3.0 * v6.tissue.base_radius);
    let bx = ((ww / bin_size).floor() as usize).clamp(4, 512);
    let by = ((wh / bin_size).floor() as usize).clamp(4, 512);
    let mut head = vec![usize::MAX; bx * by];
    let mut next = vec![usize::MAX; n];
    for (i, c) in cells.iter().enumerate() {
        let ix = (((f64::from(c.pos[0]) / ww) * bx as f64).floor() as isize).rem_euclid(bx as isize) as usize;
        let iy_raw = ((f64::from(c.pos[1]) / wh) * by as f64).floor() as isize;
        let iy = if clamp_y {
            iy_raw.clamp(0, by as isize - 1) as usize
        } else {
            iy_raw.rem_euclid(by as isize) as usize
        };
        let b = iy * bx + ix;
        next[i] = head[b];
        head[b] = i;
    }

    // Build touching kin cohesive bodies via O(N) Union-Find + velocity alignment in one pass
    let mut uf_parent: Vec<usize> = (0..n).collect();
    let uf_find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    let mut align_sum = 0.0_f64;
    let mut align_cnt = 0_u64;

    for i in 0..n {
        let ci = &cells[i];
        let ix0 = (((f64::from(ci.pos[0]) / ww) * bx as f64).floor() as isize).rem_euclid(bx as isize);
        let iy0_raw = ((f64::from(ci.pos[1]) / wh) * by as f64).floor() as isize;
        let iy0 = if clamp_y {
            iy0_raw.clamp(0, by as isize - 1)
        } else {
            iy0_raw.rem_euclid(by as isize)
        };
        let si = (f64::from(ci.vel[0]).hypot(f64::from(ci.vel[1]))).max(0.0);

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
                let mut walk = 0_u32;
                while j != usize::MAX && walk < 256 {
                    walk += 1;
                    if j > i {
                        let cj = &cells[j];
                        let dx = wrap_delta_f64(f64::from(cj.pos[0] - ci.pos[0]), ww);
                        let dy = if clamp_y {
                            f64::from(cj.pos[1] - ci.pos[1])
                        } else {
                            wrap_delta_f64(f64::from(cj.pos[1] - ci.pos[1]), wh)
                        };
                        let rij = f64::from(ci.radius + cj.radius);
                        let cut = rij * adh_mult.min(1.55);
                        let d2 = dx * dx + dy * dy;
                        if d2 < cut * cut {
                            let q_mhc = dot8_v6(ci.c_base, cj.c_base);
                            if q_mhc > 0.25 {
                                let ri = uf_find(&mut uf_parent, i);
                                let rj = uf_find(&mut uf_parent, j);
                                if ri != rj {
                                    uf_parent[rj] = ri;
                                }
                            }
                            if d2 < (1.35 * rij) * (1.35 * rij) {
                                let sj = f64::from(cj.vel[0]).hypot(f64::from(cj.vel[1]));
                                if si > 0.05 && sj > 0.05 {
                                    let dot_v = f64::from(ci.vel[0]) * f64::from(cj.vel[0])
                                        + f64::from(ci.vel[1]) * f64::from(cj.vel[1]);
                                    align_sum += (dot_v / (si * sj)).clamp(-1.0, 1.0);
                                    align_cnt += 1;
                                }
                            }
                        }
                    }
                    j = next[j];
                }
            }
        }
    }

    let neighbor_velocity_alignment = if align_cnt > 0 {
        align_sum / align_cnt as f64
    } else {
        0.0
    };

    // Group connected-component cohesive bodies from Union-Find roots
    let mut root_to_cid = vec![usize::MAX; n];
    let mut comp_id = vec![0_usize; n];
    let mut components: Vec<Vec<usize>> = Vec::new();
    for (i, cid_slot) in comp_id.iter_mut().enumerate() {
        let root = uf_find(&mut uf_parent, i);
        let cid = if root_to_cid[root] == usize::MAX {
            let id = components.len();
            root_to_cid[root] = id;
            components.push(Vec::new());
            id
        } else {
            root_to_cid[root]
        };
        *cid_slot = cid;
        components[cid].push(i);
    }

    // 128x128 occupancy grid for Axis 2 (void fraction, boundary sharpness, moat contrast, isoperimetric contours)
    const OCC_G: usize = 128;
    let mut occ = vec![0_u32; OCC_G * OCC_G];
    let mut occ_comp = vec![usize::MAX; OCC_G * OCC_G];
    let mut body_cells_grid: Vec<Vec<(usize, usize)>> = vec![Vec::new(); components.len()];
    for (i, c) in cells.iter().enumerate() {
        let ox = (((f64::from(c.pos[0]) / ww) * OCC_G as f64).floor() as isize)
            .rem_euclid(OCC_G as isize) as usize;
        let oy = (((f64::from(c.pos[1]) / wh) * OCC_G as f64).floor() as isize)
            .clamp(0, OCC_G as isize - 1) as usize;
        let idx = oy * OCC_G + ox;
        occ[idx] += 1;
        let cid = comp_id[i];
        if occ_comp[idx] == usize::MAX {
            occ_comp[idx] = cid;
            body_cells_grid[cid].push((ox, oy));
        }
    }

    let mut zero_cells = 0_usize;
    let mut occ_sum_nonzero = 0.0_f64;
    let mut nonzero_cnt = 0_usize;
    let mut edge_grad_sum = 0.0_f64;
    let mut edge_cnt = 0_usize;
    for y in 0..OCC_G {
        let yd = (y + 1) % OCC_G;
        for x in 0..OCC_G {
            let xr = (x + 1) % OCC_G;
            let v = occ[y * OCC_G + x];
            if v == 0 {
                zero_cells += 1;
            } else {
                occ_sum_nonzero += f64::from(v);
                nonzero_cnt += 1;
            }
            let vr = occ[y * OCC_G + xr];
            let vd = occ[yd * OCC_G + x];
            if (v == 0) != (vr == 0) {
                edge_grad_sum += (f64::from(v) - f64::from(vr)).abs();
                edge_cnt += 1;
            }
            if (v == 0) != (vd == 0) {
                edge_grad_sum += (f64::from(v) - f64::from(vd)).abs();
                edge_cnt += 1;
            }
        }
    }
    let void_fraction = zero_cells as f64 / (OCC_G * OCC_G) as f64;
    let mean_occ_nz = if nonzero_cnt > 0 {
        occ_sum_nonzero / nonzero_cnt as f64
    } else {
        1.0
    };
    let boundary_sharpness = if edge_cnt > 0 {
        (edge_grad_sum / edge_cnt as f64) / mean_occ_nz.max(1e-6)
    } else {
        0.0
    };

    // Moat contrast: mean density 2..4 grid cells outside large-body perimeters vs global average density
    let global_mean_occ = n as f64 / (OCC_G * OCC_G) as f64;
    let mut moat_ring_sum = 0.0_f64;
    let mut moat_ring_cnt = 0_usize;
    let mut isoperimetric_sum = 0.0_f64;
    let mut isoperimetric_cnt = 0_usize;

    for (cid, members) in components.iter().enumerate() {
        if members.len() < 50 {
            continue;
        }
        let pix = &body_cells_grid[cid];
        if pix.len() < 4 {
            continue;
        }
        let mut set: BTreeSet<(usize, usize)> = BTreeSet::new();
        for &(x, y) in pix {
            set.insert((x, y));
        }
        let mut perim = 0_usize;
        for &(x, y) in &set {
            let xl = (x + OCC_G - 1) % OCC_G;
            let xr = (x + 1) % OCC_G;
            let yu = (y + OCC_G - 1) % OCC_G;
            let yd = (y + 1) % OCC_G;
            let mut is_edge = false;
            for nb in [(xl, y), (xr, y), (x, yu), (x, yd)] {
                if !set.contains(&nb) {
                    perim += 1;
                    is_edge = true;
                }
            }
            if is_edge {
                // Sample moat ring at distance 2..=4 grid cells outward
                for dy in -4_isize..=4 {
                    for dx in -4_isize..=4 {
                        let r2 = dx * dx + dy * dy;
                        if (4..=16).contains(&r2) {
                            let sx = (x as isize + dx).rem_euclid(OCC_G as isize) as usize;
                            let sy = (y as isize + dy).rem_euclid(OCC_G as isize) as usize;
                            if !set.contains(&(sx, sy)) {
                                moat_ring_sum += f64::from(occ[sy * OCC_G + sx]);
                                moat_ring_cnt += 1;
                            }
                        }
                    }
                }
            }
        }
        let area = set.len() as f64;
        let iso = (perim as f64 * perim as f64) / (4.0 * core::f64::consts::PI * area);
        isoperimetric_sum += iso;
        isoperimetric_cnt += 1;
    }

    let moat_contrast = if moat_ring_cnt > 0 && global_mean_occ > 1e-6 {
        let ring_avg = moat_ring_sum / moat_ring_cnt as f64;
        (1.0 - ring_avg / global_mean_occ).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mean_isoperimetric_ratio = if isoperimetric_cnt > 0 {
        isoperimetric_sum / isoperimetric_cnt as f64
    } else {
        0.0
    };

    // Per-body stats (Axis 1, 3, 4)
    let mut body_count_ge_20 = 0_usize;
    let mut body_count_ge_100 = 0_usize;
    let mut body_count_ge_500 = 0_usize;
    let mut body_count_ge_2000 = 0_usize;
    let mut max_body_size = 0_usize;
    let mut sum_s2 = 0.0_f64;
    let mut bio_ge_100 = 0_usize;
    let mut bio_ge_500 = 0_usize;

    let mut macro_com_wsum = 0.0_f64;
    let mut macro_com_wt = 0.0_f64;
    let mut kinship_wsum = 0.0_f64;
    let mut pheno_std_wsum = 0.0_f64;
    let mut layer_corr_wsum = 0.0_f64;
    let mut anat_wt = 0.0_f64;

    let mut body_summaries: Vec<V6TopBody> = Vec::new();
    let tau = core::f64::consts::TAU;

    for members in &components {
        let sz = members.len();
        max_body_size = max_body_size.max(sz);
        sum_s2 += (sz as f64) * (sz as f64);
        if sz >= 20 {
            body_count_ge_20 += 1;
        }
        if sz >= 100 {
            body_count_ge_100 += 1;
            bio_ge_100 += sz;
        }
        if sz >= 500 {
            body_count_ge_500 += 1;
            bio_ge_500 += sz;
        }
        if sz >= 2000 {
            body_count_ge_2000 += 1;
        }

        if sz >= 50 {
            let mut vx_s = 0.0_f64;
            let mut vy_s = 0.0_f64;
            let mut sin_x = 0.0_f64;
            let mut cos_x = 0.0_f64;
            let mut sin_y = 0.0_f64;
            let mut cos_y = 0.0_f64;
            let mut y_lin = 0.0_f64;
            let mut gen_sum = 0.0_f64;
            let mut lin_counts: BTreeMap<u64, usize> = BTreeMap::new();

            let mut radii = Vec::with_capacity(sz);
            let mut contacts_v = Vec::with_capacity(sz);
            let mut armors_v = Vec::with_capacity(sz);
            let mut bites_v = Vec::with_capacity(sz);
            let mut shifts_v = Vec::with_capacity(sz);
            let mut mean_ce = [0.0_f64; V6_CHEM];
            let mut mean_cb = [0.0_f64; V6_CHEM];

            for &idx in members {
                let c = &cells[idx];
                vx_s += f64::from(c.vel[0]);
                vy_s += f64::from(c.vel[1]);
                let ax = (f64::from(c.pos[0]) / ww) * tau;
                sin_x += ax.sin();
                cos_x += ax.cos();
                if clamp_y {
                    y_lin += f64::from(c.pos[1]);
                } else {
                    let ay = (f64::from(c.pos[1]) / wh) * tau;
                    sin_y += ay.sin();
                    cos_y += ay.cos();
                }
                gen_sum += f64::from(c.generation);
                *lin_counts.entry(c.lineage).or_insert(0) += 1;

                let r = f64::from(c.radius);
                radii.push(r);
                contacts_v.push(f64::from(c.contacts));
                armors_v.push(f64::from(c.armor));
                bites_v.push(f64::from(c.bite));
                // Epigenetic differentiation shift from base genome
                let shift = (1.0 - f64::from(dot8_v6(c.c_eff, c.c_base))).clamp(0.0, 2.0);
                shifts_v.push(shift);
                for ch in 0..V6_CHEM {
                    mean_ce[ch] += f64::from(c.c_eff[ch]);
                    mean_cb[ch] += f64::from(c.c_base[ch]);
                }
            }

            let sf = sz as f64;
            let com_speed = (vx_s / sf).hypot(vy_s / sf);
            macro_com_wsum += com_speed * sf;
            macro_com_wt += sf;

            for v in &mut mean_ce {
                *v /= sf;
            }
            let mut cb_norm2 = 0.0_f64;
            for v in &mut mean_cb {
                *v /= sf;
                cb_norm2 += *v * *v;
            }
            let body_kinship = cb_norm2.sqrt().clamp(0.0, 1.0);
            let mut ce_var = 0.0_f64;
            for &idx in members {
                let c = &cells[idx];
                let mut d2 = 0.0_f64;
                for ch in 0..V6_CHEM {
                    let d = f64::from(c.c_eff[ch]) - mean_ce[ch];
                    d2 += d * d;
                }
                ce_var += d2;
            }
            let ce_std = (ce_var / sf).sqrt();
            let corr_armor = pearson_abs(&contacts_v, &armors_v);
            let corr_rad = pearson_abs(&contacts_v, &radii);
            let corr_bite = pearson_abs(&contacts_v, &bites_v);
            let corr_epi = pearson_abs(&contacts_v, &shifts_v);
            let rad_layer = corr_armor.max(corr_rad).max(corr_bite).max(corr_epi);

            kinship_wsum += body_kinship * sf;
            pheno_std_wsum += ce_std * sf;
            layer_corr_wsum += rad_layer * sf;
            anat_wt += sf;

            radii.sort_by(f64::total_cmp);
            let r_mean = radii.iter().sum::<f64>() / sf;
            let r_p05 = radii[(sz * 5 / 100).min(sz - 1)];
            let r_p95 = radii[(sz * 95 / 100).min(sz - 1)];
            let com_x = (sin_x.atan2(cos_x).rem_euclid(tau) / tau) * ww;
            let com_y = if clamp_y {
                y_lin / sf
            } else {
                (sin_y.atan2(cos_y).rem_euclid(tau) / tau) * wh
            };
            let dom_lin = lin_counts
                .into_iter()
                .max_by_key(|&(_, cnt)| cnt)
                .map_or(0, |(l, _)| l);

            body_summaries.push(V6TopBody {
                size: sz,
                com: [com_x, com_y],
                com_speed,
                mean_radius: r_mean,
                radius_ratio: r_p95 / r_p05.max(1e-6),
                radial_layering: rad_layer,
                dominant_lineage: dom_lin,
                mean_generation: gen_sum / sf,
            });
        }
    }

    body_summaries.sort_by_key(|b| std::cmp::Reverse(b.size));
    body_summaries.truncate(8);

    let biomass_weighted_body_size = sum_s2 / n as f64;
    let frac_biomass_ge_100 = bio_ge_100 as f64 / n as f64;
    let frac_biomass_ge_500 = bio_ge_500 as f64 / n as f64;
    let macro_com_speed = if macro_com_wt > 0.0 {
        macro_com_wsum / macro_com_wt
    } else {
        0.0
    };
    let within_body_genetic_kinship = if anat_wt > 0.0 {
        kinship_wsum / anat_wt
    } else {
        0.0
    };
    let within_body_phenotype_std = if anat_wt > 0.0 {
        pheno_std_wsum / anat_wt
    } else {
        0.0
    };
    let radial_layering_corr = if anat_wt > 0.0 {
        layer_corr_wsum / anat_wt
    } else {
        0.0
    };

    // Global cell stats (radii, speeds, trophic guilds, generations, lineages, energy)
    let mut all_radii = Vec::with_capacity(n);
    let mut all_gens = Vec::with_capacity(n);
    let mut speed_sum = 0.0_f64;
    let mut armor_sum = 0.0_f64;
    let mut bite_sum = 0.0_f64;
    let mut org_energy = 0.0_f64;
    let mut lin_hist: BTreeMap<u64, usize> = BTreeMap::new();
    let mut guild_hist = [0_usize; 12]; // 3 size bins x 4 trophic roles (grazer/armored/predator/shielded)
    let r0 = v6.tissue.base_radius;

    for c in cells {
        let r = f64::from(c.radius);
        all_radii.push(r);
        all_gens.push(c.generation);
        speed_sum += f64::from(c.vel[0]).hypot(f64::from(c.vel[1]));
        armor_sum += f64::from(c.armor);
        bite_sum += f64::from(c.bite);
        org_energy += f64::from(c.energy) + f64::from(c.struct_energy);
        *lin_hist.entry(c.lineage).or_insert(0) += 1;

        let sz_bin = if r < 0.85 * r0 {
            0
        } else if r < 1.45 * r0 {
            1
        } else {
            2
        };
        let role_bin = if c.bite > 0.45 {
            2
        } else if c.armor > 0.45 {
            1
        } else if c.contacts >= 4 {
            3
        } else {
            0
        };
        guild_hist[sz_bin * 4 + role_bin] += 1;
    }

    all_radii.sort_by(f64::total_cmp);
    all_gens.sort_unstable();
    let radius_p05 = all_radii[(n * 5 / 100).min(n - 1)];
    let radius_p50 = all_radii[n / 2];
    let radius_p95 = all_radii[(n * 95 / 100).min(n - 1)];
    let radius_polymorphism_ratio = radius_p95 / radius_p05.max(1e-6);

    let mean_cell_speed = speed_sum / n as f64;
    let com_to_cell_speed_ratio = if mean_cell_speed > 1e-4 {
        (macro_com_speed / mean_cell_speed).clamp(0.0, 1.5)
    } else {
        0.0
    };
    let mean_armor = armor_sum / n as f64;
    let mean_bite = bite_sum / n as f64;

    let mean_generation = all_gens.iter().map(|&g| f64::from(g)).sum::<f64>() / n as f64;
    let p90_generation = all_gens[(n * 90 / 100).min(n - 1)];
    let max_generation = *all_gens.last().unwrap_or(&0);
    let distinct_lineages = lin_hist.len();

    let mut lineage_entropy = 0.0_f64;
    for &cnt in lin_hist.values() {
        let p = cnt as f64 / n as f64;
        if p > 0.0 {
            lineage_entropy -= p * p.ln();
        }
    }
    let mut trophic_niche_entropy = 0.0_f64;
    for &cnt in &guild_hist {
        if cnt > 0 {
            let p = cnt as f64 / n as f64;
            trophic_niche_entropy -= p * p.ln();
        }
    }

    let energy_capture_efficiency = org_energy / (org_energy + field_energy).max(1e-6);

    // ── Deterministic 0..100 Scoring per Axis ──
    // True clonal organisms have high genetic kinship (`||mean(c_base)|| >= 0.80`); random
    // non-heritable confetti foam (`fresh-offspring`, kinship ~0.25) is explicitly gated down!
    let kinship_gate = if anat_wt > 0.0 {
        ((within_body_genetic_kinship - 0.35) / 0.45).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Axis 1: Clonal Macro-Organism Scale (log-scale target 500..3000+ cells) + Radius Polymorphism (>= 2.0x)
    let scale_part = ((biomass_weighted_body_size.max(1.0).ln() - 2.0) / 5.5).clamp(0.0, 1.0) * kinship_gate;
    let big_frac_part = (frac_biomass_ge_100 * 0.5 + frac_biomass_ge_500 * 0.5).clamp(0.0, 1.0) * kinship_gate;
    let poly_part = ((radius_polymorphism_ratio - 1.15) / 1.35).clamp(0.0, 1.0);
    let axis1_scale_score = (100.0 * (0.45 * scale_part + 0.30 * big_frac_part + 0.25 * poly_part)).clamp(0.0, 100.0);

    // Axis 2: Figure-Ground Void (ideal 0.35..0.78), Sharpness, Moat Contrast, Non-Circular Contour (> 1.8)
    let void_part = if (0.30..=0.82).contains(&void_fraction) {
        1.0 - ((void_fraction - 0.56).abs() / 0.36).min(1.0) * 0.35
    } else if void_fraction < 0.30 {
        (void_fraction / 0.30).clamp(0.0, 1.0) * 0.65
    } else {
        ((1.0 - void_fraction) / 0.18).clamp(0.0, 1.0) * 0.65
    };
    let sharp_part = (boundary_sharpness / 0.85).clamp(0.0, 1.0);
    let moat_part = (moat_contrast / 0.65).clamp(0.0, 1.0);
    let iso_part = ((mean_isoperimetric_ratio - 1.25) / 2.25).clamp(0.0, 1.0);
    let axis2_moat_contour_score =
        (100.0 * (0.25 * void_part + 0.20 * sharp_part + 0.30 * moat_part + 0.25 * iso_part)).clamp(0.0, 100.0);

    // Axis 3: Viscous Protoplasmic Coherence (alignment >= 0.72) + Active Macro-Locomotion (honest 1.50 speed target)
    let align_part = ((neighbor_velocity_alignment - 0.20) / 0.65).clamp(0.0, 1.0);
    let com_part = (macro_com_speed / 1.50).clamp(0.0, 1.0);
    let ratio_part = (com_to_cell_speed_ratio / 0.75).clamp(0.0, 1.0);
    let fluid_part = (fluid_rms_speed / 2.00).clamp(0.0, 1.0);
    let axis3_locomotion_score =
        (100.0 * (0.35 * align_part + 0.35 * com_part + 0.15 * ratio_part + 0.15 * fluid_part)).clamp(0.0, 100.0);

    // Axis 4: Clonal Layered Anatomy (`kinship_gate` blocks random rainbow confetti from scoring!)
    let layer_part = (radial_layering_corr / 0.35).clamp(0.0, 1.0) * kinship_gate;
    let diff_part = (within_body_phenotype_std / 0.35).clamp(0.0, 1.0) * kinship_gate;
    let niche_part = (trophic_niche_entropy / 1.85).clamp(0.0, 1.0);
    let axis4_anatomy_score =
        (100.0 * (0.45 * layer_part + 0.30 * diff_part + 0.25 * niche_part)).clamp(0.0, 100.0);

    // Axis 5: Evolutionary Depth (generations) + Ecological Capture + Chemical Niche Construction + Diversity
    let gen_part = ((mean_generation.max(1.0).ln()) / 6.0).clamp(0.0, 1.0); // ~400+ gens -> 1.0
    let eff_part = (energy_capture_efficiency / 0.75).clamp(0.0, 1.0);
    let div_part = (lineage_entropy / 2.2).clamp(0.0, 1.0);
    let chem_part = (chem_field_rms / 0.35).clamp(0.0, 1.0);
    let axis5_darwinian_score =
        (100.0 * (0.35 * gen_part + 0.25 * eff_part + 0.20 * div_part + 0.20 * chem_part)).clamp(0.0, 100.0);

    let composite_lifelike_score = 0.25 * axis1_scale_score
        + 0.22 * axis2_moat_contour_score
        + 0.22 * axis3_locomotion_score
        + 0.18 * axis4_anatomy_score
        + 0.13 * axis5_darwinian_score;

    let mut flags = Vec::new();
    if body_count_ge_100 > 0 && within_body_genetic_kinship < 0.65 {
        flags.push("RANDOM_CONFETTI_FOAM".into());
    }
    if biomass_weighted_body_size < 150.0 {
        flags.push("SMALL_BODIES".into());
    }
    if radius_polymorphism_ratio < 1.65 {
        flags.push("LOW_POLYMORPHISM".into());
    }
    if void_fraction < 0.22 {
        flags.push("TOO_CROWDED_DUST".into());
    } else if void_fraction > 0.88 {
        flags.push("TOO_SPARSE".into());
    }
    if moat_contrast < 0.25 {
        flags.push("WEAK_MOATS".into());
    }
    if mean_isoperimetric_ratio < 1.65 && body_count_ge_100 > 0 {
        flags.push("ROUND_BLOBS".into());
    }
    if neighbor_velocity_alignment < 0.55 {
        flags.push("JITTERY_MOTION".into());
    }
    if macro_com_speed < 0.12 && body_count_ge_100 > 0 {
        flags.push("STATIC_FROZEN".into());
    }
    if radial_layering_corr < 0.12 && body_count_ge_100 > 0 {
        flags.push("NO_LAYERING".into());
    }
    if mean_generation < 30.0 {
        flags.push("LOW_GENERATIONS".into());
    }
    if flags.is_empty() {
        flags.push("PASS_LIFELIKE".into());
    }

    V6EmergenceScorecard {
        schema: "frankenlife.v6.scorecard.v1",
        model: cfg.model.clone(),
        seed: cfg.seed,
        tick,
        digest: String::new(),
        population: n,
        body_count_ge_20,
        body_count_ge_100,
        body_count_ge_500,
        body_count_ge_2000,
        max_body_size,
        biomass_weighted_body_size,
        frac_biomass_ge_100,
        frac_biomass_ge_500,
        radius_p05,
        radius_p50,
        radius_p95,
        radius_polymorphism_ratio,
        void_fraction,
        boundary_sharpness,
        moat_contrast,
        mean_isoperimetric_ratio,
        mean_cell_speed,
        neighbor_velocity_alignment,
        macro_com_speed,
        com_to_cell_speed_ratio,
        fluid_rms_speed,
        within_body_genetic_kinship,
        within_body_phenotype_std,
        radial_layering_corr,
        trophic_niche_entropy,
        mean_armor,
        mean_bite,
        mean_generation,
        p90_generation,
        max_generation,
        distinct_lineages,
        lineage_entropy,
        field_energy,
        organism_energy: org_energy,
        energy_capture_efficiency,
        chem_field_rms,
        axis1_scale_score,
        axis2_moat_contour_score,
        axis3_locomotion_score,
        axis4_anatomy_score,
        axis5_darwinian_score,
        composite_lifelike_score,
        flags,
        top_bodies: body_summaries,
    }
}

/// Compute the deterministic 5-Axis Emergence Scorecard on a CPU [`V6World`].
#[must_use]
pub fn score_v6_cpu_world(world: &V6World) -> V6EmergenceScorecard {
    let cells: Vec<ScoreCell> = world
        .organisms()
        .iter()
        .map(|o| ScoreCell {
            lineage: o.lineage.get(),
            generation: o.generation,
            pos: [o.pos[0] as f32, o.pos[1] as f32],
            vel: [o.vel[0] as f32, o.vel[1] as f32],
            radius: o.radius as f32,
            energy: o.energy as f32,
            struct_energy: o.struct_energy as f32,
            contacts: o.last_contacts,
            armor: o.last_armor,
            bite: o.last_bite,
            c_eff: o.expressed_chem,
            c_base: o.genome.base_chem,
        })
        .collect();
    let mut sc = compute_v6_scorecard(
        world.validated(),
        world.v6_config(),
        world.tick().get(),
        &world.field.planes,
        &world.field.barrier,
        &cells,
    );
    sc.digest = world.state_digest().to_hex();
    sc
}

fn score_v6_metal_snapshot(
    validated: &ValidatedConfig,
    v6: &V6Config,
    tick: u64,
    planes: &[f32],
    barrier: &[u8],
    rcells: &[V6MetalRenderCell],
) -> V6EmergenceScorecard {
    let cells: Vec<ScoreCell> = rcells
        .iter()
        .map(|c| ScoreCell {
            lineage: c.lineage,
            generation: c.generation,
            pos: c.pos,
            vel: c.vel,
            radius: c.radius,
            energy: c.energy,
            struct_energy: c.struct_energy,
            contacts: c.contacts,
            armor: c.armor,
            bite: c.bite,
            c_eff: c.expressed_chem,
            c_base: c.base_chem,
        })
        .collect();
    compute_v6_scorecard(validated, v6, tick, planes, barrier, &cells)
}

/// Load a Checkpoint v8 (`FLV6FILE`) and compute its full deterministic 5-Axis Scorecard.
///
/// # Errors
/// Returns [`CoreError`] on read or decode error.
pub fn score_v6_checkpoint(ckpt: &Path) -> Result<V6EmergenceScorecard, CoreError> {
    let bytes = std::fs::read(ckpt).map_err(|e| CoreError::StateConflict {
        operation: "v6 score read",
        detail: format!("{e}"),
    })?;
    let world = V6World::decode_checkpoint_v8(&bytes)?;
    Ok(score_v6_cpu_world(&world))
}

/// Convert `V6World` organisms into plain-data [`V6MetalOrganism`] upload rows.
#[must_use]
pub fn cpu_to_metal_orgs(world: &V6World) -> Vec<V6MetalOrganism> {
    world
        .organisms()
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

/// Convert Metal V6 readback rows back into CPU [`V6Organism`] records for Checkpoint v8 persistence.
#[must_use]
pub fn metal_to_cpu_orgs(orgs: Vec<V6MetalOrganism>) -> Vec<V6Organism> {
    orgs.into_iter()
        .map(|o| V6Organism {
            id: OrganismId::new(o.id),
            lineage: LineageId::new(o.lineage),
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
            genome: V6Genome {
                base_chem: o.base_chem,
                affinity: o.affinity,
                base_radius_gene: o.base_radius_gene,
                epigenetic_kick: o.epigenetic_kick,
                weights_f16: o.weights_f16,
            },
        })
        .collect()
}

fn metal_cells_to_epoch(
    validated: &ValidatedConfig,
    v6: &V6Config,
    tick: u64,
    planes: &[f32],
    barrier: &[u8],
    rcells: &[V6MetalRenderCell],
    color_mode: &str,
) -> V6RenderEpoch {
    let cfg = validated.config();
    let r0 = v6.tissue.base_radius as f32;
    let r_min = (v6.tissue.base_radius * v6.tissue.min_radius_mult) as f32;
    let r_max = (v6.tissue.base_radius * v6.tissue.max_radius_mult) as f32;
    let cells = rcells
        .iter()
        .map(|c| {
            let e_norm = (c.energy / (c.energy + 10.0)).clamp(0.0, 1.0);
            let rgb = v6_organism_rgb(
                &c.expressed_chem,
                &c.base_chem,
                c.radius,
                r0,
                c.contacts,
                c.armor,
                c.bite,
                e_norm,
                color_mode,
            );
            V6RenderCell {
                pos: c.pos,
                vel: c.vel,
                heading: c.heading,
                radius: c.radius,
                energy_norm: e_norm,
                contacts: c.contacts,
                armor: c.armor,
                bite: c.bite,
                rgb,
            }
        })
        .collect();
    V6RenderEpoch::from_raw_planes(
        tick,
        cfg.world.width as f32,
        cfg.world.height as f32,
        cfg.world.grid_width,
        cfg.world.grid_height,
        r0,
        r_min,
        r_max,
        v6.fluid.layout == "benthic",
        planes,
        barrier.to_vec(),
        cells,
    )
}

/// Write a rendered [`V6RenderEpoch`] to a PNG file via FrankenManim's pure-Rust PNG codec.
///
/// # Errors
/// Returns [`CoreError`] on PNG encode or filesystem write failure.
pub fn write_v6_epoch_png(
    epoch: &V6RenderEpoch,
    out: &Path,
    camera: &V6CameraStyle,
) -> Result<(), CoreError> {
    let rgba = render_v6_rgba8(epoch, *camera);
    let png = fmn_codec::png::encode_rgba8(
        camera.width,
        camera.height,
        &rgba,
        CompressionLevel::Fast,
    );
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| CoreError::StateConflict {
            operation: "v6 png mkdir",
            detail: format!("{e}"),
        })?;
    }
    std::fs::write(out, &png).map_err(|e| CoreError::StateConflict {
        operation: "v6 png write",
        detail: format!("{e}"),
    })
}

/// Run `field-ecology-v6` on Apple Silicon Metal (`metal`) or Reference CPU (`cpu`).
///
/// # Errors
/// Returns [`CoreError`] on config, execution, checkpoint, or I/O failure.
#[expect(
    clippy::too_many_lines,
    reason = "unified CPU/Metal runner with periodic checkpoints, epochs, frames & scorecard telemetry"
)]
pub fn run_v6_world<F: FnMut(&V6RunRecord)>(
    input: &Path,
    overrides: &V6InitOverrides,
    opts: &V6RunOptions,
    mut on_record: F,
) -> Result<String, CoreError> {
    let mut cpu = load_v6_world_from_path(input, overrides)?;
    if let Some(dir) = &opts.ckpt_dir {
        std::fs::create_dir_all(dir).map_err(|e| CoreError::StateConflict {
            operation: "v6 ckpt_dir mkdir",
            detail: format!("{e}"),
        })?;
    }
    if let Some(dir) = &opts.epoch_dir {
        std::fs::create_dir_all(dir).map_err(|e| CoreError::StateConflict {
            operation: "v6 epoch_dir mkdir",
            detail: format!("{e}"),
        })?;
    }
    if let Some(dir) = &opts.render_dir {
        std::fs::create_dir_all(dir).map_err(|e| CoreError::StateConflict {
            operation: "v6 render_dir mkdir",
            detail: format!("{e}"),
        })?;
    }

    let every = opts.every.max(1);
    let render_every = opts.render_every;
    let ckpt_every = opts.ckpt_every;
    let start_tick = cpu.tick().get();
    let stop_tick = start_tick.saturating_add(opts.ticks);

    if opts.backend == "metal" {
        let init_orgs = cpu_to_metal_orgs(&cpu);
        let validated = cpu.validated().clone();
        let v6 = cpu.v6_config().clone();
        let barrier = cpu.field.barrier.clone();
        let mut gpu = V6MetalWorld::new(
            validated.clone(),
            cpu.tick().get(),
            cpu.next_org_id_raw(),
            &cpu.field.planes,
            &barrier,
            &init_orgs,
        )?;

        let mut prev_c = gpu.read_counters()?;
        let mut last_rep_t = start_tick;
        let mut last_rep_time = Instant::now();

        // Emit opening epoch at start_tick so recorded films satisfy ticks[0] == from.tick
        if render_every > 0 && (opts.epoch_dir.is_some() || opts.render_dir.is_some()) {
            let planes0 = gpu.snapshot_field()?;
            let rcells0 = gpu.snapshot_render_cells()?;
            let epoch0 = metal_cells_to_epoch(
                &validated,
                &v6,
                start_tick,
                &planes0,
                &barrier,
                &rcells0,
                &opts.color_mode,
            );
            if let Some(dir) = &opts.epoch_dir {
                let p = dir.join(format!("tick_{start_tick:08}.v6epoch"));
                std::fs::write(&p, epoch0.encode_bytes()).map_err(|e| CoreError::StateConflict {
                    operation: "v6 write opening epoch",
                    detail: format!("{e}"),
                })?;
            }
            if let Some(dir) = &opts.render_dir {
                let p = dir.join(format!("frame_{start_tick:08}.png"));
                write_v6_epoch_png(&epoch0, &p, &opts.camera)?;
            }
        }

        while gpu.tick() < stop_tick {
            let cur_t = gpu.tick();
            let mut next_stop = stop_tick;
            let next_rep = cur_t + (every - ((cur_t - start_tick) % every));
            next_stop = next_stop.min(next_rep);
            if render_every > 0 {
                let next_ren = cur_t + (render_every - ((cur_t - start_tick) % render_every));
                next_stop = next_stop.min(next_ren);
            }
            if ckpt_every > 0 {
                let next_ck = cur_t + (ckpt_every - ((cur_t - start_tick) % ckpt_every));
                next_stop = next_stop.min(next_ck);
            }
            let step_len = (next_stop - cur_t).max(1);
            gpu.step_n(step_len)?;

            let t = gpu.tick();
            let dt_done = t - start_tick;
            let do_rep = dt_done.is_multiple_of(every) || t == stop_tick;
            let do_ren = render_every > 0 && dt_done.is_multiple_of(render_every);
            let do_ck = ckpt_every > 0 && dt_done.is_multiple_of(ckpt_every);

            if do_rep || do_ren {
                let planes = gpu.snapshot_field()?;
                let rcells = gpu.snapshot_render_cells()?;

                if do_rep {
                    let cur_c = gpu.read_counters()?;
                    let dt_sec = last_rep_time.elapsed().as_secs_f64().max(1e-6);
                    let tps = (t - last_rep_t) as f64 / dt_sec;
                    let sc = score_v6_metal_snapshot(&validated, &v6, t, &planes, &barrier, &rcells);
                    let rec = V6RunRecord {
                        schema: "frankenlife.v6.run.v1",
                        tick: t,
                        population: gpu.population() as u32,
                        births_window: cur_c.births.saturating_sub(prev_c.births),
                        somatic_births_window: cur_c
                            .somatic_births
                            .saturating_sub(prev_c.somatic_births),
                        deaths_window: cur_c.deaths.saturating_sub(prev_c.deaths),
                        refused_window: cur_c.refused_births.saturating_sub(prev_c.refused_births),
                        ticks_per_second: tps,
                        field_energy: sc.field_energy,
                        organism_energy: sc.organism_energy,
                        biomass_weighted_body_size: sc.biomass_weighted_body_size,
                        max_body_size: sc.max_body_size,
                        radius_polymorphism_ratio: sc.radius_polymorphism_ratio,
                        void_fraction: sc.void_fraction,
                        neighbor_velocity_alignment: sc.neighbor_velocity_alignment,
                        radial_layering_corr: sc.radial_layering_corr,
                        mean_generation: sc.mean_generation,
                        composite_lifelike_score: sc.composite_lifelike_score,
                    };
                    on_record(&rec);
                    prev_c = cur_c;
                    last_rep_t = t;
                    last_rep_time = Instant::now();
                }

                if do_ren && (opts.epoch_dir.is_some() || opts.render_dir.is_some()) {
                    let epoch = metal_cells_to_epoch(
                        &validated,
                        &v6,
                        t,
                        &planes,
                        &barrier,
                        &rcells,
                        &opts.color_mode,
                    );
                    if let Some(dir) = &opts.epoch_dir {
                        let p = dir.join(format!("tick_{t:08}.v6epoch"));
                        std::fs::write(&p, epoch.encode_bytes()).map_err(|e| {
                            CoreError::StateConflict {
                                operation: "v6 write epoch",
                                detail: format!("{e}"),
                            }
                        })?;
                    }
                    if let Some(dir) = &opts.render_dir {
                        let p = dir.join(format!("frame_{t:08}.png"));
                        write_v6_epoch_png(&epoch, &p, &opts.camera)?;
                    }
                }
            }

            if do_ck && let Some(dir) = &opts.ckpt_dir {
                let (planes, next_id, orgs) = gpu.snapshot_full()?;
                cpu.replace_state(Tick::new(t), next_id, planes, metal_to_cpu_orgs(orgs))?;
                let p = dir.join(format!("ckpt_{t:08}.flv6"));
                std::fs::write(&p, cpu.encode_checkpoint_v8()).map_err(|e| {
                    CoreError::StateConflict {
                        operation: "v6 periodic ckpt",
                        detail: format!("{e}"),
                    }
                })?;
            }
        }

        // Sync final state back to CPU for digest & optional final checkpoint
        let (planes, next_id, orgs) = gpu.snapshot_full()?;
        cpu.replace_state(
            Tick::new(gpu.tick()),
            next_id,
            planes,
            metal_to_cpu_orgs(orgs),
        )?;
    } else if opts.backend == "cpu" {
        let mut b_win = 0_u64;
        let mut sb_win = 0_u64;
        let mut d_win = 0_u64;
        let mut r_win = 0_u64;
        let mut last_rep_t = start_tick;
        let mut last_rep_time = Instant::now();

        for _ in 0..opts.ticks {
            let sum = cpu.step()?;
            b_win += sum.births;
            sb_win += sum.somatic_births;
            d_win += sum.deaths;
            r_win += sum.refused_births;

            let t = cpu.tick().get();
            let dt_done = t - start_tick;
            if dt_done.is_multiple_of(every) || t == stop_tick {
                let dt_sec = last_rep_time.elapsed().as_secs_f64().max(1e-6);
                let tps = (t - last_rep_t) as f64 / dt_sec;
                let sc = score_v6_cpu_world(&cpu);
                let rec = V6RunRecord {
                    schema: "frankenlife.v6.run.v1",
                    tick: t,
                    population: cpu.organisms().len() as u32,
                    births_window: b_win,
                    somatic_births_window: sb_win,
                    deaths_window: d_win,
                    refused_window: r_win,
                    ticks_per_second: tps,
                    field_energy: sc.field_energy,
                    organism_energy: sc.organism_energy,
                    biomass_weighted_body_size: sc.biomass_weighted_body_size,
                    max_body_size: sc.max_body_size,
                    radius_polymorphism_ratio: sc.radius_polymorphism_ratio,
                    void_fraction: sc.void_fraction,
                    neighbor_velocity_alignment: sc.neighbor_velocity_alignment,
                    radial_layering_corr: sc.radial_layering_corr,
                    mean_generation: sc.mean_generation,
                    composite_lifelike_score: sc.composite_lifelike_score,
                };
                on_record(&rec);
                b_win = 0;
                sb_win = 0;
                d_win = 0;
                r_win = 0;
                last_rep_t = t;
                last_rep_time = Instant::now();
            }

            if render_every > 0
                && dt_done.is_multiple_of(render_every)
                && (opts.epoch_dir.is_some() || opts.render_dir.is_some())
            {
                let epoch = V6RenderEpoch::from_cpu_world(&cpu, &opts.color_mode);
                if let Some(dir) = &opts.epoch_dir {
                    let p = dir.join(format!("tick_{t:08}.v6epoch"));
                    std::fs::write(&p, epoch.encode_bytes()).map_err(|e| {
                        CoreError::StateConflict {
                            operation: "v6 write epoch",
                            detail: format!("{e}"),
                        }
                    })?;
                }
                if let Some(dir) = &opts.render_dir {
                    let p = dir.join(format!("frame_{t:08}.png"));
                    write_v6_epoch_png(&epoch, &p, &opts.camera)?;
                }
            }

            if ckpt_every > 0
                && dt_done.is_multiple_of(ckpt_every)
                && let Some(dir) = &opts.ckpt_dir
            {
                let p = dir.join(format!("ckpt_{t:08}.flv6"));
                std::fs::write(&p, cpu.encode_checkpoint_v8()).map_err(|e| {
                    CoreError::StateConflict {
                        operation: "v6 periodic ckpt",
                        detail: format!("{e}"),
                    }
                })?;
            }
        }
    } else {
        return Err(CoreError::InvalidConfig(vec![ConfigIssue {
            path: "backend".into(),
            problem: format!("expected `metal` or `cpu`, got `{}`", opts.backend),
        }]));
    }

    if let Some(out_p) = &opts.out_ckpt {
        if let Some(parent) = out_p.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| CoreError::StateConflict {
                operation: "v6 out_ckpt mkdir",
                detail: format!("{e}"),
            })?;
        }
        std::fs::write(out_p, cpu.encode_checkpoint_v8()).map_err(|e| {
            CoreError::StateConflict {
                operation: "v6 out_ckpt write",
                detail: format!("{e}"),
            }
        })?;
    }

    Ok(cpu.state_digest().to_hex())
}

/// Load a `.v6epoch` or Checkpoint v8 (`FLV6FILE`) with an optional `INV-09` color override.
///
/// # Errors
/// Returns [`CoreError`] on read or magic/format failure.
pub fn load_v6_epoch_or_ckpt_with_color(
    input: &Path,
    color_override: Option<&str>,
) -> Result<V6RenderEpoch, CoreError> {
    let bytes = std::fs::read(input).map_err(|e| CoreError::StateConflict {
        operation: "v6 load input",
        detail: format!("{e}"),
    })?;
    if bytes.len() >= 8 && bytes[..8] == V6_EPOCH_MAGIC {
        return V6RenderEpoch::decode_bytes(&bytes);
    }
    if bytes.len() >= 8 && bytes[..8] == V6_FILE_MAGIC {
        let world = V6World::decode_checkpoint_v8(&bytes)?;
        let mode = color_override.unwrap_or(&world.v6_config().visual.color_mode);
        return Ok(V6RenderEpoch::from_cpu_world(&world, mode));
    }
    Err(CoreError::LayoutMismatch {
        buffer: "v6 input",
        detail: "expected FLV6EP08 (.v6epoch) or FLV6FILE (Checkpoint v8)".into(),
    })
}

/// Per-frame metadata written by `--frames-json` during `flife v6 batch-render`.
#[derive(Debug, Clone, Serialize)]
pub struct V6FrameRecord {
    /// Zero-based sequential output frame index (`frame_000000.png`).
    pub frame: usize,
    /// Committed simulation tick of this epoch.
    pub tick: u64,
    /// Number of live organisms in this frame.
    pub live: usize,
    /// Camera center `[cx, cy]` in world units.
    pub center: [f64; 2],
    /// Camera zoom magnification (`1.0` = full world).
    pub zoom: f64,
}

fn write_v6_epoch_png_threads(
    epoch: &V6RenderEpoch,
    out: &Path,
    camera: &V6CameraStyle,
    max_threads: usize,
) -> Result<(), CoreError> {
    let rgba = render_v6_rgba8_with_threads(epoch, *camera, max_threads);
    let png = fmn_codec::png::encode_rgba8(
        camera.width,
        camera.height,
        &rgba,
        CompressionLevel::Fast,
    );
    std::fs::write(out, &png).map_err(|e| CoreError::StateConflict {
        operation: "v6 png write",
        detail: format!("{e}"),
    })
}

/// Batch-render a directory of `.v6epoch` or `.flv6` files to PNGs, optional `--frames-json`,
/// and optional MP4 video using work-stealing parallel frame workers.
///
/// # Errors
/// Returns [`CoreError`] on filesystem, decode, render, or `ffmpeg` encoding failure.
#[allow(clippy::too_many_arguments)]
pub fn batch_render_v6_epochs_with_camera(
    in_dir: &Path,
    out_dir: &Path,
    camera: &V6CameraStyle,
    color_override: Option<&str>,
    camera_path: Option<&CameraPath>,
    video: Option<&Path>,
    fps: u32,
    frames_json: Option<&Path>,
    threads: Option<usize>,
) -> Result<Vec<V6FrameRecord>, CoreError> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(in_dir)
        .map_err(|e| CoreError::StateConflict {
            operation: "v6 batch read_dir",
            detail: format!("{e}"),
        })?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("v6epoch" | "flv6")
            )
        })
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(CoreError::StateConflict {
            operation: "v6 batch render",
            detail: format!("no .v6epoch or .flv6 files found in {}", in_dir.display()),
        });
    }
    std::fs::create_dir_all(out_dir).map_err(|e| CoreError::StateConflict {
        operation: "v6 batch mkdir",
        detail: format!("{e}"),
    })?;

    let avail = std::thread::available_parallelism()
        .map_or(8, std::num::NonZeroUsize::get);
    let total_budget = threads.unwrap_or(avail).clamp(1, avail.max(1));
    // Parallelize across frames (decoding + Voronoi raster + PNG encode concurrently)
    let frame_workers = total_budget.min(files.len()).min(12);
    let inner_threads = (total_budget / frame_workers.max(1)).clamp(1, 8);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let files_ref = &files;

    let mut worker_results: Vec<Result<Vec<V6FrameRecord>, CoreError>> = Vec::with_capacity(frame_workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(frame_workers);
        for _ in 0..frame_workers {
            let next_ref = &next_idx;
            handles.push(scope.spawn(move || -> Result<Vec<V6FrameRecord>, CoreError> {
                let mut local = Vec::new();
                loop {
                    let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= files_ref.len() {
                        break;
                    }
                    let path = &files_ref[idx];
                    let epoch = load_v6_epoch_or_ckpt_with_color(path, color_override)?;
                    let mut cam = *camera;
                    let extent = [f64::from(epoch.world_width), f64::from(epoch.world_height)];
                    let default_center = [0.5 * extent[0], 0.5 * extent[1]];
                    if let Some(cp) = camera_path {
                        let v = cp.at(epoch.tick, extent);
                        cam.center = Some(v.center);
                        cam.zoom = v.zoom;
                    }
                    let out_png = out_dir.join(format!("frame_{idx:06}.png"));
                    write_v6_epoch_png_threads(&epoch, &out_png, &cam, inner_threads)?;
                    local.push(V6FrameRecord {
                        frame: idx,
                        tick: epoch.tick,
                        live: epoch.cells.len(),
                        center: cam.center.unwrap_or(default_center),
                        zoom: cam.zoom,
                    });
                }
                Ok(local)
            }));
        }
        for h in handles {
            match h.join() {
                Ok(r) => worker_results.push(r),
                Err(_) => worker_results.push(Err(CoreError::StateConflict {
                    operation: "v6 batch worker",
                    detail: "render worker panicked".into(),
                })),
            }
        }
    });

    let mut records = Vec::with_capacity(files.len());
    for res in worker_results {
        records.extend(res?);
    }
    records.sort_by_key(|r| r.frame);

    if let Some(fj) = frames_json {
        if let Some(parent) = fj.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| CoreError::StateConflict {
                operation: "v6 frames_json mkdir",
                detail: format!("{e}"),
            })?;
        }
        let encoded = serde_json::to_string_pretty(&records).map_err(|e| CoreError::StateConflict {
            operation: "v6 frames_json serialize",
            detail: format!("{e}"),
        })?;
        std::fs::write(fj, format!("{encoded}\n")).map_err(|e| CoreError::StateConflict {
            operation: "v6 frames_json write",
            detail: format!("{e}"),
        })?;
    }

    if let Some(vid) = video {
        if let Some(parent) = vid.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| CoreError::StateConflict {
                operation: "v6 video mkdir",
                detail: format!("{e}"),
            })?;
        }
        let pattern = out_dir.join("frame_%06d.png");
        let status = ProcessCommand::new("ffmpeg")
            .args([
                "-y",
                "-framerate",
                &fps.to_string(),
                "-i",
                &pattern.to_string_lossy(),
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                &vid.to_string_lossy(),
            ])
            .status()
            .map_err(|e| CoreError::StateConflict {
                operation: "v6 ffmpeg spawn",
                detail: format!("{e}"),
            })?;
        if !status.success() {
            return Err(CoreError::StateConflict {
                operation: "v6 ffmpeg encode",
                detail: format!("ffmpeg exited with status {status}"),
            });
        }
    }

    Ok(records)
}
