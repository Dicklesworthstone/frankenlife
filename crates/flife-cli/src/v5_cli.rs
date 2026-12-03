//! Headless `field-ecology-v5` CLI orchestration: Checkpoint v7 (`FLV5CK07`)
//! creation/resumption, Reference CPU & Apple Silicon Metal GPU execution,
//! modular `--ab KEY=VALUE` ablation/sweep switchboard, pure `INV-09` darkfield
//! frame/batch/video rendering, and rich connected-component morphology telemetry
//! (`#![forbid(unsafe_code)]`).

use std::collections::{BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command as ProcessCommand;
use std::time::Instant;

use flife_backend_metal::v5::{V5MetalBond, V5MetalOrganism, V5MetalWorld};
use flife_core::clock::Tick;
use flife_core::ids::{LineageId, OrganismId};
use flife_core::{ConfigIssue, CoreError, RunConfig, V5Config, ValidatedConfig, validate};
use flife_engine::v5_world::{NO_BOND_SLOT, V5_FILE_MAGIC, V5Bond, V5Organism, V5World};
use flife_genome::v5_mutation::V5Genome;
use flife_manim::v5_darkfield::{V5CameraStyle, V5RenderStyle, render_v5_rgba8};
use flife_render::v5_projection::{
    V5_EPOCH_MAGIC, V5RenderCell, V5RenderEpoch, v5_organism_rgb,
};
use fmn_codec::CompressionLevel;
use serde::Serialize;

use crate::camera::CameraPath;

/// Founding overrides and modular `--ab KEY=VALUE` experiment switches for `v5`.
#[derive(Debug, Clone, Default)]
pub struct V5InitOverrides {
    /// Override model (`field-ecology-v5`, `-chemistry-only`, `-fresh-offspring`, `-fixed-controller`).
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

impl V5InitOverrides {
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

/// NDJSON progress record emitted by `flife v5 run`.
#[derive(Debug, Clone, Serialize)]
pub struct V5RunRecord {
    /// Record schema tag.
    pub schema: &'static str,
    /// Committed tick.
    pub tick: u64,
    /// Live organism count.
    pub population: u32,
    /// Births committed since last report.
    pub births_window: u64,
    /// Somatic birth-bonded mitoses since last report.
    pub somatic_births_window: u64,
    /// Deaths committed since last report.
    pub deaths_window: u64,
    /// Capacity-refused births since last report (`INV-12`).
    pub refused_window: u64,
    /// Measured throughput over window (`ticks / s`).
    pub ticks_per_second: f64,
    /// Conserved field energy.
    pub field_energy: f64,
    /// Conserved organism energy (`E + E_struct`).
    pub organism_energy: f64,
    /// Single-tick `INV-03` ledger residual (`Some` on CPU; `None` on Metal fast path).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ledger_residual: Option<f64>,
    /// Mean vascular ATP flow per tick over window.
    pub vascular_flow: f64,
    /// Mean contact-predation ATP flow per tick over window.
    pub predation_flow: f64,
    /// Mean active neural beacon energy per tick over window.
    pub signaling_flow: f64,
    /// Mean active cytoskeletal bonds per cell (`0..=4`).
    pub mean_bonds: f64,
    /// Fraction of live cells in connected bodies of size `>= 2`.
    pub multicellular_fraction: f64,
    /// Number of connected bodies of size `>= 2`.
    pub multicellular_bodies: usize,
    /// Number of large connected bodies of size `>= 10`.
    pub large_bodies: usize,
    /// Mean body size across bodies of size `>= 2`.
    pub mean_body_size: f64,
    /// 90th-percentile body size across bodies of size `>= 2`.
    pub p90_body_size: usize,
    /// Largest connected body size.
    pub max_body_size: usize,
    /// Fraction of bonded cells with degree 1 or 2 (filaments/rings/whips).
    pub chain_cell_fraction: f64,
    /// Fraction of bonded cells with degree 3 or 4 (branch junctions).
    pub branch_cell_fraction: f64,
    /// Mean individual cell speed (`world_units / s`).
    pub mean_speed: f64,
    /// Mean center-of-mass speed across bodies of size `>= 4` (true cohesive locomotion!).
    pub cohesive_com_speed: f64,
    /// Mean within-body role dispersion across bodies of size `>= 5` (division of labor).
    pub organ_differentiation: f64,
    /// Population mean Pareto roles `[grazer, hunter, armor]`.
    pub mean_roles: [f64; 3],
    /// Mean Euclidean clonal divergence `||c_eff - c_base||_2`.
    pub epigenetic_divergence: f64,
    /// Mean evolutionary generation across live cells.
    pub mean_generation: f64,
    /// Maximum evolutionary generation across live cells.
    pub max_generation: u32,
    /// Distinct surviving founding lineages.
    pub distinct_lineages: u32,
}

/// One top cohesive multicellular body reported by `flife v5 stats`.
#[derive(Debug, Clone, Serialize)]
pub struct V5BodyInfo {
    /// Connected component cell count.
    pub size: usize,
    /// Unwrapped center of mass `[x, y]` wrapped back into `[0, W) x [0, H)`.
    pub center: [f64; 2],
    /// Center-of-mass velocity `[vx, vy]`.
    pub com_velocity: [f64; 2],
    /// Center-of-mass speed `||v_com||`.
    pub com_speed: f64,
    /// Within-body Pareto role dispersion.
    pub organ_differentiation: f64,
    /// Mean roles `[grazer, hunter, armor]` inside this body.
    pub mean_roles: [f64; 3],
    /// Fraction of cells in this body with degree `<= 2`.
    pub chain_fraction: f64,
    /// Mean generation of cells in this body.
    pub mean_generation: f64,
    /// Dominant founding lineage ID.
    pub dominant_lineage: u64,
}

/// Detailed checkpoint telemetry emitted by `flife v5 stats`.
#[derive(Debug, Clone, Serialize)]
pub struct V5StatsReport {
    /// Record schema tag.
    pub schema: &'static str,
    /// Model string.
    pub model: String,
    /// Committed tick.
    pub tick: u64,
    /// Canonical SHA-256 state digest.
    pub digest: String,
    /// World dimensions `[W, H]`.
    pub world_size: [f64; 2],
    /// Live organism count.
    pub population: usize,
    /// Conserved field energy.
    pub field_energy: f64,
    /// Conserved organism energy (`E + E_struct`).
    pub organism_energy: f64,
    /// Mean active bonds per cell.
    pub mean_bonds: f64,
    /// Multicellular fraction (`size >= 2`).
    pub multicellular_fraction: f64,
    /// Connected bodies (`size >= 2`).
    pub multicellular_bodies: usize,
    /// Large bodies (`size >= 10`).
    pub large_bodies: usize,
    /// Mean body size across bodies of size `>= 2`.
    pub mean_body_size: f64,
    /// 90th-percentile body size across bodies of size `>= 2`.
    pub p90_body_size: usize,
    /// Largest connected body size.
    pub max_body_size: usize,
    /// Fraction of bonded cells with degree 1 or 2.
    pub chain_cell_fraction: f64,
    /// Fraction of bonded cells with degree 3 or 4.
    pub branch_cell_fraction: f64,
    /// Mean individual cell speed (`world_units / s`).
    pub mean_speed: f64,
    /// Mean center-of-mass speed across bodies of size `>= 4`.
    pub cohesive_com_speed: f64,
    /// Within-body clonal organ differentiation.
    pub organ_differentiation: f64,
    /// Population mean roles `[grazer, hunter, armor]`.
    pub mean_roles: [f64; 3],
    /// Mean epigenetic divergence `||c_eff - c_base||_2`.
    pub epigenetic_divergence: f64,
    /// Mean evolutionary generation across live cells.
    pub mean_generation: f64,
    /// Maximum evolutionary generation across live cells.
    pub max_generation: u32,
    /// Surviving lineages.
    pub distinct_lineages: u32,
    /// Top 15 cohesive bodies (sorted by `size >= 8` and `com_speed`, or size descending).
    pub top_bodies: Vec<V5BodyInfo>,
}

/// Per-frame metadata record emitted by [`batch_render_v5_epochs_with_camera`].
#[derive(Debug, Clone, Serialize)]
pub struct V5BatchFrameRecord {
    /// Zero-based output frame index.
    pub frame: usize,
    /// Committed simulation tick.
    pub tick: u64,
    /// Live organism count.
    pub live: u32,
    /// Camera center `[x, y]`.
    pub center: [f64; 2],
    /// Camera zoom factor.
    pub zoom: f64,
}

fn io_err(op: &'static str, path: &Path, err: &std::io::Error) -> CoreError {
    CoreError::InvalidConfig(vec![ConfigIssue {
        path: path.display().to_string(),
        problem: format!("{op}: {err}"),
    }])
}

fn parse_bool(val: &str, key: &str) -> Result<bool, CoreError> {
    match val.to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        _ => Err(CoreError::InvalidConfig(vec![ConfigIssue {
            path: format!("--ab {key}"),
            problem: format!("expected bool (true/false/on/off/1/0), got `{val}`"),
        }])),
    }
}

fn parse_f64(val: &str, key: &str) -> Result<f64, CoreError> {
    val.parse::<f64>().map_err(|_| {
        CoreError::InvalidConfig(vec![ConfigIssue {
            path: format!("--ab {key}"),
            problem: format!("expected float, got `{val}`"),
        }])
    })
}

fn parse_u32(val: &str, key: &str) -> Result<u32, CoreError> {
    val.parse::<u32>().map_err(|_| {
        CoreError::InvalidConfig(vec![ConfigIssue {
            path: format!("--ab {key}"),
            problem: format!("expected u32, got `{val}`"),
        }])
    })
}

/// Load a `field-ecology-v5*` TOML preset and apply founding/A/B overrides.
///
/// # Errors
/// Returns [`CoreError`] on read, TOML parse, override parse, or validation failure.
pub fn load_v5_config(
    preset_path: &Path,
    overrides: &V5InitOverrides,
) -> Result<(ValidatedConfig, V5Config), CoreError> {
    let raw = std::fs::read_to_string(preset_path)
        .map_err(|e| io_err("read v5 preset", preset_path, &e))?;
    let mut run_cfg: RunConfig = toml::from_str(&raw).map_err(|e| {
        CoreError::InvalidConfig(vec![ConfigIssue {
            path: preset_path.display().to_string(),
            problem: format!("invalid TOML: {e}"),
        }])
    })?;
    let mut v5 = run_cfg.v5.clone().ok_or_else(|| {
        CoreError::InvalidConfig(vec![ConfigIssue {
            path: preset_path.display().to_string(),
            problem: "missing [v5] configuration section".to_owned(),
        }])
    })?;

    if let Some(ref m) = overrides.model {
        run_cfg.model.clone_from(m);
    }
    if let Some(s) = overrides.seed {
        run_cfg.seed = s;
    }
    if let Some(n) = overrides.initial_count {
        run_cfg.population.initial_count = n;
    }
    if let Some(m) = overrides.maximum_count {
        run_cfg.population.maximum_count = m;
    }
    if let Some(g) = overrides.grid_size {
        run_cfg.world.grid_width = g;
        run_cfg.world.grid_height = g;
        if overrides.world_size.is_none() {
            run_cfg.world.width = f64::from(g);
            run_cfg.world.height = f64::from(g);
        }
    }
    if let Some(w) = overrides.world_size {
        run_cfg.world.width = w;
        run_cfg.world.height = w;
    }
    if let Some(ref lay) = overrides.layout {
        v5.environment.layout.clone_from(lay);
        v5.environment.enabled = lay != "open";
    }

    for entry in &overrides.ab_switches {
        let Some((k_raw, v_raw)) = entry.split_once('=') else {
            return Err(CoreError::InvalidConfig(vec![ConfigIssue {
                path: "--ab".to_owned(),
                problem: format!("expected KEY=VALUE, got `{entry}`"),
            }]));
        };
        let k = k_raw.trim();
        let v = v_raw.trim();
        match k {
            // Core causal ablation toggles
            "bonds" | "bonds.enabled" => v5.bonds.enabled = parse_bool(v, k)?,
            "bonds.max_valence" => v5.bonds.max_valence = parse_u32(v, k)?,
            "bonds.bend_stiffness" => v5.bonds.bend_stiffness = parse_f64(v, k)?,
            "bonds.stretch_stiffness" => v5.bonds.stretch_stiffness = parse_f64(v, k)?,
            "bonds.muscle_stretch_amp" => v5.bonds.muscle_stretch_amp = parse_f64(v, k)?,
            "bonds.muscle_bend_amp" => v5.bonds.muscle_bend_amp = parse_f64(v, k)?,
            "bonds.birth_bond_bias" => v5.bonds.birth_bond_bias = parse_f64(v, k)?,
            "bonds.kin_bond_threshold" => v5.bonds.kin_bond_threshold = parse_f64(v, k)?,
            "bonds.break_length_diameters" => v5.bonds.break_length_diameters = parse_f64(v, k)?,
            "vascular" | "vascular.enabled" => v5.vascular.enabled = parse_bool(v, k)?,
            "vascular.atp_conductance" => v5.vascular.atp_conductance = parse_f64(v, k)?,
            "vascular.bioelectric_coupling" => v5.vascular.bioelectric_coupling = parse_f64(v, k)?,
            "predation" | "ecology.predation_enabled" => {
                v5.ecology.predation_enabled = parse_bool(v, k)?;
            }
            "ecology.bite_rate" | "ecology.bite_rate_per_second" => {
                v5.ecology.bite_rate_per_second = parse_f64(v, k)?;
            }
            "ecology.kin_mismatch_threshold" => {
                v5.ecology.kin_mismatch_threshold = parse_f64(v, k)?;
            }
            "ecology.structural_biomass_energy" => {
                v5.ecology.structural_biomass_energy = parse_f64(v, k)?;
            }
            "ecology.bond_homeostasis_discount" => {
                v5.ecology.bond_homeostasis_discount = parse_f64(v, k)?;
            }
            "ecology.senescence_scale_seconds" => {
                v5.ecology.senescence_scale_seconds = parse_f64(v, k)?;
            }
            "vision" | "vision.enabled" => v5.vision.enabled = parse_bool(v, k)?,
            "far_vision" | "far-vision" | "vision.far_vision_enabled" => {
                v5.vision.far_vision_enabled = parse_bool(v, k)?;
            }
            "vision.metabolic_shed_rate" => v5.vision.metabolic_shed_rate = parse_f64(v, k)?,
            "vision.epi_modulation_strength" => {
                v5.vision.epi_modulation_strength = parse_f64(v, k)?;
            }
            "vision.asymmetric_division_kick" => {
                v5.vision.asymmetric_division_kick = parse_f64(v, k)?;
            }
            "mechanics.cell_radius" => v5.mechanics.cell_radius = parse_f64(v, k)?,
            "mechanics.drag_parallel" => v5.mechanics.drag_parallel = parse_f64(v, k)?,
            "mechanics.anisotropic_drag_ratio" => {
                v5.mechanics.anisotropic_drag_ratio = parse_f64(v, k)?;
            }
            "mechanics.max_acceleration" => v5.mechanics.max_acceleration = parse_f64(v, k)?,
            "mechanics.max_speed" => v5.mechanics.max_speed = parse_f64(v, k)?,
            "gravity" | "mechanics.gravity" => v5.mechanics.gravity = parse_f64(v, k)?,
            "mechanics.active_work_cost" => v5.mechanics.active_work_cost = parse_f64(v, k)?,
            "resources.mode" => v5.resources.mode = v.to_owned(),
            "resources.power_per_area" => v5.resources.power_per_area = parse_f64(v, k)?,
            "resources.pocket_count" => v5.resources.pocket_count = parse_u32(v, k)?,
            "resources.pocket_radius" => v5.resources.pocket_radius = parse_f64(v, k)?,
            "resources.pocket_speed" | "resources.pocket_drift_speed" => {
                v5.resources.pocket_speed = parse_f64(v, k)?;
            }
            "resources.pocket_period_seconds" => {
                v5.resources.pocket_period_seconds = parse_f64(v, k)?;
            }
            "resources.background_fraction" => v5.resources.background_fraction = parse_f64(v, k)?,
            "resources.canopy_shading" => v5.resources.canopy_shading = parse_f64(v, k)?,
            "mutation.somatic_weight_probability" => {
                v5.mutation.somatic_weight_probability = parse_f64(v, k)?;
            }
            "mutation.germline_weight_probability" => {
                v5.mutation.germline_weight_probability = parse_f64(v, k)?;
            }
            "mutation.weight_std" => v5.mutation.weight_std = parse_f64(v, k)?,
            "costs.basal" | "costs.basal_energy_per_second" => {
                run_cfg.costs.basal_energy_per_second = parse_f64(v, k)?;
            }
            "costs.birth_energy" => run_cfg.costs.birth_energy = parse_f64(v, k)?,
            "reproduction.rate" | "reproduction.maximum_attempt_rate_per_second" => {
                run_cfg.reproduction.maximum_attempt_rate_per_second = parse_f64(v, k)?;
            }
            "reproduction.cooldown" | "reproduction.cooldown_seconds" => {
                run_cfg.reproduction.cooldown_seconds = parse_f64(v, k)?;
            }
            "chemistry.uptake_capacity_per_second" => {
                run_cfg.chemistry.uptake_capacity_per_second = parse_f64(v, k)?;
            }
            "world.decay_per_second" | "field.energy_decay_per_second" => {
                run_cfg.world.decay_per_second = parse_f64(v, k)?;
            }
            "world.diffusion" | "field.energy_diffusion" => {
                run_cfg.world.diffusion = parse_f64(v, k)?;
            }
            "environment.layout" => {
                v5.environment.layout = v.to_owned();
                v5.environment.enabled = v != "open";
            }
            "environment.chamber_rooms" => {
                let n = parse_u32(v, k)?;
                v5.environment.chamber_count_x = n;
                v5.environment.chamber_count_y = n;
            }
            "color" | "visual.color_mode" => v5.visual.color_mode = v.to_owned(),
            _ => {
                return Err(CoreError::InvalidConfig(vec![ConfigIssue {
                    path: "--ab".to_owned(),
                    problem: format!("unknown V5 A/B switch `{k}`"),
                }]));
            }
        }
    }

    run_cfg.v5 = Some(v5.clone());
    let validated = validate(run_cfg)?;
    Ok((validated, v5))
}

fn is_v5_checkpoint(path: &Path) -> bool {
    std::fs::read(path)
        .ok()
        .is_some_and(|b| b.len() >= 8 && b[..8] == V5_FILE_MAGIC)
}

/// Load either a `field-ecology-v5*` TOML preset (with overrides) or a sealed Checkpoint v7 (`.flv5`).
///
/// # Errors
/// Returns [`CoreError`] on read, TOML/config validation, or checkpoint decode errors.
pub fn load_v5_world(input: &Path, overrides: &V5InitOverrides) -> Result<V5World, CoreError> {
    if is_v5_checkpoint(input) {
        if !overrides.is_empty() {
            return Err(CoreError::InvalidConfig(vec![ConfigIssue {
                path: input.display().to_string(),
                problem: "cannot apply founding overrides when resuming a sealed Checkpoint v7 (`INV-14`)"
                    .to_owned(),
            }]));
        }
        let raw = std::fs::read(input).map_err(|e| io_err("read v5 checkpoint", input, &e))?;
        V5World::decode_checkpoint_v7(&raw)
    } else {
        let (validated, _) = load_v5_config(input, overrides)?;
        V5World::new(validated)
    }
}

/// Upload a `V5World` onto Apple Silicon Metal (`V5MetalWorld`).
///
/// # Errors
/// Returns [`CoreError`] on Metal initialization failure.
pub fn world_to_metal(world: &V5World) -> Result<V5MetalWorld, CoreError> {
    let metal_orgs: Vec<V5MetalOrganism> = world
        .organisms()
        .iter()
        .map(|o| {
            let mut bonds = [V5MetalBond::EMPTY; 4];
            for (k, b) in o.bonds.iter().enumerate() {
                bonds[k] = V5MetalBond {
                    partner_slot: b.partner_slot,
                    partner_id: b.partner_id,
                    rest_angle: b.rest_angle,
                };
            }
            V5MetalOrganism {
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
                bonds,
                weights_f16: o.genome.weights_f16.clone(),
            }
        })
        .collect();

    V5MetalWorld::new(
        world.validated().clone(),
        world.tick().get(),
        world.next_org_id_raw(),
        world.field().raw_planes(),
        world.field().pockets(),
        &metal_orgs,
    )
}

/// Download a full Metal V5 state snapshot back into a CPU [`V5World`] for Checkpoint v7 persistence.
///
/// # Errors
/// Returns [`CoreError`] on Metal readback or world state restoration failure.
pub fn metal_to_world(
    metal: &V5MetalWorld,
    validated: ValidatedConfig,
) -> Result<V5World, CoreError> {
    let (tick, next_id, field_planes, metal_orgs) = metal.download_full_snapshot()?;
    let orgs: Vec<V5Organism> = metal_orgs
        .into_iter()
        .map(|m| {
            let mut bonds = [V5Bond::EMPTY; 4];
            for (k, b) in m.bonds.iter().enumerate() {
                bonds[k] = V5Bond {
                    partner_slot: b.partner_slot,
                    partner_id: b.partner_id,
                    rest_angle: b.rest_angle,
                };
            }
            V5Organism {
                id: OrganismId::new(m.id.max(1)),
                lineage: LineageId::new(m.lineage.max(1)),
                generation: m.generation,
                age_ticks: m.age_ticks,
                cooldown_until: Tick::new(m.cooldown_until),
                position: m.position,
                velocity: m.velocity,
                heading: m.heading,
                energy: m.energy,
                prev_energy: m.prev_energy,
                structural_energy: m.structural_energy,
                recurrent: m.recurrent,
                expressed_chem: m.expressed_chem,
                muscle_stretch: m.muscle_stretch,
                muscle_bend: m.muscle_bend,
                role: m.role,
                bond_desire: m.bond_desire,
                bond_detach: m.bond_detach,
                bonds,
                genome: V5Genome {
                    base_chem: m.base_chem,
                    epigenetic_kick: m.epigenetic_kick,
                    base_bud_angle: m.base_bud_angle,
                    base_valence: m.base_valence,
                    base_bond_bias: m.base_bond_bias,
                    base_role_bias: m.base_role_bias,
                    weights_f16: m.weights_f16,
                },
            }
        })
        .collect();
    let mut world = V5World::new(validated)?;
    let dst = world.field_mut().raw_planes_mut();
    if dst.len() != field_planes.len() {
        return Err(CoreError::LayoutMismatch {
            buffer: "v5 metal field snapshot",
            detail: format!("expected {} floats, got {}", dst.len(), field_planes.len()),
        });
    }
    dst.copy_from_slice(&field_planes);
    world.field_mut().recount_open_cells();
    world.replace_state(Tick::new(tick), next_id, orgs)?;
    Ok(world)
}

fn metal_render_epoch(
    metal: &V5MetalWorld,
    validated: &ValidatedConfig,
    v5: &V5Config,
    color_mode: &str,
) -> Result<V5RenderEpoch, CoreError> {
    let (field_planes, raw_cells) = metal.download_render_snapshot()?;
    let cfg = validated.config();
    let e_scale = cfg.sensors.internal_energy_scale.max(1e-6) as f32;
    let clamp_y = v5.environment.enabled && v5.environment.layout == "benthic";
    let mut cells = Vec::with_capacity(raw_cells.len());
    for c in raw_cells {
        let energy_norm = (c.energy / (c.energy + e_scale)).clamp(0.0, 1.0);
        let rgb = v5_organism_rgb(
            &c.expressed_chem,
            &c.base_chem,
            &c.role,
            energy_norm,
            color_mode,
        );
        cells.push(V5RenderCell {
            position: c.position,
            velocity: c.velocity,
            heading: c.heading,
            energy_norm,
            role: c.role,
            rgb,
            bond_slots: c.bond_slots,
        });
    }
    V5RenderEpoch::from_raw_planes(
        metal.tick(),
        cfg.world.width as f32,
        cfg.world.height as f32,
        cfg.world.grid_width,
        cfg.world.grid_height,
        v5.mechanics.cell_radius as f32,
        clamp_y,
        &field_planes,
        cells,
    )
}

/// Initialize a sealed Checkpoint v7 (`FLV5CK07`) file from a V5 preset + optional overrides.
///
/// # Errors
/// Returns [`CoreError`] on config or IO error.
pub fn init_v5_checkpoint(
    preset_path: &Path,
    out_ckpt: &Path,
    overrides: &V5InitOverrides,
) -> Result<(u64, usize, String), CoreError> {
    let (validated, _) = load_v5_config(preset_path, overrides)?;
    let world = V5World::new(validated)?;
    let bytes = world.encode_checkpoint_v7();
    if let Some(parent) = out_ckpt.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| io_err("create ckpt dir", parent, &e))?;
    }
    std::fs::write(out_ckpt, bytes).map_err(|e| io_err("write v5 checkpoint", out_ckpt, &e))?;
    Ok((
        world.tick().get(),
        world.organisms().len(),
        world.state_digest().to_string(),
    ))
}

/// Options for [`run_v5_world`].
#[derive(Debug, Clone)]
pub struct V5RunOptions {
    /// `"metal"` (default GPU-resident) or `"cpu"` (reference scalar oracle).
    pub backend: String,
    /// Number of ticks to advance.
    pub ticks: u64,
    /// Emit telemetry every this many ticks.
    pub every: u64,
    /// Optional path to write sealed Checkpoint v7 (`FLV5CK07`) at the end.
    pub out_ckpt: Option<PathBuf>,
    /// Optional directory to write periodic Checkpoint v7 snapshots every `ckpt_every` ticks.
    pub ckpt_dir: Option<PathBuf>,
    /// Interval for periodic checkpoints inside `ckpt_dir` (`0` = disabled).
    pub ckpt_every: u64,
    /// Optional directory to stream compact `.v5epoch` frames.
    pub epoch_dir: Option<PathBuf>,
    /// Optional directory to render PNG frames directly during the run.
    pub render_dir: Option<PathBuf>,
    /// Frame/epoch emission interval (`0` = disabled).
    pub render_every: u64,
    /// Color mapping (`expressed`, `genome`, `role`, `energy`).
    pub color_mode: String,
    /// Camera style when `render_dir` is set.
    pub camera: V5CameraStyle,
}

/// Advance a `field-ecology-v5*` world on Metal GPU or Reference CPU, streaming telemetry and
/// optional `.v5epoch` / PNG / Checkpoint v7 artifacts.
///
/// # Errors
/// Returns [`CoreError`] on backend, config, or IO error.
pub fn run_v5_world(
    input: &Path,
    overrides: &V5InitOverrides,
    opts: &V5RunOptions,
    mut on_record: impl FnMut(&V5RunRecord),
) -> Result<V5RunRecord, CoreError> {
    let mut cpu_world = load_v5_world(input, overrides)?;
    let validated = cpu_world.validated().clone();
    let v5 = cpu_world.v5_config().clone();
    let start_tick = cpu_world.tick().get();
    let target_tick = start_tick.saturating_add(opts.ticks);
    let every = opts.every.max(1);

    if let Some(ref d) = opts.epoch_dir {
        std::fs::create_dir_all(d).map_err(|e| io_err("create epoch_dir", d, &e))?;
    }
    if let Some(ref d) = opts.render_dir {
        std::fs::create_dir_all(d).map_err(|e| io_err("create render_dir", d, &e))?;
    }
    if let Some(ref d) = opts.ckpt_dir {
        std::fs::create_dir_all(d).map_err(|e| io_err("create ckpt_dir", d, &e))?;
    }

    let mut frame_idx = 0_usize;
    let use_metal = match opts.backend.as_str() {
        "metal" | "gpu" => true,
        "cpu" | "reference" => false,
        other => {
            return Err(CoreError::InvalidConfig(vec![ConfigIssue {
                path: "--backend".to_owned(),
                problem: format!("expected metal or cpu, got `{other}`"),
            }]));
        }
    };

    if use_metal {
        let mut metal = world_to_metal(&cpu_world)?;
        let mut last_record: Option<V5RunRecord> = None;
        let mut cur = start_tick;

        // Emit frame 0 if requested
        if opts.render_every > 0 && (opts.epoch_dir.is_some() || opts.render_dir.is_some()) {
            let ep = metal_render_epoch(&metal, &validated, &v5, &opts.color_mode)?;
            emit_v5_frame(&ep, opts, frame_idx)?;
            frame_idx += 1;
        }

        while cur < target_tick {
            // Find next stopping tick (every, render_every, ckpt_every, or target_tick)
            let mut next_stop = target_tick;
            let next_rep = cur + (every - (cur - start_tick) % every);
            next_stop = next_stop.min(next_rep);
            if opts.render_every > 0 && (opts.epoch_dir.is_some() || opts.render_dir.is_some()) {
                let next_ren = cur + (opts.render_every - (cur - start_tick) % opts.render_every);
                next_stop = next_stop.min(next_ren);
            }
            if opts.ckpt_every > 0 && opts.ckpt_dir.is_some() {
                let next_ck = cur + (opts.ckpt_every - (cur - start_tick) % opts.ckpt_every);
                next_stop = next_stop.min(next_ck);
            }

            let batch = next_stop - cur;
            let t0 = Instant::now();
            metal.step_many(batch)?;
            let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
            cur = metal.tick();
            let dt_ticks = batch as f64;

            let is_report = (cur - start_tick) % every == 0 || cur == target_tick;
            if is_report {
                let s = metal.download_summary()?;
                let rec = V5RunRecord {
                    schema: "frankenlife.v5.run.v1",
                    tick: s.tick,
                    population: s.population,
                    births_window: s.births_window,
                    somatic_births_window: s.somatic_births_window,
                    deaths_window: s.deaths_window,
                    refused_window: s.refused_births_window,
                    ticks_per_second: dt_ticks / elapsed,
                    field_energy: s.field_energy,
                    organism_energy: s.organism_energy,
                    ledger_residual: None,
                    vascular_flow: s.vascular_flow_window / dt_ticks,
                    predation_flow: s.predation_flow_window / dt_ticks,
                    signaling_flow: s.signaling_flow_window / dt_ticks,
                    mean_bonds: s.mean_bonds,
                    multicellular_fraction: s.multicellular_fraction,
                    multicellular_bodies: s.multicellular_bodies,
                    large_bodies: s.large_bodies,
                    mean_body_size: s.mean_body_size,
                    p90_body_size: s.p90_body_size,
                    max_body_size: s.max_body_size,
                    chain_cell_fraction: s.chain_cell_fraction,
                    branch_cell_fraction: s.branch_cell_fraction,
                    mean_speed: s.mean_speed,
                    cohesive_com_speed: s.cohesive_com_speed,
                    organ_differentiation: s.organ_differentiation,
                    mean_roles: s.mean_roles,
                    epigenetic_divergence: s.epigenetic_divergence,
                    mean_generation: s.mean_generation,
                    max_generation: s.max_generation,
                    distinct_lineages: s.distinct_lineages,
                };
                on_record(&rec);
                last_record = Some(rec);
                metal.reset_window_counters()?;
            }

            if opts.render_every > 0
                && (opts.epoch_dir.is_some() || opts.render_dir.is_some())
                && (cur - start_tick) % opts.render_every == 0
            {
                let ep = metal_render_epoch(&metal, &validated, &v5, &opts.color_mode)?;
                emit_v5_frame(&ep, opts, frame_idx)?;
                frame_idx += 1;
            }

            if opts.ckpt_every > 0
                && let Some(ref cdir) = opts.ckpt_dir
                && (cur - start_tick) % opts.ckpt_every == 0
            {
                let w = metal_to_world(&metal, validated.clone())?;
                let bytes = w.encode_checkpoint_v7();
                let p = cdir.join(format!("ckpt_t{cur:07}.fl5"));
                std::fs::write(&p, bytes).map_err(|e| io_err("write periodic ckpt", &p, &e))?;
            }
        }

        if let Some(ref out_p) = opts.out_ckpt {
            let w = metal_to_world(&metal, validated.clone())?;
            let bytes = w.encode_checkpoint_v7();
            if let Some(parent) = out_p.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|e| io_err("create out_ckpt dir", parent, &e))?;
            }
            std::fs::write(out_p, bytes).map_err(|e| io_err("write out_ckpt", out_p, &e))?;
        }

        if let Some(rec) = last_record {
            return Ok(rec);
        }
        let s = metal.download_summary()?;
        Ok(V5RunRecord {
            schema: "frankenlife.v5.run.v1",
            tick: s.tick,
            population: s.population,
            births_window: s.births_window,
            somatic_births_window: s.somatic_births_window,
            deaths_window: s.deaths_window,
            refused_window: s.refused_births_window,
            ticks_per_second: 0.0,
            field_energy: s.field_energy,
            organism_energy: s.organism_energy,
            ledger_residual: None,
            vascular_flow: 0.0,
            predation_flow: 0.0,
            signaling_flow: 0.0,
            mean_bonds: s.mean_bonds,
            multicellular_fraction: s.multicellular_fraction,
            multicellular_bodies: s.multicellular_bodies,
            large_bodies: s.large_bodies,
            mean_body_size: s.mean_body_size,
            p90_body_size: s.p90_body_size,
            max_body_size: s.max_body_size,
            chain_cell_fraction: s.chain_cell_fraction,
            branch_cell_fraction: s.branch_cell_fraction,
            mean_speed: s.mean_speed,
            cohesive_com_speed: s.cohesive_com_speed,
            organ_differentiation: s.organ_differentiation,
            mean_roles: s.mean_roles,
            epigenetic_divergence: s.epigenetic_divergence,
            mean_generation: s.mean_generation,
            max_generation: s.max_generation,
            distinct_lineages: s.distinct_lineages,
        })
    } else {
        // Reference scalar CPU oracle path
        if opts.render_every > 0 && (opts.epoch_dir.is_some() || opts.render_dir.is_some()) {
            let ep = V5RenderEpoch::from_world(&cpu_world, &opts.color_mode);
            emit_v5_frame(&ep, opts, frame_idx)?;
            frame_idx += 1;
        }
        let mut last_record: Option<V5RunRecord> = None;
        let mut win_births = 0_u64;
        let mut win_som = 0_u64;
        let mut win_deaths = 0_u64;
        let mut win_ref = 0_u64;
        let mut win_vasc = 0.0_f64;
        let mut win_pred = 0.0_f64;
        let mut win_sig = 0.0_f64;
        let mut win_ticks = 0_u64;
        let mut t0 = Instant::now();

        for step_idx in 1..=opts.ticks {
            let m = cpu_world.step()?;
            win_births += m.births;
            win_som += m.somatic_births;
            win_deaths += m.deaths;
            win_ref += m.refused_births;
            win_vasc += m.vascular_flow;
            win_pred += m.predation_flow;
            win_sig += m.signaling_flow;
            win_ticks += 1;

            if step_idx % every == 0 || step_idx == opts.ticks {
                let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
                let ms = cpu_world.analyze_morphology();
                let inv_wt = 1.0 / (win_ticks.max(1) as f64);
                let rec = V5RunRecord {
                    schema: "frankenlife.v5.run.v1",
                    tick: m.tick,
                    population: m.live as u32,
                    births_window: win_births,
                    somatic_births_window: win_som,
                    deaths_window: win_deaths,
                    refused_window: win_ref,
                    ticks_per_second: (win_ticks as f64) / elapsed,
                    field_energy: m.field_energy,
                    organism_energy: m.organism_energy,
                    ledger_residual: Some(m.normalized_residual),
                    vascular_flow: win_vasc * inv_wt,
                    predation_flow: win_pred * inv_wt,
                    signaling_flow: win_sig * inv_wt,
                    mean_bonds: m.mean_bonds,
                    multicellular_fraction: ms.multicellular_cell_fraction,
                    multicellular_bodies: ms.multicellular_bodies,
                    large_bodies: ms.large_bodies,
                    mean_body_size: ms.mean_body_size,
                    p90_body_size: ms.p90_body_size,
                    max_body_size: ms.max_body_size,
                    chain_cell_fraction: ms.chain_cell_fraction,
                    branch_cell_fraction: ms.branch_cell_fraction,
                    mean_speed: m.mean_speed,
                    cohesive_com_speed: ms.cohesive_com_speed,
                    organ_differentiation: ms.organ_differentiation,
                    mean_roles: m.mean_roles,
                    epigenetic_divergence: m.mean_epigenetic_divergence,
                    mean_generation: m.mean_generation,
                    max_generation: m.max_generation,
                    distinct_lineages: m.distinct_lineages as u32,
                };
                on_record(&rec);
                last_record = Some(rec);
                win_births = 0;
                win_som = 0;
                win_deaths = 0;
                win_ref = 0;
                win_vasc = 0.0;
                win_pred = 0.0;
                win_sig = 0.0;
                win_ticks = 0;
                t0 = Instant::now();
            }

            if opts.render_every > 0
                && (opts.epoch_dir.is_some() || opts.render_dir.is_some())
                && step_idx % opts.render_every == 0
            {
                let ep = V5RenderEpoch::from_world(&cpu_world, &opts.color_mode);
                emit_v5_frame(&ep, opts, frame_idx)?;
                frame_idx += 1;
            }

            if opts.ckpt_every > 0
                && let Some(ref cdir) = opts.ckpt_dir
                && step_idx % opts.ckpt_every == 0
            {
                let bytes = cpu_world.encode_checkpoint_v7();
                let p = cdir.join(format!("ckpt_t{:07}.fl5", cpu_world.tick().get()));
                std::fs::write(&p, bytes).map_err(|e| io_err("write periodic ckpt", &p, &e))?;
            }
        }

        if let Some(ref out_p) = opts.out_ckpt {
            let bytes = cpu_world.encode_checkpoint_v7();
            if let Some(parent) = out_p.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|e| io_err("create out_ckpt dir", parent, &e))?;
            }
            std::fs::write(out_p, bytes).map_err(|e| io_err("write out_ckpt", out_p, &e))?;
        }

        if let Some(rec) = last_record {
            return Ok(rec);
        }
        let ms = cpu_world.analyze_morphology();
        Ok(V5RunRecord {
            schema: "frankenlife.v5.run.v1",
            tick: cpu_world.tick().get(),
            population: cpu_world.organisms().len() as u32,
            births_window: 0,
            somatic_births_window: 0,
            deaths_window: 0,
            refused_window: 0,
            ticks_per_second: 0.0,
            field_energy: cpu_world.field().total_energy(),
            organism_energy: cpu_world.total_organism_energy(),
            ledger_residual: Some(0.0),
            vascular_flow: 0.0,
            predation_flow: 0.0,
            signaling_flow: 0.0,
            mean_bonds: 0.0,
            multicellular_fraction: ms.multicellular_cell_fraction,
            multicellular_bodies: ms.multicellular_bodies,
            large_bodies: ms.large_bodies,
            mean_body_size: ms.mean_body_size,
            p90_body_size: ms.p90_body_size,
            max_body_size: ms.max_body_size,
            chain_cell_fraction: ms.chain_cell_fraction,
            branch_cell_fraction: ms.branch_cell_fraction,
            mean_speed: 0.0,
            cohesive_com_speed: ms.cohesive_com_speed,
            organ_differentiation: ms.organ_differentiation,
            mean_roles: [0.0; 3],
            epigenetic_divergence: 0.0,
            mean_generation: 0.0,
            max_generation: 0,
            distinct_lineages: 0,
        })
    }
}

fn emit_v5_frame(
    epoch: &V5RenderEpoch,
    opts: &V5RunOptions,
    frame_idx: usize,
) -> Result<(), CoreError> {
    if let Some(ref edir) = opts.epoch_dir {
        let p = edir.join(format!("epoch_{frame_idx:06}.v5epoch"));
        std::fs::write(&p, epoch.to_bytes()).map_err(|e| io_err("write v5epoch", &p, &e))?;
    }
    if let Some(ref rdir) = opts.render_dir {
        let p = rdir.join(format!("frame_{frame_idx:06}.png"));
        write_v5_epoch_png(epoch, &opts.camera, &p)?;
    }
    Ok(())
}

/// Load a [`V5RenderEpoch`] from either a `.v5epoch` (`FLV5EP07`) file or a sealed
/// Checkpoint v7 (`FLV5CK07`), with an optional presentation-only color override (`INV-09`).
///
/// # Errors
/// Returns [`CoreError`] on IO or decode failure.
pub fn load_v5_epoch_or_ckpt_with_color(
    path: &Path,
    color_override: Option<&str>,
) -> Result<V5RenderEpoch, CoreError> {
    if let Some(mode) = color_override
        && !matches!(mode, "expressed" | "genome" | "role" | "energy")
    {
        return Err(CoreError::InvalidConfig(vec![ConfigIssue {
            path: "--color".to_owned(),
            problem: format!("expected expressed|genome|role|energy, got `{mode}`"),
        }]));
    }
    let raw = std::fs::read(path).map_err(|e| io_err("read v5 epoch/checkpoint", path, &e))?;
    if raw.len() >= 8 && raw[..8] == V5_EPOCH_MAGIC {
        if color_override.is_some() {
            return Err(CoreError::InvalidConfig(vec![ConfigIssue {
                path: "--color".to_owned(),
                problem: "--color re-projection requires a Checkpoint v7 input (not a pre-colored .v5epoch)".to_owned(),
            }]));
        }
        V5RenderEpoch::from_bytes(&raw)
    } else {
        let world = V5World::decode_checkpoint_v7(&raw)?;
        let mode = color_override.unwrap_or("expressed");
        Ok(V5RenderEpoch::from_world(&world, mode))
    }
}

/// Render a [`V5RenderEpoch`] to a PNG file via FrankenManim's pure `INV-09` darkfield renderer.
///
/// # Errors
/// Returns [`CoreError`] on IO failure.
pub fn write_v5_epoch_png(
    epoch: &V5RenderEpoch,
    camera: &V5CameraStyle,
    out_png: &Path,
) -> Result<(), CoreError> {
    let rgba = render_v5_rgba8(epoch, *camera);
    let png = fmn_codec::png::encode_rgba8(camera.width, camera.height, &rgba, CompressionLevel::Fast);
    if let Some(parent) = out_png.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| io_err("create png dir", parent, &e))?;
    }
    std::fs::write(out_png, png).map_err(|e| io_err("write png", out_png, &e))?;
    Ok(())
}

/// Compute detailed morphology, evolution, and top-body telemetry for a sealed Checkpoint v7.
///
/// # Errors
/// Returns [`CoreError`] on IO or decode failure.
pub fn v5_checkpoint_stats(ckpt_path: &Path) -> Result<V5StatsReport, CoreError> {
    let raw = std::fs::read(ckpt_path).map_err(|e| io_err("read v5 checkpoint", ckpt_path, &e))?;
    let world = V5World::decode_checkpoint_v7(&raw)?;
    let orgs = world.organisms();
    let n = orgs.len();
    let grid = world.field().grid();
    let ww = grid.world_width();
    let wh = grid.world_height();
    let clamp_y = world.v5_config().environment.enabled
        && world.v5_config().environment.layout == "benthic";
    let ms = world.analyze_morphology();

    let mut bond_sum = 0_usize;
    let mut spd_sum = 0.0_f64;
    let mut role_sum = [0.0_f64; 3];
    let mut epi_sum = 0.0_f64;
    let mut gen_sum = 0_u64;
    let mut max_gen = 0_u32;
    let mut lineages = BTreeSet::new();

    for o in orgs {
        bond_sum += o.bonds.iter().filter(|b| b.is_active()).count();
        spd_sum += o.velocity[0].hypot(o.velocity[1]);
        role_sum[0] += f64::from(o.role[0]);
        role_sum[1] += f64::from(o.role[1]);
        role_sum[2] += f64::from(o.role[2]);
        let mut d2 = 0.0_f64;
        for k in 0..4 {
            let df = f64::from(o.expressed_chem[k]) - f64::from(o.genome.base_chem[k]);
            d2 += df * df;
        }
        epi_sum += d2.sqrt();
        gen_sum += u64::from(o.generation);
        if o.generation > max_gen {
            max_gen = o.generation;
        }
        lineages.insert(o.lineage.get());
    }

    // BFS connected components for detailed top_bodies inspection & smart camera targeting
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut bodies: Vec<V5BodyInfo> = Vec::new();

    let wrap_d = |d: f64, span: f64| -> f64 {
        let half = 0.5 * span;
        if d > half {
            d - span
        } else if d < -half {
            d + span
        } else {
            d
        }
    };

    for i in 0..n {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        queue.clear();
        queue.push_back(i);
        let anchor_x = orgs[i].position[0];
        let anchor_y = orgs[i].position[1];
        let mut members = Vec::new();
        while let Some(u) = queue.pop_front() {
            members.push(u);
            for b in &orgs[u].bonds {
                if b.is_active() {
                    let v = b.partner_slot as usize;
                    if v < n && !visited[v] && b.partner_slot != NO_BOND_SLOT {
                        visited[v] = true;
                        queue.push_back(v);
                    }
                }
            }
        }
        let sz = members.len();
        if sz < 4 {
            continue;
        }
        let inv = 1.0 / (sz as f64);
        let mut dx_s = 0.0_f64;
        let mut dy_s = 0.0_f64;
        let mut vx_s = 0.0_f64;
        let mut vy_s = 0.0_f64;
        let mut rs = [0.0_f64; 3];
        let mut chain_c = 0_usize;
        let mut g_s = 0_u64;
        let mut lin_counts = std::collections::BTreeMap::<u64, usize>::new();

        for &u in &members {
            let o = &orgs[u];
            dx_s += wrap_d(o.position[0] - anchor_x, ww);
            dy_s += if clamp_y {
                o.position[1] - anchor_y
            } else {
                wrap_d(o.position[1] - anchor_y, wh)
            };
            vx_s += o.velocity[0];
            vy_s += o.velocity[1];
            rs[0] += f64::from(o.role[0]);
            rs[1] += f64::from(o.role[1]);
            rs[2] += f64::from(o.role[2]);
            let deg = o.bonds.iter().filter(|b| b.is_active()).count();
            if deg <= 2 {
                chain_c += 1;
            }
            g_s += u64::from(o.generation);
            *lin_counts.entry(o.lineage.get()).or_insert(0) += 1;
        }

        let cx = (anchor_x + dx_s * inv).rem_euclid(ww);
        let cy = if clamp_y {
            (anchor_y + dy_s * inv).clamp(0.0, wh)
        } else {
            (anchor_y + dy_s * inv).rem_euclid(wh)
        };
        let cvx = vx_s * inv;
        let cvy = vy_s * inv;
        let mr = [rs[0] * inv, rs[1] * inv, rs[2] * inv];
        let mut var = 0.0_f64;
        for &u in &members {
            for k in 0..3 {
                let df = f64::from(orgs[u].role[k]) - mr[k];
                var += df * df;
            }
        }
        let dominant_lineage = lin_counts
            .into_iter()
            .max_by_key(|&(_, c)| c)
            .map_or(0, |(l, _)| l);

        bodies.push(V5BodyInfo {
            size: sz,
            center: [cx, cy],
            com_velocity: [cvx, cvy],
            com_speed: cvx.hypot(cvy),
            organ_differentiation: (var * inv).sqrt(),
            mean_roles: mr,
            chain_fraction: (chain_c as f64) * inv,
            mean_generation: (g_s as f64) * inv,
            dominant_lineage,
        });
    }

    bodies.sort_by_key(|a| std::cmp::Reverse(a.size));
    bodies.truncate(15);

    let inv_n = if n > 0 { 1.0 / (n as f64) } else { 0.0 };
    Ok(V5StatsReport {
        schema: "frankenlife.v5.stats.v1",
        model: world.validated().config().model.clone(),
        tick: world.tick().get(),
        digest: world.state_digest().to_string(),
        world_size: [ww, wh],
        population: n,
        field_energy: world.field().total_energy(),
        organism_energy: world.total_organism_energy(),
        mean_bonds: (bond_sum as f64) * inv_n,
        multicellular_fraction: ms.multicellular_cell_fraction,
        multicellular_bodies: ms.multicellular_bodies,
        large_bodies: ms.large_bodies,
        mean_body_size: ms.mean_body_size,
        p90_body_size: ms.p90_body_size,
        max_body_size: ms.max_body_size,
        chain_cell_fraction: ms.chain_cell_fraction,
        branch_cell_fraction: ms.branch_cell_fraction,
        mean_speed: spd_sum * inv_n,
        cohesive_com_speed: ms.cohesive_com_speed,
        organ_differentiation: ms.organ_differentiation,
        mean_roles: [role_sum[0] * inv_n, role_sum[1] * inv_n, role_sum[2] * inv_n],
        epigenetic_divergence: epi_sum * inv_n,
        mean_generation: (gen_sum as f64) * inv_n,
        max_generation: max_gen,
        distinct_lineages: lineages.len() as u32,
        top_bodies: bodies,
    })
}

/// Multi-threaded batch renderer for directories of `.v5epoch` or `.fl5` files with optional
/// smooth [`CameraPath`] and H.264 MP4 assembly via `ffmpeg`.
///
/// # Errors
/// Returns [`CoreError`] on IO, render, or `ffmpeg` encoding error.
#[allow(clippy::too_many_arguments)]
pub fn batch_render_v5_epochs_with_camera(
    in_dir: &Path,
    out_dir: &Path,
    base_camera: &V5CameraStyle,
    camera_path: Option<&CameraPath>,
    color_override: Option<&str>,
    video: Option<&Path>,
    fps: u32,
    threads: usize,
    frames_json: Option<&Path>,
) -> Result<Vec<V5BatchFrameRecord>, CoreError> {
    std::fs::create_dir_all(out_dir).map_err(|e| io_err("create out_dir", out_dir, &e))?;
    let mut files: Vec<PathBuf> = std::fs::read_dir(in_dir)
        .map_err(|e| io_err("read in_dir", in_dir, &e))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| matches!(ext, "v5epoch" | "fl5" | "ckpt"))
        })
        .collect();
    files.sort_by(|a, b| {
        let parse_tick = |p: &Path| -> Option<u64> {
            let stem = p.file_stem()?.to_str()?;
            let digits = stem.rsplit('_').next()?;
            digits.parse::<u64>().ok()
        };
        match (parse_tick(a), parse_tick(b)) {
            (Some(ta), Some(tb)) => ta.cmp(&tb).then_with(|| a.cmp(b)),
            _ => a.cmp(b),
        }
    });
    if files.is_empty() {
        return Err(CoreError::InvalidConfig(vec![ConfigIssue {
            path: in_dir.display().to_string(),
            problem: "no .v5epoch or .fl5 files found".to_owned(),
        }]));
    }

    let n_files = files.len();
    let workers = if threads == 0 {
        std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .min(16)
            .min(n_files)
    } else {
        threads.min(n_files).max(1)
    };

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let results: std::sync::Mutex<Vec<Option<V5BatchFrameRecord>>> =
        std::sync::Mutex::new(vec![None; n_files]);
    let first_err: std::sync::Mutex<Option<CoreError>> = std::sync::Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                if first_err.lock().ok().is_some_and(|g| g.is_some()) {
                    break;
                }
                let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= n_files {
                    break;
                }
                let path = &files[idx];
                let step_res: Result<V5BatchFrameRecord, CoreError> = (|| {
                    let epoch = load_v5_epoch_or_ckpt_with_color(path, color_override)?;
                    let mut cam = *base_camera;
                    let (center, zoom) = if let Some(cpath) = camera_path {
                        let view = cpath.at(
                            epoch.tick,
                            [f64::from(epoch.world_width), f64::from(epoch.world_height)],
                        );
                        cam.center = Some(view.center);
                        cam.zoom = view.zoom;
                        (view.center, view.zoom)
                    } else {
                        let c = cam.center.unwrap_or_else(|| {
                            [
                                f64::from(epoch.world_width) * 0.5,
                                f64::from(epoch.world_height) * 0.5,
                            ]
                        });
                        (c, cam.zoom)
                    };
                    let out_png = out_dir.join(format!("frame_{idx:06}.png"));
                    write_v5_epoch_png(&epoch, &cam, &out_png)?;
                    Ok(V5BatchFrameRecord {
                        frame: idx,
                        tick: epoch.tick,
                        live: epoch.cells.len() as u32,
                        center,
                        zoom,
                    })
                })();
                match step_res {
                    Ok(rec) => {
                        if let Ok(mut guard) = results.lock() {
                            guard[idx] = Some(rec);
                        }
                    }
                    Err(e) => {
                        if let Ok(mut guard) = first_err.lock()
                            && guard.is_none()
                        {
                            *guard = Some(e);
                        }
                        break;
                    }
                }
            });
        }
    });

    if let Ok(mut guard) = first_err.lock()
        && let Some(err) = guard.take()
    {
        return Err(err);
    }

    let records: Vec<V5BatchFrameRecord> = results
        .into_inner()
        .map_err(|_| CoreError::StateConflict {
            operation: "v5 batch render",
            detail: "results mutex poisoned".to_owned(),
        })?
        .into_iter()
        .flatten()
        .collect();

    if let Some(meta_path) = frames_json {
        let json = serde_json::to_string_pretty(&records).map_err(|e| CoreError::StateConflict {
            operation: "serialize v5 frames_json",
            detail: e.to_string(),
        })?;
        std::fs::write(meta_path, json).map_err(|e| io_err("write frames_json", meta_path, &e))?;
    }

    if let Some(vid_path) = video {
        if let Some(parent) = vid_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| io_err("create video dir", parent, &e))?;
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
            ])
            .arg(vid_path)
            .status()
            .map_err(|e| io_err("spawn ffmpeg", vid_path, &e))?;
        if !status.success() {
            return Err(CoreError::StateConflict {
                operation: "ffmpeg v5 video encode",
                detail: format!("ffmpeg exited with status {status}"),
            });
        }
    }

    Ok(records)
}

/// Parse a CLI style name into [`V5RenderStyle`].
///
/// # Errors
/// Returns [`CoreError::InvalidConfig`] on unknown style name.
pub fn parse_v5_style(style: &str) -> Result<V5RenderStyle, CoreError> {
    V5RenderStyle::from_name(style).ok_or_else(|| {
        CoreError::InvalidConfig(vec![ConfigIssue {
            path: "--style".to_owned(),
            problem: format!(
                "expected darkfield|spheres|points|raw-energy|raw-chem, got `{style}`"
            ),
        }])
    })
}
