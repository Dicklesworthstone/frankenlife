//! Headless `field-ecology-v4` multicellular biophysics CLI orchestration,
//! modular `--ab KEY=VALUE` switchboard, Checkpoint v6 (`FLV4CK06`)
//! initialization/parity verification, multi-scale cellular frame/video export,
//! and native CUDA V4 supervision (`#![forbid(unsafe_code)]`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command as ProcessCommand;
use std::time::Instant;

use flife_backend_metal::v4::{MetalV4Engine, V4MetalOrganism, V4MetalRenderSnapshot};
use flife_core::clock::Tick;
use flife_core::ids::{LineageId, OrganismId};
use flife_core::{CoreError, RunConfig, V4Config, ValidatedConfig, validate};
use flife_engine::v4_world::{V4_CHECKPOINT_MAGIC, V4Organism, V4World};
use flife_genome::v4_mutation::V4Genome;
use flife_manim::cellular::{V3CameraStyle, V3RenderStyle, render_v4_rgba8};
use flife_render::v3_projection::{V3RenderCell, V3RenderEpoch};
use flife_render::v4_projection::{V4_EPOCH_MAGIC, V4RenderEpoch, v4_organism_rgb};
use fmn_codec::CompressionLevel;
use serde::Serialize;

/// Founding overrides & modular A/B switches for `field-ecology-v4*` runs.
#[derive(Debug, Clone, Default)]
pub struct V4InitOverrides {
    /// Override model (`field-ecology-v4`, `-chemistry-only`, `-fresh-offspring`, `-fixed-controller`).
    pub model: Option<String>,
    /// Override world seed.
    pub seed: Option<u64>,
    /// Override initial organism count.
    pub initial_count: Option<u32>,
    /// Override maximum organism count.
    pub maximum_count: Option<u32>,
    /// Override square grid resolution (`G_x = G_y`).
    pub grid_size: Option<u32>,
    /// Override square continuous world side (`W = H`); defaults to `grid_size` when omitted with `--grid`.
    pub world_size: Option<f64>,
    /// Override static barrier layout (`open`, `border`, `grid`, `maze`).
    pub layout: Option<String>,
    /// Repeatable modular A/B experiment switches (`KEY=VALUE`).
    pub ab_switches: Vec<String>,
}

impl V4InitOverrides {
    /// Whether no founding overrides were supplied (required when resuming a Checkpoint v6, `INV-14`).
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

/// NDJSON summary record emitted by `flife v4 run`.
#[derive(Debug, Clone, Serialize)]
pub struct V4RunRecord {
    /// Record schema tag.
    pub schema: &'static str,
    /// Committed simulation tick.
    pub tick: u64,
    /// Live cell count.
    pub population: u32,
    /// Births committed since last report.
    pub births_window: u64,
    /// Deaths committed since last report.
    pub deaths_window: u64,
    /// Capacity-refused births since last report (`INV-12`).
    pub refused_window: u64,
    /// Measured throughput over window (ticks / second).
    pub ticks_per_second: f64,
    /// Conserved field energy.
    pub field_energy: f64,
    /// Conserved organism energy.
    pub organism_energy: f64,
    /// Single-tick `INV-03` ledger residual (`Some` on Reference CPU; `None` on GPU fast-path).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ledger_residual: Option<f64>,
    /// Mean gap-junction ATP flow per tick over window.
    pub gap_energy_flow: f64,
    /// Mean contact-predation ATP flow per tick over window.
    pub predation_energy_flow: f64,
    /// Mean paid scent signaling dissipation per tick over window.
    pub signaling_flow: f64,
    /// Mean weighted neighbor contact count per cell.
    pub mean_contacts: f64,
    /// Fraction of cells in adhesive contact (`contact_count >= 0.5`).
    pub cluster_fraction: f64,
    /// Mean expressed cadherin adhesion `[0, 1]`.
    pub mean_adhesion: f64,
    /// Mean expressed membrane armor `[0, 1]`.
    pub mean_armor: f64,
    /// Mean expressed contact predation bite `[0, 1]`.
    pub mean_bite: f64,
    /// Mean cell speed (`world_units / s`).
    pub mean_speed: f64,
    /// Mean Euclidean clonal divergence `||c_eff - c_base||_2`.
    pub epigenetic_divergence: f64,
    /// Distinct surviving founding lineages.
    pub distinct_lineages: u32,
}

/// Cross-backend Gate G4 parity report comparing two Checkpoint v6 (`FLV4CK06`) files.
#[derive(Debug, Clone, Serialize)]
pub struct V4ParityReport {
    /// Record schema tag.
    pub schema: &'static str,
    /// Tick of state A.
    pub tick_a: u64,
    /// Tick of state B.
    pub tick_b: u64,
    /// Population A.
    pub pop_a: usize,
    /// Population B.
    pub pop_b: usize,
    /// Conserved field energy A.
    pub field_energy_a: f64,
    /// Conserved field energy B.
    pub field_energy_b: f64,
    /// Relative field energy difference.
    pub field_energy_rel_diff: f64,
    /// Organism energy A.
    pub org_energy_a: f64,
    /// Organism energy B.
    pub org_energy_b: f64,
    /// Relative total conserved energy difference.
    pub total_energy_rel_diff: f64,
    /// Maximum absolute cell-wise conserved energy difference.
    pub max_cell_energy_diff: f64,
    /// Maximum absolute cell-wise morphogen difference.
    pub max_morphogen_diff: f64,
    /// Number of live organisms sharing stable `OrganismId` in both checkpoints.
    pub matched_organisms: usize,
    /// Max absolute expressed-chemistry difference across matching `OrganismId`s.
    pub max_expressed_chem_diff: f64,
    /// Mean position difference (world units) across matching `OrganismId`s.
    pub mean_position_diff: f64,
    /// Canonical SHA-256 digest of A.
    pub digest_a: String,
    /// Canonical SHA-256 digest of B.
    pub digest_b: String,
    /// Whether both states match bit-for-bit.
    pub bit_exact: bool,
}

/// Per-frame record written by [`batch_render_v4_epochs_with_camera`].
#[derive(Debug, Clone, Serialize)]
pub struct V4BatchFrameRecord {
    /// Zero-based sequential output frame index.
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

fn io_err(action: &str, path: &Path, err: &std::io::Error) -> CoreError {
    CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
        path: path.display().to_string(),
        problem: format!("failed to {action}: {err}"),
    }])
}

/// Load a `field-ecology-v4*` preset TOML and apply optional founding overrides & `--ab` switches.
///
/// # Errors
/// [`CoreError`] if file cannot be read or fails validation.
pub fn load_v4_config(
    path: &Path,
    overrides: &V4InitOverrides,
) -> Result<ValidatedConfig, CoreError> {
    let text = std::fs::read_to_string(path).map_err(|e| io_err("read preset", path, &e))?;
    let mut cfg = RunConfig::from_toml(&text)?;
    if let Some(model) = &overrides.model {
        cfg.model = model.clone();
    }
    if let Some(seed) = overrides.seed {
        cfg.seed = seed;
    }
    if let Some(n) = overrides.initial_count {
        cfg.population.initial_count = n;
        if cfg.population.maximum_count < n {
            cfg.population.maximum_count = n;
        }
    }
    if let Some(m) = overrides.maximum_count {
        cfg.population.maximum_count = m;
    }
    if let Some(g) = overrides.grid_size {
        cfg.world.grid_width = g;
        cfg.world.grid_height = g;
        if overrides.world_size.is_none() {
            cfg.world.width = f64::from(g);
            cfg.world.height = f64::from(g);
        }
    }
    if let Some(w) = overrides.world_size {
        cfg.world.width = w;
        cfg.world.height = w;
    }
    if overrides.grid_size.is_some() || overrides.world_size.is_some() {
        let cell_w = cfg.world.width / f64::from(cfg.world.grid_width.max(1));
        cfg.sensors.minimum_scale_world_units = cell_w;
    }
    if let Some(layout) = &overrides.layout {
        let v4 = cfg.v4.get_or_insert_with(V4Config::default);
        v4.environment.layout = layout.clone();
    }
    for spec in &overrides.ab_switches {
        apply_v4_ab_switch(&mut cfg, spec)?;
    }
    validate(cfg)
}

fn apply_v4_ab_switch(cfg: &mut RunConfig, spec: &str) -> Result<(), CoreError> {
    let Some((k, v)) = spec.split_once('=') else {
        return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
            path: "--ab".to_owned(),
            problem: format!("expected KEY=VALUE, got `{spec}`"),
        }]));
    };
    let key = k.trim();
    let val = v.trim();
    let bad = |msg: &str| {
        CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
            path: format!("--ab {key}"),
            problem: format!("{msg}; got `{val}`"),
        }])
    };
    let parse_f64 = |msg: &str| val.parse::<f64>().map_err(|_| bad(msg));
    let parse_bool = || match val {
        "on" | "true" | "1" => Ok(true),
        "off" | "false" | "0" => Ok(false),
        _ => Err(bad("expected `on` or `off`")),
    };

    match key {
        "model" => {
            cfg.model = val.to_owned();
            return Ok(());
        }
        "hidden" | "brain" => {
            let h: u32 = val
                .parse()
                .map_err(|_| bad("expected 4-aligned hidden width in 8..=32 (e.g. `16`)"))?;
            cfg.controller.hidden_widths = vec![h];
            return Ok(());
        }
        "diffusion" => {
            cfg.world.diffusion = parse_f64("expected nonnegative float")?;
            return Ok(());
        }
        "decay" => {
            cfg.world.decay_per_second = parse_f64("expected nonnegative float")?;
            return Ok(());
        }
        "basal" => {
            cfg.costs.basal_energy_per_second = parse_f64("expected nonnegative float")?;
            return Ok(());
        }
        _ => {}
    }

    let v4 = cfg.v4.get_or_insert_with(V4Config::default);
    match key {
        "adhesion" => v4.adhesion.enabled = parse_bool()?,
        "adhesion-stiffness" => v4.adhesion.stiffness = parse_f64("expected float >= 0")?,
        "adhesion-range" => v4.adhesion.range_diameters = parse_f64("expected float > 1.0")?,
        "cad-thresh" => v4.adhesion.cadherin_threshold = parse_f64("expected float in [-1, 1)")?,
        "pcp" => v4.adhesion.pcp_enabled = parse_bool()?,
        "pcp-torque" => v4.adhesion.pcp_torque_rate = parse_f64("expected float >= 0")?,
        "gap" => v4.gap_junctions.enabled = parse_bool()?,
        "gap-cond" => v4.gap_junctions.conductance_per_second = parse_f64("expected float >= 0")?,
        "predation" => v4.trophics.predation_enabled = parse_bool()?,
        "bite-rate" => v4.trophics.bite_rate_per_second = parse_f64("expected float >= 0")?,
        "epi" | "epigenetics" => v4.epigenetics.enabled = parse_bool()?,
        "epi-mod" => v4.epigenetics.modulation_strength = parse_f64("expected float >= 0")?,
        "hippo" => v4.epigenetics.hippo_crowding_limit = parse_f64("expected float >= 1.0")?,
        "oriented-bud" => v4.epigenetics.oriented_budding = parse_bool()?,
        "drag" => v4.mechanics.drag_per_second = parse_f64("expected float >= 0")?,
        "visc" => v4.mechanics.viscous_coupling = parse_f64("expected float >= 0")?,
        "contractile" => v4.mechanics.contractile_gain = parse_f64("expected float >= 0")?,
        "shear" => v4.mechanics.shear_crawl_gain = parse_f64("expected float >= 0")?,
        "max-speed" => v4.mechanics.max_speed = parse_f64("expected positive float")?,
        "max-accel" => v4.mechanics.max_acceleration = parse_f64("expected positive float")?,
        "morphogens" => v4.morphogens.enabled = parse_bool()?,
        "ambient" => v4.ambient.enabled = parse_bool()?,
        "power" => v4.ambient.power_per_area = parse_f64("expected float >= 0")?,
        "shade" => v4.ambient.canopy_shading = parse_f64("expected float >= 0")?,
        "blooms" => {
            let n: u32 = val.parse().map_err(|_| bad("expected integer in 0..=64"))?;
            if n > 64 {
                return Err(bad("expected integer in 0..=64"));
            }
            v4.ambient.bloom_count = n;
        }
        "bloom-radius" => v4.ambient.bloom_radius = parse_f64("expected float > 0")?,
        "bloom-speed" => v4.ambient.bloom_speed = parse_f64("expected float >= 0")?,
        "bloom-bg" => {
            v4.ambient.bloom_background_fraction = parse_f64("expected float in [0, 1]")?;
        }
        "layout" => match val {
            "open" | "border" | "grid" | "maze" => v4.environment.layout = val.to_owned(),
            _ => return Err(bad("expected `open`, `border`, `grid`, or `maze`")),
        },
        "mut-w" => v4.mutation.weight_probability = parse_f64("expected float in [0, 1]")?,
        "mut-std" => v4.mutation.weight_std = parse_f64("expected float >= 0")?,
        "trait-std" => v4.mutation.trait_std = parse_f64("expected float >= 0")?,
        "color" => match val {
            "expressed" | "genome" | "lineage" | "trophic" => {
                v4.visual.color_mode = val.to_owned();
            }
            _ => return Err(bad("expected `expressed`, `genome`, `lineage`, or `trophic`")),
        },
        _ => {
            return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                path: "--ab".to_owned(),
                problem: format!(
                    "unknown V4 A/B switch `{key}`; supported keys: model, hidden, adhesion, \
                     adhesion-stiffness, adhesion-range, cad-thresh, pcp, pcp-torque, gap, \
                     gap-cond, predation, bite-rate, epi, epi-mod, hippo, oriented-bud, drag, \
                     visc, contractile, shear, max-speed, max-accel, morphogens, ambient, power, \
                     shade, blooms, bloom-radius, bloom-speed, bloom-bg, layout, mut-w, mut-std, \
                     trait-std, color, diffusion, decay, basal"
                ),
            }]));
        }
    }
    Ok(())
}

/// Initialize a deterministic `field-ecology-v4` world and write Checkpoint v6 (`FLV4CK06`).
///
/// # Errors
/// [`CoreError`] on invalid preset/overrides or IO failure.
pub fn init_v4_checkpoint(
    preset_path: &Path,
    out_ckpt: &Path,
    overrides: &V4InitOverrides,
) -> Result<(String, usize, u32), CoreError> {
    let cfg = load_v4_config(preset_path, overrides)?;
    let world = V4World::new(cfg)?;
    let bytes = world.encode_checkpoint_v6();
    if let Some(parent) = out_ckpt.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| io_err("create checkpoint dir", parent, &e))?;
    }
    std::fs::write(out_ckpt, &bytes).map_err(|e| io_err("write checkpoint v6", out_ckpt, &e))?;
    Ok((
        world.state_digest().to_string(),
        bytes.len(),
        world.organisms().len() as u32,
    ))
}

fn load_v4_world_or_ckpt(path: &Path, overrides: &V4InitOverrides) -> Result<V4World, CoreError> {
    let raw = std::fs::read(path).map_err(|e| io_err("read input", path, &e))?;
    if raw.len() >= 8 && raw[..8] == V4_CHECKPOINT_MAGIC {
        if !overrides.is_empty() {
            return Err(CoreError::IncompatibleCheckpoint {
                reason: "founding overrides (--ab/--seed/--pop/--max-pop/--grid/--world/--layout/--model) \
                         are refused when resuming a sealed Checkpoint v6 (INV-14)"
                    .to_owned(),
            });
        }
        V4World::decode_checkpoint_v6(&raw)
    } else {
        let cfg = load_v4_config(path, overrides)?;
        V4World::new(cfg)
    }
}

/// Run `field-ecology-v4` on the Reference CPU engine for `ticks` ticks.
///
/// # Errors
/// [`CoreError`] on simulation, invariant, or IO failure.
#[expect(
    clippy::too_many_arguments,
    reason = "CLI driver exposes explicit output, epoch, and render controls cleanly"
)]
pub fn run_v4_cpu(
    preset_or_ckpt: &Path,
    overrides: &V4InitOverrides,
    ticks: u64,
    report_every: u64,
    out_ckpt: Option<&Path>,
    epoch_dir: Option<&Path>,
    render_dir: Option<&Path>,
    render_every: u64,
    camera: &V3CameraStyle,
    mut emit: impl FnMut(&V4RunRecord),
) -> Result<String, CoreError> {
    let mut world = load_v4_world_or_ckpt(preset_or_ckpt, overrides)?;

    if let Some(dir) = epoch_dir {
        std::fs::create_dir_all(dir).map_err(|e| io_err("create epoch dir", dir, &e))?;
        let ep = V4RenderEpoch::from_world(&world);
        std::fs::write(
            dir.join(format!("epoch_{:07}.v4epoch", world.tick().get())),
            ep.encode_bytes(),
        )
        .map_err(|e| io_err("write v4epoch", dir, &e))?;
    }
    if let Some(dir) = render_dir {
        std::fs::create_dir_all(dir).map_err(|e| io_err("create render dir", dir, &e))?;
        write_v4_epoch_png(
            &V4RenderEpoch::from_world(&world),
            camera,
            &dir.join(format!("frame_{:06}.png", world.tick().get())),
        )?;
    }

    let every = report_every.max(1);
    let r_every = render_every.max(1);
    let mut win_births = 0_u64;
    let mut win_deaths = 0_u64;
    let mut win_refused = 0_u64;
    let mut win_gap = 0.0_f64;
    let mut win_pred = 0.0_f64;
    let mut win_sig = 0.0_f64;
    let mut win_start = Instant::now();
    let mut win_ticks = 0_u64;

    for step_idx in 1..=ticks {
        let rep = world.step()?;
        win_births += rep.births;
        win_deaths += rep.deaths;
        win_refused += rep.refused_births;
        win_gap += rep.gap_energy_flow;
        win_pred += rep.predation_energy_flow;
        win_sig += rep.signaling_flow;
        win_ticks += 1;

        if step_idx % every == 0 || step_idx == ticks {
            let secs = win_start.elapsed().as_secs_f64().max(1e-9);
            let inv_wt = 1.0 / (win_ticks.max(1) as f64);
            let rec = V4RunRecord {
                schema: "frankenlife.v4.run.v2",
                tick: rep.tick,
                population: rep.population as u32,
                births_window: win_births,
                deaths_window: win_deaths,
                refused_window: win_refused,
                ticks_per_second: (win_ticks as f64) / secs,
                field_energy: rep.field_energy,
                organism_energy: rep.organism_energy,
                ledger_residual: Some(rep.ledger_residual),
                gap_energy_flow: win_gap * inv_wt,
                predation_energy_flow: win_pred * inv_wt,
                signaling_flow: win_sig * inv_wt,
                mean_contacts: rep.mean_contacts,
                cluster_fraction: rep.cluster_fraction,
                mean_adhesion: rep.mean_adhesion,
                mean_armor: rep.mean_armor,
                mean_bite: rep.mean_bite,
                mean_speed: rep.mean_speed,
                epigenetic_divergence: rep.epigenetic_divergence,
                distinct_lineages: rep.distinct_lineages as u32,
            };
            emit(&rec);
            win_births = 0;
            win_deaths = 0;
            win_refused = 0;
            win_gap = 0.0;
            win_pred = 0.0;
            win_sig = 0.0;
            win_start = Instant::now();
            win_ticks = 0;
        }

        let want_epoch = epoch_dir.is_some() && (step_idx % r_every == 0 || step_idx == ticks);
        let want_png = render_dir.is_some() && (step_idx % r_every == 0 || step_idx == ticks);
        if want_epoch || want_png {
            let ep = V4RenderEpoch::from_world(&world);
            if let Some(dir) = epoch_dir
                && want_epoch
            {
                std::fs::write(
                    dir.join(format!("epoch_{:07}.v4epoch", ep.base.tick)),
                    ep.encode_bytes(),
                )
                .map_err(|e| io_err("write v4epoch", dir, &e))?;
            }
            if let Some(dir) = render_dir
                && want_png
            {
                write_v4_epoch_png(
                    &ep,
                    camera,
                    &dir.join(format!("frame_{:06}.png", ep.base.tick)),
                )?;
            }
        }
    }

    if let Some(out) = out_ckpt {
        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| io_err("create ckpt dir", parent, &e))?;
        }
        std::fs::write(out, world.encode_checkpoint_v6())
            .map_err(|e| io_err("write checkpoint v6", out, &e))?;
    }
    Ok(world.state_digest().to_string())
}

/// Download a full Metal V4 state snapshot back into a CPU [`V4World`] for Checkpoint v6 persistence.
///
/// # Errors
/// Returns [`CoreError`] on Metal readback or state restoration failure.
pub fn v4_metal_to_world(
    engine: &MetalV4Engine,
    validated: ValidatedConfig,
) -> Result<V4World, CoreError> {
    let mut world = V4World::new(validated)?;
    let snap = engine.download_snapshot()?;
    let organisms: Vec<V4Organism> = snap
        .organisms
        .into_iter()
        .map(|o| V4Organism {
            id: OrganismId::new(o.id),
            lineage: LineageId::new(o.lineage),
            position: o.position,
            velocity: o.velocity,
            heading: o.heading,
            energy: o.energy,
            prev_energy: o.prev_energy,
            age_ticks: o.age_ticks,
            cooldown_until: Tick::new(o.cooldown_until),
            recurrent: o.recurrent,
            expressed_chem: o.expressed_chem,
            adhesion: o.adhesion,
            contractile: o.contractile,
            shear_crawl: o.shear_crawl,
            armor: o.armor,
            bite: o.bite,
            polarity_strength: o.polarity_strength,
            wedge: o.wedge,
            contact_count: o.contact_count,
            genome: V4Genome {
                base_chem: o.base_chem,
                hetero_affinity: o.hetero_affinity,
                base_polarity: o.base_polarity,
                base_wedge: o.base_wedge,
                base_adhesion: o.base_adhesion,
                epigenetic_kick: o.epigenetic_kick,
                weights_f16: o.weights_f16,
            },
        })
        .collect();
    world.field_mut().raw_planes_mut().copy_from_slice(&snap.field);
    world.replace_state(Tick::new(snap.tick), snap.next_organism_id, organisms)?;
    Ok(world)
}

/// Convert a [`V4World`]'s live organisms into flat Metal upload rows.
#[must_use]
pub fn v4_world_to_metal_orgs(world: &V4World) -> Vec<V4MetalOrganism> {
    world
        .organisms()
        .iter()
        .map(|o| V4MetalOrganism {
            id: o.id.get(),
            lineage: o.lineage.get(),
            age_ticks: o.age_ticks,
            cooldown_until: o.cooldown_until.get(),
            position: o.position,
            velocity: o.velocity,
            heading: o.heading,
            energy: o.energy,
            prev_energy: o.prev_energy,
            recurrent: o.recurrent,
            expressed_chem: o.expressed_chem,
            base_chem: o.genome.base_chem,
            epigenetic_kick: o.genome.epigenetic_kick,
            hetero_affinity: o.genome.hetero_affinity,
            base_polarity: o.genome.base_polarity,
            base_wedge: o.genome.base_wedge,
            base_adhesion: o.genome.base_adhesion,
            adhesion: o.adhesion,
            contractile: o.contractile,
            shear_crawl: o.shear_crawl,
            armor: o.armor,
            bite: o.bite,
            polarity_strength: o.polarity_strength,
            wedge: o.wedge,
            contact_count: o.contact_count,
            weights_f16: o.genome.weights_f16.clone(),
        })
        .collect()
}

fn v4_epoch_from_metal_render(world: &V4World, snap: &V4MetalRenderSnapshot) -> V4RenderEpoch {
    let cfg = world.config().config();
    let v4 = world.v4_config();
    let gx = cfg.world.grid_width;
    let gy = cfg.world.grid_height;
    let cells = (gx as usize) * (gy as usize);
    let e_scale = cfg.sensors.internal_energy_scale.max(1e-6);
    let color_mode = v4.visual.color_mode.as_str();
    let cell_radius = v4.visual.cell_radius_world_units as f32;

    let mut render_cells = Vec::with_capacity(snap.organisms.len());
    for o in &snap.organisms {
        let energy_norm =
            (f64::from(o.energy) / (f64::from(o.energy) + e_scale)).clamp(0.0, 1.0) as f32;
        let lineage_slot = (o.lineage % 65_535) as u16;
        let rgb = v4_organism_rgb(
            &o.expressed_chem,
            &o.base_chem,
            o.armor,
            o.bite,
            energy_norm,
            lineage_slot,
            color_mode,
        );
        render_cells.push(V3RenderCell {
            x: o.position[0],
            y: o.position[1],
            heading: o.heading,
            energy_norm,
            rgb,
            h0: o.recurrent[0],
            lineage_slot,
        });
    }

    let zeros = vec![0.0_f32; cells];
    let morphogen_octaves = [
        snap.field[5 * cells..6 * cells].to_vec(),
        snap.field[6 * cells..7 * cells].to_vec(),
        zeros.clone(),
        zeros.clone(),
    ];

    V4RenderEpoch {
        base: V3RenderEpoch {
            tick: snap.tick,
            world_width: cfg.world.width,
            world_height: cfg.world.height,
            grid_width: gx,
            grid_height: gy,
            cell_radius,
            cells: render_cells,
            energy: snap.field[0..cells].to_vec(),
            barrier: snap.field[7 * cells..8 * cells].to_vec(),
            pressure: zeros.clone(),
            vorticity: zeros.clone(),
            fluid_ux: zeros.clone(),
            fluid_uy: zeros.clone(),
            morphogen_octaves,
        },
        protease: zeros,
    }
}

/// Run `field-ecology-v4` on the 100% GPU-resident Apple Silicon Metal engine.
///
/// # Errors
/// [`CoreError::MissingCapability`] on non-Metal hosts, or [`CoreError`] on config/IO/GPU failure.
#[expect(
    clippy::too_many_arguments,
    reason = "CLI driver mirrors run_v4_cpu with explicit output, epoch, and render controls"
)]
pub fn run_v4_metal(
    preset_or_ckpt: &Path,
    overrides: &V4InitOverrides,
    ticks: u64,
    report_every: u64,
    out_ckpt: Option<&Path>,
    epoch_dir: Option<&Path>,
    render_dir: Option<&Path>,
    render_every: u64,
    camera: &V3CameraStyle,
    mut emit: impl FnMut(&V4RunRecord),
) -> Result<String, CoreError> {
    let mut world = load_v4_world_or_ckpt(preset_or_ckpt, overrides)?;
    let init_orgs = v4_world_to_metal_orgs(&world);
    let init_field = world.field().raw_planes().to_vec();
    let mut engine = MetalV4Engine::new(
        world.config().clone(),
        world.tick().get(),
        world.next_org_id_raw(),
        &init_field,
        &init_orgs,
    )?;

    if let Some(dir) = epoch_dir {
        std::fs::create_dir_all(dir).map_err(|e| io_err("create epoch dir", dir, &e))?;
        let ep = V4RenderEpoch::from_world(&world);
        std::fs::write(
            dir.join(format!("epoch_{:07}.v4epoch", ep.base.tick)),
            ep.encode_bytes(),
        )
        .map_err(|e| io_err("write v4epoch", dir, &e))?;
    }
    if let Some(dir) = render_dir {
        std::fs::create_dir_all(dir).map_err(|e| io_err("create render dir", dir, &e))?;
        write_v4_epoch_png(
            &V4RenderEpoch::from_world(&world),
            camera,
            &dir.join(format!("frame_{:06}.png", world.tick().get())),
        )?;
    }

    let every = report_every.max(1);
    let r_every = render_every.max(1);
    let mut win_start = Instant::now();
    let mut win_ticks = 0_u64;

    for step_idx in 1..=ticks {
        engine.step_one()?;
        win_ticks += 1;

        if step_idx % every == 0 || step_idx == ticks {
            let secs = win_start.elapsed().as_secs_f64().max(1e-9);
            let s = engine.read_summary()?;
            engine.reset_window_counters()?;
            let inv_wt = 1.0 / (win_ticks.max(1) as f64);
            let rec = V4RunRecord {
                schema: "frankenlife.v4.run.v2",
                tick: s.tick,
                population: s.population,
                births_window: s.births_window,
                deaths_window: s.deaths_window,
                refused_window: s.refused_births_window,
                ticks_per_second: (win_ticks as f64) / secs,
                field_energy: s.field_energy,
                organism_energy: s.organism_energy,
                ledger_residual: None,
                gap_energy_flow: s.gap_energy_flow_window * inv_wt,
                predation_energy_flow: s.predation_energy_flow_window * inv_wt,
                signaling_flow: s.signaling_flow_window * inv_wt,
                mean_contacts: s.mean_contacts,
                cluster_fraction: s.cluster_fraction,
                mean_adhesion: s.mean_adhesion,
                mean_armor: s.mean_armor,
                mean_bite: s.mean_bite,
                mean_speed: s.mean_speed,
                epigenetic_divergence: s.epigenetic_divergence,
                distinct_lineages: s.distinct_lineages,
            };
            emit(&rec);
            win_start = Instant::now();
            win_ticks = 0;
        }

        let want_epoch = epoch_dir.is_some() && (step_idx % r_every == 0 || step_idx == ticks);
        let want_png = render_dir.is_some() && (step_idx % r_every == 0 || step_idx == ticks);
        if want_epoch || want_png {
            let rsnap = engine.download_render_snapshot()?;
            let ep = v4_epoch_from_metal_render(&world, &rsnap);
            if let Some(dir) = epoch_dir
                && want_epoch
            {
                std::fs::write(
                    dir.join(format!("epoch_{:07}.v4epoch", ep.base.tick)),
                    ep.encode_bytes(),
                )
                .map_err(|e| io_err("write v4epoch", dir, &e))?;
            }
            if let Some(dir) = render_dir
                && want_png
            {
                write_v4_epoch_png(
                    &ep,
                    camera,
                    &dir.join(format!("frame_{:06}.png", ep.base.tick)),
                )?;
            }
        }
    }

    let snap = engine.download_snapshot()?;
    let organisms: Vec<V4Organism> = snap
        .organisms
        .into_iter()
        .map(|o| V4Organism {
            id: OrganismId::new(o.id),
            lineage: LineageId::new(o.lineage),
            position: o.position,
            velocity: o.velocity,
            heading: o.heading,
            energy: o.energy,
            prev_energy: o.prev_energy,
            age_ticks: o.age_ticks,
            cooldown_until: Tick::new(o.cooldown_until),
            recurrent: o.recurrent,
            expressed_chem: o.expressed_chem,
            adhesion: o.adhesion,
            contractile: o.contractile,
            shear_crawl: o.shear_crawl,
            armor: o.armor,
            bite: o.bite,
            polarity_strength: o.polarity_strength,
            wedge: o.wedge,
            contact_count: o.contact_count,
            genome: V4Genome {
                base_chem: o.base_chem,
                hetero_affinity: o.hetero_affinity,
                base_polarity: o.base_polarity,
                base_wedge: o.base_wedge,
                base_adhesion: o.base_adhesion,
                epigenetic_kick: o.epigenetic_kick,
                weights_f16: o.weights_f16,
            },
        })
        .collect();
    world.field_mut().raw_planes_mut().copy_from_slice(&snap.field);
    world.replace_state(Tick::new(snap.tick), snap.next_organism_id, organisms)?;

    if let Some(out) = out_ckpt {
        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| io_err("create ckpt dir", parent, &e))?;
        }
        std::fs::write(out, world.encode_checkpoint_v6())
            .map_err(|e| io_err("write checkpoint v6", out, &e))?;
    }
    Ok(world.state_digest().to_string())
}

/// Load a [`V4RenderEpoch`] from either a `.v4epoch` (`FLV4EP06`) packet OR a sealed Checkpoint v6 (`FLV4CK06`).
///
/// # Errors
/// [`CoreError`] if file cannot be read or decoded.
pub fn load_v4_epoch_or_ckpt(path: &Path) -> Result<V4RenderEpoch, CoreError> {
    load_v4_epoch_or_ckpt_with_color(path, None)
}

/// Load a [`V4RenderEpoch`] with an optional pure presentation-only `--color` override
/// (`expressed`, `genome`, `lineage`, `trophic`; applies to sealed Checkpoint v6 inputs, `INV-09`).
///
/// # Errors
/// [`CoreError`] if file cannot be read, decoded, or `color_override` is invalid.
pub fn load_v4_epoch_or_ckpt_with_color(
    path: &Path,
    color_override: Option<&str>,
) -> Result<V4RenderEpoch, CoreError> {
    if let Some(mode) = color_override
        && !matches!(mode, "expressed" | "genome" | "lineage" | "trophic")
    {
        return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
            path: "--color".to_owned(),
            problem: format!("expected expressed|genome|lineage|trophic, got `{mode}`"),
        }]));
    }
    let raw = std::fs::read(path).map_err(|e| io_err("read v4 epoch/checkpoint", path, &e))?;
    if raw.len() >= 8 && raw[..8] == V4_EPOCH_MAGIC {
        if color_override.is_some() {
            return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                path: "--color".to_owned(),
                problem: "--color re-projection requires a Checkpoint v6 input (not a pre-colored .v4epoch)".to_owned(),
            }]));
        }
        V4RenderEpoch::decode_bytes(&raw)
    } else {
        let world = V4World::decode_checkpoint_v6(&raw)?;
        match color_override {
            Some(mode) => Ok(V4RenderEpoch::from_world_with_color(&world, mode)),
            None => Ok(V4RenderEpoch::from_world(&world)),
        }
    }
}

/// Render a [`V4RenderEpoch`] into a PNG at `out_png` via FrankenManim's pure cellular renderer (`INV-09`).
///
/// # Errors
/// [`CoreError`] on IO failure.
pub fn write_v4_epoch_png(
    epoch: &V4RenderEpoch,
    camera: &V3CameraStyle,
    out_png: &Path,
) -> Result<(), CoreError> {
    let rgba = render_v4_rgba8(epoch, camera);
    let png = fmn_codec::png::encode_rgba8(camera.width, camera.height, &rgba, CompressionLevel::Fast);
    if let Some(parent) = out_png.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| io_err("create png dir", parent, &e))?;
    }
    std::fs::write(out_png, png).map_err(|e| io_err("write png", out_png, &e))
}

/// Parallel camera-keyframed batch renderer for `.v4epoch` / Checkpoint v6 sequences
/// (sorted strictly by trailing numeric tick, then filename).
///
/// # Errors
/// [`CoreError`] on decode, IO, or `ffmpeg` failure.
#[expect(clippy::too_many_arguments, reason = "CLI batch renderer parameters")]
pub fn batch_render_v4_epochs_with_camera(
    in_dir: &Path,
    out_dir: &Path,
    base_camera: &V3CameraStyle,
    camera_path: Option<&crate::camera::CameraPath>,
    video_out: Option<&Path>,
    fps: u32,
    threads: usize,
    frames_json: Option<&Path>,
) -> Result<Vec<V4BatchFrameRecord>, CoreError> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(in_dir)
        .map_err(|e| io_err("read v4 epoch dir", in_dir, &e))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| ext == "v4epoch" || ext == "v6")
        })
        .collect();

    fn epoch_sort_key(p: &Path) -> (Option<u64>, &std::ffi::OsStr) {
        let num = p
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|stem| {
                let start = stem
                    .bytes()
                    .rposition(|b| !b.is_ascii_digit())
                    .map_or(0, |i| i + 1);
                let digits = &stem[start..];
                if digits.is_empty() {
                    None
                } else {
                    digits.parse::<u64>().ok()
                }
            });
        (num, p.as_os_str())
    }
    files.sort_by(|a, b| epoch_sort_key(a).cmp(&epoch_sort_key(b)));
    std::fs::create_dir_all(out_dir).map_err(|e| io_err("create out dir", out_dir, &e))?;

    let n_files = files.len();
    let workers = if threads == 0 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .min(32)
    } else {
        threads.min(64)
    }
    .clamp(1, n_files.max(1));

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let results: std::sync::Mutex<Vec<Option<V4BatchFrameRecord>>> =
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
                let step_res: Result<V4BatchFrameRecord, CoreError> = (|| {
                    let epoch = load_v4_epoch_or_ckpt(path)?;
                    let mut cam = *base_camera;
                    let (center, zoom) = if let Some(cpath) = camera_path {
                        let view = cpath.at(
                            epoch.base.tick,
                            [epoch.base.world_width, epoch.base.world_height],
                        );
                        cam.center = Some(view.center);
                        cam.zoom = view.zoom;
                        (view.center, view.zoom)
                    } else {
                        let c = cam.center.unwrap_or([
                            epoch.base.world_width * 0.5,
                            epoch.base.world_height * 0.5,
                        ]);
                        (c, cam.zoom)
                    };
                    let out_png = out_dir.join(format!("frame_{idx:06}.png"));
                    write_v4_epoch_png(&epoch, &cam, &out_png)?;
                    Ok(V4BatchFrameRecord {
                        frame: idx,
                        tick: epoch.base.tick,
                        live: epoch.base.cells.len() as u32,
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

    let records: Vec<V4BatchFrameRecord> = results
        .into_inner()
        .map_err(|_| CoreError::StateConflict {
            operation: "v4 batch render",
            detail: "results mutex poisoned".to_owned(),
        })?
        .into_iter()
        .flatten()
        .collect();

    if let Some(meta_path) = frames_json {
        let json = serde_json::to_string_pretty(&records).map_err(|e| CoreError::StateConflict {
            operation: "serialize v4 frames_json",
            detail: e.to_string(),
        })?;
        std::fs::write(meta_path, json).map_err(|e| io_err("write frames_json", meta_path, &e))?;
    }

    if let Some(video) = video_out
        && !records.is_empty()
    {
        if let Some(parent) = video.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| io_err("create video dir", parent, &e))?;
        }
        let pattern = out_dir.join("frame_%06d.png");
        let status = ProcessCommand::new("ffmpeg")
            .args([
                "-y",
                "-framerate",
                &fps.max(1).to_string(),
                "-i",
                &pattern.to_string_lossy(),
                "-vf",
                "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "iec61966-2-1",
                "-movflags",
                "+faststart",
            ])
            .arg(video)
            .status()
            .map_err(|e| io_err("invoke ffmpeg", video, &e))?;
        if !status.success() {
            return Err(CoreError::StateConflict {
                operation: "ffmpeg v4 video encode",
                detail: format!("ffmpeg exited with {status}"),
            });
        }
    }

    Ok(records)
}

/// Compare two Checkpoint v6 (`FLV4CK06`) files for Gate G4 cross-backend parity.
///
/// # Errors
/// [`CoreError`] if either checkpoint fails validation or grid dimensions differ.
pub fn compare_v4_checkpoints(path_a: &Path, path_b: &Path) -> Result<V4ParityReport, CoreError> {
    let raw_a = std::fs::read(path_a).map_err(|e| io_err("read ckpt A", path_a, &e))?;
    let raw_b = std::fs::read(path_b).map_err(|e| io_err("read ckpt B", path_b, &e))?;
    let wa = V4World::decode_checkpoint_v6(&raw_a)?;
    let wb = V4World::decode_checkpoint_v6(&raw_b)?;

    let ga = wa.field().grid();
    let gb = wb.field().grid();
    if ga.cells_x() != gb.cells_x() || ga.cells_y() != gb.cells_y() {
        return Err(CoreError::LayoutMismatch {
            buffer: "v4 checkpoint parity grids",
            detail: format!(
                "grid A is {}x{} but grid B is {}x{}",
                ga.cells_x(),
                ga.cells_y(),
                gb.cells_x(),
                gb.cells_y()
            ),
        });
    }

    let fe_a = wa.field().conserved_energy_total();
    let fe_b = wb.field().conserved_energy_total();
    let oe_a = wa.organism_energy_total();
    let oe_b = wb.organism_energy_total();
    let tot_a = fe_a + oe_a;
    let tot_b = fe_b + oe_b;

    let rel = |a: f64, b: f64| (a - b).abs() / a.abs().max(b.abs()).max(1e-12);
    let max_cell_energy_diff = wa
        .field()
        .energy()
        .iter()
        .zip(wb.field().energy().iter())
        .map(|(&a, &b)| f64::from((a - b).abs()))
        .fold(0.0_f64, f64::max);
    let mut max_morphogen_diff = 0.0_f64;
    for ch in 0..2 {
        for (&a, &b) in wa
            .field()
            .morphogen(ch)
            .iter()
            .zip(wb.field().morphogen(ch).iter())
        {
            max_morphogen_diff = max_morphogen_diff.max(f64::from((a - b).abs()));
        }
    }

    let ww = ga.world_width();
    let wh = ga.world_height();
    let by_id_b: HashMap<u64, &V4Organism> = wb
        .organisms()
        .iter()
        .map(|o| (o.id.get(), o))
        .collect();
    let mut matched_organisms = 0_usize;
    let mut max_expressed_chem_diff = 0.0_f64;
    let mut pos_diff_sum = 0.0_f64;
    for a in wa.organisms() {
        if let Some(b) = by_id_b.get(&a.id.get()) {
            matched_organisms += 1;
            for k in 0..4 {
                max_expressed_chem_diff = max_expressed_chem_diff
                    .max(f64::from((a.expressed_chem[k] - b.expressed_chem[k]).abs()));
            }
            let mut dx = (a.position[0] - b.position[0]).abs();
            if dx > 0.5 * ww {
                dx = ww - dx;
            }
            let mut dy = (a.position[1] - b.position[1]).abs();
            if dy > 0.5 * wh {
                dy = wh - dy;
            }
            pos_diff_sum += dx.hypot(dy);
        }
    }
    let mean_position_diff = if matched_organisms == 0 {
        0.0
    } else {
        pos_diff_sum / (matched_organisms as f64)
    };

    let dig_a = wa.state_digest().to_string();
    let dig_b = wb.state_digest().to_string();
    Ok(V4ParityReport {
        schema: "frankenlife.v4.parity.v2",
        tick_a: wa.tick().get(),
        tick_b: wb.tick().get(),
        pop_a: wa.organisms().len(),
        pop_b: wb.organisms().len(),
        field_energy_a: fe_a,
        field_energy_b: fe_b,
        field_energy_rel_diff: rel(fe_a, fe_b),
        org_energy_a: oe_a,
        org_energy_b: oe_b,
        total_energy_rel_diff: rel(tot_a, tot_b),
        max_cell_energy_diff,
        max_morphogen_diff,
        matched_organisms,
        max_expressed_chem_diff,
        mean_position_diff,
        bit_exact: dig_a == dig_b,
        digest_a: dig_a,
        digest_b: dig_b,
    })
}

/// Supervise the native NVIDIA RTX 4090 CUDA `field-ecology-v4` worker (`cuda/flife_cuda_v4`).
///
/// # Errors
/// [`CoreError::MissingCapability`] if `cuda_bin` is absent, or [`CoreError::StateConflict`] if non-zero exit.
#[expect(clippy::too_many_arguments, reason = "CLI CUDA supervision parameters")]
pub fn run_v4_cuda_worker(
    cuda_bin: &Path,
    in_ckpt: &Path,
    out_ckpt: Option<&Path>,
    epoch_dir: Option<&Path>,
    ticks: u64,
    report_every: u64,
    epoch_every: u64,
    device: u32,
    dual_gpu: bool,
) -> Result<(), CoreError> {
    if dual_gpu {
        return Err(CoreError::MissingCapability {
            capability: "dual-GPU single-world P2P is unavailable for field-ecology-v4 multicellular spatial-hash contacts (run parallel single-GPU worlds via --device 0 and --device 1)".to_owned(),
        });
    }
    if !cuda_bin.exists() {
        return Err(CoreError::MissingCapability {
            capability: format!(
                "CUDA v4 worker binary not found at `{}` (compile cuda/flife_cuda_v4.cu with nvcc -O3 -arch=sm_89)",
                cuda_bin.display()
            ),
        });
    }
    let mut cmd = ProcessCommand::new(cuda_bin);
    cmd.arg("--in-ckpt")
        .arg(in_ckpt)
        .arg("--ticks")
        .arg(ticks.to_string())
        .arg("--every")
        .arg(report_every.max(1).to_string())
        .arg("--device")
        .arg(device.to_string());
    if let Some(out) = out_ckpt {
        cmd.arg("--out-ckpt").arg(out);
    }
    if let Some(edir) = epoch_dir {
        cmd.arg("--epoch-dir")
            .arg(edir)
            .arg("--epoch-every")
            .arg(epoch_every.max(1).to_string());
    }
    let status = cmd
        .status()
        .map_err(|e| io_err("spawn CUDA v4 worker", cuda_bin, &e))?;
    if !status.success() {
        return Err(CoreError::StateConflict {
            operation: "CUDA v4 worker execution",
            detail: format!("CUDA v4 worker exited with {status}"),
        });
    }
    Ok(())
}

/// Parse a V4 render style string (`multiscale`, `cellular`, `spheres`, `points`,
/// `raw-energy`, `morphogen`, `morphogen-0..3`, `pressure`, `vorticity`, `protease`).
///
/// # Errors
/// [`CoreError::InvalidConfig`] on unknown style name.
pub fn parse_v4_style(name: &str) -> Result<V3RenderStyle, CoreError> {
    V3RenderStyle::from_name(name).ok_or_else(|| {
        CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
            path: "--style".to_owned(),
            problem: format!(
                "unknown style `{name}` (expected multiscale, cellular, spheres, points, \
                 raw-energy, morphogen, morphogen-0..3, pressure, vorticity, or protease)"
            ),
        }])
    })
}
