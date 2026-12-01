//! Headless `field-ecology-v4` CLI orchestration, modular `--ab KEY=VALUE`
//! switchboard, Checkpoint v5 (`FLV4CKPT`) initialization/parity verification,
//! Voronoi cellular + protease frame/video export, and safe CUDA V4 supervision
//! (`V4-05`, `#![forbid(unsafe_code)]`).

use std::path::{Path, PathBuf};
use std::process::Command as ProcessCommand;
use std::time::Instant;

use flife_backend_metal::v4::{MetalV4Engine, V4MetalOrganism, V4MetalRenderSnapshot};
use flife_core::clock::Tick;
use flife_core::ids::{Generation, LineageId, OrganismId};
use flife_core::ledger::Flow;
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
    /// Override square grid & world side (`G_x = G_y = width = height`).
    pub grid_size: Option<u32>,
    /// Override static barrier layout (`open`, `border`, `grid`, `maze`).
    pub layout: Option<String>,
    /// Repeatable modular A/B experiment switches (`KEY=VALUE`).
    pub ab_switches: Vec<String>,
}

impl V4InitOverrides {
    /// Whether no founding overrides were supplied (required when resuming a Checkpoint v5, `INV-14`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.model.is_none()
            && self.seed.is_none()
            && self.initial_count.is_none()
            && self.maximum_count.is_none()
            && self.grid_size.is_none()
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
    /// Live organism count.
    pub population: u32,
    /// Births committed since last report.
    pub births_window: u64,
    /// Deaths committed since last report.
    pub deaths_window: u64,
    /// Measured throughput over window (ticks / second).
    pub ticks_per_second: f64,
    /// Conserved field energy.
    pub field_energy: f64,
    /// Conserved organism energy.
    pub organism_energy: f64,
    /// Single-tick `INV-03` ledger residual (`Some` on Reference CPU; `None` on GPU fast-path).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ledger_residual: Option<f64>,
    /// Paid `Flow::Signaling` dissipation on this tick.
    pub signaling_flow: f64,
    /// Active epigenetic remodeling dissipation (`Flow::Remodeling`).
    pub remodeling_flow: f64,
    /// Conserved energy released via extracellular lytic digestion (`Transfer::LyticRelease`).
    pub lytic_released: f64,
    /// RMS fluid vorticity.
    pub rms_vorticity: f64,
    /// Total morphogen signal mass across all 8 channels.
    pub total_morphogen_mass: f64,
    /// Total extracellular protease mass (`Plane 17`).
    pub total_protease_mass: f64,
    /// Distinct surviving founding lineages.
    pub distinct_lineages: u32,
    /// Mean epigenetic recurrent state variance across live population.
    pub epigenetic_variance: f64,
    /// Mean Euclidean divergence `||a_eff - a_base||_2` (clonal tissue differentiation).
    pub epigenetic_chemistry_divergence: f64,
    /// Mean focal-adhesion anchor activation `[0, 1]`.
    pub mean_anchor: f64,
    /// Mean immunity armor expression `[0, 1]`.
    pub mean_immunity: f64,
    /// Mean tight-junction expression `[0, 1]`.
    pub mean_tight_junction: f64,
}

/// Cross-backend Gate G4 parity report comparing two Checkpoint v5 files.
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
    /// RMS fluid velocity difference.
    pub rms_fluid_diff: f64,
    /// Max absolute protease cell difference.
    pub max_protease_diff: f64,
    /// Max absolute expressed-chemistry difference across matching organisms.
    pub max_expressed_aff_diff: f64,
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
        cfg.world.width = f64::from(g);
        cfg.world.height = f64::from(g);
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

    match key {
        "model" => {
            cfg.model = val.to_owned();
            return Ok(());
        }
        "brain" => {
            let Some((a, b)) = val.split_once('x') else {
                return Err(bad("expected H1xH2 (e.g. `48x32`, `32x24`, `16x16`)"));
            };
            let h1: u32 = a.parse().map_err(|_| bad("expected H1 integer"))?;
            let h2: u32 = b.parse().map_err(|_| bad("expected H2 integer"))?;
            cfg.controller.hidden_widths = vec![h1, h2];
            return Ok(());
        }
        "max-eff" => {
            cfg.chemistry.maximum_efficiency = parse_f64("expected float in (0, 1]")?;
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
        "max-speed" => {
            cfg.chemistry.maximum_speed = parse_f64("expected positive float")?;
            return Ok(());
        }
        "max-accel" => {
            cfg.chemistry.maximum_acceleration = parse_f64("expected positive float")?;
            return Ok(());
        }
        "toxicity" => {
            cfg.chemistry.toxicity_sensitivity = parse_f64("expected positive float")?;
            return Ok(());
        }
        _ => {}
    }

    let v4 = cfg.v4.get_or_insert_with(V4Config::default);
    match key {
        "retina" => match val {
            "geometric" | "pinhole" => v4.retina.mode = val.to_owned(),
            _ => return Err(bad("expected `geometric` or `pinhole`")),
        },
        "mechanics" => match val {
            "overdamped" | "inertial" => v4.mechanics.mode = val.to_owned(),
            _ => return Err(bad("expected `overdamped` or `inertial`")),
        },
        "drag" => v4.mechanics.overdamped_drag_per_second = parse_f64("expected float >= 0")?,
        "anchor" => v4.mechanics.anchor_drag_gain = parse_f64("expected float >= 0")?,
        "sterics" => match val {
            "subgrid-field" | "hard-core" | "coarse-field" | "off" => {
                v4.sterics.mode = val.to_owned();
            }
            _ => return Err(bad("expected `subgrid-field`, `hard-core`, `coarse-field`, or `off`")),
        },
        "eos" => match val {
            "linear" | "quadratic" | "cubic" => v4.sterics.eos_mode = val.to_owned(),
            _ => return Err(bad("expected `linear`, `quadratic`, or `cubic`")),
        },
        "tj" => match val {
            "selective" => {
                v4.sterics.selective_tight_junctions = true;
                if v4.sterics.tight_junction_kappa <= 0.0 {
                    v4.sterics.tight_junction_kappa = 2.5;
                }
            }
            "passive" => {
                v4.sterics.selective_tight_junctions = false;
                if v4.sterics.tight_junction_kappa <= 0.0 {
                    v4.sterics.tight_junction_kappa = 2.5;
                }
            }
            "off" => {
                v4.sterics.tight_junction_kappa = 0.0;
            }
            _ => return Err(bad("expected `selective`, `passive`, or `off`")),
        },
        "morph-mode" => match val {
            "bidirectional" | "secrete-only" => v4.morphogens.sculpt_mode = val.to_owned(),
            _ => return Err(bad("expected `bidirectional` or `secrete-only`")),
        },
        "morphogens" => match val {
            "on" => v4.morphogens.enabled = true,
            "off" => v4.morphogens.enabled = false,
            _ => return Err(bad("expected `on` or `off`")),
        },
        "lytic-release" => {
            v4.trophics.lytic_release_fraction = parse_f64("expected float in [0, 1]")?;
        }
        "protease" => match val {
            "on" => v4.trophics.protease_enabled = true,
            "off" => v4.trophics.protease_enabled = false,
            _ => return Err(bad("expected `on` or `off`")),
        },
        "lysis-mode" => match val {
            "neural-directed" | "symplectic" | "forward-kin" => {
                v4.trophics.lysis_enabled = true;
                v4.trophics.lysis_mode = val.to_owned();
            }
            "off" => {
                v4.trophics.lysis_enabled = false;
            }
            _ => return Err(bad("expected `neural-directed`, `symplectic`, `forward-kin`, or `off`")),
        },
        "epigenetics" => match val {
            "on" => {
                v4.epigenetics.recurrent_enabled = true;
                v4.epigenetics.metabolic_differentiation = true;
            }
            "static" => {
                v4.epigenetics.recurrent_enabled = true;
                v4.epigenetics.metabolic_differentiation = false;
            }
            "off" => {
                v4.epigenetics.recurrent_enabled = false;
                v4.epigenetics.metabolic_differentiation = false;
            }
            _ => return Err(bad("expected `on`, `static`, or `off`")),
        },
        "remodel-cost" => v4.epigenetics.remodeling_cost = parse_f64("expected float >= 0")?,
        "fluid" => match val {
            "project" => {
                v4.fluid.enabled = true;
                if v4.fluid.projection_sweeps == 0 {
                    v4.fluid.projection_sweeps = 6;
                }
            }
            "damped" => {
                v4.fluid.enabled = true;
                v4.fluid.projection_sweeps = 0;
            }
            "off" => v4.fluid.enabled = false,
            _ => return Err(bad("expected `project`, `damped`, or `off`")),
        },
        "chemotaxis" => match val {
            "retina-only" => {
                v4.control.nutrient_chemotaxis_gain = 0.0;
                v4.control.morphogen_chemotaxis_gain = 0.0;
            }
            "assisted" => {
                if v4.control.nutrient_chemotaxis_gain <= 0.0 {
                    v4.control.nutrient_chemotaxis_gain = 1.5;
                }
                if v4.control.morphogen_chemotaxis_gain <= 0.0 {
                    v4.control.morphogen_chemotaxis_gain = 4.0;
                }
            }
            _ => return Err(bad("expected `retina-only` or `assisted`")),
        },
        "ambient" => match val {
            "biome-mosaic" | "bands" | "uniform-axis" | "neutral" => {
                v4.ambient.enabled = true;
                v4.ambient.chemical_mode = val.to_owned();
            }
            "off" => v4.ambient.enabled = false,
            _ => return Err(bad("expected `biome-mosaic`, `bands`, `uniform-axis`, `neutral`, or `off`")),
        },
        "power" => v4.ambient.power_per_area = parse_f64("expected float >= 0")?,
        "shade" => v4.ambient.canopy_shading = parse_f64("expected float >= 0")?,
        "layout" => match val {
            "open" | "border" | "grid" | "maze" => v4.environment.layout = val.to_owned(),
            _ => return Err(bad("expected `open`, `border`, `grid`, or `maze`")),
        },
        "p-genome" => v4.mutation.genome_mutation_probability = parse_f64("expected float in [0, 1]")?,
        "p-chem" => v4.mutation.chemistry_mutation_probability = parse_f64("expected float in [0, 1]")?,
        "color" => match val {
            "expressed" | "genome" | "lineage" => v4.visual.color_mode = val.to_owned(),
            _ => return Err(bad("expected `expressed`, `genome`, or `lineage`")),
        },
        _ => {
            return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                path: "--ab".to_owned(),
                problem: format!(
                    "unknown V4 A/B switch `{key}`; supported keys: model, brain, retina, mechanics, \
                     drag, anchor, sterics, eos, tj, morph-mode, morphogens, lytic-release, protease, \
                     lysis-mode, epigenetics, remodel-cost, fluid, chemotaxis, ambient, power, shade, \
                     layout, p-genome, p-chem, color, max-eff, diffusion, decay, basal, max-speed, \
                     max-accel, toxicity"
                ),
            }]));
        }
    }
    Ok(())
}

/// Initialize a deterministic `field-ecology-v4` world and write Checkpoint v5 (`FLV4CKPT`).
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
    let bytes = world.encode_checkpoint_v5();
    if let Some(parent) = out_ckpt.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| io_err("create checkpoint dir", parent, &e))?;
    }
    std::fs::write(out_ckpt, &bytes).map_err(|e| io_err("write checkpoint v5", out_ckpt, &e))?;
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
                reason: "founding overrides (--ab/--seed/--pop/--max-pop/--grid/--layout/--model) \
                         are refused when resuming a sealed Checkpoint v5 (INV-14)"
                    .to_owned(),
            });
        }
        V4World::decode_checkpoint_v5(&raw)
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
    let mut win_start = Instant::now();
    let mut win_ticks = 0_u64;

    for step_idx in 1..=ticks {
        let rep = world.step()?;
        win_births += u64::from(rep.births);
        win_deaths += u64::from(rep.deaths);
        win_ticks += 1;

        if step_idx % every == 0 || step_idx == ticks {
            let secs = win_start.elapsed().as_secs_f64().max(1e-9);
            let rec = V4RunRecord {
                schema: "frankenlife.v4.run.v1",
                tick: rep.tick.get(),
                population: rep.population,
                births_window: win_births,
                deaths_window: win_deaths,
                ticks_per_second: (win_ticks as f64) / secs,
                field_energy: rep.closure.closing().field(),
                organism_energy: rep.closure.closing().organisms(),
                ledger_residual: Some(rep.closure.residual()),
                signaling_flow: rep.closure.flow(Flow::Signaling),
                remodeling_flow: rep.remodeling_dissipated,
                lytic_released: rep.lytic_released_energy,
                rms_vorticity: rep.fluid_rms_vorticity,
                total_morphogen_mass: rep.total_morphogen_mass,
                total_protease_mass: rep.total_protease_mass,
                distinct_lineages: rep.distinct_lineages,
                epigenetic_variance: rep.epigenetic_variance,
                epigenetic_chemistry_divergence: rep.epigenetic_chemistry_divergence,
                mean_anchor: rep.mean_anchor,
                mean_immunity: rep.mean_immunity,
                mean_tight_junction: rep.mean_tight_junction,
            };
            emit(&rec);
            win_births = 0;
            win_deaths = 0;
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
        std::fs::write(out, world.encode_checkpoint_v5())
            .map_err(|e| io_err("write checkpoint v5", out, &e))?;
    }
    Ok(world.state_digest().to_string())
}

fn v4_world_to_metal_orgs(world: &V4World) -> Vec<V4MetalOrganism> {
    world
        .organisms()
        .iter()
        .map(|o| V4MetalOrganism {
            id: o.id.get(),
            lineage: o.lineage.get(),
            generation: o.generation.get(),
            birth_tick: o.birth_tick.get(),
            cooldown_until: o.cooldown_until.get(),
            phase: o.phase,
            held_valid: o.held_valid,
            position: o.position,
            velocity: o.velocity,
            heading: o.heading,
            energy: o.energy,
            recent_energy_delta: o.recent_energy_delta,
            held_raw: o.held_raw,
            recurrent_state: o.recurrent_state,
            affinity_base: o.genome.affinity_base,
            expressed_affinity: o.expressed_affinity,
            epigenetic_kick_dir: o.genome.epigenetic_kick_dir,
            prev_anchor: o.prev_anchor,
            prev_immunity: o.prev_immunity,
            prev_tj: o.prev_tj,
            weights_f16: o.genome.weights_f16.clone(),
        })
        .collect()
}

fn v4_epoch_from_metal_render(
    world: &V4World,
    snap: &V4MetalRenderSnapshot,
) -> V4RenderEpoch {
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
        let mut a_base = [0.0_f64; 8];
        let mut a_eff = [0.0_f64; 8];
        for k in 0..8 {
            a_base[k] = f64::from(o.affinity_base[k]);
            a_eff[k] = f64::from(o.expressed_affinity[k]);
        }
        let energy_norm = (f64::from(o.energy) / (f64::from(o.energy) + e_scale)).clamp(0.0, 1.0) as f32;
        let lineage_slot = (o.lineage % 65_535) as u16;
        let rgb = v4_organism_rgb(
            &a_eff,
            &a_base,
            &o.recurrent_state,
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
            h0: o.recurrent_state[0],
            lineage_slot,
        });
    }

    let morphogen_octaves = [
        snap.field[9 * cells..10 * cells].to_vec(),
        snap.field[11 * cells..12 * cells].to_vec(),
        snap.field[13 * cells..14 * cells].to_vec(),
        snap.field[15 * cells..16 * cells].to_vec(),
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
            barrier: snap.field[22 * cells..23 * cells].to_vec(),
            pressure: snap.pressure.clone(),
            vorticity: snap.vorticity.clone(),
            fluid_ux: snap.field[20 * cells..21 * cells].to_vec(),
            fluid_uy: snap.field[21 * cells..22 * cells].to_vec(),
            morphogen_octaves,
        },
        protease: snap.field[17 * cells..18 * cells].to_vec(),
    }
}

/// Run `field-ecology-v4` on the 100% GPU-resident Apple Silicon Metal engine (`V4-06`).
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
    let init_field = world.field().as_slice().to_vec();
    let mut engine = MetalV4Engine::new(
        world.config().clone(),
        world.tick().get(),
        world.next_organism_id_value(),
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
            let inv_wt = 1.0 / (win_ticks.max(1) as f64);
            let rec = V4RunRecord {
                schema: "frankenlife.v4.run.v1",
                tick: s.tick,
                population: s.population,
                births_window: s.births_window,
                deaths_window: s.deaths_window,
                ticks_per_second: (win_ticks as f64) / secs,
                field_energy: s.field_energy,
                organism_energy: s.organism_energy,
                ledger_residual: None,
                signaling_flow: s.signaling_window * inv_wt,
                remodeling_flow: s.remodeling_window * inv_wt,
                lytic_released: s.lytic_released_window * inv_wt,
                rms_vorticity: s.rms_vorticity,
                total_morphogen_mass: s.total_morphogen_mass,
                total_protease_mass: s.total_protease_mass,
                distinct_lineages: s.distinct_lineages,
                epigenetic_variance: s.epigenetic_variance,
                epigenetic_chemistry_divergence: s.epigenetic_chemistry_divergence,
                mean_anchor: s.mean_anchor,
                mean_immunity: s.mean_immunity,
                mean_tight_junction: s.mean_tight_junction,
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
    let shape = world.brain_shape();
    let organisms: Vec<V4Organism> = snap
        .organisms
        .into_iter()
        .map(|o| V4Organism {
            id: OrganismId::new(o.id),
            lineage: LineageId::new(o.lineage),
            generation: Generation::new(o.generation),
            birth_tick: Tick::new(o.birth_tick),
            cooldown_until: Tick::new(o.cooldown_until),
            phase: o.phase,
            position: o.position,
            velocity: o.velocity,
            heading: o.heading,
            energy: o.energy,
            recent_energy_delta: o.recent_energy_delta,
            held_raw: o.held_raw,
            held_valid: o.held_valid,
            recurrent_state: o.recurrent_state,
            expressed_affinity: o.expressed_affinity,
            prev_anchor: o.prev_anchor,
            prev_immunity: o.prev_immunity,
            prev_tj: o.prev_tj,
            genome: V4Genome {
                shape,
                weights_f16: o.weights_f16,
                affinity_base: o.affinity_base,
                epigenetic_kick_dir: o.epigenetic_kick_dir,
            },
        })
        .collect();
    world.restore_from_backend_snapshot(snap.tick, snap.next_organism_id, &snap.field, organisms)?;

    if let Some(out) = out_ckpt {
        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| io_err("create ckpt dir", parent, &e))?;
        }
        std::fs::write(out, world.encode_checkpoint_v5())
            .map_err(|e| io_err("write checkpoint v5", out, &e))?;
    }
    Ok(world.state_digest().to_string())
}

/// Load a [`V4RenderEpoch`] from either a `.v4epoch` packet OR a sealed Checkpoint v5.
///
/// # Errors
/// [`CoreError`] if file cannot be read or decoded.
pub fn load_v4_epoch_or_ckpt(path: &Path) -> Result<V4RenderEpoch, CoreError> {
    let raw = std::fs::read(path).map_err(|e| io_err("read v4 epoch/checkpoint", path, &e))?;
    if raw.len() >= 8 && raw[..8] == V4_EPOCH_MAGIC {
        V4RenderEpoch::decode_bytes(&raw)
    } else {
        let world = V4World::decode_checkpoint_v5(&raw)?;
        Ok(V4RenderEpoch::from_world(&world))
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

/// Parallel camera-keyframed batch renderer for `.v4epoch` / Checkpoint v5 sequences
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
                .is_some_and(|ext| ext == "v4epoch" || ext == "v5")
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
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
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

/// Compare two Checkpoint v5 files for Gate G4 cross-backend parity.
///
/// # Errors
/// [`CoreError`] if either checkpoint fails SHA-256 verification or grid dimensions differ.
pub fn compare_v4_checkpoints(path_a: &Path, path_b: &Path) -> Result<V4ParityReport, CoreError> {
    let raw_a = std::fs::read(path_a).map_err(|e| io_err("read ckpt A", path_a, &e))?;
    let raw_b = std::fs::read(path_b).map_err(|e| io_err("read ckpt B", path_b, &e))?;
    let wa = V4World::decode_checkpoint_v5(&raw_a)?;
    let wb = V4World::decode_checkpoint_v5(&raw_b)?;

    let fe_a = wa.field().conserved_energy_total();
    let fe_b = wb.field().conserved_energy_total();
    let oe_a: f64 = wa.organisms().iter().map(|o| o.energy).sum();
    let oe_b: f64 = wb.organisms().iter().map(|o| o.energy).sum();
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
    let max_protease_diff = wa
        .field()
        .protease()
        .iter()
        .zip(wb.field().protease().iter())
        .map(|(&a, &b)| f64::from((a - b).abs()))
        .fold(0.0_f64, f64::max);

    let cells = wa.field().cell_count().max(1);
    let fluid_sq_sum: f64 = wa
        .field()
        .fluid_ux()
        .iter()
        .zip(wb.field().fluid_ux().iter())
        .zip(wa.field().fluid_uy().iter().zip(wb.field().fluid_uy().iter()))
        .map(|((&ax, &bx), (&ay, &by))| {
            let dx = f64::from(ax - bx);
            let dy = f64::from(ay - by);
            dx * dx + dy * dy
        })
        .sum();
    let rms_fluid_diff = (fluid_sq_sum / (cells as f64)).sqrt();

    let max_expressed_aff_diff = wa
        .organisms()
        .iter()
        .zip(wb.organisms().iter())
        .filter(|(a, b)| a.id == b.id)
        .map(|(a, b)| {
            a.expressed_affinity
                .iter()
                .zip(b.expressed_affinity.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max)
        })
        .fold(0.0_f64, f64::max);

    let dig_a = wa.state_digest().to_string();
    let dig_b = wb.state_digest().to_string();
    Ok(V4ParityReport {
        schema: "frankenlife.v4.parity.v1",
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
        rms_fluid_diff,
        max_protease_diff,
        max_expressed_aff_diff,
        bit_exact: dig_a == dig_b,
        digest_a: dig_a,
        digest_b: dig_b,
    })
}

/// Supervise the native Dual-4090 CUDA `field-ecology-v4` worker (`cuda/flife_cuda_v4`).
///
/// # Errors
/// [`CoreError::MissingCapability`] if `cuda_bin` is absent, or [`CoreError::StateConflict`] if non-zero exit.
#[expect(clippy::too_many_arguments, reason = "CLI CUDA supervision parameters")]
pub fn run_v4_cuda_worker(
    cuda_bin: &Path,
    in_ckpt: &Path,
    out_ckpt: Option<&Path>,
    render_dir: Option<&Path>,
    ticks: u64,
    report_every: u64,
    render_every: u64,
    device: u32,
    dual_gpu: bool,
) -> Result<(), CoreError> {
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
        .arg("--report-every")
        .arg(report_every.max(1).to_string())
        .arg("--device")
        .arg(device.to_string());
    if let Some(out) = out_ckpt {
        cmd.arg("--out-ckpt").arg(out);
    }
    if let Some(rdir) = render_dir {
        cmd.arg("--render-dir")
            .arg(rdir)
            .arg("--render-every")
            .arg(render_every.max(1).to_string());
    }
    if dual_gpu {
        cmd.arg("--dual-gpu");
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

/// Parse a V4 render style string (`cellular`, `spheres`, `points`, `raw-energy`,
/// `morphogen`, `morphogen-0..3`, `pressure`, `vorticity`, `protease`).
///
/// # Errors
/// [`CoreError::InvalidConfig`] on unknown style name.
pub fn parse_v4_style(name: &str) -> Result<V3RenderStyle, CoreError> {
    V3RenderStyle::from_name(name).ok_or_else(|| {
        CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
            path: "--style".to_owned(),
            problem: format!(
                "unknown style `{name}` (expected cellular, spheres, points, raw-energy, \
                 morphogen, morphogen-0..3, pressure, vorticity, or protease)"
            ),
        }])
    })
}
