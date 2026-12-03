//! Headless `field-ecology-v3` CLI orchestration, Voronoi cellular frame/video
//! export, Checkpoint v4 initialization/parity verification, and safe CUDA
//! worker supervision (`V3-10`, `V3-11`, `#![forbid(unsafe_code)]`).

use std::path::{Path, PathBuf};
use std::process::Command as ProcessCommand;
use std::time::Instant;

use flife_backend_metal::v3::{MetalV3Engine, V3MetalOrganism, V3MetalRenderSnapshot};
use flife_core::clock::Tick;
use flife_core::ids::{Generation, LineageId, OrganismId};
use flife_core::ledger::Flow;
use flife_core::{CoreError, RunConfig, ValidatedConfig, validate};
use flife_engine::v3_world::{V3Organism, V3World};
use flife_genome::v3_mutation::V3Genome;
use flife_manim::cellular::{V3CameraStyle, V3RenderStyle, render_v3_rgba8};
use flife_render::v3_projection::{V3_EPOCH_MAGIC, V3RenderCell, V3RenderEpoch};
use fmn_codec::CompressionLevel;
use serde::Serialize;

/// Overrides for rapidly spinning up `field-ecology-v3` ablations & scale runs
/// without duplicating entire preset TOMLs.
#[derive(Debug, Clone, Default)]
pub struct V3InitOverrides {
    /// Override model name (e.g., `field-ecology-v3-chemistry-only`, `-fixed-controller`, `-fresh-offspring`).
    pub model: Option<String>,
    /// Override world seed.
    pub seed: Option<u64>,
    /// Override initial organism count.
    pub initial_count: Option<u32>,
    /// Override maximum organism count.
    pub maximum_count: Option<u32>,
    /// Override square grid & world side (`G_x = G_y = width = height`).
    pub grid_size: Option<u32>,
    /// Override environment barrier layout (`open`, `border`, `grid`, `maze`).
    pub layout: Option<String>,
    /// Disable viscous fluid for no-fluid ablation.
    pub disable_fluid: bool,
    /// Disable morphogens for no-morphogens ablation.
    pub disable_morphogens: bool,
    /// Repeatable modular A/B experiment switches (`KEY=VALUE`), e.g.:
    /// `fluid=project|damped|off`, `morphogens=on|off`, `chemotaxis=gated|direct`,
    /// `controller=skip-recurrent|pure-recurrent|feedforward-skip|feedforward`,
    /// `pressure=quadratic|cubic|linear|off`, `mutations=correlated|isotropic`,
    /// `division=asymmetric|symmetric|isotropic-bud`, `ambient=biome-mosaic|bands|neutral|off`,
    /// `layout=open|border|grid|maze`, `trophics=lytic|peaceful|no-senescence`,
    /// `hidden=16|24|32`.
    pub ab_switches: Vec<String>,
}

impl V3InitOverrides {
    /// Whether no founding overrides were supplied (required when resuming a Checkpoint v4, `INV-14`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.model.is_none()
            && self.seed.is_none()
            && self.initial_count.is_none()
            && self.maximum_count.is_none()
            && self.grid_size.is_none()
            && self.layout.is_none()
            && !self.disable_fluid
            && !self.disable_morphogens
            && self.ab_switches.is_empty()
    }
}

/// NDJSON summary record emitted by `flife v3 run`.
#[derive(Debug, Clone, Serialize)]
pub struct V3RunRecord {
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
    /// Single-tick `INV-03` ledger residual (`Some` on Reference CPU; `None` on GPU fast-path
    /// where per-tick CPU ledger flows are not measured — never fabricated as `0.0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ledger_residual: Option<f64>,
    /// Paid `Flow::Signaling` dissipation on this tick.
    pub signaling_flow: f64,
    /// RMS fluid vorticity.
    pub rms_vorticity: f64,
    /// Total morphogen signal mass across all 8 channels.
    pub total_morphogen_mass: f64,
    /// Distinct surviving lineages.
    pub distinct_lineages: u32,
    /// Mean epigenetic state variance across live population.
    pub epigenetic_variance: f64,
}

/// Parity comparison report between two Checkpoint v4 states (e.g., CPU oracle vs Metal/CUDA).
#[derive(Debug, Clone, Serialize)]
pub struct V3ParityReport {
    /// Record schema tag.
    pub schema: &'static str,
    /// Tick of state A.
    pub tick_a: u64,
    /// Tick of state B.
    pub tick_b: u64,
    /// Population A vs B.
    pub pop_a: usize,
    /// Population B.
    pub pop_b: usize,
    /// Conserved field energy A.
    pub field_energy_a: f64,
    /// Conserved field energy B.
    pub field_energy_b: f64,
    /// Relative conserved field energy difference.
    pub field_energy_rel_diff: f64,
    /// Total organism energy A.
    pub org_energy_a: f64,
    /// Total organism energy B.
    pub org_energy_b: f64,
    /// Relative total energy difference `(field + org)`.
    pub total_energy_rel_diff: f64,
    /// Maximum absolute cell-wise conserved energy difference.
    pub max_cell_energy_diff: f64,
    /// RMS fluid velocity difference across grid.
    pub rms_fluid_diff: f64,
    /// Exact SHA-256 digest of A.
    pub digest_a: String,
    /// Exact SHA-256 digest of B.
    pub digest_b: String,
    /// Whether states match bit-for-bit.
    pub bit_exact: bool,
}

fn io_err(action: &str, path: &Path, err: &std::io::Error) -> CoreError {
    CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
        path: path.display().to_string(),
        problem: format!("failed to {action}: {err}"),
    }])
}

/// Load a `field-ecology-v3*` preset TOML and apply optional founding overrides.
///
/// # Errors
/// [`CoreError`] if file cannot be read or fails validation.
pub fn load_v3_config(
    path: &Path,
    overrides: &V3InitOverrides,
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
    if let Some(v3) = cfg.v3.as_mut() {
        if let Some(layout) = &overrides.layout {
            v3.environment.layout = layout.clone();
        }
        if overrides.disable_fluid {
            v3.fluid.enabled = false;
        }
        if overrides.disable_morphogens {
            v3.morphogens.enabled = false;
        }
    }
    for raw_switch in &overrides.ab_switches {
        apply_ab_switch(&mut cfg, raw_switch)?;
    }
    validate(cfg)
}

fn apply_ab_switch(cfg: &mut RunConfig, spec: &str) -> Result<(), CoreError> {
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
    if key == "hidden" {
        let h: u32 = val.parse().map_err(|_| bad("expected 4-aligned hidden width (e.g. 16, 24, 32)"))?;
        cfg.controller.hidden_widths = vec![h];
        return Ok(());
    }
    if key == "model" {
        cfg.model = val.to_owned();
        return Ok(());
    }
    if key == "max-eff" {
        let e: f64 = val.parse().map_err(|_| bad("expected float in (0, 1]"))?;
        cfg.chemistry.maximum_efficiency = e;
        return Ok(());
    }
    if key == "decay" {
        let d: f64 = val.parse().map_err(|_| bad("expected nonnegative float"))?;
        cfg.world.decay_per_second = d;
        return Ok(());
    }
    if key == "diffusion" {
        let d: f64 = val.parse().map_err(|_| bad("expected nonnegative float"))?;
        cfg.world.diffusion = d;
        return Ok(());
    }
    if key == "basal" {
        let b: f64 = val.parse().map_err(|_| bad("expected positive float"))?;
        cfg.costs.basal_energy_per_second = b;
        return Ok(());
    }
    let v3 = cfg.v3.get_or_insert_with(flife_core::v3::V3Config::default);
    match key {
        "fluid" => match val {
            "project" => {
                v3.fluid.enabled = true;
                if v3.fluid.projection_sweeps == 0 {
                    v3.fluid.projection_sweeps = 4;
                }
            }
            "damped" => {
                v3.fluid.enabled = true;
                v3.fluid.projection_sweeps = 0;
            }
            "off" => {
                v3.fluid.enabled = false;
            }
            _ => return Err(bad("expected `project`, `damped`, or `off`")),
        },
        "morphogens" => match val {
            "on" => v3.morphogens.enabled = true,
            "off" => v3.morphogens.enabled = false,
            _ => return Err(bad("expected `on` or `off`")),
        },
        "chemotaxis" => match val {
            "gated" => {
                if v3.control.morphogen_chemotaxis_gain <= 0.0 {
                    v3.control.morphogen_chemotaxis_gain = 2.0;
                }
            }
            "direct" => {
                v3.control.morphogen_chemotaxis_gain = 0.0;
            }
            _ => return Err(bad("expected `gated` or `direct`")),
        },
        "controller" => match val {
            "skip-recurrent" => {
                v3.control.skip_enabled = true;
                v3.control.recurrent_enabled = true;
            }
            "pure-recurrent" => {
                v3.control.skip_enabled = false;
                v3.control.recurrent_enabled = true;
            }
            "feedforward-skip" => {
                v3.control.skip_enabled = true;
                v3.control.recurrent_enabled = false;
            }
            "feedforward" => {
                v3.control.skip_enabled = false;
                v3.control.recurrent_enabled = false;
            }
            _ => {
                return Err(bad(
                    "expected `skip-recurrent`, `pure-recurrent`, `feedforward-skip`, or `feedforward`",
                ));
            }
        },
        "pressure" => match val {
            "linear" | "quadratic" | "cubic" => {
                v3.pressure.enabled = true;
                v3.pressure.eos_mode = val.to_owned();
            }
            "off" => {
                v3.pressure.enabled = false;
            }
            _ => return Err(bad("expected `linear`, `quadratic`, `cubic`, or `off`")),
        },
        "mutations" => match val {
            "correlated" => {
                v3.mutation.correlated_neuron_probability = 0.35;
                v3.mutation.correlated_channel_probability = 0.35;
                v3.mutation.skip_reflex_probability = 0.30;
            }
            "isotropic" => {
                v3.mutation.correlated_neuron_probability = 0.0;
                v3.mutation.correlated_channel_probability = 0.0;
                v3.mutation.skip_reflex_probability = 0.0;
            }
            _ => return Err(bad("expected `correlated` or `isotropic`")),
        },
        "division" => match val {
            "asymmetric" => {
                v3.control.oriented_budding = true;
                if v3.control.asymmetric_division_kick <= 0.0 {
                    v3.control.asymmetric_division_kick = 0.65;
                }
            }
            "symmetric" => {
                v3.control.oriented_budding = true;
                v3.control.asymmetric_division_kick = 0.0;
            }
            "isotropic-bud" => {
                v3.control.oriented_budding = false;
                v3.control.asymmetric_division_kick = 0.0;
            }
            _ => return Err(bad("expected `asymmetric`, `symmetric`, or `isotropic-bud`")),
        },
        "ambient" => match val {
            "biome-mosaic" | "bands" | "neutral" | "uniform-axis" => {
                v3.ambient.enabled = true;
                v3.ambient.chemical_mode = val.to_owned();
            }
            "off" => {
                v3.ambient.enabled = false;
            }
            _ => return Err(bad("expected `biome-mosaic`, `bands`, `neutral`, `uniform-axis`, or `off`")),
        },
        "layout" => match val {
            "open" | "border" | "grid" | "maze" => {
                v3.environment.layout = val.to_owned();
            }
            _ => return Err(bad("expected `open`, `border`, `grid`, or `maze`")),
        },
        "trophics" => match val {
            "lytic" => {
                v3.trophics.lysis_enabled = true;
            }
            "strict" => {
                v3.trophics.strict_trophics = true;
                v3.trophics.lysis_enabled = true;
                v3.trophics.lysis_mode = "symplectic".to_owned();
            }
            "symplectic" => {
                v3.trophics.lysis_enabled = true;
                v3.trophics.lysis_mode = "symplectic".to_owned();
            }
            "forward-kin" => {
                v3.trophics.lysis_enabled = true;
                v3.trophics.lysis_mode = "forward-kin".to_owned();
            }
            "legacy" => {
                v3.trophics.strict_trophics = false;
                v3.trophics.lysis_mode = "self-anti".to_owned();
            }
            "peaceful" => {
                v3.trophics.lysis_enabled = false;
            }
            "no-senescence" => {
                v3.trophics.senescence_scale_seconds = 0.0;
            }
            _ => {
                return Err(bad(
                    "expected `strict`, `symplectic`, `forward-kin`, `legacy`, `lytic`, `peaceful`, or `no-senescence`",
                ));
            }
        },
        "morph-sense" => match val {
            "weber-fechner" | "michaelis" => {
                v3.morphogens.sensing_mode = val.to_owned();
            }
            _ => return Err(bad("expected `weber-fechner` or `michaelis`")),
        },
        "shading" => match val {
            "on" => v3.ambient.canopy_shading = 0.75,
            "off" => v3.ambient.canopy_shading = 0.0,
            other => {
                let alpha: f64 = other
                    .parse()
                    .map_err(|_| bad("expected `on`, `off`, or a nonnegative float"))?;
                v3.ambient.canopy_shading = alpha;
            }
        },
        "junctions" => match val {
            "on" => v3.pressure.tight_junction_kappa = 1.25,
            "off" => v3.pressure.tight_junction_kappa = 0.0,
            other => {
                let k: f64 = other
                    .parse()
                    .map_err(|_| bad("expected `on`, `off`, or a nonnegative float"))?;
                v3.pressure.tight_junction_kappa = k;
            }
        },
        "fidelity" => match val {
            "clonal" => {
                v3.mutation.genome_mutation_probability = 0.10;
                v3.mutation.chemistry_mutation_probability = 0.025;
            }
            "tight" => {
                v3.mutation.genome_mutation_probability = 0.05;
                v3.mutation.chemistry_mutation_probability = 0.01;
            }
            "drift" => {
                v3.mutation.genome_mutation_probability = 1.0;
                v3.mutation.chemistry_mutation_probability = 1.0;
            }
            _ => return Err(bad("expected `clonal`, `tight`, or `drift`")),
        },
        "color" => match val {
            "species" | "epigenetic" | "lineage" => {
                v3.visual.color_mode = val.to_owned();
            }
            _ => return Err(bad("expected `species`, `epigenetic`, or `lineage`")),
        },
        "morph-gain" => {
            let g: f64 = val.parse().map_err(|_| bad("expected nonnegative float"))?;
            v3.control.morphogen_chemotaxis_gain = g;
        }
        "morph-cost" => {
            let c: f64 = val.parse().map_err(|_| bad("expected nonnegative float"))?;
            v3.morphogens.secretion_cost_per_unit = c;
        }
        "power" => {
            let p: f64 = val.parse().map_err(|_| bad("expected nonnegative float"))?;
            v3.ambient.power_per_area = p;
        }
        "purity" => {
            let p: f64 = val.parse().map_err(|_| bad("expected float in [0, 1]"))?;
            v3.ambient.chemical_purity = p;
        }
        "gravity" => {
            let g: f64 = val.parse().map_err(|_| bad("expected finite float"))?;
            v3.environment.gravity_y = g;
        }
        "cell-radius" => {
            let r: f64 = val.parse().map_err(|_| bad("expected positive float"))?;
            v3.visual.cell_radius_world_units = r;
        }
        "pressure-kappa" => {
            let k: f64 = val.parse().map_err(|_| bad("expected nonnegative float"))?;
            v3.pressure.stiffness_kappa = k;
        }
        "pressure-rest" => {
            let r: f64 = val.parse().map_err(|_| bad("expected nonnegative float"))?;
            v3.pressure.rest_density = r;
        }
        "pressure-gain" => {
            let g: f64 = val.parse().map_err(|_| bad("expected nonnegative float"))?;
            v3.pressure.force_gain = g;
        }
        "symp-waste" => {
            let w: f64 = val.parse().map_err(|_| bad("expected float in [0, 1]"))?;
            v3.trophics.symplectic_waste_fraction = w;
        }
        "world-scale" => {
            let s: f64 = val.parse().map_err(|_| bad("expected positive world side length"))?;
            cfg.world.width = s;
            cfg.world.height = s;
        }
        _ => {
            return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                path: "--ab".to_owned(),
                problem: format!(
                    "unrecognized A/B module key `{key}` (supported: fluid, morphogens, morph-sense, morph-gain, morph-cost, chemotaxis, controller, pressure, pressure-kappa, pressure-rest, pressure-gain, junctions, mutations, fidelity, division, ambient, shading, power, purity, layout, gravity, trophics, symp-waste, color, cell-radius, max-eff, decay, diffusion, basal, world-scale, hidden, model)"
                ),
            }]));
        }
    }
    Ok(())
}

/// Initialize a `V3World` from a preset + overrides and write a SHA-256 sealed
/// Checkpoint v4 to `out_ckpt` (for persistence or GPU handoff to Metal/CUDA).
///
/// # Errors
/// [`CoreError`] on config/world/IO failure.
pub fn init_v3_checkpoint(
    preset: &Path,
    out_ckpt: &Path,
    overrides: &V3InitOverrides,
) -> Result<(u32, String), CoreError> {
    let config = load_v3_config(preset, overrides)?;
    let world = V3World::new(config)?;
    let bytes = world.encode_checkpoint_v4();
    if let Some(parent) = out_ckpt.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| io_err("create output dir", parent, &e))?;
    }
    std::fs::write(out_ckpt, &bytes).map_err(|e| io_err("write checkpoint v4", out_ckpt, &e))?;
    Ok((world.organisms().len() as u32, world.state_digest().to_string()))
}

/// Run the Reference CPU `V3World` for `ticks`, streaming NDJSON reports to `emit`,
/// optionally saving a Checkpoint v4 and Voronoi cellular PNG frames along the way.
///
/// # Errors
/// [`CoreError`] on simulation, invariant, or IO failure.
#[expect(
    clippy::too_many_arguments,
    reason = "CLI driver exposes explicit output and render controls cleanly"
)]
pub fn run_v3_cpu(
    preset_or_ckpt: &Path,
    overrides: &V3InitOverrides,
    ticks: u64,
    report_every: u64,
    out_ckpt: Option<&Path>,
    epoch_dir: Option<&Path>,
    render_dir: Option<&Path>,
    render_every: u64,
    camera: &V3CameraStyle,
    mut emit: impl FnMut(&V3RunRecord),
) -> Result<String, CoreError> {
    let mut world = load_world_or_ckpt(preset_or_ckpt, overrides)?;
    if let Some(dir) = epoch_dir {
        std::fs::create_dir_all(dir).map_err(|e| io_err("create epoch dir", dir, &e))?;
        let ep = V3RenderEpoch::from_world(&world);
        std::fs::write(
            dir.join(format!("epoch_{:06}.v3epoch", world.tick().get())),
            ep.encode_bytes(),
        )
        .map_err(|e| io_err("write v3epoch", dir, &e))?;
    }
    if let Some(dir) = render_dir {
        std::fs::create_dir_all(dir).map_err(|e| io_err("create render dir", dir, &e))?;
        write_epoch_png(&V3RenderEpoch::from_world(&world), camera, &dir.join(format!("frame_{:06}.png", world.tick().get())))?;
    }

    let every = report_every.max(1);
    let r_every = render_every.max(1);
    let mut win_start = Instant::now();
    let mut win_ticks = 0_u64;
    let mut win_births = 0_u64;
    let mut win_deaths = 0_u64;

    for step_idx in 1..=ticks {
        let rep = world.step()?;
        win_ticks += 1;
        win_births += u64::from(rep.births);
        win_deaths += u64::from(rep.deaths);

        if step_idx % every == 0 || step_idx == ticks {
            let secs = win_start.elapsed().as_secs_f64().max(1e-9);
            let rec = V3RunRecord {
                schema: "frankenlife.v3.run.v1",
                tick: rep.tick.get(),
                population: rep.population,
                births_window: win_births,
                deaths_window: win_deaths,
                ticks_per_second: (win_ticks as f64) / secs,
                field_energy: rep.field.energy_total,
                organism_energy: rep.closure.closing().organisms(),
                ledger_residual: Some(rep.closure.residual()),
                signaling_flow: rep.closure.flow(Flow::Signaling),
                rms_vorticity: rep.fluid.rms_vorticity,
                total_morphogen_mass: rep.total_morphogen_mass,
                distinct_lineages: rep.distinct_lineages,
                epigenetic_variance: rep.epigenetic_variance,
            };
            emit(&rec);
            win_start = Instant::now();
            win_ticks = 0;
            win_births = 0;
            win_deaths = 0;
        }

        let want_epoch = epoch_dir.is_some() && (step_idx % r_every == 0 || step_idx == ticks);
        let want_png = render_dir.is_some() && (step_idx % r_every == 0 || step_idx == ticks);
        if want_epoch || want_png {
            let epoch = V3RenderEpoch::from_world(&world);
            if let Some(dir) = epoch_dir
                && want_epoch
            {
                std::fs::write(
                    dir.join(format!("epoch_{:06}.v3epoch", rep.tick.get())),
                    epoch.encode_bytes(),
                )
                .map_err(|e| io_err("write v3epoch", dir, &e))?;
            }
            if let Some(dir) = render_dir
                && want_png
            {
                let path = dir.join(format!("frame_{:06}.png", rep.tick.get()));
                write_epoch_png(&epoch, camera, &path)?;
            }
        }
    }

    if let Some(out) = out_ckpt {
        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| io_err("create ckpt dir", parent, &e))?;
        }
        std::fs::write(out, world.encode_checkpoint_v4())
            .map_err(|e| io_err("write checkpoint v4", out, &e))?;
    }

    Ok(world.state_digest().to_string())
}

/// Download a full Metal V3 state snapshot back into a CPU [`V3World`] for Checkpoint v4 persistence.
///
/// # Errors
/// Returns [`CoreError`] on Metal readback or state restoration failure.
pub fn v3_metal_to_world(
    engine: &MetalV3Engine,
    validated: ValidatedConfig,
) -> Result<V3World, CoreError> {
    let mut world = V3World::new(validated)?;
    let snap = engine.download_snapshot()?;
    let shape = world.controller_shape();
    let orgs = snap
        .organisms
        .into_iter()
        .map(|o| V3Organism {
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
            genome: V3Genome {
                shape,
                weights_f16: o.weights_f16,
                affinity: o.affinity,
                epigenetic_kick_dir: o.epigenetic_kick_dir,
            },
        })
        .collect();
    world.restore_from_backend_snapshot(snap.tick, snap.next_organism_id, &snap.field, orgs)?;
    Ok(world)
}

fn metal_render_to_epoch(
    world: &V3World,
    snap: &V3MetalRenderSnapshot,
) -> V3RenderEpoch {
    let cfg = world.config().config();
    let gx = cfg.world.grid_width;
    let gy = cfg.world.grid_height;
    let cell_n = (gx as usize) * (gy as usize);
    let e_scale = cfg.sensors.internal_energy_scale.max(1e-6);
    let mut cells = Vec::with_capacity(snap.organisms.len());
    for org in &snap.organisms {
        let aff = [
            f64::from(org.affinity[0]),
            f64::from(org.affinity[1]),
            f64::from(org.affinity[2]),
            f64::from(org.affinity[3]),
            f64::from(org.affinity[4]),
            f64::from(org.affinity[5]),
            f64::from(org.affinity[6]),
            f64::from(org.affinity[7]),
        ];
        let e = f64::from(org.energy).max(0.0);
        let e_norm = (e / (e + e_scale)).clamp(0.0, 1.0) as f32;
        let lineage_slot = (org.lineage % 65_535) as u16;
        let rgb = flife_render::v3_projection::v3_organism_rgb(
            &aff,
            &org.recurrent_state,
            e_norm,
            lineage_slot,
            world.v3_config().visual.color_mode.as_str(),
        );
        cells.push(V3RenderCell {
            x: org.position[0],
            y: org.position[1],
            heading: org.heading,
            energy_norm: e_norm,
            rgb,
            h0: org.recurrent_state[0],
            lineage_slot,
        });
    }
    let plane = |p: usize| snap.field[p * cell_n..(p + 1) * cell_n].to_vec();
    V3RenderEpoch {
        tick: snap.tick,
        world_width: cfg.world.width,
        world_height: cfg.world.height,
        grid_width: gx,
        grid_height: gy,
        cell_radius: world.v3_config().visual.cell_radius_world_units as f32,
        cells,
        energy: plane(0),
        barrier: plane(20),
        pressure: snap.pressure.clone(),
        vorticity: snap.vorticity.clone(),
        fluid_ux: plane(18),
        fluid_uy: plane(19),
        morphogen_octaves: [plane(9), plane(11), plane(13), plane(15)],
    }
}

/// Run `field-ecology-v3` on the 100% GPU-resident Apple Silicon Metal engine (`V3-09`).
///
/// Streams NDJSON progress records, optional compact `.v3epoch` files, optional
/// Voronoi cellular PNG frames, and an optional SHA-256 sealed Checkpoint v4.
///
/// # Errors
/// [`CoreError::MissingCapability`] on non-Metal hosts, or [`CoreError`] on IO/config failure.
#[expect(
    clippy::too_many_arguments,
    reason = "CLI driver exposes explicit output, epoch, and render controls cleanly"
)]
pub fn run_v3_metal(
    preset_or_ckpt: &Path,
    overrides: &V3InitOverrides,
    ticks: u64,
    report_every: u64,
    out_ckpt: Option<&Path>,
    epoch_dir: Option<&Path>,
    render_dir: Option<&Path>,
    render_every: u64,
    camera: &V3CameraStyle,
    mut emit: impl FnMut(&V3RunRecord),
) -> Result<String, CoreError> {
    let mut world = load_world_or_ckpt(preset_or_ckpt, overrides)?;
    let init_orgs: Vec<V3MetalOrganism> = world
        .organisms()
        .iter()
        .map(|o| V3MetalOrganism {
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
            affinity: o.genome.affinity,
            epigenetic_kick_dir: o.genome.epigenetic_kick_dir,
            weights_f16: o.genome.weights_f16.clone(),
        })
        .collect();
    let init_field = world.field().as_slice().to_vec();
    let mut engine = MetalV3Engine::new(
        world.config().clone(),
        world.tick().get(),
        world.next_organism_id_value(),
        &init_field,
        &init_orgs,
    )?;

    if let Some(dir) = epoch_dir {
        std::fs::create_dir_all(dir).map_err(|e| io_err("create epoch dir", dir, &e))?;
        let ep = V3RenderEpoch::from_world(&world);
        std::fs::write(
            dir.join(format!("epoch_{:06}.v3epoch", world.tick().get())),
            ep.encode_bytes(),
        )
        .map_err(|e| io_err("write v3epoch", dir, &e))?;
    }
    if let Some(dir) = render_dir {
        std::fs::create_dir_all(dir).map_err(|e| io_err("create render dir", dir, &e))?;
        write_epoch_png(
            &V3RenderEpoch::from_world(&world),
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
            let sum = engine.read_summary()?;
            let rec = V3RunRecord {
                schema: "frankenlife.v3.run.v1",
                tick: sum.tick,
                population: sum.population,
                births_window: sum.births_window,
                deaths_window: sum.deaths_window,
                ticks_per_second: (win_ticks as f64) / secs,
                field_energy: sum.field_energy,
                organism_energy: sum.organism_energy,
                ledger_residual: None,
                signaling_flow: sum.signaling_window,
                rms_vorticity: sum.rms_vorticity,
                total_morphogen_mass: sum.total_morphogen_mass,
                distinct_lineages: sum.distinct_lineages,
                epigenetic_variance: sum.epigenetic_variance,
            };
            emit(&rec);
            win_start = Instant::now();
            win_ticks = 0;
        }

        let want_epoch = epoch_dir.is_some() && (step_idx % r_every == 0 || step_idx == ticks);
        let want_png = render_dir.is_some() && (step_idx % r_every == 0 || step_idx == ticks);
        if want_epoch || want_png {
            let r_snap = engine.download_render_snapshot()?;
            let ep = metal_render_to_epoch(&world, &r_snap);
            if let Some(dir) = epoch_dir
                && want_epoch
            {
                std::fs::write(
                    dir.join(format!("epoch_{:06}.v3epoch", ep.tick)),
                    ep.encode_bytes(),
                )
                .map_err(|e| io_err("write v3epoch", dir, &e))?;
            }
            if let Some(dir) = render_dir
                && want_png
            {
                write_epoch_png(&ep, camera, &dir.join(format!("frame_{:06}.png", ep.tick)))?;
            }
        }
    }

    if let Some(out) = out_ckpt {
        let snap = engine.download_snapshot()?;
        let shape = world.controller_shape();
        let orgs = snap
            .organisms
            .into_iter()
            .map(|o| V3Organism {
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
                genome: V3Genome {
                    shape,
                    weights_f16: o.weights_f16,
                    affinity: o.affinity,
                    epigenetic_kick_dir: o.epigenetic_kick_dir,
                },
            })
            .collect();
        world.restore_from_backend_snapshot(snap.tick, snap.next_organism_id, &snap.field, orgs)?;
        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| io_err("create ckpt dir", parent, &e))?;
        }
        std::fs::write(out, world.encode_checkpoint_v4())
            .map_err(|e| io_err("write checkpoint v4", out, &e))?;
        Ok(world.state_digest().to_string())
    } else {
        Ok(format!("metal-tick-{}", engine.tick()))
    }
}

fn load_world_or_ckpt(path: &Path, overrides: &V3InitOverrides) -> Result<V3World, CoreError> {
    let raw = std::fs::read(path).map_err(|e| io_err("read input", path, &e))?;
    if raw.len() >= 8 && raw[..8] == flife_engine::v3_world::V3_CHECKPOINT_MAGIC {
        if !overrides.is_empty() {
            return Err(CoreError::IncompatibleCheckpoint {
                reason: "founding overrides (--ab/--seed/--pop/--max-pop/--grid/--layout/--model/--no-fluid/--no-morphogens) \
                         are refused when resuming a sealed Checkpoint v4 (INV-14)"
                    .to_owned(),
            });
        }
        V3World::decode_checkpoint_v4(&raw)
    } else {
        let cfg = load_v3_config(path, overrides)?;
        V3World::new(cfg)
    }
}

/// Load a [`V3RenderEpoch`] from either a binary `.v3epoch` packet OR a sealed Checkpoint v4.
///
/// # Errors
/// [`CoreError`] if file cannot be read or decoded.
pub fn load_v3_epoch_or_ckpt(path: &Path) -> Result<V3RenderEpoch, CoreError> {
    let raw = std::fs::read(path).map_err(|e| io_err("read epoch/checkpoint", path, &e))?;
    if raw.len() >= 8 && raw[..8] == V3_EPOCH_MAGIC {
        V3RenderEpoch::decode_bytes(&raw)
    } else {
        let world = V3World::decode_checkpoint_v4(&raw)?;
        Ok(V3RenderEpoch::from_world(&world))
    }
}

/// Render a [`V3RenderEpoch`] into a PNG file at `out_png` via FrankenManim's
/// pure Voronoi cellular renderer (`INV-09`).
///
/// # Errors
/// [`CoreError`] on IO failure.
pub fn write_epoch_png(
    epoch: &V3RenderEpoch,
    camera: &V3CameraStyle,
    out_png: &Path,
) -> Result<(), CoreError> {
    let rgba = render_v3_rgba8(epoch, camera);
    let png = fmn_codec::png::encode_rgba8(camera.width, camera.height, &rgba, CompressionLevel::Fast);
    if let Some(parent) = out_png.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| io_err("create png dir", parent, &e))?;
    }
    std::fs::write(out_png, png).map_err(|e| io_err("write png", out_png, &e))
}

/// Per-frame record written by [`batch_render_v3_epochs_with_camera`] when requested.
#[derive(Debug, Clone, Serialize)]
pub struct V3BatchFrameRecord {
    /// Zero-based sequential output frame index.
    pub frame: usize,
    /// Committed simulation tick of this epoch.
    pub tick: u64,
    /// Live organism count at this tick.
    pub live: u32,
    /// Camera center in world coordinates (`[x, y]`).
    pub center: [f64; 2],
    /// Camera zoom factor (`1.0` = whole world).
    pub zoom: f64,
}

/// Batch-render every `.v3epoch` or `.v4` file in `in_dir` (sorted by trailing
/// numeric tick, then filename) into PNGs in `out_dir`, optionally encoding an MP4 via `ffmpeg`.
///
/// # Errors
/// [`CoreError`] on decode, IO, or `ffmpeg` failure.
pub fn batch_render_v3_epochs(
    in_dir: &Path,
    out_dir: &Path,
    camera: &V3CameraStyle,
    video_out: Option<&Path>,
    fps: u32,
) -> Result<usize, CoreError> {
    let records = batch_render_v3_epochs_with_camera(
        in_dir,
        out_dir,
        camera,
        None,
        video_out,
        fps,
        0,
        None,
    )?;
    Ok(records.len())
}

/// Parallel camera-keyframed batch renderer for `.v3epoch` / Checkpoint v4 sequences.
///
/// Evaluates `camera_path` (when provided) at each frame's committed tick with
/// smoothstep easing, renders frames concurrently across `threads` OS workers
/// (pure `INV-09` read-only presentation), optionally writes per-frame JSON
/// metadata to `frames_json`, and optionally encodes an MP4 to `video_out`.
///
/// # Errors
/// [`CoreError`] on decode, IO, thread, or `ffmpeg` failure.
#[allow(clippy::too_many_arguments)]
pub fn batch_render_v3_epochs_with_camera(
    in_dir: &Path,
    out_dir: &Path,
    base_camera: &V3CameraStyle,
    camera_path: Option<&crate::camera::CameraPath>,
    video_out: Option<&Path>,
    fps: u32,
    threads: usize,
    frames_json: Option<&Path>,
) -> Result<Vec<V3BatchFrameRecord>, CoreError> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(in_dir)
        .map_err(|e| io_err("read epoch dir", in_dir, &e))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| ext == "v3epoch" || ext == "v4")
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
    let results: std::sync::Mutex<Vec<Option<V3BatchFrameRecord>>> =
        std::sync::Mutex::new(vec![None; n_files]);
    let first_err: std::sync::Mutex<Option<CoreError>> = std::sync::Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    if first_err.lock().ok().is_some_and(|g| g.is_some()) {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= n_files {
                        break;
                    }
                    let path = &files[idx];
                    let step_res: Result<V3BatchFrameRecord, CoreError> = (|| {
                        let epoch = load_v3_epoch_or_ckpt(path)?;
                        let mut cam = *base_camera;
                        let (center, zoom) = if let Some(cpath) = camera_path {
                            let view = cpath.at(epoch.tick, [epoch.world_width, epoch.world_height]);
                            cam.center = Some(view.center);
                            cam.zoom = view.zoom;
                            (view.center, view.zoom)
                        } else {
                            let c = cam.center.unwrap_or([
                                epoch.world_width * 0.5,
                                epoch.world_height * 0.5,
                            ]);
                            (c, cam.zoom)
                        };
                        let out_png = out_dir.join(format!("frame_{idx:06}.png"));
                        write_epoch_png(&epoch, &cam, &out_png)?;
                        Ok(V3BatchFrameRecord {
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
                        Err(err) => {
                            if let Ok(mut guard) = first_err.lock()
                                && guard.is_none()
                            {
                                *guard = Some(err);
                            }
                            break;
                        }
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

    let records: Vec<V3BatchFrameRecord> = results
        .into_inner()
        .map_err(|_| {
            CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                path: out_dir.display().to_string(),
                problem: "failed to collect rendered frame metadata: mutex poisoned".to_owned(),
            }])
        })?
        .into_iter()
        .flatten()
        .collect();

    if let Some(json_path) = frames_json {
        if let Some(parent) = json_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| io_err("create json dir", parent, &e))?;
        }
        let body = serde_json::to_string_pretty(&records).map_err(|e| {
            CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                path: json_path.display().to_string(),
                problem: format!("failed to serialize frame records: {e}"),
            }])
        })?;
        std::fs::write(json_path, body).map_err(|e| io_err("write frames json", json_path, &e))?;
    }

    if let Some(mp4) = video_out
        && !files.is_empty()
    {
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
                &mp4.to_string_lossy(),
            ])
            .status()
            .map_err(|e| CoreError::MissingCapability {
                capability: format!("ffmpeg video encoder unavailable: {e}"),
            })?;
        if !status.success() {
            return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                path: mp4.display().to_string(),
                problem: format!("ffmpeg exited with status {status}"),
            }]));
        }
    }

    Ok(records)
}

/// Compare two Checkpoint v4 files (e.g., Reference CPU vs Metal or Dual-4090 CUDA)
/// and report field, organism, energy, and fluid parity (`Gate G4`).
///
/// # Errors
/// [`CoreError`] if either checkpoint fails seal verification or dimensions differ.
pub fn compare_v3_checkpoints(path_a: &Path, path_b: &Path) -> Result<V3ParityReport, CoreError> {
    let raw_a = std::fs::read(path_a).map_err(|e| io_err("read checkpoint A", path_a, &e))?;
    let raw_b = std::fs::read(path_b).map_err(|e| io_err("read checkpoint B", path_b, &e))?;
    let a = V3World::decode_checkpoint_v4(&raw_a)?;
    let b = V3World::decode_checkpoint_v4(&raw_b)?;

    let ga = a.field().grid();
    let gb = b.field().grid();
    if ga.cells_x() != gb.cells_x() || ga.cells_y() != gb.cells_y() {
        return Err(CoreError::LayoutMismatch {
            buffer: "v3 checkpoint parity grids",
            detail: format!(
                "grid A is {}x{} but grid B is {}x{}",
                ga.cells_x(),
                ga.cells_y(),
                gb.cells_x(),
                gb.cells_y()
            ),
        });
    }

    let fe_a = a.field().conserved_energy_total();
    let fe_b = b.field().conserved_energy_total();
    let oe_a: f64 = a.organisms().iter().map(|o| o.energy).sum();
    let oe_b: f64 = b.organisms().iter().map(|o| o.energy).sum();
    let tot_a = fe_a + oe_a;
    let tot_b = fe_b + oe_b;

    let mut max_cell_diff = 0.0_f64;
    for (&ea, &eb) in a.field().energy().iter().zip(b.field().energy().iter()) {
        max_cell_diff = max_cell_diff.max((f64::from(ea) - f64::from(eb)).abs());
    }
    let mut fluid_sq = 0.0_f64;
    let cells = a.field().cell_count().min(b.field().cell_count()).max(1);
    for i in 0..cells {
        let dux = f64::from(a.field().fluid_ux()[i] - b.field().fluid_ux()[i]);
        let duy = f64::from(a.field().fluid_uy()[i] - b.field().fluid_uy()[i]);
        fluid_sq += dux * dux + duy * duy;
    }

    let dig_a = a.state_digest();
    let dig_b = b.state_digest();
    Ok(V3ParityReport {
        schema: "frankenlife.v3.parity.v1",
        tick_a: a.tick().get(),
        tick_b: b.tick().get(),
        pop_a: a.organisms().len(),
        pop_b: b.organisms().len(),
        field_energy_a: fe_a,
        field_energy_b: fe_b,
        field_energy_rel_diff: (fe_a - fe_b).abs() / fe_a.abs().max(1e-12),
        org_energy_a: oe_a,
        org_energy_b: oe_b,
        total_energy_rel_diff: (tot_a - tot_b).abs() / tot_a.abs().max(1e-12),
        max_cell_energy_diff: max_cell_diff,
        rms_fluid_diff: (fluid_sq / (cells as f64)).sqrt(),
        digest_a: dig_a.to_string(),
        digest_b: dig_b.to_string(),
        bit_exact: dig_a == dig_b,
    })
}

/// Supervise the native Ada Lovelace CUDA engine binary (`cuda/flife_cuda_v3`)
/// through a 100% safe Rust boundary (`#![forbid(unsafe_code)]`, `V3-10`).
///
/// Refuses explicitly with [`CoreError::MissingCapability`] if the compiled CUDA
/// binary is absent on this host (plan §18.5: never placeholder success!).
///
/// # Errors
/// [`CoreError::MissingCapability`] if CUDA binary unavailable, or error on non-zero exit.
#[expect(
    clippy::too_many_arguments,
    reason = "CLI CUDA runner forwards explicit hardware, tick, and output paths"
)]
pub fn run_v3_cuda_worker(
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
                "CUDA v3 worker `{}` not found on this host (build with `make -C cuda` on a CUDA-capable host such as trj)",
                cuda_bin.display()
            ),
        });
    }
    let mut cmd = ProcessCommand::new(cuda_bin);
    cmd.args([
        "--in-ckpt",
        &in_ckpt.to_string_lossy(),
        "--ticks",
        &ticks.to_string(),
        "--report-every",
        &report_every.to_string(),
        "--device",
        &device.to_string(),
    ]);
    if dual_gpu {
        cmd.arg("--dual-gpu");
    }
    if let Some(out) = out_ckpt {
        cmd.args(["--out-ckpt", &out.to_string_lossy()]);
    }
    if let Some(rdir) = render_dir {
        cmd.args([
            "--render-dir",
            &rdir.to_string_lossy(),
            "--render-every",
            &render_every.to_string(),
        ]);
    }
    let status = cmd.status().map_err(|e| CoreError::MissingCapability {
        capability: format!("failed to launch CUDA v3 worker: {e}"),
    })?;
    if !status.success() {
        return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
            path: cuda_bin.display().to_string(),
            problem: format!("CUDA v3 worker exited with status {status}"),
        }]));
    }
    Ok(())
}

/// Parse `"X,Y"` camera center string cleanly.
///
/// # Errors
/// [`CoreError::InvalidConfig`] on malformed coordinates.
pub fn parse_center_xy(s: &str) -> Result<[f64; 2], CoreError> {
    let Some((xs, ys)) = s.split_once(',') else {
        return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
            path: "--center".to_owned(),
            problem: format!("expected `X,Y`, got `{s}`"),
        }]));
    };
    let x: f64 = xs.trim().parse().map_err(|_| {
        CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
            path: "--center".to_owned(),
            problem: format!("invalid x coordinate `{xs}`"),
        }])
    })?;
    let y: f64 = ys.trim().parse().map_err(|_| {
        CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
            path: "--center".to_owned(),
            problem: format!("invalid y coordinate `{ys}`"),
        }])
    })?;
    Ok([x, y])
}

/// Parse a `V3RenderStyle` name or return a clear validation error.
///
/// # Errors
/// [`CoreError::InvalidConfig`] on unrecognized style.
pub fn parse_v3_style(s: &str) -> Result<V3RenderStyle, CoreError> {
    V3RenderStyle::from_name(s).ok_or_else(|| {
        CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
            path: "--style".to_owned(),
            problem: format!(
                "expected cellular, spheres, points, raw-energy, morphogen-0..3, pressure, vorticity, or protease; got `{s}`"
            ),
        }])
    })
}
