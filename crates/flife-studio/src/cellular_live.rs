//! Live interactive Metal/CPU Studio viewport for `field-ecology-v4` and
//! `field-ecology-v3` worlds (`INV-09`, `INV-10`, `#![forbid(unsafe_code)]`).
//!
//! Architecture:
//! - A dedicated simulation worker thread exclusively owns the live engine
//!   (`MetalV4Engine`, `V4World`, `MetalV3Engine`, or `V3World`). Presentation
//!   never executes simulation physics inside a frame callback (`AGENTS.md`).
//! - At display cadence, the main thread requests a lightweight read-only
//!   snapshot (`CellularSnapshot` — zero neural weight readback, `INV-09`) and
//!   lowers it onto FrankenManim's native Metal 3D pipeline (`DotCloudDraw` +
//!   toroidal cell-centered field `SurfaceDraw` + `HudFont` vector overlay),
//!   presenting directly to `CAMetalLayer` (`NativePreviewRenderer`) or
//!   rendering offscreen (`MetalRenderer::render_three_d_rgba8`) for automated
//!   verification.
//! - Live interactive controls:
//!   - `Space`: run / pause
//!   - `.` or `→`: advance one committed tick while paused
//!   - Scroll wheel: zoom about pointer (`1x..=150x`)
//!   - Primary drag: pan seamlessly across the torus
//!   - `0`: reset camera to full world (`1x`)
//!   - `1` / `2` / `3` / `4`: organism coloring — Expressed `c_eff` (V4 clonal
//!     tissue differentiation) / Genome `c_base` / Founding lineage / Trophic
//!     armor-vs-bite (V4)
//!   - `R`: cycle particle look (`sphere` / `glow` / `raw`)
//!   - `C`: cycle scientific field underlay (`barriers` / `energy` / `morphogens`
//!     on V4; adds `vorticity` and `pressure` on V3)
//!   - `F`: toggle field underlay on/off (barriers remain visible)
//!   - `Esc` / `⌘W`: close cleanly and emit `frankenlife.studio.cellular.v1` `end`.

#![forbid(unsafe_code)]

use std::io::Write;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use flife_backend_metal::ControllerChoice;
use flife_backend_metal::v3::{MetalV3Engine, V3MetalOrganism};
use flife_backend_metal::v4::MetalV4Engine;
use flife_backend_metal::v7::{V7MetalOrganism, V7MetalWorld};
use flife_cli::v3_cli::{V3InitOverrides, load_v3_config};
use flife_cli::v4_cli::{V4InitOverrides, load_v4_config, v4_world_to_metal_orgs};
use flife_cli::v7_cli::{V7InitOverrides, load_v7_world};
use flife_core::{CoreError, RunConfig};
use flife_engine::v3_world::{V3_CHECKPOINT_MAGIC, V3World};
use flife_engine::v4_world::{V4_CHECKPOINT_MAGIC, V4World};
use flife_engine::v7_world::{V7_FILE_MAGIC, V7World};
use flife_field::v7::{V7_PLANE_E_AMB, V7_PLANE_E_ORG, V7_PLANE_SCENT0};
use flife_manim::{
    BLOOM_SIGMA_POINTS, DOT_RADIUS_MIN_POINTS, HALO_ALPHA, HUD_PLATE_COLOR, HUD_PLATE_OPACITY,
    HUD_TEXT_POINTS, HudFont, Look, SPHERE_SHADING, Viewport, dot_radius_with, halo_factor,
    hud_glyphs, hud_plate,
};
use flife_render::v3_projection::v3_organism_rgb;
use flife_render::v4_projection::v4_organism_rgb;
use fmn_core::color::LinearRgba;
use fmn_render::metal::{
    InputEvent, LogicalPoint, MetalRenderer, NativePreviewRenderer, PixelDensity, PointerButton,
    PresentationState,
};
use fmn_render::{
    BLOOM_SIGMA_MAX_PIXELS, Bloom, CloudDot, DotCloudDraw, SurfaceDraw, SurfaceMesh, SurfaceVertex,
    Texture, ThreeDDraw, ThreeDJob, ThreeDPreparationLimits, Tiling,
};
use serde::Serialize;

use crate::{
    CLICK_SLOP_POINTS, KEY_C, KEY_DIGITS, KEY_ESCAPE, KEY_F, KEY_PERIOD, KEY_R, KEY_RIGHT,
    KEY_SPACE, KEY_W, KEY_ZERO, Surface, scroll_zoom,
};

/// Schema name for live V4/V3 cellular Studio NDJSON records.
pub const CELLULAR_STUDIO_SCHEMA: &str = "frankenlife.studio.cellular.v1";

/// Detected cellular simulation input kind (`v7`, `v4`, or `v3`, preset TOML or sealed checkpoint).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellularKind {
    /// `field-ecology-v7*` preset TOML.
    V7Config,
    /// Sealed `FLV7FILE` Checkpoint v9.
    V7Checkpoint,
    /// `field-ecology-v4*` preset TOML.
    V4Config,
    /// Sealed `FLV4CK06` Checkpoint v6.
    V4Checkpoint,
    /// `field-ecology-v3*` preset TOML.
    V3Config,
    /// Sealed `FLV3CKPT` Checkpoint v4.
    V3Checkpoint,
}

impl CellularKind {
    /// Whether this session uses 4-channel expressed/genome/trophic coloring (`v7` or `v4`).
    #[must_use]
    pub const fn is_v4(self) -> bool {
        matches!(
            self,
            Self::V7Config | Self::V7Checkpoint | Self::V4Config | Self::V4Checkpoint
        )
    }

    /// Whether this input is a sealed checkpoint (`INV-14` refuses founding overrides).
    #[must_use]
    pub const fn is_checkpoint(self) -> bool {
        matches!(
            self,
            Self::V7Checkpoint | Self::V4Checkpoint | Self::V3Checkpoint
        )
    }
}

/// Inspect `path` and report whether it is a `field-ecology-v7*`, `v4*`, or `v3*`
/// preset or sealed checkpoint. Returns `Ok(None)` for `v1` / `v2` configs.
///
/// # Errors
/// [`CoreError::StorageFailed`] if `path` cannot be read.
pub fn detect_cellular_input(path: &Path) -> Result<Option<CellularKind>, CoreError> {
    let raw = std::fs::read(path).map_err(|error| CoreError::StorageFailed {
        operation: "read studio input",
        path: path.display().to_string(),
        reason: error.to_string(),
    })?;
    if raw.len() >= 8 {
        if raw[..8] == V7_FILE_MAGIC {
            return Ok(Some(CellularKind::V7Checkpoint));
        }
        if raw[..8] == V4_CHECKPOINT_MAGIC {
            return Ok(Some(CellularKind::V4Checkpoint));
        }
        if raw[..8] == V3_CHECKPOINT_MAGIC {
            return Ok(Some(CellularKind::V3Checkpoint));
        }
    }
    let Ok(text) = std::str::from_utf8(&raw) else {
        return Ok(None);
    };
    let Ok(cfg) = RunConfig::from_toml(text) else {
        return Ok(None);
    };
    if cfg.model.starts_with("field-ecology-v7") {
        Ok(Some(CellularKind::V7Config))
    } else if cfg.model.starts_with("field-ecology-v4") {
        Ok(Some(CellularKind::V4Config))
    } else if cfg.model.starts_with("field-ecology-v3") {
        Ok(Some(CellularKind::V3Config))
    } else {
        Ok(None)
    }
}

/// Organism coloring mode (pure `INV-09`; instant toggle while paused!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellularColorMode {
    /// V4 expressed epigenetic chemistry `c_eff(h)` (or V3 genetic species affinity).
    Expressed,
    /// V4 inherited genetic baseline `c_base` (proves clonal differentiation vs `Expressed`).
    Genome,
    /// Golden-angle categorical founding lineage palette.
    Lineage,
    /// V4 physiological trophic guild map (emerald autotroph / cyan armored wall / crimson predator).
    Trophic,
}

impl CellularColorMode {
    /// Stable short label for HUD & NDJSON records.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Expressed => "expressed",
            Self::Genome => "genome",
            Self::Lineage => "lineage",
            Self::Trophic => "trophic",
        }
    }
}

/// Background scientific field visualization layer (pure `INV-09`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellularFieldLayer {
    /// Pitch-black obsidian void with crisp static barrier walls only.
    BarriersOnly,
    /// V4 short-range extracellular protease enzyme `L` (`Plane 17`).
    Protease,
    /// Conserved ecological energy `e`.
    Energy,
    /// Diverging fluid vorticity `omega = d_x u_y - d_y u_x`.
    Vorticity,
    /// Steric pressure `P(rho)`.
    Pressure,
    /// Multi-octave morphogen plumes (`s_0, s_2, s_4`).
    Morphogens,
}

impl CellularFieldLayer {
    /// Stable short label for HUD & NDJSON records.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::BarriersOnly => "barriers",
            Self::Protease => "protease",
            Self::Energy => "energy",
            Self::Vorticity => "vorticity",
            Self::Pressure => "pressure",
            Self::Morphogens => "morphogens",
        }
    }

    /// Cycle to the next diagnostic field layer available on the active model
    /// (`barriers -> energy -> morphogens` on V4; full fluid/pressure stack on V3).
    #[must_use]
    pub const fn next(self, is_v4: bool) -> Self {
        if is_v4 {
            match self {
                Self::BarriersOnly => Self::Energy,
                Self::Energy => Self::Morphogens,
                Self::Morphogens | Self::Protease | Self::Vorticity | Self::Pressure => {
                    Self::BarriersOnly
                }
            }
        } else {
            match self {
                Self::BarriersOnly | Self::Protease => Self::Energy,
                Self::Energy => Self::Vorticity,
                Self::Vorticity => Self::Pressure,
                Self::Pressure => Self::Morphogens,
                Self::Morphogens => Self::BarriersOnly,
            }
        }
    }
}

/// Opening options for [`run_cellular_studio`].
#[derive(Debug, Clone)]
pub struct CellularStudioOptions {
    /// Window / surface content size in logical points (`None` = `[presentation]` or `1024x1024`).
    pub size: Option<[u32; 2]>,
    /// Allow user window resizing.
    pub resizable: bool,
    /// Start stepping immediately on open (`Space` toggles run/pause).
    pub run_on_open: bool,
    /// Execution backend selection (`Auto`/`Metal` prefers GPU-resident Metal; `Cpu` forces reference).
    pub controllers: ControllerChoice,
    /// Initial particle look (`Sphere`, `Glow`, or `Raw`).
    pub look: Look,
    /// Native macOS window or offscreen Metal surface.
    pub surface: Surface,
    /// Duration to run when `surface` is [`Surface::Offscreen`].
    pub offscreen_seconds: Option<f64>,
    /// Optional founding `--ab KEY=VALUE` switches (refused on sealed checkpoints, `INV-14`).
    pub ab_switches: Vec<String>,
    /// Host threads for FrankenManim 3D job preparation (`None` = up to 8 cores).
    pub preparation_threads: Option<NonZeroUsize>,
    /// Suppress stdout NDJSON records (useful in embedded tests).
    pub quiet: bool,
}

impl Default for CellularStudioOptions {
    fn default() -> Self {
        Self {
            size: None,
            resizable: true,
            run_on_open: true,
            controllers: ControllerChoice::Auto,
            look: Look::Sphere,
            surface: Surface::Window,
            offscreen_seconds: None,
            ab_switches: Vec::new(),
            preparation_threads: None,
            quiet: false,
        }
    }
}

/// Summary report returned on clean shutdown of [`run_cellular_studio`].
#[derive(Debug, Clone, Serialize)]
pub struct CellularSessionReport {
    /// Record schema (`frankenlife.studio.cellular.v1`).
    pub schema: &'static str,
    /// Active model identifier (e.g., `field-ecology-v4`).
    pub model: String,
    /// Active simulation backend (`metal-v4`, `cpu-v4`, `metal-v3`, `cpu-v3`).
    pub backend: String,
    /// Hardware device description (e.g., `Apple M5 Ultra` or `cpu-reference`).
    pub device: String,
    /// World extent `[width, height]`.
    pub world: [f64; 2],
    /// Grid dimensions `[gx, gy]`.
    pub grid: [u32; 2],
    /// Total committed simulation ticks advanced during the session.
    pub ticks_committed: u64,
    /// Final committed simulation tick.
    pub final_tick: u64,
    /// Live organism population on the last shown snapshot.
    pub final_population: usize,
    /// Total presentation frames drawn through Metal.
    pub frames_drawn: u64,
    /// Non-black pixels on the last offscreen frame (`None` in window mode — zero readback!).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub non_black_pixels: Option<usize>,
    /// Wall elapsed seconds.
    pub elapsed_seconds: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "kebab-case", tag = "record")]
enum CellularRecord<'a> {
    Open {
        schema: &'static str,
        model: &'a str,
        backend: &'a str,
        device: &'a str,
        world: [f64; 2],
        grid: [u32; 2],
        surface: &'static str,
        window: [u32; 2],
        running: bool,
    },
    Clock {
        schema: &'static str,
        tick: u64,
        population: usize,
        ticks_per_second: f64,
        sim_to_wall: f64,
        frames_per_second: f64,
        zoom: f64,
        color: &'static str,
        field: &'static str,
        look: &'static str,
        epigenetic_divergence: f64,
        mean_contacts: f64,
        rms_vorticity: f64,
    },
    End {
        #[serde(flatten)]
        report: &'a CellularSessionReport,
    },
}

fn emit_json(quiet: bool, record: &impl Serialize) {
    if quiet {
        return;
    }
    if let Ok(line) = serde_json::to_string(record) {
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    }
}

#[derive(Clone)]
struct LiveOrgRow {
    x: f32,
    y: f32,
    energy_norm: f32,
    c_eff4: [f32; 4],
    c_base4: [f32; 4],
    armor: f32,
    bite: f32,
    a_v3: [f64; 8],
    h_v3: [f32; 8],
    lineage_slot: u16,
}

struct CellularSnapshot {
    tick: u64,
    gx: u32,
    gy: u32,
    cell_radius: f64,
    orgs: Vec<LiveOrgRow>,
    energy: Vec<f32>,
    barrier: Vec<f32>,
    pressure: Vec<f32>,
    vorticity: Vec<f32>,
    morph0: Vec<f32>,
    morph1: Vec<f32>,
    morph2: Vec<f32>,
    protease: Vec<f32>,
    epi_div: f64,
    mean_contacts: f64,
    rms_vorticity: f64,
}

struct SharedState {
    running: AtomicBool,
    stop: AtomicBool,
    step_budget: AtomicU64,
    want_snapshot: AtomicBool,
    committed_ticks: AtomicU64,
    latest: Mutex<Option<Arc<CellularSnapshot>>>,
    worker_error: Mutex<Option<String>>,
}

enum CellularEngine {
    V7Metal {
        engine: V7MetalWorld,
        gx: u32,
        gy: u32,
        e_scale: f64,
        cell_radius: f64,
        barrier_f32: Vec<f32>,
    },
    V7Cpu {
        world: V7World,
    },
    V4Metal {
        engine: MetalV4Engine,
        gx: u32,
        gy: u32,
        e_scale: f64,
        cell_radius: f64,
    },
    V4Cpu {
        world: V4World,
    },
    V3Metal {
        engine: MetalV3Engine,
        gx: u32,
        gy: u32,
        e_scale: f64,
        cell_radius: f64,
    },
    V3Cpu {
        world: V3World,
    },
}

impl CellularEngine {
    fn step_one(&mut self) -> Result<(), CoreError> {
        match self {
            Self::V7Metal { engine, .. } => engine.step(),
            Self::V7Cpu { world } => world.step().map(|_| ()),
            Self::V4Metal { engine, .. } => engine.step_one(),
            Self::V4Cpu { world } => world.step().map(|_| ()),
            Self::V3Metal { engine, .. } => engine.step_one(),
            Self::V3Cpu { world } => world.step().map(|_| ()),
        }
    }

    fn snapshot(&self) -> Result<CellularSnapshot, CoreError> {
        match self {
            Self::V7Metal {
                engine,
                gx,
                gy,
                e_scale,
                cell_radius,
                barrier_f32,
            } => {
                let cells_n = (*gx as usize) * (*gy as usize);
                let r_orgs = engine.snapshot_render_cells()?;
                let field = engine.snapshot_field()?;
                let mut orgs = Vec::with_capacity(r_orgs.len());
                let mut epi_sum = 0.0_f64;
                let mut contact_sum = 0.0_f64;
                for o in &r_orgs {
                    let en = (f64::from(o.energy) / (f64::from(o.energy) + *e_scale))
                        .clamp(0.0, 1.0) as f32;
                    let mut d2 = 0.0_f64;
                    for k in 0..4 {
                        let d = f64::from(o.state[k] - o.gene_id[k]);
                        d2 += d * d;
                    }
                    epi_sum += d2.sqrt();
                    contact_sum += f64::from(o.contacts);
                    orgs.push(LiveOrgRow {
                        x: o.pos[0],
                        y: o.pos[1],
                        energy_norm: en,
                        c_eff4: o.state,
                        c_base4: o.gene_id,
                        armor: o.share,
                        bite: o.bite,
                        a_v3: [0.0; 8],
                        h_v3: [0.0; 8],
                        lineage_slot: (o.lineage % 65_535) as u16,
                    });
                }
                let inv_n = if orgs.is_empty() {
                    0.0
                } else {
                    1.0 / (orgs.len() as f64)
                };
                let e_amb = &field[V7_PLANE_E_AMB * cells_n..(V7_PLANE_E_AMB + 1) * cells_n];
                let e_org = &field[V7_PLANE_E_ORG * cells_n..(V7_PLANE_E_ORG + 1) * cells_n];
                let energy: Vec<f32> = e_amb
                    .iter()
                    .zip(e_org.iter())
                    .map(|(a, b)| a + b)
                    .collect();
                let morph0 = field[V7_PLANE_SCENT0 * cells_n..(V7_PLANE_SCENT0 + 1) * cells_n].to_vec();
                let morph1 = field[(V7_PLANE_SCENT0 + 1) * cells_n..(V7_PLANE_SCENT0 + 2) * cells_n].to_vec();
                let morph2 = field[(V7_PLANE_SCENT0 + 2) * cells_n..(V7_PLANE_SCENT0 + 3) * cells_n].to_vec();
                Ok(CellularSnapshot {
                    tick: engine.tick(),
                    gx: *gx,
                    gy: *gy,
                    cell_radius: *cell_radius,
                    orgs,
                    energy,
                    barrier: barrier_f32.clone(),
                    pressure: Vec::new(),
                    vorticity: Vec::new(),
                    morph0,
                    morph1,
                    morph2,
                    protease: Vec::new(),
                    epi_div: epi_sum * inv_n,
                    mean_contacts: contact_sum * inv_n,
                    rms_vorticity: 0.0,
                })
            }
            Self::V7Cpu { world } => {
                let cfg = world.validated().config();
                let gx = cfg.world.grid_width;
                let gy = cfg.world.grid_height;
                let cells_n = (gx as usize) * (gy as usize);
                let e_scale = cfg.sensors.internal_energy_scale.max(1e-6);
                let cell_radius = cfg.v7.as_ref().map_or(0.52, |v| v.physics.cell_radius);
                let mut orgs = Vec::with_capacity(world.organisms().len());
                let mut epi_sum = 0.0_f64;
                let mut contact_sum = 0.0_f64;
                for o in world.organisms() {
                    let en = (o.energy / (o.energy + e_scale)).clamp(0.0, 1.0) as f32;
                    let mut d2 = 0.0_f64;
                    for k in 0..4 {
                        let d = f64::from(o.state[k] - o.genome.gene_id[k]);
                        d2 += d * d;
                    }
                    epi_sum += d2.sqrt();
                    contact_sum += f64::from(o.last_contacts);
                    orgs.push(LiveOrgRow {
                        x: o.pos[0] as f32,
                        y: o.pos[1] as f32,
                        energy_norm: en,
                        c_eff4: o.state,
                        c_base4: o.genome.gene_id,
                        armor: o.last_share,
                        bite: o.last_bite,
                        a_v3: [0.0; 8],
                        h_v3: [0.0; 8],
                        lineage_slot: (o.lineage.get() % 65_535) as u16,
                    });
                }
                let inv_n = if orgs.is_empty() {
                    0.0
                } else {
                    1.0 / (orgs.len() as f64)
                };
                let planes = &world.field.planes;
                let e_amb = &planes[V7_PLANE_E_AMB * cells_n..(V7_PLANE_E_AMB + 1) * cells_n];
                let e_org = &planes[V7_PLANE_E_ORG * cells_n..(V7_PLANE_E_ORG + 1) * cells_n];
                let energy: Vec<f32> = e_amb
                    .iter()
                    .zip(e_org.iter())
                    .map(|(a, b)| a + b)
                    .collect();
                let barrier: Vec<f32> = world
                    .field
                    .barrier
                    .iter()
                    .map(|&b| if b != 0 { 1.0_f32 } else { 0.0_f32 })
                    .collect();
                let morph0 = planes[V7_PLANE_SCENT0 * cells_n..(V7_PLANE_SCENT0 + 1) * cells_n].to_vec();
                let morph1 = planes[(V7_PLANE_SCENT0 + 1) * cells_n..(V7_PLANE_SCENT0 + 2) * cells_n].to_vec();
                let morph2 = planes[(V7_PLANE_SCENT0 + 2) * cells_n..(V7_PLANE_SCENT0 + 3) * cells_n].to_vec();
                Ok(CellularSnapshot {
                    tick: world.tick().get(),
                    gx,
                    gy,
                    cell_radius,
                    orgs,
                    energy,
                    barrier,
                    pressure: Vec::new(),
                    vorticity: Vec::new(),
                    morph0,
                    morph1,
                    morph2,
                    protease: Vec::new(),
                    epi_div: epi_sum * inv_n,
                    mean_contacts: contact_sum * inv_n,
                    rms_vorticity: 0.0,
                })
            }
            Self::V4Metal {
                engine,
                gx,
                gy,
                e_scale,
                cell_radius,
            } => {
                let s = engine.download_render_snapshot()?;
                let cells = (*gx as usize) * (*gy as usize);
                let mut orgs = Vec::with_capacity(s.organisms.len());
                let mut epi_sum = 0.0_f64;
                let mut contact_sum = 0.0_f64;
                for o in &s.organisms {
                    let mut d2 = 0.0_f64;
                    for k in 0..4 {
                        let d = f64::from(o.expressed_chem[k]) - f64::from(o.base_chem[k]);
                        d2 += d * d;
                    }
                    epi_sum += d2.sqrt();
                    contact_sum += f64::from(o.contact_count);
                    let en = (f64::from(o.energy) / (f64::from(o.energy) + *e_scale))
                        .clamp(0.0, 1.0) as f32;
                    orgs.push(LiveOrgRow {
                        x: o.position[0],
                        y: o.position[1],
                        energy_norm: en,
                        c_eff4: o.expressed_chem,
                        c_base4: o.base_chem,
                        armor: o.armor,
                        bite: o.bite,
                        a_v3: [0.0; 8],
                        h_v3: [0.0; 8],
                        lineage_slot: (o.lineage % 65_535) as u16,
                    });
                }
                let inv_n = if orgs.is_empty() {
                    0.0
                } else {
                    1.0 / (orgs.len() as f64)
                };
                let barrier = s.field[7 * cells..8 * cells].to_vec();
                Ok(CellularSnapshot {
                    tick: s.tick,
                    gx: *gx,
                    gy: *gy,
                    cell_radius: *cell_radius,
                    orgs,
                    energy: s.field[0..cells].to_vec(),
                    barrier,
                    pressure: Vec::new(),
                    vorticity: Vec::new(),
                    morph0: s.field[5 * cells..6 * cells].to_vec(),
                    morph1: s.field[6 * cells..7 * cells].to_vec(),
                    morph2: Vec::new(),
                    protease: Vec::new(),
                    epi_div: epi_sum * inv_n,
                    mean_contacts: contact_sum * inv_n,
                    rms_vorticity: 0.0,
                })
            }
            Self::V4Cpu { world } => {
                let f = world.field();
                let g = f.grid();
                let e_scale = world.config().config().sensors.internal_energy_scale.max(1e-6);
                let mut orgs = Vec::with_capacity(world.organisms().len());
                let mut epi_sum = 0.0_f64;
                let mut contact_sum = 0.0_f64;
                for o in world.organisms() {
                    let mut d2 = 0.0_f64;
                    for k in 0..4 {
                        let d = f64::from(o.expressed_chem[k]) - f64::from(o.genome.base_chem[k]);
                        d2 += d * d;
                    }
                    epi_sum += d2.sqrt();
                    contact_sum += f64::from(o.contact_count);
                    let en = (o.energy / (o.energy + e_scale)).clamp(0.0, 1.0) as f32;
                    orgs.push(LiveOrgRow {
                        x: o.position[0] as f32,
                        y: o.position[1] as f32,
                        energy_norm: en,
                        c_eff4: o.expressed_chem,
                        c_base4: o.genome.base_chem,
                        armor: o.armor,
                        bite: o.bite,
                        a_v3: [0.0; 8],
                        h_v3: [0.0; 8],
                        lineage_slot: (o.lineage.get() % 65_535) as u16,
                    });
                }
                let inv_n = if orgs.is_empty() {
                    0.0
                } else {
                    1.0 / (orgs.len() as f64)
                };
                Ok(CellularSnapshot {
                    tick: world.tick().get(),
                    gx: g.cells_x(),
                    gy: g.cells_y(),
                    cell_radius: world.v4_config().visual.cell_radius_world_units,
                    orgs,
                    energy: f.energy().to_vec(),
                    barrier: f.barrier().to_vec(),
                    pressure: Vec::new(),
                    vorticity: Vec::new(),
                    morph0: f.morphogen(0).to_vec(),
                    morph1: f.morphogen(1).to_vec(),
                    morph2: Vec::new(),
                    protease: Vec::new(),
                    epi_div: epi_sum * inv_n,
                    mean_contacts: contact_sum * inv_n,
                    rms_vorticity: 0.0,
                })
            }
            Self::V3Metal {
                engine,
                gx,
                gy,
                e_scale,
                cell_radius,
            } => {
                let s = engine.download_render_snapshot()?;
                let cells = (*gx as usize) * (*gy as usize);
                let mut orgs = Vec::with_capacity(s.organisms.len());
                for o in &s.organisms {
                    let mut aff = [0.0_f64; 8];
                    for k in 0..8 {
                        aff[k] = f64::from(o.affinity[k]);
                    }
                    let en = (f64::from(o.energy) / (f64::from(o.energy) + *e_scale))
                        .clamp(0.0, 1.0) as f32;
                    orgs.push(LiveOrgRow {
                        x: o.position[0],
                        y: o.position[1],
                        energy_norm: en,
                        c_eff4: [0.0; 4],
                        c_base4: [0.0; 4],
                        armor: 0.0,
                        bite: 0.0,
                        a_v3: aff,
                        h_v3: o.recurrent_state,
                        lineage_slot: (o.lineage % 65_535) as u16,
                    });
                }
                let barrier = s.field[19 * cells..20 * cells].to_vec();
                let (rms_vorticity, _) = field_diagnostics(&barrier, &s.vorticity, None);
                Ok(CellularSnapshot {
                    tick: s.tick,
                    gx: *gx,
                    gy: *gy,
                    cell_radius: *cell_radius,
                    orgs,
                    energy: s.field[0..cells].to_vec(),
                    barrier,
                    pressure: s.pressure,
                    vorticity: s.vorticity,
                    morph0: s.field[9 * cells..10 * cells].to_vec(),
                    morph1: s.field[11 * cells..12 * cells].to_vec(),
                    morph2: s.field[13 * cells..14 * cells].to_vec(),
                    protease: Vec::new(),
                    epi_div: 0.0,
                    mean_contacts: 0.0,
                    rms_vorticity,
                })
            }
            Self::V3Cpu { world } => {
                let f = world.field();
                let g = f.grid();
                let e_scale = world.config().config().sensors.internal_energy_scale.max(1e-6);
                let mut orgs = Vec::with_capacity(world.organisms().len());
                for o in world.organisms() {
                    let en = (o.energy / (o.energy + e_scale)).clamp(0.0, 1.0) as f32;
                    orgs.push(LiveOrgRow {
                        x: o.position[0] as f32,
                        y: o.position[1] as f32,
                        energy_norm: en,
                        c_eff4: [0.0; 4],
                        c_base4: [0.0; 4],
                        armor: 0.0,
                        bite: 0.0,
                        a_v3: o.genome.affinity,
                        h_v3: o.recurrent_state,
                        lineage_slot: (o.lineage.get() % 65_535) as u16,
                    });
                }
                let (rms_vorticity, _) = field_diagnostics(f.barrier(), f.vorticity(), None);
                Ok(CellularSnapshot {
                    tick: world.tick().get(),
                    gx: g.cells_x(),
                    gy: g.cells_y(),
                    cell_radius: world.v3_config().visual.cell_radius_world_units,
                    orgs,
                    energy: f.energy().to_vec(),
                    barrier: f.barrier().to_vec(),
                    pressure: f.pressure().to_vec(),
                    vorticity: f.vorticity().to_vec(),
                    morph0: f.morphogen(0).to_vec(),
                    morph1: f.morphogen(2).to_vec(),
                    morph2: f.morphogen(4).to_vec(),
                    protease: Vec::new(),
                    epi_div: 0.0,
                    mean_contacts: 0.0,
                    rms_vorticity,
                })
            }
        }
    }
}

fn field_diagnostics(barrier: &[f32], vort: &[f32], protease: Option<&[f32]>) -> (f64, f64) {
    let mut fluid_n = 0_u64;
    let mut vsq = 0.0_f64;
    let mut pm = 0.0_f64;
    for (i, &b) in barrier.iter().enumerate() {
        if b <= 0.5 {
            fluid_n += 1;
            let v = f64::from(vort.get(i).copied().unwrap_or(0.0));
            vsq += v * v;
            if let Some(p) = protease {
                pm += f64::from(p.get(i).copied().unwrap_or(0.0).max(0.0));
            }
        }
    }
    let rms = if fluid_n > 0 {
        (vsq / (fluid_n as f64)).sqrt()
    } else {
        0.0
    };
    (rms, pm)
}

struct InitMeta {
    model: String,
    backend: String,
    device: String,
    world: [f64; 2],
    grid: [u32; 2],
    dt_seconds: f64,
    fps: u32,
    default_size: [u32; 2],
    title: String,
    is_v4: bool,
    initial_color: CellularColorMode,
}

fn build_engine(
    path: &Path,
    kind: CellularKind,
    options: &CellularStudioOptions,
) -> Result<(CellularEngine, InitMeta), CoreError> {
    if kind.is_checkpoint() && !options.ab_switches.is_empty() {
        return Err(CoreError::IncompatibleCheckpoint {
            reason: "founding `--ab` overrides are refused when opening a sealed checkpoint (INV-14)"
                .to_owned(),
        });
    }
    let want_metal = !matches!(
        options.controllers,
        ControllerChoice::Cpu | ControllerChoice::Torch
    );

    match kind {
        CellularKind::V7Config | CellularKind::V7Checkpoint => {
            let overrides = if kind == CellularKind::V7Checkpoint {
                V7InitOverrides::default()
            } else {
                V7InitOverrides {
                    ab_switches: options.ab_switches.clone(),
                    ..V7InitOverrides::default()
                }
            };
            let world = load_v7_world(path, &overrides)?;
            let cfg = world.validated().config();
            let cell_radius = cfg.v7.as_ref().map_or(0.52, |v| v.physics.cell_radius);
            let world_extent = [cfg.world.width, cfg.world.height];
            let grid = [cfg.world.grid_width, cfg.world.grid_height];
            let dt_seconds = world.validated().report().timestep.seconds_per_tick();
            let fps = cfg.presentation.frames_per_second.clamp(15, 120);
            let default_size = [
                cfg.presentation.width.clamp(320, 1600),
                cfg.presentation.height.clamp(320, 1600),
            ];
            let model = cfg.model.clone();
            let title = format!("FrankenLife Studio V7 — {}", cfg.name);

            if want_metal {
                let init_orgs: Vec<V7MetalOrganism> = world
                    .organisms()
                    .iter()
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
                    .collect();
                let barrier_f32: Vec<f32> = world
                    .field
                    .barrier
                    .iter()
                    .map(|&b| if b != 0 { 1.0_f32 } else { 0.0_f32 })
                    .collect();
                match V7MetalWorld::new(
                    world.validated().clone(),
                    world.tick().get(),
                    world.next_org_id_raw(),
                    &world.field.planes,
                    &world.field.barrier,
                    &init_orgs,
                ) {
                    Ok(engine) => {
                        let device = engine.device_name();
                        let meta = InitMeta {
                            model,
                            backend: "metal-v7".to_owned(),
                            device,
                            world: world_extent,
                            grid,
                            dt_seconds,
                            fps,
                            default_size,
                            title,
                            is_v4: true,
                            initial_color: CellularColorMode::Expressed,
                        };
                        return Ok((
                            CellularEngine::V7Metal {
                                engine,
                                gx: grid[0],
                                gy: grid[1],
                                e_scale: cfg.sensors.internal_energy_scale.max(1e-6),
                                cell_radius,
                                barrier_f32,
                            },
                            meta,
                        ));
                    }
                    Err(CoreError::MissingCapability { .. })
                        if options.controllers == ControllerChoice::Auto => {}
                    Err(err) => return Err(err),
                }
            }
            let meta = InitMeta {
                model,
                backend: "cpu-v7".to_owned(),
                device: "cpu-reference".to_owned(),
                world: world_extent,
                grid,
                dt_seconds,
                fps,
                default_size,
                title,
                is_v4: true,
                initial_color: CellularColorMode::Expressed,
            };
            Ok((CellularEngine::V7Cpu { world }, meta))
        }
        CellularKind::V4Config | CellularKind::V4Checkpoint => {
            let world = if kind == CellularKind::V4Checkpoint {
                let raw = std::fs::read(path).map_err(|e| CoreError::StorageFailed {
                    operation: "read Checkpoint v6",
                    path: path.display().to_string(),
                    reason: e.to_string(),
                })?;
                V4World::decode_checkpoint_v6(&raw)?
            } else {
                let cfg = load_v4_config(
                    path,
                    &V4InitOverrides {
                        ab_switches: options.ab_switches.clone(),
                        ..V4InitOverrides::default()
                    },
                )?;
                V4World::new(cfg)?
            };
            let cfg = world.config().config();
            let v4 = world.v4_config();
            let initial_color = match v4.visual.color_mode.as_str() {
                "genome" => CellularColorMode::Genome,
                "lineage" => CellularColorMode::Lineage,
                "trophic" => CellularColorMode::Trophic,
                _ => CellularColorMode::Expressed,
            };
            let world_extent = [cfg.world.width, cfg.world.height];
            let grid = [cfg.world.grid_width, cfg.world.grid_height];
            let dt_seconds = world.config().report().timestep.seconds_per_tick();
            let fps = cfg.presentation.frames_per_second.clamp(15, 120);
            let default_size = [
                cfg.presentation.width.clamp(320, 1600),
                cfg.presentation.height.clamp(320, 1600),
            ];
            let model = cfg.model.clone();
            let title = format!("FrankenLife Studio V4 — {}", cfg.name);

            if want_metal {
                let init_orgs = v4_world_to_metal_orgs(&world);
                let init_field = world.field().raw_planes().to_vec();
                match MetalV4Engine::new(
                    world.config().clone(),
                    world.tick().get(),
                    world.next_org_id_raw(),
                    &init_field,
                    &init_orgs,
                ) {
                    Ok(engine) => {
                        let device = engine.device_name();
                        let meta = InitMeta {
                            model,
                            backend: "metal-v4".to_owned(),
                            device,
                            world: world_extent,
                            grid,
                            dt_seconds,
                            fps,
                            default_size,
                            title,
                            is_v4: true,
                            initial_color,
                        };
                        return Ok((
                            CellularEngine::V4Metal {
                                engine,
                                gx: grid[0],
                                gy: grid[1],
                                e_scale: cfg.sensors.internal_energy_scale.max(1e-6),
                                cell_radius: v4.visual.cell_radius_world_units,
                            },
                            meta,
                        ));
                    }
                    Err(CoreError::MissingCapability { .. })
                        if options.controllers == ControllerChoice::Auto => {}
                    Err(err) => return Err(err),
                }
            }
            let meta = InitMeta {
                model,
                backend: "cpu-v4".to_owned(),
                device: "cpu-reference".to_owned(),
                world: world_extent,
                grid,
                dt_seconds,
                fps,
                default_size,
                title,
                is_v4: true,
                initial_color,
            };
            Ok((CellularEngine::V4Cpu { world }, meta))
        }
        CellularKind::V3Config | CellularKind::V3Checkpoint => {
            let world = if kind == CellularKind::V3Checkpoint {
                let raw = std::fs::read(path).map_err(|e| CoreError::StorageFailed {
                    operation: "read Checkpoint v4",
                    path: path.display().to_string(),
                    reason: e.to_string(),
                })?;
                V3World::decode_checkpoint_v4(&raw)?
            } else {
                let cfg = load_v3_config(
                    path,
                    &V3InitOverrides {
                        ab_switches: options.ab_switches.clone(),
                        ..V3InitOverrides::default()
                    },
                )?;
                V3World::new(cfg)?
            };
            let cfg = world.config().config();
            let v3 = world.v3_config();
            let initial_color = if v3.visual.color_mode == "lineage" {
                CellularColorMode::Lineage
            } else {
                CellularColorMode::Expressed
            };
            let world_extent = [cfg.world.width, cfg.world.height];
            let grid = [cfg.world.grid_width, cfg.world.grid_height];
            let dt_seconds = world.config().report().timestep.seconds_per_tick();
            let fps = cfg.presentation.frames_per_second.clamp(15, 120);
            let default_size = [
                cfg.presentation.width.clamp(320, 1600),
                cfg.presentation.height.clamp(320, 1600),
            ];
            let model = cfg.model.clone();
            let title = format!("FrankenLife Studio V3 — {}", cfg.name);

            if want_metal {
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
                match MetalV3Engine::new(
                    world.config().clone(),
                    world.tick().get(),
                    world.next_organism_id_value(),
                    &init_field,
                    &init_orgs,
                ) {
                    Ok(engine) => {
                        let device = engine.device_name();
                        let meta = InitMeta {
                            model,
                            backend: "metal-v3".to_owned(),
                            device,
                            world: world_extent,
                            grid,
                            dt_seconds,
                            fps,
                            default_size,
                            title,
                            is_v4: false,
                            initial_color,
                        };
                        return Ok((
                            CellularEngine::V3Metal {
                                engine,
                                gx: grid[0],
                                gy: grid[1],
                                e_scale: cfg.sensors.internal_energy_scale.max(1e-6),
                                cell_radius: v3.visual.cell_radius_world_units,
                            },
                            meta,
                        ));
                    }
                    Err(CoreError::MissingCapability { .. })
                        if options.controllers == ControllerChoice::Auto => {}
                    Err(err) => return Err(err),
                }
            }
            let meta = InitMeta {
                model,
                backend: "cpu-v3".to_owned(),
                device: "cpu-reference".to_owned(),
                world: world_extent,
                grid,
                dt_seconds,
                fps,
                default_size,
                title,
                is_v4: false,
                initial_color,
            };
            Ok((CellularEngine::V3Cpu { world }, meta))
        }
    }
}

fn spawn_worker(
    mut engine: CellularEngine,
    shared: Arc<SharedState>,
) -> Result<JoinHandle<()>, CoreError> {
    let initial = Arc::new(engine.snapshot()?);
    if let Ok(mut guard) = shared.latest.lock() {
        *guard = Some(initial);
    }
    thread::Builder::new()
        .name("flife-cellular-sim".to_owned())
        .spawn(move || {
            while !shared.stop.load(Ordering::Relaxed) {
                let run_now = shared.running.load(Ordering::Relaxed);
                let stepped = if run_now {
                    true
                } else {
                    shared
                        .step_budget
                        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                            if n > 0 { Some(n - 1) } else { None }
                        })
                        .is_ok()
                };

                if stepped {
                    if let Err(err) = engine.step_one() {
                        if let Ok(mut g) = shared.worker_error.lock() {
                            *g = Some(err.to_string());
                        }
                        break;
                    }
                    shared.committed_ticks.fetch_add(1, Ordering::Relaxed);
                    // Always publish immediately after a manual single-step while paused,
                    // or whenever the presentation loop asks for a fresh frame.
                    if !run_now || shared.want_snapshot.swap(false, Ordering::AcqRel) {
                        match engine.snapshot() {
                            Ok(snap) => {
                                if let Ok(mut g) = shared.latest.lock() {
                                    *g = Some(Arc::new(snap));
                                }
                            }
                            Err(err) => {
                                if let Ok(mut g) = shared.worker_error.lock() {
                                    *g = Some(err.to_string());
                                }
                                break;
                            }
                        }
                    }
                } else {
                    if shared.want_snapshot.swap(false, Ordering::AcqRel)
                        && let Ok(snap) = engine.snapshot()
                        && let Ok(mut g) = shared.latest.lock()
                    {
                        *g = Some(Arc::new(snap));
                    }
                    thread::sleep(Duration::from_millis(2));
                }
            }
        })
        .map_err(|err| CoreError::StateConflict {
            operation: "spawn cellular simulation worker",
            detail: err.to_string(),
        })
}

/// Cell-centered periodic quad: texel `(ix, iy)` sits centered at `(ix + 0.5, iy + 0.5)`.
fn centered_periodic_quad(viewport: &Viewport) -> Result<SurfaceMesh, CoreError> {
    let extent = viewport.extent();
    let start = viewport.window_start();
    let [u, v] = [start[0] / extent[0], start[1] / extent[1]];
    let [x, y] = [extent[0] * 0.5, extent[1] * 0.5];
    let vtx = |pt: [f64; 2], uv: [f64; 2]| {
        SurfaceVertex::textured([pt[0], pt[1], 0.0], [0.0, 0.0, 1.0], uv, 1.0)
    };
    let vertices = vec![
        vtx([-x, y], [u, v]),
        vtx([x, y], [u + 1.0, v]),
        vtx([-x, -y], [u, v + 1.0]),
        vtx([x, -y], [u + 1.0, v + 1.0]),
    ];
    SurfaceMesh::new(vertices, vec![0, 1, 3, 0, 3, 2]).map_err(|err| CoreError::NumericalInvalid {
        quantity: "cellular field quad",
        detail: err.to_string(),
    })
}

#[inline]
fn srgb_to_linear_f32(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn build_field_texture(
    snap: &CellularSnapshot,
    layer: CellularFieldLayer,
) -> Result<Texture, CoreError> {
    let gw = snap.gx as usize;
    let gh = snap.gy as usize;
    let cells = gw * gh;
    let mut texels = vec![[0.0_f32, 0.0, 0.0, 1.0]; cells];

    let max_e = snap.energy.iter().copied().fold(0.01_f32, f32::max);
    let max_p = snap.pressure.iter().copied().fold(0.01_f32, f32::max);
    let max_v = snap
        .vorticity
        .iter()
        .map(|v| v.abs())
        .fold(1e-4_f32, f32::max);
    let max_prot = snap.protease.iter().copied().fold(1e-4_f32, f32::max);
    let max_m0 = snap.morph0.iter().copied().fold(1e-4_f32, f32::max);
    let max_m1 = snap.morph1.iter().copied().fold(1e-4_f32, f32::max);
    let max_m2 = snap.morph2.iter().copied().fold(1e-4_f32, f32::max);

    for (i, dst) in texels.iter_mut().enumerate() {
        if snap.barrier.get(i).copied().unwrap_or(0.0) > 0.5 {
            *dst = [0.055, 0.062, 0.078, 1.0];
            continue;
        }
        let rgb = match layer {
            CellularFieldLayer::BarriersOnly => [0.0, 0.0, 0.0],
            CellularFieldLayer::Protease => {
                let raw = snap.protease.get(i).copied().unwrap_or(0.0);
                let v = (raw / max_prot).clamp(0.0, 1.0).sqrt();
                [0.008 + 0.92 * v, 0.006 + 0.28 * v * v, 0.016 + 0.72 * v.powf(0.8)]
            }
            CellularFieldLayer::Energy => {
                let v = (snap.energy.get(i).copied().unwrap_or(0.0) / max_e)
                    .clamp(0.0, 1.0)
                    .sqrt();
                [0.68 * v, 0.58 * v * v, 0.01 + 0.34 * v]
            }
            CellularFieldLayer::Vorticity => {
                let v = (snap.vorticity.get(i).copied().unwrap_or(0.0) / max_v).clamp(-1.0, 1.0);
                if v >= 0.0 {
                    let a = v.sqrt();
                    [0.004 + 0.85 * a, 0.005 + 0.22 * a * a, 0.008]
                } else {
                    let a = (-v).sqrt();
                    [0.008, 0.005 + 0.35 * a, 0.004 + 0.85 * a]
                }
            }
            CellularFieldLayer::Pressure => {
                let v = (snap.pressure.get(i).copied().unwrap_or(0.0) / max_p)
                    .clamp(0.0, 1.0)
                    .sqrt();
                [0.85 * v, 0.38 * v * v, 0.06 * v]
            }
            CellularFieldLayer::Morphogens => {
                let m0 = (snap.morph0.get(i).copied().unwrap_or(0.0) / max_m0).clamp(0.0, 1.0);
                let m1 = (snap.morph1.get(i).copied().unwrap_or(0.0) / max_m1).clamp(0.0, 1.0);
                let m2 = (snap.morph2.get(i).copied().unwrap_or(0.0) / max_m2).clamp(0.0, 1.0);
                [
                    0.45 * m0.sqrt() + 0.14 * m2,
                    0.38 * m1.sqrt() + 0.10 * m0,
                    0.50 * m2.sqrt() + 0.16 * m1,
                ]
            }
        };
        *dst = [rgb[0], rgb[1], rgb[2], 1.0];
    }
    Texture::from_premultiplied_linear_unhashed(snap.gx, snap.gy, texels).map_err(|err| {
        CoreError::NumericalInvalid {
            quantity: "cellular field texture",
            detail: err.to_string(),
        }
    })
}

enum RenderTarget {
    Window(Box<NativePreviewRenderer>),
    Offscreen {
        renderer: Box<MetalRenderer>,
        drawable: [u32; 2],
        scale: f64,
    },
}

/// Run the live interactive V4/V3 cellular Studio (`Surface::Window` or `Surface::Offscreen`).
///
/// # Errors
/// [`CoreError`] if the configuration/checkpoint is invalid, Metal fails, or the worker errors.
#[expect(
    clippy::too_many_lines,
    reason = "self-contained live presentation, input, and telemetry loop"
)]
pub fn run_cellular_studio(
    path: &Path,
    kind: CellularKind,
    options: &CellularStudioOptions,
) -> Result<CellularSessionReport, CoreError> {
    let (engine, meta) = build_engine(path, kind, options)?;
    let shared = Arc::new(SharedState {
        running: AtomicBool::new(options.run_on_open),
        stop: AtomicBool::new(false),
        step_budget: AtomicU64::new(0),
        want_snapshot: AtomicBool::new(true),
        committed_ticks: AtomicU64::new(0),
        latest: Mutex::new(None),
        worker_error: Mutex::new(None),
    });
    let worker = spawn_worker(engine, Arc::clone(&shared))?;

    let logical_size = options.size.unwrap_or(meta.default_size);
    let mut target = match options.surface {
        Surface::Window => {
            let mut preview =
                NativePreviewRenderer::new(logical_size[0], logical_size[1], meta.title.clone())
                    .map_err(|err| CoreError::StateConflict {
                        operation: "open cellular studio window",
                        detail: err.to_string(),
                    })?;
            let _ = preview.set_resizable(options.resizable);
            let _ = preview.set_pixel_density(PixelDensity::Backing);
            RenderTarget::Window(Box::new(preview))
        }
        Surface::Offscreen { scale } => {
            let renderer = MetalRenderer::new().map_err(|err| CoreError::MissingCapability {
                capability: format!("Metal 3D renderer unavailable: {err}"),
            })?;
            let s = scale.get();
            RenderTarget::Offscreen {
                renderer: Box::new(renderer),
                drawable: [
                    logical_size[0].saturating_mul(s).max(64),
                    logical_size[1].saturating_mul(s).max(64),
                ],
                scale: f64::from(s),
            }
        }
    };

    let (init_drawable, init_scale, mut logical_dims) = match &target {
        RenderTarget::Window(preview) => {
            if let Ok(m) = preview.surface_metrics() {
                let s = if m.backing_scale.is_finite() && m.backing_scale > 0.0 {
                    m.backing_scale
                } else {
                    1.0
                };
                (
                    [m.drawable_width.max(1), m.drawable_height.max(1)],
                    s,
                    [m.logical_width.max(1.0), m.logical_height.max(1.0)],
                )
            } else {
                (
                    logical_size,
                    1.0,
                    [f64::from(logical_size[0]), f64::from(logical_size[1])],
                )
            }
        }
        RenderTarget::Offscreen {
            drawable, scale, ..
        } => (
            *drawable,
            *scale,
            [f64::from(logical_size[0]), f64::from(logical_size[1])],
        ),
    };

    let mut viewport = Viewport::fit(meta.world, init_drawable)?
        .with_pixels_per_point(init_scale)?;
    let font = HudFont::bundled()?;
    let prep_threads = options
        .preparation_threads
        .map(NonZeroUsize::get)
        .unwrap_or_else(|| {
            thread::available_parallelism()
                .map(NonZeroUsize::get)
                .unwrap_or(4)
                .min(8)
        });

    emit_json(
        options.quiet,
        &CellularRecord::Open {
            schema: CELLULAR_STUDIO_SCHEMA,
            model: &meta.model,
            backend: &meta.backend,
            device: &meta.device,
            world: meta.world,
            grid: meta.grid,
            surface: match options.surface {
                Surface::Window => "window",
                Surface::Offscreen { .. } => "offscreen",
            },
            window: init_drawable,
            running: options.run_on_open,
        },
    );

    let mut color_mode = meta.initial_color;
    let mut field_layer = CellularFieldLayer::BarriersOnly;
    let mut last_active_field = CellularFieldLayer::Energy;
    let mut look = options.look;

    let mut cached_tex: Option<(u64, CellularFieldLayer, Texture)> = None;
    let mut cached_hud: Option<(String, SurfaceMesh, Option<SurfaceMesh>)> = None;
    let mut dots: Vec<CloudDot> = Vec::new();
    let mut halos: Vec<CloudDot> = Vec::new();
    let mut events: Vec<InputEvent> = Vec::new();

    // Pointer drag state for smooth toroidal panning
    let mut pointer_down: Option<LogicalPoint> = None;
    let mut pointer_last: Option<LogicalPoint> = None;
    let mut dragging = false;

    let started = Instant::now();
    let deadline = options
        .offscreen_seconds
        .map(|s| started + Duration::from_secs_f64(s.max(0.05)));
    let frame_period = Duration::from_secs(1) / meta.fps.max(1);
    let mut next_slot = Instant::now();
    let mut stat_window_t = Instant::now();
    let mut stat_window_ticks = 0_u64;
    let mut stat_window_frames = 0_u64;
    let mut disp_tps = 0.0_f64;
    let mut disp_fps = 0.0_f64;
    let mut frames_drawn = 0_u64;
    let mut last_non_black: Option<usize> = None;
    let mut last_snap: Option<Arc<CellularSnapshot>> = None;
    let mut should_close = false;
    let mut fatal_err: Option<CoreError> = None;

    while !should_close {
        if let Some(end_at) = deadline
            && Instant::now() >= end_at
            && frames_drawn > 0
        {
            break;
        }
        if let Ok(mut g) = shared.worker_error.lock()
            && let Some(msg) = g.take()
        {
            fatal_err = Some(CoreError::StateConflict {
                operation: "cellular studio simulation tick",
                detail: msg,
            });
            break;
        }

        // 1. Drain native input events
        events.clear();
        let state = match &mut target {
            RenderTarget::Window(preview) => {
                preview
                    .poll_input(&mut events)
                    .map_err(|err| CoreError::StateConflict {
                        operation: "poll cellular studio input",
                        detail: err.to_string(),
                    })?
            }
            RenderTarget::Offscreen { .. } => PresentationState::Visible,
        };
        if state == PresentationState::Closed {
            break;
        }

        for ev in &events {
            match ev {
                InputEvent::Resized(metrics) => {
                    let dw = [metrics.drawable_width.max(1), metrics.drawable_height.max(1)];
                    logical_dims = [
                        metrics.logical_width.max(1.0),
                        metrics.logical_height.max(1.0),
                    ];
                    let sc = if metrics.backing_scale.is_finite() && metrics.backing_scale > 0.0 {
                        metrics.backing_scale
                    } else {
                        1.0
                    };
                    if let Ok(v) = viewport.resized(dw)
                        && let Ok(v) = v.with_pixels_per_point(sc)
                    {
                        viewport = v;
                        cached_hud = None;
                    }
                }
                InputEvent::Button {
                    button: PointerButton::Primary,
                    pressed,
                    position,
                    ..
                } => {
                    if *pressed {
                        pointer_down = Some(*position);
                        pointer_last = Some(*position);
                        dragging = false;
                    } else {
                        pointer_down = None;
                        pointer_last = None;
                        dragging = false;
                    }
                }
                InputEvent::PointerMoved { position, .. } => {
                    if let (Some(down), Some(prev)) = (pointer_down, pointer_last) {
                        let dist = (position.x - down.x).hypot(position.y - down.y);
                        if dist >= CLICK_SLOP_POINTS {
                            dragging = true;
                        }
                        if dragging {
                            let dx_pt = position.x - prev.x;
                            let dy_pt = position.y - prev.y;
                            let scale = viewport.scale().max(1e-9);
                            let px_per_pt = viewport.pixels_per_point();
                            let world_dx = -(dx_pt * px_per_pt) / scale;
                            let world_dy = -(dy_pt * px_per_pt) / scale;
                            if let Ok(v) = viewport.panned([world_dx, world_dy]) {
                                viewport = v;
                            }
                        }
                        pointer_last = Some(*position);
                    }
                }
                InputEvent::Scroll {
                    delta,
                    unit,
                    position,
                    ..
                } => {
                    if let Some(factor) = scroll_zoom(delta[1], *unit) {
                        let anchor = viewport
                            .logical_to_world([position.x, position.y], logical_dims)
                            .unwrap_or_else(|| viewport.center());
                        if let Ok(v) = viewport.zoomed_about(anchor, factor) {
                            viewport = v;
                        }
                    }
                }
                InputEvent::Key {
                    code,
                    pressed: true,
                    repeat,
                    modifiers,
                    ..
                } => match *code {
                    KEY_ESCAPE => should_close = true,
                    KEY_W if modifiers.command => should_close = true,
                    KEY_SPACE if !*repeat && !modifiers.command => {
                        let prev = shared.running.load(Ordering::Relaxed);
                        shared.running.store(!prev, Ordering::Relaxed);
                        shared.want_snapshot.store(true, Ordering::Release);
                    }
                    KEY_PERIOD | KEY_RIGHT if !modifiers.command => {
                        if !shared.running.load(Ordering::Relaxed) {
                            shared.step_budget.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    KEY_ZERO if !*repeat && !modifiers.command => {
                        viewport = viewport.refit();
                    }
                    c if !*repeat && !modifiers.command && c == KEY_DIGITS[0] => {
                        color_mode = CellularColorMode::Expressed;
                    }
                    c if !*repeat && !modifiers.command && c == KEY_DIGITS[1] => {
                        color_mode = CellularColorMode::Genome;
                    }
                    c if !*repeat && !modifiers.command && c == KEY_DIGITS[2] => {
                        color_mode = CellularColorMode::Lineage;
                    }
                    c if !*repeat && !modifiers.command && c == KEY_DIGITS[3] && meta.is_v4 => {
                        color_mode = CellularColorMode::Trophic;
                    }
                    KEY_R if !*repeat && !modifiers.command => {
                        look = match look {
                            Look::Sphere => Look::Glow,
                            Look::Glow => Look::Raw,
                            Look::Raw => Look::Sphere,
                        };
                    }
                    KEY_C if !*repeat && !modifiers.command => {
                        field_layer = field_layer.next(meta.is_v4);
                        if field_layer != CellularFieldLayer::BarriersOnly {
                            last_active_field = field_layer;
                        }
                    }
                    KEY_F if !*repeat && !modifiers.command => {
                        if field_layer == CellularFieldLayer::BarriersOnly {
                            field_layer = last_active_field;
                        } else {
                            last_active_field = field_layer;
                            field_layer = CellularFieldLayer::BarriersOnly;
                        }
                    }
                    _ => {}
                },
                InputEvent::FocusLost | InputEvent::PointerCaptureLost { .. } => {
                    pointer_down = None;
                    pointer_last = None;
                    dragging = false;
                }
                _ => {}
            }
        }

        // 2. Request & grab newest immutable snapshot (`INV-09`, `INV-10`)
        shared.want_snapshot.store(true, Ordering::Release);
        if let Ok(guard) = shared.latest.lock()
            && let Some(snap) = guard.as_ref()
        {
            last_snap = Some(Arc::clone(snap));
        }

        // 3. Render committed snapshot on Metal via FrankenManim 3D pipeline
        if state == PresentationState::Visible
            && let Some(snap) = last_snap.as_ref()
        {
            let need_tex = match &cached_tex {
                Some((t, l, _)) => *t != snap.tick || *l != field_layer,
                None => true,
            };
            if need_tex {
                let tex = build_field_texture(snap, field_layer)?;
                cached_tex = Some((snap.tick, field_layer, tex));
            }
            let field_quad = centered_periodic_quad(&viewport)?;

            // Lower organisms into GPU DotCloudDraw
            let dot_r = dot_radius_with(&viewport, DOT_RADIUS_MIN_POINTS, Some(snap.cell_radius));
            let color_str = color_mode.name();
            dots.clear();
            halos.clear();
            dots.reserve(snap.orgs.len());
            if look == Look::Glow {
                halos.reserve(snap.orgs.len());
            }
            for o in &snap.orgs {
                let srgb = if meta.is_v4 {
                    v4_organism_rgb(
                        &o.c_eff4,
                        &o.c_base4,
                        o.armor,
                        o.bite,
                        o.energy_norm,
                        o.lineage_slot,
                        color_str,
                    )
                } else {
                    v3_organism_rgb(
                        &o.a_v3,
                        &o.h_v3,
                        o.energy_norm,
                        o.lineage_slot,
                        if color_mode == CellularColorMode::Lineage {
                            "lineage"
                        } else {
                            "species"
                        },
                    )
                };
                let color = LinearRgba {
                    r: f64::from(srgb_to_linear_f32(srgb[0])),
                    g: f64::from(srgb_to_linear_f32(srgb[1])),
                    b: f64::from(srgb_to_linear_f32(srgb[2])),
                    a: 1.0,
                };
                let center = viewport.scene_point([f64::from(o.x), f64::from(o.y)]);
                dots.push(CloudDot {
                    center,
                    radius: dot_r,
                    color,
                });
                if look == Look::Glow {
                    halos.push(CloudDot {
                        center,
                        radius: dot_r * halo_factor(o.energy_norm * 4.0),
                        color: LinearRgba {
                            a: HALO_ALPHA,
                            ..color
                        },
                    });
                }
            }

            // Build crisp HUD text overlay
            let run_label = if shared.running.load(Ordering::Relaxed) {
                "RUN"
            } else {
                "PAUSED"
            };
            let hud_str = if meta.is_v4 {
                format!(
                    "{} | tick {} | pop {} | {:.1} tps ({:.2}x) | {:.0} fps | {:.1}x\n\
                     {} [{}] | color:{} (1/2/3/4) | field:{} (C/F) | look:{} (R)\n\
                     contacts {:.2} | epi_div {:.3} | Space . scroll drag 0 Esc",
                    run_label,
                    snap.tick,
                    snap.orgs.len(),
                    disp_tps,
                    disp_tps * meta.dt_seconds,
                    disp_fps,
                    viewport.zoom(),
                    meta.model,
                    meta.backend,
                    color_mode.name(),
                    field_layer.name(),
                    look.name(),
                    snap.mean_contacts,
                    snap.epi_div,
                )
            } else {
                format!(
                    "{} | tick {} | pop {} | {:.1} tps ({:.2}x) | {:.0} fps | {:.1}x\n\
                     {} [{}] | color:{} (1/3) | field:{} (C/F) | look:{} (R)\n\
                     vort {:.3} | Space . scroll drag 0 Esc",
                    run_label,
                    snap.tick,
                    snap.orgs.len(),
                    disp_tps,
                    disp_tps * meta.dt_seconds,
                    disp_fps,
                    viewport.zoom(),
                    meta.model,
                    meta.backend,
                    color_mode.name(),
                    field_layer.name(),
                    look.name(),
                    snap.rms_vorticity,
                )
            };
            let rebuild_hud = match &cached_hud {
                Some((prev, _, _)) => prev != &hud_str,
                None => true,
            };
            if rebuild_hud {
                let em = HUD_TEXT_POINTS * viewport.pixels_per_point();
                if let Ok(ht) = font.text(&hud_str, em)
                    && !ht.is_empty()
                    && let Ok(plate) = hud_plate(&viewport, &ht)
                    && let Ok(glyphs) = hud_glyphs(&viewport, &ht)
                {
                    cached_hud = Some((hud_str, plate, glyphs));
                }
            }

            let camera = viewport.camera(LinearRgba {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            })?;
            let shading = if look == Look::Sphere {
                SPHERE_SHADING
            } else {
                [0.0; 3]
            };
            let dot_cloud = DotCloudDraw {
                shading,
                ..DotCloudDraw::new(&dots)
            };
            let halo_cloud = DotCloudDraw {
                shading: [0.0; 3],
                ..DotCloudDraw::new(&halos)
            };

            let mut draws: Vec<ThreeDDraw<'_>> = Vec::with_capacity(6);
            if let Some((_, _, tex)) = &cached_tex {
                draws.push(ThreeDDraw::Surface(SurfaceDraw::image(&field_quad, tex)));
            }
            if !halos.is_empty() {
                draws.push(ThreeDDraw::DotCloud(halo_cloud));
            }
            if !dots.is_empty() {
                draws.push(ThreeDDraw::DotCloud(dot_cloud));
            }
            if let Some((_, plate, glyphs)) = &cached_hud {
                draws.push(ThreeDDraw::Surface(SurfaceDraw {
                    shading: [0.0; 3],
                    depth_test: false,
                    ..SurfaceDraw::new(plate)
                }));
                if let Some(g_mesh) = glyphs {
                    draws.push(ThreeDDraw::Surface(SurfaceDraw {
                        shading: [0.0; 3],
                        depth_test: false,
                        ..SurfaceDraw::new(g_mesh)
                    }));
                }
            }

            let default_lim = ThreeDPreparationLimits::default();
            let total_dots = (dots.len() + halos.len()) as u64;
            let limits = ThreeDPreparationLimits {
                max_draws: default_lim.max_draws.max(total_dots.saturating_add(16)),
                max_raster_triangles: default_lim
                    .max_raster_triangles
                    .max(total_dots.saturating_mul(8).saturating_add(262_144)),
                max_working_bytes: default_lim.max_working_bytes.max(512 * 1024 * 1024),
                ..default_lim
            };
            let mut job = ThreeDJob::new_with_threads(
                &camera,
                &draws,
                Tiling::default(),
                limits,
                prep_threads,
            )
            .map_err(|err| CoreError::NumericalInvalid {
                quantity: "cellular studio 3D job",
                detail: err.to_string(),
            })?;
            if look == Look::Glow {
                let sigma = (BLOOM_SIGMA_POINTS * viewport.pixels_per_point())
                    .min(BLOOM_SIGMA_MAX_PIXELS);
                if let Ok(bloom) = Bloom::new(0.28, sigma) {
                    job = job.with_bloom(bloom);
                }
            }

            match &mut target {
                RenderTarget::Window(preview) => {
                    preview
                        .render_three_d(&job)
                        .map_err(|err| CoreError::StateConflict {
                            operation: "present cellular studio frame",
                            detail: err.to_string(),
                        })?;
                }
                RenderTarget::Offscreen { renderer, .. } => {
                    let (frame, _report) = renderer
                        .render_three_d_rgba8(&job)
                        .map_err(|err| CoreError::StateConflict {
                            operation: "render offscreen cellular studio frame",
                            detail: err.to_string(),
                        })?;
                    let bytes = frame.as_bytes();
                    let mut nb = 0_usize;
                    for px in bytes.as_chunks::<4>().0 {
                        if px[0] > 4 || px[1] > 4 || px[2] > 4 {
                            nb += 1;
                        }
                    }
                    last_non_black = Some(nb);
                }
            }

            frames_drawn += 1;
            stat_window_frames += 1;
        }

        // 4. Periodic 1s honest clock telemetry
        let now = Instant::now();
        let win_dt = now.duration_since(stat_window_t).as_secs_f64();
        if win_dt >= 1.0 {
            let cur_ticks = shared.committed_ticks.load(Ordering::Relaxed);
            let dticks = cur_ticks.saturating_sub(stat_window_ticks);
            disp_tps = (dticks as f64) / win_dt;
            disp_fps = (stat_window_frames as f64) / win_dt;
            stat_window_t = now;
            stat_window_ticks = cur_ticks;
            stat_window_frames = 0;

            if let Some(snap) = last_snap.as_ref() {
                emit_json(
                    options.quiet,
                    &CellularRecord::Clock {
                        schema: CELLULAR_STUDIO_SCHEMA,
                        tick: snap.tick,
                        population: snap.orgs.len(),
                        ticks_per_second: disp_tps,
                        sim_to_wall: disp_tps * meta.dt_seconds,
                        frames_per_second: disp_fps,
                        zoom: viewport.zoom(),
                        color: color_mode.name(),
                        field: field_layer.name(),
                        look: look.name(),
                        epigenetic_divergence: snap.epi_div,
                        mean_contacts: snap.mean_contacts,
                        rms_vorticity: snap.rms_vorticity,
                    },
                );
            }
        }

        // Pace to display cadence
        next_slot += frame_period;
        let now2 = Instant::now();
        if next_slot > now2 {
            thread::sleep(next_slot - now2);
        } else {
            next_slot = now2;
        }
    }

    // Clean shutdown of worker and window
    shared.stop.store(true, Ordering::Relaxed);
    let _ = worker.join();
    if let RenderTarget::Window(mut preview) = target {
        let _ = preview.close();
    }
    if let Some(err) = fatal_err {
        return Err(err);
    }

    let final_snap = last_snap.as_deref();
    let report = CellularSessionReport {
        schema: CELLULAR_STUDIO_SCHEMA,
        model: meta.model,
        backend: meta.backend,
        device: meta.device,
        world: meta.world,
        grid: meta.grid,
        ticks_committed: shared.committed_ticks.load(Ordering::Relaxed),
        final_tick: final_snap.map_or(0, |s| s.tick),
        final_population: final_snap.map_or(0, |s| s.orgs.len()),
        frames_drawn,
        non_black_pixels: last_non_black,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    };
    emit_json(options.quiet, &CellularRecord::End { report: &report });

    // Silence unused-import warning cleanly in case HUD constants evolve
    let _ = (HUD_PLATE_COLOR, HUD_PLATE_OPACITY);

    Ok(report)
}
