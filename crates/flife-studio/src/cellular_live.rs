//! Live interactive Metal/CPU Studio viewport for `field-ecology-v7`, `v6`,
//! `v5`, `v4`, and `v3` worlds (`INV-09`, `INV-10`, `#![forbid(unsafe_code)]`).
//!
//! Architecture:
//! - A dedicated simulation worker thread exclusively owns the live engine
//!   (`V7MetalWorld`, `V7World`, `V6MetalWorld`, `V6World`, `V5MetalWorld`, `V5World`,
//!   `MetalV4Engine`, `V4World`, `MetalV3Engine`, or `V3World`).
//!   Presentation never executes simulation physics inside a frame callback (`AGENTS.md`).
//! - On live Metal V7, frames render directly on Apple Silicon Metal 3.0 via
//!   `V7MetalWorld::render_frame_viewport_rgba8` (zero organism/field readback, full
//!   widescreen edge-to-edge aspect, automatic darkfield → directional-lit 3D specular
//!   beveled-Voronoi microscopy as you zoom in, analytical SDF granite arches, and Gate G5
//!   raw energy/scent overlays) and composite with FrankenManim's `HudFont` overlay.
//! - On V7 CPU / V6 / V5 / V4 / V3, the main thread requests a lightweight read-only snapshot
//!   (`CellularSnapshot` — zero neural weight readback, `INV-09`) and lowers it onto
//!   FrankenManim's native Metal 3D pipeline (`DotCloudDraw`, toroidal field `SurfaceDraw`,
//!   and `HudFont`), presenting directly to `CAMetalLayer` (`NativePreviewRenderer`) or
//!   rendering offscreen (`MetalRenderer::render_three_d_rgba8`) for automated verification.
//! - Live interactive controls:
//!   - `Space`: run / pause
//!   - `.` or `→`: advance one committed tick while paused
//!   - `[` / `]` (or `-` / `=`): simulation speed multiplier (`1x` / `2x` / `4x` / `8x` / `16x` / `32x`)
//!   - Primary click: pick & inspect nearest organism (`INV-09` pure; click empty space to deselect)
//!   - `T`: track / camera-follow the selected organism (auto-hands off to living lineage heir on death)
//!   - `W`: dump the selected organism's full heritable genome & F16 controller weights (`INV-09` pure)
//!   - `H`: toggle HUD & selection reticle visibility (clean full-bleed microscope view)
//!   - `P`: save an atomic lossless PNG frame (`studio_v{3..7}_tick_NNNNNNNN.png`)
//!   - `S`: save a sealed checkpoint (`studio_v{3..8}_tick_NNNNNNNN.*`) on any live V3–V8 world
//!   - `B`: toggle stone/barrier wall overlays on live V3–V7 worlds
//!   - Scroll wheel: zoom about pointer (`1x..=4096x`)
//!   - Primary drag: pan seamlessly across the torus
//!   - `0`: reset camera to full world (`1x`)
//!   - `1` / `2` / `3` / `4`: organism coloring — Bioelectric/Expressed / Genome / Velocity/Lineage / Trophic
//!   - `R`: cycle visual style (`auto` / `darkfield` / `3d-voronoi` on V7 Metal; `sphere` / `glow` / `raw` otherwise)
//!   - `C`: cycle scientific field underlay (`barriers` / `energy` / `morphogens`, plus `vorticity`/`pressure` on V3)
//!   - `F`: toggle field underlay on/off
//!   - `Esc` / `⌘W`: close cleanly and emit `frankenlife.studio.cellular.v1` `end`.

#![forbid(unsafe_code)]

use std::io::Write;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use flife_backend_metal::ControllerChoice;
use flife_backend_metal::v3::{MetalV3Engine, V3MetalOrganism};
use flife_backend_metal::v4::MetalV4Engine;
use flife_backend_metal::v5::V5MetalWorld;
use flife_backend_metal::v6::V6MetalWorld;
use flife_backend_metal::v7::{V7ColorMode, V7MetalOrganism, V7MetalWorld, V7RenderStyle};
use flife_backend_metal::v8::{V8MetalWorld, V8Specimen, V8View};
use flife_cli::v3_cli::{V3InitOverrides, load_v3_config, v3_metal_to_world};
use flife_cli::v4_cli::{
    V4InitOverrides, load_v4_config, v4_metal_to_world, v4_world_to_metal_orgs,
};
use flife_cli::v5_cli::{
    V5InitOverrides, load_v5_world, metal_to_world as v5_metal_to_world,
    world_to_metal as v5_world_to_metal,
};
use flife_cli::v6_cli::{
    V6InitOverrides, cpu_to_metal_orgs as v6_world_to_metal_orgs,
    load_v6_world_from_path as load_v6_world, metal_to_cpu_orgs as v6_metal_to_cpu_orgs,
};
use flife_cli::v7_cli::{V7InitOverrides, from_metal_orgs as v7_from_metal_orgs, load_v7_world};
use flife_cli::v8_cli::load_v8;
use flife_core::binary16::F16;
use flife_core::model::V8_CHANNELS;
use flife_core::{ConfigIssue, CoreError, RunConfig, Tick, ValidatedConfig};
use flife_engine::v3_world::{V3_CHECKPOINT_MAGIC, V3World};
use flife_engine::v4_world::{V4_CHECKPOINT_MAGIC, V4World};
use flife_engine::v5_world::{V5_FILE_MAGIC, V5World};
use flife_engine::v6_world::{V6_FILE_MAGIC, V6World};
use flife_engine::v7_world::{V7_FILE_MAGIC, V7World};
use flife_engine::v8_world::V8State;
use flife_field::v5::{V5_BARRIER_PLANE, V5_ENERGY_PLANE, V5_FIRST_CHEM_PLANE};
use flife_field::v6::{V6_PLANE_CHEM0, V6_PLANE_E_AMB, V6_PLANE_E_ORG};
use flife_field::v7::{V7_PLANE_E_AMB, V7_PLANE_E_ORG, V7_PLANE_SCENT0};
use flife_genome::v8::{INPUT_WEIGHTS, PUSH, RATE};
use flife_manim::{
    BLOOM_SIGMA_POINTS, DOT_RADIUS_MIN_POINTS, HALO_ALPHA, HUD_PLATE_COLOR, HUD_PLATE_OPACITY,
    HUD_TEXT_POINTS, HudFont, Look, SPHERE_SHADING, Viewport, dot_radius_with, halo_factor,
    hud_glyphs, hud_plate, selection_ring_around,
};
use flife_render::v3_projection::v3_organism_rgb;
use flife_render::v4_projection::v4_organism_rgb;
use fmn_codec::CompressionLevel;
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
    CLICK_SLOP_POINTS, KEY_B, KEY_C, KEY_DIGITS, KEY_EQUAL, KEY_ESCAPE, KEY_F, KEY_H,
    KEY_LEFT_BRACKET, KEY_MINUS, KEY_P, KEY_PERIOD, KEY_R, KEY_RIGHT, KEY_RIGHT_BRACKET, KEY_S,
    KEY_SPACE, KEY_T, KEY_W, KEY_ZERO, Surface, scroll_zoom,
};

/// Schema name for live cellular Studio NDJSON records (`v3`–`v7`).
pub const CELLULAR_STUDIO_SCHEMA: &str = "frankenlife.studio.cellular.v1";

const SPEED_STEPS: [u32; 6] = [1, 2, 4, 8, 16, 32];

/// Detected cellular simulation input kind (`v8`..`v3`, preset TOML or sealed checkpoint).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellularKind {
    /// `field-ecology-v8*` preset TOML.
    V8Config,
    /// Sealed `FLV8FILE` checkpoint.
    V8Checkpoint,
    /// `field-ecology-v7*` preset TOML.
    V7Config,
    /// Sealed `FLV7FILE` Checkpoint v10.
    V7Checkpoint,
    /// `field-ecology-v6*` preset TOML.
    V6Config,
    /// Sealed `FLV6FILE` Checkpoint v8.
    V6Checkpoint,
    /// `field-ecology-v5*` preset TOML.
    V5Config,
    /// Sealed `FLV5FILE` Checkpoint v7.
    V5Checkpoint,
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
    /// Whether this session uses 4-channel expressed/genome/trophic coloring (`v7`..`v4`).
    #[must_use]
    pub const fn is_v4(self) -> bool {
        !matches!(self, Self::V3Config | Self::V3Checkpoint)
    }

    /// Whether this input is a sealed checkpoint (`INV-14` refuses founding overrides).
    #[must_use]
    pub const fn is_checkpoint(self) -> bool {
        matches!(
            self,
            Self::V8Checkpoint
                | Self::V7Checkpoint
                | Self::V6Checkpoint
                | Self::V5Checkpoint
                | Self::V4Checkpoint
                | Self::V3Checkpoint
        )
    }
}

/// Inspect `path` and report whether it is a `field-ecology-v7*`..`v3*`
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
    if V8State::is_checkpoint(&raw) {
        return Ok(Some(CellularKind::V8Checkpoint));
    }
    if raw.len() >= 8 {
        if raw[..8] == V7_FILE_MAGIC {
            return Ok(Some(CellularKind::V7Checkpoint));
        }
        if raw[..8] == V6_FILE_MAGIC {
            return Ok(Some(CellularKind::V6Checkpoint));
        }
        if raw[..8] == V5_FILE_MAGIC {
            return Ok(Some(CellularKind::V5Checkpoint));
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
    if cfg.model.starts_with("field-ecology-v8") {
        Ok(Some(CellularKind::V8Config))
    } else if cfg.model.starts_with("field-ecology-v7") {
        Ok(Some(CellularKind::V7Config))
    } else if cfg.model.starts_with("field-ecology-v6") {
        Ok(Some(CellularKind::V6Config))
    } else if cfg.model.starts_with("field-ecology-v5") {
        Ok(Some(CellularKind::V5Config))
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
    /// Optional explicit organism color mode override (from `--color`).
    pub color_override: Option<CellularColorMode>,
    /// Optional explicit field underlay override (from `--field-mapping` / `--no-field`).
    pub field_layer_override: Option<CellularFieldLayer>,
    /// Optional explicit barrier visibility override on live V3–V7 worlds.
    pub show_barriers_override: Option<bool>,
    /// Optional directory for `S`-key live checkpoint saves across V3–V7 (default: current directory).
    pub checkpoint_dir: Option<PathBuf>,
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
            color_override: None,
            field_layer_override: None,
            show_barriers_override: None,
            checkpoint_dir: None,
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
        speed: u32,
        color: &'static str,
        field: &'static str,
        look: &'static str,
        epigenetic_divergence: f64,
        mean_contacts: f64,
        rms_vorticity: f64,
    },
    Checkpoint {
        schema: &'static str,
        tick: u64,
        population: usize,
        path: String,
    },
    Screenshot {
        schema: &'static str,
        tick: u64,
        width: u32,
        height: u32,
        path: String,
    },
    Inspected {
        schema: &'static str,
        tick: u64,
        id: u64,
        lineage: u64,
        generation: u32,
        age_ticks: u32,
        position: [f64; 2],
        energy: f64,
        contacts: u16,
        kin_contacts: u16,
        bite: f32,
        share: f32,
        tracking: bool,
        handed_off: bool,
    },
    /// An inspected v8 organism, which has no contacts and no bite.
    Organism {
        schema: &'static str,
        tick: u64,
        id: u64,
        lineage: u64,
        ticks_since_division: u32,
        position: [f64; 2],
        energy: f64,
        eats: &'a [usize],
        climbs: &'a [usize],
        flees: &'a [usize],
        tracking: bool,
        handed_off: bool,
    },
    Weights {
        schema: &'static str,
        model: &'a str,
        tick: u64,
        id: u64,
        lineage: u64,
        generation: u32,
        parameter_count: usize,
        genome_traits: Vec<f32>,
        weights_f16_bits: Vec<u16>,
    },
    End {
        #[serde(flatten)]
        report: &'a CellularSessionReport,
    },
}

/// Pure read-only single-organism genome & F16 weight dump (`INV-09`).
#[derive(Debug, Clone)]
struct CellularWeightDump {
    tick: u64,
    id: u64,
    lineage: u64,
    /// 0 for models that do not count generations.
    generation: u32,
    genome_traits: Vec<f32>,
    weights_f16_bits: Vec<u16>,
}

/// What a v8 organism inherited, as energy channels, strongest gene first.
#[derive(Debug, Clone, PartialEq, Eq)]
struct V8Chemistry {
    /// Channels it takes up fastest.
    eats: Vec<usize>,
    /// Channels whose gradient it climbs.
    climbs: Vec<usize>,
    /// Channels whose gradient it descends.
    flees: Vec<usize>,
}

impl V8Chemistry {
    fn of(genome: &[u16]) -> Self {
        let strongest = |first: usize, sign: f32| {
            let mut genes: Vec<(f32, usize)> = genome
                .iter()
                .skip(first)
                .take(V8_CHANNELS as usize)
                .enumerate()
                .map(|(channel, &bits)| (sign * F16::from_bits(bits).to_f32(), channel))
                .filter(|(gene, _)| *gene > 0.0)
                .collect();
            genes.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            genes
                .into_iter()
                .take(3)
                .map(|(_, channel)| channel)
                .collect()
        };
        Self {
            eats: strongest(RATE, 1.0),
            climbs: strongest(PUSH, 1.0),
            flees: strongest(PUSH, -1.0),
        }
    }
}

/// Pure read-only cellular organism inspection snapshot (`INV-09`).
#[derive(Debug, Clone, PartialEq)]
struct CellularInspection {
    tick: u64,
    id: u64,
    lineage: u64,
    generation: u32,
    age_ticks: u32,
    position: [f64; 2],
    energy: f64,
    radius: f64,
    contacts: u16,
    kin_contacts: u16,
    bite: f32,
    share: f32,
    handed_off: bool,
    /// Only v8 organisms have one; the contact fields then mean nothing.
    chemistry: Option<V8Chemistry>,
}

impl CellularInspection {
    fn of_v8(engine: &V8MetalWorld, one: &V8Specimen, handed_off: bool) -> Self {
        let v8 = engine.config().config().v8.as_ref();
        Self {
            tick: engine.tick(),
            id: one.cell.id,
            lineage: one.cell.lineage,
            generation: 0,
            age_ticks: one.cell.age,
            position: one.cell.pos.map(f64::from),
            energy: f64::from(one.cell.energy),
            radius: v8.map_or(0.0, |v8| v8.visual.cell_radius),
            contacts: 0,
            kin_contacts: 0,
            bite: 0.0,
            share: 0.0,
            handed_off,
            chemistry: Some(V8Chemistry::of(&one.genome)),
        }
    }

    fn record(&self, tracking: bool) -> CellularRecord<'_> {
        if let Some(chemistry) = &self.chemistry {
            return CellularRecord::Organism {
                schema: CELLULAR_STUDIO_SCHEMA,
                tick: self.tick,
                id: self.id,
                lineage: self.lineage,
                ticks_since_division: self.age_ticks,
                position: self.position,
                energy: self.energy,
                eats: &chemistry.eats,
                climbs: &chemistry.climbs,
                flees: &chemistry.flees,
                tracking,
                handed_off: self.handed_off,
            };
        }
        CellularRecord::Inspected {
            schema: CELLULAR_STUDIO_SCHEMA,
            tick: self.tick,
            id: self.id,
            lineage: self.lineage,
            generation: self.generation,
            age_ticks: self.age_ticks,
            position: self.position,
            energy: self.energy,
            contacts: self.contacts,
            kin_contacts: self.kin_contacts,
            bite: self.bite,
            share: self.share,
            tracking,
            handed_off: self.handed_off,
        }
    }

    /// The banner shown when tracking passes to a living relative.
    fn heir_banner(&self) -> String {
        match self.chemistry {
            Some(_) => format!("track -> relative #{}", self.id),
            None => format!("track -> heir #{} (gen {})", self.id, self.generation),
        }
    }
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
    id: u64,
    lineage: u64,
    generation: u32,
    age_ticks: u32,
    x: f32,
    y: f32,
    /// Optional per-organism dynamic world radius (`<= 0.0` uses global `snap.cell_radius`).
    radius: f32,
    energy: f32,
    energy_norm: f32,
    contacts: u16,
    kin_contacts: u16,
    share: f32,
    c_eff4: [f32; 4],
    c_base4: [f32; 4],
    armor: f32,
    bite: f32,
    a_v3: [f64; 8],
    h_v3: [f32; 8],
    lineage_slot: u16,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct V7RenderRequest {
    width: u32,
    height: u32,
    cam_x: f32,
    cam_y: f32,
    view_w: f32,
    view_h: f32,
    style: V7RenderStyle,
    color_mode: V7ColorMode,
    show_barriers: bool,
    exposure: f32,
}

struct GpuRgbaFrame {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    req: V7RenderRequest,
}

struct CellularSnapshot {
    tick: u64,
    population: usize,
    gx: u32,
    gy: u32,
    cell_radius: f64,
    orgs: Vec<LiveOrgRow>,
    gpu_frame: Option<GpuRgbaFrame>,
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

struct SavedCkptNotice {
    tick: u64,
    population: usize,
    path: String,
    is_error: bool,
}

enum WeightDumpNotice {
    Dumped(CellularWeightDump),
    Missing,
    Error(String),
}

struct SharedState {
    running: AtomicBool,
    stop: AtomicBool,
    step_budget: AtomicU64,
    steps_per_batch: AtomicU32,
    want_snapshot: AtomicBool,
    save_ckpt: AtomicBool,
    committed_ticks: AtomicU64,
    v7_track_gen: AtomicU64,
    checkpoint_dir: PathBuf,
    v7_req: Mutex<V7RenderRequest>,
    /// `(track_gen, [wx, wy, max_radius])` requested by UI primary click on V7Metal.
    v7_inspect_pick: Mutex<Option<(u64, [f64; 3])>>,
    /// `(track_gen, id, fallback_lineage)` active on V7Metal; generational CAS prevents worker/UI races.
    v7_inspect_track: Mutex<Option<(u64, u64, Option<u64>)>>,
    /// `(track_gen, seq, inspection)` published by worker to UI.
    v7_inspected: Mutex<Option<(u64, u64, Option<CellularInspection>)>>,
    /// Organism `id` whose full weights were requested via `W`.
    weight_dump_req: Mutex<Option<u64>>,
    /// Result of an explicit `W` weight dump.
    weight_dump_res: Mutex<Option<WeightDumpNotice>>,
    latest: Mutex<Option<Arc<CellularSnapshot>>>,
    ckpt_notice: Mutex<Option<SavedCkptNotice>>,
    worker_error: Mutex<Option<String>>,
}

enum CellularEngine {
    V8Metal {
        engine: Box<V8MetalWorld>,
        /// The inspected organism's slot, which it keeps for life.
        watched: Option<usize>,
    },
    V7Metal {
        engine: Box<V7MetalWorld>,
        gx: u32,
        gy: u32,
        cell_radius: f64,
    },
    V7Cpu {
        world: Box<V7World>,
    },
    V6Metal {
        engine: Box<V6MetalWorld>,
        validated: ValidatedConfig,
        gx: u32,
        gy: u32,
        e_scale: f64,
        cell_radius: f64,
        barrier_f32: Vec<f32>,
    },
    V6Cpu {
        world: Box<V6World>,
    },
    V5Metal {
        engine: Box<V5MetalWorld>,
        validated: ValidatedConfig,
        gx: u32,
        gy: u32,
        e_scale: f64,
        cell_radius: f64,
    },
    V5Cpu {
        world: Box<V5World>,
    },
    V4Metal {
        engine: Box<MetalV4Engine>,
        validated: ValidatedConfig,
        gx: u32,
        gy: u32,
        e_scale: f64,
        cell_radius: f64,
    },
    V4Cpu {
        world: Box<V4World>,
    },
    V3Metal {
        engine: Box<MetalV3Engine>,
        validated: ValidatedConfig,
        gx: u32,
        gy: u32,
        e_scale: f64,
        cell_radius: f64,
    },
    V3Cpu {
        world: Box<V3World>,
    },
}

fn fold_v6_chem8_to_4(c: &[f32; 8]) -> [f32; 4] {
    let mut v = [
        c[0] + 0.55 * c[4],
        c[1] + 0.55 * c[5],
        c[2] + 0.55 * c[6],
        c[3] + 0.55 * c[7],
    ];
    let n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    if n2 > 1e-12 && n2.is_finite() {
        let inv = n2.sqrt().recip();
        for x in &mut v {
            *x *= inv;
        }
    }
    v
}

fn tmp_path_for(out: &Path) -> Result<PathBuf, CoreError> {
    static ATOMIC_SEQ: AtomicU64 = AtomicU64::new(0);
    let Some(base_name) = out.file_name() else {
        return Err(CoreError::StorageFailed {
            operation: "stage file atomically",
            path: out.display().to_string(),
            reason: "output path has no file name".to_owned(),
        });
    };
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut tmp_name = base_name.to_os_string();
    tmp_name.push(format!(".tmp.{}.{seq}", std::process::id()));
    Ok(out.with_file_name(tmp_name))
}

fn write_bytes_atomic(out: &Path, op: &'static str, bytes: &[u8]) -> Result<(), CoreError> {
    let tmp = tmp_path_for(out)?;
    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(CoreError::StorageFailed {
            operation: op,
            path: tmp.display().to_string(),
            reason: err.to_string(),
        });
    }
    std::fs::rename(&tmp, out).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        CoreError::StorageFailed {
            operation: "publish file atomically",
            path: out.display().to_string(),
            reason: e.to_string(),
        }
    })
}

fn save_rgba8_png_atomic(
    dir: &Path,
    model_tag: &str,
    tick: u64,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<PathBuf, CoreError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| CoreError::NumericalInvalid {
            quantity: "studio screenshot dimensions",
            detail: format!("overflowing PNG dimensions {width}x{height}"),
        })?;
    if width == 0 || height == 0 || rgba.len() != expected {
        return Err(CoreError::LayoutMismatch {
            buffer: "studio screenshot rgba8",
            detail: format!(
                "expected {expected} bytes for {width}x{height} RGBA8, got {}",
                rgba.len()
            ),
        });
    }
    if !dir.as_os_str().is_empty() {
        std::fs::create_dir_all(dir).map_err(|e| CoreError::StorageFailed {
            operation: "create screenshot directory",
            path: dir.display().to_string(),
            reason: e.to_string(),
        })?;
    }
    let out = dir.join(format!("studio_{model_tag}_tick_{tick:08}.png"));
    let png = fmn_codec::png::encode_rgba8(width, height, rgba, CompressionLevel::Fast);
    write_bytes_atomic(&out, "write studio PNG screenshot", &png)?;
    Ok(out)
}

fn inspection_from_row(tick: u64, row: &LiveOrgRow, handed_off: bool) -> CellularInspection {
    CellularInspection {
        tick,
        id: row.id,
        lineage: row.lineage,
        generation: row.generation,
        age_ticks: row.age_ticks,
        position: [f64::from(row.x), f64::from(row.y)],
        energy: f64::from(row.energy),
        radius: f64::from(row.radius),
        contacts: row.contacts,
        kin_contacts: row.kin_contacts,
        bite: row.bite,
        share: row.share,
        handed_off,
        chemistry: None,
    }
}

/// Convert a logical pointer position into a world coordinate for organism picking.
///
/// Rejects clicks outside the rendered world window (letterbox/pillarbox margins), and on
/// non-wrapping `benthic` layouts (`clamp_y == true`) rejects clicks in the out-of-bounds
/// sky/seabed void rather than wrapping Y onto the opposite edge.
fn pick_world_point(
    viewport: &Viewport,
    point: [f64; 2],
    logical_size: [f64; 2],
    clamp_y: bool,
) -> Option<[f64; 2]> {
    let world_pt = viewport.logical_to_world(point, logical_size)?;
    if !clamp_y {
        return Some(world_pt);
    }
    let drawable = viewport.logical_to_drawable(point, logical_size)?;
    let [dw, dh] = viewport.drawable();
    let cur = viewport.center();
    let scale = viewport.scale();
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let raw_y = cur[1] + (drawable[1] - 0.5 * f64::from(dh)) / scale;
    let extent = viewport.extent();
    let _ = dw;
    if raw_y >= 0.0 && raw_y < extent[1] {
        Some([world_pt[0], raw_y])
    } else {
        None
    }
}

fn inspect_nearest_in_rows(
    tick: u64,
    rows: &[LiveOrgRow],
    wx: f64,
    wy: f64,
    max_radius: f64,
    world: [f64; 2],
    clamp_y: bool,
) -> Option<CellularInspection> {
    if !wx.is_finite()
        || !wy.is_finite()
        || !max_radius.is_finite()
        || max_radius < 0.0
        || !world[0].is_finite()
        || !world[1].is_finite()
        || world[0] <= 0.0
        || world[1] <= 0.0
    {
        return None;
    }
    let qx = wx.rem_euclid(world[0]);
    let qy = if clamp_y { wy } else { wy.rem_euclid(world[1]) };
    let max_r2 = max_radius * max_radius;
    let mut best: Option<(usize, f64, u64)> = None;
    for (i, r) in rows.iter().enumerate() {
        let ox = f64::from(r.x);
        let oy = f64::from(r.y);
        if !ox.is_finite() || !oy.is_finite() {
            continue;
        }
        let mut dx = (ox - qx).abs();
        if dx > 0.5 * world[0] {
            dx = world[0] - dx;
        }
        let mut dy = (oy - qy).abs();
        if !clamp_y && dy > 0.5 * world[1] {
            dy = world[1] - dy;
        }
        let d2 = dx * dx + dy * dy;
        if d2 <= max_r2 {
            let replace = match best {
                None => true,
                Some((_, best_d2, best_id)) => d2 < best_d2 || (d2 == best_d2 && r.id < best_id),
            };
            if replace {
                best = Some((i, d2, r.id));
            }
        }
    }
    best.map(|(i, _, _)| inspection_from_row(tick, &rows[i], false))
}

fn inspect_by_id_in_rows(
    tick: u64,
    rows: &[LiveOrgRow],
    id: u64,
    fallback_lineage: Option<u64>,
) -> Option<CellularInspection> {
    let mut best_heir: Option<(usize, f32, u64)> = None;
    for (i, r) in rows.iter().enumerate() {
        if r.id == id {
            return Some(inspection_from_row(tick, r, false));
        }
        if let Some(target_lin) = fallback_lineage
            && r.lineage == target_lin
        {
            if !r.energy.is_finite() {
                continue;
            }
            let replace = match best_heir {
                None => true,
                Some((_, best_e, best_id)) => {
                    r.energy > best_e || (r.energy == best_e && r.id < best_id)
                }
            };
            if replace {
                best_heir = Some((i, r.energy, r.id));
            }
        }
    }
    best_heir.map(|(i, _, _)| inspection_from_row(tick, &rows[i], true))
}

impl CellularEngine {
    fn step_batch(&mut self, steps: u32) -> Result<u64, CoreError> {
        let n = u64::from(steps.max(1));
        match self {
            Self::V8Metal { engine, .. } => engine.run(n)?,
            Self::V7Metal { engine, .. } => {
                if n == 1 {
                    engine.step()?;
                } else {
                    engine.step_n(n)?;
                }
            }
            Self::V7Cpu { world } => {
                for _ in 0..n {
                    let _ = world.step()?;
                }
            }
            Self::V6Metal { engine, .. } => {
                if n == 1 {
                    engine.step()?;
                } else {
                    engine.step_n(n)?;
                }
            }
            Self::V6Cpu { world } => {
                for _ in 0..n {
                    let _ = world.step()?;
                }
            }
            Self::V5Metal { engine, .. } => {
                if n == 1 {
                    engine.step()?;
                } else {
                    engine.step_many(n)?;
                }
            }
            Self::V5Cpu { world } => {
                for _ in 0..n {
                    let _ = world.step()?;
                }
            }
            Self::V4Metal { engine, .. } => {
                for _ in 0..n {
                    engine.step_one()?;
                }
            }
            Self::V4Cpu { world } => {
                for _ in 0..n {
                    let _ = world.step()?;
                }
            }
            Self::V3Metal { engine, .. } => {
                for _ in 0..n {
                    engine.step_one()?;
                }
            }
            Self::V3Cpu { world } => {
                for _ in 0..n {
                    let _ = world.step()?;
                }
            }
        }
        Ok(n)
    }

    fn save_checkpoint_in(&self, dir: &Path) -> Result<(u64, usize, PathBuf), CoreError> {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| CoreError::StorageFailed {
                operation: "create checkpoint directory",
                path: dir.display().to_string(),
                reason: e.to_string(),
            })?;
        }
        match self {
            Self::V8Metal { engine, .. } => {
                let state = engine.state()?;
                let out = dir.join(format!("studio_v8_tick_{:08}.flv8", state.tick));
                let bytes = state.encode(engine.config());
                write_bytes_atomic(&out, "write a v8 checkpoint", &bytes)?;
                Ok((state.tick, state.population(), out))
            }
            Self::V7Metal { engine, .. } => {
                let tick = engine.tick();
                let (planes, next_id, orgs) = engine.snapshot_full()?;
                let pop = orgs.len();
                let mut tmp = V7World::new(engine.config().clone())?;
                tmp.replace_state(Tick::new(tick), next_id, planes, v7_from_metal_orgs(orgs))?;
                let out = dir.join(format!("studio_v7_tick_{tick:08}.flv7"));
                tmp.save_checkpoint_file(&out)?;
                Ok((tick, pop, out))
            }
            Self::V7Cpu { world } => {
                let tick = world.tick().get();
                let pop = world.organisms().len();
                let out = dir.join(format!("studio_v7_tick_{tick:08}.flv7"));
                world.save_checkpoint_file(&out)?;
                Ok((tick, pop, out))
            }
            Self::V6Metal {
                engine, validated, ..
            } => {
                let tick = engine.tick();
                let (planes, next_id, orgs) = engine.snapshot_full()?;
                let pop = orgs.len();
                let mut tmp = V6World::new(validated.clone())?;
                tmp.replace_state(Tick::new(tick), next_id, planes, v6_metal_to_cpu_orgs(orgs))?;
                let out = dir.join(format!("studio_v6_tick_{tick:08}.flv6"));
                write_bytes_atomic(&out, "write Checkpoint v8", &tmp.encode_checkpoint_v8())?;
                Ok((tick, pop, out))
            }
            Self::V6Cpu { world } => {
                let tick = world.tick().get();
                let pop = world.organisms().len();
                let out = dir.join(format!("studio_v6_tick_{tick:08}.flv6"));
                write_bytes_atomic(&out, "write Checkpoint v8", &world.encode_checkpoint_v8())?;
                Ok((tick, pop, out))
            }
            Self::V5Metal {
                engine, validated, ..
            } => {
                let tmp = v5_metal_to_world(engine, validated.clone())?;
                let tick = tmp.tick().get();
                let pop = tmp.organisms().len();
                let out = dir.join(format!("studio_v5_tick_{tick:08}.flv5"));
                write_bytes_atomic(&out, "write Checkpoint v7", &tmp.encode_checkpoint_v7())?;
                Ok((tick, pop, out))
            }
            Self::V5Cpu { world } => {
                let tick = world.tick().get();
                let pop = world.organisms().len();
                let out = dir.join(format!("studio_v5_tick_{tick:08}.flv5"));
                write_bytes_atomic(&out, "write Checkpoint v7", &world.encode_checkpoint_v7())?;
                Ok((tick, pop, out))
            }
            Self::V4Metal {
                engine, validated, ..
            } => {
                let tmp = v4_metal_to_world(engine, validated.clone())?;
                let tick = tmp.tick().get();
                let pop = tmp.organisms().len();
                let out = dir.join(format!("studio_v4_tick_{tick:08}.v6"));
                write_bytes_atomic(&out, "write Checkpoint v6", &tmp.encode_checkpoint_v6())?;
                Ok((tick, pop, out))
            }
            Self::V4Cpu { world } => {
                let tick = world.tick().get();
                let pop = world.organisms().len();
                let out = dir.join(format!("studio_v4_tick_{tick:08}.v6"));
                write_bytes_atomic(&out, "write Checkpoint v6", &world.encode_checkpoint_v6())?;
                Ok((tick, pop, out))
            }
            Self::V3Metal {
                engine, validated, ..
            } => {
                let tmp = v3_metal_to_world(engine, validated.clone())?;
                let tick = tmp.tick().get();
                let pop = tmp.organisms().len();
                let out = dir.join(format!("studio_v3_tick_{tick:08}.v4"));
                write_bytes_atomic(&out, "write Checkpoint v4", &tmp.encode_checkpoint_v4())?;
                Ok((tick, pop, out))
            }
            Self::V3Cpu { world } => {
                let tick = world.tick().get();
                let pop = world.organisms().len();
                let out = dir.join(format!("studio_v3_tick_{tick:08}.v4"));
                write_bytes_atomic(&out, "write Checkpoint v4", &world.encode_checkpoint_v4())?;
                Ok((tick, pop, out))
            }
        }
    }

    fn dump_weights_by_id(&self, id: u64) -> Result<Option<CellularWeightDump>, CoreError> {
        match self {
            Self::V8Metal { engine, .. } => {
                let slot = engine.cells()?.iter().position(|cell| cell.id == id);
                let one = slot.map_or(Ok(None), |slot| engine.specimen(slot))?;
                Ok(one.map(|one| {
                    let (chemistry, weights) = one.genome.split_at(INPUT_WEIGHTS);
                    CellularWeightDump {
                        tick: engine.tick(),
                        id,
                        lineage: one.cell.lineage,
                        generation: 0,
                        genome_traits: chemistry
                            .iter()
                            .map(|&bits| F16::from_bits(bits).to_f32())
                            .collect(),
                        weights_f16_bits: weights.to_vec(),
                    }
                }))
            }
            Self::V7Metal { engine, .. } => {
                let tick = engine.tick();
                Ok(engine.inspect_organism_weights(id)?.map(|o| {
                    let mut traits = Vec::with_capacity(20);
                    traits.extend_from_slice(&o.gene_id);
                    traits.extend_from_slice(&o.interact_k);
                    CellularWeightDump {
                        tick,
                        id: o.id,
                        lineage: o.lineage,
                        generation: o.generation,
                        genome_traits: traits,
                        weights_f16_bits: o.weights_f16,
                    }
                }))
            }
            Self::V7Cpu { world } => {
                let tick = world.tick().get();
                Ok(world
                    .organisms()
                    .iter()
                    .find(|o| o.id.get() == id)
                    .map(|o| {
                        let mut traits = Vec::with_capacity(20);
                        traits.extend_from_slice(&o.genome.gene_id);
                        traits.extend_from_slice(&o.genome.interact_k);
                        CellularWeightDump {
                            tick,
                            id: o.id.get(),
                            lineage: o.lineage.get(),
                            generation: o.generation,
                            genome_traits: traits,
                            weights_f16_bits: o.genome.weights_f16.clone(),
                        }
                    }))
            }
            Self::V6Metal { engine, .. } => {
                let tick = engine.tick();
                Ok(engine
                    .inspect_organism_weights(id)?
                    .map(|o| CellularWeightDump {
                        tick,
                        id: o.id,
                        lineage: o.lineage,
                        generation: o.generation,
                        genome_traits: o.base_chem.to_vec(),
                        weights_f16_bits: o.weights_f16,
                    }))
            }
            Self::V6Cpu { world } => {
                let tick = world.tick().get();
                Ok(world
                    .organisms()
                    .iter()
                    .find(|o| o.id.get() == id)
                    .map(|o| CellularWeightDump {
                        tick,
                        id: o.id.get(),
                        lineage: o.lineage.get(),
                        generation: o.generation,
                        genome_traits: o.genome.base_chem.to_vec(),
                        weights_f16_bits: o.genome.weights_f16.clone(),
                    }))
            }
            Self::V5Metal { engine, .. } => {
                let tick = engine.tick();
                Ok(engine
                    .inspect_organism_weights(id)?
                    .map(|o| CellularWeightDump {
                        tick,
                        id: o.id,
                        lineage: o.lineage,
                        generation: o.generation,
                        genome_traits: o.base_chem.to_vec(),
                        weights_f16_bits: o.weights_f16,
                    }))
            }
            Self::V5Cpu { world } => {
                let tick = world.tick().get();
                Ok(world
                    .organisms()
                    .iter()
                    .find(|o| o.id.get() == id)
                    .map(|o| CellularWeightDump {
                        tick,
                        id: o.id.get(),
                        lineage: o.lineage.get(),
                        generation: o.generation,
                        genome_traits: o.genome.base_chem.to_vec(),
                        weights_f16_bits: o.genome.weights_f16.clone(),
                    }))
            }
            Self::V4Metal { engine, .. } => {
                let tick = engine.tick();
                Ok(engine
                    .inspect_organism_weights(id)?
                    .map(|o| CellularWeightDump {
                        tick,
                        id: o.id,
                        lineage: o.lineage,
                        generation: 0,
                        genome_traits: o.base_chem.to_vec(),
                        weights_f16_bits: o.weights_f16,
                    }))
            }
            Self::V4Cpu { world } => {
                let tick = world.tick().get();
                Ok(world
                    .organisms()
                    .iter()
                    .find(|o| o.id.get() == id)
                    .map(|o| CellularWeightDump {
                        tick,
                        id: o.id.get(),
                        lineage: o.lineage.get(),
                        generation: 0,
                        genome_traits: o.genome.base_chem.to_vec(),
                        weights_f16_bits: o.genome.weights_f16.clone(),
                    }))
            }
            Self::V3Metal { engine, .. } => {
                let tick = engine.tick();
                Ok(engine
                    .inspect_organism_weights(id)?
                    .map(|o| CellularWeightDump {
                        tick,
                        id: o.id,
                        lineage: o.lineage,
                        generation: o.generation,
                        genome_traits: o.affinity.iter().map(|&v| v as f32).collect(),
                        weights_f16_bits: o.weights_f16.iter().map(|w| w.to_bits()).collect(),
                    }))
            }
            Self::V3Cpu { world } => {
                let tick = world.tick().get();
                Ok(world
                    .organisms()
                    .iter()
                    .find(|o| o.id.get() == id)
                    .map(|o| CellularWeightDump {
                        tick,
                        id: o.id.get(),
                        lineage: o.lineage.get(),
                        generation: o.generation.get(),
                        genome_traits: o.genome.affinity.iter().map(|&v| v as f32).collect(),
                        weights_f16_bits: o
                            .genome
                            .weights_f16
                            .iter()
                            .map(|w| w.to_bits())
                            .collect(),
                    }))
            }
        }
    }

    /// The organism nearest to a click, read from a world that lives on the device.
    fn inspect_nearest_on_device(
        &mut self,
        wx: f64,
        wy: f64,
        max_radius: f64,
    ) -> Result<Option<CellularInspection>, CoreError> {
        if let Self::V8Metal { engine, watched } = self {
            *watched = engine.nearest([wx as f32, wy as f32], max_radius as f32)?;
            let one = watched.map_or(Ok(None), |slot| engine.specimen(slot))?;
            return Ok(one.map(|one| CellularInspection::of_v8(engine, &one, false)));
        }
        let Self::V7Metal {
            engine,
            cell_radius,
            ..
        } = self
        else {
            return Ok(None);
        };
        let tick = engine.tick();
        Ok(engine
            .inspect_nearest_organism(wx as f32, wy as f32, max_radius as f32)?
            .map(|c| CellularInspection {
                tick,
                id: c.id,
                lineage: c.lineage,
                generation: c.generation,
                age_ticks: c.age_ticks,
                position: [f64::from(c.pos[0]), f64::from(c.pos[1])],
                energy: f64::from(c.energy),
                radius: *cell_radius,
                contacts: c.contacts,
                kin_contacts: c.kin_contacts,
                bite: c.bite,
                share: c.share,
                handed_off: false,
                chemistry: None,
            }))
    }

    /// Organism `id` as it is now, or, once it is dead, the best-fed living
    /// member of `fallback_lineage`.
    fn inspect_by_id_on_device(
        &mut self,
        id: u64,
        fallback_lineage: Option<u64>,
    ) -> Result<Option<CellularInspection>, CoreError> {
        if let Self::V8Metal { engine, watched } = self {
            let one = watched.map_or(Ok(None), |slot| engine.specimen(slot))?;
            if let Some(one) = one.filter(|one| one.cell.id == id) {
                return Ok(Some(CellularInspection::of_v8(engine, &one, false)));
            }
            let cells = engine.cells()?;
            let living = || cells.iter().enumerate().filter(|(_, cell)| cell.alive());
            let itself = living().find(|(_, cell)| cell.id == id);
            let relative = || {
                living()
                    .filter(|(_, cell)| Some(cell.lineage) == fallback_lineage)
                    .max_by(|(_, a), (_, b)| a.energy.total_cmp(&b.energy).then(b.id.cmp(&a.id)))
            };
            *watched = itself.or_else(relative).map(|(slot, _)| slot);
            let one = watched.map_or(Ok(None), |slot| engine.specimen(slot))?;
            return Ok(one.map(|one| CellularInspection::of_v8(engine, &one, one.cell.id != id)));
        }
        let Self::V7Metal {
            engine,
            cell_radius,
            ..
        } = self
        else {
            return Ok(None);
        };
        let tick = engine.tick();
        Ok(engine
            .inspect_organism_by_id(id, fallback_lineage)?
            .map(|(c, handed_off)| CellularInspection {
                tick,
                id: c.id,
                lineage: c.lineage,
                generation: c.generation,
                age_ticks: c.age_ticks,
                position: [f64::from(c.pos[0]), f64::from(c.pos[1])],
                energy: f64::from(c.energy),
                radius: *cell_radius,
                contacts: c.contacts,
                kin_contacts: c.kin_contacts,
                bite: c.bite,
                share: c.share,
                handed_off,
                chemistry: None,
            }))
    }

    fn snapshot(&mut self, v7_req: V7RenderRequest) -> Result<CellularSnapshot, CoreError> {
        match self {
            Self::V8Metal { engine, .. } => {
                // V8 lengths are grid cells, so the camera's world window is the view's.
                let rgba = engine.render(&V8View {
                    width: v7_req.width,
                    height: v7_req.height,
                    centre: [v7_req.cam_x, v7_req.cam_y],
                    scale: v7_req.width as f32 / v7_req.view_w,
                    exposure: v7_req.exposure,
                })?;
                let counters = engine.counters()?;
                let world = &engine.config().config().world;
                Ok(CellularSnapshot {
                    tick: counters.tick,
                    population: counters.population as usize,
                    gx: world.grid_width,
                    gy: world.grid_height,
                    cell_radius: 0.0,
                    orgs: Vec::new(),
                    gpu_frame: Some(GpuRgbaFrame {
                        width: v7_req.width,
                        height: v7_req.height,
                        rgba,
                        req: v7_req,
                    }),
                    energy: Vec::new(),
                    barrier: Vec::new(),
                    pressure: Vec::new(),
                    vorticity: Vec::new(),
                    morph0: Vec::new(),
                    morph1: Vec::new(),
                    morph2: Vec::new(),
                    protease: Vec::new(),
                    epi_div: 0.0,
                    mean_contacts: 0.0,
                    rms_vorticity: 0.0,
                })
            }
            Self::V7Metal {
                engine,
                gx,
                gy,
                cell_radius,
            } => {
                // Zero-readback GPU-native widescreen 3D specular beveled-Voronoi / darkfield / SDF granite render (`INV-09` pure).
                let rgba = engine.render_frame_viewport_rgba8(
                    v7_req.width,
                    v7_req.height,
                    v7_req.cam_x,
                    v7_req.cam_y,
                    v7_req.view_w,
                    v7_req.view_h,
                    v7_req.style,
                    v7_req.color_mode,
                    v7_req.show_barriers,
                    v7_req.exposure,
                )?;
                Ok(CellularSnapshot {
                    tick: engine.tick(),
                    population: engine.population(),
                    gx: *gx,
                    gy: *gy,
                    cell_radius: *cell_radius,
                    orgs: Vec::new(),
                    gpu_frame: Some(GpuRgbaFrame {
                        width: v7_req.width,
                        height: v7_req.height,
                        rgba,
                        req: v7_req,
                    }),
                    energy: Vec::new(),
                    barrier: Vec::new(),
                    pressure: Vec::new(),
                    vorticity: Vec::new(),
                    morph0: Vec::new(),
                    morph1: Vec::new(),
                    morph2: Vec::new(),
                    protease: Vec::new(),
                    epi_div: 0.0,
                    mean_contacts: 0.0,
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
                        id: o.id.get(),
                        lineage: o.lineage.get(),
                        generation: o.generation,
                        age_ticks: o.age_ticks,
                        x: o.pos[0] as f32,
                        y: o.pos[1] as f32,
                        radius: 0.0,
                        energy: o.energy as f32,
                        energy_norm: en,
                        contacts: o.last_contacts,
                        kin_contacts: o.last_kin_contacts,
                        share: o.last_share,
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
                let energy: Vec<f32> = e_amb.iter().zip(e_org.iter()).map(|(a, b)| a + b).collect();
                let barrier: Vec<f32> = world
                    .field
                    .barrier
                    .iter()
                    .map(|&b| if b != 0 { 1.0_f32 } else { 0.0_f32 })
                    .collect();
                let morph0 =
                    planes[V7_PLANE_SCENT0 * cells_n..(V7_PLANE_SCENT0 + 1) * cells_n].to_vec();
                let morph1 = planes
                    [(V7_PLANE_SCENT0 + 1) * cells_n..(V7_PLANE_SCENT0 + 2) * cells_n]
                    .to_vec();
                let morph2 = planes
                    [(V7_PLANE_SCENT0 + 2) * cells_n..(V7_PLANE_SCENT0 + 3) * cells_n]
                    .to_vec();
                let population = orgs.len();
                Ok(CellularSnapshot {
                    tick: world.tick().get(),
                    population,
                    gx,
                    gy,
                    cell_radius,
                    orgs,
                    gpu_frame: None,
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
            Self::V6Metal {
                engine,
                gx,
                gy,
                e_scale,
                cell_radius,
                barrier_f32,
                ..
            } => {
                let cells_n = (*gx as usize) * (*gy as usize);
                let r_orgs = engine.snapshot_render_cells()?;
                let field = engine.snapshot_field()?;
                let mut orgs = Vec::with_capacity(r_orgs.len());
                let mut epi_sum = 0.0_f64;
                let mut contact_sum = 0.0_f64;
                for o in &r_orgs {
                    let mut d2 = 0.0_f64;
                    for k in 0..8 {
                        let d = f64::from(o.expressed_chem[k]) - f64::from(o.base_chem[k]);
                        d2 += d * d;
                    }
                    epi_sum += d2.sqrt();
                    contact_sum += f64::from(o.contacts);
                    let en = (f64::from(o.energy) / (f64::from(o.energy) + *e_scale))
                        .clamp(0.0, 1.0) as f32;
                    orgs.push(LiveOrgRow {
                        id: o.id,
                        lineage: o.lineage,
                        generation: o.generation,
                        age_ticks: o.age_ticks,
                        x: o.pos[0],
                        y: o.pos[1],
                        radius: o.radius,
                        energy: o.energy,
                        energy_norm: en,
                        contacts: o.contacts,
                        kin_contacts: 0,
                        share: 0.0,
                        c_eff4: fold_v6_chem8_to_4(&o.expressed_chem),
                        c_base4: fold_v6_chem8_to_4(&o.base_chem),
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
                let e_amb = &field[V6_PLANE_E_AMB * cells_n..(V6_PLANE_E_AMB + 1) * cells_n];
                let e_org = &field[V6_PLANE_E_ORG * cells_n..(V6_PLANE_E_ORG + 1) * cells_n];
                let energy: Vec<f32> = e_amb.iter().zip(e_org.iter()).map(|(a, b)| a + b).collect();
                let morph0 =
                    field[V6_PLANE_CHEM0 * cells_n..(V6_PLANE_CHEM0 + 1) * cells_n].to_vec();
                let morph1 =
                    field[(V6_PLANE_CHEM0 + 1) * cells_n..(V6_PLANE_CHEM0 + 2) * cells_n].to_vec();
                let morph2 =
                    field[(V6_PLANE_CHEM0 + 2) * cells_n..(V6_PLANE_CHEM0 + 3) * cells_n].to_vec();
                let population = orgs.len();
                Ok(CellularSnapshot {
                    tick: engine.tick(),
                    population,
                    gx: *gx,
                    gy: *gy,
                    cell_radius: *cell_radius,
                    orgs,
                    gpu_frame: None,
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
            Self::V6Cpu { world } => {
                let cfg = world.validated().config();
                let gx = cfg.world.grid_width;
                let gy = cfg.world.grid_height;
                let cells_n = (gx as usize) * (gy as usize);
                let e_scale = cfg.sensors.internal_energy_scale.max(1e-6);
                let cell_radius = world.v6_config().tissue.base_radius;
                let mut orgs = Vec::with_capacity(world.organisms().len());
                let mut epi_sum = 0.0_f64;
                let mut contact_sum = 0.0_f64;
                for o in world.organisms() {
                    let mut d2 = 0.0_f64;
                    for k in 0..8 {
                        let d = f64::from(o.expressed_chem[k]) - f64::from(o.genome.base_chem[k]);
                        d2 += d * d;
                    }
                    epi_sum += d2.sqrt();
                    contact_sum += f64::from(o.last_contacts);
                    let en = (o.energy / (o.energy + e_scale)).clamp(0.0, 1.0) as f32;
                    orgs.push(LiveOrgRow {
                        id: o.id.get(),
                        lineage: o.lineage.get(),
                        generation: o.generation,
                        age_ticks: o.age_ticks,
                        x: o.pos[0] as f32,
                        y: o.pos[1] as f32,
                        radius: o.radius as f32,
                        energy: o.energy as f32,
                        energy_norm: en,
                        contacts: o.last_contacts,
                        kin_contacts: 0,
                        share: 0.0,
                        c_eff4: fold_v6_chem8_to_4(&o.expressed_chem),
                        c_base4: fold_v6_chem8_to_4(&o.genome.base_chem),
                        armor: o.last_armor,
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
                let e_amb = &planes[V6_PLANE_E_AMB * cells_n..(V6_PLANE_E_AMB + 1) * cells_n];
                let e_org = &planes[V6_PLANE_E_ORG * cells_n..(V6_PLANE_E_ORG + 1) * cells_n];
                let energy: Vec<f32> = e_amb.iter().zip(e_org.iter()).map(|(a, b)| a + b).collect();
                let barrier: Vec<f32> = world
                    .field
                    .barrier
                    .iter()
                    .map(|&b| if b != 0 { 1.0_f32 } else { 0.0_f32 })
                    .collect();
                let morph0 =
                    planes[V6_PLANE_CHEM0 * cells_n..(V6_PLANE_CHEM0 + 1) * cells_n].to_vec();
                let morph1 =
                    planes[(V6_PLANE_CHEM0 + 1) * cells_n..(V6_PLANE_CHEM0 + 2) * cells_n].to_vec();
                let morph2 =
                    planes[(V6_PLANE_CHEM0 + 2) * cells_n..(V6_PLANE_CHEM0 + 3) * cells_n].to_vec();
                let population = orgs.len();
                Ok(CellularSnapshot {
                    tick: world.tick().get(),
                    population,
                    gx,
                    gy,
                    cell_radius,
                    orgs,
                    gpu_frame: None,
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
            Self::V5Metal {
                engine,
                gx,
                gy,
                e_scale,
                cell_radius,
                ..
            } => {
                let cells_n = (*gx as usize) * (*gy as usize);
                let (field, r_orgs) = engine.download_render_snapshot()?;
                let mut orgs = Vec::with_capacity(r_orgs.len());
                let mut epi_sum = 0.0_f64;
                let mut contact_sum = 0.0_f64;
                for o in &r_orgs {
                    let mut d2 = 0.0_f64;
                    for k in 0..4 {
                        let d = f64::from(o.expressed_chem[k]) - f64::from(o.base_chem[k]);
                        d2 += d * d;
                    }
                    epi_sum += d2.sqrt();
                    let bonds_n = o.bond_slots.iter().filter(|&&s| s != u32::MAX).count();
                    contact_sum += bonds_n as f64;
                    let en = (f64::from(o.energy) / (f64::from(o.energy) + *e_scale))
                        .clamp(0.0, 1.0) as f32;
                    orgs.push(LiveOrgRow {
                        id: o.id,
                        lineage: o.lineage,
                        generation: o.generation,
                        age_ticks: o.age_ticks,
                        x: o.position[0],
                        y: o.position[1],
                        radius: 0.0,
                        energy: o.energy,
                        energy_norm: en,
                        contacts: bonds_n.min(usize::from(u16::MAX)) as u16,
                        kin_contacts: 0,
                        share: 0.0,
                        c_eff4: o.expressed_chem,
                        c_base4: o.base_chem,
                        armor: o.role[2],
                        bite: o.role[1],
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
                let population = orgs.len();
                Ok(CellularSnapshot {
                    tick: engine.tick(),
                    population,
                    gx: *gx,
                    gy: *gy,
                    cell_radius: *cell_radius,
                    orgs,
                    gpu_frame: None,
                    energy: field[V5_ENERGY_PLANE * cells_n..(V5_ENERGY_PLANE + 1) * cells_n]
                        .to_vec(),
                    barrier: field[V5_BARRIER_PLANE * cells_n..(V5_BARRIER_PLANE + 1) * cells_n]
                        .to_vec(),
                    pressure: Vec::new(),
                    vorticity: Vec::new(),
                    morph0: field
                        [V5_FIRST_CHEM_PLANE * cells_n..(V5_FIRST_CHEM_PLANE + 1) * cells_n]
                        .to_vec(),
                    morph1: field
                        [(V5_FIRST_CHEM_PLANE + 1) * cells_n..(V5_FIRST_CHEM_PLANE + 2) * cells_n]
                        .to_vec(),
                    morph2: field
                        [(V5_FIRST_CHEM_PLANE + 2) * cells_n..(V5_FIRST_CHEM_PLANE + 3) * cells_n]
                        .to_vec(),
                    protease: Vec::new(),
                    epi_div: epi_sum * inv_n,
                    mean_contacts: contact_sum * inv_n,
                    rms_vorticity: 0.0,
                })
            }
            Self::V5Cpu { world } => {
                let cfg = world.validated().config();
                let gx = cfg.world.grid_width;
                let gy = cfg.world.grid_height;
                let cells_n = (gx as usize) * (gy as usize);
                let e_scale = cfg.sensors.internal_energy_scale.max(1e-6);
                let cell_radius = world.v5_config().visual.cell_radius_world_units;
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
                    let bonds_n = o.bonds.iter().filter(|b| b.is_active()).count();
                    contact_sum += bonds_n as f64;
                    let en = (o.energy / (o.energy + e_scale)).clamp(0.0, 1.0) as f32;
                    orgs.push(LiveOrgRow {
                        id: o.id.get(),
                        lineage: o.lineage.get(),
                        generation: o.generation,
                        age_ticks: o.age_ticks.min(u64::from(u32::MAX)) as u32,
                        x: o.position[0] as f32,
                        y: o.position[1] as f32,
                        radius: 0.0,
                        energy: o.energy as f32,
                        energy_norm: en,
                        contacts: bonds_n.min(usize::from(u16::MAX)) as u16,
                        kin_contacts: 0,
                        share: 0.0,
                        c_eff4: o.expressed_chem,
                        c_base4: o.genome.base_chem,
                        armor: o.role[2],
                        bite: o.role[1],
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
                let planes = world.field().raw_planes();
                let population = orgs.len();
                Ok(CellularSnapshot {
                    tick: world.tick().get(),
                    population,
                    gx,
                    gy,
                    cell_radius,
                    orgs,
                    gpu_frame: None,
                    energy: planes[V5_ENERGY_PLANE * cells_n..(V5_ENERGY_PLANE + 1) * cells_n]
                        .to_vec(),
                    barrier: planes[V5_BARRIER_PLANE * cells_n..(V5_BARRIER_PLANE + 1) * cells_n]
                        .to_vec(),
                    pressure: Vec::new(),
                    vorticity: Vec::new(),
                    morph0: planes
                        [V5_FIRST_CHEM_PLANE * cells_n..(V5_FIRST_CHEM_PLANE + 1) * cells_n]
                        .to_vec(),
                    morph1: planes
                        [(V5_FIRST_CHEM_PLANE + 1) * cells_n..(V5_FIRST_CHEM_PLANE + 2) * cells_n]
                        .to_vec(),
                    morph2: planes
                        [(V5_FIRST_CHEM_PLANE + 2) * cells_n..(V5_FIRST_CHEM_PLANE + 3) * cells_n]
                        .to_vec(),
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
                ..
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
                        id: o.id,
                        lineage: o.lineage,
                        generation: 0,
                        age_ticks: o.age_ticks,
                        x: o.position[0],
                        y: o.position[1],
                        radius: 0.0,
                        energy: o.energy,
                        energy_norm: en,
                        contacts: o.contact_count.clamp(0.0, f32::from(u16::MAX)) as u16,
                        kin_contacts: 0,
                        share: 0.0,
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
                let population = orgs.len();
                let barrier = s.field[7 * cells..8 * cells].to_vec();
                Ok(CellularSnapshot {
                    tick: s.tick,
                    population,
                    gx: *gx,
                    gy: *gy,
                    cell_radius: *cell_radius,
                    orgs,
                    gpu_frame: None,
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
                let e_scale = world
                    .config()
                    .config()
                    .sensors
                    .internal_energy_scale
                    .max(1e-6);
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
                        id: o.id.get(),
                        lineage: o.lineage.get(),
                        generation: 0,
                        age_ticks: o.age_ticks.min(u64::from(u32::MAX)) as u32,
                        x: o.position[0] as f32,
                        y: o.position[1] as f32,
                        radius: 0.0,
                        energy: o.energy as f32,
                        energy_norm: en,
                        contacts: o.contact_count.clamp(0.0, f32::from(u16::MAX)) as u16,
                        kin_contacts: 0,
                        share: 0.0,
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
                let population = orgs.len();
                Ok(CellularSnapshot {
                    tick: world.tick().get(),
                    population,
                    gx: g.cells_x(),
                    gy: g.cells_y(),
                    cell_radius: world.v4_config().visual.cell_radius_world_units,
                    orgs,
                    gpu_frame: None,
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
                ..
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
                        id: o.id,
                        lineage: o.lineage,
                        generation: o.generation,
                        age_ticks: o.age_ticks,
                        x: o.position[0],
                        y: o.position[1],
                        radius: 0.0,
                        energy: o.energy,
                        energy_norm: en,
                        contacts: 0,
                        kin_contacts: 0,
                        share: 0.0,
                        c_eff4: [0.0; 4],
                        c_base4: [0.0; 4],
                        armor: 0.0,
                        bite: 0.0,
                        a_v3: aff,
                        h_v3: o.recurrent_state,
                        lineage_slot: (o.lineage % 65_535) as u16,
                    });
                }
                let population = orgs.len();
                let barrier = s.field[19 * cells..20 * cells].to_vec();
                let (rms_vorticity, _) = field_diagnostics(&barrier, &s.vorticity, None);
                Ok(CellularSnapshot {
                    tick: s.tick,
                    population,
                    gx: *gx,
                    gy: *gy,
                    cell_radius: *cell_radius,
                    orgs,
                    gpu_frame: None,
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
                let e_scale = world
                    .config()
                    .config()
                    .sensors
                    .internal_energy_scale
                    .max(1e-6);
                let mut orgs = Vec::with_capacity(world.organisms().len());
                for o in world.organisms() {
                    let en = (o.energy / (o.energy + e_scale)).clamp(0.0, 1.0) as f32;
                    orgs.push(LiveOrgRow {
                        id: o.id.get(),
                        lineage: o.lineage.get(),
                        generation: o.generation.get(),
                        age_ticks: world
                            .tick()
                            .get()
                            .saturating_sub(o.birth_tick.get())
                            .min(u64::from(u32::MAX)) as u32,
                        x: o.position[0] as f32,
                        y: o.position[1] as f32,
                        radius: 0.0,
                        energy: o.energy as f32,
                        energy_norm: en,
                        contacts: 0,
                        kin_contacts: 0,
                        share: 0.0,
                        c_eff4: [0.0; 4],
                        c_base4: [0.0; 4],
                        armor: 0.0,
                        bite: 0.0,
                        a_v3: o.genome.affinity,
                        h_v3: o.recurrent_state,
                        lineage_slot: (o.lineage.get() % 65_535) as u16,
                    });
                }
                let population = orgs.len();
                let (rms_vorticity, _) = field_diagnostics(f.barrier(), f.vorticity(), None);
                Ok(CellularSnapshot {
                    tick: world.tick().get(),
                    population,
                    gx: g.cells_x(),
                    gy: g.cells_y(),
                    cell_radius: world.v3_config().visual.cell_radius_world_units,
                    orgs,
                    gpu_frame: None,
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
    model_tag: &'static str,
    backend: String,
    device: String,
    world: [f64; 2],
    grid: [u32; 2],
    dt_seconds: f64,
    fps: u32,
    default_size: [u32; 2],
    title: String,
    is_v4: bool,
    /// The engine draws its own frames on the device (V7 and V8 on Metal).
    is_v7_metal: bool,
    clamp_y: bool,
    cell_radius: f64,
    default_show_barriers: bool,
    v7_exposure: f32,
    initial_color: CellularColorMode,
}

fn build_engine(
    path: &Path,
    kind: CellularKind,
    options: &CellularStudioOptions,
) -> Result<(CellularEngine, InitMeta), CoreError> {
    if kind.is_checkpoint() && !options.ab_switches.is_empty() {
        return Err(CoreError::IncompatibleCheckpoint {
            reason:
                "founding `--ab` overrides are refused when opening a sealed checkpoint (INV-14)"
                    .to_owned(),
        });
    }
    let want_metal = !matches!(
        options.controllers,
        ControllerChoice::Cpu | ControllerChoice::Torch
    );

    match kind {
        CellularKind::V8Config | CellularKind::V8Checkpoint => {
            let refuse = |what: &str| {
                Err(CoreError::MissingCapability {
                    capability: format!("{what} for a v8 world"),
                })
            };
            if !want_metal {
                return refuse("a live view on the CPU");
            }
            if options.color_override.is_some()
                || options.field_layer_override.is_some()
                || options.show_barriers_override.is_some()
            {
                return refuse("colour, field-layer and wall choices");
            }
            let (config, state) = load_v8(path, None, &options.ab_switches)?;
            let cfg = config.config();
            let mut meta = InitMeta {
                model: cfg.model.clone(),
                model_tag: "v8",
                backend: "metal-v8".to_owned(),
                device: String::new(),
                world: [cfg.world.width, cfg.world.height],
                grid: [cfg.world.grid_width, cfg.world.grid_height],
                dt_seconds: config.report().timestep.seconds_per_tick(),
                fps: cfg.presentation.frames_per_second.clamp(15, 120),
                default_size: [
                    cfg.presentation.width.clamp(320, 1600),
                    cfg.presentation.height.clamp(320, 1600),
                ],
                title: format!("FrankenLife Studio V8 — {}", cfg.name),
                is_v4: true,
                is_v7_metal: true,
                clamp_y: false,
                cell_radius: cfg.v8.as_ref().map_or(0.42, |v| v.visual.cell_radius),
                default_show_barriers: false,
                v7_exposure: 1.0,
                initial_color: CellularColorMode::Expressed,
            };
            let engine = match state {
                None => V8MetalWorld::new(config)?,
                Some(state) => V8MetalWorld::from_state(config, &state)?,
            };
            meta.device = engine.device_name();
            Ok((
                CellularEngine::V8Metal {
                    engine: Box::new(engine),
                    watched: None,
                },
                meta,
            ))
        }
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
            let clamp_y = cfg.v7.as_ref().is_some_and(|v| v.field.layout == "benthic");
            let default_show_barriers = cfg.v7.as_ref().is_none_or(|v| v.visual.show_barriers);
            let v7_exposure = cfg
                .v7
                .as_ref()
                .map_or(1.35_f32, |v| (v.visual.exposure as f32).max(0.2));
            let initial_color = cfg.v7.as_ref().map_or(CellularColorMode::Expressed, |v| {
                match v.visual.color_mode.as_str() {
                    "genome" => CellularColorMode::Genome,
                    "trophic" => CellularColorMode::Trophic,
                    "velocity" => CellularColorMode::Lineage,
                    _ => CellularColorMode::Expressed,
                }
            });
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
                            model_tag: "v7",
                            backend: "metal-v7".to_owned(),
                            device,
                            world: world_extent,
                            grid,
                            dt_seconds,
                            fps,
                            default_size,
                            title,
                            is_v4: true,
                            is_v7_metal: true,
                            clamp_y,
                            cell_radius,
                            default_show_barriers,
                            v7_exposure,
                            initial_color,
                        };
                        return Ok((
                            CellularEngine::V7Metal {
                                engine: Box::new(engine),
                                gx: grid[0],
                                gy: grid[1],
                                cell_radius,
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
                model_tag: "v7",
                backend: "cpu-v7".to_owned(),
                device: "cpu-reference".to_owned(),
                world: world_extent,
                grid,
                dt_seconds,
                fps,
                default_size,
                title,
                is_v4: true,
                is_v7_metal: false,
                clamp_y,
                cell_radius,
                default_show_barriers,
                v7_exposure,
                initial_color,
            };
            Ok((
                CellularEngine::V7Cpu {
                    world: Box::new(world),
                },
                meta,
            ))
        }
        CellularKind::V6Config | CellularKind::V6Checkpoint => {
            let overrides = if kind == CellularKind::V6Checkpoint {
                V6InitOverrides::default()
            } else {
                V6InitOverrides {
                    ab_switches: options.ab_switches.clone(),
                    ..V6InitOverrides::default()
                }
            };
            let world = load_v6_world(path, &overrides)?;
            let cfg = world.validated().config();
            let v6 = world.v6_config();
            let clamp_y = v6.fluid.layout == "benthic";
            let cell_radius = v6.tissue.base_radius;
            let default_show_barriers = v6.visual.show_barriers;
            let initial_color = match v6.visual.color_mode.as_str() {
                "genome" => CellularColorMode::Genome,
                "trophic" => CellularColorMode::Trophic,
                "layer" | "size" => CellularColorMode::Lineage,
                _ => CellularColorMode::Expressed,
            };
            let world_extent = [cfg.world.width, cfg.world.height];
            let grid = [cfg.world.grid_width, cfg.world.grid_height];
            let dt_seconds = world.validated().report().timestep.seconds_per_tick();
            let fps = cfg.presentation.frames_per_second.clamp(15, 120);
            let default_size = [
                cfg.presentation.width.clamp(320, 1600),
                cfg.presentation.height.clamp(320, 1600),
            ];
            let model = cfg.model.clone();
            let title = format!("FrankenLife Studio V6 — {}", cfg.name);

            if want_metal {
                let init_orgs = v6_world_to_metal_orgs(&world);
                let barrier_f32: Vec<f32> = world
                    .field
                    .barrier
                    .iter()
                    .map(|&b| if b != 0 { 1.0_f32 } else { 0.0_f32 })
                    .collect();
                match V6MetalWorld::new(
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
                            model_tag: "v6",
                            backend: "metal-v6".to_owned(),
                            device,
                            world: world_extent,
                            grid,
                            dt_seconds,
                            fps,
                            default_size,
                            title,
                            is_v4: true,
                            is_v7_metal: false,
                            clamp_y,
                            cell_radius,
                            default_show_barriers,
                            v7_exposure: 1.0,
                            initial_color,
                        };
                        return Ok((
                            CellularEngine::V6Metal {
                                engine: Box::new(engine),
                                validated: world.validated().clone(),
                                gx: grid[0],
                                gy: grid[1],
                                e_scale: cfg.sensors.internal_energy_scale.max(1e-6),
                                cell_radius: v6.tissue.base_radius,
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
                model_tag: "v6",
                backend: "cpu-v6".to_owned(),
                device: "cpu-reference".to_owned(),
                world: world_extent,
                grid,
                dt_seconds,
                fps,
                default_size,
                title,
                is_v4: true,
                is_v7_metal: false,
                clamp_y,
                cell_radius,
                default_show_barriers,
                v7_exposure: 1.0,
                initial_color,
            };
            Ok((
                CellularEngine::V6Cpu {
                    world: Box::new(world),
                },
                meta,
            ))
        }
        CellularKind::V5Config | CellularKind::V5Checkpoint => {
            let overrides = if kind == CellularKind::V5Checkpoint {
                V5InitOverrides::default()
            } else {
                V5InitOverrides {
                    ab_switches: options.ab_switches.clone(),
                    ..V5InitOverrides::default()
                }
            };
            let world = load_v5_world(path, &overrides)?;
            let cfg = world.validated().config();
            let v5 = world.v5_config();
            let clamp_y = v5.environment.layout == "benthic";
            let cell_radius = v5.visual.cell_radius_world_units;
            let default_show_barriers = v5.visual.show_barriers;
            let initial_color = match v5.visual.color_mode.as_str() {
                "genome" => CellularColorMode::Genome,
                "lineage" => CellularColorMode::Lineage,
                "role" | "trophic" => CellularColorMode::Trophic,
                _ => CellularColorMode::Expressed,
            };
            let world_extent = [cfg.world.width, cfg.world.height];
            let grid = [cfg.world.grid_width, cfg.world.grid_height];
            let dt_seconds = world.validated().report().timestep.seconds_per_tick();
            let fps = cfg.presentation.frames_per_second.clamp(15, 120);
            let default_size = [
                cfg.presentation.width.clamp(320, 1600),
                cfg.presentation.height.clamp(320, 1600),
            ];
            let model = cfg.model.clone();
            let title = format!("FrankenLife Studio V5 — {}", cfg.name);

            if want_metal {
                match v5_world_to_metal(&world) {
                    Ok(engine) => {
                        let device = engine.device_name();
                        let meta = InitMeta {
                            model,
                            model_tag: "v5",
                            backend: "metal-v5".to_owned(),
                            device,
                            world: world_extent,
                            grid,
                            dt_seconds,
                            fps,
                            default_size,
                            title,
                            is_v4: true,
                            is_v7_metal: false,
                            clamp_y,
                            cell_radius,
                            default_show_barriers,
                            v7_exposure: 1.0,
                            initial_color,
                        };
                        return Ok((
                            CellularEngine::V5Metal {
                                engine: Box::new(engine),
                                validated: world.validated().clone(),
                                gx: grid[0],
                                gy: grid[1],
                                e_scale: cfg.sensors.internal_energy_scale.max(1e-6),
                                cell_radius: v5.visual.cell_radius_world_units,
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
                model_tag: "v5",
                backend: "cpu-v5".to_owned(),
                device: "cpu-reference".to_owned(),
                world: world_extent,
                grid,
                dt_seconds,
                fps,
                default_size,
                title,
                is_v4: true,
                is_v7_metal: false,
                clamp_y,
                cell_radius,
                default_show_barriers,
                v7_exposure: 1.0,
                initial_color,
            };
            Ok((
                CellularEngine::V5Cpu {
                    world: Box::new(world),
                },
                meta,
            ))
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
            let cell_radius = v4.visual.cell_radius_world_units;
            let default_show_barriers = v4.visual.show_barriers;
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
                            model_tag: "v4",
                            backend: "metal-v4".to_owned(),
                            device,
                            world: world_extent,
                            grid,
                            dt_seconds,
                            fps,
                            default_size,
                            title,
                            is_v4: true,
                            is_v7_metal: false,
                            clamp_y: false,
                            cell_radius,
                            default_show_barriers,
                            v7_exposure: 1.0,
                            initial_color,
                        };
                        return Ok((
                            CellularEngine::V4Metal {
                                engine: Box::new(engine),
                                validated: world.config().clone(),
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
                model_tag: "v4",
                backend: "cpu-v4".to_owned(),
                device: "cpu-reference".to_owned(),
                world: world_extent,
                grid,
                dt_seconds,
                fps,
                default_size,
                title,
                is_v4: true,
                is_v7_metal: false,
                clamp_y: false,
                cell_radius,
                default_show_barriers,
                v7_exposure: 1.0,
                initial_color,
            };
            Ok((
                CellularEngine::V4Cpu {
                    world: Box::new(world),
                },
                meta,
            ))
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
            let cell_radius = v3.visual.cell_radius_world_units;
            let default_show_barriers = v3.visual.show_barriers;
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
                            model_tag: "v3",
                            backend: "metal-v3".to_owned(),
                            device,
                            world: world_extent,
                            grid,
                            dt_seconds,
                            fps,
                            default_size,
                            title,
                            is_v4: false,
                            is_v7_metal: false,
                            clamp_y: false,
                            cell_radius,
                            default_show_barriers,
                            v7_exposure: 1.0,
                            initial_color,
                        };
                        return Ok((
                            CellularEngine::V3Metal {
                                engine: Box::new(engine),
                                validated: world.config().clone(),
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
                model_tag: "v3",
                backend: "cpu-v3".to_owned(),
                device: "cpu-reference".to_owned(),
                world: world_extent,
                grid,
                dt_seconds,
                fps,
                default_size,
                title,
                is_v4: false,
                is_v7_metal: false,
                clamp_y: false,
                cell_radius,
                default_show_barriers,
                v7_exposure: 1.0,
                initial_color,
            };
            Ok((
                CellularEngine::V3Cpu {
                    world: Box::new(world),
                },
                meta,
            ))
        }
    }
}

fn read_v7_req(shared: &SharedState) -> V7RenderRequest {
    match shared.v7_req.lock() {
        Ok(g) => *g,
        Err(poisoned) => *poisoned.into_inner(),
    }
}

struct WorkerGuard {
    shared: Arc<SharedState>,
    handle: Option<JoinHandle<()>>,
}

impl WorkerGuard {
    fn stop_and_join(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for WorkerGuard {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

fn spawn_worker(
    mut engine: CellularEngine,
    shared: Arc<SharedState>,
) -> Result<WorkerGuard, CoreError> {
    let initial = Arc::new(engine.snapshot(read_v7_req(&shared))?);
    if let Ok(mut guard) = shared.latest.lock() {
        *guard = Some(initial);
    }
    let worker_shared = Arc::clone(&shared);
    let handle = thread::Builder::new()
        .name("flife-cellular-sim".to_owned())
        .spawn(move || {
            let shared = worker_shared;
            let mut inspect_seq: u64 = 0;
            while !shared.stop.load(Ordering::Relaxed) {
                // Handle explicit `S` live checkpoint save on the owner thread (`INV-10` consistent boundary)
                if shared.save_ckpt.swap(false, Ordering::AcqRel) {
                    let notice = match engine.save_checkpoint_in(&shared.checkpoint_dir) {
                        Ok((tick, population, path)) => SavedCkptNotice {
                            tick,
                            population,
                            path: path.display().to_string(),
                            is_error: false,
                        },
                        Err(err) => SavedCkptNotice {
                            tick: 0,
                            population: 0,
                            path: err.to_string(),
                            is_error: true,
                        },
                    };
                    if let Ok(mut g) = shared.ckpt_notice.lock() {
                        *g = Some(notice);
                    }
                }

                // Handle explicit `W` single-organism neural weight dump (`INV-09` pure, `INV-10` boundary)
                let pending_dump = shared
                    .weight_dump_req
                    .lock()
                    .ok()
                    .and_then(|mut g| g.take());
                if let Some(req_id) = pending_dump {
                    let res = match engine.dump_weights_by_id(req_id) {
                        Ok(Some(dump)) => WeightDumpNotice::Dumped(dump),
                        Ok(None) => WeightDumpNotice::Missing,
                        Err(err) => WeightDumpNotice::Error(err.to_string()),
                    };
                    if let Ok(mut rg) = shared.weight_dump_res.lock() {
                        *rg = Some(res);
                    }
                }

                // Handle on-demand V7Metal primary-click organism pick (`INV-09` read-only)
                let pending_pick = shared
                    .v7_inspect_pick
                    .lock()
                    .ok()
                    .and_then(|mut g| g.take());
                if let Some((pick_gen, [wx, wy, max_r])) = pending_pick {
                    match engine.inspect_nearest_on_device(wx, wy, max_r) {
                        Ok(picked) => {
                            inspect_seq = inspect_seq.wrapping_add(1);
                            if let Ok(mut tg) = shared.v7_inspect_track.lock() {
                                // Only install if UI has not superseded or cleared this click (`v7_track_gen`).
                                if shared.v7_track_gen.load(Ordering::Acquire) == pick_gen {
                                    *tg = picked.as_ref().map(|c| (pick_gen, c.id, None));
                                }
                            }
                            if let Ok(mut ig) = shared.v7_inspected.lock() {
                                *ig = Some((pick_gen, inspect_seq, picked));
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

                let run_now = shared.running.load(Ordering::Relaxed);
                let steps_to_run: u32 = if run_now {
                    shared.steps_per_batch.load(Ordering::Relaxed).max(1)
                } else if shared
                    .step_budget
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                        if n > 0 { Some(n - 1) } else { None }
                    })
                    .is_ok()
                {
                    1
                } else {
                    0
                };

                if steps_to_run > 0 {
                    match engine.step_batch(steps_to_run) {
                        Ok(done) => {
                            shared.committed_ticks.fetch_add(done, Ordering::Relaxed);
                        }
                        Err(err) => {
                            if let Ok(mut g) = shared.worker_error.lock() {
                                *g = Some(err.to_string());
                            }
                            break;
                        }
                    }
                    // Always publish immediately after a manual single-step while paused,
                    // or whenever the presentation loop asks for a fresh frame.
                    if !run_now || shared.want_snapshot.swap(false, Ordering::AcqRel) {
                        let track_req = shared.v7_inspect_track.lock().ok().and_then(|g| *g);
                        if let Some((req_gen, tid, fb_lin)) = track_req {
                            match engine.inspect_by_id_on_device(tid, fb_lin) {
                                Ok(updated) => {
                                    inspect_seq = inspect_seq.wrapping_add(1);
                                    if let Ok(mut tg) = shared.v7_inspect_track.lock() {
                                        // Generational CAS: never clobber a newer UI click, T-toggle, or clear.
                                        if shared.v7_track_gen.load(Ordering::Acquire) == req_gen
                                            && tg.is_some_and(|(cur_gen, _, _)| cur_gen == req_gen)
                                        {
                                            *tg = updated.as_ref().map(|c| {
                                                (req_gen, c.id, fb_lin.map(|_| c.lineage))
                                            });
                                        }
                                    }
                                    if let Ok(mut ig) = shared.v7_inspected.lock() {
                                        *ig = Some((req_gen, inspect_seq, updated));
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
                        match engine.snapshot(read_v7_req(&shared)) {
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
                    if shared.want_snapshot.swap(false, Ordering::AcqRel) {
                        match engine.snapshot(read_v7_req(&shared)) {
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
                    thread::sleep(Duration::from_millis(2));
                }
            }
        })
        .map_err(|err| CoreError::StateConflict {
            operation: "spawn cellular simulation worker",
            detail: err.to_string(),
        })?;
    Ok(WorkerGuard {
        shared,
        handle: Some(handle),
    })
}

fn map_v7_render_request(
    viewport: &Viewport,
    look: Look,
    color_mode: CellularColorMode,
    field_layer: CellularFieldLayer,
    show_barriers: bool,
    exposure: f32,
) -> V7RenderRequest {
    let extent = viewport.extent();
    let frame = viewport.frame_shape();
    // Clamp visible world window to at most one torus image so darkfield splats never clip,
    // while filling widescreen Studio windows edge-to-edge as soon as zoomed in (`square pixels`).
    let vis_w = frame[0].min(extent[0]).max(1e-3);
    let vis_h = frame[1].min(extent[1]).max(1e-3);
    let scale = viewport.scale();
    let raw_w = (vis_w * scale).round().max(1.0);
    let raw_h = (vis_h * scale).round().max(1.0);
    let cap = 1440.0_f64;
    let shrink = if raw_w.max(raw_h) > cap {
        cap / raw_w.max(raw_h)
    } else {
        1.0
    };
    let width = (raw_w * shrink).round().clamp(16.0, cap) as u32;
    let height = (raw_h * shrink).round().clamp(16.0, cap) as u32;
    let center = viewport.center();
    let style = match field_layer {
        CellularFieldLayer::Energy => V7RenderStyle::RawEnergy,
        CellularFieldLayer::Morphogens => V7RenderStyle::RawScent,
        _ => match look {
            Look::Sphere => V7RenderStyle::Auto,
            Look::Glow => V7RenderStyle::Darkfield,
            Look::Raw => V7RenderStyle::OrganicVoronoi,
        },
    };
    let v7_color = match color_mode {
        CellularColorMode::Expressed => V7ColorMode::Bioelectric,
        CellularColorMode::Genome => V7ColorMode::Genome,
        CellularColorMode::Lineage => V7ColorMode::Velocity,
        CellularColorMode::Trophic => V7ColorMode::Trophic,
    };
    V7RenderRequest {
        width,
        height,
        cam_x: center[0] as f32,
        cam_y: center[1] as f32,
        view_w: vis_w as f32,
        view_h: vis_h as f32,
        style,
        color_mode: v7_color,
        show_barriers,
        exposure,
    }
}

fn v7_style_label(style: V7RenderStyle) -> &'static str {
    match style {
        V7RenderStyle::Auto => "auto(darkfield/3d-voronoi)",
        V7RenderStyle::Darkfield => "darkfield",
        V7RenderStyle::OrganicVoronoi => "3d-voronoi",
        V7RenderStyle::RawEnergy => "raw-energy",
        V7RenderStyle::RawScent => "raw-scent",
    }
}

fn v7_color_label(mode: V7ColorMode) -> &'static str {
    match mode {
        V7ColorMode::Bioelectric => "bioelectric",
        V7ColorMode::Genome => "genome",
        V7ColorMode::Trophic => "trophic",
        V7ColorMode::Velocity => "velocity",
    }
}

fn srgb_u8_lut() -> [f32; 256] {
    let mut lut = [0.0_f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = srgb_to_linear_f32((i as f32) / 255.0);
    }
    lut
}

fn gpu_rgba8_to_texture(
    width: u32,
    height: u32,
    rgba: &[u8],
    lut: &[f32; 256],
) -> Result<Texture, CoreError> {
    let pixels = (width as usize).saturating_mul(height as usize);
    let mut texels = Vec::with_capacity(pixels);
    for px in rgba.as_chunks::<4>().0.iter().take(pixels) {
        texels.push([
            lut[usize::from(px[0])],
            lut[usize::from(px[1])],
            lut[usize::from(px[2])],
            1.0,
        ]);
    }
    Texture::from_premultiplied_linear_unhashed(width, height, texels).map_err(|err| {
        CoreError::NumericalInvalid {
            quantity: "v7 gpu frame texture",
            detail: err.to_string(),
        }
    })
}

fn v7_camera_quad(viewport: &Viewport, req: V7RenderRequest) -> Result<SurfaceMesh, CoreError> {
    let extent = viewport.extent();
    let cur = viewport.center();
    // Place the GPU frame at the minimal wrapped offset between its rendered camera center
    // and the live interactive viewport center so panning stays 120Hz smooth while every quad
    // corner stays strictly inside `Viewport::camera`'s `max_allowable_norm` (`extent.hypot()`).
    let wrap_delta = |delta: f64, span: f64| -> f64 {
        let half = 0.5 * span;
        ((delta + half).rem_euclid(span)) - half
    };
    let dx = wrap_delta(f64::from(req.cam_x) - cur[0], extent[0]);
    let dy = wrap_delta(f64::from(req.cam_y) - cur[1], extent[1]);
    let hw = (f64::from(req.view_w) * 0.5).clamp(1e-6, 0.5 * extent[0]);
    let hh = (f64::from(req.view_h) * 0.5).clamp(1e-6, 0.5 * extent[1]);
    let max_cx = (0.95 * extent[0] - hw).max(0.0);
    let max_cy = (0.95 * extent[1] - hh).max(0.0);
    let cx = dx.clamp(-max_cx, max_cx);
    let cy = (-dy).clamp(-max_cy, max_cy);
    let vtx = |pt: [f64; 2], uv: [f64; 2]| {
        SurfaceVertex::textured([pt[0], pt[1], 0.0], [0.0, 0.0, 1.0], uv, 1.0)
    };
    let vertices = vec![
        vtx([cx - hw, cy + hh], [0.0, 0.0]),
        vtx([cx + hw, cy + hh], [1.0, 0.0]),
        vtx([cx - hw, cy - hh], [0.0, 1.0]),
        vtx([cx + hw, cy - hh], [1.0, 1.0]),
    ];
    SurfaceMesh::new(vertices, vec![0, 1, 3, 0, 3, 2]).map_err(|err| CoreError::NumericalInvalid {
        quantity: "v7 camera quad",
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
    show_barriers: bool,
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
        if show_barriers && snap.barrier.get(i).copied().unwrap_or(0.0) > 0.5 {
            *dst = [0.055, 0.062, 0.078, 1.0];
            continue;
        }
        let rgb = match layer {
            CellularFieldLayer::BarriersOnly => [0.0, 0.0, 0.0],
            CellularFieldLayer::Protease => {
                let raw = snap.protease.get(i).copied().unwrap_or(0.0);
                let v = (raw / max_prot).clamp(0.0, 1.0).sqrt();
                [
                    0.008 + 0.92 * v,
                    0.006 + 0.28 * v * v,
                    0.016 + 0.72 * v.powf(0.8),
                ]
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

/// Run the live interactive V7/V6/V5/V4/V3 cellular Studio (`Surface::Window` or `Surface::Offscreen`).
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
    if let Some([w, h]) = options.size
        && (w == 0 || h == 0)
    {
        return Err(CoreError::InvalidConfig(vec![ConfigIssue {
            path: "presentation.size".to_owned(),
            problem: format!("studio width and height must be positive, got {w}x{h}"),
        }]));
    }
    let (engine, meta) = build_engine(path, kind, options)?;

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

    let mut viewport =
        Viewport::fit(meta.world, init_drawable)?.with_pixels_per_point(init_scale)?;
    let font = HudFont::bundled()?;
    let srgb_lut = srgb_u8_lut();
    let prep_threads = options
        .preparation_threads
        .map(NonZeroUsize::get)
        .unwrap_or_else(|| {
            thread::available_parallelism()
                .map(NonZeroUsize::get)
                .unwrap_or(4)
                .min(8)
        });

    let mut color_mode = options.color_override.unwrap_or(meta.initial_color);
    if !meta.is_v4
        && !matches!(
            color_mode,
            CellularColorMode::Expressed | CellularColorMode::Lineage
        )
    {
        color_mode = CellularColorMode::Expressed;
    }
    let mut field_layer = options
        .field_layer_override
        .unwrap_or(CellularFieldLayer::BarriersOnly);
    let mut last_active_field = if field_layer == CellularFieldLayer::BarriersOnly {
        CellularFieldLayer::Energy
    } else {
        field_layer
    };
    let mut look = options.look;
    let mut show_barriers = options
        .show_barriers_override
        .unwrap_or(meta.default_show_barriers);
    let mut speed_idx: usize = 0;

    let init_v7_req = map_v7_render_request(
        &viewport,
        look,
        color_mode,
        field_layer,
        show_barriers,
        meta.v7_exposure,
    );
    let checkpoint_dir = options
        .checkpoint_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("."));
    let shared = Arc::new(SharedState {
        running: AtomicBool::new(options.run_on_open),
        stop: AtomicBool::new(false),
        step_budget: AtomicU64::new(0),
        steps_per_batch: AtomicU32::new(SPEED_STEPS[speed_idx]),
        want_snapshot: AtomicBool::new(true),
        save_ckpt: AtomicBool::new(false),
        committed_ticks: AtomicU64::new(0),
        v7_track_gen: AtomicU64::new(0),
        checkpoint_dir,
        v7_req: Mutex::new(init_v7_req),
        v7_inspect_pick: Mutex::new(None),
        v7_inspect_track: Mutex::new(None),
        v7_inspected: Mutex::new(None),
        weight_dump_req: Mutex::new(None),
        weight_dump_res: Mutex::new(None),
        latest: Mutex::new(None),
        ckpt_notice: Mutex::new(None),
        worker_error: Mutex::new(None),
    });
    let mut worker = spawn_worker(engine, Arc::clone(&shared))?;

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

    let mut last_sent_v7_req = init_v7_req;
    let mut status_banner: Option<(String, Instant)> = None;
    let mut cached_tex: Option<(u64, CellularFieldLayer, bool, Texture)> = None;
    let mut cached_gpu_tex: Option<(u64, V7RenderRequest, Texture)> = None;
    let mut cached_hud: Option<(String, SurfaceMesh, Option<SurfaceMesh>)> = None;
    let mut dots: Vec<CloudDot> = Vec::new();
    let mut halos: Vec<CloudDot> = Vec::new();
    let mut events: Vec<InputEvent> = Vec::new();

    // Pointer drag & inspection state (`INV-09` pure)
    let mut pointer_down: Option<LogicalPoint> = None;
    let mut pointer_last: Option<LogicalPoint> = None;
    let mut dragging = false;
    let mut selected_cell: Option<CellularInspection> = None;
    let mut tracking = false;
    let mut show_hud = true;
    let mut want_screenshot = false;
    let mut ui_track_gen: u64 = 0;
    let mut last_v7_inspect_seq: u64 = 0;
    let mut screenshot_renderer: Option<MetalRenderer> = None;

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

        if let Ok(mut g) = shared.ckpt_notice.lock()
            && let Some(notice) = g.take()
        {
            if notice.is_error {
                status_banner = Some((
                    format!("save err: {}", notice.path),
                    Instant::now() + Duration::from_secs(5),
                ));
            } else {
                emit_json(
                    options.quiet,
                    &CellularRecord::Checkpoint {
                        schema: CELLULAR_STUDIO_SCHEMA,
                        tick: notice.tick,
                        population: notice.population,
                        path: notice.path.clone(),
                    },
                );
                status_banner = Some((
                    format!("saved {}", notice.path),
                    Instant::now() + Duration::from_secs(4),
                ));
            }
        }
        if let Ok(mut g) = shared.weight_dump_res.lock()
            && let Some(dump_res) = g.take()
        {
            match dump_res {
                WeightDumpNotice::Dumped(dump) => {
                    let param_count = dump.weights_f16_bits.len();
                    let dump_id = dump.id;
                    emit_json(
                        options.quiet,
                        &CellularRecord::Weights {
                            schema: CELLULAR_STUDIO_SCHEMA,
                            model: &meta.model,
                            tick: dump.tick,
                            id: dump.id,
                            lineage: dump.lineage,
                            generation: dump.generation,
                            parameter_count: param_count,
                            genome_traits: dump.genome_traits,
                            weights_f16_bits: dump.weights_f16_bits,
                        },
                    );
                    status_banner = Some((
                        format!("dumped #{dump_id} weights ({param_count} params)"),
                        Instant::now() + Duration::from_secs(4),
                    ));
                }
                WeightDumpNotice::Missing => {
                    status_banner = Some((
                        "selected organism no longer alive".to_owned(),
                        Instant::now() + Duration::from_secs(3),
                    ));
                }
                WeightDumpNotice::Error(msg) => {
                    status_banner = Some((
                        format!("weights err: {msg}"),
                        Instant::now() + Duration::from_secs(5),
                    ));
                }
            }
        }
        if let Some((_, until)) = &status_banner
            && Instant::now() >= *until
        {
            status_banner = None;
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
                    let dw = [
                        metrics.drawable_width.max(1),
                        metrics.drawable_height.max(1),
                    ];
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
                        let was_click = pointer_down.is_some() && !dragging;
                        pointer_down = None;
                        pointer_last = None;
                        dragging = false;
                        if was_click {
                            if let Some(world_pt) = pick_world_point(
                                &viewport,
                                [position.x, position.y],
                                logical_dims,
                                meta.clamp_y,
                            ) {
                                let pick_radius = (16.0 * viewport.pixels_per_point()
                                    / viewport.scale().max(1e-6))
                                .max(meta.cell_radius * 2.5);
                                if meta.is_v7_metal {
                                    tracking = false;
                                    ui_track_gen =
                                        shared.v7_track_gen.fetch_add(1, Ordering::AcqRel) + 1;
                                    if let Ok(mut pg) = shared.v7_inspect_pick.lock() {
                                        *pg = Some((
                                            ui_track_gen,
                                            [world_pt[0], world_pt[1], pick_radius],
                                        ));
                                    }
                                } else if let Some(snap) = last_snap.as_ref() {
                                    let picked = inspect_nearest_in_rows(
                                        snap.tick,
                                        &snap.orgs,
                                        world_pt[0],
                                        world_pt[1],
                                        pick_radius,
                                        meta.world,
                                        meta.clamp_y,
                                    );
                                    tracking = false;
                                    if let Some(ref cell) = picked {
                                        emit_json(options.quiet, &cell.record(tracking));
                                    }
                                    selected_cell = picked;
                                }
                            } else {
                                // Click in benthic sky/seabed void or pillarbox margin clears selection cleanly.
                                tracking = false;
                                selected_cell = None;
                                if meta.is_v7_metal {
                                    ui_track_gen =
                                        shared.v7_track_gen.fetch_add(1, Ordering::AcqRel) + 1;
                                    if let Ok(mut pg) = shared.v7_inspect_pick.lock() {
                                        *pg = None;
                                    }
                                    if let Ok(mut tg) = shared.v7_inspect_track.lock() {
                                        *tg = None;
                                    }
                                }
                            }
                        }
                    }
                }
                InputEvent::PointerMoved { position, .. } => {
                    if let (Some(down), Some(prev)) = (pointer_down, pointer_last) {
                        let dist = (position.x - down.x).hypot(position.y - down.y);
                        if dist >= CLICK_SLOP_POINTS {
                            dragging = true;
                            if tracking {
                                tracking = false;
                                if meta.is_v7_metal
                                    && let Some(ref cell) = selected_cell
                                {
                                    ui_track_gen =
                                        shared.v7_track_gen.fetch_add(1, Ordering::AcqRel) + 1;
                                    if let Ok(mut tg) = shared.v7_inspect_track.lock() {
                                        *tg = Some((ui_track_gen, cell.id, None));
                                    }
                                }
                            }
                        }
                        if dragging {
                            let dx_pt = position.x - prev.x;
                            let dy_pt = position.y - prev.y;
                            let draw = viewport.drawable();
                            let per_x = f64::from(draw[0]) / logical_dims[0].max(1.0);
                            let per_y = f64::from(draw[1]) / logical_dims[1].max(1.0);
                            if let Ok(v) = viewport.panned([dx_pt * per_x, dy_pt * per_y]) {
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
                    if let Some(factor) = scroll_zoom(delta[1], *unit)
                        && let Some(anchor) =
                            viewport.logical_to_drawable([position.x, position.y], logical_dims)
                        && let Ok(v) = viewport.zoomed_about(anchor, factor)
                    {
                        viewport = v;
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
                    KEY_W if !*repeat && !modifiers.command => {
                        if let Some(ref cell) = selected_cell {
                            if let Ok(mut g) = shared.weight_dump_req.lock() {
                                *g = Some(cell.id);
                            }
                        } else {
                            status_banner = Some((
                                "click a cell first to dump weights (W)".to_owned(),
                                Instant::now() + Duration::from_secs(3),
                            ));
                        }
                    }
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
                        if tracking {
                            tracking = false;
                            if meta.is_v7_metal
                                && let Some(ref cell) = selected_cell
                            {
                                ui_track_gen =
                                    shared.v7_track_gen.fetch_add(1, Ordering::AcqRel) + 1;
                                if let Ok(mut tg) = shared.v7_inspect_track.lock() {
                                    *tg = Some((ui_track_gen, cell.id, None));
                                }
                            }
                        }
                        viewport = viewport.refit();
                    }
                    c if !*repeat && !modifiers.command && c == KEY_DIGITS[0] => {
                        color_mode = CellularColorMode::Expressed;
                    }
                    c if !*repeat && !modifiers.command && c == KEY_DIGITS[1] && meta.is_v4 => {
                        color_mode = CellularColorMode::Genome;
                    }
                    c if !*repeat && !modifiers.command && c == KEY_DIGITS[2] => {
                        color_mode = CellularColorMode::Lineage;
                    }
                    c if !*repeat && !modifiers.command && c == KEY_DIGITS[3] && meta.is_v4 => {
                        color_mode = CellularColorMode::Trophic;
                    }
                    KEY_R if !*repeat && !modifiers.command => {
                        if meta.is_v7_metal && field_layer != CellularFieldLayer::BarriersOnly {
                            // Pressing `R` while viewing raw energy/scent exits directly back to organism rendering.
                            last_active_field = field_layer;
                            field_layer = CellularFieldLayer::BarriersOnly;
                        } else {
                            look = match look {
                                Look::Sphere => Look::Glow,
                                Look::Glow => Look::Raw,
                                Look::Raw => Look::Sphere,
                            };
                        }
                    }
                    KEY_B if !*repeat && !modifiers.command => {
                        show_barriers = !show_barriers;
                    }
                    KEY_S if !*repeat && !modifiers.command => {
                        shared.save_ckpt.store(true, Ordering::Release);
                    }
                    KEY_P if !*repeat && !modifiers.command => {
                        want_screenshot = true;
                    }
                    KEY_H if !*repeat && !modifiers.command => {
                        show_hud = !show_hud;
                    }
                    KEY_T if !*repeat && !modifiers.command => {
                        if let Some(ref cell) = selected_cell {
                            tracking = !tracking;
                            if meta.is_v7_metal {
                                ui_track_gen =
                                    shared.v7_track_gen.fetch_add(1, Ordering::AcqRel) + 1;
                                if let Ok(mut tg) = shared.v7_inspect_track.lock() {
                                    *tg = Some((
                                        ui_track_gen,
                                        cell.id,
                                        if tracking { Some(cell.lineage) } else { None },
                                    ));
                                }
                            }
                            if tracking
                                && let Ok(v) = viewport.with_view(cell.position, viewport.zoom())
                            {
                                viewport = v;
                            }
                            status_banner = Some((
                                if tracking {
                                    format!("tracking #{} (lin {})", cell.id, cell.lineage)
                                } else {
                                    "tracking off".to_owned()
                                },
                                Instant::now() + Duration::from_secs(3),
                            ));
                        } else {
                            tracking = false;
                            status_banner = Some((
                                "click a cell first to track".to_owned(),
                                Instant::now() + Duration::from_secs(3),
                            ));
                        }
                    }
                    KEY_LEFT_BRACKET | KEY_MINUS if !modifiers.command => {
                        speed_idx = speed_idx.saturating_sub(1);
                        shared
                            .steps_per_batch
                            .store(SPEED_STEPS[speed_idx], Ordering::Relaxed);
                    }
                    KEY_RIGHT_BRACKET | KEY_EQUAL if !modifiers.command => {
                        speed_idx = (speed_idx + 1).min(SPEED_STEPS.len() - 1);
                        shared
                            .steps_per_batch
                            .store(SPEED_STEPS[speed_idx], Ordering::Relaxed);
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

        // 2. Sync live organism inspection & tracking before computing V7 camera request (`INV-09`, `INV-10`)
        if let Ok(guard) = shared.latest.lock()
            && let Some(snap) = guard.as_ref()
        {
            last_snap = Some(Arc::clone(snap));
        }

        if meta.is_v7_metal {
            let v7_update = shared.v7_inspected.lock().ok().and_then(|g| g.clone());
            if let Some((res_gen, seq, maybe_cell)) = v7_update
                && seq != last_v7_inspect_seq
            {
                last_v7_inspect_seq = seq;
                if res_gen == ui_track_gen {
                    match maybe_cell {
                        Some(cell) => {
                            let changed_id = selected_cell.as_ref().is_none_or(|p| p.id != cell.id);
                            if cell.handed_off {
                                status_banner = Some((
                                    cell.heir_banner(),
                                    Instant::now() + Duration::from_secs(3),
                                ));
                            }
                            if changed_id || cell.handed_off {
                                emit_json(options.quiet, &cell.record(tracking));
                            }
                            selected_cell = Some(cell);
                        }
                        None => {
                            if tracking && selected_cell.is_some() {
                                status_banner = Some((
                                    "tracked lineage extinct".to_owned(),
                                    Instant::now() + Duration::from_secs(4),
                                ));
                            }
                            selected_cell = None;
                            tracking = false;
                        }
                    }
                }
            }
        } else if let (Some(snap), Some(prev)) = (last_snap.as_ref(), selected_cell.as_ref())
            && snap.tick != prev.tick
        {
            let fallback_lin = if tracking { Some(prev.lineage) } else { None };
            match inspect_by_id_in_rows(snap.tick, &snap.orgs, prev.id, fallback_lin) {
                Some(cell) => {
                    if cell.handed_off {
                        status_banner =
                            Some((cell.heir_banner(), Instant::now() + Duration::from_secs(3)));
                        emit_json(options.quiet, &cell.record(tracking));
                    }
                    selected_cell = Some(cell);
                }
                None => {
                    if tracking {
                        status_banner = Some((
                            "tracked lineage extinct".to_owned(),
                            Instant::now() + Duration::from_secs(4),
                        ));
                    }
                    selected_cell = None;
                    tracking = false;
                }
            }
        }

        if tracking
            && let Some(ref cell) = selected_cell
            && let Ok(v) = viewport.with_view(cell.position, viewport.zoom())
        {
            viewport = v;
        }

        let mut v7_req_changed = false;
        if meta.is_v7_metal {
            let cur_v7_req = map_v7_render_request(
                &viewport,
                look,
                color_mode,
                field_layer,
                show_barriers,
                meta.v7_exposure,
            );
            if cur_v7_req != last_sent_v7_req {
                if let Ok(mut g) = shared.v7_req.lock() {
                    *g = cur_v7_req;
                }
                last_sent_v7_req = cur_v7_req;
                v7_req_changed = true;
            }
        }
        if shared.running.load(Ordering::Relaxed) || v7_req_changed {
            shared.want_snapshot.store(true, Ordering::Release);
        }

        // 3. Render committed snapshot on Metal via FrankenManim 3D pipeline
        if state == PresentationState::Visible
            && let Some(snap) = last_snap.as_ref()
        {
            let run_label = if shared.running.load(Ordering::Relaxed) {
                "RUN"
            } else {
                "PAUSED"
            };
            let speed_mult = SPEED_STEPS[speed_idx];
            let banner_suffix = status_banner
                .as_ref()
                .map(|(msg, _)| format!(" | {msg}"))
                .unwrap_or_default();
            let sel_line = selected_cell.as_ref().map_or_else(String::new, |c| {
                let track_tag = if tracking { " [TRACK]" } else { "" };
                if let Some(chemistry) = &c.chemistry {
                    return format!(
                        "\nsel #{} lin {} | E={:.2} | split {} ticks ago | channels: eats {:?} climbs {:?} flees {:?}{}",
                        c.id,
                        c.lineage,
                        c.energy,
                        c.age_ticks,
                        chemistry.eats,
                        chemistry.climbs,
                        chemistry.flees,
                        track_tag,
                    );
                }
                format!(
                    "\nsel #{} lin {} gen {} age {} | E={:.2} | contacts {}/{} | bite {:.2} share {:.2}{}",
                    c.id,
                    c.lineage,
                    c.generation,
                    c.age_ticks,
                    c.energy,
                    c.contacts,
                    c.kin_contacts,
                    c.bite,
                    c.share,
                    track_tag,
                )
            });
            let hud_str = if meta.model_tag == "v8" {
                format!(
                    "{} ({}x) | tick {} | pop {} | {:.1} tps | {:.0} fps | {:.1}x\n\
                     {} [{}] | nearest-organism discs, colour from push genes and aim\n\
                     Click:inspect T:track W:genome H:hud P:png S:save Space . [/] 0 Esc{}{}",
                    run_label,
                    speed_mult,
                    snap.tick,
                    snap.population,
                    disp_tps,
                    disp_fps,
                    viewport.zoom(),
                    meta.model,
                    meta.backend,
                    banner_suffix,
                    sel_line,
                )
            } else if let Some(gpu_f) = snap.gpu_frame.as_ref() {
                format!(
                    "{} ({}x) | tick {} | pop {} | {:.1} tps ({:.2}x) | {:.0} fps | {:.1}x\n\
                     {} [{}] | style:{} (R/C/F) | color:{} (1/2/3/4) | walls:{} (B)\n\
                     GPU 3D Voronoi/Darkfield/SDF | Click:inspect T:track W:weights H:hud P:png S:save Space . [/] 0 Esc{}{}",
                    run_label,
                    speed_mult,
                    snap.tick,
                    snap.population,
                    disp_tps,
                    disp_tps * meta.dt_seconds,
                    disp_fps,
                    viewport.zoom(),
                    meta.model,
                    meta.backend,
                    v7_style_label(gpu_f.req.style),
                    v7_color_label(gpu_f.req.color_mode),
                    if gpu_f.req.show_barriers { "on" } else { "off" },
                    banner_suffix,
                    sel_line,
                )
            } else if meta.is_v4 {
                format!(
                    "{} ({}x) | tick {} | pop {} | {:.1} tps ({:.2}x) | {:.0} fps | {:.1}x\n\
                     {} [{}] | color:{} (1/2/3/4) | field:{} (C/F) | walls:{} (B) | look:{} (R)\n\
                     contacts {:.2} | epi_div {:.3} | Click:inspect T:track W:weights H:hud P:png S:save Space . [/] 0 Esc{}{}",
                    run_label,
                    speed_mult,
                    snap.tick,
                    snap.population,
                    disp_tps,
                    disp_tps * meta.dt_seconds,
                    disp_fps,
                    viewport.zoom(),
                    meta.model,
                    meta.backend,
                    color_mode.name(),
                    field_layer.name(),
                    if show_barriers { "on" } else { "off" },
                    look.name(),
                    snap.mean_contacts,
                    snap.epi_div,
                    banner_suffix,
                    sel_line,
                )
            } else {
                format!(
                    "{} ({}x) | tick {} | pop {} | {:.1} tps ({:.2}x) | {:.0} fps | {:.1}x\n\
                     {} [{}] | color:{} (1/3) | field:{} (C/F) | walls:{} (B) | look:{} (R)\n\
                     vort {:.3} | Click:inspect T:track W:weights H:hud P:png S:save Space . [/] 0 Esc{}{}",
                    run_label,
                    speed_mult,
                    snap.tick,
                    snap.population,
                    disp_tps,
                    disp_tps * meta.dt_seconds,
                    disp_fps,
                    viewport.zoom(),
                    meta.model,
                    meta.backend,
                    color_mode.name(),
                    field_layer.name(),
                    if show_barriers { "on" } else { "off" },
                    look.name(),
                    snap.rms_vorticity,
                    banner_suffix,
                    sel_line,
                )
            };
            if show_hud {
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
            }

            let camera = viewport.camera(LinearRgba {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            })?;

            let mut v7_quad_slot: Option<SurfaceMesh> = None;
            let mut field_quad_slot: Option<SurfaceMesh> = None;
            let mut use_bloom = false;

            if let Some(gpu_f) = snap.gpu_frame.as_ref() {
                dots.clear();
                halos.clear();
                let need_gpu_tex = match &cached_gpu_tex {
                    Some((t, r, _)) => *t != snap.tick || *r != gpu_f.req,
                    None => true,
                };
                if need_gpu_tex {
                    let tex =
                        gpu_rgba8_to_texture(gpu_f.width, gpu_f.height, &gpu_f.rgba, &srgb_lut)?;
                    cached_gpu_tex = Some((snap.tick, gpu_f.req, tex));
                }
                v7_quad_slot = Some(v7_camera_quad(&viewport, gpu_f.req)?);
            } else {
                let need_tex = match &cached_tex {
                    Some((t, l, b, _)) => {
                        *t != snap.tick || *l != field_layer || *b != show_barriers
                    }
                    None => true,
                };
                if need_tex {
                    let tex = build_field_texture(snap, field_layer, show_barriers)?;
                    cached_tex = Some((snap.tick, field_layer, show_barriers, tex));
                }
                field_quad_slot = Some(centered_periodic_quad(&viewport)?);

                // Lower organisms into GPU DotCloudDraw
                let dot_r =
                    dot_radius_with(&viewport, DOT_RADIUS_MIN_POINTS, Some(snap.cell_radius));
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
                    let r_org = if o.radius > 0.0 {
                        dot_radius_with(&viewport, DOT_RADIUS_MIN_POINTS, Some(f64::from(o.radius)))
                    } else {
                        dot_r
                    };
                    dots.push(CloudDot {
                        center,
                        radius: r_org,
                        color,
                    });
                    if look == Look::Glow {
                        halos.push(CloudDot {
                            center,
                            radius: r_org * halo_factor(o.energy_norm * 4.0),
                            color: LinearRgba {
                                a: HALO_ALPHA,
                                ..color
                            },
                        });
                    }
                }
                use_bloom = look == Look::Glow;
            }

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

            let selection_ring_mesh: Option<SurfaceMesh> =
                if show_hud && let Some(ref cell) = selected_cell {
                    let cell_r = if cell.radius > 0.0 {
                        cell.radius
                    } else {
                        snap.cell_radius
                    };
                    let reticle_r = dot_radius_with(&viewport, DOT_RADIUS_MIN_POINTS, Some(cell_r));
                    selection_ring_around(&viewport, cell.position, reticle_r).ok()
                } else {
                    None
                };

            let mut draws: Vec<ThreeDDraw<'_>> = Vec::with_capacity(8);
            if let (Some(q), Some((_, _, tex))) = (&v7_quad_slot, &cached_gpu_tex) {
                draws.push(ThreeDDraw::Surface(SurfaceDraw::image(q, tex)));
            } else if let (Some(q), Some((_, _, _, tex))) = (&field_quad_slot, &cached_tex) {
                draws.push(ThreeDDraw::Surface(SurfaceDraw::image(q, tex)));
            }
            if !halos.is_empty() {
                draws.push(ThreeDDraw::DotCloud(halo_cloud));
            }
            if !dots.is_empty() {
                draws.push(ThreeDDraw::DotCloud(dot_cloud));
            }
            let world_draw_count = draws.len();
            if let Some(ref ring) = selection_ring_mesh {
                draws.push(ThreeDDraw::Surface(SurfaceDraw {
                    shading: [0.0; 3],
                    depth_test: false,
                    ..SurfaceDraw::new(ring)
                }));
            }
            if show_hud && let Some((_, plate, glyphs)) = &cached_hud {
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
            if use_bloom {
                let sigma =
                    (BLOOM_SIGMA_POINTS * viewport.pixels_per_point()).min(BLOOM_SIGMA_MAX_PIXELS);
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
                    let (frame, _report) = renderer.render_three_d_rgba8(&job).map_err(|err| {
                        CoreError::StateConflict {
                            operation: "render offscreen cellular studio frame",
                            detail: err.to_string(),
                        }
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

            if want_screenshot {
                want_screenshot = false;
                let shot_res: Result<(u32, u32, PathBuf), CoreError> = if let Some(gpu_f) =
                    snap.gpu_frame.as_ref()
                {
                    save_rgba8_png_atomic(
                        &shared.checkpoint_dir,
                        meta.model_tag,
                        snap.tick,
                        gpu_f.width,
                        gpu_f.height,
                        &gpu_f.rgba,
                    )
                    .map(|p| (gpu_f.width, gpu_f.height, p))
                } else {
                    (|| -> Result<(u32, u32, PathBuf), CoreError> {
                        let [sw, sh] = viewport.drawable();
                        let mut clean_job = ThreeDJob::new_with_threads(
                            &camera,
                            &draws[..world_draw_count],
                            Tiling::default(),
                            limits,
                            prep_threads,
                        )
                        .map_err(|err| CoreError::NumericalInvalid {
                            quantity: "cellular studio screenshot job",
                            detail: err.to_string(),
                        })?;
                        if use_bloom {
                            let sigma = (BLOOM_SIGMA_POINTS * viewport.pixels_per_point())
                                .min(BLOOM_SIGMA_MAX_PIXELS);
                            if let Ok(bloom) = Bloom::new(0.28, sigma) {
                                clean_job = clean_job.with_bloom(bloom);
                            }
                        }
                        let (frame, _) = match &mut target {
                            RenderTarget::Offscreen { renderer, .. } => renderer
                                .render_three_d_rgba8(&clean_job)
                                .map_err(|err| CoreError::StateConflict {
                                    operation: "render offscreen studio screenshot",
                                    detail: err.to_string(),
                                })?,
                            RenderTarget::Window(_) => {
                                if screenshot_renderer.is_none() {
                                    screenshot_renderer =
                                        Some(MetalRenderer::new().map_err(|err| {
                                            CoreError::MissingCapability {
                                                capability: format!(
                                                    "Metal screenshot renderer unavailable: {err}"
                                                ),
                                            }
                                        })?);
                                }
                                let Some(r) = screenshot_renderer.as_mut() else {
                                    return Err(CoreError::StateConflict {
                                        operation: "render studio screenshot",
                                        detail: "screenshot renderer unavailable".to_owned(),
                                    });
                                };
                                r.render_three_d_rgba8(&clean_job).map_err(|err| {
                                    CoreError::StateConflict {
                                        operation: "render studio screenshot",
                                        detail: err.to_string(),
                                    }
                                })?
                            }
                        };
                        let out = save_rgba8_png_atomic(
                            &shared.checkpoint_dir,
                            meta.model_tag,
                            snap.tick,
                            sw,
                            sh,
                            frame.as_bytes(),
                        )?;
                        Ok((sw, sh, out))
                    })()
                };
                match shot_res {
                    Ok((sw, sh, path)) => {
                        let path_s = path.display().to_string();
                        emit_json(
                            options.quiet,
                            &CellularRecord::Screenshot {
                                schema: CELLULAR_STUDIO_SCHEMA,
                                tick: snap.tick,
                                width: sw,
                                height: sh,
                                path: path_s.clone(),
                            },
                        );
                        status_banner = Some((
                            format!("png {path_s}"),
                            Instant::now() + Duration::from_secs(4),
                        ));
                    }
                    Err(err) => {
                        status_banner = Some((
                            format!("png err: {err}"),
                            Instant::now() + Duration::from_secs(5),
                        ));
                    }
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
                let (clock_color, clock_field, clock_look) = if meta.model_tag == "v8" {
                    ("push-and-aim", "none", "discs")
                } else if let Some(gpu_f) = snap.gpu_frame.as_ref() {
                    (
                        v7_color_label(gpu_f.req.color_mode),
                        if gpu_f.req.show_barriers {
                            "sdf-barriers"
                        } else {
                            "no-barriers"
                        },
                        v7_style_label(gpu_f.req.style),
                    )
                } else {
                    (color_mode.name(), field_layer.name(), look.name())
                };
                emit_json(
                    options.quiet,
                    &CellularRecord::Clock {
                        schema: CELLULAR_STUDIO_SCHEMA,
                        tick: snap.tick,
                        population: snap.population,
                        ticks_per_second: disp_tps,
                        sim_to_wall: disp_tps * meta.dt_seconds,
                        frames_per_second: disp_fps,
                        zoom: viewport.zoom(),
                        speed: SPEED_STEPS[speed_idx],
                        color: clock_color,
                        field: clock_field,
                        look: clock_look,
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

    // Clean shutdown of worker and window (WorkerGuard also enforces join on any early `?` error return)
    worker.stop_and_join();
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
        final_population: final_snap.map_or(0, |s| s.population),
        frames_drawn,
        non_black_pixels: last_non_black,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    };
    emit_json(options.quiet, &CellularRecord::End { report: &report });

    // Silence unused-import warning cleanly in case HUD constants evolve
    let _ = (HUD_PLATE_COLOR, HUD_PLATE_OPACITY);

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v7_camera_quad_stays_strictly_within_camera_norm_across_seam_wraps() {
        let extent = [256.0, 256.0];
        let viewport = Viewport::fit(extent, [1280, 720]).expect("fit viewport");
        let camera = viewport
            .camera(LinearRgba {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            })
            .expect("viewport camera");
        let tex =
            Texture::from_premultiplied_linear_unhashed(2, 2, vec![[0.25, 0.5, 0.75, 1.0]; 4])
                .expect("dummy gpu texture");

        // Test extreme stale-frame offsets (including full-world vertical/horizontal seam wrap
        // and half-world zoom=1 corner worst cases) to ensure `ThreeDJob` never rejects the quad.
        for &(cam_x, cam_y, view_w, view_h) in &[
            (0.0_f32, 0.0_f32, 256.0_f32, 256.0_f32),
            (255.9_f32, 0.1_f32, 256.0_f32, 256.0_f32),
            (0.1_f32, 255.9_f32, 256.0_f32, 256.0_f32),
            (256.0_f32, 256.0_f32, 256.0_f32, 144.0_f32),
            (512.0_f32, -256.0_f32, 300.0_f32, 300.0_f32),
        ] {
            let req = V7RenderRequest {
                width: 2,
                height: 2,
                cam_x,
                cam_y,
                view_w,
                view_h,
                style: V7RenderStyle::OrganicVoronoi,
                color_mode: V7ColorMode::Bioelectric,
                show_barriers: true,
                exposure: 1.35,
            };
            let quad = v7_camera_quad(&viewport, req).expect("camera quad");
            let draws = [ThreeDDraw::Surface(SurfaceDraw::image(&quad, &tex))];
            let _job = ThreeDJob::new_with_threads(
                &camera,
                &draws,
                Tiling::default(),
                ThreeDPreparationLimits::default(),
                1,
            )
            .expect("v7 camera quad must never exceed Viewport::camera max_allowable_norm");
        }
    }

    #[test]
    fn save_checkpoint_in_creates_missing_dir_and_roundtrips_every_cellular_generation() {
        let presets_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../presets");
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let base = std::env::temp_dir().join(format!(
            "flife_studio_ckpt_all_v_{}_{}",
            std::process::id(),
            unique
        ));

        // 1. V7 CPU -> Checkpoint v10 (`FLV7FILE`)
        let raw_v7 =
            std::fs::read_to_string(presets_dir.join("baffles-ecosystem-v7.toml")).expect("v7");
        let mut cfg_v7 = RunConfig::from_toml(&raw_v7).expect("parse v7");
        cfg_v7.world.width = 64.0;
        cfg_v7.world.height = 64.0;
        cfg_v7.world.grid_width = 32;
        cfg_v7.world.grid_height = 32;
        cfg_v7.population.initial_count = 32;
        cfg_v7.population.maximum_count = 128;
        let v7_engine = CellularEngine::V7Cpu {
            world: Box::new(
                V7World::new(flife_core::validate(cfg_v7).expect("valid v7")).expect("v7 world"),
            ),
        };
        let v7_dir = base.join("v7");
        assert!(!v7_dir.exists());
        let (t7, p7, path7) = v7_engine.save_checkpoint_in(&v7_dir).expect("save v7");
        assert_eq!(
            detect_cellular_input(&path7).expect("detect v7"),
            Some(CellularKind::V7Checkpoint)
        );
        let rel7 = V7World::load_checkpoint_file(&path7).expect("reload v7");
        assert_eq!((rel7.tick().get(), rel7.organisms().len()), (t7, p7));

        // 2. V6 CPU -> Checkpoint v8 (`FLV6FILE`)
        let raw_v6 = std::fs::read_to_string(presets_dir.join("protoplasm-v6.toml")).expect("v6");
        let mut cfg_v6 = RunConfig::from_toml(&raw_v6).expect("parse v6");
        cfg_v6.world.width = 64.0;
        cfg_v6.world.height = 64.0;
        cfg_v6.world.grid_width = 32;
        cfg_v6.world.grid_height = 32;
        cfg_v6.population.initial_count = 24;
        cfg_v6.population.maximum_count = 128;
        let v6_engine = CellularEngine::V6Cpu {
            world: Box::new(
                V6World::new(flife_core::validate(cfg_v6).expect("valid v6")).expect("v6 world"),
            ),
        };
        let (t6, p6, path6) = v6_engine
            .save_checkpoint_in(&base.join("v6"))
            .expect("save v6");
        assert_eq!(
            detect_cellular_input(&path6).expect("detect v6"),
            Some(CellularKind::V6Checkpoint)
        );
        let rel6 = V6World::decode_checkpoint_v8(&std::fs::read(&path6).expect("read v6"))
            .expect("reload v6");
        assert_eq!((rel6.tick().get(), rel6.organisms().len()), (t6, p6));

        // 3. V5 CPU -> Checkpoint v7 (`FLV5FILE`)
        let raw_v5 = std::fs::read_to_string(presets_dir.join("genesis-v5.toml")).expect("v5");
        let mut cfg_v5 = RunConfig::from_toml(&raw_v5).expect("parse v5");
        cfg_v5.world.width = 64.0;
        cfg_v5.world.height = 64.0;
        cfg_v5.world.grid_width = 32;
        cfg_v5.world.grid_height = 32;
        cfg_v5.population.initial_count = 24;
        cfg_v5.population.maximum_count = 128;
        let v5_engine = CellularEngine::V5Cpu {
            world: Box::new(
                V5World::new(flife_core::validate(cfg_v5).expect("valid v5")).expect("v5 world"),
            ),
        };
        let (t5, p5, path5) = v5_engine
            .save_checkpoint_in(&base.join("v5"))
            .expect("save v5");
        assert_eq!(
            detect_cellular_input(&path5).expect("detect v5"),
            Some(CellularKind::V5Checkpoint)
        );
        let rel5 = V5World::decode_checkpoint_v7(&std::fs::read(&path5).expect("read v5"))
            .expect("reload v5");
        assert_eq!((rel5.tick().get(), rel5.organisms().len()), (t5, p5));

        // 4. V4 CPU -> Checkpoint v6 (`FLV4CK06`)
        let raw_v4 = std::fs::read_to_string(presets_dir.join("genesis-v4.toml")).expect("v4");
        let mut cfg_v4 = RunConfig::from_toml(&raw_v4).expect("parse v4");
        cfg_v4.world.width = 64.0;
        cfg_v4.world.height = 64.0;
        cfg_v4.world.grid_width = 32;
        cfg_v4.world.grid_height = 32;
        cfg_v4.population.initial_count = 24;
        cfg_v4.population.maximum_count = 128;
        let v4_engine = CellularEngine::V4Cpu {
            world: Box::new(
                V4World::new(flife_core::validate(cfg_v4).expect("valid v4")).expect("v4 world"),
            ),
        };
        let (t4, p4, path4) = v4_engine
            .save_checkpoint_in(&base.join("v4"))
            .expect("save v4");
        assert_eq!(
            detect_cellular_input(&path4).expect("detect v4"),
            Some(CellularKind::V4Checkpoint)
        );
        let rel4 = V4World::decode_checkpoint_v6(&std::fs::read(&path4).expect("read v4"))
            .expect("reload v4");
        assert_eq!((rel4.tick().get(), rel4.organisms().len()), (t4, p4));

        // 5. V3 CPU -> Checkpoint v4 (`FLV3CKPT`)
        let raw_v3 = std::fs::read_to_string(presets_dir.join("biosphere-v3.toml")).expect("v3");
        let mut cfg_v3 = RunConfig::from_toml(&raw_v3).expect("parse v3");
        cfg_v3.world.width = 32.0;
        cfg_v3.world.height = 32.0;
        cfg_v3.world.grid_width = 32;
        cfg_v3.world.grid_height = 32;
        cfg_v3.population.initial_count = 24;
        cfg_v3.population.maximum_count = 128;
        let v3_engine = CellularEngine::V3Cpu {
            world: Box::new(
                V3World::new(flife_core::validate(cfg_v3).expect("valid v3")).expect("v3 world"),
            ),
        };
        let (t3, p3, path3) = v3_engine
            .save_checkpoint_in(&base.join("v3"))
            .expect("save v3");
        assert_eq!(
            detect_cellular_input(&path3).expect("detect v3"),
            Some(CellularKind::V3Checkpoint)
        );
        let rel3 = V3World::decode_checkpoint_v4(&std::fs::read(&path3).expect("read v3"))
            .expect("reload v3");
        assert_eq!((rel3.tick().get(), rel3.organisms().len()), (t3, p3));
    }

    #[test]
    fn save_checkpoint_in_roundtrips_all_five_metal_engines() {
        let presets_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../presets");
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let base = std::env::temp_dir().join(format!(
            "flife_studio_ckpt_metal_all_v_{}_{}",
            std::process::id(),
            unique
        ));
        let opts = CellularStudioOptions {
            controllers: ControllerChoice::Metal,
            ..CellularStudioOptions::default()
        };

        let cases = [
            (
                "baffles-ecosystem-v7.toml",
                CellularKind::V7Config,
                CellularKind::V7Checkpoint,
                "v7",
            ),
            (
                "protoplasm-v6.toml",
                CellularKind::V6Config,
                CellularKind::V6Checkpoint,
                "v6",
            ),
            (
                "genesis-v5.toml",
                CellularKind::V5Config,
                CellularKind::V5Checkpoint,
                "v5",
            ),
            (
                "genesis-v4.toml",
                CellularKind::V4Config,
                CellularKind::V4Checkpoint,
                "v4",
            ),
            (
                "biosphere-v3.toml",
                CellularKind::V3Config,
                CellularKind::V3Checkpoint,
                "v3",
            ),
        ];
        for (file, cfg_kind, ckpt_kind, sub) in cases {
            let raw = std::fs::read_to_string(presets_dir.join(file)).expect("read preset");
            let mut cfg = RunConfig::from_toml(&raw).expect("parse preset");
            let w = if cfg_kind == CellularKind::V3Config {
                32.0
            } else {
                64.0
            };
            cfg.world.width = w;
            cfg.world.height = w;
            cfg.world.grid_width = 32;
            cfg.world.grid_height = 32;
            cfg.population.initial_count = 24;
            cfg.population.maximum_count = 128;
            let validated = flife_core::validate(cfg).expect("valid tiny config");
            let tmp_toml = base.join(format!("{sub}_tiny.toml"));
            std::fs::create_dir_all(&base).expect("mkdir");
            std::fs::write(&tmp_toml, validated.canonical_toml()).expect("write tiny toml");

            let (mut engine, meta) = match build_engine(&tmp_toml, cfg_kind, &opts) {
                Ok(pair) => pair,
                Err(CoreError::MissingCapability { .. }) => return, // Skip cleanly on non-Metal hosts
                Err(err) => panic!("metal build_engine failed for {sub}: {err}"),
            };
            assert!(
                meta.backend.starts_with("metal-"),
                "expected metal backend for {sub}, got {}",
                meta.backend
            );
            engine.step_batch(2).expect("step 2 ticks on Metal");
            let (tick, pop, saved) = engine
                .save_checkpoint_in(&base.join(sub))
                .expect("atomic Metal save_checkpoint_in");
            assert_eq!(tick, 2, "Metal {sub} saved checkpoint must be at tick 2");
            assert!(pop > 0, "Metal {sub} must have live organisms");
            assert_eq!(
                detect_cellular_input(&saved).expect("detect saved ckpt"),
                Some(ckpt_kind)
            );
            let test_req = V7RenderRequest {
                width: 32,
                height: 32,
                cam_x: (w * 0.5) as f32,
                cam_y: (w * 0.5) as f32,
                view_w: w as f32,
                view_h: w as f32,
                style: V7RenderStyle::Auto,
                color_mode: V7ColorMode::Bioelectric,
                show_barriers: true,
                exposure: 1.0,
            };
            // Reload saved checkpoint directly through `build_engine` onto BOTH CPU and Metal!
            let (mut reloaded_cpu, rmeta_cpu) = build_engine(
                &saved,
                ckpt_kind,
                &CellularStudioOptions {
                    controllers: ControllerChoice::Cpu,
                    ..CellularStudioOptions::default()
                },
            )
            .expect("reload saved Metal checkpoint onto CPU via build_engine");
            assert_eq!(rmeta_cpu.model, meta.model);
            let cpu_snap = reloaded_cpu
                .snapshot(test_req)
                .expect("snapshot reloaded CPU checkpoint");
            assert_eq!(
                (cpu_snap.tick, cpu_snap.population),
                (tick, pop),
                "reloaded CPU {sub} checkpoint must preserve tick and population"
            );

            let (mut reloaded_metal, rmeta_metal) = build_engine(&saved, ckpt_kind, &opts)
                .expect("reload saved Metal checkpoint onto Metal via build_engine");
            assert_eq!(rmeta_metal.backend, meta.backend);
            let metal_snap = reloaded_metal
                .snapshot(test_req)
                .expect("snapshot reloaded Metal checkpoint");
            assert_eq!(
                (metal_snap.tick, metal_snap.population),
                (tick, pop),
                "reloaded Metal {sub} checkpoint must preserve tick and population"
            );
            // Bit-exact `W` weight-dump parity between CPU and Metal across all 5 cellular generations!
            if let Some(first_org) = cpu_snap.orgs.first() {
                let d_cpu = reloaded_cpu
                    .dump_weights_by_id(first_org.id)
                    .expect("cpu dump_weights_by_id")
                    .expect("live org on cpu");
                let d_gpu = reloaded_metal
                    .dump_weights_by_id(first_org.id)
                    .expect("metal dump_weights_by_id")
                    .expect("live org on metal");
                assert_eq!(
                    (d_gpu.tick, d_gpu.id, d_gpu.lineage, d_gpu.generation),
                    (d_cpu.tick, d_cpu.id, d_cpu.lineage, d_cpu.generation)
                );
                assert_eq!(
                    d_gpu.genome_traits, d_cpu.genome_traits,
                    "{sub} genome traits mismatch"
                );
                assert_eq!(
                    d_gpu.weights_f16_bits, d_cpu.weights_f16_bits,
                    "{sub} F16 weight bits mismatch"
                );
                assert!(!d_gpu.weights_f16_bits.is_empty());
            }
            assert!(
                reloaded_metal
                    .dump_weights_by_id(u64::MAX)
                    .expect("absent id metal dump")
                    .is_none()
            );
            reloaded_metal
                .step_batch(1)
                .expect("step reloaded Metal checkpoint 1 more tick");
            let stepped = reloaded_metal
                .snapshot(test_req)
                .expect("snapshot stepped Metal checkpoint");
            assert_eq!(
                stepped.tick,
                tick + 1,
                "reloaded Metal {sub} must advance cleanly to tick {}",
                tick + 1
            );
        }
    }

    #[test]
    fn build_field_texture_honors_show_barriers_toggle() {
        let snap = CellularSnapshot {
            tick: 0,
            population: 0,
            gx: 2,
            gy: 2,
            cell_radius: 0.5,
            orgs: Vec::new(),
            gpu_frame: None,
            energy: vec![0.0; 4],
            barrier: vec![1.0, 0.0, 0.0, 0.0],
            pressure: Vec::new(),
            vorticity: Vec::new(),
            morph0: Vec::new(),
            morph1: Vec::new(),
            morph2: Vec::new(),
            protease: Vec::new(),
            epi_div: 0.0,
            mean_contacts: 0.0,
            rms_vorticity: 0.0,
        };
        let with_walls =
            build_field_texture(&snap, CellularFieldLayer::BarriersOnly, true).expect("walls on");
        let without_walls =
            build_field_texture(&snap, CellularFieldLayer::BarriersOnly, false).expect("walls off");
        let px_on = with_walls.texel(0, 0).expect("texel on");
        let px_off = without_walls.texel(0, 0).expect("texel off");
        assert!(
            px_on.r > 0.05 && px_on.g > 0.05 && px_on.b > 0.05,
            "barrier wall must be visible when show_barriers=true"
        );
        assert_eq!(
            (px_off.r, px_off.g, px_off.b),
            (0.0, 0.0, 0.0),
            "barrier wall must hide cleanly when show_barriers=false"
        );
    }

    #[test]
    fn inspect_rows_handles_toroidal_seam_benthic_tiebreak_and_lineage_handoff() {
        let mk = |id: u64, lineage: u64, x: f32, y: f32, energy: f32| LiveOrgRow {
            id,
            lineage,
            generation: 2,
            age_ticks: 15,
            x,
            y,
            radius: 0.5,
            energy,
            energy_norm: 0.5,
            contacts: 3,
            kin_contacts: 2,
            share: 0.4,
            c_eff4: [0.0; 4],
            c_base4: [0.0; 4],
            armor: 0.1,
            bite: 0.2,
            a_v3: [0.0; 8],
            h_v3: [0.0; 8],
            lineage_slot: (lineage % 65_535) as u16,
        };
        let rows = vec![
            mk(10, 100, 63.9, 63.9, 5.0),
            mk(25, 200, 20.0, 20.0, 4.0),
            mk(21, 200, 20.0, 20.0, 8.0),
            mk(31, 300, 30.0, 30.0, 6.5),
            mk(32, 300, 32.0, 32.0, 12.0),
        ];

        // Toroidal seam wrap finds org #10 at (63.9, 63.9) from query (0.05, 0.05)
        let seam = inspect_nearest_in_rows(7, &rows, 0.05, 0.05, 0.5, [64.0, 64.0], false)
            .expect("toroidal seam pick");
        assert_eq!((seam.tick, seam.id, seam.lineage), (7, 10, 100));

        // Benthic mode must NOT wrap Y across the top/bottom boundary
        assert!(
            inspect_nearest_in_rows(7, &rows, 63.9, 0.05, 0.5, [64.0, 64.0], true).is_none(),
            "benthic pick must not wrap across Y boundary"
        );

        // Deterministic tie-break picks smallest ID (#21 over #25)
        let tied = inspect_nearest_in_rows(7, &rows, 20.0, 20.0, 0.5, [64.0, 64.0], false)
            .expect("tie pick");
        assert_eq!(tied.id, 21);

        // Exact lookup returns handed_off == false
        let exact = inspect_by_id_in_rows(8, &rows, 31, Some(300)).expect("exact lookup");
        assert_eq!((exact.id, exact.handed_off), (31, false));

        // Missing ID with lineage fallback hands off to highest-energy heir (#32, E=12.0)
        let heir = inspect_by_id_in_rows(8, &rows, 999, Some(300)).expect("heir handoff");
        assert_eq!((heir.id, heir.lineage, heir.handed_off), (32, 300, true));

        // Extinct lineage returns None
        assert!(inspect_by_id_in_rows(8, &rows, 999, Some(9999)).is_none());

        // Non-finite energy heir is skipped cleanly in favor of finite living heir,
        // and non-positive world extents return None without NaN.
        let mut nan_rows = vec![
            mk(41, 400, 10.0, 10.0, f32::NAN),
            mk(42, 400, 12.0, 12.0, 3.0),
        ];
        let finite_heir = inspect_by_id_in_rows(9, &nan_rows, 999, Some(400))
            .expect("must skip NaN energy heir and pick finite heir");
        assert_eq!(finite_heir.id, 42);
        nan_rows[1].energy = f32::NAN;
        assert!(inspect_by_id_in_rows(9, &nan_rows, 999, Some(400)).is_none());
        assert!(inspect_nearest_in_rows(9, &rows, 20.0, 20.0, 1.0, [0.0, 64.0], false).is_none());
    }

    #[test]
    fn pick_world_point_rejects_benthic_void_and_wraps_toroidal() {
        let vp = Viewport::fit([64.0, 64.0], [256, 256])
            .expect("fit")
            .with_view([32.0, 2.0], 2.0)
            .expect("zoom near top edge");
        // Top-quarter click at y_logical=16 lands above y=0 (raw_y = 2 + (16 - 128)/8 = -12).
        assert!(
            pick_world_point(&vp, [128.0, 16.0], [256.0, 256.0], true).is_none(),
            "benthic click in sky void above y=0 must return None instead of wrapping to seabed"
        );
        let wrapped = pick_world_point(&vp, [128.0, 16.0], [256.0, 256.0], false)
            .expect("toroidal click near top edge must wrap cleanly");
        assert!((wrapped[1] - 52.0).abs() < 1e-6, "got y={}", wrapped[1]);
        // Center click at (128, 128) lands squarely inside the world at (32, 2).
        let center = pick_world_point(&vp, [128.0, 128.0], [256.0, 256.0], true)
            .expect("benthic in-bounds click must succeed");
        assert!((center[0] - 32.0).abs() < 1e-6 && (center[1] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn save_rgba8_png_atomic_validates_writes_valid_png_and_cleans_tmp() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "flife_studio_png_atomic_{}_{}",
            std::process::id(),
            unique
        ));
        let rgba = vec![
            255_u8, 64, 128, 255, 10, 200, 30, 255, 0, 0, 0, 255, 80, 90, 240, 255,
        ];
        let out = save_rgba8_png_atomic(&dir, "v7", 42, 2, 2, &rgba).expect("save png");
        assert_eq!(
            out.file_name().and_then(|n| n.to_str()),
            Some("studio_v7_tick_00000042.png")
        );
        let bytes = std::fs::read(&out).expect("read png");
        assert!(
            bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
            "PNG signature must match"
        );
        let leftover_tmp = std::fs::read_dir(&dir)
            .expect("read_dir")
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().contains(".tmp."));
        assert!(
            !leftover_tmp,
            "atomic rename must leave no leftover .tmp staging file"
        );
        assert!(save_rgba8_png_atomic(&dir, "v7", 42, 0, 2, &[]).is_err());
        assert!(save_rgba8_png_atomic(&dir, "v7", 42, 2, 2, &[0_u8; 4]).is_err());
    }

    #[test]
    fn a_v8_world_steps_draws_saves_and_reopens_live() {
        let preset =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../presets/foam-uniform-v8.toml");
        assert_eq!(
            detect_cellular_input(&preset).expect("detects"),
            Some(CellularKind::V8Config)
        );
        let options = CellularStudioOptions {
            ab_switches: [
                "world.width=64.0",
                "world.height=64.0",
                "world.grid_width=64",
                "world.grid_height=64",
                "population.initial_count=1200",
                "population.maximum_count=1500",
            ]
            .map(str::to_owned)
            .to_vec(),
            ..CellularStudioOptions::default()
        };
        let (mut engine, meta) = match build_engine(&preset, CellularKind::V8Config, &options) {
            Ok(pair) => pair,
            Err(CoreError::MissingCapability { .. }) => return,
            Err(err) => panic!("metal v8 build failed: {err}"),
        };
        assert_eq!((meta.model_tag, meta.world), ("v8", [64.0, 64.0]));
        engine.step_batch(4).expect("steps");
        let req = V7RenderRequest {
            width: 96,
            height: 96,
            cam_x: 32.0,
            cam_y: 32.0,
            view_w: 64.0,
            view_h: 64.0,
            style: V7RenderStyle::Auto,
            color_mode: V7ColorMode::Bioelectric,
            show_barriers: false,
            exposure: 1.0,
        };
        let snap = engine.snapshot(req).expect("snapshot");
        let frame = snap.gpu_frame.as_ref().expect("a drawn frame").rgba.clone();
        let lit = frame.chunks(4).filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0);
        assert!(snap.tick == 4 && snap.population > 0 && lit.count() > 500);

        let dir = std::env::temp_dir().join(format!("flife_studio_v8_{}", std::process::id()));
        let (tick, population, path) = engine.save_checkpoint_in(&dir).expect("saves");
        assert_eq!((tick, population), (4, snap.population));
        let kind = detect_cellular_input(&path)
            .expect("detects")
            .expect("cellular");
        assert_eq!(kind, CellularKind::V8Checkpoint);
        let (mut again, _) =
            build_engine(&path, kind, &CellularStudioOptions::default()).expect("reopens");
        for world in [&mut engine, &mut again] {
            world.step_batch(20).expect("steps");
        }

        // A click finds an organism, follows it, and names what it inherited.
        let picked = engine
            .inspect_nearest_on_device(32.0, 32.0, 64.0)
            .expect("reads")
            .expect("somebody lives");
        let chemistry = picked.chemistry.as_ref().expect("a v8 organism");
        assert!(!chemistry.eats.is_empty() && picked.energy > 0.0);
        let followed = engine
            .inspect_by_id_on_device(picked.id, None)
            .expect("reads");
        assert_eq!(followed.as_ref(), Some(&picked));
        let dump = engine
            .dump_weights_by_id(picked.id)
            .expect("reads")
            .expect("alive");
        assert_eq!(
            (dump.genome_traits.len(), dump.weights_f16_bits.len()),
            (100, 3092)
        );
        assert!(
            engine
                .dump_weights_by_id(u64::MAX)
                .expect("reads")
                .is_none()
        );
        // A dead organism is gone, or hands over to a relative when tracked.
        assert!(
            engine
                .inspect_by_id_on_device(u64::MAX, None)
                .expect("reads")
                .is_none()
        );
        let relative = engine
            .inspect_by_id_on_device(u64::MAX, Some(picked.lineage))
            .expect("reads")
            .expect("the lineage lives");
        assert!(relative.handed_off && relative.lineage == picked.lineage);
        assert!(
            serde_json::to_string(&relative.record(true))
                .expect("json")
                .contains("\"eats\":[")
        );

        // Looking changed nothing.
        let states = [&engine, &again].map(|world| match world {
            CellularEngine::V8Metal { engine, .. } => engine.state().expect("state").digest(),
            _ => panic!("not a v8 world"),
        });
        assert!(states[0] == states[1], "a reopened world diverged");

        assert!(
            build_engine(&path, kind, &options).is_err(),
            "new rules on a checkpoint"
        );
        let coloured = CellularStudioOptions {
            color_override: Some(CellularColorMode::Lineage),
            ..CellularStudioOptions::default()
        };
        assert!(matches!(
            build_engine(&preset, CellularKind::V8Config, &coloured),
            Err(CoreError::MissingCapability { .. })
        ));
    }

    #[test]
    fn v7_metal_inspect_and_png_capture_end_to_end() {
        let presets_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../presets");
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "flife_studio_v7_inspect_png_{}_{}",
            std::process::id(),
            unique
        ));
        let raw = std::fs::read_to_string(presets_dir.join("baffles-ecosystem-v7.toml"))
            .expect("read v7 preset");
        let mut cfg = RunConfig::from_toml(&raw).expect("parse v7");
        cfg.world.width = 64.0;
        cfg.world.height = 64.0;
        cfg.world.grid_width = 32;
        cfg.world.grid_height = 32;
        cfg.population.initial_count = 32;
        cfg.population.maximum_count = 128;
        let validated = flife_core::validate(cfg).expect("valid tiny v7");
        std::fs::create_dir_all(&dir).expect("mkdir");
        let cfg_path = dir.join("tiny_v7.toml");
        std::fs::write(&cfg_path, validated.canonical_toml()).expect("write tiny v7");

        let (mut engine, meta) = match build_engine(
            &cfg_path,
            CellularKind::V7Config,
            &CellularStudioOptions {
                controllers: ControllerChoice::Metal,
                ..CellularStudioOptions::default()
            },
        ) {
            Ok(pair) => pair,
            Err(CoreError::MissingCapability { .. }) => return,
            Err(err) => panic!("metal v7 build failed: {err}"),
        };
        assert!(meta.is_v7_metal);
        engine.step_batch(2).expect("step 2 ticks on Metal");

        // Wide pick finds a real live organism on Metal GPU, then exact ID lookup matches it.
        let picked = engine
            .inspect_nearest_on_device(32.0, 32.0, 64.0)
            .expect("v7 metal nearest pick")
            .expect("must find live organism");
        assert_eq!(picked.tick, 2);
        assert!(picked.energy > 0.0 && picked.energy.is_finite());

        let exact = engine
            .inspect_by_id_on_device(picked.id, Some(picked.lineage))
            .expect("v7 metal id lookup")
            .expect("must find same organism by id");
        assert_eq!(
            (exact.id, exact.lineage, exact.handed_off),
            (picked.id, picked.lineage, false)
        );

        // Live GPU snapshot + atomic PNG capture produces a valid non-empty PNG.
        let req = V7RenderRequest {
            width: 64,
            height: 64,
            cam_x: picked.position[0] as f32,
            cam_y: picked.position[1] as f32,
            view_w: 32.0,
            view_h: 32.0,
            style: V7RenderStyle::Auto,
            color_mode: V7ColorMode::Bioelectric,
            show_barriers: true,
            exposure: 1.35,
        };
        let snap = engine.snapshot(req).expect("gpu snapshot");
        let gpu_f = snap.gpu_frame.as_ref().expect("v7 gpu_frame");
        let png_path = save_rgba8_png_atomic(
            &dir,
            meta.model_tag,
            snap.tick,
            gpu_f.width,
            gpu_f.height,
            &gpu_f.rgba,
        )
        .expect("atomic v7 png");
        let png_bytes = std::fs::read(&png_path).expect("read png");
        assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(png_bytes.len() > 64);

        // `W` key weight dump on V7Metal matches exact organism ID and returns non-empty F16 weights.
        let dump = engine
            .dump_weights_by_id(picked.id)
            .expect("v7 metal weight dump")
            .expect("living org must dump weights");
        assert_eq!(
            (dump.id, dump.lineage, dump.tick),
            (picked.id, picked.lineage, 2)
        );
        assert_eq!(dump.genome_traits.len(), 20);
        assert!(dump.weights_f16_bits.len() >= 500);
        assert!(
            engine
                .dump_weights_by_id(u64::MAX)
                .expect("absent id weight dump")
                .is_none()
        );
    }
}
