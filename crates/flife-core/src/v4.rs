//! Modular `field-ecology-v4` feature registry, configuration, materialization,
//! and 16-aligned pure-scientific ABI contracts (`V4-01`).
//!
//! `field-ecology-v4` addresses the seven structural bottlenecks separating V3.1
//! from Fraser-class emergent multicellularity, strictly through independent
//! first-principles physical, chemical, and evolutionary rules (`INV-01`..`INV-15`):
//!
//! 1. **Geometric Spatial Retina (`[v4.retina]`, Option A `geometric` vs Option B `pinhole`):**
//!    128-input SO(2)-equivariant body-frame multi-ring receptive field (center + 4 inner
//!    probes at `r_1` + 4 outer probes at `r_2`), full 8D chemical species sensing
//!    (`z_center`, `z_front`), radial morphogen Laplacians (`lap_k`), and far-ring octave probes.
//! 2. **Overdamped Cellular Mechanics & Focal-Adhesion Anchoring (`[v4.mechanics]`):**
//!    Exact exponential Stokesian drag integrator with controller-modulated dissipative
//!    anchoring friction `gamma_eff = gamma_base * (1 + anchor_gain * anchor^2)`
//!    (Option A `overdamped` vs Option B `inertial`).
//! 3. **Sub-Cell Steric Resolution (`[v4.sterics]`):**
//!    - Option A (`subgrid-field`, strictly `INV-08` pure-field): `2x` finer continuum
//!      density & pressure grid (`2*gx x 2*gy`) resolving cell-diameter spacing with zero
//!      pairwise loops.
//!    - Option B (`hard-core`): purely repulsive short-range excluded volume (impenetrable
//!      matter only; zero adhesion, zero attraction, zero pairwise signaling).
//!    - Option C (`coarse-field`): legacy `1x` grid continuum pressure.
//! 4. **Bidirectional Morphogen Sculpting (`[v4.morphogens]`):**
//!    Option A (`bidirectional`): paid secretion (`+`) AND paid order-independent two-pass
//!    enzymatic clearing (`-`, `s_k *= exp(-k_clear * dt)`, strictly `s_k >= 0`) vs
//!    Option B (`secrete-only`).
//! 5. **Thermodynamically Conserved Extracellular Digestion (`[v4.trophics]`):**
//!    Option A (`lytic-release`): chemical toxicity & optional short-range protease damage
//!    release `lytic_release_fraction` of victim energy directly into the local conserved
//!    field `e` (`Transfer::LyticRelease`, exact `INV-03`), paired with neural-directed
//!    8D lytic emission (`neural-directed` vs `symplectic` vs `protease`) and an honest
//!    armor-vs-maintenance immunity tradeoff.
//! 6. **True Epigenetic Gene Regulation (`[v4.epigenetics]`):**
//!    Option A (`metabolic_differentiation = true`): a single clonal genome's recurrent
//!    state `h` modulates its expressed chemical affinity
//!    `a_eff = normalize(a_base + alpha_epi * E_reg * h)` on `S^7` (with honest
//!    `Flow::Remodeling` cost on rapid shifts), tight-junction expression, immunity, and
//!    substrate anchoring — enabling genuine multi-tissue organisms from one cell.
//! 7. **2-Hidden-Layer Independent F16 Brains (`128 -> H1 -> H2 -> 48` + `E_reg[8x8]`):**
//!    Default `H1=48, H2=32` (`9,408` F16 params/org) or compact `H1=32, H2=24` (`6,184`
//!    F16 params/org), strictly independent per organism (`INV-13`), with correlated
//!    layer/retina/channel/`E_reg` mutations and clonal somatic fidelity.
//!
//! Every `field-ecology-v1*`, `v2*`, and `v3*` configuration leaves `RunConfig::v4` as
//! `None`, preserving 100% byte-identical canonical TOML, hashes, and checkpoints.

use serde::Deserialize;

use crate::config::{ControllerConfig, RunConfig};
use crate::error::ConfigIssue;
use crate::model::{
    V4_ACTION_WIDTH, V4_EREG_PARAMS, V4_FIELD_PLANES, V4_MOMENT_CHANNELS, V4_MORPHOGEN_CHANNELS,
    V4_RECURRENT_WIDTH, V4_SENSOR_WIDTH, is_v4_model,
};
use crate::schema::Scope;

/// Checkpoint schema version for `field-ecology-v4` (`FLV4CKPT`).
pub const WORLD_V4_CHUNK_VERSION: u32 = 5;

/// Every modular `field-ecology-v4` feature toggle (12 stable kebab-case slugs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum V4Feature {
    /// 128-input SO(2)-equivariant geometric multi-ring spatial retina.
    GeometricRetina = 0,
    /// Overdamped low-Reynolds-number Stokesian mechanics + focal-adhesion anchoring.
    OverdampedMechanics = 1,
    /// 2x subgrid pure-field (`INV-08`) cell-resolved steric pressure.
    SubgridSterics = 2,
    /// Pure repulsive hard-core excluded volume (Option B non-INV-08 steric mode).
    HardCoreSterics = 3,
    /// Bidirectional paid morphogen secretion + enzymatic clearing.
    BidirectionalMorphogens = 4,
    /// Conserved extracellular lytic cytoplasm release (`Transfer::LyticRelease`).
    ExtracellularDigestion = 5,
    /// Short-range extracellular protease field + metabolic immunity armor tradeoff.
    ProteaseEnzyme = 6,
    /// Clonal epigenetic gene regulation of expressed 8D chemistry (`a_eff(h)`).
    EpigeneticDifferentiation = 7,
    /// Cell-expressed selective tight-junction conserved diffusion sealing.
    SelectiveTightJunctions = 8,
    /// 2D viscous fluid velocity field + Newton's 3rd-law recoil + upwind advection.
    ViscousFluid = 9,
    /// Static impermeable Neumann barriers & gravity.
    EnvironmentGeometry = 10,
    /// Pure read-only (`INV-09`) cellular presentation (`expressed`/`genome`/`lineage`).
    CellularVisuals = 11,
}

impl V4Feature {
    /// All 12 `field-ecology-v4` features in canonical bit order.
    pub const ALL: [Self; 12] = [
        Self::GeometricRetina,
        Self::OverdampedMechanics,
        Self::SubgridSterics,
        Self::HardCoreSterics,
        Self::BidirectionalMorphogens,
        Self::ExtracellularDigestion,
        Self::ProteaseEnzyme,
        Self::EpigeneticDifferentiation,
        Self::SelectiveTightJunctions,
        Self::ViscousFluid,
        Self::EnvironmentGeometry,
        Self::CellularVisuals,
    ];

    /// Stable kebab-case slug used in descriptors and reports.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::GeometricRetina => "geometric-retina",
            Self::OverdampedMechanics => "overdamped-mechanics",
            Self::SubgridSterics => "subgrid-sterics",
            Self::HardCoreSterics => "hard-core-sterics",
            Self::BidirectionalMorphogens => "bidirectional-morphogens",
            Self::ExtracellularDigestion => "extracellular-digestion",
            Self::ProteaseEnzyme => "protease-enzyme",
            Self::EpigeneticDifferentiation => "epigenetic-differentiation",
            Self::SelectiveTightJunctions => "selective-tight-junctions",
            Self::ViscousFluid => "viscous-fluid",
            Self::EnvironmentGeometry => "environment-geometry",
            Self::CellularVisuals => "cellular-visuals",
        }
    }

    /// Stable bit position in Checkpoint v5 feature bitmask.
    #[must_use]
    pub const fn bit(self) -> u64 {
        1_u64 << (self as u32)
    }

    /// Identity scope (`Scope::Presentation` for `cellular-visuals`, `Scope::Model` otherwise).
    #[must_use]
    pub const fn scope(self) -> Scope {
        match self {
            Self::CellularVisuals => Scope::Presentation,
            _ => Scope::Model,
        }
    }
}

/// Pure scientific `field-ecology-v4` 16-aligned ABI dimensions (identical across
/// Reference CPU, Apple Silicon Metal, and NVIDIA RTX 4090 CUDA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct V4Abi {
    /// Conserved chemical moment channels (`8`).
    pub conserved_moment_channels: u32,
    /// Bidirectional 4-octave morphogen channels (`8`).
    pub morphogen_channels: u32,
    /// Total planar F32 planes in `V4FieldState` (`24`).
    pub field_planes: u32,
    /// Total SO(2)-equivariant geometric retina inputs (`128`, includes `h[0..8]`).
    pub input_width: u32,
    /// Per-organism recurrent epigenetic state width (`8`).
    pub recurrent_state_width: u32,
    /// Total linear controller output width (`48`, includes `h` target & gate logits).
    pub raw_output_width: u32,
    /// Epigenetic regulatory matrix `E_reg` weights (`8 * 8 = 64`).
    pub ereg_params: u32,
}

impl V4Abi {
    /// Canonical `field-ecology-v4` 16-aligned ABI.
    #[must_use]
    pub const fn canonical() -> Self {
        Self {
            conserved_moment_channels: V4_MOMENT_CHANNELS,
            morphogen_channels: V4_MORPHOGEN_CHANNELS,
            field_planes: V4_FIELD_PLANES,
            input_width: V4_SENSOR_WIDTH,
            recurrent_state_width: V4_RECURRENT_WIDTH,
            raw_output_width: V4_ACTION_WIDTH,
            ereg_params: V4_EREG_PARAMS,
        }
    }

    /// Stable descriptor tag included in `ModelDescriptor`.
    #[must_use]
    pub fn descriptor_tag(self) -> String {
        format!(
            "v4:planes={}:mom={}:morph={}:in={}:rec={}:out={}:ereg={}",
            self.field_planes,
            self.conserved_moment_channels,
            self.morphogen_channels,
            self.input_width,
            self.recurrent_state_width,
            self.raw_output_width,
            self.ereg_params
        )
    }
}

/// Top-level `[v4]` configuration table for `field-ecology-v4*` models.
#[derive(Debug, Clone, PartialEq, Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
pub struct V4Config {
    /// `[v4.retina]`: 128-input geometric spatial vision vs pinhole ablation.
    pub retina: V4RetinaConfig,
    /// `[v4.mechanics]`: Overdamped Stokesian drag & controller focal-adhesion anchoring.
    pub mechanics: V4MechanicsConfig,
    /// `[v4.sterics]`: Subgrid pure-field (`INV-08`), hard-core excluded volume, or coarse pressure.
    pub sterics: V4StericsConfig,
    /// `[v4.morphogens]`: 8-channel 4-octave bidirectional secretion & enzymatic clearing.
    pub morphogens: V4MorphogenConfig,
    /// `[v4.ambient]`: Continuous ambient sunlight & optional Beer-Lambert canopy shading.
    pub ambient: V4AmbientConfig,
    /// `[v4.environment]`: Static impermeable Neumann barriers (`open`/`border`/`grid`/`maze`) & gravity.
    pub environment: V4EnvironmentConfig,
    /// `[v4.fluid]`: 2D viscous fluid momentum field & flux-conservative upwind advection.
    pub fluid: V4FluidConfig,
    /// `[v4.trophics]`: Conserved extracellular lytic digestion, protease enzyme, immunity armor & senescence.
    pub trophics: V4TrophicsConfig,
    /// `[v4.epigenetics]`: Clonal gene regulation of expressed 8D chemistry, remodeling cost & asymmetric budding.
    pub epigenetics: V4EpigeneticsConfig,
    /// `[v4.control]`: Motor gains, turn limit, reflex assist, and uptake valve settings.
    pub control: V4ControlConfig,
    /// `[v4.mutation]`: Correlated 2-layer structural, retina, channel & `E_reg` mutations + clonal fidelity.
    pub mutation: V4MutationConfig,
    /// `[v4.visual]`: Pure presentation (`INV-09`, excluded from model identity).
    pub visual: V4VisualConfig,
}

impl V4Config {
    /// Canonical ABI for this `field-ecology-v4` configuration.
    #[must_use]
    pub const fn abi(&self) -> V4Abi {
        V4Abi::canonical()
    }

    /// Whether this V4 configuration is strictly `INV-08` pure-field
    /// (`true` for `subgrid-field`, `coarse-field`, and `off`; `false` for `hard-core`).
    #[must_use]
    pub fn inv08_pure_field(&self) -> bool {
        self.sterics.mode != "hard-core"
    }

    /// Whether `feature` is active in this configuration.
    #[must_use]
    pub fn is_enabled(&self, feature: V4Feature) -> bool {
        match feature {
            V4Feature::GeometricRetina => self.retina.mode == "geometric",
            V4Feature::OverdampedMechanics => self.mechanics.mode == "overdamped",
            V4Feature::SubgridSterics => self.sterics.mode == "subgrid-field",
            V4Feature::HardCoreSterics => self.sterics.mode == "hard-core",
            V4Feature::BidirectionalMorphogens => {
                self.morphogens.enabled && self.morphogens.sculpt_mode == "bidirectional"
            }
            V4Feature::ExtracellularDigestion => self.trophics.lytic_release_fraction > 0.0,
            V4Feature::ProteaseEnzyme => self.trophics.protease_enabled,
            V4Feature::EpigeneticDifferentiation => self.epigenetics.metabolic_differentiation,
            V4Feature::SelectiveTightJunctions => self.sterics.tight_junction_kappa > 0.0,
            V4Feature::ViscousFluid => self.fluid.enabled,
            V4Feature::EnvironmentGeometry => {
                self.environment.enabled
                    && (self.environment.layout != "open"
                        || self.environment.gravity_x != 0.0
                        || self.environment.gravity_y != 0.0)
            }
            V4Feature::CellularVisuals => true,
        }
    }

    /// Stable 64-bit bitmask of enabled scientific features (excludes presentation).
    #[must_use]
    pub fn feature_bitmask(&self) -> u64 {
        let mut mask = 0_u64;
        for f in V4Feature::ALL {
            if f.scope() == Scope::Model && self.is_enabled(f) {
                mask |= f.bit();
            }
        }
        mask
    }

    /// Sorted list of enabled scientific feature slugs for `ModelDescriptor`.
    #[must_use]
    pub fn enabled_scientific_slugs_sorted(&self) -> Vec<&'static str> {
        let mut slugs: Vec<&'static str> = V4Feature::ALL
            .into_iter()
            .filter(|f| f.scope() == Scope::Model && self.is_enabled(*f))
            .map(V4Feature::slug)
            .collect();
        slugs.sort_unstable();
        slugs
    }

    /// Per-channel `(diffusion, decay_per_second)` pairs for all 8 morphogen channels (4 octaves).
    #[must_use]
    pub fn morphogen_channel_params(&self) -> [(f64, f64); V4_MORPHOGEN_CHANNELS as usize] {
        let m = &self.morphogens;
        [
            (m.octave0_diffusion, m.octave0_decay_per_second),
            (m.octave0_diffusion, m.octave0_decay_per_second),
            (m.octave1_diffusion, m.octave1_decay_per_second),
            (m.octave1_diffusion, m.octave1_decay_per_second),
            (m.octave2_diffusion, m.octave2_decay_per_second),
            (m.octave2_diffusion, m.octave2_decay_per_second),
            (m.octave3_diffusion, m.octave3_decay_per_second),
            (m.octave3_diffusion, m.octave3_decay_per_second),
        ]
    }
}

/// `[v4.retina]`: 128-input SO(2)-equivariant geometric spatial retina.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V4RetinaConfig {
    /// Retina mode: `"geometric"` (Option A: full 8-probe multi-ring + `z_front` + Laplacians)
    /// or `"pinhole"` (Option B ablation: zeroes ring probes, `z_front`, and Laplacians).
    pub mode: String,
    /// Inner probe ring radius `r_1` in world units (immediate neighbors & curvature).
    pub inner_radius: f64,
    /// Outer probe ring radius `r_2` in world units (distant shells, predators, and prey).
    pub outer_radius: f64,
    /// Energy saturation scale for Weber-Fechner `log1p` retina energy lanes.
    pub energy_scale: f64,
    /// Density saturation scale for retina organism-density lanes.
    pub density_scale: f64,
    /// Pressure saturation scale for pressure lanes.
    pub pressure_scale: f64,
    /// Protease concentration saturation scale for protease sensing lanes.
    pub protease_scale: f64,
}

impl Default for V4RetinaConfig {
    fn default() -> Self {
        Self {
            mode: "geometric".to_owned(),
            inner_radius: 1.8,
            outer_radius: 5.5,
            energy_scale: 1.0,
            density_scale: 2.5,
            pressure_scale: 4.0,
            protease_scale: 1.0,
        }
    }
}

/// `[v4.mechanics]`: Low-Reynolds-number overdamped cellular mechanics & active anchoring.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V4MechanicsConfig {
    /// Motion regime: `"overdamped"` (Option A: high Stokesian drag + anchoring)
    /// or `"inertial"` (Option B: low-drag V3.1-style momentum).
    pub mode: String,
    /// Baseline viscous drag rate `gamma_base` (1 / s) in overdamped mode.
    pub overdamped_drag_per_second: f64,
    /// Controller focal-adhesion anchoring multiplier (`gamma_eff = gamma * (1 + anchor_gain * anchor^2)`).
    /// Set `0.0` to disable active anchoring (pure constant drag).
    pub anchor_drag_gain: f64,
    /// Lateral strafe thrust multiplier relative to forward thrust (`0.0` = forward only).
    pub lateral_thrust_ratio: f64,
}

impl Default for V4MechanicsConfig {
    fn default() -> Self {
        Self {
            mode: "overdamped".to_owned(),
            overdamped_drag_per_second: 18.0,
            anchor_drag_gain: 14.0,
            lateral_thrust_ratio: 0.65,
        }
    }
}

/// `[v4.sterics]`: Cell-resolved steric exclusion & selective tight-junction permeability.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V4StericsConfig {
    /// Steric mode:
    /// - `"subgrid-field"` (Option A, strictly `INV-08` pure-field): `2x` finer continuum density/pressure grid.
    /// - `"hard-core"` (Option B): purely repulsive short-range excluded volume (`d < 2 * cell_radius`, zero adhesion).
    /// - `"coarse-field"` (Option C): `1x` grid continuum pressure (V3.1 baseline).
    /// - `"off"`: zero steric repulsion.
    pub mode: String,
    /// Equation of state for continuum pressure (`"linear"`, `"quadratic"`, `"cubic"`).
    pub eos_mode: String,
    /// Stiffness coefficient `kappa_P` for continuum pressure.
    pub stiffness_kappa: f64,
    /// Rest density threshold `rho_0` above which continuum steric pressure activates.
    pub rest_density: f64,
    /// Upper clamp on pressure magnitude.
    pub max_pressure: f64,
    /// Steric pressure acceleration gain `-force_gain * grad P`.
    pub force_gain: f64,
    /// Physical hard-core radius in world units (used by `"hard-core"` and `"subgrid-field"` kernel).
    pub body_radius: f64,
    /// Hard-core excluded-volume stiffness acceleration gain (when `mode = "hard-core"`).
    pub hard_core_stiffness: f64,
    /// Symmetric flux-form tight-junction permeability resistance `kappa_tj >= 0`.
    pub tight_junction_kappa: f64,
    /// Whether tight-junction density is weighted by each organism's neural expression (`true`)
    /// or unweighted total density (`false`).
    pub selective_tight_junctions: bool,
}

impl Default for V4StericsConfig {
    fn default() -> Self {
        Self {
            mode: "subgrid-field".to_owned(),
            eos_mode: "linear".to_owned(),
            stiffness_kappa: 8.0,
            rest_density: 0.0,
            max_pressure: 24.0,
            force_gain: 4.5,
            body_radius: 0.45,
            hard_core_stiffness: 24.0,
            tight_junction_kappa: 2.5,
            selective_tight_junctions: true,
        }
    }
}

/// `[v4.morphogens]`: 8-channel 4-octave bidirectional signaling & enzymatic clearing.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V4MorphogenConfig {
    /// Master toggle for morphogen transport, secretion, and clearing.
    pub enabled: bool,
    /// Sculpting mode: `"bidirectional"` (Option A: paid secretion + paid enzymatic clearing)
    /// or `"secrete-only"` (Option B: V3.1 positive secretion only).
    pub sculpt_mode: String,
    /// Octave 0 (channels 0..2) diffusion (`L ~ 1.2` cells).
    pub octave0_diffusion: f64,
    /// Octave 0 exponential decay rate (1 / s).
    pub octave0_decay_per_second: f64,
    /// Octave 1 (channels 2..4) diffusion (`L ~ 3.8` cells).
    pub octave1_diffusion: f64,
    /// Octave 1 exponential decay rate (1 / s).
    pub octave1_decay_per_second: f64,
    /// Octave 2 (channels 4..6) diffusion (`L ~ 12` cells).
    pub octave2_diffusion: f64,
    /// Octave 2 exponential decay rate (1 / s).
    pub octave2_decay_per_second: f64,
    /// Octave 3 (channels 6..8) diffusion (`L ~ 33` cells).
    pub octave3_diffusion: f64,
    /// Octave 3 exponential decay rate (1 / s).
    pub octave3_decay_per_second: f64,
    /// Energy dissipated (`Flow::Signaling`) per unit morphogen mass secreted.
    pub secretion_cost_per_unit: f64,
    /// Maximum morphogen mass secreted per channel per simulation second.
    pub max_secretion_rate_per_second: f64,
    /// Maximum enzymatic clearing rate `k_clear` (1 / s) when `u_k < 0`.
    pub max_clear_rate_per_second: f64,
    /// Energy dissipated (`Flow::Signaling`) per unit clearing effort `|u_k| * k_clear * dt`.
    pub clear_cost_per_unit: f64,
    /// Weber-Fechner sensing saturation scale `s_0`.
    pub sensing_scale: f64,
    /// Gradient scale `L_grad` for `tanh(L_grad * g)`.
    pub gradient_length_scale: f64,
}

impl Default for V4MorphogenConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            sculpt_mode: "bidirectional".to_owned(),
            octave0_diffusion: 1.8,
            octave0_decay_per_second: 1.2,
            octave1_diffusion: 8.0,
            octave1_decay_per_second: 0.55,
            octave2_diffusion: 32.0,
            octave2_decay_per_second: 0.22,
            octave3_diffusion: 100.0,
            octave3_decay_per_second: 0.09,
            secretion_cost_per_unit: 0.008,
            max_secretion_rate_per_second: 2.5,
            max_clear_rate_per_second: 4.0,
            clear_cost_per_unit: 0.006,
            sensing_scale: 1.0,
            gradient_length_scale: 4.0,
        }
    }
}

/// `[v4.ambient]`: Continuous ambient energy substrate & optical canopy shading.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V4AmbientConfig {
    /// Enable continuous ambient energy inflow across fluid (`B == 0`) cells.
    pub enabled: bool,
    /// Mean ambient energy inflow per unit world area per simulation second.
    pub power_per_area: f64,
    /// Linear vertical photic gradient in `[-0.95, 0.95]`.
    pub spatial_gradient_y: f64,
    /// Slow spatiotemporal modulation wave amplitude in `[0, 0.95]`.
    pub wave_amplitude: f64,
    /// Modulation wave period in simulation seconds.
    pub wave_period_seconds: f64,
    /// Chemical signature mode: `"neutral"`, `"bands"`, `"biome-mosaic"`, or `"uniform-axis"`.
    pub chemical_mode: String,
    /// Moment purity in `[0, 1]`.
    pub chemical_purity: f64,
    /// Beer-Lambert optical canopy self-shading coefficient `alpha_shade >= 0`.
    pub canopy_shading: f64,
    /// Optional count of drifting patchy Gaussian solar blooms (`0` = uniform sheet; `1..=16`).
    pub bloom_count: u32,
    /// Gaussian spatial radius `sigma` (world units) of each drifting solar bloom.
    pub bloom_radius: f64,
    /// Steady toroidal drift speed of each solar bloom (world units / simulation second).
    pub bloom_speed: f64,
    /// Uniform oligotrophic background fraction in `[0, 1]` outside solar blooms
    /// (total mean solar power remains strictly equal to `power_per_area`, `INV-03`).
    pub bloom_background_fraction: f64,
}

impl Default for V4AmbientConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            power_per_area: 1.35,
            spatial_gradient_y: 0.0,
            wave_amplitude: 0.20,
            wave_period_seconds: 140.0,
            chemical_mode: "biome-mosaic".to_owned(),
            chemical_purity: 0.50,
            canopy_shading: 0.12,
            bloom_count: 0,
            bloom_radius: 28.0,
            bloom_speed: 0.45,
            bloom_background_fraction: 0.08,
        }
    }
}

/// `[v4.environment]`: Static impermeable Neumann barriers & conservative gravity.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V4EnvironmentConfig {
    /// Enable barrier masking and gravity.
    pub enabled: bool,
    /// Barrier layout: `"open"`, `"border"`, `"grid"`, or `"maze"`.
    pub layout: String,
    /// Number of chambers along x/y when `layout == "grid"` or `"maze"`.
    pub chamber_count_x: u32,
    /// Number of chambers along y.
    pub chamber_count_y: u32,
    /// Wall thickness in grid cells.
    pub wall_thickness_cells: u32,
    /// Doorway slit width in grid cells.
    pub slit_width_cells: u32,
    /// Braid loop fraction in `[0, 1]` when `layout == "maze"`.
    pub maze_braid_fraction: f64,
    /// Specular elastic restitution off solid walls in `[0, 1]`.
    pub wall_restitution: f64,
    /// Uniform horizontal gravity acceleration.
    pub gravity_x: f64,
    /// Uniform vertical gravity acceleration.
    pub gravity_y: f64,
}

impl Default for V4EnvironmentConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            layout: "open".to_owned(),
            chamber_count_x: 4,
            chamber_count_y: 4,
            wall_thickness_cells: 2,
            slit_width_cells: 6,
            maze_braid_fraction: 0.25,
            wall_restitution: 0.35,
            gravity_x: 0.0,
            gravity_y: 0.0,
        }
    }
}

/// `[v4.fluid]`: 2D viscous fluid momentum field & upwind scalar advection.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V4FluidConfig {
    /// Enable 2D fluid momentum transport.
    pub enabled: bool,
    /// Kinematic shear viscosity `nu`.
    pub viscosity: f64,
    /// Linear substrate friction rate (1 / s).
    pub friction_per_second: f64,
    /// Newton's 3rd-law reaction coupling from organism thrusts into fluid velocity.
    pub reaction_coupling: f64,
    /// Maximum fluid velocity magnitude clamp.
    pub max_speed: f64,
    /// Red-Black Gauss-Seidel divergence-cleaning sweeps (`0` = damped compressible film, `> 0` = incompressible).
    pub projection_sweeps: u32,
    /// Advect conserved `(e, m_0..m_7)` by fluid velocity.
    pub advect_conserved: bool,
    /// Advect morphogens `(s_0..s_7)` and protease `L` by fluid velocity.
    pub advect_morphogens: bool,
    /// Fluid vorticity torque coupling onto organism heading.
    pub vorticity_turn_coupling: f64,
}

impl Default for V4FluidConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            viscosity: 0.85,
            friction_per_second: 0.12,
            reaction_coupling: 0.45,
            max_speed: 5.0,
            projection_sweeps: 0,
            advect_conserved: true,
            advect_morphogens: true,
            vorticity_turn_coupling: 0.55,
        }
    }
}

/// `[v4.trophics]`: Conserved extracellular lytic digestion, protease enzyme & armor tradeoff.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V4TrophicsConfig {
    /// Enable active lytic secretion.
    pub lysis_enabled: bool,
    /// Active lysis mode:
    /// - `"neural-directed"` (Option A): neural controller chooses 8D lytic chemical vector `d_lyse` projected ahead of nose.
    /// - `"symplectic"` (Option B): fixed 90°-orthogonal `J * a_eff` at body position.
    /// - `"forward-kin"` (Option C): `+a_eff` projected ahead of nose.
    pub lysis_mode: String,
    /// Maximum fractional internal energy rate for active conserved chemical lysis (1 / s).
    pub lysis_rate_per_second: f64,
    /// Conserved transfer efficiency for active lysis emission (`[0, 1]`).
    pub lysis_efficiency: f64,
    /// **Extracellular Digestion (`Transfer::LyticRelease`):** Fraction in `[0, 1]` of
    /// chemical-toxicity and protease damage that ruptures into edible extracellular
    /// conserved field energy `e` (remainder `(1 - f)` dissipates as `Flow::Toxicity`).
    /// Setting `0.0` reproduces V3.1's 100%-dissipated toxicity (Option B ablation).
    pub lytic_release_fraction: f64,
    /// Purity of released lysed cytoplasmic chemistry (`0.0` = universally edible neutral
    /// nutrient; `> 0` = retains victim's expressed affinity direction).
    pub lytic_release_purity: f64,
    /// Enable the short-range extracellular protease/lysin enzyme plane (`Plane 17`).
    pub protease_enabled: bool,
    /// Protease diffusion coefficient (short-range: `~1.0–2.5`).
    pub protease_diffusion: f64,
    /// Protease exponential decay rate (1 / s, fast clearance: `~2.0–4.0`).
    pub protease_decay_per_second: f64,
    /// Maximum protease mass secreted per second when lysis gate activates.
    pub protease_max_rate_per_second: f64,
    /// Metabolic energy cost (`Flow::Signaling`) per unit protease mass secreted.
    pub protease_secretion_cost: f64,
    /// Damage rate (energy / s per unit protease concentration) inflicted on unarmored cells.
    pub protease_damage_rate: f64,
    /// Additional basal maintenance multiplier at full immunity (`immunity = 1.0`):
    /// `maint_eff = basal * (1 + immunity_maintenance_cost * immunity^2)` (real armor tradeoff!).
    pub immunity_maintenance_cost: f64,
    /// Symplectic metabolic waste recycling fraction in `[0, 1]`.
    pub symplectic_waste_fraction: f64,
    /// Strict quadratic trophic specialization (`eff_max * max(0, cos_a)^2` vs neutral `0.35 * eff_max`).
    pub strict_trophics: bool,
    /// Senescence age scale in simulation seconds (`0` = disabled).
    pub senescence_scale_seconds: f64,
    /// Maximum senescence maintenance multiplier (`>= 1`).
    pub senescence_max_multiplier: f64,
}

impl Default for V4TrophicsConfig {
    fn default() -> Self {
        Self {
            lysis_enabled: true,
            lysis_mode: "neural-directed".to_owned(),
            lysis_rate_per_second: 1.20,
            lysis_efficiency: 0.90,
            lytic_release_fraction: 0.80,
            lytic_release_purity: 0.25,
            protease_enabled: true,
            protease_diffusion: 1.6,
            protease_decay_per_second: 2.5,
            protease_max_rate_per_second: 2.0,
            protease_secretion_cost: 0.035,
            protease_damage_rate: 3.5,
            immunity_maintenance_cost: 0.75,
            symplectic_waste_fraction: 0.85,
            strict_trophics: true,
            senescence_scale_seconds: 120.0,
            senescence_max_multiplier: 6.0,
        }
    }
}

/// `[v4.epigenetics]`: Clonal Gene Regulatory Network differentiation & asymmetric budding.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V4EpigeneticsConfig {
    /// Enable recurrent epigenetic state `h[0..8]`.
    pub recurrent_enabled: bool,
    /// **Option A (`true`) vs Option B (`false`):** Let recurrent state `h` modulate
    /// expressed 8D chemical affinity `a_eff = normalize(a_base + alpha_epi * E_reg * h)`
    /// so a single clonal genome can differentiate into metabolically distinct cell types!
    pub metabolic_differentiation: bool,
    /// Epigenetic modulation strength `alpha_epi >= 0` (`0.0` = static genetic affinity).
    pub modulation_strength: f64,
    /// Honest metabolic remodeling cost (`Flow::Remodeling`) per squared shift `||a_eff' - a_eff||^2` per tick.
    pub remodeling_cost: f64,
    /// Bias added to the GRU-like epigenetic gate (`larger = slower, stickier cell fates`).
    pub gate_bias: f64,
    /// Enable neural-chosen oriented budding angles (`true`) vs isotropic random angles (`false`).
    pub oriented_budding: bool,
    /// Amplitude of asymmetric epigenetic kick imparted to daughters at division.
    pub asymmetric_division_kick: f64,
    /// Spatial budding offset radius in world units.
    pub budding_offset_radius: f64,
}

impl Default for V4EpigeneticsConfig {
    fn default() -> Self {
        Self {
            recurrent_enabled: true,
            metabolic_differentiation: true,
            modulation_strength: 0.85,
            remodeling_cost: 0.08,
            gate_bias: 2.2,
            oriented_budding: true,
            asymmetric_division_kick: 0.45,
            budding_offset_radius: 0.85,
        }
    }
}

/// `[v4.control]`: Motor gains, turn rate, and uptake valve floor.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V4ControlConfig {
    /// Forward/lateral motor thrust acceleration gain.
    pub thrust_gain: f64,
    /// Optional gated nutrient chemotaxis reflex gain (`0.0` = pure retina-driven steering).
    pub nutrient_chemotaxis_gain: f64,
    /// Optional gated morphogen chemotaxis reflex gain (`0.0` = pure retina-driven steering).
    pub morphogen_chemotaxis_gain: f64,
    /// Maximum heading angular turn rate (rad / s).
    pub turn_rate_limit: f64,
    /// Minimum uptake fraction (`0.0` lets a cell shut its intake valve completely in toxins!).
    pub uptake_valve_floor: f64,
}

impl Default for V4ControlConfig {
    fn default() -> Self {
        Self {
            thrust_gain: 10.0,
            nutrient_chemotaxis_gain: 1.5,
            morphogen_chemotaxis_gain: 4.0,
            turn_rate_limit: 5.0,
            uptake_valve_floor: 0.05,
        }
    }
}

/// `[v4.mutation]`: Correlated 2-layer structural, retina, channel & `E_reg` mutations + clonal fidelity.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V4MutationConfig {
    /// Per-birth probability of mutating neural weights & epigenetic regulation (`< 1.0` = clonal somatic fidelity).
    pub genome_mutation_probability: f64,
    /// Per-birth probability of mutating baseline 8D chemical affinity (`< 1.0` = coherent species identity).
    pub chemistry_mutation_probability: f64,
    /// Probability of mutating a whole hidden neuron (L1 or L2) on a mutating birth.
    pub correlated_neuron_probability: f64,
    /// Probability of mutating a retina probe group or morphogen channel column on a mutating birth.
    pub correlated_channel_probability: f64,
    /// Probability of mutating an epigenetic regulatory matrix `E_reg` row on a mutating birth.
    pub ereg_mutation_probability: f64,
    /// Standard deviation of correlated structural perturbations.
    pub correlated_std: f64,
    /// Standard deviation of baseline 8D chemical affinity perturbations.
    pub chemistry_mutation_std: f64,
    /// Standard deviation of 8D epigenetic division kick perturbations.
    pub epigenetic_bias_mutation_std: f64,
}

impl Default for V4MutationConfig {
    fn default() -> Self {
        Self {
            genome_mutation_probability: 0.08,
            chemistry_mutation_probability: 0.015,
            correlated_neuron_probability: 0.35,
            correlated_channel_probability: 0.35,
            ereg_mutation_probability: 0.30,
            correlated_std: 0.22,
            chemistry_mutation_std: 0.14,
            epigenetic_bias_mutation_std: 0.18,
        }
    }
}

/// `[v4.visual]`: Pure presentation (`INV-09`, excluded from model identity).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V4VisualConfig {
    /// Render style: `"cellular"`, `"spheres"`, `"points"`, `"raw-energy"`, `"morphogen"`, `"pressure"`, `"vorticity"`, `"protease"`.
    pub style: String,
    /// Color mapping (`INV-09` only): `"expressed"` (expressed epigenetic chemistry `a_eff`), `"genome"` (baseline `a_base`), or `"lineage"`.
    pub color_mode: String,
    /// Visual cell radius in world units.
    pub cell_radius_world_units: f64,
    /// Smooth Voronoi bisector sharpness.
    pub voronoi_sharpness: f64,
    /// Draw static impermeable barrier walls cleanly.
    pub show_barriers: bool,
    /// Subtle morphogen aura intensity behind cells (`[0, 1]`).
    pub morphogen_overlay_gain: f64,
}

impl Default for V4VisualConfig {
    fn default() -> Self {
        Self {
            style: "cellular".to_owned(),
            color_mode: "expressed".to_owned(),
            cell_radius_world_units: 0.45,
            voronoi_sharpness: 7.0,
            show_barriers: true,
            morphogen_overlay_gain: 0.06,
        }
    }
}

/// Materialize `[v4]` defaults on `field-ecology-v4*` models and reject `[v4]` on others.
pub(crate) fn prepare_v4(config: &mut RunConfig, issues: &mut Vec<ConfigIssue>) {
    if !is_v4_model(&config.model) {
        if config.v4.is_some() {
            issues.push(ConfigIssue {
                path: "v4".to_owned(),
                problem: format!(
                    "[v4] belongs only to field-ecology-v4* models, not `{}`",
                    config.model
                ),
            });
        }
        return;
    }
    if config.v4.is_none() {
        config.v4 = Some(V4Config::default());
    }
}

/// Validate free-text enum keys inside `[v4.*]`.
pub(crate) fn validate_v4_text(path: &str, text: &str) -> Option<String> {
    match path {
        "v4.retina.mode" => match text {
            "geometric" | "pinhole" => None,
            other => Some(format!("expected `geometric` or `pinhole`, got `{other}`")),
        },
        "v4.mechanics.mode" => match text {
            "overdamped" | "inertial" => None,
            other => Some(format!("expected `overdamped` or `inertial`, got `{other}`")),
        },
        "v4.sterics.mode" => match text {
            "subgrid-field" | "hard-core" | "coarse-field" | "off" => None,
            other => Some(format!(
                "expected `subgrid-field`, `hard-core`, `coarse-field`, or `off`, got `{other}`"
            )),
        },
        "v4.sterics.eos_mode" => match text {
            "linear" | "quadratic" | "cubic" => None,
            other => Some(format!(
                "expected `linear`, `quadratic`, or `cubic`, got `{other}`"
            )),
        },
        "v4.morphogens.sculpt_mode" => match text {
            "bidirectional" | "secrete-only" => None,
            other => Some(format!(
                "expected `bidirectional` or `secrete-only`, got `{other}`"
            )),
        },
        "v4.ambient.chemical_mode" => match text {
            "neutral" | "bands" | "biome-mosaic" | "uniform-axis" => None,
            other => Some(format!(
                "expected `neutral`, `bands`, `biome-mosaic`, or `uniform-axis`, got `{other}`"
            )),
        },
        "v4.environment.layout" => match text {
            "open" | "border" | "grid" | "maze" => None,
            other => Some(format!(
                "expected `open`, `border`, `grid`, or `maze`, got `{other}`"
            )),
        },
        "v4.trophics.lysis_mode" => match text {
            "neural-directed" | "symplectic" | "forward-kin" => None,
            other => Some(format!(
                "expected `neural-directed`, `symplectic`, or `forward-kin`, got `{other}`"
            )),
        },
        "v4.visual.style" => match text {
            "cellular" | "spheres" | "points" | "raw-energy" | "morphogen" | "pressure"
            | "vorticity" | "protease" => None,
            other => Some(format!(
                "expected `cellular`, `spheres`, `points`, `raw-energy`, `morphogen`, `pressure`, `vorticity`, or `protease`, got `{other}`"
            )),
        },
        "v4.visual.color_mode" => match text {
            "expressed" | "genome" | "lineage" => None,
            other => Some(format!(
                "expected `expressed`, `genome`, or `lineage`, got `{other}`"
            )),
        },
        _ => Some(format!("unrecognized v4 text key `{path}`")),
    }
}

/// Cross-key semantic validation for `field-ecology-v4*` configurations.
pub(crate) fn validate_v4(config: &RunConfig, issues: &mut Vec<ConfigIssue>) {
    if !is_v4_model(&config.model) {
        return;
    }
    if config.v2.is_some() {
        issues.push(ConfigIssue {
            path: "v2".to_owned(),
            problem: format!(
                "[v2] cannot be combined with `{}`; use [v4] exclusively",
                config.model
            ),
        });
    }
    if config.v3.is_some() {
        issues.push(ConfigIssue {
            path: "v3".to_owned(),
            problem: format!(
                "[v3] cannot be combined with `{}`; use [v4] exclusively",
                config.model
            ),
        });
    }
    if config.contact.is_some() {
        issues.push(ConfigIssue {
            path: "contact".to_owned(),
            problem: format!(
                "{} configures sterics through [v4.sterics], not legacy [contact]",
                config.model
            ),
        });
    }
    let Some(v4) = config.v4.as_ref() else {
        issues.push(ConfigIssue {
            path: "v4".to_owned(),
            problem: "missing [v4] table after materialization".to_owned(),
        });
        return;
    };

    if v4.retina.outer_radius <= v4.retina.inner_radius {
        issues.push(ConfigIssue {
            path: "v4.retina.outer_radius".to_owned(),
            problem: format!(
                "must exceed inner_radius ({}), got {}",
                v4.retina.inner_radius, v4.retina.outer_radius
            ),
        });
    }
    if !(-0.95..=0.95).contains(&v4.ambient.spatial_gradient_y) {
        issues.push(ConfigIssue {
            path: "v4.ambient.spatial_gradient_y".to_owned(),
            problem: format!(
                "must be in [-0.95, 0.95], got {}",
                v4.ambient.spatial_gradient_y
            ),
        });
    }
    if !(0.0..=0.95).contains(&v4.ambient.wave_amplitude) {
        issues.push(ConfigIssue {
            path: "v4.ambient.wave_amplitude".to_owned(),
            problem: format!("must be in [0, 0.95], got {}", v4.ambient.wave_amplitude),
        });
    }
    if v4.ambient.spatial_gradient_y.abs() + v4.ambient.wave_amplitude > 0.98 {
        issues.push(ConfigIssue {
            path: "v4.ambient.wave_amplitude".to_owned(),
            problem: format!(
                "|spatial_gradient_y| + wave_amplitude must be <= 0.98 so ambient inflow stays nonnegative everywhere, got {:.4}",
                v4.ambient.spatial_gradient_y.abs() + v4.ambient.wave_amplitude
            ),
        });
    }
    if v4.ambient.bloom_count > 16 {
        issues.push(ConfigIssue {
            path: "v4.ambient.bloom_count".to_owned(),
            problem: format!("must be in 0..=16, got {}", v4.ambient.bloom_count),
        });
    }
    if v4.environment.chamber_count_x == 0 || v4.environment.chamber_count_x > 16 {
        issues.push(ConfigIssue {
            path: "v4.environment.chamber_count_x".to_owned(),
            problem: format!(
                "must be in 1..=16, got {}",
                v4.environment.chamber_count_x
            ),
        });
    }
    if v4.environment.chamber_count_y == 0 || v4.environment.chamber_count_y > 16 {
        issues.push(ConfigIssue {
            path: "v4.environment.chamber_count_y".to_owned(),
            problem: format!(
                "must be in 1..=16, got {}",
                v4.environment.chamber_count_y
            ),
        });
    }
    if v4.trophics.senescence_max_multiplier < 1.0 {
        issues.push(ConfigIssue {
            path: "v4.trophics.senescence_max_multiplier".to_owned(),
            problem: format!(
                "must be >= 1.0, got {}",
                v4.trophics.senescence_max_multiplier
            ),
        });
    }
    validate_v4_controller(&config.controller, issues);
}

fn validate_v4_controller(controller: &ControllerConfig, issues: &mut Vec<ConfigIssue>) {
    if controller.family != "independent-two-layer-recurrent-mlp-v4" {
        issues.push(ConfigIssue {
            path: "controller.family".to_owned(),
            problem: format!(
                "field-ecology-v4 requires controller.family = \"independent-two-layer-recurrent-mlp-v4\", got `{}`",
                controller.family
            ),
        });
    }
    if controller.hidden_widths.len() != 2 {
        issues.push(ConfigIssue {
            path: "controller.hidden_widths".to_owned(),
            problem: format!(
                "field-ecology-v4 requires two hidden layers [H1, H2] (multiples of 4 in 8..=64), got {:?}",
                controller.hidden_widths
            ),
        });
        return;
    }
    for (idx, &h) in controller.hidden_widths.iter().enumerate() {
        if !(8..=64).contains(&h) || !h.is_multiple_of(4) {
            issues.push(ConfigIssue {
                path: "controller.hidden_widths".to_owned(),
                problem: format!(
                    "hidden layer {idx} must be a multiple of 4 in 8..=64 for aligned GPU GEMV, got {h}"
                ),
            });
        }
    }
    if controller.recurrent_state_width != Some(V4_RECURRENT_WIDTH) {
        issues.push(ConfigIssue {
            path: "controller.recurrent_state_width".to_owned(),
            problem: format!(
                "field-ecology-v4 requires controller.recurrent_state_width = {V4_RECURRENT_WIDTH}, got {:?}",
                controller.recurrent_state_width
            ),
        });
    }
}
