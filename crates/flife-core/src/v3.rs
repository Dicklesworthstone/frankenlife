//! Modular `field-ecology-v3` feature registry, configuration, materialization,
//! and 4-aligned pure-scientific ABI contracts (`V3-01`).
//!
//! `field-ecology-v3` closes the emergent-complexity gap strictly through
//! first-principles physics and closed-loop neural agency while preserving all
//! core invariants (`INV-01`..`INV-15`):
//! - **Conserved 8-channel nutrient carrier `(e, m_0..m_7)`** (`||m||_2 <= e`,
//!   exact `INV-01`/`02`/`03`) paired with an **8-channel 4-octave dissipative
//!   morphogen tensor `(s_0..s_7)`** funded by organism energy via
//!   `Flow::Signaling` dissipation (zero harvestable energy, escaping `TK-01`).
//! - **Continuous ambient sunlight substrate** + **static impermeable barriers**
//!   (`open`, `border`, `grid`, `maze` with zero-flux Neumann boundary
//!   conditions and specular reflection) + **conservative gravity/drift**.
//! - **`O(N)` CIC continuum steric pressure** (`-kappa_P grad max(0, rho - rho_0)^2`)
//!   and **damped 2D viscous fluid momentum field `u(x, t)`** with Newton's
//!   3rd-law organism recoil, Jacobi divergence projection, and flux-conservative
//!   upwind advection (`INV-08` pure-field throughout).
//! - **64-input SO(2) rotation-equivariant body-frame multi-scale sensors**
//!   (`56` observation lanes + `8` recurrent epigenetic units) and **36-action +
//!   16-recurrent outputs** (`52` linear outputs) with **per-channel nonlinear
//!   morphogen chemotaxis** (`w_s[k](MLP) grad s_k`), oriented budding, and
//!   asymmetric stem-cell division.
//! - **Compact 4-aligned skip-connected recurrent neural controllers**
//!   (`independent-skip-recurrent-mlp-v1`, direct `64 -> 12` motor skip path) +
//!   **correlated neuron/channel/reflex mutations**.
//!
//! Every `field-ecology-v1*` and `field-ecology-v2*` configuration leaves
//! `RunConfig::v3` as `None` and never emits a `[v3]` table, so v1 and v2
//! canonical TOML, configuration hashes, model descriptors, and checkpoints
//! remain 100% byte-identical.

use serde::Deserialize;

use crate::config::{ControllerConfig, RunConfig};
use crate::error::ConfigIssue;
use crate::model::{
    V3_ACTION_WIDTH, V3_FIELD_PLANES, V3_MOMENT_CHANNELS, V3_MORPHOGEN_CHANNELS,
    V3_OBSERVATION_WIDTH, V3_RAW_OUTPUT_WIDTH, V3_RECURRENT_WIDTH, V3_SENSOR_WIDTH,
    V3_SKIP_OUTPUT_WIDTH, is_v3_model,
};
use crate::schema::Scope;

/// Checkpoint schema version for `field-ecology-v3` chunks (`V3-01`, `V3-07`).
pub const WORLD_V3_CHUNK_VERSION: u32 = 4;

/// Every modular `field-ecology-v3` feature toggle (12 stable kebab-case slugs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum V3Feature {
    /// 8-channel 4-octave dissipative morphogen tensor (`V3-02`).
    Morphogens = 0,
    /// Continuous ambient sunlight energy inflow (`V3-03`).
    AmbientSubstrate = 1,
    /// Static impermeable barrier geometry (`open`/`border`/`grid`/`maze`) & gravity (`V3-03`).
    EnvironmentGeometry = 2,
    /// `O(N)` CIC continuum steric pressure (`V3-04`).
    ContinuumPressure = 3,
    /// Damped 2D viscous fluid momentum field & upwind advection (`V3-04`).
    ViscousFluid = 4,
    /// 64-input SO(2) body-frame multi-scale sensors (`V3-05`).
    BodyFrameSensors = 5,
    /// Per-channel nonlinear neural morphogen chemotaxis (`V3-05`).
    PerChannelChemotaxis = 6,
    /// Direct `64 -> 12` sensor-to-motor residual skip path (`V3-06`).
    SkipRecurrentController = 7,
    /// Correlated hidden-neuron, sensor-channel, and skip-reflex mutations (`V3-06`).
    CorrelatedMutations = 8,
    /// Oriented budding + asymmetric epigenetic stem-cell state kick (`V3-07`).
    AsymmetricDivision = 9,
    /// Conserved lytic predation/antagonism + symplectic waste + senescence (`V3-07`).
    LyticTrophics = 10,
    /// Pure read-only (`INV-09`) Voronoi cellular presentation & diagnostic views (`V3-08`).
    CellularVisuals = 11,
}

impl V3Feature {
    /// All 12 `field-ecology-v3` features in canonical bit order.
    pub const ALL: [Self; 12] = [
        Self::Morphogens,
        Self::AmbientSubstrate,
        Self::EnvironmentGeometry,
        Self::ContinuumPressure,
        Self::ViscousFluid,
        Self::BodyFrameSensors,
        Self::PerChannelChemotaxis,
        Self::SkipRecurrentController,
        Self::CorrelatedMutations,
        Self::AsymmetricDivision,
        Self::LyticTrophics,
        Self::CellularVisuals,
    ];

    /// Stable kebab-case slug used in TOML, descriptors, and CLI reports.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Morphogens => "morphogens",
            Self::AmbientSubstrate => "ambient-substrate",
            Self::EnvironmentGeometry => "environment-geometry",
            Self::ContinuumPressure => "continuum-pressure",
            Self::ViscousFluid => "viscous-fluid",
            Self::BodyFrameSensors => "body-frame-sensors",
            Self::PerChannelChemotaxis => "per-channel-chemotaxis",
            Self::SkipRecurrentController => "skip-recurrent-controller",
            Self::CorrelatedMutations => "correlated-mutations",
            Self::AsymmetricDivision => "asymmetric-division",
            Self::LyticTrophics => "lytic-trophics",
            Self::CellularVisuals => "cellular-visuals",
        }
    }

    /// Stable bit position in the checkpoint v4 feature bitmask.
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

/// Pure scientific `field-ecology-v3` ABI dimensions (identical across
/// Reference CPU, Apple Silicon Metal, and NVIDIA RTX 4090 CUDA).
///
/// Every vector width is a multiple of 4 so Metal `half4` and CUDA `half2`/`half4`
/// kernels load 100% coalesced without silent padding lanes (`AGENTS.md` Rule 15).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct V3Abi {
    /// Conserved chemical moment channels (`8`).
    pub conserved_moment_channels: u32,
    /// Dissipative multi-scale morphogen channels (`8`).
    pub morphogen_channels: u32,
    /// Total planar F32 planes in `V3FieldState` (`21`).
    pub field_planes: u32,
    /// Non-recurrent body-frame observation inputs (`56`).
    pub observation_width: u32,
    /// Per-organism recurrent epigenetic state width (`8`).
    pub recurrent_state_width: u32,
    /// Total controller input width (`56 + 8 = 64`).
    pub input_width: u32,
    /// Decoded action logits stored per organism (`36`).
    pub action_width: u32,
    /// Total linear controller output width (`36 + 16 = 52`).
    pub raw_output_width: u32,
    /// Direct sensor-to-motor residual skip output width (`12` when skip enabled, else `0`).
    pub skip_output_width: u32,
}

impl V3Abi {
    /// Canonical `field-ecology-v3` ABI for `skip_enabled`.
    #[must_use]
    pub const fn canonical(skip_enabled: bool) -> Self {
        Self {
            conserved_moment_channels: V3_MOMENT_CHANNELS,
            morphogen_channels: V3_MORPHOGEN_CHANNELS,
            field_planes: V3_FIELD_PLANES,
            observation_width: V3_OBSERVATION_WIDTH,
            recurrent_state_width: V3_RECURRENT_WIDTH,
            input_width: V3_SENSOR_WIDTH,
            action_width: V3_ACTION_WIDTH,
            raw_output_width: V3_RAW_OUTPUT_WIDTH,
            skip_output_width: if skip_enabled {
                V3_SKIP_OUTPUT_WIDTH
            } else {
                0
            },
        }
    }

    /// Whether every GPU-vectorized dimension is divisible by 4.
    #[must_use]
    pub const fn is_four_aligned(self) -> bool {
        self.conserved_moment_channels.is_multiple_of(4)
            && self.morphogen_channels.is_multiple_of(4)
            && self.observation_width.is_multiple_of(4)
            && self.recurrent_state_width.is_multiple_of(4)
            && self.input_width.is_multiple_of(4)
            && self.action_width.is_multiple_of(4)
            && self.raw_output_width.is_multiple_of(4)
            && self.skip_output_width.is_multiple_of(4)
    }

    /// Stable model-descriptor summary line.
    #[must_use]
    pub fn descriptor_tag(self) -> String {
        format!(
            "planes={} moments={} morphogens={} obs={} rec={} in={} act={} raw={} skip={}",
            self.field_planes,
            self.conserved_moment_channels,
            self.morphogen_channels,
            self.observation_width,
            self.recurrent_state_width,
            self.input_width,
            self.action_width,
            self.raw_output_width,
            self.skip_output_width,
        )
    }
}

/// Top-level `[v3]` configuration table for `field-ecology-v3*` models.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V3Config {
    /// 4-octave dissipative morphogen/signal field (`[v3.morphogens]`).
    #[serde(default)]
    pub morphogens: V3MorphogenConfig,
    /// Continuous ambient energy substrate (`[v3.ambient]`).
    #[serde(default)]
    pub ambient: V3AmbientConfig,
    /// Static impermeable barrier geometry & gravity (`[v3.environment]`).
    #[serde(default)]
    pub environment: V3EnvironmentConfig,
    /// `O(N)` CIC continuum steric pressure (`[v3.pressure]`).
    #[serde(default)]
    pub pressure: V3PressureConfig,
    /// Damped 2D viscous fluid momentum field (`[v3.fluid]`).
    #[serde(default)]
    pub fluid: V3FluidConfig,
    /// Closed-loop neural motor, chemotaxis, and division dynamics (`[v3.control]`).
    #[serde(default)]
    pub control: V3ControlConfig,
    /// Correlated module/channel/reflex mutations (`[v3.mutation]`).
    #[serde(default)]
    pub mutation: V3MutationConfig,
    /// Conserved lytic predation, symplectic waste, and senescence (`[v3.trophics]`).
    #[serde(default)]
    pub trophics: V3TrophicsConfig,
    /// Pure read-only (`INV-09`) Voronoi cellular & diagnostic presentation (`[v3.visual]`).
    #[serde(default)]
    pub visual: V3VisualConfig,
}

impl V3Config {
    /// Effective 4-aligned ABI derived solely from scientific settings.
    #[must_use]
    pub const fn abi(&self) -> V3Abi {
        V3Abi::canonical(self.control.skip_enabled)
    }

    /// Whether `feature` is active on this configuration.
    #[must_use]
    pub fn is_enabled(&self, feature: V3Feature) -> bool {
        match feature {
            V3Feature::Morphogens => self.morphogens.enabled,
            V3Feature::AmbientSubstrate => self.ambient.enabled,
            V3Feature::EnvironmentGeometry => self.environment.enabled,
            V3Feature::ContinuumPressure => self.pressure.enabled,
            V3Feature::ViscousFluid => self.fluid.enabled,
            V3Feature::BodyFrameSensors => true,
            V3Feature::PerChannelChemotaxis => {
                self.morphogens.enabled && self.control.morphogen_chemotaxis_gain > 0.0
            }
            V3Feature::SkipRecurrentController => self.control.skip_enabled,
            V3Feature::CorrelatedMutations => {
                self.mutation.correlated_neuron_probability > 0.0
                    || self.mutation.correlated_channel_probability > 0.0
                    || self.mutation.skip_reflex_probability > 0.0
            }
            V3Feature::AsymmetricDivision => self.control.asymmetric_division_kick > 0.0,
            V3Feature::LyticTrophics => {
                self.trophics.lysis_enabled || self.trophics.symplectic_waste_fraction > 0.0
            }
            V3Feature::CellularVisuals => self.visual.style == "cellular",
        }
    }

    /// Bitmask of all enabled `V3Feature` flags for checkpoint v4 metadata.
    #[must_use]
    pub fn feature_bitmask(&self) -> u64 {
        let mut mask = 0_u64;
        for feature in V3Feature::ALL {
            if self.is_enabled(feature) {
                mask |= feature.bit();
            }
        }
        mask
    }

    /// Sorted list of enabled scientific (`Scope::Model`) feature slugs.
    #[must_use]
    pub fn enabled_scientific_slugs_sorted(&self) -> Vec<&'static str> {
        let mut slugs: Vec<&'static str> = V3Feature::ALL
            .into_iter()
            .filter(|&feature| feature.scope() == Scope::Model && self.is_enabled(feature))
            .map(V3Feature::slug)
            .collect();
        slugs.sort_unstable();
        slugs
    }

    /// Per-channel `(diffusion, decay_per_second)` for morphogen channels `0..8`
    /// grouped into 4 spatial octaves (2 channels per octave).
    #[must_use]
    pub const fn morphogen_channel_params(&self) -> [(f64, f64); V3_MORPHOGEN_CHANNELS as usize] {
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

/// `[v3.morphogens]`: 8-channel 4-octave dissipative morphogen tensor (`V3-02`).
///
/// Default octaves (at cell size `h = 1` world unit) yield characteristic lengths
/// `L_k = sqrt(D_k / lambda_k)`:
/// - Octave 0 (`s_0, s_1`): `sqrt(2.5 / 1.0) = 1.58` cells (1-cell shell & contact spacing)
/// - Octave 1 (`s_2, s_3`): `sqrt(9.0 / 0.5) = 4.24` cells (dark moats & bilayer walls)
/// - Octave 2 (`s_4, s_5`): `sqrt(36.0 / 0.25) = 12.0` cells (concentric multi-shell cavities)
/// - Octave 3 (`s_6, s_7`): `sqrt(120.0 / 0.10) = 34.6` cells (macroscale trails & territory)
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V3MorphogenConfig {
    /// Master toggle for morphogen transport and secretion.
    pub enabled: bool,
    /// Octave 0 (channels 0..2) diffusion coefficient (world_length² / s).
    pub octave0_diffusion: f64,
    /// Octave 0 (channels 0..2) exponential decay rate (1 / s).
    pub octave0_decay_per_second: f64,
    /// Octave 1 (channels 2..4) diffusion coefficient (world_length² / s).
    pub octave1_diffusion: f64,
    /// Octave 1 (channels 2..4) exponential decay rate (1 / s).
    pub octave1_decay_per_second: f64,
    /// Octave 2 (channels 4..6) diffusion coefficient (world_length² / s).
    pub octave2_diffusion: f64,
    /// Octave 2 (channels 4..6) exponential decay rate (1 / s).
    pub octave2_decay_per_second: f64,
    /// Octave 3 (channels 6..8) diffusion coefficient (world_length² / s).
    pub octave3_diffusion: f64,
    /// Octave 3 (channels 6..8) exponential decay rate (1 / s).
    pub octave3_decay_per_second: f64,
    /// Ecological energy dissipated (`Flow::Signaling`) per unit morphogen mass secreted.
    pub secretion_cost_per_unit: f64,
    /// Maximum morphogen mass secreted per channel per simulation second.
    pub max_secretion_rate_per_second: f64,
    /// Fixed local saturation scale `s_scale` for neural morphogen sensing.
    pub sensing_scale: f64,
    /// Fixed gradient length scale `L_grad` for `tanh(L_grad * d_s)`.
    pub gradient_length_scale: f64,
    /// Morphogen sensing & chemotaxis scaling mode: `"michaelis"` (Option B legacy)
    /// or `"weber-fechner"` (Option A: scale-invariant `log1p` value + `L_k grad ln(s_k + s_0)`).
    pub sensing_mode: String,
}

impl Default for V3MorphogenConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            octave0_diffusion: 2.5,
            octave0_decay_per_second: 1.0,
            octave1_diffusion: 9.0,
            octave1_decay_per_second: 0.5,
            octave2_diffusion: 36.0,
            octave2_decay_per_second: 0.25,
            octave3_diffusion: 120.0,
            octave3_decay_per_second: 0.10,
            secretion_cost_per_unit: 0.04,
            max_secretion_rate_per_second: 2.5,
            sensing_scale: 1.0,
            gradient_length_scale: 4.0,
            sensing_mode: "michaelis".to_owned(),
        }
    }
}

/// `[v3.ambient]`: Continuous ambient energy substrate (`V3-03`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V3AmbientConfig {
    /// Enable continuous ambient energy inflow across non-barrier cells.
    pub enabled: bool,
    /// Mean ambient energy inflow per unit world area per simulation second.
    pub power_per_area: f64,
    /// Linear vertical photic gradient in `[-0.95, 0.95]` (`0` = uniform).
    pub spatial_gradient_y: f64,
    /// Slow traveling/harmonic spatiotemporal modulation amplitude in `[0, 0.95]`.
    pub wave_amplitude: f64,
    /// Period of the slow modulation wave in simulation seconds.
    pub wave_period_seconds: f64,
    /// Chemical signature mode of ambient sunlight: `"neutral"`, `"bands"`, `"biome-mosaic"`, or `"uniform-axis"`.
    pub chemical_mode: String,
    /// Moment purity in `[0, 1]` when `chemical_mode != "neutral"` (`0` = pure neutral energy).
    pub chemical_purity: f64,
    /// Beer-Lambert optical canopy self-shading coefficient `alpha_shade >= 0`
    /// (`P_eff(c) = P_raw(c) * exp(-alpha_shade * rho_c)`; `0` = unshaded legacy).
    pub canopy_shading: f64,
}

impl Default for V3AmbientConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            power_per_area: 0.08,
            spatial_gradient_y: 0.0,
            wave_amplitude: 0.15,
            wave_period_seconds: 120.0,
            chemical_mode: "biome-mosaic".to_owned(),
            chemical_purity: 0.35,
            canopy_shading: 0.0,
        }
    }
}

/// `[v3.environment]`: Static impermeable barrier geometry and conservative gravity (`V3-03`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V3EnvironmentConfig {
    /// Enable barrier mask enforcement and gravity/drift potential.
    pub enabled: bool,
    /// Geometry layout: `"open"`, `"border"`, `"grid"`, or `"maze"`.
    pub layout: String,
    /// Number of chamber/maze columns (`grid` / `maze` layouts).
    pub grid_cols: u32,
    /// Number of chamber/maze rows (`grid` / `maze` layouts).
    pub grid_rows: u32,
    /// Solid wall thickness in grid cells (`>= 1`).
    pub wall_thickness_cells: u32,
    /// Opening slit width in grid cells (`0` = fully sealed chambers; `>= 1` = doorway slits).
    pub slit_width_cells: u32,
    /// Fraction of dead-end walls opened in `"maze"` layout (`[0, 1]`).
    pub maze_braid_fraction: f64,
    /// Normal velocity restitution coefficient on specular wall reflection (`[0, 1]`).
    pub wall_restitution: f64,
    /// Conservative horizontal gravity/drift acceleration (world_length / s²).
    pub gravity_x: f64,
    /// Conservative vertical gravity/drift acceleration (world_length / s²).
    pub gravity_y: f64,
}

impl Default for V3EnvironmentConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            layout: "open".to_owned(),
            grid_cols: 4,
            grid_rows: 4,
            wall_thickness_cells: 2,
            slit_width_cells: 6,
            maze_braid_fraction: 0.25,
            wall_restitution: 0.5,
            gravity_x: 0.0,
            gravity_y: 0.0,
        }
    }
}

/// `[v3.pressure]`: `O(N)` CIC continuum steric pressure (`V3-04`, `INV-08` pure-field).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V3PressureConfig {
    /// Enable continuum steric pressure `-grad P(rho)`.
    pub enabled: bool,
    /// Equation-of-state mode: `"quadratic"` (Option A default), `"cubic"` (Option B stiffer crystal packing), or `"linear"` (Option C soft gas).
    pub eos_mode: String,
    /// Equation-of-state stiffness `kappa_P` in `P(rho) = min(P_max, kappa_P * max(0, rho - rho_0)^p)`.
    pub stiffness_kappa: f64,
    /// Rest organism density threshold `rho_0` (organisms per cell) above which steric pressure rises.
    pub rest_density: f64,
    /// Maximum capped pressure `P_max` for numerical stability.
    pub max_pressure: f64,
    /// Acceleration scaling factor converting `-grad P` to world acceleration.
    pub force_gain: f64,
    /// Fixed sensing saturation scale for `rho / (rho + rho_scale)`.
    pub density_sensing_scale: f64,
    /// Passive symmetric flux-form tight-junction permeability resistance `kappa_tj >= 0`
    /// (`phi_c = 0.04 + 0.96 / (1 + kappa_tj * rho_c)`; `0` = transparent diffusion).
    pub tight_junction_kappa: f64,
}

impl Default for V3PressureConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            eos_mode: "quadratic".to_owned(),
            stiffness_kappa: 0.35,
            rest_density: 0.75,
            max_pressure: 8.0,
            force_gain: 1.5,
            density_sensing_scale: 4.0,
            tight_junction_kappa: 0.0,
        }
    }
}

/// `[v3.fluid]`: Damped 2D viscous fluid momentum field (`V3-04`, `INV-08` pure-field).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V3FluidConfig {
    /// Enable 2D viscous fluid velocity field `u(x, t)` and upwind advection.
    pub enabled: bool,
    /// Kinematic viscosity `nu` (world_length² / s).
    pub viscosity: f64,
    /// Linear substrate friction `gamma_f` (1 / s).
    pub friction_per_second: f64,
    /// Newton's 3rd-law reaction coupling `alpha_react` transferring organism thrust recoil into `u`.
    pub reaction_coupling: f64,
    /// Maximum clamped fluid speed (world_length / s).
    pub max_speed: f64,
    /// Number of Jacobi divergence-cleaning sweeps per tick (`0..=16`; `>= 2` generates coherent vortices).
    pub projection_sweeps: u32,
    /// Advect conserved energy & 8 moment channels `(e, m_0..m_7)` by `u` using donor-cell upwind flux.
    pub advect_conserved: bool,
    /// Advect 8 morphogen channels `(s_0..s_7)` by `u` using donor-cell upwind flux.
    pub advect_morphogens: bool,
    /// Coupling of local fluid vorticity `0.5 * omega_fluid` into organism body heading rotation.
    pub vorticity_turn_coupling: f64,
}

impl Default for V3FluidConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            viscosity: 0.35,
            friction_per_second: 0.25,
            reaction_coupling: 0.18,
            max_speed: 6.0,
            projection_sweeps: 4,
            advect_conserved: true,
            advect_morphogens: true,
            vorticity_turn_coupling: 0.5,
        }
    }
}

/// `[v3.control]`: Closed-loop body-frame motor, per-channel chemotaxis, and division (`V3-05`, `V3-06`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V3ControlConfig {
    /// Include direct `64 -> 12` linear sensor-to-motor skip matrix `W_skip` (Option A `true` vs Option B `false` pure recurrent).
    pub skip_enabled: bool,
    /// Enable 8D recurrent epigenetic state updates (Option A `true` vs Option B `false` feedforward).
    pub recurrent_enabled: bool,
    /// Enable neural-steered oriented budding angle (Option A `true` vs Option B `false` isotropic random angle).
    pub oriented_budding: bool,
    /// Gain on dynamic neural nutrient chemotaxis `w_q * grad(q_near)`.
    pub nutrient_chemotaxis_gain: f64,
    /// Gain on per-channel nonlinear neural morphogen chemotaxis `sum_k w_s[k] * grad(s_k)`.
    pub morphogen_chemotaxis_gain: f64,
    /// Gain on active body-frame forward & lateral thrust `(f_par, f_perp)`.
    pub thrust_gain: f64,
    /// Maximum neural heading angular velocity `omega_max` (radians / s).
    pub turn_rate_limit: f64,
    /// Epigenetic recurrent gate bias `b_epi` (`sigmoid(z_g - b_epi)` stabilizes differentiated states).
    pub epigenetic_gate_bias: f64,
    /// Maximum amplitude of asymmetric epigenetic state kick `kappa_diff` delivered to daughter on division.
    pub asymmetric_division_kick: f64,
    /// Physical budding displacement radius (world units) along parent's oriented `theta + Delta_theta_bud`.
    pub budding_offset_radius: f64,
    /// Minimum uptake throttle floor in `[0, 1]` (`throttle = floor + (1 - floor) * sigmoid(o_34)`).
    pub uptake_throttle_floor: f64,
}

impl Default for V3ControlConfig {
    fn default() -> Self {
        Self {
            skip_enabled: true,
            recurrent_enabled: true,
            oriented_budding: true,
            nutrient_chemotaxis_gain: 1.5,
            morphogen_chemotaxis_gain: 2.0,
            thrust_gain: 1.5,
            turn_rate_limit: 4.0,
            epigenetic_gate_bias: 2.0,
            asymmetric_division_kick: 0.65,
            budding_offset_radius: 0.85,
            uptake_throttle_floor: 0.15,
        }
    }
}

/// `[v3.mutation]`: High-evolvability correlated module, channel, and reflex mutations (`V3-06`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V3MutationConfig {
    /// Per-birth probability of a correlated hidden-neuron row/column mutation.
    pub correlated_neuron_probability: f64,
    /// Per-birth probability of a correlated morphogen/sensor-channel triplet mutation.
    pub correlated_channel_probability: f64,
    /// Per-birth probability of a direct `64 -> 12` skip-reflex burst mutation.
    pub skip_reflex_probability: f64,
    /// Standard deviation of correlated module perturbations.
    pub correlated_std: f64,
    /// Standard deviation of 8D chemistry affinity mutation.
    pub chemistry_mutation_std: f64,
    /// Standard deviation of asymmetric epigenetic inheritance bias mutation.
    pub epigenetic_bias_mutation_std: f64,
    /// Per-birth probability that a daughter receives neural/epigenetic genome mutations (`1.0` = every birth, `< 1.0` = clonal somatic fidelity).
    pub genome_mutation_probability: f64,
    /// Per-birth probability that a daughter's 8D chemical affinity mutates (`1.0` = every birth, `< 1.0` = coherent species identity).
    pub chemistry_mutation_probability: f64,
}

impl Default for V3MutationConfig {
    fn default() -> Self {
        Self {
            correlated_neuron_probability: 0.35,
            correlated_channel_probability: 0.35,
            skip_reflex_probability: 0.30,
            correlated_std: 0.18,
            chemistry_mutation_std: 0.10,
            epigenetic_bias_mutation_std: 0.12,
            genome_mutation_probability: 1.0,
            chemistry_mutation_probability: 1.0,
        }
    }
}

/// `[v3.trophics]`: Conserved lytic predation, symplectic waste, and senescence (`V3-07`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V3TrophicsConfig {
    /// Enable neural-modulated lytic predation / antagonistic chemistry emission.
    pub lysis_enabled: bool,
    /// Maximum predatory/lytic energy expenditure rate per simulation second.
    pub lysis_rate_per_second: f64,
    /// Fraction of lysed/corpse energy returned to the conserved field (`1 - eff` is `Flow::UnrecycledDeath`).
    pub lysis_efficiency: f64,
    /// Fraction of unconverted uptake energy returned to field as orthogonal symplectic byproduct.
    pub symplectic_waste_fraction: f64,
    /// Gompertz senescence characteristic age in simulation seconds (`0` disables senescence ramp).
    pub senescence_scale_seconds: f64,
    /// Maximum metabolic maintenance multiplier at advanced age (`>= 1`).
    pub senescence_max_multiplier: f64,
    /// Enable strict trophic specialization (`polarized_eff = eff_max * max(0, cos_a)^2`, neutral `0.35 * eff_max`).
    pub strict_trophics: bool,
    /// Conserved lytic secretion mode: `"self-anti"` (legacy `-a`), `"symplectic"` (0-self-toxicity `J a`), or `"forward-kin"` (`+a` projected ahead of heading).
    pub lysis_mode: String,
}

impl Default for V3TrophicsConfig {
    fn default() -> Self {
        Self {
            lysis_enabled: true,
            lysis_rate_per_second: 0.5,
            lysis_efficiency: 0.85,
            symplectic_waste_fraction: 0.50,
            senescence_scale_seconds: 240.0,
            senescence_max_multiplier: 6.0,
            strict_trophics: false,
            lysis_mode: "self-anti".to_owned(),
        }
    }
}

/// `[v3.visual]`: Pure read-only (`INV-09`) Voronoi cellular & diagnostic presentation (`V3-08`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct V3VisualConfig {
    /// Render style: `"cellular"`, `"spheres"`, `"points"`, `"raw-energy"`, `"morphogen"`, `"pressure"`, `"vorticity"`.
    pub style: String,
    /// Visual cell body radius in world units (pure presentation; zero physics effect).
    pub cell_radius_world_units: f64,
    /// Smooth Voronoi bisector sharpness for close-neighbor cell clipping (`>= 1`).
    pub voronoi_sharpness: f64,
    /// Draw static impermeable barrier geometry in presentation frames.
    pub show_barriers: bool,
    /// Subtle morphogen/field glow intensity in wide-field view (`[0, 1]`).
    pub morphogen_overlay_gain: f64,
    /// Organism color mapping (`INV-09` presentation only): `"epigenetic"` (legacy), `"species"` (clean monochrome 8D affinity + white/ivory spectrum), or `"lineage"`.
    pub color_mode: String,
}

impl Default for V3VisualConfig {
    fn default() -> Self {
        Self {
            style: "cellular".to_owned(),
            cell_radius_world_units: 0.55,
            voronoi_sharpness: 6.0,
            show_barriers: true,
            morphogen_overlay_gain: 0.25,
            color_mode: "epigenetic".to_owned(),
        }
    }
}

/// Materialize `[v3]` defaults for `field-ecology-v3*` models before generic
/// schema validation and canonicalization (`INV-14`).
pub(crate) fn prepare_v3(config: &mut RunConfig, issues: &mut Vec<ConfigIssue>) {
    if !is_v3_model(&config.model) {
        if config.v3.is_some() {
            issues.push(ConfigIssue {
                path: "v3".to_owned(),
                problem: format!(
                    "[v3] belongs only to field-ecology-v3* models, not `{}`",
                    config.model
                ),
            });
        }
        return;
    }
    if config.v3.is_none() {
        config.v3 = Some(V3Config::default());
    }
}

/// Validate free-text keys inside `[v3.*]`.
pub(crate) fn validate_v3_text(path: &str, text: &str) -> Option<String> {
    match path {
        "v3.morphogens.sensing_mode" => match text {
            "michaelis" | "weber-fechner" => None,
            other => Some(format!(
                "expected `michaelis` or `weber-fechner`, got `{other}`"
            )),
        },
        "v3.ambient.chemical_mode" => match text {
            "neutral" | "bands" | "biome-mosaic" | "uniform-axis" => None,
            other => Some(format!(
                "expected `neutral`, `bands`, `biome-mosaic`, or `uniform-axis`, got `{other}`"
            )),
        },
        "v3.environment.layout" => match text {
            "open" | "border" | "grid" | "maze" => None,
            other => Some(format!(
                "expected `open`, `border`, `grid`, or `maze`, got `{other}`"
            )),
        },
        "v3.pressure.eos_mode" => match text {
            "linear" | "quadratic" | "cubic" => None,
            other => Some(format!(
                "expected `linear`, `quadratic`, or `cubic`, got `{other}`"
            )),
        },
        "v3.trophics.lysis_mode" => match text {
            "self-anti" | "symplectic" | "forward-kin" => None,
            other => Some(format!(
                "expected `self-anti`, `symplectic`, or `forward-kin`, got `{other}`"
            )),
        },
        "v3.visual.style" => match text {
            "cellular" | "spheres" | "points" | "raw-energy" | "morphogen" | "pressure" | "vorticity" => None,
            other => Some(format!(
                "expected `cellular`, `spheres`, `points`, `raw-energy`, `morphogen`, `pressure`, or `vorticity`, got `{other}`"
            )),
        },
        "v3.visual.color_mode" => match text {
            "epigenetic" | "species" | "lineage" => None,
            other => Some(format!(
                "expected `epigenetic`, `species`, or `lineage`, got `{other}`"
            )),
        },
        _ => Some(format!("unrecognized v3 text key `{path}`")),
    }
}

/// Cross-key semantic validation for `field-ecology-v3*` configurations.
pub(crate) fn validate_v3(config: &RunConfig, issues: &mut Vec<ConfigIssue>) {
    if !is_v3_model(&config.model) {
        return;
    }
    if config.v2.is_some() {
        issues.push(ConfigIssue {
            path: "v2".to_owned(),
            problem: format!(
                "[v2] cannot be combined with `{}`; use [v3] exclusively",
                config.model
            ),
        });
    }
    if config.contact.is_some() {
        issues.push(ConfigIssue {
            path: "contact".to_owned(),
            problem: format!(
                "{} is strictly INV-08 pure-field (uses O(N) continuum pressure instead of pairwise [contact])",
                config.model
            ),
        });
    }
    let Some(v3) = config.v3.as_ref() else {
        return;
    };

    // Ambient bounds
    if !(-0.95..=0.95).contains(&v3.ambient.spatial_gradient_y) {
        issues.push(ConfigIssue {
            path: "v3.ambient.spatial_gradient_y".to_owned(),
            problem: format!(
                "must lie in [-0.95, 0.95] so ambient inflow stays strictly positive, got {}",
                v3.ambient.spatial_gradient_y
            ),
        });
    }
    if !(0.0..=0.95).contains(&v3.ambient.wave_amplitude) {
        issues.push(ConfigIssue {
            path: "v3.ambient.wave_amplitude".to_owned(),
            problem: format!("must lie in [0.0, 0.95], got {}", v3.ambient.wave_amplitude),
        });
    }
    if v3.ambient.spatial_gradient_y.abs() + v3.ambient.wave_amplitude > 0.98 {
        issues.push(ConfigIssue {
            path: "v3.ambient.wave_amplitude".to_owned(),
            problem: format!(
                "|spatial_gradient_y| + wave_amplitude ({}) must be <= 0.98 so local ambient inflow never becomes negative",
                v3.ambient.spatial_gradient_y.abs() + v3.ambient.wave_amplitude
            ),
        });
    }

    // Environment geometry bounds
    if v3.environment.grid_cols > 32 {
        issues.push(ConfigIssue {
            path: "v3.environment.grid_cols".to_owned(),
            problem: format!("must be <= 32, got {}", v3.environment.grid_cols),
        });
    }
    if v3.environment.grid_rows > 32 {
        issues.push(ConfigIssue {
            path: "v3.environment.grid_rows".to_owned(),
            problem: format!("must be <= 32, got {}", v3.environment.grid_rows),
        });
    }
    if v3.environment.wall_thickness_cells > 16 {
        issues.push(ConfigIssue {
            path: "v3.environment.wall_thickness_cells".to_owned(),
            problem: format!(
                "must be <= 16, got {}",
                v3.environment.wall_thickness_cells
            ),
        });
    }

    // Fluid projection sweeps bound
    if v3.fluid.projection_sweeps > 16 {
        issues.push(ConfigIssue {
            path: "v3.fluid.projection_sweeps".to_owned(),
            problem: format!("must be <= 16, got {}", v3.fluid.projection_sweeps),
        });
    }

    // Trophics senescence multiplier bound
    if v3.trophics.senescence_max_multiplier < 1.0 {
        issues.push(ConfigIssue {
            path: "v3.trophics.senescence_max_multiplier".to_owned(),
            problem: format!(
                "must be >= 1.0, got {}",
                v3.trophics.senescence_max_multiplier
            ),
        });
    }

    // Visual Voronoi sharpness bound
    if v3.visual.voronoi_sharpness < 1.0 {
        issues.push(ConfigIssue {
            path: "v3.visual.voronoi_sharpness".to_owned(),
            problem: format!("must be >= 1.0, got {}", v3.visual.voronoi_sharpness),
        });
    }

    // Validate 4-aligned hidden widths for compact skip-recurrent controller
    validate_v3_controller(&config.controller, issues);
}

fn validate_v3_controller(controller: &ControllerConfig, issues: &mut Vec<ConfigIssue>) {
    if controller.family != "independent-skip-recurrent-mlp-v1" {
        issues.push(ConfigIssue {
            path: "controller.family".to_owned(),
            problem: format!(
                "field-ecology-v3 requires controller.family = \"independent-skip-recurrent-mlp-v1\", got `{}`",
                controller.family
            ),
        });
    }
    if controller.recurrent_state_width != Some(V3_RECURRENT_WIDTH) {
        issues.push(ConfigIssue {
            path: "controller.recurrent_state_width".to_owned(),
            problem: format!(
                "field-ecology-v3 requires controller.recurrent_state_width = {V3_RECURRENT_WIDTH}, got {:?}",
                controller.recurrent_state_width
            ),
        });
    }
    if controller.hidden_widths.len() != 1 {
        issues.push(ConfigIssue {
            path: "controller.hidden_widths".to_owned(),
            problem: format!(
                "independent-skip-recurrent-mlp-v1 uses a single 4-aligned hidden layer [H], got {:?}",
                controller.hidden_widths
            ),
        });
    } else if let Some(&h) = controller.hidden_widths.first()
        && (h == 0 || !h.is_multiple_of(4) || h > 128)
    {
        issues.push(ConfigIssue {
            path: "controller.hidden_widths".to_owned(),
            problem: format!(
                "hidden width H must be a multiple of 4 in 4..=128 for Metal/CUDA half4 coalescing, got {h}"
            ),
        });
    }
}
