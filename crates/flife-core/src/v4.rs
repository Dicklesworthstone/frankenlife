//! Modular `field-ecology-v4` multicellular biophysics feature registry,
//! configuration, validation, and 4-aligned pure-scientific ABI contracts.
//!
//! `field-ecology-v4` is an explicit post-baseline multicellular-biophysics model
//! variant (lifting the baseline pure-field-only `INV-08` restriction per plan §5.4
//! while preserving exact energy conservation `INV-01`..`INV-07`, `INV-09`..`INV-15`
//! and exact Newton's 3rd law momentum conservation on every pairwise force):
//!
//! 1. **Selective Cell-Cell Adhesion & Apical-Basal PCP Polarity (`[v4.adhesion]`):**
//!    Short-range Hertzian hard-core repulsion (`d < d_0`) plus selective tensile
//!    cadherin adhesion (`d_0 <= d < R_adh`) supporting both homotypic and symmetric
//!    heterotypic receptor-ligand tissue interfaces, modulated by Nissen-style
//!    apical-basal wedge polarity `S_wedge` so 1-cell sheets, hollow cavities,
//!    armored shells, and solid parenchyma emerge purely from local forces.
//! 2. **Viscoelastic Tissue Mechanics & Active Contractile/Shear Muscles (`[v4.mechanics]`):**
//!    Kelvin-Voigt internal tissue viscosity `gamma_visc * A_ij * (v_j - v_i)`
//!    (Newton's 3rd law, strictly dissipative), active actomyosin radial contraction,
//!    and tangential cell-over-cell crawling shear (exact Newton's 3rd law), paired
//!    with brisk Stokesian swimming drag and ATP-paid active work.
//! 3. **Exact Two-Pass Conservative Gap-Junction Conduction (`[v4.gap_junctions]`):**
//!    Donor-capped passive Fickian ATP transfer down `E_i - E_j > 0` across adhered
//!    contacts (`Transfer::Trophallaxis`, exact `INV-03`) plus direct neighbor
//!    bioelectric state coupling `h_nbr` enabling multi-layer somatic organs and
//!    body-wide reflexes.
//! 4. **Direct Contact Phagocytosis & Physical Armor Shielding (`[v4.trophics]`):**
//!    Two-pass victim-capped contact energy transfer between non-kin cells
//!    (`Transfer::LyticRelease`, exact `INV-03`: predator gain, local field detritus,
//!    and trophic heat) attenuated by costly membrane armor, with physical
//!    autotroph-vs-armor-vs-predator uptake tradeoffs and Gompertz senescence.
//! 5. **Clonal Epigenetic Differentiation & Hippo-YAP Oriented Mitosis (`[v4.epigenetics]`):**
//!    Recurrent bioelectric state `h in [-1, 1]^4` modulates expressed 4D
//!    cadherin/metabolic chemistry `c_eff = normalize(c_base + alpha * E_reg * h)`,
//!    while local contact-inhibition crowding arrest (`g_hippo`) prevents solid
//!    jamming and oriented close-contact budding spawns daughters adhered to parents.
//! 6. **Lean Evolvable `28 -> H -> 16` + `E_reg[4x4]` F16 Cellular Brains:**
//!    At `H = 16`, only `752` F16 parameters (`1,504` bytes/cell) — fast-evolving
//!    under mutation-only natural selection and scaling cleanly to `500K-2M` live
//!    cells at high tick rates on dual RTX 4090 GPUs.
//! 7. **Sparse Drifting Nutrient Blooms & True Multi-Scale Rendering (`[v4.ambient]`, `[v4.visual]`):**
//!    Localized drifting blooms across dark ocean voids, rendered as crisp 1-2 px
//!    organic micro-grains at ecosystem zoom and 3D Voronoi tessellated cells only
//!    at deep microscopic magnification.

use serde::Deserialize;

use crate::config::{ControllerConfig, RunConfig};
use crate::error::ConfigIssue;
use crate::model::{
    V4_ACTION_WIDTH, V4_EREG_PARAMS, V4_FIELD_PLANES, V4_MOMENT_CHANNELS, V4_MORPHOGEN_CHANNELS,
    V4_RECURRENT_WIDTH, V4_SENSOR_WIDTH, is_v4_model,
};
use crate::schema::Scope;

/// Checkpoint schema version for `field-ecology-v4` multicellular biophysics (`FLV4CK06`).
pub const WORLD_V4_CHUNK_VERSION: u32 = 6;

/// Every modular `field-ecology-v4` feature toggle (9 stable kebab-case slugs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum V4Feature {
    /// Short-range selective homotypic/heterotypic cadherin cell-cell adhesion.
    CellAdhesion = 0,
    /// Apical-basal planar cell polarity (PCP) lateral+wedge sheet/lumen coupling.
    PlanarPolarity = 1,
    /// Kelvin-Voigt viscoelastic tissue coupling + active contractile/shear muscles.
    ContractileTissue = 2,
    /// Two-pass conservative gap-junction ATP & bioelectric `h` conduction.
    GapJunctions = 3,
    /// Two-pass conservative direct contact phagocytosis + costly physical armor.
    ContactPredation = 4,
    /// Clonal epigenetic `c_eff(h)` differentiation + Hippo-YAP oriented mitosis.
    EpigeneticDifferentiation = 5,
    /// Two-channel diffusible pheromone/scent morphogens.
    ScentMorphogens = 6,
    /// Static impermeable Neumann barriers.
    EnvironmentGeometry = 7,
    /// Pure read-only (`INV-09`) multi-scale cellular presentation.
    CellularVisuals = 8,
}

impl V4Feature {
    /// All 9 `field-ecology-v4` features in canonical bit order.
    pub const ALL: [Self; 9] = [
        Self::CellAdhesion,
        Self::PlanarPolarity,
        Self::ContractileTissue,
        Self::GapJunctions,
        Self::ContactPredation,
        Self::EpigeneticDifferentiation,
        Self::ScentMorphogens,
        Self::EnvironmentGeometry,
        Self::CellularVisuals,
    ];

    /// Stable kebab-case slug used in descriptors and reports.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::CellAdhesion => "cell-adhesion",
            Self::PlanarPolarity => "planar-polarity",
            Self::ContractileTissue => "contractile-tissue",
            Self::GapJunctions => "gap-junctions",
            Self::ContactPredation => "contact-predation",
            Self::EpigeneticDifferentiation => "epigenetic-differentiation",
            Self::ScentMorphogens => "scent-morphogens",
            Self::EnvironmentGeometry => "environment-geometry",
            Self::CellularVisuals => "cellular-visuals",
        }
    }

    /// Stable bit position in Checkpoint v6 feature bitmask.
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

/// Pure scientific `field-ecology-v4` 4-aligned ABI dimensions (identical across
/// Reference CPU, Apple Silicon Metal, and NVIDIA RTX 4090 CUDA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct V4Abi {
    /// Conserved chemical moment channels (`4`).
    pub conserved_moment_channels: u32,
    /// Diffusible scent morphogen channels (`2`).
    pub morphogen_channels: u32,
    /// Total planar F32 planes in `V4FieldState` (`8`).
    pub field_planes: u32,
    /// Total SO(2)-equivariant contact-quadrant + field inputs (`28`).
    pub input_width: u32,
    /// Per-organism recurrent bioelectric/epigenetic state width (`4`).
    pub recurrent_state_width: u32,
    /// Total linear controller output width (`16`).
    pub raw_output_width: u32,
    /// Epigenetic regulatory matrix `E_reg` weights (`4 * 4 = 16`).
    pub ereg_params: u32,
}

impl V4Abi {
    /// Canonical `field-ecology-v4` ABI.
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

    /// Compact canonical tag included in `ModelDescriptor`.
    #[must_use]
    pub fn descriptor_tag(self) -> String {
        format!(
            "c{}-m{}-p{}-in{}-h{}-out{}-ereg{}",
            self.conserved_moment_channels,
            self.morphogen_channels,
            self.field_planes,
            self.input_width,
            self.recurrent_state_width,
            self.raw_output_width,
            self.ereg_params
        )
    }
}

/// `[v4]` top-level multicellular biophysics configuration block.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V4Config {
    /// `[v4.mechanics]`: cell excluded volume, Stokesian drag, tissue viscosity,
    /// actomyosin contraction, and tangential crawling shear.
    #[serde(default)]
    pub mechanics: V4MechanicsConfig,
    /// `[v4.adhesion]`: selective homotypic/heterotypic cadherin adhesion & PCP polarity.
    #[serde(default)]
    pub adhesion: V4AdhesionConfig,
    /// `[v4.gap_junctions]`: conservative two-pass gap-junction ATP & bioelectric coupling.
    #[serde(default)]
    pub gap_junctions: V4GapJunctionConfig,
    /// `[v4.trophics]`: direct contact phagocytosis, armor shielding, metabolic tradeoffs & aging.
    #[serde(default)]
    pub trophics: V4TrophicsConfig,
    /// `[v4.epigenetics]`: recurrent state dynamics, `c_eff(h)` regulation & Hippo-YAP mitosis.
    #[serde(default)]
    pub epigenetics: V4EpigeneticsConfig,
    /// `[v4.ambient]`: localized drifting nutrient blooms & background ocean energetics.
    #[serde(default)]
    pub ambient: V4AmbientConfig,
    /// `[v4.morphogens]`: two-channel diffusible pheromone/scent morphogens.
    #[serde(default)]
    pub morphogens: V4MorphogenConfig,
    /// `[v4.environment]`: optional impermeable Neumann chamber/maze barriers.
    #[serde(default)]
    pub environment: V4EnvironmentConfig,
    /// `[v4.mutation]`: fast-evolving neural weight, `E_reg`, and biophysical trait mutation.
    #[serde(default)]
    pub mutation: V4MutationConfig,
    /// `[v4.visual]`: pure read-only (`INV-09`) multi-scale organic cellular presentation.
    #[serde(default)]
    pub visual: V4VisualConfig,
}

impl V4Config {
    /// Canonical `V4Abi` for this configuration.
    #[must_use]
    pub const fn abi(&self) -> V4Abi {
        V4Abi::canonical()
    }

    /// Whether this configuration satisfies strict pure-field `INV-08` (only true
    /// when all direct pairwise mechanical/trophic/gap interactions are disabled).
    #[must_use]
    pub fn inv08_pure_field(&self) -> bool {
        !self.adhesion.enabled
            && !self.gap_junctions.enabled
            && !self.trophics.predation_enabled
            && self.mechanics.hard_core_stiffness == 0.0
            && self.mechanics.viscous_coupling == 0.0
            && self.mechanics.contractile_gain == 0.0
            && self.mechanics.shear_crawl_gain == 0.0
    }

    /// Whether a specific `V4Feature` is active.
    #[must_use]
    pub fn is_enabled(&self, feature: V4Feature) -> bool {
        match feature {
            V4Feature::CellAdhesion => self.adhesion.enabled && self.adhesion.stiffness > 0.0,
            V4Feature::PlanarPolarity => self.adhesion.enabled && self.adhesion.pcp_enabled,
            V4Feature::ContractileTissue => {
                self.mechanics.viscous_coupling > 0.0
                    || self.mechanics.contractile_gain > 0.0
                    || self.mechanics.shear_crawl_gain > 0.0
            }
            V4Feature::GapJunctions => {
                self.gap_junctions.enabled && self.gap_junctions.conductance_per_second > 0.0
            }
            V4Feature::ContactPredation => {
                self.trophics.predation_enabled && self.trophics.bite_rate_per_second > 0.0
            }
            V4Feature::EpigeneticDifferentiation => self.epigenetics.enabled,
            V4Feature::ScentMorphogens => self.morphogens.enabled,
            V4Feature::EnvironmentGeometry => {
                self.environment.enabled && self.environment.layout != "open"
            }
            V4Feature::CellularVisuals => true,
        }
    }

    /// Bitmask of enabled `V4Feature`s for Checkpoint v6 headers.
    #[must_use]
    pub fn feature_bitmask(&self) -> u64 {
        let mut mask = 0_u64;
        for f in V4Feature::ALL {
            if self.is_enabled(f) {
                mask |= f.bit();
            }
        }
        mask
    }

    /// Sorted list of enabled scientific (non-presentation) feature slugs.
    #[must_use]
    pub fn enabled_scientific_slugs_sorted(&self) -> Vec<&'static str> {
        let mut slugs: Vec<&'static str> = V4Feature::ALL
            .iter()
            .copied()
            .filter(|f| f.scope() == Scope::Model && self.is_enabled(*f))
            .map(V4Feature::slug)
            .collect();
        slugs.sort_unstable();
        slugs
    }
}

/// `[v4.mechanics]`: cell excluded volume, Stokesian drag, internal tissue viscosity,
/// and active Newton's-3rd-law contractile/shear tissue forces.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V4MechanicsConfig {
    /// Physical cell radius `r_cell` in world units (`diameter d_0 = 2 * cell_radius`).
    #[serde(default = "default_cell_radius")]
    pub cell_radius: f64,
    /// Viscous Stokesian fluid drag `gamma` (`1/s`).
    #[serde(default = "default_drag")]
    pub drag_per_second: f64,
    /// Maximum active swimming acceleration along polarity (`world_units / s^2`).
    #[serde(default = "default_max_accel")]
    pub max_acceleration: f64,
    /// Hard speed cap (`world_units / s`).
    #[serde(default = "default_max_speed")]
    pub max_speed: f64,
    /// Lateral-to-forward propulsion ratio.
    #[serde(default = "default_lateral_ratio")]
    pub lateral_thrust_ratio: f64,
    /// Maximum neural turning rate (`rad / s`).
    #[serde(default = "default_turn_limit")]
    pub turn_rate_limit: f64,
    /// Hertzian hard-core repulsion stiffness for `d < d_0`.
    #[serde(default = "default_hard_core")]
    pub hard_core_stiffness: f64,
    /// Kelvin-Voigt dissipative velocity coupling `gamma_visc * A_ij * (v_j - v_i)`.
    #[serde(default = "default_viscous_coupling")]
    pub viscous_coupling: f64,
    /// Active Newton's-3rd-law actomyosin contractile force gain along adhered bonds.
    #[serde(default = "default_contractile_gain")]
    pub contractile_gain: f64,
    /// Active Newton's-3rd-law tangential crawl/shear force gain against adhered neighbors.
    #[serde(default = "default_shear_gain")]
    pub shear_crawl_gain: f64,
    /// Metabolic energy cost per unit squared active propulsion/muscle effort per second.
    #[serde(default = "default_work_cost")]
    pub active_work_cost: f64,
}

const fn default_cell_radius() -> f64 {
    0.50
}
const fn default_drag() -> f64 {
    5.0
}
const fn default_max_accel() -> f64 {
    42.0
}
const fn default_max_speed() -> f64 {
    10.0
}
const fn default_lateral_ratio() -> f64 {
    0.65
}
const fn default_turn_limit() -> f64 {
    5.0
}
const fn default_hard_core() -> f64 {
    55.0
}
const fn default_viscous_coupling() -> f64 {
    4.5
}
const fn default_contractile_gain() -> f64 {
    14.0
}
const fn default_shear_gain() -> f64 {
    10.0
}
const fn default_work_cost() -> f64 {
    0.06
}

impl Default for V4MechanicsConfig {
    fn default() -> Self {
        Self {
            cell_radius: default_cell_radius(),
            drag_per_second: default_drag(),
            max_acceleration: default_max_accel(),
            max_speed: default_max_speed(),
            lateral_thrust_ratio: default_lateral_ratio(),
            turn_rate_limit: default_turn_limit(),
            hard_core_stiffness: default_hard_core(),
            viscous_coupling: default_viscous_coupling(),
            contractile_gain: default_contractile_gain(),
            shear_crawl_gain: default_shear_gain(),
            active_work_cost: default_work_cost(),
        }
    }
}

/// `[v4.adhesion]`: selective cadherin adhesion & apical-basal PCP wedge polarity.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V4AdhesionConfig {
    /// Master toggle for selective cell-cell tensile adhesion (for clean ablations).
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Interaction cutoff radius in cell diameters (`R_adh = range_diameters * 2 * cell_radius`).
    #[serde(default = "default_adh_range")]
    pub range_diameters: f64,
    /// Peak tensile cadherin adhesion stiffness (`world_units / s^2`).
    #[serde(default = "default_adh_stiffness")]
    pub stiffness: f64,
    /// Minimum cadherin match `tau_cad in [0, 0.95]` required for positive binding.
    #[serde(default = "default_cad_thresh")]
    pub cadherin_threshold: f64,
    /// Enable apical-basal PCP lateral+wedge modulation `S_wedge`.
    #[serde(default = "default_true")]
    pub pcp_enabled: bool,
    /// Deterministic clamped polarity alignment & wedge curvature torque rate (`rad/s`).
    #[serde(default = "default_pcp_torque")]
    pub pcp_torque_rate: f64,
    /// Maximum magnitude of spontaneous wedge curvature `|beta| <= max_wedge`.
    #[serde(default = "default_max_wedge")]
    pub max_wedge: f64,
    /// Initial founder baseline adhesion propensity in `[0.05, 0.95]`.
    #[serde(default = "default_base_adh_init")]
    pub base_adhesion_init: f64,
}

const fn default_true() -> bool {
    true
}
const fn default_adh_range() -> f64 {
    2.2
}
const fn default_adh_stiffness() -> f64 {
    18.0
}
const fn default_cad_thresh() -> f64 {
    0.15
}
const fn default_pcp_torque() -> f64 {
    4.0
}
const fn default_max_wedge() -> f64 {
    0.35
}
const fn default_base_adh_init() -> f64 {
    0.65
}

impl Default for V4AdhesionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            range_diameters: default_adh_range(),
            stiffness: default_adh_stiffness(),
            cadherin_threshold: default_cad_thresh(),
            pcp_enabled: true,
            pcp_torque_rate: default_pcp_torque(),
            max_wedge: default_max_wedge(),
            base_adhesion_init: default_base_adh_init(),
        }
    }
}

/// `[v4.gap_junctions]`: exact two-pass conservative ATP & bioelectric conduction.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V4GapJunctionConfig {
    /// Master toggle for gap-junction energy/signal conduction.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Fickian ATP conductance `kappa_gap` (`1/s`) across adhered contacts (`E_i > E_j`).
    #[serde(default = "default_gap_cond")]
    pub conductance_per_second: f64,
    /// Maximum fraction of a donor's energy transferable per tick (`<= 0.45`).
    #[serde(default = "default_gap_max_frac")]
    pub max_transfer_fraction: f64,
    /// Resistive conduction heat loss fraction logged to `Flow::TrophallaxisLoss`.
    #[serde(default = "default_gap_loss")]
    pub conduction_loss_fraction: f64,
    /// Weight of bonded-neighbor bioelectric state `h_nbr` sensing.
    #[serde(default = "default_one")]
    pub signal_coupling: f64,
}

const fn default_gap_cond() -> f64 {
    3.5
}
const fn default_gap_max_frac() -> f64 {
    0.35
}
const fn default_gap_loss() -> f64 {
    0.05
}
const fn default_one() -> f64 {
    1.0
}

impl Default for V4GapJunctionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            conductance_per_second: default_gap_cond(),
            max_transfer_fraction: default_gap_max_frac(),
            conduction_loss_fraction: default_gap_loss(),
            signal_coupling: default_one(),
        }
    }
}

/// `[v4.trophics]`: direct contact phagocytosis, physical armor, tradeoffs & senescence.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V4TrophicsConfig {
    /// Master toggle for direct contact phagocytosis/predation.
    #[serde(default = "default_true")]
    pub predation_enabled: bool,
    /// Contact predation range in cell diameters (`<= adhesion.range_diameters`).
    #[serde(default = "default_bite_range")]
    pub bite_range_diameters: f64,
    /// Peak energy extraction rate (`energy / s`) on naked non-kin contact.
    #[serde(default = "default_bite_rate")]
    pub bite_rate_per_second: f64,
    /// Minimum chemical/cadherin mismatch `delta_min` required for predation (protects kin!).
    #[serde(default = "default_kin_mismatch")]
    pub kin_mismatch_threshold: f64,
    /// Fraction of bitten energy directly assimilated by predator.
    #[serde(default = "default_pred_eff")]
    pub predation_efficiency: f64,
    /// Fraction of bitten cytoplasm spilled into the local conserved nutrient field.
    /// Must satisfy `predation_efficiency + detritus_fraction <= 1.0`.
    #[serde(default = "default_detritus_frac")]
    pub detritus_fraction: f64,
    /// Maximum predation reduction at full armor (`armor = 1.0`).
    #[serde(default = "default_armor_red")]
    pub armor_damage_reduction: f64,
    /// Quadratic armor maintenance cost (`E/s` at `armor = 1.0`).
    #[serde(default = "default_armor_maint")]
    pub armor_maintenance_per_second: f64,
    /// Quadratic bite enzyme maintenance cost (`E/s` at `bite = 1.0`).
    #[serde(default = "default_bite_maint")]
    pub bite_maintenance_per_second: f64,
    /// Autotrophic field-uptake penalty at full armor (`1 - penalty * armor`).
    #[serde(default = "default_armor_pen")]
    pub armor_uptake_penalty: f64,
    /// Autotrophic field-uptake penalty at full bite (`1 - penalty * bite`).
    #[serde(default = "default_bite_pen")]
    pub bite_uptake_penalty: f64,
    /// Gompertz metabolic senescence timescale (`s`; `0.0` disables aging).
    #[serde(default = "default_sen_scale")]
    pub senescence_scale_seconds: f64,
    /// Cap on Gompertz basal maintenance multiplier.
    #[serde(default = "default_sen_max")]
    pub senescence_max_multiplier: f64,
}

const fn default_bite_range() -> f64 {
    1.45
}
const fn default_bite_rate() -> f64 {
    6.5
}
const fn default_kin_mismatch() -> f64 {
    0.18
}
const fn default_pred_eff() -> f64 {
    0.72
}
const fn default_detritus_frac() -> f64 {
    0.18
}
const fn default_armor_red() -> f64 {
    0.88
}
const fn default_armor_maint() -> f64 {
    0.22
}
const fn default_bite_maint() -> f64 {
    0.18
}
const fn default_armor_pen() -> f64 {
    0.55
}
const fn default_bite_pen() -> f64 {
    0.68
}
const fn default_sen_scale() -> f64 {
    160.0
}
const fn default_sen_max() -> f64 {
    8.0
}

impl Default for V4TrophicsConfig {
    fn default() -> Self {
        Self {
            predation_enabled: true,
            bite_range_diameters: default_bite_range(),
            bite_rate_per_second: default_bite_rate(),
            kin_mismatch_threshold: default_kin_mismatch(),
            predation_efficiency: default_pred_eff(),
            detritus_fraction: default_detritus_frac(),
            armor_damage_reduction: default_armor_red(),
            armor_maintenance_per_second: default_armor_maint(),
            bite_maintenance_per_second: default_bite_maint(),
            armor_uptake_penalty: default_armor_pen(),
            bite_uptake_penalty: default_bite_pen(),
            senescence_scale_seconds: default_sen_scale(),
            senescence_max_multiplier: default_sen_max(),
        }
    }
}

/// `[v4.epigenetics]`: clonal bioelectric differentiation & Hippo-YAP oriented mitosis.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V4EpigeneticsConfig {
    /// Master toggle for `c_eff = normalize(c_base + modulation_strength * E_reg * h)`.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Exponential mixing rate per tick for recurrent state `h` (`(0, 1]`).
    #[serde(default = "default_h_rate")]
    pub state_update_rate: f64,
    /// Gain of `E_reg * h` perturbing expressed 4D cadherin/chemistry `c_eff`.
    #[serde(default = "default_epi_mod")]
    pub modulation_strength: f64,
    /// Hippo-YAP contact-inhibition crowding limit (`contact_count >= limit` arrests mitosis).
    #[serde(default = "default_hippo_limit")]
    pub hippo_crowding_limit: f64,
    /// Use neural `bud_angle` relative to polarity `theta` for mitosis placement.
    #[serde(default = "default_true")]
    pub oriented_budding: bool,
    /// Daughter spawn offset in cell diameters (`0.95` spawns daughter adhered to parent!).
    #[serde(default = "default_bud_offset")]
    pub budding_offset_diameters: f64,
    /// Magnitude of heritable asymmetric epigenetic kick applied to daughter `h` at mitosis.
    #[serde(default = "default_asym_kick")]
    pub asymmetric_division_kick: f64,
}

const fn default_h_rate() -> f64 {
    0.25
}
const fn default_epi_mod() -> f64 {
    1.10
}
const fn default_hippo_limit() -> f64 {
    6.5
}
const fn default_bud_offset() -> f64 {
    0.95
}
const fn default_asym_kick() -> f64 {
    0.25
}

impl Default for V4EpigeneticsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            state_update_rate: default_h_rate(),
            modulation_strength: default_epi_mod(),
            hippo_crowding_limit: default_hippo_limit(),
            oriented_budding: true,
            budding_offset_diameters: default_bud_offset(),
            asymmetric_division_kick: default_asym_kick(),
        }
    }
}

/// `[v4.ambient]`: localized drifting nutrient blooms & background ocean energetics.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V4AmbientConfig {
    /// Enable ambient conserved energy injection.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Mean injected energy per world unit area per second (`C.17` normalized total power).
    #[serde(default = "default_power_area")]
    pub power_per_area: f64,
    /// Number of drifting localized Gaussian nutrient blooms (`0` = uniform ambient sheet).
    #[serde(default = "default_bloom_count")]
    pub bloom_count: u32,
    /// Gaussian radius `sigma` of each nutrient bloom in world units.
    #[serde(default = "default_bloom_radius")]
    pub bloom_radius: f64,
    /// Drift speed of nutrient blooms across the periodic torus (`world_units / s`).
    #[serde(default = "default_bloom_speed")]
    pub bloom_speed: f64,
    /// Fraction of total ambient power spread as faint uniform background (`0.04` = dark ocean!).
    #[serde(default = "default_bloom_bg")]
    pub bloom_background_fraction: f64,
    /// Chemical moment purity `||m|| / e` of injected nutrients (`[0, 1]`).
    #[serde(default = "default_chem_purity")]
    pub chemical_purity: f64,
    /// Mild Beer-Lambert shading factor (`0` = unshaded, `0.08` = mild shading).
    #[serde(default = "default_canopy")]
    pub canopy_shading: f64,
}

const fn default_power_area() -> f64 {
    0.42
}
const fn default_bloom_count() -> u32 {
    24
}
const fn default_bloom_radius() -> f64 {
    18.0
}
const fn default_bloom_speed() -> f64 {
    1.8
}
const fn default_bloom_bg() -> f64 {
    0.04
}
const fn default_chem_purity() -> f64 {
    0.45
}
const fn default_canopy() -> f64 {
    0.08
}

impl Default for V4AmbientConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            power_per_area: default_power_area(),
            bloom_count: default_bloom_count(),
            bloom_radius: default_bloom_radius(),
            bloom_speed: default_bloom_speed(),
            bloom_background_fraction: default_bloom_bg(),
            chemical_purity: default_chem_purity(),
            canopy_shading: default_canopy(),
        }
    }
}

/// `[v4.morphogens]`: two-channel diffusible pheromone/scent morphogens.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V4MorphogenConfig {
    /// Enable paid scent morphogen secretion & transport.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Diffusion coefficient for fast local trail/alarm channel `0`.
    #[serde(default = "default_diff_fast")]
    pub diffusion_fast: f64,
    /// Exponential decay rate (`1/s`) for channel `0`.
    #[serde(default = "default_decay_fast")]
    pub decay_fast: f64,
    /// Diffusion coefficient for slow long-range beacon channel `1`.
    #[serde(default = "default_diff_slow")]
    pub diffusion_slow: f64,
    /// Exponential decay rate (`1/s`) for channel `1`.
    #[serde(default = "default_decay_slow")]
    pub decay_slow: f64,
    /// Maximum morphogen secretion rate per second per channel.
    #[serde(default = "default_sec_rate")]
    pub secretion_rate: f64,
    /// Metabolic energy cost per unit secreted morphogen (`Flow::Signaling`).
    #[serde(default = "default_sec_cost")]
    pub secretion_cost: f64,
}

const fn default_diff_fast() -> f64 {
    2.5
}
const fn default_decay_fast() -> f64 {
    1.2
}
const fn default_diff_slow() -> f64 {
    18.0
}
const fn default_decay_slow() -> f64 {
    0.25
}
const fn default_sec_rate() -> f64 {
    2.0
}
const fn default_sec_cost() -> f64 {
    0.008
}

impl Default for V4MorphogenConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            diffusion_fast: default_diff_fast(),
            decay_fast: default_decay_fast(),
            diffusion_slow: default_diff_slow(),
            decay_slow: default_decay_slow(),
            secretion_rate: default_sec_rate(),
            secretion_cost: default_sec_cost(),
        }
    }
}

/// `[v4.environment]`: optional static impermeable mineral walls/chambers.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V4EnvironmentConfig {
    /// Enable barrier walls (`false` for open periodic ocean).
    #[serde(default)]
    pub enabled: bool,
    /// Layout: `"open"` | `"border"` | `"chambers"` | `"maze"`.
    #[serde(default = "default_env_layout")]
    pub layout: String,
    /// Horizontal chamber count for `"chambers"` / `"maze"`.
    #[serde(default = "default_four")]
    pub chamber_count_x: u32,
    /// Vertical chamber count for `"chambers"` / `"maze"`.
    #[serde(default = "default_four")]
    pub chamber_count_y: u32,
    /// Wall thickness in field grid cells.
    #[serde(default = "default_two")]
    pub wall_thickness_cells: u32,
    /// Doorway opening width in field grid cells.
    #[serde(default = "default_six")]
    pub slit_width_cells: u32,
    /// Elastic wall bounce restitution in `[0, 1]`.
    #[serde(default = "default_restitution")]
    pub wall_restitution: f64,
}

fn default_env_layout() -> String {
    "open".to_owned()
}
const fn default_four() -> u32 {
    4
}
const fn default_two() -> u32 {
    2
}
const fn default_six() -> u32 {
    6
}
const fn default_restitution() -> f64 {
    0.35
}

impl Default for V4EnvironmentConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            layout: default_env_layout(),
            chamber_count_x: default_four(),
            chamber_count_y: default_four(),
            wall_thickness_cells: default_two(),
            slit_width_cells: default_six(),
            wall_restitution: default_restitution(),
        }
    }
}

/// `[v4.mutation]`: fast-evolving neural weight, `E_reg`, and biophysical trait mutation.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V4MutationConfig {
    /// Per-weight mutation probability at birth.
    #[serde(default = "default_mut_w_prob")]
    pub weight_probability: f64,
    /// Gaussian standard deviation of weight perturbations.
    #[serde(default = "default_mut_w_std")]
    pub weight_std: f64,
    /// Gaussian standard deviation of heritable cadherin/polarity/wedge/adhesion/kick traits.
    #[serde(default = "default_mut_trait_std")]
    pub trait_std: f64,
    /// Probability of perturbing an `E_reg` entry at birth.
    #[serde(default = "default_mut_ereg_prob")]
    pub ereg_probability: f64,
}

const fn default_mut_w_prob() -> f64 {
    0.015
}
const fn default_mut_w_std() -> f64 {
    0.14
}
const fn default_mut_trait_std() -> f64 {
    0.10
}
const fn default_mut_ereg_prob() -> f64 {
    0.12
}

impl Default for V4MutationConfig {
    fn default() -> Self {
        Self {
            weight_probability: default_mut_w_prob(),
            weight_std: default_mut_w_std(),
            trait_std: default_mut_trait_std(),
            ereg_probability: default_mut_ereg_prob(),
        }
    }
}

/// `[v4.visual]`: pure read-only (`INV-09`) multi-scale organic cellular presentation.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V4VisualConfig {
    /// Render style: `"multiscale"` | `"cellular"` | `"points"` | `"armor"` | `"predation"` | `"raw-energy"`.
    #[serde(default = "default_vis_style")]
    pub style: String,
    /// Color mapping: `"expressed"` | `"genome"` | `"lineage"` | `"trophic"`.
    #[serde(default = "default_vis_color")]
    pub color_mode: String,
    /// Rendered cell radius in world units (matches physical `cell_radius`).
    #[serde(default = "default_cell_radius")]
    pub cell_radius_world_units: f64,
    /// Minimum screen-space pixel radius required before switching from crisp
    /// micro-grain tissue splats to 3D Voronoi cell tessellation (`4.5` px = deep microscopic zoom!).
    #[serde(default = "default_voronoi_min_px")]
    pub voronoi_min_radius_px: f64,
    /// Voronoi corner sharpness at microscopic zoom.
    #[serde(default = "default_vor_sharp")]
    pub voronoi_sharpness: f64,
    /// Render static barrier walls.
    #[serde(default = "default_true")]
    pub show_barriers: bool,
}

fn default_vis_style() -> String {
    "multiscale".to_owned()
}
fn default_vis_color() -> String {
    "expressed".to_owned()
}
const fn default_voronoi_min_px() -> f64 {
    4.5
}
const fn default_vor_sharp() -> f64 {
    4.0
}

impl Default for V4VisualConfig {
    fn default() -> Self {
        Self {
            style: default_vis_style(),
            color_mode: default_vis_color(),
            cell_radius_world_units: default_cell_radius(),
            voronoi_min_radius_px: default_voronoi_min_px(),
            voronoi_sharpness: default_vor_sharp(),
            show_barriers: true,
        }
    }
}

/// Text validation for `[v4.*]` string keys.
#[must_use]
pub fn validate_v4_text(path: &str, text: &str) -> Option<String> {
    match path {
        "v4.environment.layout" => {
            if matches!(text, "open" | "border" | "chambers" | "maze") {
                None
            } else {
                Some(format!(
                    "must be one of `open`, `border`, `chambers`, `maze`, got `{text}`"
                ))
            }
        }
        "v4.visual.style" => {
            if matches!(
                text,
                "multiscale" | "cellular" | "points" | "armor" | "predation" | "raw-energy"
            ) {
                None
            } else {
                Some(format!(
                    "must be one of `multiscale`, `cellular`, `points`, `armor`, `predation`, `raw-energy`, got `{text}`"
                ))
            }
        }
        "v4.visual.color_mode" => {
            if matches!(text, "expressed" | "genome" | "lineage" | "trophic") {
                None
            } else {
                Some(format!(
                    "must be one of `expressed`, `genome`, `lineage`, `trophic`, got `{text}`"
                ))
            }
        }
        _ => None,
    }
}

/// Materialize `[v4]` defaults for `field-ecology-v4*` models before validation.
pub fn prepare_v4(config: &mut RunConfig, _issues: &mut Vec<ConfigIssue>) {
    if is_v4_model(&config.model) && config.v4.is_none() {
        config.v4 = Some(V4Config::default());
    }
}

/// Validate `field-ecology-v4*` invariants and reject `[v4]` on older models.
pub fn validate_v4(config: &RunConfig, issues: &mut Vec<ConfigIssue>) {
    let v4_model = is_v4_model(&config.model);
    if !v4_model {
        if config.v4.is_some() {
            issues.push(ConfigIssue {
                path: "v4".to_owned(),
                problem: format!(
                    "[v4] is only valid on field-ecology-v4* models, not `{}`",
                    config.model
                ),
            });
        }
        return;
    }

    if config.contact.is_some() {
        issues.push(ConfigIssue {
            path: "contact".to_owned(),
            problem: "field-ecology-v4 uses [v4.adhesion] and [v4.mechanics], not legacy [contact]"
                .to_owned(),
        });
    }
    if config.v2.is_some() {
        issues.push(ConfigIssue {
            path: "v2".to_owned(),
            problem: "field-ecology-v4 does not combine with [v2]".to_owned(),
        });
    }
    if config.v3.is_some() {
        issues.push(ConfigIssue {
            path: "v3".to_owned(),
            problem: "field-ecology-v4 does not combine with [v3]".to_owned(),
        });
    }

    validate_v4_controller(&config.controller, issues);

    let Some(v4) = &config.v4 else {
        issues.push(ConfigIssue {
            path: "v4".to_owned(),
            problem: "missing [v4] block".to_owned(),
        });
        return;
    };

    if v4.adhesion.range_diameters < 1.1 {
        issues.push(ConfigIssue {
            path: "v4.adhesion.range_diameters".to_owned(),
            problem: format!(
                "must be >= 1.1 so tensile adhesion extends past hard-core diameter, got {}",
                v4.adhesion.range_diameters
            ),
        });
    }
    if v4.adhesion.cadherin_threshold >= 0.99 {
        issues.push(ConfigIssue {
            path: "v4.adhesion.cadherin_threshold".to_owned(),
            problem: format!(
                "must be < 0.99, got {}",
                v4.adhesion.cadherin_threshold
            ),
        });
    }
    if v4.adhesion.max_wedge > 0.45 {
        issues.push(ConfigIssue {
            path: "v4.adhesion.max_wedge".to_owned(),
            problem: format!(
                "must be <= 0.45 for apical-apical anti-collapse stability, got {}",
                v4.adhesion.max_wedge
            ),
        });
    }
    if v4.gap_junctions.max_transfer_fraction > 0.49 {
        issues.push(ConfigIssue {
            path: "v4.gap_junctions.max_transfer_fraction".to_owned(),
            problem: format!(
                "must be <= 0.49 to prevent donor oscillation/overdraft, got {}",
                v4.gap_junctions.max_transfer_fraction
            ),
        });
    }
    if v4.trophics.bite_range_diameters > v4.adhesion.range_diameters {
        issues.push(ConfigIssue {
            path: "v4.trophics.bite_range_diameters".to_owned(),
            problem: format!(
                "must be <= v4.adhesion.range_diameters ({}) so one spatial hash covers both, got {}",
                v4.adhesion.range_diameters, v4.trophics.bite_range_diameters
            ),
        });
    }
    if v4.trophics.predation_efficiency + v4.trophics.detritus_fraction > 1.0 + 1e-12 {
        issues.push(ConfigIssue {
            path: "v4.trophics.predation_efficiency".to_owned(),
            problem: format!(
                "predation_efficiency ({}) + detritus_fraction ({}) must be <= 1.0 for INV-03",
                v4.trophics.predation_efficiency, v4.trophics.detritus_fraction
            ),
        });
    }
    if v4.epigenetics.hippo_crowding_limit < 1.0 {
        issues.push(ConfigIssue {
            path: "v4.epigenetics.hippo_crowding_limit".to_owned(),
            problem: format!(
                "must be >= 1.0 so cells can divide, got {}",
                v4.epigenetics.hippo_crowding_limit
            ),
        });
    }
}

fn validate_v4_controller(controller: &ControllerConfig, issues: &mut Vec<ConfigIssue>) {
    if controller.family != "independent-cellular-recurrent-mlp-v4" {
        issues.push(ConfigIssue {
            path: "controller.family".to_owned(),
            problem: format!(
                "field-ecology-v4 requires controller.family = \"independent-cellular-recurrent-mlp-v4\", got `{}`",
                controller.family
            ),
        });
    }
    if controller.hidden_widths.len() != 1 {
        issues.push(ConfigIssue {
            path: "controller.hidden_widths".to_owned(),
            problem: format!(
                "field-ecology-v4 requires exactly 1 hidden layer [H] (4-aligned in 8..=32), got {:?}",
                controller.hidden_widths
            ),
        });
    } else {
        let h = controller.hidden_widths[0];
        if !(8..=32).contains(&h) || !h.is_multiple_of(4) {
            issues.push(ConfigIssue {
                path: "controller.hidden_widths".to_owned(),
                problem: format!(
                    "field-ecology-v4 hidden width H must be a multiple of 4 in 8..=32 for F16 coalescing, got {h}"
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
