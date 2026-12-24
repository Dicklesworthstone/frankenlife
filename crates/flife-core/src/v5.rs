//! Modular `field-ecology-v5` neural biomorphogenesis & ecological field-physics
//! feature registry, configuration, validation, and 4-aligned pure-scientific ABI.
//!
//! `field-ecology-v5` replaces V4's short-range isotropic contact glue, giant static
//! food lamps, and noisy 32-weight/birth mutation with five clean, orthogonal
//! first-principles physical laws (exact `INV-01`..`INV-07`, `INV-09`..`INV-15`,
//! and exact Newton's 3rd law + angular momentum conservation on every internal force):
//!
//! 1. **Finite-Valence Persistent Cytoskeletal Bonds (`[v5.bonds]`):**
//!    Zero unbonded adhesive glue (steric hard-core repulsion only for unbonded
//!    pairs). Each cell carries `0..=4` symmetric topological bonds formed at
//!    mitosis or mutual kin contact, with Hooke stretch, Kelvin-Voigt damping,
//!    exact Lagrangian angular bending rigidity (preserving 1-cell spines, hollow
//!    rings, and bilateral ribs), active muscle contraction/bending waves, and
//!    strain/neural detachment for true multicellular budding.
//! 2. **Anisotropic Hydrodynamic Drag (`[v5.mechanics]`):**
//!    Slender-body Resistive Force Theory drag (`drag_perp = ratio * drag_par`,
//!    ratio ~2.2) so traveling neural bending waves down bonded chains generate
//!    true forward locomotion (escaping Purcell's Scallop Theorem), plus optional
//!    vertical gravity + solid benthic seabed.
//! 3. **Bond-Routed Vascular ATP & Bioelectric Nervous System (`[v5.vascular]`):**
//!    Conservative two-pass gap-junction ATP transfer (`Transfer::Trophallaxis`)
//!    and excitable bioelectric `h` propagation travel strictly along persistent
//!    topological bonds—turning bonded chains into real nerves and circulatory
//!    vessels.
//! 4. **Multi-Scale 3-Level Chemical Vision Pyramid (`[v5.vision]`):**
//!    A 6-plane F32 field (`1` conserved energy + `4` diffusible chemical signal
//!    channels + `1` barrier mask) downsampled into a 3-level mipmap pyramid
//!    (`L0` near, `L1` mid, `L2` far), projected onto SO(2) and SO(4)-invariant
//!    body-frame ligand-receptor sensors (`E`, `S_kin`, `S_other`, `S_epi` +
//!    body-frame gradients) with obligate metabolic scent shedding so predators,
//!    prey, and concentric shells can see and steer at 2–32 cell diameters away.
//! 5. **3-Way Pareto Specialization, Conserved Biomass & High-Fidelity Heredity
//!    (`[v5.ecology]`, `[v5.resources]`, `[v5.mutation]`):**
//!    Soft simplex allocation `[grazer, hunter, armor]` summing to `1.0`, locked
//!    conserved structural biomass `E_struct` released on death for rich corpse
//!    scavenging, scarce pulsing nutrient pockets (no giant moss lamps, no 8.3×
//!    sessile subsidy), and high-fidelity somatic vs. germline mutation (~1–3
//!    weights/birth, curing Eigen's error catastrophe).

use serde::Deserialize;

use crate::config::{ControllerConfig, RunConfig};
use crate::error::ConfigIssue;
use crate::model::{
    V5_ACTION_WIDTH, V5_CHEM_CHANNELS, V5_EREG_PARAMS, V5_FIELD_PLANES, V5_MAX_BONDS,
    V5_RECURRENT_WIDTH, V5_SENSOR_WIDTH, is_v5_model,
};
use crate::schema::Scope;

/// Checkpoint schema version for `field-ecology-v5` (`FLV5CK07`).
pub const WORLD_V5_CHUNK_VERSION: u32 = 7;

/// Every modular `field-ecology-v5` feature toggle (8 stable kebab-case slugs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum V5Feature {
    /// Finite-valence persistent cytoskeletal bonds with angular bending stiffness.
    TopologicalBonds = 0,
    /// Bond-routed conservative gap-junction ATP and bioelectric `h` signaling.
    VascularSignaling = 1,
    /// High-payoff contact predation + 3-way Pareto grazer/hunter/armor tradeoff.
    TrophicSpecialization = 2,
    /// Multi-scale 4-channel chemical signal field + 3-level vision pyramid.
    MultiscaleVision = 3,
    /// Far-scale (`L1`/`L2`) distance chemical & food vision (ablation toggle).
    FarVision = 4,
    /// Vertical gravity & benthic/pelagic water column.
    GravityColumn = 5,
    /// Static impermeable Neumann chambers or benthic barriers.
    EnvironmentGeometry = 6,
    /// Pure read-only (`INV-09`) darkfield micro-particle & polarized sphere view.
    DarkfieldVisuals = 7,
}

impl V5Feature {
    /// All 8 `field-ecology-v5` features in canonical bit order.
    pub const ALL: [Self; 8] = [
        Self::TopologicalBonds,
        Self::VascularSignaling,
        Self::TrophicSpecialization,
        Self::MultiscaleVision,
        Self::FarVision,
        Self::GravityColumn,
        Self::EnvironmentGeometry,
        Self::DarkfieldVisuals,
    ];

    /// Stable kebab-case slug used in descriptors and reports.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::TopologicalBonds => "topological-bonds",
            Self::VascularSignaling => "vascular-signaling",
            Self::TrophicSpecialization => "trophic-specialization",
            Self::MultiscaleVision => "multiscale-vision",
            Self::FarVision => "far-vision",
            Self::GravityColumn => "gravity-column",
            Self::EnvironmentGeometry => "environment-geometry",
            Self::DarkfieldVisuals => "darkfield-visuals",
        }
    }

    /// Stable bit position in Checkpoint v7 feature bitmask.
    #[must_use]
    pub const fn bit(self) -> u64 {
        1_u64 << (self as u32)
    }

    /// Identity scope (`Scope::Presentation` for `darkfield-visuals`, `Scope::Model` otherwise).
    #[must_use]
    pub const fn scope(self) -> Scope {
        match self {
            Self::DarkfieldVisuals => Scope::Presentation,
            _ => Scope::Model,
        }
    }
}

/// Pure scientific `field-ecology-v5` 4-aligned ABI dimensions (identical across
/// Reference CPU and Apple Silicon Metal).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct V5Abi {
    /// Diffusible chemical signal channels (`4`).
    pub chem_channels: u32,
    /// Total planar F32 planes in `V5FieldState` (`6`: energy + 4 chem + barrier).
    pub field_planes: u32,
    /// Maximum persistent topological bond slots per cell (`4`).
    pub max_bonds: u32,
    /// Total 4-aligned SO(2)/SO(4)-invariant multi-scale sensor inputs (`36`).
    pub input_width: u32,
    /// Per-organism recurrent bioelectric/epigenetic state width (`4`).
    pub recurrent_state_width: u32,
    /// Total 4-aligned linear controller output width (`16`).
    pub raw_output_width: u32,
    /// Epigenetic regulatory matrix `E_reg` weights (`4 * 4 = 16`).
    pub ereg_params: u32,
}

impl V5Abi {
    /// Canonical `field-ecology-v5` ABI.
    #[must_use]
    pub const fn canonical() -> Self {
        Self {
            chem_channels: V5_CHEM_CHANNELS,
            field_planes: V5_FIELD_PLANES,
            max_bonds: V5_MAX_BONDS,
            input_width: V5_SENSOR_WIDTH,
            recurrent_state_width: V5_RECURRENT_WIDTH,
            raw_output_width: V5_ACTION_WIDTH,
            ereg_params: V5_EREG_PARAMS,
        }
    }

    /// Canonical tag written into [`crate::ModelDescriptor`].
    #[must_use]
    pub fn descriptor_tag(self) -> String {
        format!(
            "planes={};chem={};bonds={};in={};rec={};out={};ereg={}",
            self.field_planes,
            self.chem_channels,
            self.max_bonds,
            self.input_width,
            self.recurrent_state_width,
            self.raw_output_width,
            self.ereg_params
        )
    }
}

/// Root `[v5]` configuration table for `field-ecology-v5*` models.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V5Config {
    /// `[v5.mechanics]`: anisotropic drag, steric repulsion, swimming & optional gravity.
    pub mechanics: V5MechanicsConfig,
    /// `[v5.bonds]`: finite-valence persistent cytoskeletal bonds & angular bending rigidity.
    pub bonds: V5BondsConfig,
    /// `[v5.vascular]`: bond-routed ATP circulation and bioelectric `h` nervous coupling.
    pub vascular: V5VascularConfig,
    /// `[v5.ecology]`: 3-way Pareto specialization, contact predation, conserved biomass & turnover.
    pub ecology: V5EcologyConfig,
    /// `[v5.vision]`: 4-channel chemical field, 3-level vision pyramid & epigenetics.
    pub vision: V5VisionConfig,
    /// `[v5.resources]`: scarce ephemeral nutrient pockets, top-down sunlight, or seafloor vents.
    pub resources: V5ResourcesConfig,
    /// `[v5.environment]`: periodic open ocean, benthic floor+ceiling, or walled chambers.
    pub environment: V5EnvironmentConfig,
    /// `[v5.mutation]`: high-fidelity somatic vs. germline mutation rates.
    pub mutation: V5MutationConfig,
    /// `[v5.visual]`: pure `INV-09` darkfield micro-particle & polarized sphere presentation.
    pub visual: V5VisualConfig,
}

/// `[v5.mechanics]`: cell body geometry, anisotropic RFT swimming drag & optional gravity.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V5MechanicsConfig {
    /// Physical cell radius `r_cell` in world units (diameter `D = 2 * r_cell`).
    pub cell_radius: f64,
    /// Parallel viscous drag rate `gamma_par` along cell heading (`1 / s`).
    pub drag_parallel: f64,
    /// Perpendicular-to-parallel drag ratio `gamma_perp / gamma_par >= 1.0`
    /// (Resistive Force Theory slender-body ratio, e.g. `2.2`).
    pub anisotropic_drag_ratio: f64,
    /// Maximum active ciliary thrust acceleration (`world_units / s^2`).
    pub max_acceleration: f64,
    /// Maximum speed clamp (`world_units / s`).
    pub max_speed: f64,
    /// Active neural turning rate limit (`rad / s`).
    pub turn_rate_limit: f64,
    /// Steric hard-core repulsion stiffness for overlapping cells `d < D`.
    pub hard_core_stiffness: f64,
    /// ATP work cost coefficient per squared active thrust/muscle effort (`E / s`).
    pub active_work_cost: f64,
    /// Optional downward gravity acceleration (`+y` direction, `world_units / s^2`; `0.0` = none).
    pub gravity: f64,
}

/// `[v5.bonds]`: finite-valence persistent cytoskeletal bonds with angular bending stiffness.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V5BondsConfig {
    /// Master toggle for persistent topological bonds (ablation switch).
    pub enabled: bool,
    /// Maximum symmetric bonds per cell (`1..=4`).
    pub max_valence: u32,
    /// Equilibrium bond rest length in cell diameters (`L_0 / D`, e.g. `1.08`).
    pub rest_length_diameters: f64,
    /// Mechanical fracture distance in cell diameters (`L_break / D`, e.g. `2.2`).
    pub break_length_diameters: f64,
    /// Maximum distance for mutual kin contact bond formation in cell diameters.
    pub contact_bond_range_diameters: f64,
    /// Hooke longitudinal spring stiffness `k_s` (`1 / s^2`).
    pub stretch_stiffness: f64,
    /// Kelvin-Voigt internal bond damping `gamma_v` (`1 / s`).
    pub damping: f64,
    /// Lagrangian angular bending stiffness `k_b` (`world_units^2 / s^2`).
    pub bend_stiffness: f64,
    /// Fractional active rest-length muscle contraction/extension amplitude (`0..0.45`).
    pub muscle_stretch_amp: f64,
    /// Active neural angular bending amplitude in radians (`0..1.2`).
    pub muscle_bend_amp: f64,
    /// Minimum genetic MHC dot product `c_base_i . c_base_j` required for contact bonding.
    pub kin_bond_threshold: f64,
    /// Initial logit bias for birth bonding (`> 0` encourages founder multicellular chains).
    pub birth_bond_bias: f64,
}

/// `[v5.vascular]`: bond-routed ATP circulation and bioelectric `h` nervous coupling.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V5VascularConfig {
    /// Master toggle for bond-routed gap-junction circulation and nervous coupling.
    pub enabled: bool,
    /// Passive ATP conductance per active bond (`1 / s`).
    pub atp_conductance: f64,
    /// Donor-side cap on total ATP shared per tick as a fraction of donor energy `(0, 0.5]`.
    pub max_transfer_fraction: f64,
    /// Fractional thermal loss during ATP conduction (`0..0.2`).
    pub conduction_loss_fraction: f64,
    /// Sensor gain scaling bonded-neighbor bioelectric `h_bond` inputs.
    pub bioelectric_coupling: f64,
    /// Gentle passive `h` smoothing fraction along bonds (`0..0.5`; keep low for excitable waves).
    pub bioelectric_diffusion: f64,
}

/// `[v5.ecology]`: 3-way Pareto specialization, contact predation, conserved biomass & turnover.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V5EcologyConfig {
    /// Master toggle for contact phagocytosis (`Transfer::LyticRelease`).
    pub predation_enabled: bool,
    /// Contact predation reach in cell diameters.
    pub bite_range_diameters: f64,
    /// Peak contact energy extraction rate for a pure hunter (`w_hunt = 1`, `E / s`).
    pub bite_rate_per_second: f64,
    /// Minimum genetic MHC mismatch `0.5 * (1 - q_mhc)` to bite a non-kin cell.
    pub kin_mismatch_threshold: f64,
    /// Fraction of bitten victim energy assimilated by the predator.
    pub predation_efficiency: f64,
    /// Fraction of bitten victim energy spilled as local field detritus.
    pub detritus_fraction: f64,
    /// Peak fractional damage reduction for a pure armored cell (`w_armor = 1`).
    pub armor_damage_reduction: f64,
    /// Additional maintenance cost for pure armor (`w_armor = 1`, `E / s`).
    pub armor_maintenance_per_second: f64,
    /// Additional maintenance cost for pure hunter (`w_hunt = 1`, `E / s`).
    pub bite_maintenance_per_second: f64,
    /// Locked conserved structural biomass `E_struct` invested at birth and released on death.
    pub structural_biomass_energy: f64,
    /// Honest per-bond basal surface discount (`0..0.10`, max `4 * discount`, never an 8.3x moss subsidy).
    pub bond_homeostasis_discount: f64,
    /// Gompertz senescence timescale `tau_sen` in simulation seconds (`0.0` = disabled).
    pub senescence_scale_seconds: f64,
    /// Cap on Gompertz senescence basal multiplier (`1.0 + min((age/tau)^2, max_mult)`).
    pub senescence_max_multiplier: f64,
}

/// `[v5.vision]`: 4-channel chemical signal field, 3-level vision pyramid & epigenetics.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V5VisionConfig {
    /// Master toggle for chemical signal field secretion and sensing.
    pub enabled: bool,
    /// Toggle for mid/far (`L1`/`L2`) distance vision inputs (causal ablation switch).
    pub far_vision_enabled: bool,
    /// Fickian diffusion coefficient of the 4 chemical signal channels (`world_units^2 / s`).
    pub chem_diffusion: f64,
    /// Exponential decay rate of the 4 chemical signal channels (`1 / s`).
    pub chem_decay_per_second: f64,
    /// Obligate metabolic scent shed rate per unit paid basal energy (prevents free stealth).
    pub metabolic_shed_rate: f64,
    /// Peak neural-gated extra chemical beacon secretion rate (`units / s`).
    pub active_emit_rate: f64,
    /// ATP cost per unit active neural chemical emission (`E / unit`, `Flow::Signaling`).
    pub active_emit_cost: f64,
    /// Recurrent bioelectric `h` update rate per tick `(0, 1]`.
    pub epi_state_rate: f64,
    /// Epigenetic modulation strength `alpha_epi` in `c_eff = normalize(c_base + alpha_epi * E_reg * h)`.
    pub epi_modulation_strength: f64,
    /// Asymmetric developmental `h` kick applied to newborns at mitosis (`>= 0`).
    pub asymmetric_division_kick: f64,
}

/// `[v5.resources]`: scarce ephemeral nutrient pockets, top-down sunlight, or seafloor vents.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V5ResourcesConfig {
    /// Master toggle for ambient resource replenishment (`C.17` exact total power).
    pub enabled: bool,
    /// Spatial replenishment mode: `"pockets"`, `"sunlight"`, or `"vents"`.
    pub mode: String,
    /// Mean energy injection rate per unit open world area (`E / (world_units^2 * s)`).
    pub power_per_area: f64,
    /// Number of localized drifting/pulsing nutrient pockets or seafloor vents.
    pub pocket_count: u32,
    /// Gaussian radius `sigma` of each pocket/vent in world units.
    pub pocket_radius: f64,
    /// Drift speed of pockets in world units per second (`0.0` for stationary vents).
    pub pocket_speed: f64,
    /// Smooth staggered `sin^2` bloom period in simulation seconds (`0.0` = steady).
    pub pocket_period_seconds: f64,
    /// Uniform background energy fraction in `[0, 1]` (keep small for open dark void).
    pub background_fraction: f64,
    /// Local density shading factor (`1 / (1 + shading * local_cells)`).
    pub canopy_shading: f64,
}

/// `[v5.environment]`: periodic open ocean, benthic floor+ceiling, or walled chambers.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V5EnvironmentConfig {
    /// Master toggle for non-periodic barriers or benthic boundaries.
    pub enabled: bool,
    /// Geometry layout: `"open"`, `"benthic"`, or `"chambers"`.
    pub layout: String,
    /// Chamber columns when `layout == "chambers"`.
    pub chamber_count_x: u32,
    /// Chamber rows when `layout == "chambers"`.
    pub chamber_count_y: u32,
    /// Solid wall thickness in grid cells.
    pub wall_thickness_cells: u32,
    /// Connecting doorway slit width in grid cells (`0` = sealed chambers).
    pub slit_width_cells: u32,
    /// Velocity restitution coefficient on barrier bounce in `[0, 1]`.
    pub wall_restitution: f64,
}

/// `[v5.mutation]`: high-fidelity somatic vs. germline mutation schedule.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V5MutationConfig {
    /// Per-weight mutation probability during bonded somatic body growth (e.g. `0.001`).
    pub somatic_weight_probability: f64,
    /// Per-weight mutation probability during unbonded dispersal/germline division (e.g. `0.004`).
    pub germline_weight_probability: f64,
    /// Base Gaussian/triangular perturbation std dev on mutated F16 weights (e.g. `0.10`).
    pub weight_std: f64,
    /// Probability per birth of a `3x` macro-mutation burst for punctuated novelty.
    pub macro_mutation_probability: f64,
    /// Heritable trait perturbation std dev (`base_chem`, `base_valence`, `base_bud_angle`, etc.).
    pub trait_std: f64,
    /// Probability per birth of mutating the `4 x 4` epigenetic `E_reg` matrix.
    pub ereg_probability: f64,
}

/// `[v5.visual]`: pure `INV-09` darkfield micro-particle & polarized sphere presentation.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V5VisualConfig {
    /// Rendering style: `"darkfield"` (default), `"spheres"`, or `"points"`.
    pub style: String,
    /// Color mapping: `"expressed"` (default), `"genome"`, `"role"`, or `"energy"`.
    pub color_mode: String,
    /// Visual cell radius in world units (typically matches `v5.mechanics.cell_radius`).
    pub cell_radius_world_units: f64,
    /// Draw subtle translucent cytoskeletal bond lines between bonded cells at close zoom.
    pub show_bonds: bool,
    /// Render static barrier walls when environment geometry is active.
    pub show_barriers: bool,
}

impl V5Config {
    /// Canonical 4-aligned pure-scientific ABI for `field-ecology-v5`.
    #[must_use]
    pub const fn abi(&self) -> V5Abi {
        V5Abi::canonical()
    }

    /// Whether `feature` is active in this configuration.
    #[must_use]
    pub fn is_enabled(&self, feature: V5Feature) -> bool {
        match feature {
            V5Feature::TopologicalBonds => self.bonds.enabled,
            V5Feature::VascularSignaling => self.vascular.enabled,
            V5Feature::TrophicSpecialization => self.ecology.predation_enabled,
            V5Feature::MultiscaleVision => self.vision.enabled,
            V5Feature::FarVision => self.vision.enabled && self.vision.far_vision_enabled,
            V5Feature::GravityColumn => self.mechanics.gravity > 0.0,
            V5Feature::EnvironmentGeometry => {
                self.environment.enabled && self.environment.layout != "open"
            }
            V5Feature::DarkfieldVisuals => true,
        }
    }

    /// Canonical bitmask of enabled `field-ecology-v5` features.
    #[must_use]
    pub fn feature_bitmask(&self) -> u64 {
        let mut mask = 0_u64;
        for f in V5Feature::ALL {
            if self.is_enabled(f) {
                mask |= f.bit();
            }
        }
        mask
    }

    /// Sorted list of enabled scientific (non-presentation) feature slugs.
    #[must_use]
    pub fn enabled_scientific_slugs_sorted(&self) -> Vec<&'static str> {
        let mut slugs: Vec<&'static str> = V5Feature::ALL
            .iter()
            .copied()
            .filter(|f| f.scope() != Scope::Presentation && self.is_enabled(*f))
            .map(V5Feature::slug)
            .collect();
        slugs.sort_unstable();
        slugs
    }

    /// Whether this configuration satisfies baseline pure-field `INV-08`.
    #[must_use]
    pub fn inv08_pure_field(&self) -> bool {
        !self.bonds.enabled
            && !self.vascular.enabled
            && !self.ecology.predation_enabled
            && self.mechanics.hard_core_stiffness <= 0.0
    }
}

/// Validate `[v5]` presence, bounds, and model compatibility.
pub fn validate_v5(config: &RunConfig, issues: &mut Vec<ConfigIssue>) {
    let v5_model = is_v5_model(&config.model);
    let Some(v5) = &config.v5 else {
        if v5_model {
            issues.push(ConfigIssue {
                path: "v5".into(),
                problem: "field-ecology-v5* models require a [v5] configuration table".into(),
            });
        }
        return;
    };
    if !v5_model {
        issues.push(ConfigIssue {
            path: "v5".into(),
            problem: "[v5] belongs only to field-ecology-v5* models".into(),
        });
        return;
    }
    if config.contact.is_some() {
        issues.push(ConfigIssue {
            path: "contact".into(),
            problem: "field-ecology-v5* uses [v5.mechanics]/[v5.bonds], not legacy [contact]"
                .into(),
        });
    }
    if config.v2.is_some() || config.v3.is_some() || config.v4.is_some() {
        issues.push(ConfigIssue {
            path: "v5".into(),
            problem: "field-ecology-v5* cannot be combined with [v2], [v3], or [v4]".into(),
        });
    }

    validate_v5_controller(&config.controller, issues);

    // Mechanics checks
    let mech = &v5.mechanics;
    if mech.anisotropic_drag_ratio < 1.0 || mech.anisotropic_drag_ratio > 8.0 {
        issues.push(ConfigIssue {
            path: "v5.mechanics.anisotropic_drag_ratio".into(),
            problem: "must lie in [1.0, 8.0]".into(),
        });
    }

    // Bonds checks
    let b = &v5.bonds;
    if b.max_valence == 0 || b.max_valence > V5_MAX_BONDS {
        issues.push(ConfigIssue {
            path: "v5.bonds.max_valence".into(),
            problem: format!("must lie in 1..={V5_MAX_BONDS}"),
        });
    }
    if b.rest_length_diameters < 0.7 || b.rest_length_diameters > 2.0 {
        issues.push(ConfigIssue {
            path: "v5.bonds.rest_length_diameters".into(),
            problem: "must lie in [0.7, 2.0]".into(),
        });
    }
    if b.break_length_diameters <= b.rest_length_diameters || b.break_length_diameters > 4.0 {
        issues.push(ConfigIssue {
            path: "v5.bonds.break_length_diameters".into(),
            problem: "must exceed rest_length_diameters and be <= 4.0".into(),
        });
    }
    if b.contact_bond_range_diameters < 0.8 || b.contact_bond_range_diameters > 2.5 {
        issues.push(ConfigIssue {
            path: "v5.bonds.contact_bond_range_diameters".into(),
            problem: "must lie in [0.8, 2.5]".into(),
        });
    }
    if b.muscle_stretch_amp < 0.0 || b.muscle_stretch_amp > 0.45 {
        issues.push(ConfigIssue {
            path: "v5.bonds.muscle_stretch_amp".into(),
            problem: "must lie in [0.0, 0.45]".into(),
        });
    }
    if b.muscle_bend_amp < 0.0 || b.muscle_bend_amp > 1.2 {
        issues.push(ConfigIssue {
            path: "v5.bonds.muscle_bend_amp".into(),
            problem: "must lie in [0.0, 1.2]".into(),
        });
    }

    // Vascular checks
    let vasc = &v5.vascular;
    if vasc.max_transfer_fraction <= 0.0 || vasc.max_transfer_fraction > 0.5 {
        issues.push(ConfigIssue {
            path: "v5.vascular.max_transfer_fraction".into(),
            problem: "must lie in (0.0, 0.5]".into(),
        });
    }
    if vasc.conduction_loss_fraction < 0.0 || vasc.conduction_loss_fraction > 0.25 {
        issues.push(ConfigIssue {
            path: "v5.vascular.conduction_loss_fraction".into(),
            problem: "must lie in [0.0, 0.25]".into(),
        });
    }
    if vasc.bioelectric_diffusion < 0.0 || vasc.bioelectric_diffusion > 0.5 {
        issues.push(ConfigIssue {
            path: "v5.vascular.bioelectric_diffusion".into(),
            problem: "must lie in [0.0, 0.5]".into(),
        });
    }

    // Ecology checks
    let eco = &v5.ecology;
    if eco.predation_efficiency + eco.detritus_fraction > 1.0 + 1e-12 {
        issues.push(ConfigIssue {
            path: "v5.ecology.predation_efficiency".into(),
            problem: "predation_efficiency + detritus_fraction must be <= 1.0 (INV-03)".into(),
        });
    }
    if eco.bond_homeostasis_discount < 0.0 || eco.bond_homeostasis_discount > 0.12 {
        issues.push(ConfigIssue {
            path: "v5.ecology.bond_homeostasis_discount".into(),
            problem: "must lie in [0.0, 0.12] (max 48% at 4 bonds; prevents sessile lichen traps)"
                .into(),
        });
    }

    // Vision checks
    let vis = &v5.vision;
    if vis.epi_state_rate <= 0.0 || vis.epi_state_rate > 1.0 {
        issues.push(ConfigIssue {
            path: "v5.vision.epi_state_rate".into(),
            problem: "must lie in (0.0, 1.0]".into(),
        });
    }
    if vis.epi_modulation_strength < 0.0 || vis.epi_modulation_strength > 3.0 {
        issues.push(ConfigIssue {
            path: "v5.vision.epi_modulation_strength".into(),
            problem: "must lie in [0.0, 3.0]".into(),
        });
    }

    // Resources checks
    if !matches!(v5.resources.mode.as_str(), "pockets" | "sunlight" | "vents") {
        issues.push(ConfigIssue {
            path: "v5.resources.mode".into(),
            problem: format!(
                "expected \"pockets\", \"sunlight\", or \"vents\", got `{}`",
                v5.resources.mode
            ),
        });
    }

    // Environment checks
    if !matches!(
        v5.environment.layout.as_str(),
        "open" | "benthic" | "chambers"
    ) {
        issues.push(ConfigIssue {
            path: "v5.environment.layout".into(),
            problem: format!(
                "expected \"open\", \"benthic\", or \"chambers\", got `{}`",
                v5.environment.layout
            ),
        });
    }

    // Grid divisibility for 3-level mipmap pyramid (L0 -> L1 4x -> L2 4x = 16x)
    if config.world.grid_width < 16
        || config.world.grid_height < 16
        || !config.world.grid_width.is_multiple_of(16)
        || !config.world.grid_height.is_multiple_of(16)
    {
        issues.push(ConfigIssue {
            path: "world.grid_width".into(),
            problem: "field-ecology-v5 requires grid_width and grid_height >= 16 and divisible by 16 for the 3-level vision pyramid".into(),
        });
    }

    // Visual checks
    if !matches!(v5.visual.style.as_str(), "darkfield" | "spheres" | "points") {
        issues.push(ConfigIssue {
            path: "v5.visual.style".into(),
            problem: format!(
                "expected \"darkfield\", \"spheres\", or \"points\", got `{}`",
                v5.visual.style
            ),
        });
    }
    if !matches!(
        v5.visual.color_mode.as_str(),
        "expressed" | "genome" | "role" | "energy"
    ) {
        issues.push(ConfigIssue {
            path: "v5.visual.color_mode".into(),
            problem: format!(
                "expected \"expressed\", \"genome\", \"role\", or \"energy\", got `{}`",
                v5.visual.color_mode
            ),
        });
    }
}

fn validate_v5_controller(controller: &ControllerConfig, issues: &mut Vec<ConfigIssue>) {
    if controller.family != "independent-cellular-recurrent-mlp-v5" {
        issues.push(ConfigIssue {
            path: "controller.family".into(),
            problem: format!(
                "field-ecology-v5 requires controller.family = \"independent-cellular-recurrent-mlp-v5\", got `{}`",
                controller.family
            ),
        });
    }
    if controller.hidden_widths.len() != 1 {
        issues.push(ConfigIssue {
            path: "controller.hidden_widths".into(),
            problem: "field-ecology-v5 uses a single hidden layer [H] with H in {8, 16, 24, 32}"
                .into(),
        });
    } else if !matches!(controller.hidden_widths[0], 8 | 16 | 24 | 32) {
        issues.push(ConfigIssue {
            path: "controller.hidden_widths".into(),
            problem: format!(
                "hidden width H must be one of 8, 16, 24, 32; got {}",
                controller.hidden_widths[0]
            ),
        });
    }
    if controller.recurrent_state_width != Some(V5_RECURRENT_WIDTH) {
        issues.push(ConfigIssue {
            path: "controller.recurrent_state_width".into(),
            problem: format!(
                "field-ecology-v5 requires recurrent_state_width = {V5_RECURRENT_WIDTH}"
            ),
        });
    }
}

/// Validate a `v5.*` text field during generic schema validation.
#[must_use]
pub fn validate_v5_text(path: &str, text: &str) -> Option<String> {
    match path {
        "v5.resources.mode" => {
            if matches!(text, "pockets" | "sunlight" | "vents") {
                None
            } else {
                Some(format!(
                    "expected \"pockets\", \"sunlight\", or \"vents\", got `{text}`"
                ))
            }
        }
        "v5.environment.layout" => {
            if matches!(text, "open" | "benthic" | "chambers") {
                None
            } else {
                Some(format!(
                    "expected \"open\", \"benthic\", or \"chambers\", got `{text}`"
                ))
            }
        }
        "v5.visual.style" => {
            if matches!(text, "darkfield" | "spheres" | "points") {
                None
            } else {
                Some(format!(
                    "expected \"darkfield\", \"spheres\", or \"points\", got `{text}`"
                ))
            }
        }
        "v5.visual.color_mode" => {
            if matches!(text, "expressed" | "genome" | "role" | "energy") {
                None
            } else {
                Some(format!(
                    "expected \"expressed\", \"genome\", \"role\", or \"energy\", got `{text}`"
                ))
            }
        }
        _ => Some("unknown v5 text field".into()),
    }
}
