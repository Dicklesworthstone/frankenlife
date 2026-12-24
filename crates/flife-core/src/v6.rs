//! Lean, fundamentally coupled `field-ecology-v6` ("Continuum Protoplasm")
//! configuration, ABI, feature registry, and validation.
//!
//! `field-ecology-v6` strips away V5's rigid stick-figure springs and instead
//! couples four simple, deep continuous physical laws (`INV-01`..`INV-07`,
//! `INV-09`..`INV-15`, exact Newton's 3rd law on all internal contact/viscous forces):
//!
//! 1. **Soft Variable-Radius Packed Tissue (`[v6.tissue]`):**
//!    Zero stick bonds. Cells grow/shrink smoothly across a wide radius range
//!    (`r_min_mult..r_max_mult`) by investing/reclaiming conserved structural
//!    biomass `E_struct`, pack via soft Hertzian steric repulsion and continuous
//!    first-shell Steinberg differential adhesion, couple velocities through
//!    Kelvin-Voigt viscoelastic shear, and share ATP + 8D bioelectric state `h`
//!    across touching kin membranes so 5,000–30,000-cell bodies sustain layered
//!    internal anatomy.
//! 2. **Active 12-Plane Chemical + Viscous Fluid Continuum (`[v6.fluid]`):**
//!    Conserved primary `E_ambient` + conserved secreted/corpse `E_organic` +
//!    8 long-range reaction-diffusion chemical channels `M[0..8]` + shared 2D
//!    viscous fluid `(u_x, u_y)` + 3-level vision pyramid (`L0/L1/L2`). Long-range
//!    chemical compatibility/hostility drives chemorepulsive black exclusion moats,
//!    concentric cross-feeding rings, and laminar protoplasmic flow.
//! 3. **Macro-Scale Darwinian Ecology (`[v6.ecology]`):**
//!    Surface-to-volume basal shielding for packed tissues, conserved organic
//!    cross-feeding, size-advantaged non-kin engulfment/armor tradeoffs, and
//!    high-fidelity clonal somatic vs. exploratory germline mutation.
//! 4. **Weighted-Voronoi Protoplasm Presentation (`[v6.visual]`):**
//!    Pure read-only (`INV-09`) Power-Diagram / Weighted-Voronoi tissue shading
//!    with cleavage creases and optional fluid/chemical field overlay.

use serde::Deserialize;

use crate::config::{ControllerConfig, RunConfig};
use crate::error::ConfigIssue;
use crate::model::{
    V6_ACTION_WIDTH, V6_CHEM_CHANNELS, V6_FIELD_PLANES, V6_RECURRENT_WIDTH, V6_SENSOR_WIDTH,
    is_v6_model,
};
use crate::schema::Scope;

/// Checkpoint schema version for `field-ecology-v6` (`FLV6CK08`).
pub const WORLD_V6_CHUNK_VERSION: u32 = 8;

/// Modular `field-ecology-v6` feature flags (6 clean axes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum V6Feature {
    /// Continuous first-shell Steinberg tissue cohesion + variable cell radii.
    SoftTissue = 0,
    /// Shared 2D viscous fluid continuum coupled to cell propulsion & advection.
    ViscousFluid = 1,
    /// 8-channel chemical warfare moats & conserved organic cross-feeding.
    ChemicalMoats = 2,
    /// Far-field (`L1`/`L2`) multi-scale density/food/chemical vision pyramid.
    FarVision = 3,
    /// Contact non-kin engulfment / phagocytosis + armored skin tradeoffs.
    TrophicEngulfment = 4,
    /// Pure read-only (`INV-09`) Weighted-Voronoi protoplasm presentation.
    ProtoplasmVisuals = 5,
}

impl V6Feature {
    /// All 6 `field-ecology-v6` features in canonical bit order.
    pub const ALL: [Self; 6] = [
        Self::SoftTissue,
        Self::ViscousFluid,
        Self::ChemicalMoats,
        Self::FarVision,
        Self::TrophicEngulfment,
        Self::ProtoplasmVisuals,
    ];

    /// Stable kebab-case slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::SoftTissue => "soft-tissue",
            Self::ViscousFluid => "viscous-fluid",
            Self::ChemicalMoats => "chemical-moats",
            Self::FarVision => "far-vision",
            Self::TrophicEngulfment => "trophic-engulfment",
            Self::ProtoplasmVisuals => "protoplasm-visuals",
        }
    }

    /// Stable bit position in Checkpoint v8 bitmask.
    #[must_use]
    pub const fn bit(self) -> u64 {
        1_u64 << (self as u32)
    }

    /// Identity scope (`Scope::Presentation` for visuals, `Scope::Model` otherwise).
    #[must_use]
    pub const fn scope(self) -> Scope {
        match self {
            Self::ProtoplasmVisuals => Scope::Presentation,
            _ => Scope::Model,
        }
    }
}

/// 4-aligned pure-scientific ABI for `field-ecology-v6`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct V6Abi {
    /// Chemical morphogen/toxin channels (`8`).
    pub chem_channels: u32,
    /// Dynamic planar F32 field planes (`12`: `E_amb`, `E_org`, `8` chem, `u_x`, `u_y`).
    pub field_planes: u32,
    /// Body-frame sensor input width (`40`).
    pub input_width: u32,
    /// Recurrent bioelectric/epigenetic memory width (`8`).
    pub recurrent_state_width: u32,
    /// Linear controller output width (`28`).
    pub raw_output_width: u32,
}

impl V6Abi {
    /// Canonical `field-ecology-v6` ABI.
    #[must_use]
    pub const fn canonical() -> Self {
        Self {
            chem_channels: V6_CHEM_CHANNELS,
            field_planes: V6_FIELD_PLANES,
            input_width: V6_SENSOR_WIDTH,
            recurrent_state_width: V6_RECURRENT_WIDTH,
            raw_output_width: V6_ACTION_WIDTH,
        }
    }

    /// Canonical tag recorded into [`crate::ModelDescriptor`].
    #[must_use]
    pub fn descriptor_tag(self) -> String {
        format!(
            "planes={};chem={};in={};rec={};out={}",
            self.field_planes,
            self.chem_channels,
            self.input_width,
            self.recurrent_state_width,
            self.raw_output_width
        )
    }
}

/// Root `[v6]` configuration table: 4 clean, orthogonal physical blocks.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V6Config {
    /// `[v6.tissue]`: variable-radius soft packing, Steinberg adhesion, viscoelasticity & vascular sharing.
    pub tissue: V6TissueConfig,
    /// `[v6.fluid]`: 12-plane viscous fluid, 8-channel chemical moats/cross-feeding, vision & geometry.
    pub fluid: V6FluidConfig,
    /// `[v6.ecology]`: ambient sources, perimeter homeostasis, engulfment/armor & clonal/germline mutation.
    pub ecology: V6EcologyConfig,
    /// `[v6.visual]`: pure `INV-09` Weighted-Voronoi protoplasm presentation.
    pub visual: V6VisualConfig,
}

/// `[v6.tissue]`: variable-radius soft cellular packing & deep-tissue conduction.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V6TissueConfig {
    /// Nominal cell radius `r_0` in world units.
    pub base_radius: f64,
    /// Minimum dynamic cell radius multiplier (`r_min / r_0`, e.g. `0.50`).
    pub min_radius_mult: f64,
    /// Maximum dynamic cell radius multiplier (`r_max / r_0`, e.g. `2.50`).
    pub max_radius_mult: f64,
    /// Rate at which cells remodel radius toward neural target (`1 / s`).
    pub radius_growth_rate: f64,
    /// Conserved structural biomass energy at nominal radius `r_0` (`E_struct = c * (r/r_0)^2`).
    pub struct_energy_base: f64,
    /// Soft Hertzian steric repulsion stiffness (`world_units / s^2`).
    pub repulsion_stiffness: f64,
    /// Master switch for continuous Steinberg tissue adhesion.
    pub adhesion_enabled: bool,
    /// Homotypic / kin adhesion strength (`world_units / s^2`).
    pub adhesion_kin_strength: f64,
    /// Heterotypic / partner adhesion strength (`world_units / s^2`).
    pub adhesion_hetero_strength: f64,
    /// Adhesion cutoff in summed radii (`r_adh / (r_i + r_j)`, strictly `< sqrt(3) ≈ 1.73`).
    pub adhesion_range_mult: f64,
    /// Kelvin-Voigt viscoelastic shear velocity coupling between touching cells (`1 / s`).
    pub viscoelastic_damping: f64,
    /// Conservative gap-junction ATP conductance between touching kin (`1 / s`).
    pub atp_conductance: f64,
    /// Donor cap on per-tick vascular ATP share as fraction of `E_i` (`(0, 0.5]`).
    pub max_transfer_fraction: f64,
    /// Passive bioelectric `h[0..8]` diffusion rate across touching kin (`0..0.5`).
    pub h_diffusion: f64,
    /// Neural recurrent `h[0..8]` update step rate (`(0, 1]`).
    pub h_update_rate: f64,
    /// Epigenetic modulation strength `alpha_epi` in `c_eff = norm(c_base + alpha_epi * h)`.
    pub epi_modulation_strength: f64,
    /// Asymmetric developmental `h` kick applied at mitosis (`>= 0`).
    pub asymmetric_division_kick: f64,
}

/// `[v6.fluid]`: 12-plane viscous fluid continuum, 8-channel chemical moats & vision pyramid.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V6FluidConfig {
    /// Master toggle for viscous fluid velocity field `(u_x, u_y)` coupling.
    pub fluid_enabled: bool,
    /// Kinematic fluid viscosity `nu` (`world_units^2 / s`).
    pub fluid_viscosity: f64,
    /// Linear fluid momentum damping (`1 / s`).
    pub fluid_damping: f64,
    /// Viscous drag rate coupling cell velocity to local fluid `gamma * (u - v)` (`1 / s`).
    pub drag_rate: f64,
    /// Strength of active cell force transferred into the fluid grid (`>= 0`).
    pub fluid_coupling: f64,
    /// Maximum active neural propulsion acceleration (`world_units / s^2`).
    pub max_acceleration: f64,
    /// Maximum cell speed clamp (`world_units / s`).
    pub max_speed: f64,
    /// Neural angular turning rate limit (`rad / s`).
    pub turn_rate_limit: f64,
    /// ATP cost per squared active thrust effort (`E / s`).
    pub active_work_cost: f64,
    /// Master toggle for 8-channel chemical warfare moats & cross-feeding plumes.
    pub chem_enabled: bool,
    /// Fickian diffusion of the 8 chemical channels (`world_units^2 / s`).
    pub chem_diffusion: f64,
    /// Decay rate of the 8 chemical channels (`1 / s`).
    pub chem_decay_per_second: f64,
    /// Fluid advection factor for energy & chemical planes (`0..=1.0`).
    pub field_advection: f64,
    /// Obligate metabolic scent shedding per unit paid basal energy (`>= 0`).
    pub metabolic_shed_rate: f64,
    /// Peak paid active secretion energy rate into `E_organic` + `M[0..8]` (`E / s`).
    pub active_emit_energy_rate: f64,
    /// Signal amplitude per unit secreted organic energy (`units / E`).
    pub emit_signal_per_energy: f64,
    /// Long-range chemomechanical force coefficient along `grad(a_i . M)` (`world_units^2 / s^2`).
    pub chem_force_strength: f64,
    /// Metabolic toxicity rate when hostile chemistry `-a_i . M > threshold` (`E / s`).
    pub chem_toxicity_rate: f64,
    /// Threshold of hostile chemical magnitude before toxicity begins (`>= 0`).
    pub chem_toxicity_threshold: f64,
    /// Toggle for mid/far (`L1`/`L2`) vision pyramid inputs (causal ablation switch).
    pub far_vision_enabled: bool,
    /// Optional downward gravity (`+y`, `world_units / s^2`; `0.0` = zero-G).
    pub gravity: f64,
    /// Barrier layout: `"open"`, `"benthic"`, or `"chambers"`.
    pub layout: String,
    /// Horizontal chamber count when `layout = "chambers"`.
    pub chamber_count_x: u32,
    /// Vertical chamber count when `layout = "chambers"`.
    pub chamber_count_y: u32,
    /// Wall thickness in grid cells when `layout = "chambers"`.
    pub wall_thickness_cells: u32,
    /// Doorway slit width in grid cells when `layout = "chambers"`.
    pub slit_width_cells: u32,
}

/// `[v6.ecology]`: energy regimes, tissue homeostasis, engulfment & clonal/germline heredity.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V6EcologyConfig {
    /// Ambient source regime: `"broad-plumes"`, `"sunlight"`, or `"uniform-sparse"`.
    pub resource_mode: String,
    /// Mean conserved primary energy injection per unit open world area (`E / (wu^2 * s)`).
    pub power_per_area: f64,
    /// Number of drifting broad nutrient plumes (for `"broad-plumes"`).
    pub plume_count: u32,
    /// Gaussian radius `sigma` of broad plumes in world units.
    pub plume_radius: f64,
    /// Drift speed of nutrient plumes (`world_units / s`).
    pub plume_speed: f64,
    /// Uniform background fraction of total ambient power (`[0, 1]`).
    pub background_fraction: f64,
    /// Beer-Lambert canopy shading coefficient (for `"sunlight"`).
    pub canopy_shading: f64,
    /// Decay rate of conserved `E_organic` pool (`1 / s`).
    pub organic_decay_per_second: f64,
    /// Multiplier on organic cross-feeding uptake rate (`>= 0`).
    pub organic_uptake_multiplier: f64,
    /// Minimum basal energy fraction paid by fully packed interior cells (`(0, 1]`, e.g. `0.38`).
    pub interior_basal_fraction: f64,
    /// Master toggle for contact non-kin engulfment / phagocytosis.
    pub predation_enabled: bool,
    /// Peak contact energy extraction rate (`E / s`).
    pub bite_rate_per_second: f64,
    /// Minimum genetic MHC mismatch `0.5 * (1 - dot(c_base_i, c_base_j))` to bite non-kin.
    pub kin_mismatch_threshold: f64,
    /// Fraction of bitten victim energy assimilated directly by predator (`[0, 1]`).
    pub predation_efficiency: f64,
    /// Peak damage reduction for a fully armored cell (`[0, 1]`).
    pub armor_damage_reduction: f64,
    /// Maintenance cost for full armor (`E / s`).
    pub armor_maintenance_per_second: f64,
    /// Maintenance cost for full bite effort (`E / s`).
    pub bite_maintenance_per_second: f64,
    /// Gompertz senescence timescale in simulation seconds (`0.0` = disabled).
    pub senescence_scale_seconds: f64,
    /// Cap on Gompertz senescence multiplier (`>= 0`).
    pub senescence_max_multiplier: f64,
    /// Per-weight mutation probability for interior clonal mitosis (`contacts >= 2`).
    pub somatic_weight_probability: f64,
    /// Per-weight mutation probability for frontier/dispersal mitosis (`contacts < 2`).
    pub germline_weight_probability: f64,
    /// Gaussian weight perturbation std.
    pub weight_std: f64,
    /// Rare `3x` macro-mutation probability on germline births.
    pub macro_mutation_probability: f64,
    /// Gaussian perturbation std for `c_base`, `affinity`, and `base_radius_gene`.
    pub trait_std: f64,
}

/// `[v6.visual]`: pure `INV-09` read-only Weighted-Voronoi protoplasm presentation.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V6VisualConfig {
    /// Render style: `"protoplasm"`, `"field-overlay"`, `"raw-energy"`, or `"raw-fluid"`.
    pub style: String,
    /// Color mapping: `"expressed"`, `"genome"`, `"layer"`, `"size"`, or `"trophic"`.
    pub color_mode: String,
    /// Whether to draw machined Neumann barrier walls.
    pub show_barriers: bool,
    /// Opacity of chemical/fluid overlay in `"field-overlay"` mode (`[0, 1]`).
    pub field_overlay_alpha: f64,
}

impl V6Config {
    /// Canonical 4-aligned pure-scientific ABI.
    #[must_use]
    pub const fn abi(&self) -> V6Abi {
        V6Abi::canonical()
    }

    /// Whether `feature` is active in this config.
    #[must_use]
    pub fn is_enabled(&self, feature: V6Feature) -> bool {
        match feature {
            V6Feature::SoftTissue => {
                self.tissue.adhesion_enabled || self.tissue.repulsion_stiffness > 0.0
            }
            V6Feature::ViscousFluid => self.fluid.fluid_enabled,
            V6Feature::ChemicalMoats => self.fluid.chem_enabled,
            V6Feature::FarVision => self.fluid.far_vision_enabled,
            V6Feature::TrophicEngulfment => self.ecology.predation_enabled,
            V6Feature::ProtoplasmVisuals => true,
        }
    }

    /// Bitmask of active V6 features.
    #[must_use]
    pub fn feature_bitmask(&self) -> u64 {
        let mut mask = 0_u64;
        for f in V6Feature::ALL {
            if self.is_enabled(f) {
                mask |= f.bit();
            }
        }
        mask
    }

    /// Sorted slugs of active scientific features (excluding presentation).
    #[must_use]
    pub fn enabled_scientific_slugs_sorted(&self) -> Vec<&'static str> {
        let mut slugs: Vec<&'static str> = V6Feature::ALL
            .into_iter()
            .filter(|f| f.scope() == Scope::Model && self.is_enabled(*f))
            .map(V6Feature::slug)
            .collect();
        slugs.sort_unstable();
        slugs
    }

    /// True only when all pairwise contact/adhesion/engulfment interactions are off.
    #[must_use]
    pub fn inv08_pure_field(&self) -> bool {
        !self.tissue.adhesion_enabled
            && self.tissue.repulsion_stiffness <= 0.0
            && !self.ecology.predation_enabled
    }
}

/// Validate text fields inside `[v6.*]`.
#[must_use]
pub fn validate_v6_text(path: &str, text: &str) -> Option<String> {
    match path {
        "v6.fluid.layout" if !matches!(text, "open" | "benthic" | "chambers") => {
            return Some(format!(
                "expected `open`, `benthic`, or `chambers`, got `{text}`"
            ));
        }
        "v6.ecology.resource_mode"
            if !matches!(text, "broad-plumes" | "sunlight" | "uniform-sparse") =>
        {
            return Some(format!(
                "expected `broad-plumes`, `sunlight`, or `uniform-sparse`, got `{text}`"
            ));
        }
        "v6.visual.style"
            if !matches!(
                text,
                "protoplasm" | "field-overlay" | "raw-energy" | "raw-fluid"
            ) =>
        {
            return Some(format!(
                "expected `protoplasm`, `field-overlay`, `raw-energy`, or `raw-fluid`, got `{text}`"
            ));
        }
        "v6.visual.color_mode"
            if !matches!(text, "expressed" | "genome" | "layer" | "size" | "trophic") =>
        {
            return Some(format!(
                "expected `expressed`, `genome`, `layer`, `size`, or `trophic`, got `{text}`"
            ));
        }
        _ => {}
    }
    None
}

/// Validate cross-key constraints for `field-ecology-v6*` models.
pub fn validate_v6(config: &RunConfig, issues: &mut Vec<ConfigIssue>) {
    let is_v6 = is_v6_model(&config.model);
    if !is_v6 {
        if config.v6.is_some() {
            issues.push(ConfigIssue {
                path: "v6".to_owned(),
                problem: format!(
                    "[v6] configuration requires a field-ecology-v6* model, got `{}`",
                    config.model
                ),
            });
        }
        return;
    }

    let Some(v6) = config.v6.as_ref() else {
        issues.push(ConfigIssue {
            path: "v6".to_owned(),
            problem: "field-ecology-v6* models require a [v6] configuration table".to_owned(),
        });
        return;
    };

    if config.contact.is_some() {
        issues.push(ConfigIssue {
            path: "contact".to_owned(),
            problem: "field-ecology-v6 uses [v6.tissue] rather than legacy [contact]".to_owned(),
        });
    }
    if config.v2.is_some() || config.v3.is_some() || config.v4.is_some() || config.v5.is_some() {
        issues.push(ConfigIssue {
            path: "v6".to_owned(),
            problem: "field-ecology-v6 cannot be combined with [v2], [v3], [v4], or [v5]"
                .to_owned(),
        });
    }

    validate_v6_controller(&config.controller, issues);

    let t = &v6.tissue;
    if !(t.min_radius_mult > 0.1
        && t.min_radius_mult <= 1.0
        && t.max_radius_mult >= 1.0
        && t.max_radius_mult <= 5.0)
    {
        issues.push(ConfigIssue {
            path: "v6.tissue.min_radius_mult".to_owned(),
            problem: "need 0.1 < min_radius_mult <= 1.0 <= max_radius_mult <= 5.0".to_owned(),
        });
    }
    if !(t.adhesion_range_mult > 1.0 && t.adhesion_range_mult <= 1.72) {
        issues.push(ConfigIssue {
            path: "v6.tissue.adhesion_range_mult".to_owned(),
            problem: format!(
                "Ruelle-stable first-shell adhesion requires (1.0, 1.72], got {}",
                t.adhesion_range_mult
            ),
        });
    }
    if !(t.max_transfer_fraction > 0.0 && t.max_transfer_fraction <= 0.5) {
        issues.push(ConfigIssue {
            path: "v6.tissue.max_transfer_fraction".to_owned(),
            problem: "max_transfer_fraction must lie in (0.0, 0.5]".to_owned(),
        });
    }
    if !(0.0..=0.5).contains(&t.h_diffusion) {
        issues.push(ConfigIssue {
            path: "v6.tissue.h_diffusion".to_owned(),
            problem: "h_diffusion must lie in [0.0, 0.5]".to_owned(),
        });
    }
    if !(t.h_update_rate > 0.0 && t.h_update_rate <= 1.0) {
        issues.push(ConfigIssue {
            path: "v6.tissue.h_update_rate".to_owned(),
            problem: "h_update_rate must lie in (0.0, 1.0]".to_owned(),
        });
    }

    let e = &v6.ecology;
    if !(e.interior_basal_fraction > 0.0 && e.interior_basal_fraction <= 1.0) {
        issues.push(ConfigIssue {
            path: "v6.ecology.interior_basal_fraction".to_owned(),
            problem: "interior_basal_fraction must lie in (0.0, 1.0]".to_owned(),
        });
    }
    if e.predation_efficiency < 0.0 || e.predation_efficiency > 1.0 {
        issues.push(ConfigIssue {
            path: "v6.ecology.predation_efficiency".to_owned(),
            problem: "predation_efficiency must lie in [0.0, 1.0]".to_owned(),
        });
    }
    if config.world.grid_width < 16 || config.world.grid_height < 16 {
        issues.push(ConfigIssue {
            path: "world.grid_width".to_owned(),
            problem: "v6 3-level vision pyramid requires grid dimensions >= 16".to_owned(),
        });
    }
}

fn validate_v6_controller(controller: &ControllerConfig, issues: &mut Vec<ConfigIssue>) {
    if controller.family != "independent-protoplasm-mlp-v6" {
        issues.push(ConfigIssue {
            path: "controller.family".to_owned(),
            problem: format!(
                "field-ecology-v6 requires controller.family = \"independent-protoplasm-mlp-v6\", got `{}`",
                controller.family
            ),
        });
    }
    if controller.hidden_widths.len() != 1 {
        issues.push(ConfigIssue {
            path: "controller.hidden_widths".to_owned(),
            problem:
                "field-ecology-v6 uses a single 4-aligned hidden layer [H] (e.g. [24] or [32])"
                    .to_owned(),
        });
    } else if let Some(&h) = controller.hidden_widths.first()
        && (!(8..=64).contains(&h) || !h.is_multiple_of(4))
    {
        issues.push(ConfigIssue {
            path: "controller.hidden_widths".to_owned(),
            problem: "field-ecology-v6 hidden width H must be a multiple of 4 in 8..=64".to_owned(),
        });
    }
    if controller.recurrent_state_width != Some(V6_RECURRENT_WIDTH) {
        issues.push(ConfigIssue {
            path: "controller.recurrent_state_width".to_owned(),
            problem: format!(
                "field-ecology-v6 requires recurrent_state_width = {V6_RECURRENT_WIDTH}"
            ),
        });
    }
}
