//! Lean, high-scale `field-ecology-v7` ("Excitable Neural Particle-Tissue")
//! configuration, ABI, feature registry, and validation.
//!
//! `field-ecology-v7` strips away V6's over-prescribed biological rules (no
//! `biofilm_coop` blob-forcing hack, no `visco = 12` molasses glue, no forced
//! `M_for = 44` peaceful separation wall, no hardcoded armor/Kleiber clutter)
//! and puts genuine physical agency back into compact, fast independent neural
//! networks designed to evolve `400k–1M+` live cells on Apple Silicon Metal 3.0:
//!
//! 1. **Asymmetric Neural Particle-Life (`[v7.physics]`):**
//!    Soft Hertzian steric core (`d < 2 r_0`) plus medium-range asymmetric
//!    state-to-state attraction/repulsion `s_i^T K_i s_j` (`2 r_0 <= d < R_int`),
//!    where `K_i` is each cell's heritable `4 x 4` asymmetric matrix and `s_i`
//!    is its live 4D excitable bioelectric state. Non-reciprocal `K_i != K_i^T`
//!    makes thin 1-cell membranes, hollow lumens, concentric rings, slender
//!    filaments, and streaming internal cell rivers physically stable equilibria.
//! 2. **Directional Excitable Cellular Automaton (`28 -> H -> 12` F16):**
//!    Compact 4-aligned independent brain (`H = 12` -> `504` F16 params, `~1 KB/cell`)
//!    sensing body-frame directional neighbor distributions, neighbor signal means,
//!    forward-minus-back neighbor signal gradients (propagating travelling waves),
//!    and 2-scale field gradients, outputting thrust, torque, force gain, gap-junction
//!    sharing, directional forward-cone predation, oriented mitosis, and `s_drive[0..4]`.
//! 3. **Lean 6-Plane Field & High-Turnover Darwinian Ecology (`[v7.field]`, `[v7.ecology]`):**
//!    `E_amb`, `E_org`, and `C_0..C_3` with zero lazy ambient buffet, fast
//!    generational turnover, directional predation with geometric epithelium
//!    shielding, conservative gap-junction sharing (`INV-01..07`), and somatic /
//!    germline + local crossover heredity.
//! 4. **Multi-Scale Darkfield Bioluminescence & Organic Voronoi (`[v7.visual]`):**
//!    Pure read-only (`INV-09`) GPU-accelerated darkfield microscopy at `1x–12x`
//!    transitioning smoothly to soft edge-darkened organic Voronoi cells at
//!    `15x–130x` on `#000000` black.

use serde::Deserialize;

use crate::config::{ControllerConfig, RunConfig};
use crate::error::ConfigIssue;
use crate::model::{
    V7_ACTION_WIDTH, V7_FIELD_PLANES, V7_INTERACT_PARAMS, V7_SENSOR_WIDTH, V7_STATE_CHANNELS,
    is_v7_model,
};
use crate::schema::Scope;

/// Checkpoint schema version for `field-ecology-v7` (`FLV7CK10`, Low-Re Equivariant Particle-NCA).
pub const WORLD_V7_CHUNK_VERSION: u32 = 10;

/// Modular `field-ecology-v7` feature flags (6 clean axes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum V7Feature {
    /// Heritable asymmetric `4 x 4` Particle-Life state-to-state forces (`s_i^T K_i s_j`).
    AsymmetricParticleLife = 0,
    /// Directional excitable neighbor bioelectric state sensing & wave propagation.
    ExcitableSignaling = 1,
    /// Conservative kin gap-junction ATP sharing (`INV-05`).
    GapJunctions = 2,
    /// Directional forward-cone contact predation with geometric epithelium shielding.
    DirectionalPredation = 3,
    /// Local genetic crossover during germline division.
    LocalCrossover = 4,
    /// Pure read-only (`INV-09`) darkfield bioluminescence + organic Voronoi rendering.
    DarkfieldVisuals = 5,
}

impl V7Feature {
    /// All 6 `field-ecology-v7` features in canonical bit order.
    pub const ALL: [Self; 6] = [
        Self::AsymmetricParticleLife,
        Self::ExcitableSignaling,
        Self::GapJunctions,
        Self::DirectionalPredation,
        Self::LocalCrossover,
        Self::DarkfieldVisuals,
    ];

    /// Stable kebab-case slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::AsymmetricParticleLife => "asymmetric-particle-life",
            Self::ExcitableSignaling => "excitable-signaling",
            Self::GapJunctions => "gap-junctions",
            Self::DirectionalPredation => "directional-predation",
            Self::LocalCrossover => "local-crossover",
            Self::DarkfieldVisuals => "darkfield-visuals",
        }
    }

    /// Stable bit position in Checkpoint v9 bitmask.
    #[must_use]
    pub const fn bit(self) -> u64 {
        1_u64 << (self as u32)
    }

    /// Identity scope (`Scope::Presentation` for visuals, `Scope::Model` otherwise).
    #[must_use]
    pub const fn scope(self) -> Scope {
        match self {
            Self::DarkfieldVisuals => Scope::Presentation,
            _ => Scope::Model,
        }
    }
}

/// 4-aligned pure-scientific ABI for `field-ecology-v7`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct V7Abi {
    /// Dynamic bioelectric state & scent channels (`4`).
    pub state_channels: u32,
    /// Dynamic planar F32 field planes (`6`: `E_amb`, `E_org`, `C_0..C_3`).
    pub field_planes: u32,
    /// Body-frame directional sensor input width (`28`).
    pub input_width: u32,
    /// Linear controller output width (`12`).
    pub raw_output_width: u32,
    /// Heritable asymmetric Particle-Life interaction matrix entries (`16`).
    pub interact_params: u32,
}

impl V7Abi {
    /// Canonical `field-ecology-v7` ABI.
    #[must_use]
    pub const fn canonical() -> Self {
        Self {
            state_channels: V7_STATE_CHANNELS,
            field_planes: V7_FIELD_PLANES,
            input_width: V7_SENSOR_WIDTH,
            raw_output_width: V7_ACTION_WIDTH,
            interact_params: V7_INTERACT_PARAMS,
        }
    }

    /// Compact descriptor tag for `ModelDescriptor`.
    #[must_use]
    pub fn descriptor_tag(self) -> String {
        format!(
            "state={}:planes={}:in={}:out={}:k={}",
            self.state_channels,
            self.field_planes,
            self.input_width,
            self.raw_output_width,
            self.interact_params
        )
    }
}

/// `[v7.physics]`: overdamped low-Re Stokes flow, anisotropic membrane tension, SO(2) chemotaxis, and excitable state.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(missing_docs, reason = "units and bounds live in crate::schema")]
pub struct V7PhysicsConfig {
    pub cell_radius: f64,
    pub interaction_radius: f64,
    pub repulsion_stiffness: f64,
    pub particle_life_enabled: bool,
    pub particle_life_strength: f64,
    pub kin_cohesion_bias: f64,
    #[serde(default = "default_adhesion_strength")]
    pub adhesion_strength: f64,
    #[serde(default = "default_aniso_membrane_strength")]
    pub aniso_membrane_strength: f64,
    #[serde(default = "default_chem_taxis_speed")]
    pub chem_taxis_speed: f64,
    pub polarity_alignment: f64,
    pub drag_rate: f64,
    pub max_acceleration: f64,
    pub max_speed: f64,
    pub turn_rate_limit: f64,
    pub active_work_cost: f64,
    pub state_update_rate: f64,
    pub excitable_signaling: bool,
    pub gravity: f64,
}

const fn default_adhesion_strength() -> f64 {
    2.6
}

const fn default_aniso_membrane_strength() -> f64 {
    3.2
}

const fn default_chem_taxis_speed() -> f64 {
    5.5
}

impl Default for V7PhysicsConfig {
    fn default() -> Self {
        Self {
            cell_radius: 0.50,
            interaction_radius: 3.0,
            repulsion_stiffness: 9.0,
            particle_life_enabled: true,
            particle_life_strength: 2.2,
            kin_cohesion_bias: 0.0,
            adhesion_strength: default_adhesion_strength(),
            aniso_membrane_strength: default_aniso_membrane_strength(),
            chem_taxis_speed: default_chem_taxis_speed(),
            polarity_alignment: 4.0,
            drag_rate: 12.0,
            max_acceleration: 6.5,
            max_speed: 9.0,
            turn_rate_limit: 5.5,
            active_work_cost: 0.002,
            state_update_rate: 0.35,
            excitable_signaling: true,
            gravity: 0.0,
        }
    }
}

/// `[v7.field]`: lean 6-plane conserved energy/detritus/scent medium and domain topology.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(missing_docs, reason = "units and bounds live in crate::schema")]
pub struct V7FieldConfig {
    pub layout: String,
    pub chamber_count_x: u32,
    pub chamber_count_y: u32,
    pub wall_thickness_cells: u32,
    pub slit_width_cells: u32,
    pub energy_diffusion: f64,
    pub energy_decay_per_second: f64,
    pub organic_decay_per_second: f64,
    pub scent_diffusion: f64,
    pub scent_decay_per_second: f64,
    pub scent_emit_rate: f64,
    pub scent_force_strength: f64,
}

impl Default for V7FieldConfig {
    fn default() -> Self {
        Self {
            layout: "open".to_owned(),
            chamber_count_x: 2,
            chamber_count_y: 2,
            wall_thickness_cells: 3,
            slit_width_cells: 16,
            energy_diffusion: 4.0,
            energy_decay_per_second: 0.04,
            organic_decay_per_second: 0.02,
            scent_diffusion: 18.0,
            scent_decay_per_second: 0.35,
            scent_emit_rate: 0.8,
            scent_force_strength: 0.0,
        }
    }
}

/// `[v7.ecology]`: dynamic resources, gap-junction sharing, directional predation, and high-turnover heredity.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(missing_docs, reason = "units and bounds live in crate::schema")]
pub struct V7EcologyConfig {
    pub resource_mode: String,
    pub power_per_area: f64,
    pub source_count: u32,
    pub source_radius: f64,
    pub source_speed: f64,
    pub oasis_period_seconds: f64,
    pub background_fraction: f64,
    pub canopy_shading: f64,
    pub organic_uptake_multiplier: f64,
    pub share_conductance: f64,
    pub max_share_fraction: f64,
    pub predation_enabled: bool,
    pub bite_rate_per_second: f64,
    pub kin_mismatch_threshold: f64,
    pub predation_efficiency: f64,
    pub contact_shield_strength: f64,
    pub senescence_scale_seconds: f64,
    pub senescence_max_multiplier: f64,
    pub somatic_weight_probability: f64,
    pub germline_weight_probability: f64,
    pub germline_split_probability: f64,
    pub crossover_probability: f64,
    pub weight_std: f64,
    pub interact_k_std: f64,
    pub gene_id_std: f64,
    pub asymmetric_state_kick: f64,
    #[serde(default = "default_surface_crowding_penalty")]
    pub surface_crowding_penalty: f64,
    #[serde(default = "default_halo_toxicity_rate")]
    pub halo_toxicity_rate: f64,
}

const fn default_surface_crowding_penalty() -> f64 {
    0.35
}

const fn default_halo_toxicity_rate() -> f64 {
    0.45
}

impl Default for V7EcologyConfig {
    fn default() -> Self {
        Self {
            resource_mode: "oases".to_owned(),
            power_per_area: 0.085,
            source_count: 18,
            source_radius: 24.0,
            source_speed: 4.0,
            oasis_period_seconds: 55.0,
            background_fraction: 0.02,
            canopy_shading: 0.55,
            organic_uptake_multiplier: 2.6,
            share_conductance: 7.0,
            max_share_fraction: 0.35,
            predation_enabled: true,
            bite_rate_per_second: 14.0,
            kin_mismatch_threshold: 0.22,
            predation_efficiency: 0.84,
            contact_shield_strength: 0.55,
            senescence_scale_seconds: 55.0,
            senescence_max_multiplier: 6.0,
            somatic_weight_probability: 0.003,
            germline_weight_probability: 0.055,
            germline_split_probability: 0.20,
            crossover_probability: 0.18,
            weight_std: 0.11,
            interact_k_std: 0.16,
            gene_id_std: 0.06,
            asymmetric_state_kick: 0.30,
            surface_crowding_penalty: default_surface_crowding_penalty(),
            halo_toxicity_rate: default_halo_toxicity_rate(),
        }
    }
}

/// `[v7.visual]`: pure read-only (`INV-09`) darkfield bioluminescence and organic Voronoi settings.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(missing_docs, reason = "units and bounds live in crate::schema")]
pub struct V7VisualConfig {
    pub style: String,
    pub color_mode: String,
    pub show_barriers: bool,
    pub exposure: f64,
}

impl Default for V7VisualConfig {
    fn default() -> Self {
        Self {
            style: "darkfield".to_owned(),
            color_mode: "bioelectric".to_owned(),
            show_barriers: true,
            exposure: 1.0,
        }
    }
}

/// Complete `[v7]` configuration block for `field-ecology-v7*`.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V7Config {
    /// Asymmetric Particle-Life & excitable state physics.
    #[serde(default)]
    pub physics: V7PhysicsConfig,
    /// Lean 6-plane field & domain layout.
    #[serde(default)]
    pub field: V7FieldConfig,
    /// Dynamic resources, directional predation, sharing & evolution.
    #[serde(default)]
    pub ecology: V7EcologyConfig,
    /// Presentation settings (`INV-09` excluded from scientific identity).
    #[serde(default)]
    pub visual: V7VisualConfig,
}

impl V7Config {
    /// Canonical `field-ecology-v7` ABI.
    #[must_use]
    pub const fn abi(&self) -> V7Abi {
        V7Abi::canonical()
    }

    /// Whether `feature` is active in this config.
    #[must_use]
    pub fn is_enabled(&self, feature: V7Feature) -> bool {
        match feature {
            V7Feature::AsymmetricParticleLife => {
                self.physics.particle_life_enabled && self.physics.particle_life_strength > 0.0
            }
            V7Feature::ExcitableSignaling => self.physics.excitable_signaling,
            V7Feature::GapJunctions => self.ecology.share_conductance > 0.0,
            V7Feature::DirectionalPredation => {
                self.ecology.predation_enabled && self.ecology.bite_rate_per_second > 0.0
            }
            V7Feature::LocalCrossover => self.ecology.crossover_probability > 0.0,
            V7Feature::DarkfieldVisuals => true,
        }
    }

    /// Stable bitmask of active features for Checkpoint v9 headers.
    #[must_use]
    pub fn feature_bitmask(&self) -> u64 {
        let mut mask = 0_u64;
        for f in V7Feature::ALL {
            if self.is_enabled(f) {
                mask |= f.bit();
            }
        }
        mask
    }

    /// Sorted slugs of active scientific features (excluding presentation).
    #[must_use]
    pub fn enabled_scientific_slugs_sorted(&self) -> Vec<&'static str> {
        let mut slugs: Vec<&'static str> = V7Feature::ALL
            .into_iter()
            .filter(|f| f.scope() == Scope::Model && self.is_enabled(*f))
            .map(V7Feature::slug)
            .collect();
        slugs.sort_unstable();
        slugs
    }

    /// True only when all pairwise contact, adhesion, alignment, sharing, and predation interactions are off.
    #[must_use]
    pub fn inv08_pure_field(&self) -> bool {
        !self.physics.particle_life_enabled
            && self.physics.repulsion_stiffness <= 0.0
            && self.physics.adhesion_strength <= 0.0
            && self.physics.kin_cohesion_bias <= 0.0
            && self.physics.aniso_membrane_strength <= 0.0
            && self.physics.polarity_alignment <= 0.0
            && !self.ecology.predation_enabled
            && self.ecology.share_conductance <= 0.0
    }
}

/// Validate text fields inside `[v7.*]`.
#[must_use]
pub fn validate_v7_text(path: &str, text: &str) -> Option<String> {
    match path {
        "v7.field.layout" if !matches!(text, "open" | "benthic" | "chambers" | "baffles") => {
            return Some(format!(
                "expected `open`, `benthic`, `chambers`, or `baffles`, got `{text}`"
            ));
        }
        "v7.ecology.resource_mode"
            if !matches!(text, "oases" | "plumes" | "sunlight" | "uniform-sparse") =>
        {
            return Some(format!(
                "expected `oases`, `plumes`, `sunlight`, or `uniform-sparse`, got `{text}`"
            ));
        }
        "v7.visual.style"
            if !matches!(
                text,
                "auto" | "darkfield" | "organic-voronoi" | "raw-energy" | "raw-scent"
            ) =>
        {
            return Some(format!(
                "expected `auto`, `darkfield`, `organic-voronoi`, `raw-energy`, or `raw-scent`, got `{text}`"
            ));
        }
        "v7.visual.color_mode"
            if !matches!(text, "bioelectric" | "genome" | "trophic" | "velocity") =>
        {
            return Some(format!(
                "expected `bioelectric`, `genome`, `trophic`, or `velocity`, got `{text}`"
            ));
        }
        _ => {}
    }
    None
}

/// Validate cross-key constraints for `field-ecology-v7*` models.
pub fn validate_v7(config: &RunConfig, issues: &mut Vec<ConfigIssue>) {
    let is_v7 = is_v7_model(&config.model);
    if !is_v7 {
        if config.v7.is_some() {
            issues.push(ConfigIssue {
                path: "v7".to_owned(),
                problem: format!(
                    "[v7] configuration requires a field-ecology-v7* model, got `{}`",
                    config.model
                ),
            });
        }
        return;
    }

    let Some(v7) = config.v7.as_ref() else {
        issues.push(ConfigIssue {
            path: "v7".to_owned(),
            problem: "field-ecology-v7* models require a [v7] configuration table".to_owned(),
        });
        return;
    };

    if config.contact.is_some() {
        issues.push(ConfigIssue {
            path: "contact".to_owned(),
            problem: "field-ecology-v7 uses [v7.physics] rather than legacy [contact]".to_owned(),
        });
    }
    if config.v2.is_some()
        || config.v3.is_some()
        || config.v4.is_some()
        || config.v5.is_some()
        || config.v6.is_some()
    {
        issues.push(ConfigIssue {
            path: "v7".to_owned(),
            problem: "field-ecology-v7 cannot be combined with [v2]..[v6]".to_owned(),
        });
    }

    validate_v7_controller(&config.controller, issues);

    let p = &v7.physics;
    let check_nonneg = |issues: &mut Vec<ConfigIssue>, path: &str, v: f64| {
        if !(v.is_finite() && v >= 0.0) {
            issues.push(ConfigIssue {
                path: path.to_owned(),
                problem: "must be finite and >= 0.0".to_owned(),
            });
        }
    };
    if !(p.cell_radius.is_finite() && p.cell_radius > 0.0) {
        issues.push(ConfigIssue {
            path: "v7.physics.cell_radius".to_owned(),
            problem: "cell_radius must be finite and > 0.0".to_owned(),
        });
    }
    if !(p.interaction_radius.is_finite() && p.interaction_radius > 2.0 * p.cell_radius) {
        issues.push(ConfigIssue {
            path: "v7.physics.interaction_radius".to_owned(),
            problem: "interaction_radius must be finite and exceed 2 * cell_radius".to_owned(),
        });
    }
    if !(p.state_update_rate.is_finite() && p.state_update_rate > 0.0 && p.state_update_rate <= 1.0)
    {
        issues.push(ConfigIssue {
            path: "v7.physics.state_update_rate".to_owned(),
            problem: "state_update_rate must lie in (0.0, 1.0]".to_owned(),
        });
    }
    check_nonneg(issues, "v7.physics.repulsion_stiffness", p.repulsion_stiffness);
    check_nonneg(
        issues,
        "v7.physics.particle_life_strength",
        p.particle_life_strength,
    );
    check_nonneg(issues, "v7.physics.adhesion_strength", p.adhesion_strength);
    check_nonneg(
        issues,
        "v7.physics.aniso_membrane_strength",
        p.aniso_membrane_strength,
    );
    check_nonneg(issues, "v7.physics.chem_taxis_speed", p.chem_taxis_speed);
    check_nonneg(issues, "v7.physics.polarity_alignment", p.polarity_alignment);
    check_nonneg(issues, "v7.physics.drag_rate", p.drag_rate);
    check_nonneg(issues, "v7.physics.max_acceleration", p.max_acceleration);
    check_nonneg(issues, "v7.physics.max_speed", p.max_speed);
    check_nonneg(issues, "v7.physics.turn_rate_limit", p.turn_rate_limit);
    check_nonneg(issues, "v7.physics.active_work_cost", p.active_work_cost);
    if !p.kin_cohesion_bias.is_finite() {
        issues.push(ConfigIssue {
            path: "v7.physics.kin_cohesion_bias".to_owned(),
            problem: "kin_cohesion_bias must be finite".to_owned(),
        });
    }
    if !p.gravity.is_finite() {
        issues.push(ConfigIssue {
            path: "v7.physics.gravity".to_owned(),
            problem: "gravity must be finite".to_owned(),
        });
    }

    let e = &v7.ecology;
    if !(e.max_share_fraction.is_finite()
        && e.max_share_fraction > 0.0
        && e.max_share_fraction <= 0.5)
    {
        issues.push(ConfigIssue {
            path: "v7.ecology.max_share_fraction".to_owned(),
            problem: "max_share_fraction must lie in (0.0, 0.5]".to_owned(),
        });
    }
    if !(e.predation_efficiency.is_finite()
        && e.predation_efficiency >= 0.0
        && e.predation_efficiency <= 1.0)
    {
        issues.push(ConfigIssue {
            path: "v7.ecology.predation_efficiency".to_owned(),
            problem: "predation_efficiency must lie in [0.0, 1.0]".to_owned(),
        });
    }
    check_nonneg(
        issues,
        "v7.ecology.surface_crowding_penalty",
        e.surface_crowding_penalty,
    );
    check_nonneg(issues, "v7.ecology.halo_toxicity_rate", e.halo_toxicity_rate);
    check_nonneg(issues, "v7.ecology.power_per_area", e.power_per_area);
    check_nonneg(issues, "v7.ecology.share_conductance", e.share_conductance);
    check_nonneg(
        issues,
        "v7.ecology.bite_rate_per_second",
        e.bite_rate_per_second,
    );
    if !(e.background_fraction.is_finite()
        && e.background_fraction >= 0.0
        && e.background_fraction <= 1.0)
    {
        issues.push(ConfigIssue {
            path: "v7.ecology.background_fraction".to_owned(),
            problem: "background_fraction must lie in [0.0, 1.0]".to_owned(),
        });
    }
    if !(e.contact_shield_strength.is_finite()
        && e.contact_shield_strength >= 0.0
        && e.contact_shield_strength <= 1.0)
    {
        issues.push(ConfigIssue {
            path: "v7.ecology.contact_shield_strength".to_owned(),
            problem: "contact_shield_strength must lie in [0.0, 1.0]".to_owned(),
        });
    }
    if config.world.grid_width < 16 || config.world.grid_height < 16 {
        issues.push(ConfigIssue {
            path: "world.grid_width".to_owned(),
            problem: "v7 field grid dimensions must be >= 16".to_owned(),
        });
    }
}

fn validate_v7_controller(controller: &ControllerConfig, issues: &mut Vec<ConfigIssue>) {
    if controller.family != "independent-excitable-mlp-v7" {
        issues.push(ConfigIssue {
            path: "controller.family".to_owned(),
            problem: format!(
                "field-ecology-v7 requires controller.family = \"independent-excitable-mlp-v7\", got `{}`",
                controller.family
            ),
        });
    }
    if controller.hidden_widths.len() != 1 {
        issues.push(ConfigIssue {
            path: "controller.hidden_widths".to_owned(),
            problem: "field-ecology-v7 uses a single 4-aligned hidden layer [H] (e.g. [12] or [16])"
                .to_owned(),
        });
    } else if let Some(&h) = controller.hidden_widths.first()
        && (!(8..=48).contains(&h) || !h.is_multiple_of(4))
    {
        issues.push(ConfigIssue {
            path: "controller.hidden_widths".to_owned(),
            problem: "field-ecology-v7 hidden width H must be a multiple of 4 in 8..=48".to_owned(),
        });
    }
    if controller.recurrent_state_width != Some(V7_STATE_CHANNELS) {
        issues.push(ConfigIssue {
            path: "controller.recurrent_state_width".to_owned(),
            problem: format!(
                "field-ecology-v7 requires recurrent_state_width = {V7_STATE_CHANNELS}"
            ),
        });
    }
}
