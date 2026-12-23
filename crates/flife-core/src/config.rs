//! The `frankenlife.config.v1` run configuration (plan Appendix A).
//!
//! Every key is required and unknown keys are refused, so the effective
//! configuration is exactly what the file says. There are no hidden
//! defaults to canonicalize. A parsed [`RunConfig`] is untrusted until
//! [`validate`](crate::validate::validate) turns it into a
//! [`ValidatedConfig`](crate::validate::ValidatedConfig). Units, bounds and
//! the algorithm role of each key are declared once, in [`crate::schema`].

use serde::Deserialize;

use crate::error::{ConfigIssue, CoreError};
use crate::v2::{V2Abi, V2Config, V2Feature};
use crate::v3::{V3Abi, V3Config, V3Feature};
use crate::v4::{V4Abi, V4Config, V4Feature};
use crate::v5::{V5Abi, V5Config, V5Feature};
use crate::v6::{V6Abi, V6Config, V6Feature};
use crate::v7::{V7Abi, V7Config, V7Feature};
use crate::v8::V8Config;

/// The configuration schema this build reads.
pub const CONFIG_SCHEMA: &str = "frankenlife.config.v1";

/// A complete run configuration, as parsed.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunConfig {
    /// Must equal [`CONFIG_SCHEMA`].
    pub schema: String,
    /// A short run-profile name (`[A-Za-z0-9._-]`, at most 64 bytes).
    pub name: String,
    /// The model identity (a registry name).
    pub model: String,
    /// The world seed.
    pub seed: u64,
    /// `[world]`
    pub world: WorldConfig,
    /// `[population]`
    pub population: PopulationConfig,
    /// `[field_initialization]`
    pub field_initialization: FieldInitializationConfig,
    /// `[sources]`
    pub sources: SourcesConfig,
    /// `[chemistry]`
    pub chemistry: ChemistryConfig,
    /// `[sensors]`
    pub sensors: SensorsConfig,
    /// `[controller]`
    pub controller: ControllerConfig,
    /// `[architecture_mutation]`
    pub architecture_mutation: ArchitectureMutationConfig,
    /// `[mutation]`
    pub mutation: MutationConfig,
    /// `[costs]`
    pub costs: CostsConfig,
    /// `[emission]`
    pub emission: EmissionConfig,
    /// `[reproduction]`
    pub reproduction: ReproductionConfig,
    /// `[death]`
    pub death: DeathConfig,
    /// `[execution]`
    pub execution: ExecutionConfig,
    /// `[presentation]`
    pub presentation: PresentationConfig,
    /// `[recording]`
    pub recording: RecordingConfig,
    /// `[persistence]`
    pub persistence: PersistenceConfig,
    /// `[contact]`: required by the contact models and refused by every
    /// other (plan §5.4). Optional on `field-ecology-v2*`. Absent, nothing
    /// about a v1 configuration changes, its canonical text and hash included.
    #[serde(default)]
    pub contact: Option<ContactConfig>,
    /// `[v2]`: modular feature configuration for `field-ecology-v2*` models
    /// (`V2-01`). Refused on all `field-ecology-v1*` models; omitted from
    /// `schema::fields` when `None` so v1 canonical TOML and hashes stay
    /// 100% byte-identical.
    #[serde(default)]
    pub v2: Option<V2Config>,
    /// `[v3]`: modular feature configuration for `field-ecology-v3*` models
    /// (`V3-01`). Refused on all `v1*` and `v2*` models; omitted from
    /// `schema::fields` when `None` so v1 and v2 canonical TOML and hashes
    /// remain 100% byte-identical.
    #[serde(default)]
    pub v3: Option<V3Config>,
    /// `[v4]`: modular feature configuration for `field-ecology-v4*` models
    /// (`V4-01`). Refused on all `v1*`, `v2*`, and `v3*` models; omitted from
    /// `schema::fields` when `None` so v1/v2/v3 canonical TOML and hashes
    /// remain 100% byte-identical.
    #[serde(default)]
    pub v4: Option<V4Config>,
    /// `[v5]`: modular feature configuration for `field-ecology-v5*` models.
    /// Refused on all `v1*`..`v4*` models; omitted from `schema::fields` when
    /// `None` so all earlier canonical TOML hashes remain 100% byte-identical.
    #[serde(default)]
    pub v5: Option<V5Config>,
    /// `[v6]`: continuum protoplasm configuration for `field-ecology-v6*` models.
    /// Omitted when `None` so all earlier canonical TOML hashes stay byte-identical.
    #[serde(default)]
    pub v6: Option<V6Config>,
    /// `[v7]`: excitable neural particle-tissue configuration for `field-ecology-v7*` models.
    /// Omitted when `None` so all earlier canonical TOML hashes stay byte-identical.
    #[serde(default)]
    pub v7: Option<V7Config>,
    /// `[v8]`: 32-channel pure-field ecology for `field-ecology-v8*` models.
    /// Omitted when `None` so all earlier canonical TOML hashes stay byte-identical.
    #[serde(default)]
    pub v8: Option<V8Config>,
}

/// `[contact]` (plan §5.4): the contact models' body and its adhesion.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContactConfig {
    /// `D`, an organism's body diameter, in world units.
    pub diameter: f64,
    /// `k` in `(0, 1]`: the fraction of each pair's overlap resolved per
    /// tick, split between the two.
    pub stiffness: f64,
    /// `k_a` in `[0, 1]`: the like-to-like pull between bodies within reach;
    /// zero for none.
    pub adhesion: f64,
    /// `R ≥ 1`: adhesion reaches from touching, `D`, to `R D`.
    pub adhesion_range: f64,
    /// Relaxation sweeps per tick, in `[1, 16]`: required by the
    /// contact-inhibition models and refused by the plain contact models,
    /// whose rule is one sweep. Absent, the canonical text and hash are
    /// unchanged.
    #[serde(default)]
    pub sweeps: Option<u32>,
    /// `c` in `[0, 1]`: the share of a survivor's velocity against its
    /// overlaps' push that contact removes. Required by the
    /// contact-inhibition models and refused by the plain contact models.
    #[serde(default)]
    pub inhibition: Option<f64>,
    /// `r` in `[0, 1]`: how strongly unlike chemistry pushes apart within
    /// adhesion's reach, as a share of adhesion's pull. Required by the
    /// contact-sorting models and refused by every other contact model.
    /// Absent, the canonical text and hash are unchanged.
    #[serde(default)]
    pub repulsion: Option<f64>,
}

impl RunConfig {
    /// Parse TOML. Unknown and missing keys are refused here; values are
    /// checked by [`validate`](crate::validate::validate).
    ///
    /// # Errors
    /// [`CoreError::InvalidConfig`] with one `toml` issue.
    pub fn from_toml(text: &str) -> Result<Self, CoreError> {
        toml::from_str(text).map_err(|error| {
            CoreError::InvalidConfig(vec![ConfigIssue {
                path: "toml".into(),
                problem: error.to_string().trim().to_owned(),
            }])
        })
    }

    /// Effective pure-scientific controller and field ABI widths for this
    /// configuration (identical across Reference CPU, FrankenTorch CPU, and Metal).
    #[must_use]
    pub fn v2_abi(&self) -> V2Abi {
        match &self.v2 {
            Some(v2) => v2.abi(&self.controller),
            None => {
                let recurrent = if self.controller.family == "independent-recurrent-mlp-v1" {
                    self.controller.recurrent_state_width.unwrap_or(0)
                } else {
                    0
                };
                V2Abi::v1(recurrent)
            }
        }
    }

    /// Whether this configuration satisfies `INV-08` (purely field-mediated interaction).
    #[must_use]
    pub fn inv08_pure_field(&self) -> bool {
        if let Some(v5) = &self.v5 {
            return v5.inv08_pure_field() && self.contact.is_none();
        }
        if let Some(v6) = &self.v6 {
            return v6.inv08_pure_field() && self.contact.is_none();
        }
        if let Some(v7) = &self.v7 {
            return v7.inv08_pure_field() && self.contact.is_none();
        }
        if let Some(v4) = &self.v4 {
            return v4.inv08_pure_field() && self.contact.is_none();
        }
        match &self.v2 {
            Some(v2) => v2.inv08_pure_field(self.contact.is_some()),
            None => self.contact.is_none(),
        }
    }

    /// Whether `feature` is active on this configuration (`false` for all `v1` configs).
    #[must_use]
    pub fn is_v2_feature_enabled(&self, feature: V2Feature) -> bool {
        self.v2.as_ref().is_some_and(|v2| v2.is_enabled(feature))
    }

    /// Bitmask of active v2 features (`0` for all `v1` configs).
    #[must_use]
    pub fn v2_feature_bitmask(&self) -> u64 {
        self.v2.as_ref().map_or(0, V2Config::feature_bitmask)
    }

    /// Effective pure-scientific 4-aligned ABI for `field-ecology-v3*` models,
    /// or `None` on `v1*`/`v2*` models.
    #[must_use]
    pub fn v3_abi(&self) -> Option<V3Abi> {
        self.v3.as_ref().map(V3Config::abi)
    }

    /// Whether `feature` is active on a `field-ecology-v3*` configuration.
    #[must_use]
    pub fn is_v3_feature_enabled(&self, feature: V3Feature) -> bool {
        self.v3.as_ref().is_some_and(|v3| v3.is_enabled(feature))
    }

    /// Bitmask of active v3 features (`0` for all `v1`/`v2` configs).
    #[must_use]
    pub fn v3_feature_bitmask(&self) -> u64 {
        self.v3.as_ref().map_or(0, V3Config::feature_bitmask)
    }

    /// Effective 16-aligned pure-scientific ABI for `field-ecology-v4*` models,
    /// or `None` on `v1*`/`v2*`/`v3*` models.
    #[must_use]
    pub fn v4_abi(&self) -> Option<V4Abi> {
        self.v4.as_ref().map(V4Config::abi)
    }

    /// Whether `feature` is active on a `field-ecology-v4*` configuration.
    #[must_use]
    pub fn is_v4_feature_enabled(&self, feature: V4Feature) -> bool {
        self.v4.as_ref().is_some_and(|v4| v4.is_enabled(feature))
    }

    /// Bitmask of active v4 features (`0` for all `v1`/`v2`/`v3` configs).
    #[must_use]
    pub fn v4_feature_bitmask(&self) -> u64 {
        self.v4.as_ref().map_or(0, V4Config::feature_bitmask)
    }

    /// Effective 4-aligned pure-scientific ABI for `field-ecology-v5*` models,
    /// or `None` on earlier models.
    #[must_use]
    pub fn v5_abi(&self) -> Option<V5Abi> {
        self.v5.as_ref().map(V5Config::abi)
    }

    /// Whether `feature` is active on a `field-ecology-v5*` configuration.
    #[must_use]
    pub fn is_v5_feature_enabled(&self, feature: V5Feature) -> bool {
        self.v5.as_ref().is_some_and(|v5| v5.is_enabled(feature))
    }

    /// Bitmask of active v5 features (`0` for all earlier configs).
    #[must_use]
    pub fn v5_feature_bitmask(&self) -> u64 {
        self.v5.as_ref().map_or(0, V5Config::feature_bitmask)
    }

    /// Effective 4-aligned pure-scientific ABI for `field-ecology-v6*` models.
    #[must_use]
    pub fn v6_abi(&self) -> Option<V6Abi> {
        self.v6.as_ref().map(V6Config::abi)
    }

    /// Whether `feature` is active on a `field-ecology-v6*` configuration.
    #[must_use]
    pub fn is_v6_feature_enabled(&self, feature: V6Feature) -> bool {
        self.v6.as_ref().is_some_and(|v6| v6.is_enabled(feature))
    }

    /// Bitmask of active v6 features (`0` for all earlier configs).
    #[must_use]
    pub fn v6_feature_bitmask(&self) -> u64 {
        self.v6.as_ref().map_or(0, V6Config::feature_bitmask)
    }

    /// Effective 4-aligned pure-scientific ABI for `field-ecology-v7*` models.
    #[must_use]
    pub fn v7_abi(&self) -> Option<V7Abi> {
        self.v7.as_ref().map(V7Config::abi)
    }

    /// Whether `feature` is active on a `field-ecology-v7*` configuration.
    #[must_use]
    pub fn is_v7_feature_enabled(&self, feature: V7Feature) -> bool {
        self.v7.as_ref().is_some_and(|v7| v7.is_enabled(feature))
    }

    /// Bitmask of active v7 features (`0` for all earlier configs).
    #[must_use]
    pub fn v7_feature_bitmask(&self) -> u64 {
        self.v7.as_ref().map_or(0, V7Config::feature_bitmask)
    }
}

/// `[world]` (plan §4.1–§4.5). Units and bounds: [`crate::schema`].
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct WorldConfig {
    pub width: f64,
    pub height: f64,
    pub grid_width: u32,
    pub grid_height: u32,
    pub boundary: String,
    pub moment_channels: u32,
    pub field_dtype: String,
    pub tick_numerator: u32,
    pub tick_denominator: u32,
    pub transport_scheme: String,
    pub diffusion: f64,
    pub decay_per_second: f64,
    pub stability_policy: String,
    pub exchange_kernel: String,
    #[serde(default)]
    pub exchange_radius_world_units: Option<f64>,
    pub tiny_energy_policy: String,
    pub tiny_energy_threshold: f64,
}

/// `[population]` (plan §7, A.3 item 1).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct PopulationConfig {
    pub initial_count: u32,
    pub maximum_count: u32,
    pub initial_energy: f64,
    pub initial_velocity: String,
    pub initial_positions: String,
    pub capacity_policy: String,
    pub automatic_reseed: bool,
}

/// `[field_initialization]` (plan §4.2).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct FieldInitializationConfig {
    pub energy_per_cell: f64,
    pub composition: String,
}

/// `[sources]` (plan §4.5, A.3 items 7–9).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct SourcesConfig {
    pub count: u32,
    pub power_per_source: f64,
    pub sigma_world_units: f64,
    pub spatial_normalization: String,
    pub kernel: String,
    pub kernel_cutoff_sigma: f64,
    pub chemical_directions: String,
    pub chemical_direction_policy: String,
    pub path: String,
    pub path_speed: f64,
    pub path_direction_interval_seconds: f64,
}

/// `[chemistry]` (plan §5.3–§5.4).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct ChemistryConfig {
    pub family: String,
    pub heritable_traits: Vec<String>,
    pub maximum_efficiency: f64,
    pub affinity_norm_limit: f64,
    pub affinity_gain: f64,
    pub discrimination_threshold: f64,
    pub uptake_capacity_per_second: f64,
    pub uptake_half_saturation_density: f64,
    pub toxicity_sensitivity: f64,
    pub chemistry_evaluation: String,
    pub motion_response_norm_limit: f64,
    pub maximum_acceleration: f64,
    pub drag_per_second: f64,
    pub maximum_speed: f64,
}

/// `[sensors]` (plan §6.1, A.1).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct SensorsConfig {
    pub schema: String,
    pub normalization: String,
    pub energy_density_scale: f64,
    pub gradient_length_scale_world_units: f64,
    pub composition_energy_floor_density: f64,
    pub internal_energy_scale: f64,
    pub age_scale_seconds: f64,
    pub velocity_scale: f64,
    pub energy_change_scale_per_second: f64,
    pub initial_scale_world_units: f64,
    pub minimum_scale_world_units: f64,
    pub maximum_scale_world_units: f64,
    pub pyramid_filter: String,
    pub pyramid_scale_blend: String,
}

/// `[controller]` (plan §6.2–§6.6).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct ControllerConfig {
    pub family: String,
    #[serde(default)]
    pub recurrent_state_width: Option<u32>,
    pub input_width: u32,
    pub hidden_widths: Vec<u32>,
    pub output_width: u32,
    pub hidden_activation: String,
    pub output_activation: String,
    pub canonical_weight_dtype: String,
    pub accumulation_dtype: String,
    pub evaluation_interval_ticks: u32,
    pub phase_policy: String,
    pub autograd: bool,
    pub initializer: String,
    pub maximum_absolute_parameter: f64,
}

/// `[architecture_mutation]` (plan §6.4, A.3 items 4–6).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct ArchitectureMutationConfig {
    pub enabled: bool,
    pub catalog: String,
    pub maximum_parameters: u64,
    pub probability_per_birth: f64,
    pub inheritance_map: String,
    pub depth_change_map: String,
    pub target_selection: String,
}

/// `[mutation]` (plan §7.3, A.3 items 3–4).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct MutationConfig {
    pub rng: String,
    pub weight_probability: f64,
    pub weight_standard_deviation: f64,
    pub replacement_probability: f64,
    pub chemistry_standard_deviation: f64,
    pub sensing_log_scale_standard_deviation: f64,
    pub reject_effective_noop: bool,
    pub maximum_candidate_proposals_per_birth: u32,
    pub exhausted_proposals_policy: String,
    pub meta_evolution: bool,
}

/// `[costs]` (plan §5.6, A.1).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct CostsConfig {
    pub basal_energy_per_second: f64,
    pub sensor_energy_per_second_at_unit_scale: f64,
    pub sensor_unit_scale_world_units: f64,
    pub sensor_scale_cost_exponent: f64,
    pub neural_energy_per_parameter_evaluation: f64,
    pub motion_energy_per_speed_squared_second: f64,
    pub birth_energy: f64,
}

/// `[emission]` (plan §5.5, A.1).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct EmissionConfig {
    pub gate_threshold: f64,
    pub maximum_fractional_rate_per_second: f64,
    pub transfer_efficiency: f64,
    pub direction_zero_threshold: f64,
    pub zero_direction_policy: String,
    pub position: String,
    pub visibility: String,
}

/// `[reproduction]` (plan §7.4).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct ReproductionConfig {
    pub maximum_attempt_rate_per_second: f64,
    pub minimum_parent_energy_before_attempt: f64,
    pub minimum_child_energy: f64,
    pub minimum_parent_energy_after_split: f64,
    pub minimum_child_fraction: f64,
    pub maximum_child_fraction: f64,
    pub cooldown_seconds: f64,
    pub child_position_offset_radius: f64,
    pub newborn_activation: String,
}

/// `[death]` (plan §7.6).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct DeathConfig {
    pub residual_energy_recycle_fraction: f64,
    pub corpse_direction: String,
    pub numerical_fault_policy: String,
}

/// `[execution]` (plan §7.5, §12, §16).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct ExecutionConfig {
    pub backend: String,
    pub determinism: String,
    pub math_mode: String,
    pub cpu_workers: u32,
    pub command_queue_capacity: u32,
    pub control_queue_capacity: u32,
    pub command_durability: String,
    pub render_queue_capacity: u32,
    pub maximum_logical_genome_bytes: u64,
    pub maximum_allocated_genome_bytes: u64,
    pub maximum_total_bytes: u64,
    pub checkpoint_retained_bytes: u64,
    pub observer_pressure_policy: String,
}

/// `[presentation]` (plan §13).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct PresentationConfig {
    pub engine: String,
    pub width: u32,
    pub height: u32,
    pub frames_per_second: u32,
    pub color_mapping: String,
    pub background: String,
    pub point_radius_pixels: f64,
    pub bloom_enabled: bool,
    pub bloom_strength: f64,
    pub trails_enabled: bool,
    pub interpolation: String,
    pub show_clock_telemetry: bool,
}

/// `[recording]` (plan §13.8).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct RecordingConfig {
    pub enabled: bool,
    pub clock: String,
    pub include_provenance: bool,
}

/// `[persistence]` (plan §16).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    missing_docs,
    reason = "fields mirror Appendix A; units and bounds live in crate::schema"
)]
pub struct PersistenceConfig {
    pub catalog: String,
    pub checkpoint_mode: String,
    pub checkpoint_interval_simulation_seconds: f64,
    pub retain_recent_checkpoints: u32,
    pub preserve_pinned_discoveries: bool,
    pub metrics_interval_ticks: u32,
}
