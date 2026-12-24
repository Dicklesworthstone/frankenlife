//! Configuration validation (plan A.2).
//!
//! A syntactically valid file is not yet a valid run. [`validate`] first
//! applies each key's generic rule from [`crate::schema`]: finiteness, bound,
//! TOML-representable integer, registry role and text format. Then it
//! applies the cross-key rules A.2 names: channel counts, sensor and action
//! widths, catalog depth and parameter cap, pyramid levels and grid
//! divisibility, source support, tick alignment, birth viability, impossible
//! strict mutation, memory quotas, and features outside the model. It
//! reports every issue, not just the first. On success the
//! [`ValidationReport`] records the derived quantities A.2 asks for,
//! including the default network's parameter count and the worst admitted
//! live allocation.

use crate::canonical::{Sha256Digest, canonical_toml};
use crate::clock::{TickSpan, TimeStep};
use crate::config::{CONFIG_SCHEMA, RunConfig};
use crate::error::{ConfigIssue, CoreError};
use crate::model::{
    ACTION_WIDTH, FIELD_ECOLOGY_V1_CONTACT, FIELD_ECOLOGY_V1_CONTACT_CHEMISTRY_ONLY,
    FIELD_ECOLOGY_V1_CONTACT_FRESH_OFFSPRING, FIELD_ECOLOGY_V1_CONTACT_INHIBITION,
    FIELD_ECOLOGY_V1_CONTACT_INHIBITION_CHEMISTRY_ONLY,
    FIELD_ECOLOGY_V1_CONTACT_INHIBITION_FRESH_OFFSPRING, FIELD_ECOLOGY_V1_CONTACT_SORTING,
    FIELD_ECOLOGY_V1_CONTACT_SORTING_CHEMISTRY_ONLY,
    FIELD_ECOLOGY_V1_CONTACT_SORTING_FRESH_OFFSPRING, FIELD_ECOLOGY_V2_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V3_FIXED_CONTROLLER, FIELD_ECOLOGY_V4_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V5_FIXED_CONTROLLER, FIELD_ECOLOGY_V6_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V7_FIXED_CONTROLLER, INTRINSIC_INPUTS, MAXIMUM_CONTACT_SWEEPS,
    MAXIMUM_HIDDEN_LAYERS, MAXIMUM_RECURRENT_STATE_WIDTH, MOMENT_CHANNELS, SENSOR_WIDTH,
    V3_ACTION_WIDTH, V3_MOMENT_CHANNELS, V3_OBSERVATION_WIDTH, V4_ACTION_WIDTH, V4_MOMENT_CHANNELS,
    V4_SENSOR_WIDTH, V5_ACTION_WIDTH, V5_CHEM_CHANNELS, V5_SENSOR_WIDTH, V6_ACTION_WIDTH,
    V6_CHEM_CHANNELS, V6_SENSOR_WIDTH, V7_ACTION_WIDTH, V7_SENSOR_WIDTH, V7_STATE_CHANNELS,
    V8_ACTION_WIDTH, V8_CHANNELS, V8_GENOME_LENGTH, V8_SENSOR_WIDTH, dense_parameter_count,
    genome_bank_bytes, is_v2_model, is_v3_model, is_v4_model, is_v5_model, is_v6_model,
    is_v7_model, is_v8_model, skip_recurrent_parameter_count, v4_brain_parameter_count,
    v5_brain_parameter_count, v6_brain_parameter_count, v7_brain_parameter_count,
};
use crate::registry::{self, REGISTRY};
use crate::schema::{self, FloatBound, IntBound, Kind, Value};
use crate::v2::{self, FeatureOverride, V2Abi, V2Feature};
use crate::v3::{self, V3Abi, V3Feature};
use crate::v4::{self, V4Abi, V4Feature};
use crate::v5::{self, V5Abi, V5Feature};
use crate::v6::{self, V6Abi, V6Feature};
use crate::v7::{self, V7Abi, V7Feature};
use crate::v8;

/// Quantities derived while validating (plan A.2).
#[derive(Debug, Clone, PartialEq)]
pub struct ValidationReport {
    /// The scientific timestep in lowest terms.
    pub timestep: TimeStep,
    /// Field cell width `h_x`, in world length.
    pub cell_width: f64,
    /// Field cell height `h_y`, in world length.
    pub cell_height: f64,
    /// The coarsest sensor pyramid level needed for the maximum sensing
    /// scale; both grid dimensions are divisible by `2^pyramid_levels`.
    pub pyramid_levels: u32,
    /// Reproduction cooldown, `ceil(cooldown_seconds / Δt)` (§7.4).
    pub cooldown_ticks: TickSpan,
    /// Source path segment length, exactly `T / Δt` (A.3 item 8).
    pub source_segment_ticks: TickSpan,
    /// Checkpoint interval, `ceil(seconds / Δt)`.
    pub checkpoint_interval_ticks: TickSpan,
    /// Parameters (weights and biases) of the configured default network.
    pub default_parameter_count: u64,
    /// Logical genome bytes of the initial population.
    pub initial_genome_bytes: u64,
    /// Logical genome bytes with every admitted organism on the default
    /// topology.
    pub default_genome_bytes_at_maximum: u64,
    /// Logical genome bytes with every admitted organism at the parameter
    /// cap: the worst admitted live allocation.
    pub parameter_cap_genome_bytes_at_maximum: u64,
    /// Whether the worst admitted allocation fits the logical genome quota.
    /// When false, the quota and not the population ceiling binds: births
    /// beyond it pause or are refused by admission (§7.5), not by this
    /// validator.
    pub worst_case_fits_logical_quota: bool,
}

/// A configuration that passed [`validate`]. Only this type can be
/// serialized canonically or hashed.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedConfig {
    config: RunConfig,
    report: ValidationReport,
}

impl ValidatedConfig {
    /// Parse and validate TOML.
    ///
    /// # Errors
    /// [`CoreError::InvalidConfig`] listing every issue found.
    pub fn from_toml(text: &str) -> Result<Self, CoreError> {
        validate(RunConfig::from_toml(text)?)
    }

    /// Parse TOML, apply founding `field-ecology-v2*` feature overrides in
    /// order, and validate the resulting configuration (V2-01).
    ///
    /// # Errors
    /// [`CoreError::InvalidConfig`] for malformed TOML, overrides passed on a
    /// `field-ecology-v1*` model, unknown feature slugs/aliases, or any
    /// validation issue.
    pub fn from_toml_with_overrides(
        text: &str,
        overrides: &[FeatureOverride],
    ) -> Result<Self, CoreError> {
        let mut config = RunConfig::from_toml(text)?;
        v2::apply_feature_overrides(&mut config, overrides)?;
        validate(config)
    }

    /// Enabled scientific `field-ecology-v2` feature slugs, sorted; `None` for
    /// `field-ecology-v1*` configurations.
    #[must_use]
    pub fn enabled_v2_features(&self) -> Option<Vec<&'static str>> {
        self.config.v2.as_ref().map(|v2| {
            let mut slugs: Vec<&'static str> = V2Feature::ALL
                .into_iter()
                .filter(|&feature| {
                    feature.scope() == crate::schema::Scope::Model && v2.is_enabled(feature)
                })
                .map(V2Feature::slug)
                .collect();
            slugs.sort_unstable();
            slugs
        })
    }

    /// The validated configuration.
    #[must_use]
    pub fn config(&self) -> &RunConfig {
        &self.config
    }

    /// The derived quantities.
    #[must_use]
    pub fn report(&self) -> &ValidationReport {
        &self.report
    }

    /// The canonical TOML: every key in schema order, floats in shortest
    /// round-trip form, `-0.0` written as `0.0`.
    #[must_use]
    pub fn canonical_toml(&self) -> String {
        canonical_toml(&self.config)
    }

    /// SHA-256 of the canonical TOML: the run manifest's configuration hash
    /// (plan B.1).
    #[must_use]
    pub fn config_hash(&self) -> Sha256Digest {
        Sha256Digest::of(self.canonical_toml().as_bytes())
    }

    /// Effective pure-scientific controller and field ABI widths.
    #[must_use]
    pub fn v2_abi(&self) -> V2Abi {
        self.config.v2_abi()
    }

    /// Whether this configuration satisfies `INV-08` (purely field-mediated interaction).
    #[must_use]
    pub fn inv08_pure_field(&self) -> bool {
        self.config.inv08_pure_field()
    }

    /// Whether `feature` is active on this configuration (`false` on all `v1` models).
    #[must_use]
    pub fn is_v2_feature_enabled(&self, feature: V2Feature) -> bool {
        self.config.is_v2_feature_enabled(feature)
    }

    /// Bitmask of active v2 features (`0` on all `v1` models).
    #[must_use]
    pub fn v2_feature_bitmask(&self) -> u64 {
        self.config.v2_feature_bitmask()
    }

    /// Effective 4-aligned pure-scientific ABI for `field-ecology-v3*` models.
    #[must_use]
    pub fn v3_abi(&self) -> Option<V3Abi> {
        self.config.v3_abi()
    }

    /// Whether `feature` is active on a `field-ecology-v3*` configuration.
    #[must_use]
    pub fn is_v3_feature_enabled(&self, feature: V3Feature) -> bool {
        self.config.is_v3_feature_enabled(feature)
    }

    /// Bitmask of active v3 features (`0` on all `v1`/`v2` models).
    #[must_use]
    pub fn v3_feature_bitmask(&self) -> u64 {
        self.config.v3_feature_bitmask()
    }

    /// Effective 16-aligned pure-scientific ABI for `field-ecology-v4*` models.
    #[must_use]
    pub fn v4_abi(&self) -> Option<V4Abi> {
        self.config.v4_abi()
    }

    /// Whether `feature` is active on a `field-ecology-v4*` configuration.
    #[must_use]
    pub fn is_v4_feature_enabled(&self, feature: V4Feature) -> bool {
        self.config.is_v4_feature_enabled(feature)
    }

    /// Bitmask of active v4 features (`0` on all `v1`/`v2`/`v3` models).
    #[must_use]
    pub fn v4_feature_bitmask(&self) -> u64 {
        self.config.v4_feature_bitmask()
    }

    /// Effective 4-aligned pure-scientific ABI for `field-ecology-v5*` models.
    #[must_use]
    pub fn v5_abi(&self) -> Option<V5Abi> {
        self.config.v5_abi()
    }

    /// Whether `feature` is active on a `field-ecology-v5*` configuration.
    #[must_use]
    pub fn is_v5_feature_enabled(&self, feature: V5Feature) -> bool {
        self.config.is_v5_feature_enabled(feature)
    }

    /// Bitmask of active v5 features (`0` on earlier models).
    #[must_use]
    pub fn v5_feature_bitmask(&self) -> u64 {
        self.config.v5_feature_bitmask()
    }

    /// Effective 4-aligned pure-scientific ABI for `field-ecology-v6*` models.
    #[must_use]
    pub fn v6_abi(&self) -> Option<V6Abi> {
        self.config.v6_abi()
    }

    /// Whether `feature` is active on a `field-ecology-v6*` configuration.
    #[must_use]
    pub fn is_v6_feature_enabled(&self, feature: V6Feature) -> bool {
        self.config.is_v6_feature_enabled(feature)
    }

    /// Bitmask of active v6 features (`0` on earlier models).
    #[must_use]
    pub fn v6_feature_bitmask(&self) -> u64 {
        self.config.v6_feature_bitmask()
    }

    /// Effective 4-aligned pure-scientific ABI for `field-ecology-v7*` models.
    #[must_use]
    pub fn v7_abi(&self) -> Option<V7Abi> {
        self.config.v7_abi()
    }

    /// Whether `feature` is active on a `field-ecology-v7*` configuration.
    #[must_use]
    pub fn is_v7_feature_enabled(&self, feature: V7Feature) -> bool {
        self.config.is_v7_feature_enabled(feature)
    }

    /// Bitmask of active v7 features (`0` on earlier models).
    #[must_use]
    pub fn v7_feature_bitmask(&self) -> u64 {
        self.config.v7_feature_bitmask()
    }
}

#[derive(Default)]
struct Issues(Vec<ConfigIssue>);

impl Issues {
    fn add(&mut self, path: impl Into<String>, problem: impl Into<String>) {
        self.0.push(ConfigIssue {
            path: path.into(),
            problem: problem.into(),
        });
    }
}

const TOML_MAX_INTEGER: u64 = i64::MAX.unsigned_abs();

fn check_generic(config: &RunConfig, issues: &mut Issues) {
    for field in schema::fields(config) {
        let path = field.path();
        match (field.kind, field.value) {
            (Kind::Float(_, bound), Value::Float(value)) => {
                if !value.is_finite() {
                    issues.add(path, format!("must be finite, got {value:?}"));
                    continue;
                }
                let (ok, rule) = match bound {
                    FloatBound::Finite => (true, ""),
                    FloatBound::NonNegative => (value >= 0.0, "must be >= 0"),
                    FloatBound::Positive => (value > 0.0, "must be > 0"),
                    FloatBound::UnitClosed => ((0.0..=1.0).contains(&value), "must be in [0, 1]"),
                    FloatBound::UnitPositive => (value > 0.0 && value <= 1.0, "must be in (0, 1]"),
                };
                if !ok {
                    issues.add(path, format!("{rule}, got {value:?}"));
                }
            }
            (Kind::Int(_, bound), Value::Int(value)) => {
                if value > TOML_MAX_INTEGER {
                    issues.add(path, format!("{value} exceeds the TOML integer range"));
                } else if bound == IntBound::AtLeastOne && value == 0 {
                    issues.add(path, "must be at least 1, got 0");
                } else if bound == IntBound::AtLeastTwo && value < 2 {
                    issues.add(path, format!("must be at least 2, got {value}"));
                }
            }
            (Kind::Name(role), Value::Str(name)) => {
                check_name(role, name, &path, issues);
            }
            (Kind::NameList(role), Value::StrList(names)) => {
                for (index, name) in names.iter().enumerate() {
                    check_name(role, name, &path, issues);
                    if names[..index].contains(name) {
                        issues.add(path.clone(), format!("lists `{name}` twice"));
                    }
                }
            }
            (Kind::IntList(_), Value::IntList(values)) => {
                if values.contains(&0) {
                    issues.add(path, "widths must be at least 1");
                }
            }
            (Kind::Text, Value::Str(text)) => check_text(&path, text, issues),
            _ => {}
        }
    }
}

fn check_name(role: registry::Role, name: &str, path: &str, issues: &mut Issues) {
    if registry::lookup(role, name).is_ok() {
        return;
    }
    let elsewhere: Vec<&str> = REGISTRY
        .iter()
        .filter(|entry| entry.name == name)
        .map(|entry| entry.role.key())
        .collect();
    if elsewhere.is_empty() {
        issues.add(
            path,
            format!("`{name}` is not a registered algorithm or policy"),
        );
    } else {
        issues.add(
            path,
            format!(
                "`{name}` is registered only for {}, not this key",
                elsewhere.join(", ")
            ),
        );
    }
}

fn check_text(path: &str, text: &str, issues: &mut Issues) {
    match path {
        "schema" => {
            if text != CONFIG_SCHEMA {
                issues.add(path, format!("expected `{CONFIG_SCHEMA}`, found `{text}`"));
            }
        }
        "name" => {
            let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-');
            if text.is_empty() || text.len() > 64 || !text.chars().all(allowed) {
                issues.add(path, "must be 1-64 characters of [A-Za-z0-9._-]");
            }
        }
        "presentation.background" => {
            let hex = text.strip_prefix('#').unwrap_or("");
            let lower_hex = |c: char| c.is_ascii_digit() || ('a'..='f').contains(&c);
            if hex.len() != 6 || !hex.chars().all(lower_hex) {
                issues.add(
                    path,
                    format!("must be `#rrggbb` in lowercase hex, got `{text}`"),
                );
            }
        }
        p if p.starts_with("v2.") => {
            if let Some(problem) = v2::validate_v2_text(p, text) {
                issues.add(path, problem);
            }
        }
        p if p.starts_with("v3.") => {
            if let Some(problem) = v3::validate_v3_text(p, text) {
                issues.add(path, problem);
            }
        }
        p if p.starts_with("v4.") => {
            if let Some(problem) = v4::validate_v4_text(p, text) {
                issues.add(path, problem);
            }
        }
        p if p.starts_with("v5.") => {
            if let Some(problem) = v5::validate_v5_text(p, text) {
                issues.add(path, problem);
            }
        }
        p if p.starts_with("v6.") => {
            if let Some(problem) = v6::validate_v6_text(p, text) {
                issues.add(path, problem);
            }
        }
        p if p.starts_with("v7.") => {
            if let Some(problem) = v7::validate_v7_text(p, text) {
                issues.add(path, problem);
            }
        }
        p if p.starts_with("v8.") => {
            if let Some(problem) = v8::validate_v8_text(p, text) {
                issues.add(path, problem);
            }
        }
        _ => issues.add(path, "has no text format rule"),
    }
}

/// Validate `config` against plan A.2.
///
/// # Errors
/// [`CoreError::InvalidConfig`] listing every issue found.
pub fn validate(mut config: RunConfig) -> Result<ValidatedConfig, CoreError> {
    let mut issues = Issues::default();
    v2::prepare_v2(&mut config, &mut issues.0);
    v3::prepare_v3(&mut config, &mut issues.0);
    v4::prepare_v4(&mut config, &mut issues.0);
    check_generic(&config, &mut issues);
    check_contact(&config, &mut issues);
    check_exchange(&config, &mut issues);
    check_controller(&config, &mut issues);
    v2::validate_v2(&config, &mut issues.0);
    v3::validate_v3(&config, &mut issues.0);
    v4::validate_v4(&config, &mut issues.0);
    v5::validate_v5(&config, &mut issues.0);
    v6::validate_v6(&config, &mut issues.0);
    v7::validate_v7(&config, &mut issues.0);
    v8::validate_v8(&config, &mut issues.0);
    let report = check_model(&config, &mut issues);
    match report {
        Some(report) if issues.0.is_empty() => Ok(ValidatedConfig { config, report }),
        _ => {
            if issues.0.is_empty() {
                issues.add("config", "derived quantities could not be computed");
            }
            Err(CoreError::InvalidConfig(issues.0))
        }
    }
}

/// `[contact]` belongs to the contact models, which need it (plan §5.4), and
/// adhesion begins where bodies touch. `sweeps` and `inhibition` belong to
/// the contact-inhibition models, and `repulsion` to the contact-sorting
/// models, which need them. On `field-ecology-v2*` models, `[contact]` and
/// its relaxation fields are optional (contact-dependent v2 features enforce
/// its presence in `v2::validate_v2`).
fn check_contact(config: &RunConfig, issues: &mut Issues) {
    let model = config.model.as_str();
    if is_v3_model(model)
        || is_v4_model(model)
        || is_v5_model(model)
        || is_v6_model(model)
        || is_v7_model(model)
        || is_v8_model(model)
    {
        // `v3`..`v8` validators refuse legacy `[contact]` explicitly.
        return;
    }
    if is_v2_model(model) {
        if let Some(contact) = &config.contact {
            if let Some(sweeps) = contact.sweeps
                && sweeps > MAXIMUM_CONTACT_SWEEPS
            {
                issues.add(
                    "contact.sweeps",
                    format!("must be <= {MAXIMUM_CONTACT_SWEEPS}, got {sweeps}"),
                );
            }
            if contact.adhesion_range < 1.0 {
                issues.add(
                    "contact.adhesion_range",
                    format!(
                        "must be >= 1, got {}: adhesion reaches from touching outwards",
                        contact.adhesion_range
                    ),
                );
            }
        }
        return;
    }
    let inhibiting = [
        FIELD_ECOLOGY_V1_CONTACT_INHIBITION,
        FIELD_ECOLOGY_V1_CONTACT_INHIBITION_CHEMISTRY_ONLY,
        FIELD_ECOLOGY_V1_CONTACT_INHIBITION_FRESH_OFFSPRING,
    ]
    .contains(&model);
    let sorting = [
        FIELD_ECOLOGY_V1_CONTACT_SORTING,
        FIELD_ECOLOGY_V1_CONTACT_SORTING_CHEMISTRY_ONLY,
        FIELD_ECOLOGY_V1_CONTACT_SORTING_FRESH_OFFSPRING,
    ]
    .contains(&model);
    let contact_model = inhibiting
        || sorting
        || [
            FIELD_ECOLOGY_V1_CONTACT,
            FIELD_ECOLOGY_V1_CONTACT_CHEMISTRY_ONLY,
            FIELD_ECOLOGY_V1_CONTACT_FRESH_OFFSPRING,
        ]
        .contains(&model);
    if let Some(contact) = &config.contact {
        match (contact.sweeps, inhibiting) {
            (None, true) => issues.add(
                "contact.sweeps",
                format!("{model} needs [contact] sweeps: its relaxation sweeps per tick"),
            ),
            (Some(_), false) if contact_model => issues.add(
                "contact.sweeps",
                format!(
                    "{model} relaxes once per tick; sweeps belongs to a contact-inhibition model"
                ),
            ),
            (Some(sweeps), true) if sweeps > MAXIMUM_CONTACT_SWEEPS => issues.add(
                "contact.sweeps",
                format!("must be <= {MAXIMUM_CONTACT_SWEEPS}, got {sweeps}"),
            ),
            _ => {}
        }
        match (contact.inhibition, inhibiting) {
            (None, true) => issues.add(
                "contact.inhibition",
                format!(
                    "{model} needs [contact] inhibition: the share of a pressing velocity removed"
                ),
            ),
            (Some(_), false) if contact_model => issues.add(
                "contact.inhibition",
                format!(
                    "{model} keeps every velocity; inhibition belongs to a contact-inhibition model"
                ),
            ),
            _ => {}
        }
        match (contact.repulsion, sorting) {
            (None, true) => issues.add(
                "contact.repulsion",
                format!(
                    "{model} needs [contact] repulsion: how strongly unlike chemistry pushes apart"
                ),
            ),
            (Some(_), false) if contact_model => issues.add(
                "contact.repulsion",
                format!("{model} never repels; repulsion belongs to a contact-sorting model"),
            ),
            _ => {}
        }
    }
    match (&config.contact, contact_model) {
        (None, true) => issues.add(
            "contact",
            format!(
                "{} needs a [contact] table: its bodies' diameter and adhesion",
                config.model
            ),
        ),
        (Some(_), false) => issues.add(
            "contact",
            format!("[contact] belongs to a contact model, not {}", config.model),
        ),
        (Some(contact), true) if contact.adhesion_range < 1.0 => issues.add(
            "contact.adhesion_range",
            format!(
                "must be >= 1, got {}: adhesion reaches from touching outwards",
                contact.adhesion_range
            ),
        ),
        _ => {}
    }
}

/// The most cells one fixed-world exchange footprint may span on a grid
/// (FL-053, FL-043: bounds per-organism staging and memory admission).
const MAXIMUM_EXCHANGE_CELLS: u64 = 4_096;

/// `world.exchange_radius_world_units` belongs to `fixed-world-gaussian-v1`
/// (plan §4.3, §11.6; FL-053): it must cover at least one cell spacing so
/// every torus position has non-empty support, stay strictly below half the
/// shorter world side so it never overlaps itself on the torus, and keep its
/// per-organism support within [`MAXIMUM_EXCHANGE_CELLS`].
fn check_exchange(config: &RunConfig, issues: &mut Issues) {
    let world = &config.world;
    match (
        world.exchange_kernel.as_str(),
        world.exchange_radius_world_units,
    ) {
        ("grid-cic-v1", Some(_)) => {
            issues.add(
                "world.exchange_radius_world_units",
                "exchange_radius_world_units belongs to fixed-world-gaussian-v1, not grid-cic-v1",
            );
        }
        ("fixed-world-gaussian-v1", None) => {
            issues.add(
                "world.exchange_radius_world_units",
                "fixed-world-gaussian-v1 needs world.exchange_radius_world_units",
            );
        }
        ("fixed-world-gaussian-v1", Some(radius))
            if radius.is_finite()
                && radius > 0.0
                && world.width.is_finite()
                && world.width > 0.0
                && world.height.is_finite()
                && world.height > 0.0
                && world.grid_width >= 1
                && world.grid_height >= 1 =>
        {
            let hx = world.width / f64::from(world.grid_width);
            let hy = world.height / f64::from(world.grid_height);
            let min_radius = hx.max(hy);
            if radius < min_radius {
                issues.add(
                    "world.exchange_radius_world_units",
                    format!(
                        "must be >= max(h_x, h_y) = {min_radius:e} so every position covers at \
                         least one cell center, got {radius:e}"
                    ),
                );
            }
            let half_world = 0.5 * world.width.min(world.height);
            if radius >= half_world {
                issues.add(
                    "world.exchange_radius_world_units",
                    format!(
                        "must be < half the shorter world side ({half_world:e}) to avoid \
                         self-overlap on the torus, got {radius:e}"
                    ),
                );
            }
            let axis_bound = |cell: f64, cells: u32| -> u64 {
                let raw = (2.0 * radius / cell).floor();
                if !raw.is_finite() || raw < 0.0 {
                    u64::from(cells)
                } else {
                    (raw as u64).saturating_add(2).min(u64::from(cells))
                }
            };
            let max_cells = axis_bound(hx, world.grid_width)
                .saturating_mul(axis_bound(hy, world.grid_height))
                .min(u64::from(world.grid_width).saturating_mul(u64::from(world.grid_height)));
            if max_cells > MAXIMUM_EXCHANGE_CELLS {
                issues.add(
                    "world.exchange_radius_world_units",
                    format!(
                        "footprint spans up to {max_cells} cells on {}x{}, above the \
                         {MAXIMUM_EXCHANGE_CELLS}-cell bound",
                        world.grid_width, world.grid_height
                    ),
                );
            }
        }
        _ => {}
    }
}

/// `controller.recurrent_state_width` and `recurrent-104-36-catalog-v1`
/// belong to `independent-recurrent-mlp-v1` (plan §17.5, §25.2; FL-054).
fn check_controller(config: &RunConfig, issues: &mut Issues) {
    let family = config.controller.family.as_str();
    let catalog = config.architecture_mutation.catalog.as_str();
    match (family, config.controller.recurrent_state_width) {
        ("independent-dense-mlp-v1", Some(_)) => {
            issues.add(
                "controller.recurrent_state_width",
                "recurrent_state_width belongs to independent-recurrent-mlp-v1, not \
                 independent-dense-mlp-v1",
            );
        }
        ("independent-recurrent-mlp-v1", None) => {
            issues.add(
                "controller.recurrent_state_width",
                "independent-recurrent-mlp-v1 needs controller.recurrent_state_width",
            );
        }
        ("independent-recurrent-mlp-v1", Some(width)) if width > MAXIMUM_RECURRENT_STATE_WIDTH => {
            issues.add(
                "controller.recurrent_state_width",
                format!("must be <= {MAXIMUM_RECURRENT_STATE_WIDTH}, got {width}"),
            );
        }
        _ => {}
    }
    match (family, catalog) {
        (
            "independent-dense-mlp-v1",
            "recurrent-104-36-catalog-v1"
            | "skip-recurrent-64-36-catalog-v1"
            | "cellular-28-16-catalog-v4",
        ) => {
            issues.add(
                "architecture_mutation.catalog",
                format!("{catalog} does not belong to independent-dense-mlp-v1"),
            );
        }
        (
            "independent-recurrent-mlp-v1",
            "dense-104-36-catalog-v1"
            | "skip-recurrent-64-36-catalog-v1"
            | "cellular-28-16-catalog-v4",
        ) => {
            issues.add(
                "architecture_mutation.catalog",
                "independent-recurrent-mlp-v1 needs architecture_mutation.catalog = \
                 \"recurrent-104-36-catalog-v1\"",
            );
        }
        ("independent-skip-recurrent-mlp-v1", other)
            if other != "skip-recurrent-64-36-catalog-v1" =>
        {
            issues.add(
                "architecture_mutation.catalog",
                "independent-skip-recurrent-mlp-v1 needs architecture_mutation.catalog = \
                 \"skip-recurrent-64-36-catalog-v1\"",
            );
        }
        ("independent-cellular-recurrent-mlp-v4", other)
            if other != "cellular-28-16-catalog-v4" =>
        {
            issues.add(
                "architecture_mutation.catalog",
                "independent-cellular-recurrent-mlp-v4 needs architecture_mutation.catalog = \
                 \"cellular-28-16-catalog-v4\"",
            );
        }
        _ => {}
    }
    if family == "independent-skip-recurrent-mlp-v1" && !is_v3_model(&config.model) {
        issues.add(
            "controller.family",
            "independent-skip-recurrent-mlp-v1 belongs only to field-ecology-v3* models",
        );
    }
    if family == "independent-cellular-recurrent-mlp-v4" && !is_v4_model(&config.model) {
        issues.add(
            "controller.family",
            "independent-cellular-recurrent-mlp-v4 belongs only to field-ecology-v4* models",
        );
    }
    if family == "independent-cellular-recurrent-mlp-v5" && !is_v5_model(&config.model) {
        issues.add(
            "controller.family",
            "independent-cellular-recurrent-mlp-v5 belongs only to field-ecology-v5* models",
        );
    }
    if family == "independent-protoplasm-mlp-v6" && !is_v6_model(&config.model) {
        issues.add(
            "controller.family",
            "independent-protoplasm-mlp-v6 belongs only to field-ecology-v6* models",
        );
    }
    if family == "independent-excitable-mlp-v7" && !is_v7_model(&config.model) {
        issues.add(
            "controller.family",
            "independent-excitable-mlp-v7 belongs only to field-ecology-v7* models",
        );
    }
    if family == "independent-channel-recurrent-mlp-v8" && !is_v8_model(&config.model) {
        issues.add(
            "controller.family",
            "independent-channel-recurrent-mlp-v8 belongs only to field-ecology-v8* models",
        );
    }
}

/// The cross-key rules. Returns the report when every derived quantity
/// could be computed; issues are recorded either way.
#[expect(
    clippy::too_many_lines,
    reason = "the A.2 rules read best as one ordered checklist"
)]
fn check_model(config: &RunConfig, issues: &mut Issues) -> Option<ValidationReport> {
    let world = &config.world;
    let sensors = &config.sensors;
    let controller = &config.controller;
    let reproduction = &config.reproduction;
    let execution = &config.execution;

    // Channel counts and the fixed sensor/action ABI (§6.1, §6.3, V3-01..V6-01).
    let v3_model = is_v3_model(&config.model);
    let v4_model = is_v4_model(&config.model);
    let v5_model = is_v5_model(&config.model);
    let v6_model = is_v6_model(&config.model);
    let v7_model = is_v7_model(&config.model);
    let default_parameter_count = if is_v8_model(&config.model) {
        for (path, expected, got) in [
            ("world.moment_channels", V8_CHANNELS, world.moment_channels),
            (
                "controller.input_width",
                V8_SENSOR_WIDTH,
                controller.input_width,
            ),
            (
                "controller.output_width",
                V8_ACTION_WIDTH,
                controller.output_width,
            ),
        ] {
            if got != expected {
                issues.add(
                    path,
                    format!("field-ecology-v8 needs {expected}, got {got}"),
                );
            }
        }
        if sensors.schema != "channel-weber-104-v8" {
            issues.add(
                "sensors.schema",
                "field-ecology-v8 requires sensors.schema = \"channel-weber-104-v8\"",
            );
        }
        // The whole genome counts, inherited chemistry included: it is what
        // each organism stores.
        Ok(u64::from(V8_GENOME_LENGTH))
    } else if v7_model {
        if world.moment_channels != V7_STATE_CHANNELS {
            issues.add(
                "world.moment_channels",
                format!(
                    "field-ecology-v7 has {V7_STATE_CHANNELS} scent/state channels, got {}",
                    world.moment_channels
                ),
            );
        }
        if sensors.schema != "equivariant-particle-nca-32-v7"
            && sensors.schema != "excitable-particle-32-v7"
        {
            issues.add(
                "sensors.schema",
                format!(
                    "field-ecology-v7 requires sensors.schema = \"equivariant-particle-nca-32-v7\", got `{}`",
                    sensors.schema
                ),
            );
        }
        if controller.input_width != V7_SENSOR_WIDTH {
            issues.add(
                "controller.input_width",
                format!(
                    "equivariant-particle-nca-32-v7 produces {V7_SENSOR_WIDTH} body-frame inputs, got {}",
                    controller.input_width
                ),
            );
        }
        if controller.output_width != V7_ACTION_WIDTH {
            issues.add(
                "controller.output_width",
                format!(
                    "field-ecology-v7 decodes {V7_ACTION_WIDTH} linear outputs, got {}",
                    controller.output_width
                ),
            );
        }
        let h = controller.hidden_widths.first().copied().unwrap_or(0);
        v7_brain_parameter_count(h)
    } else if v6_model {
        if world.moment_channels != V6_CHEM_CHANNELS {
            issues.add(
                "world.moment_channels",
                format!(
                    "field-ecology-v6 has {V6_CHEM_CHANNELS} chemical morphogen channels, got {}",
                    world.moment_channels
                ),
            );
        }
        if sensors.schema != "protoplasm-multiscale-40-v6" {
            issues.add(
                "sensors.schema",
                format!(
                    "field-ecology-v6 requires sensors.schema = \"protoplasm-multiscale-40-v6\", got `{}`",
                    sensors.schema
                ),
            );
        }
        if controller.input_width != V6_SENSOR_WIDTH {
            issues.add(
                "controller.input_width",
                format!(
                    "protoplasm-multiscale-40-v6 produces {V6_SENSOR_WIDTH} body-frame inputs, got {}",
                    controller.input_width
                ),
            );
        }
        if controller.output_width != V6_ACTION_WIDTH {
            issues.add(
                "controller.output_width",
                format!(
                    "field-ecology-v6 decodes {V6_ACTION_WIDTH} linear outputs, got {}",
                    controller.output_width
                ),
            );
        }
        let h = controller.hidden_widths.first().copied().unwrap_or(0);
        v6_brain_parameter_count(h)
    } else if v5_model {
        if world.moment_channels != V5_CHEM_CHANNELS {
            issues.add(
                "world.moment_channels",
                format!(
                    "field-ecology-v5 has {V5_CHEM_CHANNELS} chemical signal channels, got {}",
                    world.moment_channels
                ),
            );
        }
        if sensors.schema != "multiscale-bond-vision-36-v5" {
            issues.add(
                "sensors.schema",
                format!(
                    "field-ecology-v5 requires sensors.schema = \"multiscale-bond-vision-36-v5\", got `{}`",
                    sensors.schema
                ),
            );
        }
        if controller.input_width != V5_SENSOR_WIDTH {
            issues.add(
                "controller.input_width",
                format!(
                    "multiscale-bond-vision-36-v5 produces {V5_SENSOR_WIDTH} body-frame inputs, got {}",
                    controller.input_width
                ),
            );
        }
        if controller.output_width != V5_ACTION_WIDTH {
            issues.add(
                "controller.output_width",
                format!(
                    "field-ecology-v5 decodes {V5_ACTION_WIDTH} linear outputs, got {}",
                    controller.output_width
                ),
            );
        }
        let h = controller.hidden_widths.first().copied().unwrap_or(0);
        v5_brain_parameter_count(h)
    } else if v4_model {
        if world.moment_channels != V4_MOMENT_CHANNELS {
            issues.add(
                "world.moment_channels",
                format!(
                    "field-ecology-v4 has {V4_MOMENT_CHANNELS} conserved moment channels, got {}",
                    world.moment_channels
                ),
            );
        }
        if sensors.schema != "contact-quadrant-28-v4" {
            issues.add(
                "sensors.schema",
                format!(
                    "field-ecology-v4 requires sensors.schema = \"contact-quadrant-28-v4\", got `{}`",
                    sensors.schema
                ),
            );
        }
        if controller.input_width != V4_SENSOR_WIDTH {
            issues.add(
                "controller.input_width",
                format!(
                    "contact-quadrant-28-v4 produces {V4_SENSOR_WIDTH} body-frame inputs, got {}",
                    controller.input_width
                ),
            );
        }
        if controller.output_width != V4_ACTION_WIDTH {
            issues.add(
                "controller.output_width",
                format!(
                    "field-ecology-v4 decodes {V4_ACTION_WIDTH} linear outputs, got {}",
                    controller.output_width
                ),
            );
        }
        let h = controller.hidden_widths.first().copied().unwrap_or(0);
        v4_brain_parameter_count(h)
    } else if v3_model {
        if world.moment_channels != V3_MOMENT_CHANNELS {
            issues.add(
                "world.moment_channels",
                format!(
                    "field-ecology-v3 has {V3_MOMENT_CHANNELS} conserved moment channels, got {}",
                    world.moment_channels
                ),
            );
        }
        if sensors.schema != "body-frame-multiscale-64-v3" {
            issues.add(
                "sensors.schema",
                format!(
                    "field-ecology-v3 requires sensors.schema = \"body-frame-multiscale-64-v3\", got `{}`",
                    sensors.schema
                ),
            );
        }
        if controller.input_width != V3_OBSERVATION_WIDTH {
            issues.add(
                "controller.input_width",
                format!(
                    "body-frame-multiscale-64-v3 produces {V3_OBSERVATION_WIDTH} observation inputs (+ 8 recurrent = 64), got {}",
                    controller.input_width
                ),
            );
        }
        if controller.output_width != V3_ACTION_WIDTH {
            issues.add(
                "controller.output_width",
                format!(
                    "field-ecology-v3 decodes {V3_ACTION_WIDTH} action outputs (+ 16 recurrent = 52), got {}",
                    controller.output_width
                ),
            );
        }
        let abi = config
            .v3_abi()
            .unwrap_or_else(|| v3::V3Abi::canonical(true));
        let hidden = controller.hidden_widths.first().copied().unwrap_or(0);
        skip_recurrent_parameter_count(
            abi.input_width,
            hidden,
            abi.raw_output_width,
            abi.skip_output_width,
        )
    } else {
        if world.moment_channels != MOMENT_CHANNELS {
            issues.add(
                "world.moment_channels",
                format!(
                    "field-ecology-v1 has {MOMENT_CHANNELS} channels, got {}",
                    world.moment_channels
                ),
            );
        }
        if sensors.schema == "body-frame-multiscale-64-v3" {
            issues.add(
                "sensors.schema",
                "body-frame-multiscale-64-v3 belongs only to field-ecology-v3* models",
            );
        }
        if sensors.schema == "contact-quadrant-28-v4" {
            issues.add(
                "sensors.schema",
                "contact-quadrant-28-v4 belongs only to field-ecology-v4* models",
            );
        }
        if sensors.schema == "multiscale-bond-vision-36-v5" {
            issues.add(
                "sensors.schema",
                "multiscale-bond-vision-36-v5 belongs only to field-ecology-v5* models",
            );
        }
        if sensors.schema == "protoplasm-multiscale-40-v6" {
            issues.add(
                "sensors.schema",
                "protoplasm-multiscale-40-v6 belongs only to field-ecology-v6* models",
            );
        }
        if matches!(
            sensors.schema.as_str(),
            "equivariant-particle-nca-32-v7" | "excitable-particle-32-v7"
        ) {
            issues.add(
                "sensors.schema",
                "equivariant-particle-nca-32-v7 belongs only to field-ecology-v7* models",
            );
        }
        let expected_inputs = u64::from(world.moment_channels)
            .saturating_add(1)
            .saturating_mul(3)
            + u64::from(INTRINSIC_INPUTS);
        if u64::from(controller.input_width) != expected_inputs
            || controller.input_width != SENSOR_WIDTH
        {
            issues.add(
                "controller.input_width",
                format!(
                    "the energy-moment-gradient-104-v1 sensors produce {SENSOR_WIDTH} inputs, got {}",
                    controller.input_width
                ),
            );
        }
        if controller.output_width != ACTION_WIDTH {
            issues.add(
                "controller.output_width",
                format!(
                    "field-ecology-v1 decodes {ACTION_WIDTH} outputs, got {}",
                    controller.output_width
                ),
            );
        }
        if controller.hidden_widths.is_empty()
            || controller.hidden_widths.len() > MAXIMUM_HIDDEN_LAYERS
        {
            issues.add(
                "controller.hidden_widths",
                format!(
                    "the dense catalog admits 1 or 2 hidden layers, got {}",
                    controller.hidden_widths.len()
                ),
            );
        }
        if is_v2_model(&config.model) {
            let abi = config.v2_abi();
            dense_parameter_count(
                abi.input_width,
                &controller.hidden_widths,
                abi.raw_output_width,
            )
        } else {
            let recurrent_width =
                match (controller.family.as_str(), controller.recurrent_state_width) {
                    ("independent-recurrent-mlp-v1", Some(width))
                        if (1..=MAXIMUM_RECURRENT_STATE_WIDTH).contains(&width) =>
                    {
                        width
                    }
                    _ => 0,
                };
            dense_parameter_count(
                controller.input_width.saturating_add(recurrent_width),
                &controller.hidden_widths,
                controller
                    .output_width
                    .saturating_add(recurrent_width.saturating_mul(2)),
            )
        }
    };
    if let Err(error) = &default_parameter_count {
        issues.add("controller.hidden_widths", error.to_string());
    }
    if let Ok(count) = default_parameter_count
        && count > config.architecture_mutation.maximum_parameters
    {
        issues.add(
            "architecture_mutation.maximum_parameters",
            format!(
                "the default network has {count} parameters, above the cap {}",
                config.architecture_mutation.maximum_parameters
            ),
        );
    }

    // Features the model does not have (§7.5, §1).
    if controller.autograd {
        issues.add(
            "controller.autograd",
            "field-ecology-v1 is never trained by gradient",
        );
    }
    if config.mutation.meta_evolution {
        issues.add(
            "mutation.meta_evolution",
            "mutation-rate evolution is not part of field-ecology-v1",
        );
    }
    if config.population.automatic_reseed {
        issues.add(
            "population.automatic_reseed",
            "the baseline never reseeds after extinction (§7.5)",
        );
    }
    // A presentation choice nothing draws yet is refused, not ignored.
    if config.presentation.trails_enabled {
        issues.add(
            "presentation.trails_enabled",
            "trails are not drawn yet (FL-019, §13.5); set false",
        );
    }
    // Nothing records from `[recording]`: the Studio records a session only
    // when asked (`flife-studio --timeline`, FL-023), and every recording
    // carries its provenance (§2.4). So a value that would change either is
    // refused, not ignored.
    if config.recording.enabled {
        issues.add(
            "recording.enabled",
            "nothing records from the configuration; record a Studio session with \
             flife-studio --timeline (FL-023); set false",
        );
    }
    if !config.recording.include_provenance {
        issues.add(
            "recording.include_provenance",
            "every recording carries its provenance (§2.4); set true",
        );
    }
    if config.population.initial_count > config.population.maximum_count {
        issues.add(
            "population.initial_count",
            format!(
                "{} exceeds maximum_count {}",
                config.population.initial_count, config.population.maximum_count
            ),
        );
    }

    // Child fractions and birth viability at the minimum attempt energy (§7.4).
    let low_fraction = reproduction.minimum_child_fraction;
    let high_fraction = reproduction.maximum_child_fraction;
    if !(low_fraction > 0.0 && low_fraction <= high_fraction && high_fraction < 1.0) {
        issues.add(
            "reproduction.minimum_child_fraction",
            format!("need 0 < minimum <= maximum < 1, got [{low_fraction:?}, {high_fraction:?}]"),
        );
    } else {
        let available =
            reproduction.minimum_parent_energy_before_attempt - config.costs.birth_energy;
        let viable = available > 0.0 && {
            let low = low_fraction.max(reproduction.minimum_child_energy / available);
            let high =
                high_fraction.min(1.0 - reproduction.minimum_parent_energy_after_split / available);
            low <= high
        };
        if !viable {
            issues.add(
                "reproduction.minimum_parent_energy_before_attempt",
                "no admitted child fraction leaves both a viable child and a viable parent at the \
                 minimum attempt energy after the birth cost",
            );
        }
    }

    // A strict no-op rule with no mutation source can never produce a child (A.2).
    let mutation = &config.mutation;
    let architecture = &config.architecture_mutation;
    let fixed_controller = config.model == FIELD_ECOLOGY_V2_FIXED_CONTROLLER
        || config.model == FIELD_ECOLOGY_V3_FIXED_CONTROLLER
        || config.model == FIELD_ECOLOGY_V4_FIXED_CONTROLLER
        || config.model == FIELD_ECOLOGY_V5_FIXED_CONTROLLER
        || config.model == FIELD_ECOLOGY_V6_FIXED_CONTROLLER
        || config.model == FIELD_ECOLOGY_V7_FIXED_CONTROLLER;
    let any_v3_controller_mutation = !fixed_controller
        && config.v3.as_ref().is_some_and(|v3| {
            v3.mutation.correlated_std > 0.0
                && (v3.mutation.correlated_neuron_probability > 0.0
                    || v3.mutation.correlated_channel_probability > 0.0
                    || v3.mutation.skip_reflex_probability > 0.0)
        });
    let any_v4_controller_mutation = !fixed_controller
        && config.v4.as_ref().is_some_and(|v4| {
            v4.mutation.weight_std > 0.0
                && (v4.mutation.weight_probability > 0.0 || v4.mutation.ereg_probability > 0.0)
        });
    let any_v5_controller_mutation = !fixed_controller
        && config.v5.as_ref().is_some_and(|v5| {
            v5.mutation.weight_std > 0.0
                && (v5.mutation.somatic_weight_probability > 0.0
                    || v5.mutation.germline_weight_probability > 0.0
                    || v5.mutation.ereg_probability > 0.0)
        });
    let any_v6_controller_mutation = !fixed_controller
        && config.v6.as_ref().is_some_and(|v6| {
            v6.ecology.weight_std > 0.0
                && (v6.ecology.somatic_weight_probability > 0.0
                    || v6.ecology.germline_weight_probability > 0.0)
        });
    let any_controller_mutation = (!fixed_controller
        && ((mutation.weight_probability > 0.0 && mutation.weight_standard_deviation > 0.0)
            || mutation.replacement_probability > 0.0
            || (architecture.enabled && architecture.probability_per_birth > 0.0)))
        || any_v3_controller_mutation
        || any_v4_controller_mutation
        || any_v5_controller_mutation
        || any_v6_controller_mutation;
    let any_v2_trait_mutation = config.v2.as_ref().is_some_and(|v2| {
        (v2.is_enabled(V2Feature::PcpPolarity) && v2.polarity.polarity_mutation_std > 0.0)
            || (v2.is_enabled(V2Feature::Cadherin4d) && v2.contact.cadherin.mutation_std > 0.0)
    });
    let any_v3_trait_mutation = config.v3.as_ref().is_some_and(|v3| {
        v3.mutation.chemistry_mutation_std > 0.0 || v3.mutation.epigenetic_bias_mutation_std > 0.0
    });
    let any_v4_trait_mutation = config
        .v4
        .as_ref()
        .is_some_and(|v4| v4.mutation.trait_std > 0.0);
    let any_v5_trait_mutation = config
        .v5
        .as_ref()
        .is_some_and(|v5| v5.mutation.trait_std > 0.0);
    let any_v6_trait_mutation = config
        .v6
        .as_ref()
        .is_some_and(|v6| v6.ecology.trait_std > 0.0);
    let any_mutation = any_controller_mutation
        || mutation.chemistry_standard_deviation > 0.0
        || mutation.sensing_log_scale_standard_deviation > 0.0
        || any_v2_trait_mutation
        || any_v3_trait_mutation
        || any_v4_trait_mutation
        || any_v5_trait_mutation
        || any_v6_trait_mutation;
    if mutation.reject_effective_noop && !any_mutation {
        issues.add(
            "mutation.reject_effective_noop",
            "every mutation source is zero, so every candidate is a no-op and every birth fails",
        );
    }
    // Strict mutation tries at most eight candidates per attempted birth (§7.3).
    if mutation.maximum_candidate_proposals_per_birth > 8 {
        issues.add(
            "mutation.maximum_candidate_proposals_per_birth",
            "strict mutation tries at most eight candidate proposals per attempted birth (§7.3)",
        );
    }

    // Memory quotas are simultaneous constraints (§7.5, A.2).
    if execution.maximum_logical_genome_bytes > execution.maximum_allocated_genome_bytes {
        issues.add(
            "execution.maximum_logical_genome_bytes",
            "exceeds maximum_allocated_genome_bytes",
        );
    }
    if execution.maximum_allocated_genome_bytes > execution.maximum_total_bytes {
        issues.add(
            "execution.maximum_allocated_genome_bytes",
            "exceeds maximum_total_bytes",
        );
    }
    if execution.checkpoint_retained_bytes > execution.maximum_total_bytes {
        issues.add(
            "execution.checkpoint_retained_bytes",
            "exceeds maximum_total_bytes",
        );
    }

    // Everything below needs a valid timestep and finite geometry.
    let timestep = match TimeStep::new(world.tick_numerator, world.tick_denominator) {
        Ok(step) => step,
        Err(error) => {
            issues.add("world.tick_numerator", error.to_string());
            return None;
        }
    };
    let geometry_ok = [
        world.width,
        world.height,
        sensors.minimum_scale_world_units,
        sensors.initial_scale_world_units,
        sensors.maximum_scale_world_units,
        config.sources.sigma_world_units,
        config.sources.kernel_cutoff_sigma,
    ]
    .iter()
    .all(|value| value.is_finite() && *value > 0.0)
        && world.grid_width > 0
        && world.grid_height > 0;
    if !geometry_ok {
        return None;
    }
    let cell_width = world.width / f64::from(world.grid_width);
    let cell_height = world.height / f64::from(world.grid_height);

    // Sensing scales and pyramid levels (§6.1).
    if !(sensors.minimum_scale_world_units <= sensors.initial_scale_world_units
        && sensors.initial_scale_world_units <= sensors.maximum_scale_world_units)
    {
        issues.add(
            "sensors.initial_scale_world_units",
            "need minimum <= initial <= maximum sensing scale",
        );
    }
    let finest = cell_width.max(cell_height);
    if sensors.minimum_scale_world_units < finest {
        issues.add(
            "sensors.minimum_scale_world_units",
            format!(
                "{:?} is below the finest pyramid level {finest:?}",
                sensors.minimum_scale_world_units
            ),
        );
    }
    let mut pyramid_levels = 0_u32;
    let mut level_scale = finest;
    while level_scale < sensors.maximum_scale_world_units && pyramid_levels < 32 {
        level_scale *= 2.0;
        pyramid_levels += 1;
    }
    let divisor = 1_u64 << pyramid_levels;
    if u64::from(world.grid_width) % divisor != 0 || u64::from(world.grid_height) % divisor != 0 {
        issues.add(
            "world.grid_width",
            format!(
                "the maximum sensing scale needs {pyramid_levels} pyramid levels, so both grid \
                 dimensions must be divisible by {divisor}"
            ),
        );
    }

    // A source's truncated kernel must reach at least one cell center (A.3 item 9).
    let support_radius = config.sources.kernel_cutoff_sigma * config.sources.sigma_world_units;
    let farthest_from_center = (cell_width / 2.0).hypot(cell_height / 2.0);
    if support_radius < farthest_from_center {
        issues.add(
            "sources.kernel_cutoff_sigma",
            format!(
                "support radius {support_radius:?} can miss every cell center (needs >= \
                 {farthest_from_center:?})"
            ),
        );
    }
    if let Some(v2) = config.v2.as_ref()
        && v2.is_enabled(V2Feature::Oases)
        && let Some(sigma_min) = v2.oases.sigma_min_world_units
        && sigma_min.is_finite()
        && sigma_min > 0.0
    {
        let min_radius = config.sources.kernel_cutoff_sigma * sigma_min;
        if min_radius < farthest_from_center {
            issues.add(
                "v2.oases.sigma_min_world_units",
                format!(
                    "minimum oasis support radius {min_radius:?} can miss every cell center \
                     (needs >= {farthest_from_center:?})"
                ),
            );
        }
    }

    // Tick alignment (A.3 item 8, §7.4).
    let ticks = |seconds: f64, path: &str, exact: bool, issues: &mut Issues| {
        let result = if exact {
            timestep.ticks_exact(seconds, "duration")
        } else {
            // Exact conversion uses the f64's binary value, so a decimal
            // such as 0.1 s at Δt = 1/10 lands just past a tick boundary and
            // would round up a whole tick. Refuse that ambiguity.
            let quotient = seconds / timestep.seconds_per_tick();
            let off_boundary = timestep.ticks_exact(seconds, "duration").is_err();
            if off_boundary
                && (quotient - quotient.round()).abs() <= quotient.abs() * 4.0 * f64::EPSILON
            {
                issues.add(
                    path,
                    format!(
                        "{seconds:?} s is within f64 rounding of {} ticks but not exactly on it; \
                         use a tick-aligned duration",
                        quotient.round()
                    ),
                );
                return None;
            }
            timestep.ticks_ceil(seconds, "duration")
        };
        result
            .map_err(|error| issues.add(path, error.to_string()))
            .ok()
    };
    let source_segment_ticks = ticks(
        config.sources.path_direction_interval_seconds,
        "sources.path_direction_interval_seconds",
        true,
        issues,
    );
    let cooldown_ticks = ticks(
        reproduction.cooldown_seconds,
        "reproduction.cooldown_seconds",
        false,
        issues,
    );
    let checkpoint_interval_ticks = ticks(
        config.persistence.checkpoint_interval_simulation_seconds,
        "persistence.checkpoint_interval_simulation_seconds",
        false,
        issues,
    );

    // Logical genome quota: the initial population must fit; report the
    // default-topology and parameter-cap totals at the population ceiling.
    let dtype = &controller.canonical_weight_dtype;
    let Some(dtype_bytes) = registry::dtype_bytes(dtype) else {
        if registry::lookup(registry::Role::WeightDtype, dtype).is_ok() {
            issues.add(
                "controller.canonical_weight_dtype",
                format!("`{dtype}` has no byte size"),
            );
        }
        return None;
    };
    let default_parameter_count = default_parameter_count.ok()?;
    let bank = |organisms: u32, parameters: u64, path: &str, issues: &mut Issues| {
        genome_bank_bytes(u64::from(organisms), parameters, dtype_bytes)
            .map_err(|error| issues.add(path, error.to_string()))
            .ok()
    };
    let initial_genome_bytes = bank(
        config.population.initial_count,
        default_parameter_count,
        "population.initial_count",
        issues,
    )?;
    if initial_genome_bytes > execution.maximum_logical_genome_bytes {
        issues.add(
            "execution.maximum_logical_genome_bytes",
            format!(
                "the initial population needs {initial_genome_bytes} logical genome bytes, above \
                 the quota {}",
                execution.maximum_logical_genome_bytes
            ),
        );
    }
    let default_genome_bytes_at_maximum = bank(
        config.population.maximum_count,
        default_parameter_count,
        "population.maximum_count",
        issues,
    )?;
    let parameter_cap_genome_bytes_at_maximum = bank(
        config.population.maximum_count,
        architecture.maximum_parameters,
        "architecture_mutation.maximum_parameters",
        issues,
    )?;

    Some(ValidationReport {
        timestep,
        cell_width,
        cell_height,
        pyramid_levels,
        cooldown_ticks: cooldown_ticks?,
        source_segment_ticks: source_segment_ticks?,
        checkpoint_interval_ticks: checkpoint_interval_ticks?,
        default_parameter_count,
        initial_genome_bytes,
        default_genome_bytes_at_maximum,
        parameter_cap_genome_bytes_at_maximum,
        worst_case_fits_logical_quota: parameter_cap_genome_bytes_at_maximum
            <= execution.maximum_logical_genome_bytes,
    })
}
