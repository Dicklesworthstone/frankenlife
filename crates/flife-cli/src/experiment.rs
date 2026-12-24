//! Seed ensembles, sweeps and ablations (FL-041; plan §15.3–§15.5, §21.6,
//! Appendix B.1).
//!
//! An experiment is a TOML specification ([`Spec`], schema
//! [`EXPERIMENT_SCHEMA`]): a base configuration, conditions that change it
//! (named [`Ablation`]s, explicit key overrides, ordered intervention
//! protocols, or combinations from a sweep), a control condition,
//! discovery seeds and held-out seeds,
//! and the selection procedure in words. [`experiment`] runs every
//! condition on every discovery seed, then, when the specification has a
//! `[select]` rule, picks one condition from the discovery runs alone and
//! runs it and the control on the held-out seeds; without one, every
//! condition runs on the held-out seeds too.
//!
//! Every run is cataloged when it ends ([`flife_store::ExperimentCatalog`]),
//! whether it reached its tick, died out, paused at a capacity limit or
//! failed, with its result and its run manifest (Appendix B.1), and its
//! records are kept in `runs/`. On continuation the ensemble checks each
//! cataloged records file against its SHA-256 before reusing the run. A
//! verified shard import can restore a missing file without rerunning it.
//! Execution, shard import and report publication hold an exclusive OS writer
//! lease on the experiment directory; read-only catalog access stays available.
//! A worker-local failure cancels unfinished jobs while already completed jobs
//! are still cataloged, provided publication to the catalog itself succeeds.
//!
//! The report ([`Report`], `report.json`) is computed from the catalog
//! alone and holds only scientific content: the same specification gives
//! byte-identical reports on any qualified host, at any worker count, and
//! across an interruption. For each non-control condition and each split
//! it compares the declared [`Experiment::measures`] with the control seed by seed:
//! the mean difference, how many seeds rose, fell or tied, and an exact
//! two-sided sign-flip test over the paired differences (AGENTS.md's
//! "effect e over k of n seeds versus control"). Runs that did not reach
//! their tick are listed and counted, and left out of the paired
//! differences, never silently. Each measure states its basis (§15.2):
//! complete over the run, complete at its end, or sampled from the render
//! epoch at the run's last metrics record. A sampled measure can be
//! undefined (no organism left to clump); its effect names the paired
//! seeds it leaves out.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::io::{BufWriter, Write};
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use asupersync::Cx;
use asupersync::channel::mpsc;
use asupersync::runtime::RuntimeBuilder;
use flife_backend_metal::ControllerChoice;
use flife_core::config::CONFIG_SCHEMA;
use flife_core::ids::{LineageId, SessionId};
use flife_core::memory::bytes_for;
use flife_core::model::is_v2_model;
use flife_core::{
    ConfigIssue, CoreError, FeatureOverride, ModelDescriptor, RunConfig, Sha256Digest,
    Sha256Stream, ValidatedConfig,
};
use flife_engine::{Disposition, FieldCarrier, GraftContents, Intervention, World};
use flife_field::FieldGrid;
use flife_runtime::{CommandBook, Journal};
use flife_store::{CatalogedRun, ChunkStore, CommandJournal, ExperimentCatalog};
use serde::{Deserialize, Serialize};

use crate::commands::CommandState;
use crate::compare::RegionObservation;
use crate::discovery::Disk;
use crate::metrics::Metrics;
use crate::observe::{Survey, Tally};
use crate::persist::{
    CATALOG_FILE, CONFIG_FILE, Persistence, STORE_DIR, ScheduledCommand, StoreDurability,
    on_plain_thread, read_config,
};
use crate::run::{ControllerSummary, Finished, Record, RunOptions, Stop};
use crate::transplant::{
    FoundingTransplant, FoundingTransplantRecord, resolve_founding_transplant,
};
use crate::v2_diagnostics::{self, V2Diagnostics};

mod replica;
mod retained_import;

/// The schema of an experiment specification and of the records
/// `flife experiment` prints.
pub const EXPERIMENT_SCHEMA: &str = "frankenlife.experiment.v1";

/// The schema of an experiment report.
pub const REPORT_SCHEMA: &str = "frankenlife.experiment-report.v1";

/// The schema of a run manifest (Appendix B.1).
pub const MANIFEST_SCHEMA: &str = "frankenlife.run-manifest.v1";

/// The domain tag for deterministic per-job identities (FL-057, plan §20.4).
pub const JOB_IDENTITY_SCHEMA: &str = "frankenlife.experiment-job.v1";

/// The experiment catalog's file in an experiment directory.
pub const EXPERIMENT_CATALOG_FILE: &str = "experiment.sqlite";

/// The report's file in an experiment directory.
pub const REPORT_FILE: &str = "report.json";

/// The directory of the runs' record files.
pub const RUNS_DIR: &str = "runs";

/// Persistent lock inode: ownership is the OS lease, never this file's existence.
const WRITER_LOCK_FILE: &str = "experiment.lock";

/// The most paired seeds the exact sign-flip test enumerates (`2^20`
/// sign assignments). Larger splits report no p-value.
pub const EXACT_TEST_MAX_SEEDS: usize = 20;

/// `discovery`: the seeds a selection may look at.
pub const DISCOVERY: &str = "discovery";

/// `held-out`: the seeds no selection looks at.
pub const HELD_OUT: &str = "held-out";

/// A named ablation: one of §21.6's controls as configuration overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ablation {
    /// Its name in a specification.
    pub name: &'static str,
    /// The question it addresses.
    pub question: &'static str,
    /// The keys it sets, with TOML values.
    pub set: &'static [(&'static str, &'static str)],
}

/// The named ablations a specification may use. Each changes only the
/// rules it names, through validated configuration keys, so every ablated
/// run has its own configuration hash.
pub const ABLATIONS: &[Ablation] = &[
    Ablation {
        name: "no-emission",
        question: "Does field emission matter? (§15.3, H3): an open gate spends \
                   1 - exp(0) = 0 of the emitter's energy, so no emission is paid or deposited",
        set: &[("emission.maximum_fractional_rate_per_second", "0.0")],
    },
    Ablation {
        name: "fixed-topology",
        question: "Does architecture evolution matter? (§15.3, H5): no birth changes topology",
        set: &[("architecture_mutation.enabled", "false")],
    },
    Ablation {
        name: "no-complexity-cost",
        question: "Is network simplification an artifact of the complexity cost? (§6.2, §21.6): \
                   controller evaluations cost nothing",
        set: &[("costs.neural_energy_per_parameter_evaluation", "0.0")],
    },
    Ablation {
        name: "fixed-controller",
        question: "Does controller evolution matter? (§21.6): offspring genomes retain their donor's \
                   controller unchanged; traits still mutate",
        set: &[
            ("mutation.weight_probability", "0.0"),
            ("mutation.replacement_probability", "0.0"),
            ("architecture_mutation.enabled", "false"),
        ],
    },
    Ablation {
        name: "frozen-decisions",
        question: "Do decisions responding to changing inputs matter? (§15.3, H2): each organism \
                   holds its first evaluated raw actions for life; evaluations, costs, recurrent \
                   state and newborn first evaluations continue normally",
        set: &[("model", "\"field-ecology-v1-frozen-decisions\"")],
    },
    Ablation {
        name: "shuffled-decisions",
        question: "Does matching neural decisions to their organism matter? (§15.3, H2): \
                   permute raw action vectors within each tick's due cohort; own recurrent state, \
                   evaluation costs and cadence stay unchanged, as do singleton cohorts",
        set: &[("model", "\"field-ecology-v1-shuffled-decisions\"")],
    },
    Ablation {
        name: "chemistry-only",
        question: "Do neural decisions matter? (§15.3, H2): controllers are evaluated and \
                   charged as before, but actions decode from an all-zero output",
        set: &[("model", "\"field-ecology-v1-chemistry-only\"")],
    },
    Ablation {
        name: "fresh-offspring",
        question: "Does inheritance matter? (§15.3): each newborn gets the genome a founder \
                   would have at its identity, unmutated, instead of its parent's mutated genome",
        set: &[("model", "\"field-ecology-v1-fresh-offspring\"")],
    },
    Ablation {
        name: "shuffled-inheritance",
        question: "Does genomic inheritance along reproductive lineages matter? (§15.3, §21.6): \
                   normally mutated genomes are permuted among each tick's admitted newborns, \
                   preserving the cohort's genomes and birth budgets; singleton cohorts are unchanged",
        set: &[("model", "\"field-ecology-v1-shuffled-inheritance\"")],
    },
];

/// The named ablation called `name`.
///
/// # Errors
/// [`CoreError::UnknownAlgorithm`] for another name.
pub fn ablation(name: &str) -> Result<&'static Ablation, CoreError> {
    ABLATIONS
        .iter()
        .find(|ablation| ablation.name == name)
        .ok_or_else(|| CoreError::UnknownAlgorithm {
            role: "experiment ablation",
            name: name.to_owned(),
        })
}

/// A control must keep the base world's other mechanisms. In particular,
/// replacing a contact model with the pure-field baseline would remove
/// contact along with the mechanism the experiment intended to ablate.
/// Refuse combinations without a registered model rather than silently
/// replacing an existing control or changing the motion law.
fn ablation_set_for_model(
    ablation: &'static Ablation,
    base_model: &str,
) -> Result<&'static [(&'static str, &'static str)], CoreError> {
    Ok(match (ablation.name, base_model) {
        ("chemistry-only", "field-ecology-v1" | "field-ecology-v1-chemistry-only")
        | ("fresh-offspring", "field-ecology-v1" | "field-ecology-v1-fresh-offspring") => {
            ablation.set
        }
        (
            "chemistry-only",
            "field-ecology-v1-contact" | "field-ecology-v1-contact-chemistry-only",
        ) => &[("model", "\"field-ecology-v1-contact-chemistry-only\"")],
        (
            "fresh-offspring",
            "field-ecology-v1-contact" | "field-ecology-v1-contact-fresh-offspring",
        ) => &[("model", "\"field-ecology-v1-contact-fresh-offspring\"")],
        (
            "chemistry-only",
            "field-ecology-v1-contact-inhibition"
            | "field-ecology-v1-contact-inhibition-chemistry-only",
        ) => &[(
            "model",
            "\"field-ecology-v1-contact-inhibition-chemistry-only\"",
        )],
        (
            "fresh-offspring",
            "field-ecology-v1-contact-inhibition"
            | "field-ecology-v1-contact-inhibition-fresh-offspring",
        ) => &[(
            "model",
            "\"field-ecology-v1-contact-inhibition-fresh-offspring\"",
        )],
        (
            "chemistry-only",
            "field-ecology-v1-contact-sorting" | "field-ecology-v1-contact-sorting-chemistry-only",
        ) => &[(
            "model",
            "\"field-ecology-v1-contact-sorting-chemistry-only\"",
        )],
        (
            "fresh-offspring",
            "field-ecology-v1-contact-sorting" | "field-ecology-v1-contact-sorting-fresh-offspring",
        ) => &[(
            "model",
            "\"field-ecology-v1-contact-sorting-fresh-offspring\"",
        )],
        ("chemistry-only", "field-ecology-v2" | "field-ecology-v2-chemistry-only") => {
            &[("model", "\"field-ecology-v2-chemistry-only\"")]
        }
        ("fresh-offspring", "field-ecology-v2" | "field-ecology-v2-fresh-offspring") => {
            &[("model", "\"field-ecology-v2-fresh-offspring\"")]
        }
        ("frozen-decisions", "field-ecology-v1" | "field-ecology-v1-frozen-decisions") => {
            ablation.set
        }
        ("frozen-decisions", "field-ecology-v2" | "field-ecology-v2-frozen-decisions") => {
            &[("model", "\"field-ecology-v2-frozen-decisions\"")]
        }
        ("shuffled-decisions", "field-ecology-v1" | "field-ecology-v1-shuffled-decisions") => {
            ablation.set
        }
        ("shuffled-decisions", "field-ecology-v2" | "field-ecology-v2-shuffled-decisions") => {
            &[("model", "\"field-ecology-v2-shuffled-decisions\"")]
        }
        ("shuffled-inheritance", "field-ecology-v1" | "field-ecology-v1-shuffled-inheritance") => {
            ablation.set
        }
        ("shuffled-inheritance", "field-ecology-v2" | "field-ecology-v2-shuffled-inheritance") => {
            &[("model", "\"field-ecology-v2-shuffled-inheritance\"")]
        }
        ("fixed-controller", "field-ecology-v2" | "field-ecology-v2-fixed-controller") => {
            &[("model", "\"field-ecology-v2-fixed-controller\"")]
        }
        ("fixed-controller", model) if model.ends_with("-fresh-offspring") => {
            return Err(spec_error(
                "ablation",
                format!(
                    "`fixed-controller` has no registered control for `{base_model}`: \
                     founder-drawn offspring do not inherit their parent's controller"
                ),
            ));
        }
        (
            "chemistry-only"
            | "fresh-offspring"
            | "frozen-decisions"
            | "shuffled-decisions"
            | "shuffled-inheritance",
            _,
        ) => {
            return Err(spec_error(
                "ablation",
                format!(
                    "`{}` has no registered control preserving the other rules of `{base_model}`",
                    ablation.name
                ),
            ));
        }
        // Configuration-only controls also compose with an existing
        // model control: keep that model identity and change these keys.
        _ => ablation.set,
    })
}

/// An experiment specification, as parsed.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Must equal [`EXPERIMENT_SCHEMA`].
    pub schema: String,
    /// The experiment's name.
    pub name: String,
    /// The question or hypothesis it tests (§15.4).
    pub hypothesis: String,
    /// The base configuration, relative to the specification's directory.
    pub base: PathBuf,
    /// Ticks each run publishes.
    pub ticks: u64,
    /// A metrics record every this many ticks in each run's records; zero
    /// for none.
    #[serde(default)]
    pub metrics_every: u64,
    /// Optional end-state measures from [`EXTRA_MEASURES`], appended in
    /// declaration order to the unchanged [`MEASURES`] baseline.
    #[serde(default)]
    pub extra_measures: Vec<String>,
    /// A disk shared by all conditions for complete regional endpoint
    /// measures. Requires at least one `region_*` extra measure.
    #[serde(default)]
    pub measurement_region: Option<Disk>,
    /// Also record complete holdings in the disk at every metrics boundary.
    /// Requires a measurement region and a nonzero metrics interval. False
    /// preserves endpoint-only experiments and their canonical identities.
    #[serde(default)]
    pub regional_metrics: bool,
    /// The control condition's name.
    pub control: String,
    /// The selection procedure, in words (§15.5): which runs a claim may
    /// rest on and how they were chosen.
    pub selection: String,
    /// The seeds.
    pub seeds: Seeds,
    /// Overrides every condition shares, by dotted key.
    #[serde(default)]
    pub set: BTreeMap<String, toml::Value>,
    /// The conditions, in order.
    #[serde(default)]
    pub conditions: Vec<ConditionSpec>,
    /// Keys and their values; every combination is a further condition,
    /// named `key=value;…` in key order.
    #[serde(default)]
    pub sweep: BTreeMap<String, Vec<toml::Value>>,
    /// A rule picking one non-control condition from the discovery runs.
    #[serde(default)]
    pub select: Option<Select>,
}

/// The seeds an experiment runs.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Seeds {
    /// Seeds a selection may look at.
    pub discovery: Vec<u64>,
    /// Seeds no selection looks at.
    #[serde(default)]
    pub held_out: Vec<u64>,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if requires &bool"
)]
const fn is_false(value: &bool) -> bool {
    !*value
}

/// One condition, as specified.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConditionSpec {
    /// Its name.
    pub name: String,
    /// A named ablation it applies.
    #[serde(default)]
    pub ablation: Option<String>,
    /// Its own overrides, by dotted key; each replaces the shared value of
    /// its key.
    #[serde(default)]
    pub set: BTreeMap<String, toml::Value>,
    /// Disable all 21 `field-ecology-v2` features before applying `disable`
    /// and `enable` (equivalent to `--v1-compat`; refused on `field-ecology-v1*`).
    #[serde(default)]
    pub v1_compat: bool,
    /// `field-ecology-v2` feature slugs or aliases (`all-v2`, `bundle-a`,
    /// `bundle-b`) disabled for this condition (applied after `v1_compat` and
    /// before `enable`).
    #[serde(default)]
    pub disable: Vec<String>,
    /// `field-ecology-v2` feature slugs or aliases enabled for this condition
    /// (applied after `v1_compat` and `disable`).
    #[serde(default)]
    pub enable: Vec<String>,
    /// Interventions scheduled at committed boundaries, in admission order.
    /// Each table has `kind`, `tick` and that intervention's payload fields.
    /// Every boundary must precede the experiment's final tick.
    #[serde(default)]
    pub interventions: Vec<ScheduledCommand>,
    /// A discovery package applied before this condition starts its clock.
    /// Without one, the host is founded from its configuration alone.
    #[serde(default)]
    pub transplant: Option<TransplantSpec>,
}

/// A package-founded treatment. Its directory is relative to the experiment
/// specification; the resolved design binds the package contents, not its path.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransplantSpec {
    /// A discovery bundle's `package/` directory.
    pub package: PathBuf,
    /// Requested destination in host world units, snapped to host cells.
    pub at: [f64; 2],
    /// `whole`, `organisms`, or `field`; the default transfers both components.
    #[serde(default = "whole_transplant")]
    pub contents: String,
}

fn whole_transplant() -> String {
    "whole".to_owned()
}

/// A selection rule (§15.5).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Select {
    /// One of the experiment's declared [`Experiment::measures`].
    pub measure: String,
    /// `max` or `min` of its mean over the complete discovery runs.
    pub rule: String,
}

/// A condition resolved: its ablation, key overrides, and any per-condition
/// `field-ecology-v2` feature toggles.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Condition {
    /// Its name.
    pub name: String,
    /// The named ablation, if any.
    pub ablation: Option<&'static str>,
    /// Every key it sets, the shared overrides included, as TOML values.
    pub set: BTreeMap<String, String>,
    /// Whether all 21 `field-ecology-v2` features are disabled first (`--v1-compat`).
    #[serde(skip_serializing_if = "is_false")]
    pub v1_compat: bool,
    /// Per-condition disabled `field-ecology-v2` feature slugs or aliases.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub disable: Vec<String>,
    /// Per-condition enabled `field-ecology-v2` feature slugs or aliases.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub enable: Vec<String>,
    /// Validated interventions in declaration order. Their identity is part
    /// of the design even when all founding configuration keys are equal.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub interventions: Vec<ScheduledCommand>,
    /// Scientific identity of the package-founded initial state. The resolved
    /// local input path is omitted from serialization and condition equality.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transplant: Option<FoundingTransplant>,
}

impl Condition {
    fn has_feature_overrides(&self) -> bool {
        self.v1_compat || !self.disable.is_empty() || !self.enable.is_empty()
    }

    fn feature_overrides(&self) -> Vec<FeatureOverride> {
        let mut overrides = Vec::with_capacity(
            usize::from(self.v1_compat) + self.disable.len() + self.enable.len(),
        );
        if self.v1_compat {
            overrides.push(FeatureOverride::V1Compat);
        }
        for slug in &self.disable {
            overrides.push(FeatureOverride::Disable(slug.clone()));
        }
        for slug in &self.enable {
            overrides.push(FeatureOverride::Enable(slug.clone()));
        }
        overrides
    }
}

/// An experiment ready to run: its specification resolved against its
/// base configuration.
#[derive(Debug, Clone)]
pub struct Experiment {
    /// The specification.
    pub spec: Spec,
    /// The resolved conditions, in order: explicit ones, then the sweep's.
    pub conditions: Vec<Condition>,
    /// The control's index in `conditions`.
    pub control: usize,
    base: toml::Table,
    base_hash: Sha256Digest,
    measures: Vec<Measure>,
    design: String,
    identity: Sha256Digest,
}

fn spec_error(path: impl Into<String>, problem: impl Into<String>) -> CoreError {
    CoreError::InvalidConfig(vec![ConfigIssue {
        path: path.into(),
        problem: problem.into(),
    }])
}

/// A TOML value written back as TOML: integers, floats in shortest
/// round-trip form, booleans, strings and arrays of those.
fn literal(value: &toml::Value) -> Result<String, CoreError> {
    Ok(match value {
        toml::Value::Integer(integer) => integer.to_string(),
        toml::Value::Float(float) if float.is_finite() => format!("{float:?}"),
        toml::Value::Boolean(boolean) => boolean.to_string(),
        toml::Value::String(text) => {
            serde_json::to_string(text).map_err(|error| spec_error("set", error.to_string()))?
        }
        toml::Value::Array(items) => {
            let items: Result<Vec<_>, _> = items.iter().map(literal).collect();
            format!("[{}]", items?.join(", "))
        }
        other => {
            return Err(spec_error(
                "set",
                format!("{other:?} is not an integer, float, boolean, string or array of them"),
            ));
        }
    })
}

/// `text` parsed as one TOML value.
pub(crate) fn parse_literal(text: &str) -> Result<toml::Value, CoreError> {
    let table: toml::Table = toml::from_str(&format!("v = {text}"))
        .map_err(|error| spec_error("set", error.to_string().trim().to_owned()))?;
    table
        .get("v")
        .cloned()
        .ok_or_else(|| spec_error("set", format!("`{text}` is not a TOML value")))
}

/// Set the existing dotted `key` of `table` to `value`.
pub(crate) fn assign(
    table: &mut toml::Table,
    key: &str,
    value: toml::Value,
) -> Result<(), CoreError> {
    if matches!(key, "seed" | "schema") {
        return Err(spec_error(
            key,
            "an experiment sets the seed from [seeds] and keeps the schema",
        ));
    }
    let mut parts = key.split('.').peekable();
    let mut current = table;
    while let Some(part) = parts.next() {
        if parts.peek().is_none() {
            return match current.get_mut(part) {
                Some(slot) if !slot.is_table() => {
                    *slot = value;
                    Ok(())
                }
                _ => Err(spec_error(key, "not a key of the base configuration")),
            };
        }
        current = match current.get_mut(part) {
            Some(toml::Value::Table(inner)) => inner,
            _ => return Err(spec_error(key, "not a key of the base configuration")),
        };
    }
    Err(spec_error(key, "an empty key"))
}

impl Experiment {
    /// Parse the specification at `path` and resolve it against its base
    /// configuration. Every condition's configuration is validated at the
    /// first discovery seed, so an experiment with an invalid condition is
    /// refused before anything runs.
    ///
    /// # Errors
    /// [`CoreError::InvalidConfig`] for an unreadable, malformed or
    /// inconsistent specification or an invalid condition;
    /// [`CoreError::UnknownAlgorithm`] for an unknown ablation.
    pub fn load(path: &Path) -> Result<Self, CoreError> {
        Self::load_with_overrides(path, &[])
    }

    /// As [`Experiment::load`], applying founding `field-ecology-v2*` feature
    /// overrides to the base configuration before resolving conditions (V2-01).
    ///
    /// # Errors
    /// As [`Experiment::load`], plus override validation errors.
    pub fn load_with_overrides(
        path: &Path,
        overrides: &[FeatureOverride],
    ) -> Result<Self, CoreError> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| spec_error(path.display().to_string(), error.to_string()))?;
        let mut spec: Spec = toml::from_str(&text)
            .map_err(|error| spec_error("experiment", error.to_string().trim().to_owned()))?;
        let directory = path.parent().unwrap_or_else(|| Path::new("."));
        let base_path = directory.join(&spec.base);
        let base_text = std::fs::read_to_string(&base_path)
            .map_err(|error| spec_error("base", format!("{}: {error}", base_path.display())))?;
        for condition in &mut spec.conditions {
            if let Some(transplant) = &mut condition.transplant {
                transplant.package = directory.join(&transplant.package);
            }
        }
        Self::new_with_overrides(spec, &base_text, overrides)
    }

    /// Resolve `spec` against the base configuration `base_text`. Package
    /// directories in this in-memory form are relative to the current directory.
    ///
    /// # Errors
    /// As [`Experiment::load`].
    pub fn new(spec: Spec, base_text: &str) -> Result<Self, CoreError> {
        Self::new_with_overrides(spec, base_text, &[])
    }

    /// Resolve `spec` against `base_text` with founding `field-ecology-v2*`
    /// feature overrides applied to the base configuration (V2-01).
    ///
    /// # Errors
    /// As [`Experiment::load`].
    pub fn new_with_overrides(
        spec: Spec,
        base_text: &str,
        overrides: &[FeatureOverride],
    ) -> Result<Self, CoreError> {
        if spec.schema != EXPERIMENT_SCHEMA {
            return Err(CoreError::SchemaMismatch {
                expected: EXPERIMENT_SCHEMA.into(),
                found: spec.schema,
            });
        }
        if spec.name.is_empty()
            || spec.hypothesis.trim().is_empty()
            || spec.selection.trim().is_empty()
        {
            return Err(spec_error(
                "experiment",
                "name, hypothesis and selection must not be empty",
            ));
        }
        if spec.ticks == 0 {
            return Err(spec_error("ticks", "must be at least 1"));
        }
        let validated_base = ValidatedConfig::from_toml_with_overrides(base_text, overrides)?;
        let base_hash = validated_base.config_hash();
        let base_model = validated_base.config().model.clone();
        if base_model.starts_with("field-ecology-v3")
            || base_model.starts_with("field-ecology-v4")
            || base_model.starts_with("field-ecology-v5")
            || base_model.starts_with("field-ecology-v6")
            || base_model.starts_with("field-ecology-v7")
        {
            return Err(spec_error(
                "base",
                format!(
                    "`{base_model}` is a cellular model; use `flife v7 tournament` or `flife v3..v7 run --ab ...` instead of V1/V2 `flife experiment`"
                ),
            ));
        }
        let base_source = if is_v2_model(&base_model) || !overrides.is_empty() {
            validated_base.canonical_toml()
        } else {
            base_text.to_owned()
        };
        let base: toml::Table = toml::from_str(&base_source)
            .map_err(|error| spec_error("base", error.to_string().trim().to_owned()))?;
        Self::check_seeds(&spec.seeds)?;

        let mut conditions = Vec::new();
        for condition in &spec.conditions {
            conditions.push(Self::resolve(
                &base_model,
                &spec.set,
                &condition.name,
                condition.ablation.as_deref(),
                &condition.set,
                condition.v1_compat,
                &condition.disable,
                &condition.enable,
                &condition.interventions,
                condition.transplant.as_ref(),
            )?);
        }
        for combination in Self::combinations(&spec.sweep)? {
            let name = combination
                .iter()
                .map(|(key, value)| format!("{key}={value}"))
                .collect::<Vec<_>>()
                .join(";");
            let mut set = BTreeMap::new();
            for (key, value) in combination {
                set.insert(key, parse_literal(&value)?);
            }
            conditions.push(Self::resolve(
                &base_model,
                &spec.set,
                &name,
                None,
                &set,
                false,
                &[],
                &[],
                &[],
                None,
            )?);
        }
        let mut names = BTreeSet::new();
        for condition in &conditions {
            if condition.name.is_empty() || !names.insert(condition.name.as_str()) {
                return Err(spec_error(
                    "conditions",
                    format!("condition name `{}` is empty or repeated", condition.name),
                ));
            }
        }
        let control = conditions
            .iter()
            .position(|condition| condition.name == spec.control)
            .ok_or_else(|| {
                spec_error(
                    "control",
                    format!("no condition is named `{}`", spec.control),
                )
            })?;
        if conditions.len() < 2 {
            return Err(spec_error(
                "conditions",
                "an experiment compares at least one condition with its control",
            ));
        }
        let measures = resolve_extra_measures(&spec.extra_measures)
            .map_err(|detail| spec_error("extra_measures", detail))?;
        check_measurement_region(&measures, spec.measurement_region)
            .map_err(|detail| spec_error("measurement_region", detail))?;
        check_regional_metrics(
            spec.regional_metrics,
            spec.measurement_region,
            spec.metrics_every,
        )
        .map_err(|detail| spec_error("regional_metrics", detail))?;
        if let Some(select) = &spec.select {
            if !measures
                .iter()
                .any(|measure| measure.name == select.measure)
            {
                return Err(spec_error(
                    "select.measure",
                    format!("`{}` is not a declared measure", select.measure),
                ));
            }
            if !matches!(select.rule.as_str(), "max" | "min") {
                return Err(spec_error("select.rule", "must be `max` or `min`"));
            }
        }

        let mut experiment = Self {
            spec,
            conditions,
            control,
            base,
            base_hash,
            measures,
            design: String::new(),
            identity: Sha256Digest::of(&[]),
        };
        let first = experiment
            .spec
            .seeds
            .discovery
            .first()
            .copied()
            .unwrap_or(0);
        for index in 0..experiment.conditions.len() {
            let config = experiment
                .configuration(index, first)
                .map_err(|error| match error {
                    CoreError::InvalidConfig(issues) => CoreError::InvalidConfig(
                        issues
                            .into_iter()
                            .map(|issue| ConfigIssue {
                                path: format!(
                                    "condition `{}`: {}",
                                    experiment.conditions[index].name, issue.path
                                ),
                                problem: issue.problem,
                            })
                            .collect(),
                    ),
                    other => other,
                })?;
            experiment.check_interventions(index, &config)?;
            if let Some(transplant) = &experiment.conditions[index].transplant {
                transplant.session(&config)?;
            }
            if let Some(region) = experiment.spec.measurement_region {
                let grid = FieldGrid::from_config(&config)?;
                Intervention::RemoveOrganisms {
                    center: region.center,
                    radius: region.radius,
                    disposition: Disposition::Remove,
                }
                .check(&grid)
                .map_err(|error| {
                    spec_error(
                        format!(
                            "condition `{}` measurement_region",
                            experiment.conditions[index].name
                        ),
                        error.to_string(),
                    )
                })?;
            }
        }
        experiment.design = serde_json::to_string(&Design {
            schema: EXPERIMENT_SCHEMA,
            name: &experiment.spec.name,
            hypothesis: &experiment.spec.hypothesis,
            selection: &experiment.spec.selection,
            base: experiment.base_hash.to_hex(),
            ticks: experiment.spec.ticks,
            metrics_every: experiment.spec.metrics_every,
            control: &experiment.spec.control,
            seeds: &experiment.spec.seeds,
            select: experiment.spec.select.as_ref(),
            conditions: &experiment.conditions,
            measures: experiment
                .measures
                .iter()
                .map(|measure| measure.name)
                .collect(),
            measurement_region: experiment.spec.measurement_region,
            regional_metrics: experiment.spec.regional_metrics,
        })
        .map_err(|error| spec_error("experiment", error.to_string()))?;
        experiment.identity = Sha256Digest::of(experiment.design.as_bytes());
        Ok(experiment)
    }

    /// Validate a treatment without founding a world. Donor existence remains
    /// an application-time question: a future clone command may legitimately
    /// name a newborn or an organism that has already died at its boundary.
    fn check_interventions(&self, index: usize, config: &ValidatedConfig) -> Result<(), CoreError> {
        let condition = self
            .conditions
            .get(index)
            .ok_or_else(|| spec_error("conditions", format!("no condition {index}")))?;
        if condition.interventions.is_empty() {
            return Ok(());
        }
        let path = format!("condition `{}` interventions", condition.name);
        let capacity = config.config().execution.command_queue_capacity;
        if wide(condition.interventions.len()) > u64::from(capacity) {
            return Err(spec_error(
                &path,
                format!(
                    "{} commands exceed execution.command_queue_capacity {capacity}; \
                     the entire treatment is admitted before stepping",
                    condition.interventions.len()
                ),
            ));
        }
        let grid = FieldGrid::from_config(config)?;
        for (position, command) in condition.interventions.iter().enumerate() {
            let path = format!("{path}[{position}]");
            if command.tick() >= self.spec.ticks {
                return Err(spec_error(
                    &path,
                    format!(
                        "boundary {} cannot apply within {} published ticks; \
                         a command at t changes the publication at t + 1",
                        command.tick(),
                        self.spec.ticks
                    ),
                ));
            }
            let intervention = command.intervention();
            intervention
                .check(&grid)
                .map_err(|error| spec_error(&path, error.to_string()))?;
            if matches!(
                intervention,
                Intervention::InjectTrailRegion { .. }
                    | Intervention::RemoveFieldRegion {
                        carrier: FieldCarrier::Trail,
                        ..
                    }
            ) && !config
                .config()
                .v2
                .as_ref()
                .is_some_and(|v2| v2.is_enabled(flife_core::V2Feature::DualCarrierTrails))
            {
                return Err(spec_error(
                    &path,
                    "trail intervention requires dual-carrier-trails",
                ));
            }
            if let Intervention::EditSource { source, .. }
            | Intervention::ShiftSource { source, .. } = intervention
                && source >= config.config().sources.count
            {
                return Err(spec_error(
                    &path,
                    format!(
                        "source {source} is outside 0..{}",
                        config.config().sources.count
                    ),
                ));
            }
        }
        Ok(())
    }

    fn check_seeds(seeds: &Seeds) -> Result<(), CoreError> {
        if seeds.discovery.is_empty() {
            return Err(spec_error("seeds.discovery", "needs at least one seed"));
        }
        let mut seen = BTreeSet::new();
        for &seed in seeds.discovery.iter().chain(&seeds.held_out) {
            if i64::try_from(seed).is_err() {
                return Err(spec_error("seeds", format!("{seed} is not a TOML integer")));
            }
            if !seen.insert(seed) {
                return Err(spec_error(
                    "seeds",
                    format!(
                        "seed {seed} is repeated; held-out seeds are separate from discovery seeds"
                    ),
                ));
            }
        }
        Ok(())
    }

    /// One condition: the shared overrides, replaced key by key by its own,
    /// then its ablation's, plus any per-condition `field-ecology-v2` feature
    /// toggles. An ablation's keys are its definition, so a condition that
    /// also sets one is refused.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors ConditionSpec fields cleanly without a wrapper struct"
    )]
    fn resolve(
        base_model: &str,
        shared: &BTreeMap<String, toml::Value>,
        name: &str,
        ablation_name: Option<&str>,
        own: &BTreeMap<String, toml::Value>,
        v1_compat: bool,
        disable: &[String],
        enable: &[String],
        interventions: &[ScheduledCommand],
        transplant: Option<&TransplantSpec>,
    ) -> Result<Condition, CoreError> {
        let ablation = ablation_name.map(ablation).transpose()?;
        let mut set = BTreeMap::new();
        for (key, value) in shared.iter().chain(own) {
            set.insert(key.clone(), literal(value)?);
        }
        let effective_model = own
            .get("model")
            .or_else(|| shared.get("model"))
            .and_then(toml::Value::as_str)
            .unwrap_or(base_model);
        let ablation_set = ablation
            .map(|ablation| ablation_set_for_model(ablation, effective_model))
            .transpose()?
            .unwrap_or(&[]);
        for &(key, value) in ablation_set {
            if set.insert(key.to_owned(), value.to_owned()).is_some() {
                return Err(spec_error(
                    format!("condition `{name}`"),
                    format!(
                        "its ablation sets `{key}`; neither the condition nor [set] may change it"
                    ),
                ));
            }
        }
        let transplant = transplant
            .map(|transplant| {
                let contents = match transplant.contents.as_str() {
                    "whole" => GraftContents::Whole,
                    "organisms" => GraftContents::Organisms,
                    "field" => GraftContents::Field,
                    other => {
                        return Err(spec_error(
                            format!("condition `{name}` transplant.contents"),
                            format!("expected whole, organisms or field, not `{other}`"),
                        ));
                    }
                };
                resolve_founding_transplant(&transplant.package, transplant.at, contents)
            })
            .transpose()?;
        Ok(Condition {
            name: name.to_owned(),
            ablation: ablation.map(|ablation| ablation.name),
            set,
            v1_compat,
            disable: disable.to_vec(),
            enable: enable.to_vec(),
            interventions: interventions.to_vec(),
            transplant,
        })
    }

    /// Every combination of the sweep's values, keys in order, each value
    /// written as TOML.
    fn combinations(
        sweep: &BTreeMap<String, Vec<toml::Value>>,
    ) -> Result<Vec<Vec<(String, String)>>, CoreError> {
        const MAXIMUM_SWEEP_COMBINATIONS: usize = 65_536;
        if sweep.is_empty() {
            return Ok(Vec::new());
        }
        let mut total_combinations = 1_usize;
        for (key, values) in sweep {
            if values.is_empty() {
                return Err(spec_error(
                    format!("sweep.{key}"),
                    "needs at least one value",
                ));
            }
            total_combinations =
                total_combinations
                    .checked_mul(values.len())
                    .ok_or(CoreError::Overflow {
                        quantity: "experiment sweep combinations",
                    })?;
        }
        if total_combinations > MAXIMUM_SWEEP_COMBINATIONS {
            return Err(spec_error(
                "sweep",
                format!(
                    "produces {total_combinations} combinations, at most \
                     {MAXIMUM_SWEEP_COMBINATIONS} are admitted"
                ),
            ));
        }
        let mut combinations = vec![Vec::new()];
        for (key, values) in sweep {
            let next_len =
                combinations
                    .len()
                    .checked_mul(values.len())
                    .ok_or(CoreError::Overflow {
                        quantity: "experiment sweep combinations",
                    })?;
            let mut next = Vec::new();
            next.try_reserve_exact(next_len)
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: "experiment sweep combinations",
                    bytes: flife_core::memory::bytes_for::<Vec<(String, String)>>(next_len),
                })?;
            for combination in &combinations {
                for value in values {
                    let mut extended: Vec<(String, String)> = combination.clone();
                    extended.push((key.clone(), literal(value)?));
                    next.push(extended);
                }
            }
            combinations = next;
        }
        Ok(combinations)
    }

    /// Condition `index`'s configuration at `seed`.
    ///
    /// # Errors
    /// [`CoreError::InvalidConfig`] when an override names no key of the
    /// base configuration or the result does not validate.
    pub fn configuration(&self, index: usize, seed: u64) -> Result<ValidatedConfig, CoreError> {
        let condition = self
            .conditions
            .get(index)
            .ok_or_else(|| spec_error("conditions", format!("no condition {index}")))?;
        let mut table = self.base.clone();
        for (key, value) in &condition.set {
            assign(&mut table, key, parse_literal(value)?)?;
        }
        let seed = i64::try_from(seed)
            .map_err(|_| spec_error("seeds", format!("{seed} is not a TOML integer")))?;
        table.insert("seed".to_owned(), toml::Value::Integer(seed));
        let mut config: RunConfig =
            toml::Value::Table(table)
                .try_into()
                .map_err(|error: toml::de::Error| {
                    spec_error("toml", error.to_string().trim().to_owned())
                })?;
        if condition.has_feature_overrides() {
            let overrides = condition.feature_overrides();
            flife_core::apply_feature_overrides(&mut config, &overrides)?;
        }
        flife_core::validate(config)
    }

    /// The experiment's identity: SHA-256 of its canonical design.
    #[must_use]
    pub const fn identity(&self) -> Sha256Digest {
        self.identity
    }

    /// The canonical design (JSON) the identity hashes.
    #[must_use]
    pub fn design(&self) -> &str {
        &self.design
    }

    /// The unchanged baseline plus explicitly requested extra measures, in
    /// the order recorded in the experiment's canonical design.
    #[must_use]
    pub fn measures(&self) -> &[Measure] {
        &self.measures
    }

    /// The base configuration's canonical hash.
    #[must_use]
    pub const fn base_hash(&self) -> Sha256Digest {
        self.base_hash
    }

    /// Reproducible, host-independent SHA-256 identity for one planned
    /// experiment job (FL-057, plan §20.4). Depends solely on the experiment
    /// design hash, ordinal, condition name, split, and seed — never on host,
    /// worker count, shard assignment, or wall clock.
    #[must_use]
    pub fn job_id(&self, ordinal: u64, condition: &str, split: &str, seed: u64) -> Sha256Digest {
        let exp_hex = self.identity.to_hex();
        let mut bytes = Vec::with_capacity(
            JOB_IDENTITY_SCHEMA.len()
                + exp_hex.len()
                + condition.len()
                + split.len()
                + 4 * size_of::<u64>()
                + 1,
        );
        bytes.extend_from_slice(JOB_IDENTITY_SCHEMA.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(exp_hex.as_bytes());
        bytes.extend_from_slice(&ordinal.to_le_bytes());
        bytes.extend_from_slice(&wide(condition.len()).to_le_bytes());
        bytes.extend_from_slice(condition.as_bytes());
        bytes.extend_from_slice(&wide(split.len()).to_le_bytes());
        bytes.extend_from_slice(split.as_bytes());
        bytes.extend_from_slice(&seed.to_le_bytes());
        Sha256Digest::of(&bytes)
    }
}

/// What an experiment's identity hashes: everything that decides its runs
/// and its report.
#[derive(Serialize)]
struct Design<'a> {
    schema: &'static str,
    name: &'a str,
    hypothesis: &'a str,
    selection: &'a str,
    base: String,
    ticks: u64,
    metrics_every: u64,
    control: &'a str,
    seeds: &'a Seeds,
    select: Option<&'a Select>,
    conditions: &'a [Condition],
    /// The measures a report compares: a catalog of runs measured by
    /// another set is another experiment.
    measures: Vec<&'static str>,
    /// Omitted for legacy designs, preserving their canonical bytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    measurement_region: Option<Disk>,
    #[serde(skip_serializing_if = "is_false")]
    regional_metrics: bool,
}

// ------------------------------------------------------------------ results

/// A run's outcome measures: its tally, the survey of its committed world,
/// and its last metrics record.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Measures {
    /// 1 when any organism is alive at the end, else 0.
    pub survived: u64,
    /// Live organisms at the end.
    pub final_live: u64,
    /// The largest live population after a tick.
    pub peak_live: u64,
    /// The smallest live population after a tick.
    pub least_live: u64,
    /// Births committed.
    pub births: u64,
    /// Births whose genome was inherited from a different reproductive
    /// parent's offspring. Zero for unchanged singleton cohorts and models
    /// without inheritance shuffling; omitted zero values also read as zero.
    #[serde(default, skip_serializing_if = "crate::observe::is_zero")]
    pub shuffled_births: u64,
    /// Deaths committed.
    pub deaths: u64,
    /// The largest live generation at the end.
    pub max_generation: u64,
    /// Founder lineages with a live member at the end.
    pub lineages_alive: u64,
    /// Distinct genomes alive at the end.
    pub distinct_genomes: u64,
    /// Organism-ticks with a paid emission.
    pub emitter_ticks: u64,
    /// Energy organisms paid to emit.
    pub emission_paid: f64,
    /// Accepted genomes whose mutation changed topology, before shuffling.
    pub topology_changes: u64,
    /// Parameters the births perturbed or replaced.
    pub mutated_parameters: u64,
    /// Topologies with a live organism at the end: the architecture
    /// distribution's support.
    pub topologies_alive: u64,
    /// From the last metrics record (none without metrics records), at the
    /// run's end: what it holds of the committed world, and what it sampled
    /// from the render epoch.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last: Option<LastRecord>,
    /// Complete end-state `V2-10` / `V2-17` periodic tissue geometry and
    /// `so2-motor` neural-agency diagnostics from the committed world; omitted
    /// when neither `[contact]` nor `so2-motor` is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2: Option<V2Measures>,
    /// Complete final carrier holdings, recorded only when an extra
    /// carrier measure was declared. `None` means unrecorded, including
    /// legacy results; a recorded `trail: None` means the carrier is absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_carriers: Option<crate::metrics::CarrierHoldings>,
    /// Complete holdings in the declared measurement disk at the committed
    /// ending, independent of metrics recordings. Omitted unless declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<RegionObservation<u64>>,
}

/// Complete end-state `V2-10` / `V2-17` periodic tissue geometry and
/// `so2-motor` neural-agency measures from the committed world (`INV-09`).
///
/// Any measure whose mechanism is inactive, whose population is extinct
/// (`count == 0`), or whose sample variance is zero is `None` (excluded from
/// paired differences with explicit `undefined_seeds`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct V2Measures {
    /// Median periodic nearest-neighbor separation divided by body diameter `D`
    /// (`None` without `[contact]` or with fewer than 2 live organisms).
    pub median_d1_over_d: Option<f64>,
    /// Mean count of neighbors strictly inside `d < D` (`None` without
    /// `[contact]` or when extinct).
    pub mean_overlaps_within_1d: Option<f64>,
    /// Chain / filament fraction `P(z = 1) + P(z = 2)` within `1.3 D`
    /// (`None` without `[contact]` or when extinct).
    pub chain_fraction_z1_z2: Option<f64>,
    /// Local hexatic order `mean_i |ψ_6(i)|` (`None` without `[contact]` or
    /// when extinct).
    pub mean_abs_psi6: Option<f64>,
    /// Global hexatic order `|mean_i ψ_6(i)|` (`None` without `[contact]` or
    /// when extinct).
    pub global_abs_mean_psi6: Option<f64>,
    /// Mean decoded `so2-motor` energy-gradient modulation `m_e` (`None` when
    /// disabled or no live organism has been evaluated).
    pub mean_me: Option<f64>,
    /// Population standard deviation of `m_e` (`None` when disabled or fewer
    /// than 2 evaluated).
    pub std_me: Option<f64>,
    /// Pearson `corr(m_e, dE/dt)` (`None` when disabled, `< 2` samples, or
    /// zero variance).
    pub corr_me_dedt: Option<f64>,
    /// Pearson `corr(m_e, E)` (`None` when disabled, `< 2` samples, or zero
    /// variance).
    pub corr_me_energy: Option<f64>,
}

impl V2Measures {
    /// Extract [`V2Measures`] from [`V2Diagnostics`], returning `None` when
    /// neither `[contact]` geometry nor `so2-motor` is active.
    #[must_use]
    pub fn of_diagnostics(diagnostics: &V2Diagnostics) -> Option<Self> {
        if diagnostics.geometry.is_none() && !diagnostics.motor_agency.so2_motor_enabled {
            return None;
        }
        let geom = diagnostics.geometry.as_ref().filter(|g| g.count > 0);
        let motor = &diagnostics.motor_agency;
        Some(Self {
            median_d1_over_d: geom.and_then(|g| g.median_d1_over_d),
            mean_overlaps_within_1d: geom.map(|g| g.mean_overlaps_within_1d),
            chain_fraction_z1_z2: geom.map(|g| g.chain_fraction_z1_z2),
            mean_abs_psi6: geom.map(|g| g.mean_abs_psi6),
            global_abs_mean_psi6: geom.map(|g| g.global_abs_mean_psi6),
            mean_me: motor.mean_me,
            std_me: motor.std_me,
            corr_me_dedt: motor.corr_me_dedt,
            corr_me_energy: motor.corr_me_energy,
        })
    }

    /// Compute [`V2Measures`] directly from a committed [`World`], returning
    /// `Ok(None)` without scanning when neither `[contact]` nor `so2-motor` is
    /// configured.
    ///
    /// # Errors
    /// As [`v2_diagnostics::of_world`].
    pub fn of_world(world: &World) -> Result<Option<Self>, CoreError> {
        if world.config().config().contact.is_none()
            && world.v2_rules().actions().so2_motor().is_none()
        {
            return Ok(None);
        }
        v2_diagnostics::of_world(world).map(|diagnostics| Self::of_diagnostics(&diagnostics))
    }
}

/// What a run's last metrics record says of its end (§15.2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LastRecord {
    /// Its tick: the run's last committed tick.
    pub tick: u64,
    /// Complete: the entropy of the live lineage shares, in nats.
    pub lineage_entropy: Option<f64>,
    /// Complete: the largest lineage's share of the live population.
    pub dominant_lineage_share: Option<f64>,
    /// Complete: the mean live generation.
    pub mean_generation: Option<f64>,
    /// Sampled: the fraction of the 16 × 16 bins holding an organism.
    pub occupied_fraction: f64,
    /// Sampled: Morisita's index of the organisms over the bins (1 random,
    /// above 1 clumped).
    pub organism_morisita: Option<f64>,
    /// Sampled: Moran's I of the bin counts.
    pub organism_morans_i: Option<f64>,
    /// Sampled: the Gini coefficient of the field's energy density.
    pub field_gini: Option<f64>,
    /// Sampled: Moran's I of the field's energy density.
    pub field_morans_i: Option<f64>,
    /// Sampled: the mean speed, world units per simulated second.
    pub mean_speed: Option<f64>,
    /// Sampled: the fraction of organisms moving.
    pub moving_fraction: Option<f64>,
}

impl LastRecord {
    /// The end of a run as `metrics`, its last record, holds it.
    #[must_use]
    pub fn of(metrics: &Metrics) -> Self {
        let sampled = &metrics.sampled;
        Self {
            tick: metrics.tick,
            lineage_entropy: metrics.lineages.entropy,
            dominant_lineage_share: metrics.lineages.dominant_share,
            mean_generation: metrics.population.mean_generation,
            occupied_fraction: sampled.dispersion.occupied,
            organism_morisita: sampled.dispersion.morisita,
            organism_morans_i: sampled.dispersion.morans_i,
            field_gini: sampled.resources.gini,
            field_morans_i: sampled.resources.morans_i,
            mean_speed: sampled.motility.mean_speed,
            moving_fraction: sampled.motility.moving,
        }
    }
}

fn wide(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

impl Measures {
    /// The measures of a run with `tally` whose committed world is
    /// `survey`, and whose last metrics record, if any, is `last`. A record
    /// of another tick than the survey's is not the run's end and is not
    /// used.
    #[must_use]
    pub fn of(tally: &Tally, survey: &Survey, last: Option<&Metrics>) -> Self {
        Self {
            survived: u64::from(survey.live > 0),
            final_live: wide(survey.live),
            peak_live: wide(tally.peak_live),
            least_live: wide(tally.least_live.unwrap_or(survey.live)),
            births: tally.births,
            shuffled_births: tally.shuffled_births,
            deaths: tally.deaths,
            max_generation: u64::from(survey.max_generation),
            lineages_alive: wide(survey.lineages_alive),
            distinct_genomes: wide(survey.distinct_genomes),
            emitter_ticks: tally.emitter_ticks,
            emission_paid: tally.emission_paid,
            topology_changes: tally.topology_changes,
            mutated_parameters: tally.perturbed_parameters + tally.replaced_parameters,
            topologies_alive: wide(survey.topologies.values().filter(|&&live| live > 0).count()),
            last: last
                .filter(|metrics| metrics.tick == survey.tick)
                .map(LastRecord::of),
            v2: None,
            field_carriers: None,
            region: None,
        }
    }

    /// As [`Measures::of`], also computing end-state [`V2Measures`] from the
    /// committed `world` when `[contact]` or `so2-motor` is configured.
    ///
    /// # Errors
    /// As [`V2Measures::of_world`].
    pub fn of_world(
        tally: &Tally,
        survey: &Survey,
        last: Option<&Metrics>,
        world: &World,
    ) -> Result<Self, CoreError> {
        let mut measures = Self::of(tally, survey, last);
        measures.v2 = V2Measures::of_world(world)?;
        Ok(measures)
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "counts compared as means; exact below 2^53"
)]
const fn real(value: u64) -> f64 {
    value as f64
}

/// How a measure is read from a run's [`Measures`]: none when it is
/// undefined for that run.
pub type Read = fn(&Measures) -> Option<f64>;

/// One measure a report compares.
#[derive(Debug, Clone, Copy)]
pub struct Measure {
    /// Its name.
    pub name: &'static str,
    /// What it is computed from (§15.2).
    pub basis: &'static str,
    /// How it is read.
    pub read: Read,
}

/// Complete over the whole run: every published tick's report.
pub const RUN_TALLY: &str = "complete: every tick of the run";
/// Complete at the end: the committed world.
pub const END_STATE: &str = "complete: the committed world at the end";
/// Sampled at the end: the render epoch at the last metrics record.
pub const END_SAMPLE: &str = "sampled: the render epoch at the last metrics record";

const fn tally(name: &'static str, read: Read) -> Measure {
    Measure {
        name,
        basis: RUN_TALLY,
        read,
    }
}

const fn end(name: &'static str, read: Read) -> Measure {
    Measure {
        name,
        basis: END_STATE,
        read,
    }
}

const fn sample(name: &'static str, read: Read) -> Measure {
    Measure {
        name,
        basis: END_SAMPLE,
        read,
    }
}

/// The default measures, by name and basis. Explicit additions are defined
/// by [`EXTRA_MEASURES`] and resolved by [`Experiment::measures`].
pub const MEASURES: [Measure; 33] = [
    end("survived", |m| Some(real(m.survived))),
    end("final_live", |m| Some(real(m.final_live))),
    tally("peak_live", |m| Some(real(m.peak_live))),
    tally("least_live", |m| Some(real(m.least_live))),
    tally("births", |m| Some(real(m.births))),
    tally("deaths", |m| Some(real(m.deaths))),
    end("max_generation", |m| Some(real(m.max_generation))),
    end("lineages_alive", |m| Some(real(m.lineages_alive))),
    end("distinct_genomes", |m| Some(real(m.distinct_genomes))),
    tally("emitter_ticks", |m| Some(real(m.emitter_ticks))),
    tally("emission_paid", |m| Some(m.emission_paid)),
    tally("topology_changes", |m| Some(real(m.topology_changes))),
    tally("mutated_parameters", |m| Some(real(m.mutated_parameters))),
    end("topologies_alive", |m| Some(real(m.topologies_alive))),
    end("lineage_entropy", |m| {
        m.last.and_then(|l| l.lineage_entropy)
    }),
    end("dominant_lineage_share", |m| {
        m.last.and_then(|l| l.dominant_lineage_share)
    }),
    end("mean_generation", |m| {
        m.last.and_then(|l| l.mean_generation)
    }),
    sample("occupied_fraction", |m| m.last.map(|l| l.occupied_fraction)),
    sample("organism_morisita", |m| {
        m.last.and_then(|l| l.organism_morisita)
    }),
    sample("organism_morans_i", |m| {
        m.last.and_then(|l| l.organism_morans_i)
    }),
    sample("field_gini", |m| m.last.and_then(|l| l.field_gini)),
    sample("field_morans_i", |m| m.last.and_then(|l| l.field_morans_i)),
    sample("mean_speed", |m| m.last.and_then(|l| l.mean_speed)),
    sample("moving_fraction", |m| {
        m.last.and_then(|l| l.moving_fraction)
    }),
    end("median_d1_over_d", |m| {
        m.v2.and_then(|v| v.median_d1_over_d)
    }),
    end("mean_overlaps_within_1d", |m| {
        m.v2.and_then(|v| v.mean_overlaps_within_1d)
    }),
    end("chain_fraction_z1_z2", |m| {
        m.v2.and_then(|v| v.chain_fraction_z1_z2)
    }),
    end("mean_abs_psi6", |m| m.v2.and_then(|v| v.mean_abs_psi6)),
    end("global_abs_mean_psi6", |m| {
        m.v2.and_then(|v| v.global_abs_mean_psi6)
    }),
    end("mean_me", |m| m.v2.and_then(|v| v.mean_me)),
    end("std_me", |m| m.v2.and_then(|v| v.std_me)),
    end("corr_me_dedt", |m| m.v2.and_then(|v| v.corr_me_dedt)),
    end("corr_me_energy", |m| m.v2.and_then(|v| v.corr_me_energy)),
];

/// Explicit opt-in measures. They do not alter legacy experiment designs
/// or results unless named in [`Spec::extra_measures`].
pub const EXTRA_MEASURES: [Measure; 10] = [
    end("nutrient_energy", |m| m.field_carriers.map(|c| c.nutrient)),
    end("trail_energy", |m| m.field_carriers.and_then(|c| c.trail)),
    end("region_live", |m| m.region.map(|r| real(r.organisms))),
    end("region_lineages_alive", |m| {
        m.region.map(|r| real(r.lineages))
    }),
    end("region_cells", |m| m.region.map(|r| real(r.cells))),
    end("region_organism_energy", |m| {
        m.region.map(|r| r.organism_energy)
    }),
    end("region_field_energy", |m| m.region.map(|r| r.field_energy)),
    end("region_nutrient_energy", |m| {
        m.region.map(|r| r.field_carriers.nutrient)
    }),
    end("region_trail_energy", |m| {
        m.region.and_then(|r| r.field_carriers.trail)
    }),
    end("region_total_energy", |m| m.region.map(|r| r.total_energy)),
];

fn records_carriers(measures: &[Measure]) -> bool {
    measures
        .iter()
        .any(|measure| matches!(measure.name, "nutrient_energy" | "trail_energy"))
}

/// Sampling is a separate opt-in from an endpoint-only measurement. It changes
/// the recorded evidence and experiment identity, never the world's rules.
pub(crate) fn check_regional_metrics(
    enabled: bool,
    region: Option<Disk>,
    metrics_every: u64,
) -> Result<(), String> {
    if enabled && (region.is_none() || metrics_every == 0) {
        return Err(
            "regional_metrics requires measurement_region and a nonzero metrics_every".into(),
        );
    }
    Ok(())
}

/// A regional declaration must be explicit in both directions. Validate
/// its shape here; the constructor also checks it against every condition's
/// grid using the engine's measurement-disk contract.
pub(crate) fn check_measurement_region(
    measures: &[Measure],
    region: Option<Disk>,
) -> Result<(), String> {
    let regional = measures
        .iter()
        .any(|measure| measure.name.starts_with("region_"));
    match (regional, region) {
        (true, None) => Err("regional measures require measurement_region".into()),
        (false, Some(_)) => {
            Err("measurement_region requires at least one regional extra measure".into())
        }
        (_, Some(region))
            if !region
                .center
                .into_iter()
                .all(|value| value.is_finite() && value >= 0.0)
                || !region.radius.is_finite()
                || region.radius <= 0.0 =>
        {
            Err(
                "measurement_region needs a finite nonnegative center and positive finite radius"
                    .into(),
            )
        }
        _ => Ok(()),
    }
}

fn resolve_extra_measures(names: &[String]) -> Result<Vec<Measure>, String> {
    let mut measures = MEASURES.to_vec();
    for name in names {
        if measures.iter().any(|measure| measure.name == name.as_str()) {
            return Err(format!("measure `{name}` is already declared"));
        }
        let measure = EXTRA_MEASURES
            .iter()
            .find(|measure| measure.name == name.as_str())
            .ok_or_else(|| format!("unknown extra measure `{name}`"))?;
        measures.push(*measure);
    }
    Ok(measures)
}

/// Resolve a catalog's declaration without replacing it with this build's
/// optional measures. Only the unchanged baseline plus known extras is valid.
pub(crate) fn declared_measures(names: &[String]) -> Result<Vec<Measure>, String> {
    if names.len() < MEASURES.len()
        || names
            .iter()
            .zip(MEASURES)
            .any(|(name, measure)| name.as_str() != measure.name)
    {
        return Err("the declared measures must begin with the unchanged baseline".into());
    }
    resolve_extra_measures(&names[MEASURES.len()..])
}

/// A run's scientific result, as cataloged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunResult {
    /// `reached`, `capacity-paused`, `failed`, or `error` for a run refused
    /// or broken before its end record.
    pub status: String,
    /// What stopped it early, for any status but `reached`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// The committed tick it ended at.
    pub tick: u64,
    /// The committed world's digest.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// No organism alive at the end.
    pub extinct: bool,
    /// Its measures; none for an `error` run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measures: Option<Measures>,
}

impl RunResult {
    /// Whether it reached its tick: only such runs enter the paired
    /// differences. An extinct run that reached its tick is complete.
    #[must_use]
    pub fn complete(&self) -> bool {
        self.status == "reached"
    }

    fn of(
        finished: &Finished,
        last: Option<&Metrics>,
        record_carriers: bool,
        measurement_region: Option<Disk>,
    ) -> Result<Self, CoreError> {
        let (status, detail) = match &finished.stop {
            Stop::Reached => ("reached", None),
            Stop::WallElapsed { .. } => {
                return Err(CoreError::StateConflict {
                    operation: "complete experiment job",
                    detail: "the experiment requires its declared tick horizon".to_owned(),
                });
            }
            Stop::Interrupted => {
                return Err(CoreError::Cancelled {
                    reason: "interrupted experiment run".to_owned(),
                });
            }
            Stop::CapacityPaused { detail } => ("capacity-paused", Some(detail.clone())),
            Stop::Failed { kind, detail, .. } => ("failed", Some(format!("{kind}: {detail}"))),
        };
        let mut measures = Measures::of_world(
            &finished.tally,
            &finished.survey,
            last,
            &finished.closed.world,
        )?;
        if record_carriers {
            measures.field_carriers = Some(finished.closed.world.field().carrier_energy().into());
        }
        if let Some(region) = measurement_region {
            measures.region = Some(RegionObservation::measured(
                finished
                    .closed
                    .world
                    .measure_region(region.center, region.radius)?,
            )?);
        }
        Ok(Self {
            status: status.to_owned(),
            detail,
            tick: finished.closed.boundary.tick.get(),
            digest: Some(finished.closed.world.digest().to_hex()),
            extinct: finished.survey.live == 0,
            measures: Some(measures),
        })
    }

    fn error(error: &CoreError) -> Self {
        Self {
            status: "error".to_owned(),
            detail: Some(format!("{}: {error}", error.kind())),
            tick: 0,
            digest: None,
            extinct: false,
            measures: None,
        }
    }
}

// ------------------------------------------------------------------ manifest

const UNAVAILABLE: &str = "unavailable";

fn build_fact(value: &'static str) -> Option<&'static str> {
    (value != UNAVAILABLE).then_some(value)
}

/// The host a run executed on (Appendix B.1's hardware group). A fact this
/// host does not expose is absent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Host {
    /// The CPU's brand name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu: Option<String>,
    /// Logical cores available to this process.
    pub logical_cores: usize,
    /// Physical memory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_bytes: Option<u64>,
    /// The operating system and its version.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub os: Option<String>,
}

#[derive(Clone, Copy)]
enum HostProbe {
    Sysctl,
    SwVers,
}

fn host_probe(probe: HostProbe, args: &[&str]) -> Option<String> {
    let mut command = match probe {
        HostProbe::Sysctl => std::process::Command::new("sysctl"),
        HostProbe::SwVers => std::process::Command::new("sw_vers"),
    };
    let output = command.args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let line = text.trim();
    (!line.is_empty()).then(|| line.to_owned())
}

fn proc_field(path: &str, key: &str) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    text.lines()
        .find_map(|line| line.strip_prefix(key))
        .map(|rest| {
            rest.trim_start_matches([' ', '\t', ':', '='])
                .trim()
                .trim_matches('"')
                .to_owned()
        })
        .filter(|value| !value.is_empty())
}

impl Host {
    /// This host, read from `sysctl` and `sw_vers` on macOS and from
    /// `/proc` and `/etc/os-release` on Linux.
    #[must_use]
    pub fn current() -> Self {
        let logical_cores = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        if cfg!(target_os = "macos") {
            Self {
                cpu: host_probe(HostProbe::Sysctl, &["-n", "machdep.cpu.brand_string"]),
                logical_cores,
                memory_bytes: host_probe(HostProbe::Sysctl, &["-n", "hw.memsize"])
                    .and_then(|bytes| bytes.parse().ok()),
                os: host_probe(HostProbe::SwVers, &["-productVersion"])
                    .map(|version| format!("macOS {version}")),
            }
        } else {
            Self {
                cpu: proc_field("/proc/cpuinfo", "model name"),
                logical_cores,
                memory_bytes: proc_field("/proc/meminfo", "MemTotal")
                    .and_then(|kib| kib.trim_end_matches("kB").trim().parse::<u64>().ok())
                    .map(|kib| kib.saturating_mul(1024)),
                os: proc_field("/etc/os-release", "PRETTY_NAME"),
            }
        }
    }
}

/// Where a run sits in its experiment.
#[derive(Debug, Clone, Copy)]
struct Placement<'a> {
    experiment: &'a Experiment,
    ordinal: u64,
    condition: &'a Condition,
    split: &'static str,
    seed: u64,
}

/// What the run did beyond its scientific result: wall time and the
/// controller backend. Not scientific state.
struct Execution<'a> {
    wall_seconds: f64,
    cpu_workers: Option<usize>,
    controllers: Option<&'a ControllerSummary>,
    records: &'a str,
    records_sha256: &'a str,
    book: Option<&'a CommandBook>,
    founding: Option<&'a FoundingTransplantRecord>,
}

/// The Appendix B.1 `source` group: build revision, FrankenSuite pins,
/// compiler, target and profile, with unavailable facts left `null`.
pub(crate) fn source_group() -> serde_json::Value {
    serde_json::json!({
        "revision": build_fact(env!("FLIFE_REVISION")),
        "suite": build_fact(env!("FLIFE_SUITE")).map(|suite| suite.split(',').collect::<Vec<_>>()),
        "rustc": build_fact(env!("FLIFE_RUSTC")),
        "target": build_fact(env!("FLIFE_TARGET")),
        "profile": build_fact(env!("FLIFE_PROFILE")),
    })
}

/// The Appendix B.1 configuration-derived groups (`model`, `numerics`,
/// `clocks`, `capacity`, `provenance`) shared by experiment and standalone
/// run manifests.
pub(crate) fn config_groups(
    config: &ValidatedConfig,
    ticks: u64,
    interventions: u64,
) -> serde_json::Value {
    let c = config.config();
    let timestep = config.report().timestep;
    serde_json::json!({
        "model": {
            "config_schema": CONFIG_SCHEMA,
            "model": c.model,
            "descriptor": ModelDescriptor::of(config).digest().to_hex(),
            "config_hash": config.config_hash().to_hex(),
            "frankenlife_version": env!("CARGO_PKG_VERSION"),
        },
        "numerics": {
            "field_dtype": c.world.field_dtype,
            "weight_dtype": c.controller.canonical_weight_dtype,
            "accumulation_dtype": c.controller.accumulation_dtype,
            "math_mode": c.execution.math_mode,
            "determinism": c.execution.determinism,
            "rng": c.mutation.rng,
            "residual_budget": "reference-f32 (§21.4)",
        },
        "clocks": {
            "timestep": [timestep.numerator(), timestep.denominator()],
            "controller_interval_ticks": c.controller.evaluation_interval_ticks,
            "phase_policy": c.controller.phase_policy,
            "ticks": ticks,
        },
        "capacity": {
            "maximum_count": c.population.maximum_count,
            "maximum_parameters": c.architecture_mutation.maximum_parameters,
            "maximum_logical_genome_bytes": c.execution.maximum_logical_genome_bytes,
            "maximum_allocated_genome_bytes": c.execution.maximum_allocated_genome_bytes,
            "maximum_total_bytes": c.execution.maximum_total_bytes,
            "checkpoint_retained_bytes": c.execution.checkpoint_retained_bytes,
            "command_queue_capacity": c.execution.command_queue_capacity,
            "control_queue_capacity": c.execution.control_queue_capacity,
            "render_queue_capacity": c.execution.render_queue_capacity,
        },
        "provenance": {
            "seed": c.seed,
            "founders": c.population.initial_count,
            "initializer": c.controller.initializer,
            "rng": c.mutation.rng,
            "command_durability": c.execution.command_durability,
            "interventions": interventions,
            "source_path": c.sources.path,
        },
    })
}

/// A run manifest (Appendix B.1), grouped as the appendix groups it. It is
/// not part of the report: it holds the host, the build and wall time.
fn manifest(
    placement: Placement<'_>,
    config: Option<&ValidatedConfig>,
    result: &RunResult,
    execution: &Execution<'_>,
    host: &Host,
) -> serde_json::Value {
    let Placement {
        experiment,
        ordinal,
        condition,
        split,
        seed,
    } = placement;
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs());
    let model = config.map(|config| {
        config_groups(
            config,
            experiment.spec.ticks,
            execution.book.map_or(0, CommandBook::admitted),
        )
    });
    let ticks_per_second = (execution.wall_seconds > 0.0 && result.tick > 0)
        .then(|| real(result.tick) / execution.wall_seconds);
    let job_id = experiment.job_id(ordinal, &condition.name, split, seed);
    let mut manifest = serde_json::json!({
        "schema": MANIFEST_SCHEMA,
        "identity": {
            "run": format!("{}/{ordinal}", experiment.spec.name),
            "job_id": job_id.to_hex(),
            "experiment": experiment.spec.name,
            "experiment_identity": experiment.identity.to_hex(),
            "ordinal": ordinal,
            "condition": condition.name,
            "ablation": condition.ablation,
            "split": split,
            "seed": seed,
            "parent": serde_json::Value::Null,
            "created_unix_seconds": created,
        },
        "source": source_group(),
        "hardware": {
            "host": host,
            "cpu_workers": execution.cpu_workers,
            "controllers": execution.controllers,
        },
        "results": {
            "result": result,
            "wall_seconds": execution.wall_seconds,
            "ticks_per_second": ticks_per_second,
        },
        "artifacts": [{
            "path": execution.records,
            "sha256": execution.records_sha256,
        }],
    });
    if let (Some(serde_json::Value::Object(groups)), serde_json::Value::Object(out)) =
        (model, &mut manifest)
    {
        out.extend(groups);
    }
    if let Some(transplant) = &condition.transplant {
        manifest["identity"]["parent"] = transplant_parent(transplant);
        manifest["identity"]["session"] = serde_json::json!(
            execution
                .book
                .map(|book| book.session().get())
                .or_else(|| execution.founding.map(|founding| founding.session))
        );
        manifest["provenance"]["transplant"] = serde_json::json!(transplant);
        if let Some(founding) = execution.founding {
            manifest["provenance"]["founding_transplant"] = serde_json::json!(founding);
            manifest["provenance"]["host_founders"] = serde_json::json!(founding.host.founders);
            manifest["provenance"]["founders"] = serde_json::json!(
                founding
                    .host
                    .founders
                    .checked_sub(founding.graft.displaced_organisms)
                    .and_then(|survivors| survivors.checked_add(founding.graft.organisms))
            );
        }
    }
    if !condition.interventions.is_empty() {
        // A declared manipulation is not proof it applied: an early ending,
        // missing donor or capacity refusal can leave it cancelled or zero.
        // Keep the authoritative book's receipts alongside the declaration.
        manifest["provenance"]["scheduled_interventions"] =
            serde_json::json!(condition.interventions);
        manifest["provenance"]["interventions"] =
            serde_json::json!(execution.book.map(CommandBook::admitted));
        manifest["provenance"]["intervention_outcomes"] =
            serde_json::json!(execution.book.map(intervention_outcomes));
    }
    if let Some(region) = experiment.spec.measurement_region {
        manifest["provenance"]["measurement_region"] = serde_json::json!(region);
    }
    if experiment.spec.regional_metrics {
        manifest["provenance"]["regional_metrics"] = serde_json::json!(true);
    }
    manifest
}

fn transplant_parent(transplant: &FoundingTransplant) -> serde_json::Value {
    serde_json::json!({"kind": "package", "transplant": transplant})
}

/// Bind a recorded treatment to the design without opening its original package.
/// Analysis and imported experiments must remain usable after inputs move, while
/// a declaration for another package or component selection must never pool.
pub(crate) fn check_transplant_provenance(
    manifest: &serde_json::Value,
    expected: Option<&FoundingTransplant>,
) -> Result<(), String> {
    let provenance = &manifest["provenance"];
    let declared = provenance.get("transplant");
    let observed = provenance.get("founding_transplant");
    let parent = &manifest["identity"]["parent"];
    let Some(expected) = expected else {
        if declared.is_some() || observed.is_some() || !parent.is_null() {
            return Err("manifest declares a transplant absent from the condition".into());
        }
        return Ok(());
    };
    let declared: FoundingTransplant = serde_json::from_value(
        declared
            .cloned()
            .ok_or_else(|| "manifest omits the condition's transplant".to_owned())?,
    )
    .map_err(|error| format!("invalid manifest transplant: {error}"))?;
    if &declared != expected || parent != &transplant_parent(expected) {
        return Err("manifest transplant differs from the condition".into());
    }
    let Some(observed) = observed else {
        if manifest["results"]["result"]["status"] != "error"
            || !manifest["identity"]["session"].is_null()
        {
            return Err("manifest has no observed founding transplant".into());
        }
        return Ok(());
    };
    let definition: FoundingTransplant = serde_json::from_value(observed["definition"].clone())
        .map_err(|error| format!("invalid observed transplant definition: {error}"))?;
    if &definition != expected
        || observed["schema"].as_str() != Some(crate::RUN_SCHEMA)
        || observed["record"].as_str() != Some("experiment-founding-transplant")
        || observed["session"].as_u64().is_none()
        || observed["session"] != manifest["identity"]["session"]
        || observed["package"]["sha256"].as_str() != Some(expected.package_sha256.as_str())
        || observed["package"]["digest"].as_str() != Some(expected.package_digest.as_str())
        || observed["host"]["config_hash"] != manifest["model"]["config_hash"]
        || observed["graft"]["contents"].as_str() != Some(expected.contents.as_str())
    {
        return Err("observed founding transplant disagrees with its declaration".into());
    }
    let host_founders = observed["host"]["founders"].as_u64();
    let founders = host_founders
        .zip(observed["graft"]["displaced_organisms"].as_u64())
        .zip(observed["graft"]["organisms"].as_u64())
        .and_then(|((host, displaced), imported)| {
            host.checked_sub(displaced)?.checked_add(imported)
        });
    if founders.is_none()
        || provenance["host_founders"].as_u64() != host_founders
        || provenance["founders"].as_u64() != founders
    {
        return Err("manifest founding population disagrees with its transplant".into());
    }
    Ok(())
}

/// A retained grafted world has a different founding state from its host's
/// configuration. It must use its bound session, never plain-run recovery.
fn retained_session(
    manifest: &serde_json::Value,
    config: &ValidatedConfig,
) -> Result<SessionId, CoreError> {
    let transplant: Option<FoundingTransplant> = manifest["provenance"]
        .get("transplant")
        .map(|value| serde_json::from_value(value.clone()))
        .transpose()
        .map_err(|error| retained_conflict(format!("invalid transplant declaration: {error}")))?;
    check_transplant_provenance(manifest, transplant.as_ref()).map_err(retained_conflict)?;
    let session = match transplant {
        Some(transplant) => transplant.session(config)?,
        None => crate::RUN_SESSION,
    };
    if (session != crate::RUN_SESSION || manifest["identity"].get("session").is_some())
        && manifest["identity"]["session"].as_u64() != Some(session.get())
    {
        return Err(retained_conflict(
            "retained-world session disagrees with its founding state",
        ));
    }
    Ok(session)
}

fn intervention_outcomes(book: &CommandBook) -> Vec<serde_json::Value> {
    book.history()
        .accepted
        .into_iter()
        .map(|(command, accepted)| {
            serde_json::json!({
                "id": command.id.get(),
                "effective_tick": accepted.effective.get(),
                "status": book.status(command.id).map(CommandState::from),
            })
        })
        .collect()
}

// ------------------------------------------------------------------ running

/// How to run an experiment's worlds. No result depends on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExperimentOptions {
    /// Threads for each run's organism phases.
    pub cpu_workers: Option<NonZeroUsize>,
    /// Where due controllers are evaluated.
    pub controllers: ControllerChoice,
}

/// Cooperative cancellation signal for supervised ensemble runs (FL-057,
/// plan §20.4). Triggering [`CancelToken::cancel`] halts queued jobs before
/// start and interrupts in-flight jobs cleanly at their next tick boundary
/// without cataloging partial runs.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
}

impl CancelToken {
    /// A fresh, uncancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cooperative cancellation across all workers sharing this token.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }

    /// Whether cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    fn as_arc(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.flag)
    }
}

/// Deterministic shard assignment `K/N` (`1 <= K <= N`, stored 0-based as
/// `index < total`) so independent workers or machines execute disjoint slices
/// of an experiment ensemble (FL-057, plan §20.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardSpec {
    /// Zero-based shard index (`0..total`).
    pub index: u32,
    /// Total shard count (`>= 1`).
    pub total: u32,
}

impl ShardSpec {
    /// Construct a shard from 1-based `one_based` in `1..=total`.
    ///
    /// # Errors
    /// Returns an error message when `total == 0`, `one_based == 0`, or
    /// `one_based > total`.
    pub fn from_one_based(one_based: u32, total: u32) -> Result<Self, String> {
        if total == 0 {
            return Err("shard total must be at least 1".to_owned());
        }
        if one_based == 0 || one_based > total {
            return Err(format!("shard index {one_based} must lie in 1..={total}"));
        }
        Ok(Self {
            index: one_based - 1,
            total,
        })
    }

    /// Whether this shard owns planned run `ordinal` (1-based). Every positive
    /// ordinal belongs to exactly one shard in `0..self.total`.
    #[must_use]
    pub const fn owns(self, ordinal: u64) -> bool {
        ordinal > 0 && ((ordinal - 1) % (self.total as u64)) == (self.index as u64)
    }
}

impl fmt::Display for ShardSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.index + 1, self.total)
    }
}

impl FromStr for ShardSpec {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let Some((lhs, rhs)) = text.split_once('/') else {
            return Err(format!("`{text}` is not `K/N` (e.g. `1/4`)"));
        };
        let one_based: u32 = lhs
            .parse()
            .map_err(|_| format!("invalid shard index `{lhs}` in `{text}`"))?;
        let total: u32 = rhs
            .parse()
            .map_err(|_| format!("invalid shard total `{rhs}` in `{text}`"))?;
        Self::from_one_based(one_based, total)
    }
}

/// Which split stage(s) of an experiment ensemble to execute (FL-057).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EnsembleStage {
    /// Run discovery, selection (if configured), held-out, and report.
    #[default]
    All,
    /// Run only discovery jobs (required before two-stage `[select]` sharding).
    DiscoveryOnly,
    /// Run only held-out jobs (requires completed discovery catalog).
    HeldOutOnly,
}

impl EnsembleStage {
    /// Canonical kebab-case stage label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::DiscoveryOnly => "discovery",
            Self::HeldOutOnly => "held-out",
        }
    }
}

impl fmt::Display for EnsembleStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EnsembleStage {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "all" => Ok(Self::All),
            "discovery" => Ok(Self::DiscoveryOnly),
            "held-out" => Ok(Self::HeldOutOnly),
            _ => Err(format!(
                "`{text}` is not a stage: expected `all`, `discovery`, or `held-out`"
            )),
        }
    }
}

/// A completed experiment world's normal run directory and exact final
/// checkpoint. The path is relative to the experiment directory. Continuing
/// that run does not change which checkpoint the experiment result references.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct RetainedWorld {
    /// Relative path of the ordinary run directory.
    pub path: String,
    /// Sequence in that run's chunk store.
    pub checkpoint: u64,
    /// The committed tick of the experiment result.
    pub tick: u64,
    /// SHA-256 of the exact resumable checkpoint container.
    pub checkpoint_sha256: String,
    /// Scientific world digest at that boundary.
    pub world_digest: String,
}

fn retained_conflict(detail: impl Into<String>) -> CoreError {
    CoreError::StateConflict {
        operation: "retain experiment world",
        detail: detail.into(),
    }
}

/// A fresh attempt is a new directory, including after a process crash. An
/// interrupted experiment has no complete observer tally to resume, so reusing
/// its partial world would silently change the reported scientific measures.
fn retained_attempt(runs: &Path, ordinal: u64) -> Result<PathBuf, CoreError> {
    let mut attempt = 1_u64;
    loop {
        let path = runs.join(format!("world-{ordinal:06}-{attempt:06}"));
        match std::fs::symlink_metadata(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(path),
            Err(error) => {
                return Err(RecordFile::storage_error(
                    &path,
                    "inspect retained world attempt",
                    &error,
                ));
            }
            Ok(_) => {
                attempt = attempt.checked_add(1).ok_or(CoreError::Overflow {
                    quantity: "retained world attempt",
                })?;
            }
        }
    }
}

fn retained_from_manifest(row: &CatalogedRun) -> Result<Option<RetainedWorld>, CoreError> {
    let manifest: serde_json::Value = serde_json::from_str(&row.manifest)
        .map_err(|error| retained_conflict(format!("run {} manifest: {error}", row.ordinal)))?;
    let Some(artifacts) = manifest
        .get("artifacts")
        .and_then(serde_json::Value::as_array)
    else {
        return Ok(None);
    };
    let mut worlds = artifacts
        .iter()
        .filter(|artifact| artifact["kind"] == "world");
    let Some(artifact) = worlds.next() else {
        return Ok(None);
    };
    if worlds.next().is_some() {
        return Err(retained_conflict(format!(
            "run {} declares more than one retained world",
            row.ordinal
        )));
    }
    let world: RetainedWorld = serde_json::from_value(artifact.clone())
        .map_err(|error| retained_conflict(format!("run {} world: {error}", row.ordinal)))?;
    let prefix = format!("{RUNS_DIR}/world-{:06}-", row.ordinal);
    let attempt = world
        .path
        .strip_prefix(&prefix)
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|attempt| *attempt > 0);
    if attempt.is_none_or(|attempt| world.path != format!("{prefix}{attempt:06}")) {
        return Err(retained_conflict(format!(
            "run {} has an invalid retained-world path {}",
            row.ordinal, world.path
        )));
    }
    let result: RunResult = serde_json::from_str(&row.result)
        .map_err(|error| retained_conflict(format!("run {} result: {error}", row.ordinal)))?;
    if result.tick != world.tick || result.digest.as_ref() != Some(&world.world_digest) {
        return Err(retained_conflict(format!(
            "run {} retained world disagrees with its cataloged result",
            row.ordinal
        )));
    }
    Ok(Some(world))
}

/// Bind the reference to this run's configuration and exact cataloged checkpoint.
fn retained_input(
    directory: &Path,
    row: &CatalogedRun,
    world: &RetainedWorld,
) -> Result<(ChunkStore, ValidatedConfig, flife_store::IndexedCheckpoint), CoreError> {
    let run_dir = directory.join(&world.path);
    if !std::fs::symlink_metadata(directory.join(RUNS_DIR)).is_ok_and(|metadata| metadata.is_dir())
        || !std::fs::symlink_metadata(&run_dir).is_ok_and(|metadata| metadata.is_dir())
        || !std::fs::symlink_metadata(run_dir.join(STORE_DIR))
            .is_ok_and(|metadata| metadata.is_dir())
    {
        return Err(retained_conflict(format!(
            "run {} retained world is missing or is not a directory: {}",
            row.ordinal,
            run_dir.display()
        )));
    }
    for file in [CONFIG_FILE, CATALOG_FILE] {
        let path = run_dir.join(file);
        if !std::fs::symlink_metadata(&path).is_ok_and(|meta| meta.is_file()) {
            return Err(retained_conflict(format!(
                "invalid retained world file {}",
                path.display()
            )));
        }
    }
    let config = read_config(&run_dir)?;
    if config.config_hash().to_hex() != row.config_hash {
        return Err(retained_conflict(format!(
            "run {} retained world has another configuration",
            row.ordinal
        )));
    }
    let manifest: serde_json::Value = serde_json::from_str(&row.manifest)
        .map_err(|error| retained_conflict(format!("run {} manifest: {error}", row.ordinal)))?;
    let session = retained_session(&manifest, &config)?;
    let store = ChunkStore::open_existing(run_dir.join(STORE_DIR), StoreDurability::PowerLoss)?;
    let checkpoint = on_plain_thread("read retained checkpoint", || {
        CommandJournal::read_indexed_checkpoint(
            &run_dir.join(CATALOG_FILE),
            session,
            config.config_hash(),
            world.checkpoint,
        )
    })?
    .filter(|checkpoint| {
        checkpoint.tick.get() == world.tick && checkpoint.digest.to_hex() == world.checkpoint_sha256
    })
    .ok_or_else(|| {
        retained_conflict(format!(
            "run {} retained checkpoint is absent from its run catalog",
            row.ordinal
        ))
    })?;
    Ok((store, config, checkpoint))
}

fn verify_retained_world(
    directory: &Path,
    row: &CatalogedRun,
    world: &RetainedWorld,
) -> Result<(), CoreError> {
    let (store, _, indexed) = retained_input(directory, row, world)?;
    if store.verify(world.checkpoint)? != indexed.digest {
        return Err(retained_conflict(format!(
            "run {} retained checkpoint {} changed",
            row.ordinal, world.checkpoint
        )));
    }
    Ok(())
}

fn retain_finished(
    finished: &Finished,
    run_dir: &Path,
    job_id: Sha256Digest,
) -> Result<Option<RetainedWorld>, CoreError> {
    // Stop-and-preserve faults deliberately do not checkpoint a new final
    // state. Keep their error result, but never advertise a resumable ending.
    if matches!(&finished.stop, Stop::Failed { stopped: true, .. }) {
        return Ok(None);
    }
    if finished.closed.book.is_closed() {
        return Err(retained_conflict(
            "the completed world has a closed command book",
        ));
    }
    let world = &finished.closed.world;
    let book = &finished.closed.book;
    let checkpoints = on_plain_thread("read retained world checkpoint", || {
        let mut journal = CommandJournal::open(&run_dir.join(CATALOG_FILE))?;
        journal.open_run(book.session(), book.revision())?;
        journal.checkpoints()
    })?;
    let checkpoint = checkpoints
        .last()
        .filter(|checkpoint| checkpoint.tick == world.tick())
        .ok_or_else(|| retained_conflict("the completed world has no final checkpoint"))?;
    let mut store = ChunkStore::open(run_dir.join(STORE_DIR), StoreDurability::PowerLoss)?;
    let digest = store.verify(checkpoint.sequence)?;
    if digest != checkpoint.digest {
        return Err(retained_conflict(
            "the final checkpoint disagrees with its index",
        ));
    }
    store.pin(checkpoint.sequence, &job_id)?;
    let name = run_dir
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| retained_conflict("the retained-world directory has no UTF-8 name"))?;
    Ok(Some(RetainedWorld {
        path: format!("{RUNS_DIR}/{name}"),
        checkpoint: checkpoint.sequence,
        tick: world.tick().get(),
        checkpoint_sha256: digest.to_hex(),
        world_digest: world.digest().to_hex(),
    }))
}

/// Execution options for [`run_ensemble`] (FL-057, plan §20.4).
#[derive(Debug, Clone)]
pub struct EnsembleOptions {
    /// Threads for each run's organism phases. `None` shares `auto_workers`
    /// across admitted jobs when `parallel > 1`; an explicitly sequential
    /// request retains each condition's configured worker count.
    pub cpu_workers: Option<NonZeroUsize>,
    /// Where due controllers are evaluated.
    pub controllers: ControllerChoice,
    /// Maximum concurrent independent jobs supervised under Asupersync (default
    /// `1`). Automatic parallel execution also caps this at `auto_workers`.
    pub parallel: NonZeroUsize,
    /// Optional shared allowance for concurrent worlds' declared
    /// `execution.maximum_total_bytes` reservations. Each slot reserves the
    /// largest allowance among this stage's pending conditions. This bounds
    /// world reservations, not total process resident memory.
    /// Pending package-founded conditions are unsupported because restoring
    /// their donor worlds cannot be bounded by the host reservation.
    pub memory_budget_bytes: Option<NonZeroU64>,
    /// Optional deterministic `K/N` shard filter.
    pub shard: Option<ShardSpec>,
    /// Which ensemble stage(s) to execute.
    pub stage: EnsembleStage,
    /// Optional shard directories to verify and import before running/reporting.
    pub imports: Vec<PathBuf>,
    /// Assemble `report.json` strictly from cataloged/imported runs without
    /// executing missing jobs (refuses if any planned run is missing).
    pub report_only: bool,
    /// Preserve completed worlds as ordinary run directories for inspection,
    /// branching, discoveries and continuation. Interrupted jobs still restart
    /// from founding; their unadvertised attempts are never overwritten.
    pub retain_worlds: bool,
    /// Optional cooperative cancellation signal.
    pub cancel: Option<CancelToken>,
}

impl Default for EnsembleOptions {
    fn default() -> Self {
        Self {
            cpu_workers: None,
            controllers: ControllerChoice::Auto,
            parallel: NonZeroUsize::MIN,
            memory_budget_bytes: None,
            shard: None,
            stage: EnsembleStage::All,
            imports: Vec::new(),
            report_only: false,
            retain_worlds: false,
            cancel: None,
        }
    }
}

/// Summary of verified durable shard imports (FL-057).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ImportSummary {
    /// Number of shard directories inspected.
    pub shards: usize,
    /// New runs verified and imported into the destination catalog.
    pub imported: usize,
    /// Runs already cataloged with matching identity and SHA-256 (idempotent).
    pub skipped_existing: usize,
}

/// Terminal outcome of [`run_ensemble`] (FL-057).
#[derive(Debug, Clone, PartialEq)]
pub enum EnsembleOutcome {
    /// All planned runs are durably cataloged and `report.json` was written.
    Complete(Box<Report>),
    /// A partial slice (`--shard` or `--stage`) finished durably; no premature
    /// `report.json` was written.
    Partial {
        /// Shard filter applied, if any.
        shard: Option<ShardSpec>,
        /// Stage executed.
        stage: EnsembleStage,
        /// Total runs durably cataloged in this directory.
        cataloged: usize,
        /// Runs executed during this invocation.
        executed: usize,
        /// Assigned runs already cataloged and skipped.
        skipped: usize,
    },
    /// Cooperative cancellation stopped execution cleanly; all completed runs
    /// remain durable and resumable, and cancelled runs were not cataloged.
    Cancelled {
        /// Total runs durably cataloged in this directory.
        cataloged: usize,
        /// Runs completed and cataloged before cancellation.
        executed: usize,
        /// In-flight jobs interrupted cleanly at a tick boundary.
        cancelled: usize,
    },
}

/// One line of `flife experiment`'s output.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case", tag = "record")]
pub enum ExperimentRecord {
    /// What is about to run.
    ExperimentStart {
        /// [`EXPERIMENT_SCHEMA`].
        schema: &'static str,
        /// The experiment's name.
        name: String,
        /// Its identity.
        experiment: String,
        /// Its conditions, in order.
        conditions: Vec<String>,
        /// Runs already cataloged, which will not run again.
        cataloged: usize,
    },
    /// Verified shard directories imported into this experiment directory.
    ExperimentImport {
        /// [`EXPERIMENT_SCHEMA`].
        schema: &'static str,
        /// Counts of shards, newly imported runs, and idempotent skips.
        summary: ImportSummary,
    },
    /// Operational worker admission for a nonempty execution stage. These
    /// host-dependent choices do not enter job identities or scientific reports.
    ExperimentWorkers {
        /// [`EXPERIMENT_SCHEMA`].
        schema: &'static str,
        /// `discovery` or `held-out`.
        split: &'static str,
        /// Assigned jobs that are not already cataloged.
        pending: usize,
        /// Requested maximum concurrent worlds.
        requested_parallel: usize,
        /// Concurrent-world limit after pending-job, CPU and memory caps.
        admitted_parallel: usize,
        /// Worker allowance for each world's organism phases. `None` means an
        /// explicitly sequential request uses each condition's configuration.
        cpu_workers_per_run: Option<usize>,
        /// Shared host budget for automatic parallel execution; absent for
        /// explicit per-world overrides and configuration-driven sequential runs.
        automatic_worker_budget: Option<usize>,
        /// Optional aggregate allowance for declared world memory reservations.
        #[serde(skip_serializing_if = "Option::is_none")]
        memory_budget_bytes: Option<u64>,
        /// Largest declared allowance among the pending conditions, or zero
        /// when no pending condition has a valid world configuration.
        #[serde(skip_serializing_if = "Option::is_none")]
        memory_per_world_bytes: Option<u64>,
        /// Per-world reservation times the final admitted concurrency.
        #[serde(skip_serializing_if = "Option::is_none")]
        memory_reserved_bytes: Option<u64>,
    },
    /// A cataloged job's final world, verified at its original checkpoint even
    /// if that run directory has subsequently been continued.
    ExperimentWorld {
        /// [`EXPERIMENT_SCHEMA`].
        schema: &'static str,
        /// The job's ordinal.
        ordinal: u64,
        /// Its normal run directory and the exact retained checkpoint.
        world: RetainedWorld,
    },
    /// A run ended and was cataloged.
    ExperimentRun {
        /// [`EXPERIMENT_SCHEMA`].
        schema: &'static str,
        /// Its ordinal.
        ordinal: u64,
        /// Its deterministic content-addressed job identity (FL-057).
        job_id: String,
        /// Its condition.
        condition: String,
        /// `discovery` or `held-out`.
        split: &'static str,
        /// Its seed.
        seed: u64,
        /// Its result.
        result: Box<RunResult>,
        /// Wall-clock seconds it took. Not scientific state.
        wall_seconds: f64,
    },
    /// The selection rule picked a condition from the discovery runs.
    ExperimentSelect {
        /// [`EXPERIMENT_SCHEMA`].
        schema: &'static str,
        /// What was picked, and from what.
        selection: Selection,
    },
    /// A shard or single-stage slice finished durably without writing a final report.
    ExperimentPartial {
        /// [`EXPERIMENT_SCHEMA`].
        schema: &'static str,
        /// Shard specification, if any (`K/N`).
        shard: Option<String>,
        /// Stage executed (`all`, `discovery`, `held-out`).
        stage: &'static str,
        /// Total runs durably cataloged in this directory.
        cataloged: usize,
        /// Runs executed during this invocation.
        executed: usize,
        /// Assigned runs already cataloged and skipped.
        skipped: usize,
    },
    /// Execution stopped early under cooperative cancellation; durable progress
    /// is preserved for clean resumption.
    ExperimentCancelled {
        /// [`EXPERIMENT_SCHEMA`].
        schema: &'static str,
        /// Total runs durably cataloged in this directory.
        cataloged: usize,
        /// Runs completed before cancellation.
        executed: usize,
        /// In-flight jobs interrupted cleanly.
        cancelled: usize,
    },
    /// The experiment's report was written.
    ExperimentEnd {
        /// [`EXPERIMENT_SCHEMA`].
        schema: &'static str,
        /// Runs cataloged.
        runs: usize,
        /// Of those, runs that reached their tick.
        complete: usize,
        /// Of those, runs with no organism alive at the end.
        extinct: usize,
        /// The report file.
        report: String,
        /// Its SHA-256.
        report_sha256: String,
    },
}

/// Bound the recording buffer independently of run duration and record count.
/// Serialization writes directly into it, including records larger than the buffer.
const RECORD_BUFFER_BYTES: usize = 64 * 1024;

/// Hash only bytes accepted by the writer, including short writes. Publication
/// still requires the buffered bytes to be flushed and the file to be synced.
struct HashedWriter<W> {
    writer: W,
    hash: Sha256Stream,
}

impl<W: Write> Write for HashedWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let written = self.writer.write(bytes)?;
        self.hash.update(&bytes[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }
}

fn write_record(output: &mut impl Write, record: &impl Serialize) -> Result<(), serde_json::Error> {
    serde_json::to_writer(&mut *output, record)?;
    output.write_all(b"\n").map_err(serde_json::Error::io)
}

/// An artifact is visible under its final name only after its complete contents
/// are synced. Interrupted jobs leave no published records or catalog row; a
/// process crash can leave a partial file, which the same job replaces on retry.
struct RecordFile {
    path: PathBuf,
    temporary: PathBuf,
    output: Option<BufWriter<HashedWriter<std::fs::File>>>,
    error: Option<CoreError>,
    published: bool,
}

impl RecordFile {
    fn create(path: &Path) -> Result<Self, CoreError> {
        let temporary = path.with_extension("partial");
        let file = std::fs::File::create(&temporary)
            .map_err(|error| Self::storage_error(path, "create experiment records", &error))?;
        Ok(Self {
            path: path.to_owned(),
            temporary,
            output: Some(BufWriter::with_capacity(
                RECORD_BUFFER_BYTES,
                HashedWriter {
                    writer: file,
                    hash: Sha256Stream::new(),
                },
            )),
            error: None,
            published: false,
        })
    }

    fn storage_error(path: &Path, operation: &'static str, error: &std::io::Error) -> CoreError {
        CoreError::StorageFailed {
            operation,
            path: path.display().to_string(),
            reason: error.to_string(),
        }
    }

    fn record(&mut self, record: &impl Serialize) {
        if self.error.is_some() {
            return;
        }
        let result = self
            .output
            .as_mut()
            .ok_or_else(|| CoreError::StateConflict {
                operation: "write experiment records",
                detail: "the record file has already been sealed".to_owned(),
            })
            .and_then(|output| {
                write_record(output, record).map_err(|error| {
                    if error.is_io() {
                        CoreError::StorageFailed {
                            operation: "write experiment records",
                            path: self.path.display().to_string(),
                            reason: error.to_string(),
                        }
                    } else {
                        CoreError::StateConflict {
                            operation: "serialize experiment record",
                            detail: error.to_string(),
                        }
                    }
                })
            });
        if let Err(error) = result {
            self.error = Some(error);
        }
    }

    fn finish(&mut self) -> Result<Sha256Digest, CoreError> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        let mut output = self.output.take().ok_or_else(|| CoreError::StateConflict {
            operation: "publish experiment records",
            detail: "the record file has already been sealed".to_owned(),
        })?;
        output
            .flush()
            .map_err(|error| Self::storage_error(&self.path, "flush experiment records", &error))?;
        output
            .get_ref()
            .writer
            .sync_all()
            .map_err(|error| Self::storage_error(&self.path, "sync experiment records", &error))?;
        let (output, _) = output.into_parts();
        let hash = output.hash.finish();
        drop(output.writer);
        std::fs::rename(&self.temporary, &self.path).map_err(|error| {
            Self::storage_error(&self.path, "publish experiment records", &error)
        })?;
        self.published = true;
        sync_artifact_directory(self.path.parent().unwrap_or_else(|| Path::new(".")))?;
        Ok(hash)
    }
}

impl Drop for RecordFile {
    fn drop(&mut self) {
        // Discard unwritten buffered bytes on cancellation or failure. The
        // final artifact is untouched; only this job's temporary is removed.
        if let Some(output) = self.output.take() {
            let (file, _) = output.into_parts();
            drop(file);
        }
        if !self.published {
            let _ = std::fs::remove_file(&self.temporary);
        }
    }
}

/// Persist published directory entries before recording their success.
fn sync_artifact_directory(directory: &Path) -> Result<(), CoreError> {
    std::fs::File::open(directory)
        .and_then(|dir| dir.sync_all())
        .map_err(|error| RecordFile::storage_error(directory, "sync experiment artifacts", &error))
}

/// Write `bytes` to `path` through a temporary file, flushed, then renamed.
fn write_durably(path: &Path, bytes: &[u8]) -> Result<(), CoreError> {
    let failed = |operation: &'static str, error: std::io::Error| CoreError::StorageFailed {
        operation,
        path: path.display().to_string(),
        reason: error.to_string(),
    };
    let temporary = path.with_extension("partial");
    let mut file =
        std::fs::File::create(&temporary).map_err(|error| failed("create file", error))?;
    file.write_all(bytes)
        .map_err(|error| failed("write file", error))?;
    file.sync_all()
        .map_err(|error| failed("flush file", error))?;
    drop(file);
    std::fs::rename(&temporary, path).map_err(|error| failed("rename file", error))?;
    sync_artifact_directory(path.parent().unwrap_or_else(|| Path::new(".")))
}

/// A planned run.
#[derive(Debug, Clone, Copy)]
struct Planned {
    ordinal: u64,
    condition: usize,
    split: &'static str,
    seed: u64,
}

/// Run `experiment` in `directory`, creating it if needed, or continuing
/// the experiment it already catalogs: every run not yet cataloged, then
/// the report. Each record goes to `emit`.
///
/// # Errors
/// [`CoreError::StateConflict`] for a directory holding another experiment
/// or other files; the catalog's storage errors; a failure to write a
/// record file or the report. A run's own failure is cataloged, not
/// returned.
pub fn experiment(
    experiment: &Experiment,
    directory: &Path,
    options: ExperimentOptions,
    emit: impl FnMut(&ExperimentRecord),
) -> Result<Report, CoreError> {
    let ensemble = EnsembleOptions {
        cpu_workers: options.cpu_workers,
        controllers: options.controllers,
        ..EnsembleOptions::default()
    };
    match run_ensemble(experiment, directory, &ensemble, emit)? {
        EnsembleOutcome::Complete(report) => Ok(*report),
        EnsembleOutcome::Partial { .. } | EnsembleOutcome::Cancelled { .. } => {
            Err(CoreError::StateConflict {
                operation: "run experiment",
                detail: "unsharded non-cancellable experiment did not complete".to_owned(),
            })
        }
    }
}

/// The catalog, run records, retained worlds and final report share one writer.
/// Keep this guard alive until the catalog and every worker have been dropped.
struct ExperimentWriter {
    directory: PathBuf,
    lock: std::fs::File,
}

impl ExperimentWriter {
    fn open(directory: &Path) -> Result<Self, CoreError> {
        // Refusing an unrelated directory must not leave even a lock file in it.
        Self::check_directory(directory)?;
        std::fs::create_dir_all(directory).map_err(|error| {
            RecordFile::storage_error(directory, "create experiment directory", &error)
        })?;
        let lock_path = directory.join(WRITER_LOCK_FILE);
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .map_err(|error| {
                RecordFile::storage_error(&lock_path, "open experiment lock", &error)
            })?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(CoreError::StateConflict {
                    operation: "open experiment directory",
                    detail: format!("another writer holds {}", directory.display()),
                });
            }
            Err(std::fs::TryLockError::Error(error)) => {
                return Err(RecordFile::storage_error(
                    &lock_path,
                    "lock experiment directory",
                    &error,
                ));
            }
        }
        let writer = Self {
            directory: directory.to_path_buf(),
            lock,
        };
        // A competing creator may have populated the directory since preflight.
        Self::check_directory(directory)?;
        Ok(writer)
    }

    fn check_directory(directory: &Path) -> Result<(), CoreError> {
        if !directory.exists() || directory.join(EXPERIMENT_CATALOG_FILE).exists() {
            return Ok(());
        }
        let entries = std::fs::read_dir(directory).map_err(|error| {
            RecordFile::storage_error(directory, "read experiment directory", &error)
        })?;
        for entry in entries {
            let entry = entry.map_err(|error| {
                RecordFile::storage_error(directory, "read experiment directory", &error)
            })?;
            if entry.file_name().to_str() == Some(WRITER_LOCK_FILE) {
                continue;
            }
            return Err(CoreError::StateConflict {
                operation: "create experiment directory",
                detail: format!(
                    "{} holds files but no experiment catalog",
                    directory.display()
                ),
            });
        }
        Ok(())
    }
}

impl Drop for ExperimentWriter {
    fn drop(&mut self) {
        // A helper spawned on another thread may transiently inherit the open
        // file description. Explicit unlock keeps it from prolonging the lease.
        let _ = self.lock.unlock();
    }
}

/// Open the catalog only while its directory's writer lease is held. Initialize
/// it before `runs/` so a crash before the catalog exists leaves only the lock.
fn open_experiment_dir(
    experiment: &Experiment,
    writer: &ExperimentWriter,
) -> Result<(PathBuf, ExperimentCatalog), CoreError> {
    let directory = &writer.directory;
    let catalog_path = directory.join(EXPERIMENT_CATALOG_FILE);
    let catalog = ExperimentCatalog::open(
        &catalog_path,
        &experiment.identity.to_hex(),
        &experiment.design,
    )?;
    let runs_dir = directory.join(RUNS_DIR);
    std::fs::create_dir_all(&runs_dir).map_err(|error| CoreError::StorageFailed {
        operation: "create experiment directory",
        path: runs_dir.display().to_string(),
        reason: error.to_string(),
    })?;
    Ok((runs_dir, catalog))
}

/// Verify and durably import completed runs from one or more independent shard
/// experiment directories into `directory` (FL-057, plan §20.4).
///
/// Every imported shard must match `experiment.identity()` and
/// `experiment.design()` verbatim, and every imported run's `(ordinal,
/// condition, split, seed, config_hash, job_id)` and `runs/run-NNNNNN.ndjson`
/// SHA-256 are verified before committing durably to `directory`. Re-importing
/// an already-present run is idempotent. Independently repeated jobs may vary in
/// execution metadata when their scientific records, outcomes and declared artifacts
/// agree. The destination retains its original evidence or the first verified donor.
///
/// # Errors
/// [`CoreError::StateConflict`] when another writer holds the destination,
/// for experiment identity mismatch, tampered or
/// missing records, unexpected ordinals/conditions, or conflicting duplicates;
/// [`CoreError::StorageFailed`] for I/O errors.
pub fn import_shards(
    experiment: &Experiment,
    directory: &Path,
    shard_dirs: &[PathBuf],
) -> Result<ImportSummary, CoreError> {
    let writer = ExperimentWriter::open(directory)?;
    let (runs_dir, mut catalog) = open_experiment_dir(experiment, &writer)?;
    import_shards_into(experiment, directory, &runs_dir, &mut catalog, shard_dirs)
        .map(|(summary, _)| summary)
}

/// Verified import payload ready to commit durably into the destination
/// directory and catalog (all schema, identity, `RunResult`, manifest, and
/// record-file SHA-256 checks passed before any artifact or catalog row is published).
struct VerifiedImport<'a> {
    row: &'a CatalogedRun,
    files: Option<ImportFiles>,
}

struct ImportFiles {
    file_name: String,
    staged: Option<tempfile::TempPath>,
    world: Option<retained_import::StagedWorld>,
}

/// Stream the exact bytes used for publication through the digest. A sink
/// verifies an already present file without retaining its contents in memory.
fn copy_checked_records(
    source: &Path,
    writer: impl Write,
    expected: &str,
) -> Result<(), CoreError> {
    let mut input = std::fs::File::open(source).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            CoreError::StateConflict {
                operation: "verify experiment records",
                detail: format!("missing records {}", source.display()),
            }
        } else {
            RecordFile::storage_error(source, "open experiment records", &error)
        }
    })?;
    let mut output = HashedWriter {
        writer,
        hash: Sha256Stream::new(),
    };
    std::io::copy(&mut input, &mut output)
        .map_err(|error| RecordFile::storage_error(source, "stream experiment records", &error))?;
    let actual = output.hash.finish().to_hex();
    if actual != expected {
        return Err(CoreError::StateConflict {
            operation: "verify experiment records",
            detail: format!(
                "records {} SHA-256 mismatch: expected {expected}, found {actual}",
                source.display()
            ),
        });
    }
    Ok(())
}

/// Stage missing artifacts on the destination filesystem. Closing each file
/// bounds memory and open descriptors as the batch grows. A failed check
/// drops all staged paths without publishing any run.
fn stage_import_records(
    source: &Path,
    directory: &Path,
    file_name: &str,
    expected: &str,
) -> Result<Option<tempfile::TempPath>, CoreError> {
    let dest = directory.join(file_name);
    if dest
        .try_exists()
        .map_err(|error| RecordFile::storage_error(&dest, "inspect destination records", &error))?
    {
        copy_checked_records(source, std::io::sink(), expected)?;
        copy_checked_records(&dest, std::io::sink(), expected)?;
        return Ok(None);
    }
    let mut file = tempfile::Builder::new()
        .prefix(".flife-import-")
        .tempfile_in(directory)
        .map_err(|error| RecordFile::storage_error(&dest, "stage import records", &error))?;
    copy_checked_records(source, &mut file, expected)?;
    file.as_file()
        .sync_all()
        .map_err(|error| RecordFile::storage_error(&dest, "sync staged records", &error))?;
    Ok(Some(file.into_temp_path()))
}

fn publish_import_records(
    staged: Option<tempfile::TempPath>,
    dest: &Path,
    expected: &str,
) -> Result<(), CoreError> {
    if let Some(staged) = staged {
        match staged.persist_noclobber(dest) {
            Ok(()) => return Ok(()),
            Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(RecordFile::storage_error(
                    dest,
                    "publish imported records",
                    &error.error,
                ));
            }
        }
    }
    // Concurrent imports and duplicate shards may publish the same ordinal.
    // Reuse their final file only if the bytes agree.
    copy_checked_records(dest, std::io::sink(), expected)
}

fn verify_import_row<'a>(
    experiment: &Experiment,
    planned: &Planned,
    shard_dir: &Path,
    dest_runs_dir: &Path,
    existing_by_ordinal: &BTreeMap<u64, CatalogedRun>,
    staged_by_ordinal: &BTreeMap<u64, (&'a CatalogedRun, &'a Path)>,
    row: &'a CatalogedRun,
) -> Result<VerifiedImport<'a>, CoreError> {
    let condition = experiment
        .conditions
        .get(planned.condition)
        .ok_or_else(|| spec_error("conditions", format!("no condition {}", planned.condition)))?;
    if row.condition != condition.name || row.split != planned.split || row.seed != planned.seed {
        return Err(CoreError::StateConflict {
            operation: "import experiment shard",
            detail: format!(
                "shard {} run {} claims ({}, {}, seed {}), expected ({}, {}, seed {})",
                shard_dir.display(),
                row.ordinal,
                row.condition,
                row.split,
                row.seed,
                condition.name,
                planned.split,
                planned.seed
            ),
        });
    }
    let expected_config = experiment.configuration(planned.condition, planned.seed)?;
    let expected_config_hash = expected_config.config_hash().to_hex();
    if row.config_hash != expected_config_hash {
        return Err(CoreError::StateConflict {
            operation: "import experiment shard",
            detail: format!(
                "shard {} run {} config_hash {} does not match specification {}",
                shard_dir.display(),
                row.ordinal,
                row.config_hash,
                expected_config_hash
            ),
        });
    }
    let parsed_result: RunResult =
        serde_json::from_str(&row.result).map_err(|error| CoreError::StateConflict {
            operation: "import experiment shard",
            detail: format!(
                "shard {} run {} result is invalid RunResult JSON: {error}",
                shard_dir.display(),
                row.ordinal
            ),
        })?;
    if parsed_result.status != row.status {
        return Err(CoreError::StateConflict {
            operation: "import experiment shard",
            detail: format!(
                "shard {} run {} status `{}` disagrees with result status `{}`",
                shard_dir.display(),
                row.ordinal,
                row.status,
                parsed_result.status
            ),
        });
    }
    check_declared_result(
        &parsed_result,
        experiment.measures(),
        experiment.spec.measurement_region,
    )
    .and_then(|()| check_region_cells(&parsed_result, &expected_config))
    .map_err(|detail| CoreError::StateConflict {
        operation: "import experiment shard",
        detail: format!("shard {} run {} {detail}", shard_dir.display(), row.ordinal),
    })?;
    let expected_exp_id = experiment.identity.to_hex();
    let expected_job_id = experiment
        .job_id(
            planned.ordinal,
            &condition.name,
            planned.split,
            planned.seed,
        )
        .to_hex();
    let manifest_val: serde_json::Value =
        serde_json::from_str(&row.manifest).map_err(|error| CoreError::StateConflict {
            operation: "import experiment shard",
            detail: format!(
                "shard {} run {} manifest is invalid JSON: {error}",
                shard_dir.display(),
                row.ordinal
            ),
        })?;
    let manifest_conflict = |detail: String| CoreError::StateConflict {
        operation: "import experiment shard",
        detail: format!("shard {} run {} {detail}", shard_dir.display(), row.ordinal),
    };
    let identity = manifest_val.get("identity").ok_or_else(|| {
        manifest_conflict("manifest missing required `identity` object".to_owned())
    })?;
    let found_exp = identity
        .get("experiment_identity")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            manifest_conflict("manifest missing `identity.experiment_identity`".to_owned())
        })?;
    if found_exp != expected_exp_id {
        return Err(manifest_conflict(format!(
            "manifest experiment_identity {found_exp} != {expected_exp_id}"
        )));
    }
    let found_ord = identity
        .get("ordinal")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| manifest_conflict("manifest missing `identity.ordinal`".to_owned()))?;
    if found_ord != row.ordinal {
        return Err(manifest_conflict(format!(
            "manifest ordinal {found_ord} != {}",
            row.ordinal
        )));
    }
    let found_cond = identity
        .get("condition")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| manifest_conflict("manifest missing `identity.condition`".to_owned()))?;
    if found_cond != row.condition {
        return Err(manifest_conflict(format!(
            "manifest condition `{found_cond}` != `{}`",
            row.condition
        )));
    }
    let found_split = identity
        .get("split")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| manifest_conflict("manifest missing `identity.split`".to_owned()))?;
    if found_split != row.split {
        return Err(manifest_conflict(format!(
            "manifest split `{found_split}` != `{}`",
            row.split
        )));
    }
    let found_seed = identity
        .get("seed")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| manifest_conflict("manifest missing `identity.seed`".to_owned()))?;
    if found_seed != row.seed {
        return Err(manifest_conflict(format!(
            "manifest seed {found_seed} != {}",
            row.seed
        )));
    }
    if let Some(job_id_val) = identity.get("job_id") {
        let found_job_id = job_id_val.as_str().ok_or_else(|| {
            manifest_conflict("manifest `identity.job_id` is not a string".to_owned())
        })?;
        if found_job_id != expected_job_id {
            return Err(manifest_conflict(format!(
                "job_id {found_job_id} does not match expected {expected_job_id}"
            )));
        }
    }
    check_transplant_provenance(&manifest_val, condition.transplant.as_ref())
        .map_err(manifest_conflict)?;
    if condition.transplant.is_some() && parsed_result.status != "error" {
        retained_session(&manifest_val, &expected_config)
            .map_err(|error| manifest_conflict(error.to_string()))?;
    }
    let declared_protocol = manifest_val
        .get("provenance")
        .and_then(|provenance| provenance.get("scheduled_interventions"));
    if !condition.interventions.is_empty() || declared_protocol.is_some() {
        let declared: Vec<ScheduledCommand> =
            serde_json::from_value(declared_protocol.cloned().ok_or_else(|| {
                manifest_conflict("manifest missing scheduled intervention protocol".to_owned())
            })?)
            .map_err(|error| {
                manifest_conflict(format!(
                    "manifest intervention protocol is invalid: {error}"
                ))
            })?;
        // Compare typed canonical representations, preserving signed zero
        // and every payload bit without depending on JSON object key order.
        if json(&declared)? != json(&condition.interventions)? {
            return Err(manifest_conflict(
                "manifest intervention protocol disagrees with the condition".to_owned(),
            ));
        }
    }
    let declared_region = manifest_val
        .get("provenance")
        .and_then(|provenance| provenance.get("measurement_region"));
    if experiment.spec.measurement_region.is_some() || declared_region.is_some() {
        let region: Disk = serde_json::from_value(declared_region.cloned().ok_or_else(|| {
            manifest_conflict("manifest missing measurement_region declaration".to_owned())
        })?)
        .map_err(|error| {
            manifest_conflict(format!("manifest measurement_region is invalid: {error}"))
        })?;
        if json(&Some(region))? != json(&experiment.spec.measurement_region)? {
            return Err(manifest_conflict(
                "manifest measurement_region disagrees with the experiment".to_owned(),
            ));
        }
    }
    let declared_regional_metrics = manifest_val
        .get("provenance")
        .and_then(|provenance| provenance.get("regional_metrics"));
    if (experiment.spec.regional_metrics || declared_regional_metrics.is_some())
        && declared_regional_metrics.and_then(serde_json::Value::as_bool)
            != Some(experiment.spec.regional_metrics)
    {
        return Err(manifest_conflict(
            "manifest regional_metrics disagrees with the experiment".to_owned(),
        ));
    }
    let manifest_res = manifest_val
        .get("results")
        .and_then(|results| results.get("result"))
        .ok_or_else(|| {
            manifest_conflict("manifest missing required `results.result`".to_owned())
        })?;
    let parsed_manifest_res: RunResult =
        serde_json::from_value(manifest_res.clone()).map_err(|error| {
            manifest_conflict(format!("manifest result is invalid RunResult: {error}"))
        })?;
    check_declared_result(
        &parsed_manifest_res,
        experiment.measures(),
        experiment.spec.measurement_region,
    )
    .and_then(|()| check_region_cells(&parsed_manifest_res, &expected_config))
    .map_err(|detail| manifest_conflict(format!("manifest result {detail}")))?;
    if parsed_manifest_res != parsed_result {
        return Err(manifest_conflict(
            "manifest result disagrees with cataloged result".to_owned(),
        ));
    }
    let artifact_sha = manifest_val
        .get("artifacts")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|a| a.get("sha256"))
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            manifest_conflict("manifest missing required `artifacts[0].sha256`".to_owned())
        })?;
    if artifact_sha != row.records_sha256 {
        return Err(manifest_conflict(format!(
            "manifest artifact SHA-256 {artifact_sha} differs from catalog {}",
            row.records_sha256
        )));
    }

    let file_name = format!("run-{:06}.ndjson", row.ordinal);
    let src_records = shard_dir.join(RUNS_DIR).join(&file_name);
    replica::check_founding_record(&src_records, row, &manifest_val)?;
    let existing = existing_by_ordinal.get(&row.ordinal);
    let primary = staged_by_ordinal
        .get(&row.ordinal)
        .map(|(run, dir)| (*run, dir.join(RUNS_DIR).join(&file_name)))
        .or_else(|| existing.map(|run| (run, dest_runs_dir.join(&file_name))));
    if let Some((primary, path)) = primary
        && primary != row
    {
        replica::verify(
            primary,
            &path,
            row,
            &src_records,
            manifest_val,
            &parsed_result,
        )?;
        if let Some(world) = retained_from_manifest(row)? {
            verify_retained_world(shard_dir, row, &world)?;
            if existing.is_some() && !staged_by_ordinal.contains_key(&row.ordinal) {
                let destination = dest_runs_dir
                    .parent()
                    .ok_or_else(|| retained_conflict("missing experiment directory"))?;
                let kept = retained_from_manifest(primary)?
                    .ok_or_else(|| retained_conflict("original retained world is missing"))?;
                verify_retained_world(destination, primary, &kept)?;
            }
        }
        return Ok(VerifiedImport { row, files: None });
    }
    let already_cataloged = existing.is_some();
    let staged =
        stage_import_records(&src_records, dest_runs_dir, &file_name, &row.records_sha256)?;
    let world = match retained_from_manifest(row)? {
        Some(world) if staged_by_ordinal.contains_key(&row.ordinal) => {
            // The identical ordinal already has a staged destination. Verify
            // that this shard still holds its own claimed checkpoint.
            verify_retained_world(shard_dir, row, &world)?;
            None
        }
        Some(world) => retained_import::stage(
            shard_dir,
            dest_runs_dir,
            row,
            &world,
            &condition.interventions,
            experiment.job_id(
                planned.ordinal,
                &condition.name,
                planned.split,
                planned.seed,
            ),
            already_cataloged,
        )?,
        None => None,
    };
    Ok(VerifiedImport {
        row,
        files: Some(ImportFiles {
            file_name,
            staged,
            world,
        }),
    })
}

fn commit_verified_imports(
    dest_runs_dir: &Path,
    catalog: &mut ExperimentCatalog,
    existing_by_ordinal: &mut BTreeMap<u64, CatalogedRun>,
    verified: Vec<VerifiedImport<'_>>,
) -> Result<(usize, usize), CoreError> {
    let mut imported = 0_usize;
    let mut skipped_existing = 0_usize;
    for item in verified {
        let Some(files) = item.files else {
            skipped_existing += 1;
            continue;
        };
        let dest_records = dest_runs_dir.join(&files.file_name);
        let new_artifact = files.staged.is_some() || files.world.is_some();
        if let Some(world) = files.world {
            world.publish()?;
        }
        publish_import_records(files.staged, &dest_records, &item.row.records_sha256)?;
        if new_artifact {
            sync_artifact_directory(dest_runs_dir)?;
        }
        if let std::collections::btree_map::Entry::Vacant(slot) =
            existing_by_ordinal.entry(item.row.ordinal)
        {
            catalog.record(item.row)?;
            slot.insert(item.row.clone());
            imported += 1;
        } else {
            skipped_existing += 1;
        }
    }
    Ok((imported, skipped_existing))
}

#[expect(
    clippy::too_many_lines,
    reason = "two-pass atomic verify-before-write shard import covering discovery and [select]-gated held-out splits"
)]
fn import_shards_into(
    experiment: &Experiment,
    dest_dir: &Path,
    dest_runs_dir: &Path,
    catalog: &mut ExperimentCatalog,
    shard_dirs: &[PathBuf],
) -> Result<(ImportSummary, BTreeSet<u64>), CoreError> {
    if shard_dirs.is_empty() {
        return Ok((
            ImportSummary {
                shards: 0,
                imported: 0,
                skipped_existing: 0,
            },
            BTreeSet::new(),
        ));
    }
    let expected_identity = experiment.identity.to_hex();
    let dest_canon = std::fs::canonicalize(dest_dir).ok();

    let mut shard_rows: Vec<(PathBuf, Vec<CatalogedRun>)> = Vec::with_capacity(shard_dirs.len());
    for shard_dir in shard_dirs {
        if let (Some(dc), Ok(sc)) = (&dest_canon, std::fs::canonicalize(shard_dir))
            && *dc == sc
        {
            continue;
        }
        let shard_catalog = ExperimentCatalog::read(&shard_dir.join(EXPERIMENT_CATALOG_FILE))?;
        let found_id = shard_catalog.experiment_id()?.unwrap_or_default();
        if found_id != expected_identity {
            return Err(CoreError::StateConflict {
                operation: "import experiment shard",
                detail: format!(
                    "shard {} belongs to experiment {found_id}, not {expected_identity}",
                    shard_dir.display()
                ),
            });
        }
        let found_design = shard_catalog.design()?.unwrap_or_default();
        if found_design != experiment.design {
            return Err(CoreError::StateConflict {
                operation: "import experiment shard",
                detail: format!(
                    "shard {} design differs from this experiment specification",
                    shard_dir.display()
                ),
            });
        }
        let runs = shard_catalog.runs()?;
        shard_rows.push((shard_dir.clone(), runs));
    }

    let discovery = plan(
        0,
        &(0..experiment.conditions.len()).collect::<Vec<_>>(),
        DISCOVERY,
        &experiment.spec.seeds.discovery,
    );
    let discovery_by_ord: BTreeMap<u64, Planned> =
        discovery.iter().map(|&p| (p.ordinal, p)).collect();

    let mut existing_by_ordinal: BTreeMap<u64, CatalogedRun> = catalog
        .runs()?
        .into_iter()
        .map(|run| (run.ordinal, run))
        .collect();

    // Pass 1 (verify and stage privately): verify EVERY discovery row and
    // reject any unknown split across ALL shards before publishing any run.
    let mut staged_discovery: BTreeMap<u64, (&CatalogedRun, &Path)> = BTreeMap::new();
    let mut verified_discovery: Vec<VerifiedImport<'_>> = Vec::new();
    for (shard_dir, runs) in &shard_rows {
        for row in runs {
            if row.split == DISCOVERY {
                let planned =
                    discovery_by_ord
                        .get(&row.ordinal)
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "import experiment shard",
                            detail: format!(
                                "shard {} has unexpected discovery ordinal {}",
                                shard_dir.display(),
                                row.ordinal
                            ),
                        })?;
                let item = verify_import_row(
                    experiment,
                    planned,
                    shard_dir,
                    dest_runs_dir,
                    &existing_by_ordinal,
                    &staged_discovery,
                    row,
                )?;
                if item.files.is_some() {
                    staged_discovery
                        .entry(row.ordinal)
                        .or_insert((row, shard_dir));
                }
                verified_discovery.push(item);
            } else if row.split != HELD_OUT {
                return Err(CoreError::StateConflict {
                    operation: "import experiment shard",
                    detail: format!(
                        "shard {} run {} has unknown split `{}`",
                        shard_dir.display(),
                        row.ordinal,
                        row.split
                    ),
                });
            }
        }
    }

    // Pass 2 (verify and stage privately): resolve held-out plan from
    // `existing + staged_discovery` and verify EVERY held-out row BEFORE
    // committing either pass, so a bad held-out shard leaves zero partial writes!
    let mut verified_held_out: Vec<VerifiedImport<'_>> = Vec::new();
    let any_held_out = shard_rows
        .iter()
        .any(|(_, runs)| runs.iter().any(|row| row.split == HELD_OUT));
    if any_held_out {
        let all_discovery_present = discovery.iter().all(|p| {
            existing_by_ordinal.contains_key(&p.ordinal)
                || staged_discovery.contains_key(&p.ordinal)
        });
        if experiment.spec.select.is_some() && !all_discovery_present {
            return Err(CoreError::StateConflict {
                operation: "import experiment shard",
                detail: "cannot import held-out runs for a `[select]` experiment before all \
                         discovery runs are present"
                    .to_owned(),
            });
        }
        let selection = if experiment.spec.select.is_some() {
            let mut combined: BTreeMap<u64, CatalogedRun> = existing_by_ordinal.clone();
            for (&ord, &(row, _)) in &staged_discovery {
                combined.entry(ord).or_insert_with(|| row.clone());
            }
            let combined_vec: Vec<CatalogedRun> = combined.into_values().collect();
            select(experiment, &combined_vec)?
        } else {
            None
        };
        let held_out_conditions = resolved_held_out_conditions(experiment, selection.as_ref());
        let held_out = plan(
            wide(discovery.len()),
            &held_out_conditions,
            HELD_OUT,
            &experiment.spec.seeds.held_out,
        );
        let held_out_by_ord: BTreeMap<u64, Planned> =
            held_out.iter().map(|&p| (p.ordinal, p)).collect();
        let mut staged_held_out: BTreeMap<u64, (&CatalogedRun, &Path)> = BTreeMap::new();
        for (shard_dir, runs) in &shard_rows {
            for row in runs {
                if row.split != HELD_OUT {
                    continue;
                }
                let planned =
                    held_out_by_ord
                        .get(&row.ordinal)
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "import experiment shard",
                            detail: format!(
                                "shard {} has unexpected held-out ordinal {}",
                                shard_dir.display(),
                                row.ordinal
                            ),
                        })?;
                let item = verify_import_row(
                    experiment,
                    planned,
                    shard_dir,
                    dest_runs_dir,
                    &existing_by_ordinal,
                    &staged_held_out,
                    row,
                )?;
                if item.files.is_some() {
                    staged_held_out
                        .entry(row.ordinal)
                        .or_insert((row, shard_dir));
                }
                verified_held_out.push(item);
            }
        }
    }

    // Commit phase: every shard and every row is verified before any file or
    // catalog write occurs.
    let verified_ordinals = verified_discovery
        .iter()
        .chain(&verified_held_out)
        .map(|item| item.row.ordinal)
        .collect();
    let (imp_disc, skip_disc) = commit_verified_imports(
        dest_runs_dir,
        catalog,
        &mut existing_by_ordinal,
        verified_discovery,
    )?;
    let (imp_held, skip_held) = commit_verified_imports(
        dest_runs_dir,
        catalog,
        &mut existing_by_ordinal,
        verified_held_out,
    )?;

    Ok((
        ImportSummary {
            shards: shard_rows.len(),
            imported: imp_disc + imp_held,
            skipped_existing: skip_disc + skip_held,
        },
        verified_ordinals,
    ))
}

fn resolved_held_out_conditions(
    experiment: &Experiment,
    selection: Option<&Selection>,
) -> Vec<usize> {
    match selection {
        Some(selection) => {
            let mut chosen = vec![experiment.control];
            if let Some(index) = experiment
                .conditions
                .iter()
                .position(|condition| Some(&condition.name) == selection.selected.as_ref())
            {
                chosen.push(index);
            }
            chosen.sort_unstable();
            chosen
        }
        None => (0..experiment.conditions.len()).collect(),
    }
}

/// Run, shard, import, or assemble an experiment ensemble under Asupersync
/// supervision with reproducible job identity, cooperative cancellation, and
/// durable per-run results (FL-057, plan §20.4).
///
/// # Errors
/// [`CoreError::StateConflict`] for incompatible option combinations, directory
/// conflicts (including another active writer), tampered/mismatched shard
/// imports, or incomplete `--report-only`
/// ensembles; [`CoreError::StorageFailed`] for catalog or record I/O failures;
/// [`CoreError::BudgetExhausted`] when a pending world's declared allowance
/// exceeds the optional aggregate memory budget.
#[expect(
    clippy::too_many_lines,
    reason = "orchestrates import, discovery, selection, held-out, cancellation, and durable report assembly"
)]
pub fn run_ensemble(
    experiment: &Experiment,
    directory: &Path,
    options: &EnsembleOptions,
    mut emit: impl FnMut(&ExperimentRecord),
) -> Result<EnsembleOutcome, CoreError> {
    if options.report_only && (options.shard.is_some() || options.stage != EnsembleStage::All) {
        return Err(CoreError::StateConflict {
            operation: "assemble experiment report",
            detail: "`--report-only` requires `--stage all` without `--shard`".to_owned(),
        });
    }
    // Seeds never change persistence policy. Check every resolved condition
    // before opening the destination or starting jobs, including conditions
    // that may later be selected for held-out runs.
    if options.retain_worlds {
        let seed = experiment
            .spec
            .seeds
            .discovery
            .first()
            .copied()
            .ok_or_else(|| {
                spec_error("seeds.discovery", "at least one discovery seed is required")
            })?;
        for (index, condition) in experiment.conditions.iter().enumerate() {
            let config = experiment.configuration(index, seed)?;
            if !config.config().persistence.preserve_pinned_discoveries {
                return Err(retained_conflict(format!(
                    "condition {} sets persistence.preserve_pinned_discoveries=false; \
                     --retain-worlds requires true so later continuation preserves the \
                     experiment's exact final checkpoint",
                    condition.name
                )));
            }
        }
    }
    let writer = ExperimentWriter::open(directory)?;
    let (runs_dir, mut catalog) = open_experiment_dir(experiment, &writer)?;

    let mut import_summary: Option<ImportSummary> = None;
    let mut imported_ordinals = BTreeSet::new();
    if !options.imports.is_empty() {
        let (summary, verified) = import_shards_into(
            experiment,
            directory,
            &runs_dir,
            &mut catalog,
            &options.imports,
        )?;
        import_summary = Some(summary);
        imported_ordinals = verified;
    }

    // Imports may have restored missing files. Check the local evidence before
    // skipping work, selecting a condition, or publishing a report.
    let mut retained = Vec::new();
    for row in catalog.runs()? {
        let condition = experiment
            .conditions
            .iter()
            .find(|condition| condition.name == row.condition)
            .ok_or_else(|| {
                retained_conflict(format!("run {} names an unknown condition", row.ordinal))
            })?;
        let manifest: serde_json::Value = serde_json::from_str(&row.manifest)
            .map_err(|error| retained_conflict(format!("run {} manifest: {error}", row.ordinal)))?;
        check_transplant_provenance(&manifest, condition.transplant.as_ref())
            .map_err(retained_conflict)?;
        if !imported_ordinals.contains(&row.ordinal) {
            let records = runs_dir.join(format!("run-{:06}.ndjson", row.ordinal));
            copy_checked_records(&records, std::io::sink(), &row.records_sha256)?;
            replica::check_founding_record(&records, &row, &manifest)?;
        }
        match retained_from_manifest(&row)? {
            Some(world) => {
                verify_retained_world(directory, &row, &world)?;
                retained.push((row.ordinal, world));
            }
            None if options.retain_worlds
                && matches!(row.status.as_str(), "reached" | "capacity-paused") =>
            {
                return Err(retained_conflict(format!(
                    "cataloged run {} was completed without a retained world; \
                     use --retain-worlds with a new experiment directory to recreate it",
                    row.ordinal
                )));
            }
            None => {}
        }
    }

    emit(&ExperimentRecord::ExperimentStart {
        schema: EXPERIMENT_SCHEMA,
        name: experiment.spec.name.clone(),
        experiment: experiment.identity.to_hex(),
        conditions: experiment
            .conditions
            .iter()
            .map(|condition| condition.name.clone())
            .collect(),
        cataloged: catalog.runs()?.len(),
    });
    if let Some(summary) = import_summary {
        emit(&ExperimentRecord::ExperimentImport {
            schema: EXPERIMENT_SCHEMA,
            summary,
        });
    }

    for (ordinal, world) in retained {
        emit(&ExperimentRecord::ExperimentWorld {
            schema: EXPERIMENT_SCHEMA,
            ordinal,
            world,
        });
    }

    let host = Host::current();
    let discovery: Vec<Planned> = plan(
        0,
        &(0..experiment.conditions.len()).collect::<Vec<_>>(),
        DISCOVERY,
        &experiment.spec.seeds.discovery,
    );

    // Fail fast BEFORE executing any discovery jobs when a partial shard
    // (`total > 1`) requests `--stage all` on a `[select]` experiment with
    // held-out seeds whose discovery runs are not yet complete in the catalog.
    if let Some(shard) = options.shard
        && shard.total > 1
        && options.stage == EnsembleStage::All
        && experiment.spec.select.is_some()
        && !experiment.spec.seeds.held_out.is_empty()
    {
        let existing_ordinals: BTreeSet<u64> =
            catalog.runs()?.iter().map(|run| run.ordinal).collect();
        let all_discovery_already_in = discovery
            .iter()
            .all(|p| existing_ordinals.contains(&p.ordinal));
        if !all_discovery_already_in {
            return Err(CoreError::StateConflict {
                operation: "select held-out conditions",
                detail: "cannot run `--stage all` on a partial `--shard` of a `[select]` \
                         experiment before all discovery runs are cataloged; run `--stage \
                         discovery --shard K/N`, import all discovery shards, then run \
                         `--stage held-out --shard K/N`"
                    .to_owned(),
            });
        }
    }

    let mut total_executed = 0_usize;
    let mut total_skipped = 0_usize;
    let mut total_cancelled = 0_usize;

    if !options.report_only && options.stage != EnsembleStage::HeldOutOnly {
        let stats = run_stage_supervised(
            experiment,
            &mut catalog,
            &discovery,
            &runs_dir,
            options,
            &host,
            &mut emit,
        )?;
        total_executed += stats.executed;
        total_skipped += stats.skipped;
        total_cancelled += stats.cancelled;
        if stats.was_cancelled {
            let cataloged = catalog.runs()?.len();
            emit(&ExperimentRecord::ExperimentCancelled {
                schema: EXPERIMENT_SCHEMA,
                cataloged,
                executed: total_executed,
                cancelled: total_cancelled,
            });
            return Ok(EnsembleOutcome::Cancelled {
                cataloged,
                executed: total_executed,
                cancelled: total_cancelled,
            });
        }
    }

    if options.stage == EnsembleStage::DiscoveryOnly {
        let cataloged = catalog.runs()?.len();
        emit(&ExperimentRecord::ExperimentPartial {
            schema: EXPERIMENT_SCHEMA,
            shard: options.shard.map(|s| s.to_string()),
            stage: options.stage.as_str(),
            cataloged,
            executed: total_executed,
            skipped: total_skipped,
        });
        return Ok(EnsembleOutcome::Partial {
            shard: options.shard,
            stage: options.stage,
            cataloged,
            executed: total_executed,
            skipped: total_skipped,
        });
    }

    let current_runs = catalog.runs()?;
    let cataloged_ordinals: BTreeSet<u64> = current_runs.iter().map(|run| run.ordinal).collect();
    let all_discovery_complete = discovery
        .iter()
        .all(|p| cataloged_ordinals.contains(&p.ordinal));

    if experiment.spec.select.is_some()
        && !experiment.spec.seeds.held_out.is_empty()
        && !all_discovery_complete
    {
        return Err(CoreError::StateConflict {
            operation: "select held-out conditions",
            detail: "cannot run or assemble held-out seeds for a `[select]` experiment before \
                     all discovery runs are cataloged; run `--stage discovery --shard K/N`, \
                     import all discovery shards, then run `--stage held-out --shard K/N`"
                .to_owned(),
        });
    }

    let selection = if all_discovery_complete {
        select(experiment, &current_runs)?
    } else {
        None
    };
    if let Some(selection) = &selection {
        emit(&ExperimentRecord::ExperimentSelect {
            schema: EXPERIMENT_SCHEMA,
            selection: selection.clone(),
        });
    }

    let held_out_conditions = resolved_held_out_conditions(experiment, selection.as_ref());
    let held_out = plan(
        wide(discovery.len()),
        &held_out_conditions,
        HELD_OUT,
        &experiment.spec.seeds.held_out,
    );

    if !options.report_only {
        let stats = run_stage_supervised(
            experiment,
            &mut catalog,
            &held_out,
            &runs_dir,
            options,
            &host,
            &mut emit,
        )?;
        total_executed += stats.executed;
        total_skipped += stats.skipped;
        total_cancelled += stats.cancelled;
        if stats.was_cancelled {
            let cataloged = catalog.runs()?.len();
            emit(&ExperimentRecord::ExperimentCancelled {
                schema: EXPERIMENT_SCHEMA,
                cataloged,
                executed: total_executed,
                cancelled: total_cancelled,
            });
            return Ok(EnsembleOutcome::Cancelled {
                cataloged,
                executed: total_executed,
                cancelled: total_cancelled,
            });
        }
    }

    if options.shard.is_some() || options.stage != EnsembleStage::All {
        let cataloged = catalog.runs()?.len();
        emit(&ExperimentRecord::ExperimentPartial {
            schema: EXPERIMENT_SCHEMA,
            shard: options.shard.map(|s| s.to_string()),
            stage: options.stage.as_str(),
            cataloged,
            executed: total_executed,
            skipped: total_skipped,
        });
        return Ok(EnsembleOutcome::Partial {
            shard: options.shard,
            stage: options.stage,
            cataloged,
            executed: total_executed,
            skipped: total_skipped,
        });
    }

    let runs = catalog.runs()?;
    let present: BTreeSet<u64> = runs.iter().map(|run| run.ordinal).collect();
    let missing: Vec<u64> = discovery
        .iter()
        .chain(held_out.iter())
        .map(|p| p.ordinal)
        .filter(|ord| !present.contains(ord))
        .collect();
    if !missing.is_empty() {
        return Err(CoreError::StateConflict {
            operation: "assemble experiment report",
            detail: format!(
                "{} planned run(s) missing from catalog (first missing ordinal: {})",
                missing.len(),
                missing[0]
            ),
        });
    }

    let report = Report::of(experiment, &runs, selection)?;
    let text = report.to_json()?;
    let report_path = directory.join(REPORT_FILE);
    write_durably(&report_path, text.as_bytes())?;
    let complete: Vec<_> = report
        .runs
        .iter()
        .filter(|run| run.result.complete())
        .collect();
    emit(&ExperimentRecord::ExperimentEnd {
        schema: EXPERIMENT_SCHEMA,
        runs: report.runs.len(),
        complete: complete.len(),
        extinct: complete.iter().filter(|run| run.result.extinct).count(),
        report: report_path.display().to_string(),
        report_sha256: Sha256Digest::of(text.as_bytes()).to_hex(),
    });
    Ok(EnsembleOutcome::Complete(Box::new(report)))
}

fn plan(first: u64, conditions: &[usize], split: &'static str, seeds: &[u64]) -> Vec<Planned> {
    let mut planned = Vec::with_capacity(conditions.len() * seeds.len());
    for &condition in conditions {
        for &seed in seeds {
            planned.push(Planned {
                ordinal: first + wide(planned.len()) + 1,
                condition,
                split,
                seed,
            });
        }
    }
    planned
}

struct StageStats {
    executed: usize,
    skipped: usize,
    cancelled: usize,
    was_cancelled: bool,
}

enum WorkerMsg {
    Completed(Box<Ran>),
    Cancelled,
    Error(CoreError),
}

/// Drain every worker after cancellation. A worker-local failure does not
/// invalidate another job's published artifacts; only a catalog failure stops
/// further publication to the shared catalog.
#[derive(Default)]
struct StageCompletions {
    executed: usize,
    cancelled: usize,
    fatal: Option<CoreError>,
    catalog_failed: bool,
}

impl StageCompletions {
    fn fail(&mut self, error: CoreError, cancel: &AtomicBool) {
        cancel.store(true, Ordering::Release);
        if self.fatal.is_none() {
            self.fatal = Some(error);
        }
    }

    fn receive(
        &mut self,
        message: WorkerMsg,
        catalog: &mut ExperimentCatalog,
        cancel: &AtomicBool,
        emit: &mut impl FnMut(&ExperimentRecord),
    ) {
        match message {
            WorkerMsg::Completed(ran) => {
                if self.catalog_failed {
                    return;
                }
                if let Err(error) = catalog.record(&ran.row) {
                    // Neither a conflicting job identity nor a failed catalog
                    // transaction permits later writes, even if an earlier
                    // worker error remains the error returned to the caller.
                    self.catalog_failed = true;
                    self.fail(error, cancel);
                    return;
                }
                if let Some(world) = ran.world {
                    emit(&ExperimentRecord::ExperimentWorld {
                        schema: EXPERIMENT_SCHEMA,
                        ordinal: ran.row.ordinal,
                        world,
                    });
                }
                emit(&ExperimentRecord::ExperimentRun {
                    schema: EXPERIMENT_SCHEMA,
                    ordinal: ran.row.ordinal,
                    job_id: ran.job_id,
                    condition: ran.row.condition,
                    split: ran.split,
                    seed: ran.row.seed,
                    result: Box::new(ran.result),
                    wall_seconds: ran.wall_seconds,
                });
                self.executed += 1;
            }
            WorkerMsg::Cancelled => self.cancelled += 1,
            WorkerMsg::Error(error) => self.fail(error, cancel),
        }
    }
}

/// Admit concurrent worlds before dividing the automatic CPU budget. A
/// requested parallel run that fits only one job still uses that budget,
/// rather than falling back to a potentially larger configured worker count.
/// Explicit per-world overrides and explicitly sequential requests retain
/// their existing semantics (plan §3.4, §12.5).
fn ensemble_workers(
    explicit: Option<NonZeroUsize>,
    requested: NonZeroUsize,
    pending: NonZeroUsize,
    budget: NonZeroUsize,
) -> (NonZeroUsize, Option<NonZeroUsize>) {
    let parallel = requested.min(pending);
    if explicit.is_some() {
        return (parallel, explicit);
    }
    if requested == NonZeroUsize::MIN {
        return (parallel, None);
    }
    let parallel = parallel.min(budget);
    let workers = NonZeroUsize::new(budget.get() / parallel).unwrap_or(NonZeroUsize::MIN);
    (parallel, Some(workers))
}

/// Read each pending condition once without founding worlds. Configuration
/// failures remain ordinary cataloged run failures in `run_one_cancellable`;
/// they never create a world and therefore need no memory reservation here.
fn pending_world_memory(experiment: &Experiment, pending: &[Planned]) -> u64 {
    let mut conditions = BTreeSet::new();
    let mut largest = 0;
    for run in pending {
        if !conditions.insert(run.condition) {
            continue;
        }
        if let Ok(config) = experiment.configuration(run.condition, run.seed) {
            largest = largest.max(config.config().execution.maximum_total_bytes);
        }
    }
    largest
}

#[expect(
    clippy::too_many_lines,
    reason = "Asupersync-supervised bounded parallel and serial ensemble execution with durable streaming commits"
)]
fn run_stage_supervised(
    experiment: &Experiment,
    catalog: &mut ExperimentCatalog,
    planned: &[Planned],
    runs_dir: &Path,
    options: &EnsembleOptions,
    host: &Host,
    emit: &mut impl FnMut(&ExperimentRecord),
) -> Result<StageStats, CoreError> {
    let cataloged: BTreeSet<u64> = catalog.runs()?.iter().map(|run| run.ordinal).collect();
    let mut pending = Vec::new();
    let mut skipped = 0_usize;
    for &run in planned {
        if let Some(shard) = options.shard
            && !shard.owns(run.ordinal)
        {
            continue;
        }
        if cataloged.contains(&run.ordinal) {
            skipped += 1;
            continue;
        }
        pending.push(run);
    }

    let cancel_arc = options
        .cancel
        .as_ref()
        .map_or_else(|| Arc::new(AtomicBool::new(false)), CancelToken::as_arc);
    if cancel_arc.load(Ordering::Acquire) {
        return Ok(StageStats {
            executed: 0,
            skipped,
            cancelled: 0,
            was_cancelled: true,
        });
    }
    let Some(pending_count) = NonZeroUsize::new(pending.len()) else {
        return Ok(StageStats {
            executed: 0,
            skipped,
            cancelled: 0,
            was_cancelled: false,
        });
    };

    if options.memory_budget_bytes.is_some()
        && pending
            .iter()
            .any(|run| experiment.conditions[run.condition].transplant.is_some())
    {
        return Err(CoreError::MissingCapability {
            capability: "an aggregate experiment memory budget for package-founded conditions: \
                         package restoration cannot be bounded by the host world reservation"
                .into(),
        });
    }

    let memory_per_world_bytes = options
        .memory_budget_bytes
        .map(|_| pending_world_memory(experiment, &pending));
    let memory_parallel = match (
        options.memory_budget_bytes,
        memory_per_world_bytes.and_then(NonZeroU64::new),
    ) {
        (Some(budget), Some(per_world)) => {
            crate::memory::admit_ensemble_parallelism(pending_count, budget, per_world)?
        }
        _ => pending_count,
    };
    let budget = crate::run::auto_workers();
    let (effective_parallel, cpu_workers) = ensemble_workers(
        options.cpu_workers,
        options.parallel,
        memory_parallel,
        budget,
    );
    let worker_count = effective_parallel.get();
    let memory_reserved_bytes = memory_per_world_bytes
        .map(|per_world| {
            let workers = u64::try_from(worker_count).map_err(|_| CoreError::Overflow {
                quantity: "ensemble memory reservation",
            })?;
            per_world.checked_mul(workers).ok_or(CoreError::Overflow {
                quantity: "ensemble memory reservation",
            })
        })
        .transpose()?;
    let run_opts = ExperimentOptions {
        cpu_workers,
        controllers: options.controllers,
    };
    emit(&ExperimentRecord::ExperimentWorkers {
        schema: EXPERIMENT_SCHEMA,
        split: pending[0].split,
        pending: pending_count.get(),
        requested_parallel: options.parallel.get(),
        admitted_parallel: worker_count,
        cpu_workers_per_run: cpu_workers.map(NonZeroUsize::get),
        automatic_worker_budget: (options.cpu_workers.is_none()
            && options.parallel > NonZeroUsize::MIN)
            .then_some(budget.get()),
        memory_budget_bytes: options.memory_budget_bytes.map(NonZeroU64::get),
        memory_per_world_bytes,
        memory_reserved_bytes,
    });
    if worker_count <= 1 {
        let mut executed = 0_usize;
        let mut cancelled = 0_usize;
        for run in pending {
            if cancel_arc.load(Ordering::Acquire) {
                return Ok(StageStats {
                    executed,
                    skipped,
                    cancelled,
                    was_cancelled: true,
                });
            }
            match run_one_cancellable(
                experiment,
                run,
                runs_dir,
                run_opts,
                host,
                Some(Arc::clone(&cancel_arc)),
                options.retain_worlds,
            )? {
                Some(ran) => {
                    catalog.record(&ran.row)?;
                    if let Some(world) = ran.world {
                        emit(&ExperimentRecord::ExperimentWorld {
                            schema: EXPERIMENT_SCHEMA,
                            ordinal: ran.row.ordinal,
                            world,
                        });
                    }
                    emit(&ExperimentRecord::ExperimentRun {
                        schema: EXPERIMENT_SCHEMA,
                        ordinal: run.ordinal,
                        job_id: ran.job_id,
                        condition: ran.row.condition,
                        split: run.split,
                        seed: run.seed,
                        result: Box::new(ran.result),
                        wall_seconds: ran.wall_seconds,
                    });
                    executed += 1;
                }
                None => {
                    cancelled += 1;
                    return Ok(StageStats {
                        executed,
                        skipped,
                        cancelled,
                        was_cancelled: true,
                    });
                }
            }
        }
        return Ok(StageStats {
            executed,
            skipped,
            cancelled,
            was_cancelled: cancel_arc.load(Ordering::Acquire),
        });
    }

    // Bounded Asupersync-supervised concurrent execution: one supervisor
    // runtime owns the FrankenSQLite catalog and output emitter, draining
    // durable completions live over an Asupersync mpsc channel while scoped
    // workers execute disjoint independent worlds (zero detached threads).
    let runtime =
        RuntimeBuilder::current_thread()
            .build()
            .map_err(|error| CoreError::MissingCapability {
                capability: format!("an Asupersync ensemble supervisor runtime: {error}"),
            })?;
    let channel_cap = pending.len().saturating_add(worker_count).max(1);
    let (tx, mut rx) = mpsc::channel::<WorkerMsg>(channel_cap);
    let queue = Arc::new(Mutex::new(VecDeque::from(pending)));
    let mut completions = StageCompletions::default();

    std::thread::scope(|scope| {
        for _ in 0..worker_count {
            let tx_worker = tx.clone();
            let queue_worker = Arc::clone(&queue);
            let cancel_worker = Arc::clone(&cancel_arc);
            scope.spawn(move || {
                loop {
                    if cancel_worker.load(Ordering::Acquire) {
                        break;
                    }
                    let next_job = queue_worker
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .pop_front();
                    let Some(job) = next_job else {
                        break;
                    };
                    if cancel_worker.load(Ordering::Acquire) {
                        break;
                    }
                    let msg = match run_one_cancellable(
                        experiment,
                        job,
                        runs_dir,
                        run_opts,
                        host,
                        Some(Arc::clone(&cancel_worker)),
                        options.retain_worlds,
                    ) {
                        Ok(Some(ran)) => WorkerMsg::Completed(Box::new(ran)),
                        Ok(None) => {
                            let _ = tx_worker.try_send(WorkerMsg::Cancelled);
                            break;
                        }
                        Err(error) => {
                            cancel_worker.store(true, Ordering::Release);
                            let _ = tx_worker.try_send(WorkerMsg::Error(error));
                            break;
                        }
                    };
                    if tx_worker.try_send(msg).is_err() {
                        cancel_worker.store(true, Ordering::Release);
                        break;
                    }
                }
            });
        }
        drop(tx);

        let supervisor_result = runtime.block_on(async {
            let cx = Cx::detached_cancel_context();
            while let Ok(msg) = rx.recv(&cx).await {
                completions.receive(msg, catalog, &cancel_arc, emit);
            }
            Ok::<_, CoreError>(())
        });
        if let Err(error) = supervisor_result {
            completions.fail(error, &cancel_arc);
        }
    });

    if let Some(error) = completions.fatal {
        return Err(error);
    }

    Ok(StageStats {
        executed: completions.executed,
        skipped,
        cancelled: completions.cancelled,
        was_cancelled: cancel_arc.load(Ordering::Acquire) || completions.cancelled > 0,
    })
}

struct Ran {
    row: CatalogedRun,
    job_id: String,
    split: &'static str,
    result: RunResult,
    wall_seconds: f64,
    world: Option<RetainedWorld>,
}

/// Run one planned run and stream its records; the caller catalogs it only
/// after publication. Returns `Ok(None)` when cooperatively cancelled,
/// without publishing partial records or cataloging a bogus row.
fn run_one_cancellable(
    experiment: &Experiment,
    planned: Planned,
    runs_dir: &Path,
    options: ExperimentOptions,
    host: &Host,
    cancel: Option<Arc<AtomicBool>>,
    retain_worlds: bool,
) -> Result<Option<Ran>, CoreError> {
    if cancel
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Acquire))
    {
        return Ok(None);
    }
    let condition = experiment
        .conditions
        .get(planned.condition)
        .ok_or_else(|| spec_error("conditions", format!("no condition {}", planned.condition)))?;
    let job_id = experiment
        .job_id(
            planned.ordinal,
            &condition.name,
            planned.split,
            planned.seed,
        )
        .to_hex();
    let records_path = runs_dir.join(format!("run-{:06}.ndjson", planned.ordinal));
    let records = Arc::new(Mutex::new(RecordFile::create(&records_path)?));
    let sink = Arc::clone(&records);
    let cancel = cancel.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let recording_cancel = Arc::clone(&cancel);
    let last_metrics: Arc<Mutex<Option<Metrics>>> = Arc::new(Mutex::new(None));
    let last_sink = Arc::clone(&last_metrics);
    let founding: Arc<Mutex<Option<FoundingTransplantRecord>>> = Arc::new(Mutex::new(None));
    let founding_sink = Arc::clone(&founding);
    let clock = Instant::now();
    let config = experiment.configuration(planned.condition, planned.seed);
    let persistence = if retain_worlds {
        match config.as_ref() {
            Ok(config) => Some(Persistence {
                checkpoint_every: 0,
                mode: crate::checkpointing::CheckpointMode::PauseAndStream,
                ..Persistence::new(retained_attempt(runs_dir, planned.ordinal)?, config)
            }),
            Err(_) => None,
        }
    } else {
        None
    };
    let finished = config.as_ref().map_err(Clone::clone).and_then(|config| {
        // A finished world still owns its backend buffers. Reserve regional
        // lineage scratch before the backend receives its allowance, not in
        // a second post-run admission which would omit those buffers.
        let endpoint_observers =
            if experiment.spec.measurement_region.is_some() {
                let maximum_count = usize::try_from(config.config().population.maximum_count)
                    .map_err(|_| CoreError::Overflow {
                        quantity: "regional measurement population",
                    })?;
                bytes_for::<LineageId>(maximum_count)
            } else {
                0
            };
        crate::run::run_with_stop_and_observers_from(
            config,
            RunOptions {
                ticks: experiment.spec.ticks,
                every: 0,
                cpu_workers: options.cpu_workers,
                controllers: options.controllers,
                metrics_every: experiment.spec.metrics_every,
                trace_ancestry: false,
            },
            &condition.interventions,
            persistence.as_ref(),
            Some(crate::run::StopRequest::Cancel(cancel)),
            crate::run::Observers {
                endpoint_bytes: endpoint_observers,
                measurement_region: if experiment.spec.regional_metrics {
                    experiment.spec.measurement_region
                } else {
                    None
                },
            },
            condition.transplant.as_ref(),
            move |record| {
                if let Record::Start { transplant, .. } = record {
                    *founding_sink.lock().unwrap_or_else(PoisonError::into_inner) =
                        transplant.as_deref().cloned();
                }
                if let Record::Metrics(metrics) = record {
                    *last_sink.lock().unwrap_or_else(PoisonError::into_inner) =
                        Some(metrics.as_ref().clone());
                }
                let mut held = sink.lock().unwrap_or_else(PoisonError::into_inner);
                held.record(record);
                if held.error.is_some() {
                    // Stop at the next committed boundary, but report the
                    // recording error below, not a user cancellation or a
                    // falsely successful scientific result.
                    recording_cancel.store(true, Ordering::Release);
                }
            },
        )
    });
    let mut records = records.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(error) = &records.error {
        return Err(error.clone());
    }
    if matches!(&finished, Err(CoreError::Cancelled { .. })) {
        return Ok(None);
    }
    let result = match &finished {
        Ok(finished) => match RunResult::of(
            finished,
            last_metrics
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .as_ref(),
            records_carriers(experiment.measures()),
            experiment.spec.measurement_region,
        ) {
            Ok(result) => result,
            Err(error) => RunResult::error(&error),
        },
        Err(error) => RunResult::error(error),
    };
    // End-state diagnostics can fail even after the driver saved a world.
    // An error result has no scientific ending and must not claim that world.
    let retained = match (&finished, &persistence) {
        (Ok(finished), Some(persistence)) if result.digest.is_some() => retain_finished(
            finished,
            &persistence.run_dir,
            experiment.job_id(
                planned.ordinal,
                &condition.name,
                planned.split,
                planned.seed,
            ),
        )?,
        _ => None,
    };
    let wall_seconds = clock.elapsed().as_secs_f64();
    if let Err(error) = &finished {
        let line = serde_json::json!({
            "schema": crate::ERROR_SCHEMA,
            "kind": error.kind(),
            "detail": error.to_string(),
        });
        records.record(&line);
    }
    let relative = format!("{RUNS_DIR}/run-{:06}.ndjson", planned.ordinal);
    let records_sha256 = records.finish()?.to_hex();
    let finished = finished.ok();
    let controllers = finished
        .as_ref()
        .map(|finished| ControllerSummary::of(&finished.closed.world));
    let founding = founding
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    let mut manifest = manifest(
        Placement {
            experiment,
            ordinal: planned.ordinal,
            condition,
            split: planned.split,
            seed: planned.seed,
        },
        config.as_ref().ok(),
        &result,
        &Execution {
            wall_seconds,
            cpu_workers: finished
                .as_ref()
                .map(|finished| finished.closed.world.cpu_workers()),
            controllers: controllers.as_ref(),
            records: &relative,
            records_sha256: &records_sha256,
            book: finished.as_ref().map(|finished| &finished.closed.book),
            founding: founding.as_ref(),
        },
        host,
    );
    if let Some(world) = &retained {
        let mut artifact =
            serde_json::to_value(world).map_err(|error| retained_conflict(error.to_string()))?;
        artifact["kind"] = serde_json::json!("world");
        manifest["artifacts"]
            .as_array_mut()
            .ok_or_else(|| retained_conflict("the run manifest has no artifact list"))?
            .push(artifact);
    }
    Ok(Some(Ran {
        row: CatalogedRun {
            ordinal: planned.ordinal,
            condition: condition.name.clone(),
            split: planned.split.to_owned(),
            seed: planned.seed,
            config_hash: config
                .as_ref()
                .map_or_else(|_| String::new(), |config| config.config_hash().to_hex()),
            status: result.status.clone(),
            result: json(&result)?,
            manifest: json(&manifest)?,
            records_sha256,
        },
        job_id,
        split: planned.split,
        result,
        wall_seconds,
        world: retained,
    }))
}

/// `value` as compact JSON.
fn json(value: &impl Serialize) -> Result<String, CoreError> {
    serde_json::to_string(value).map_err(|error| CoreError::StateConflict {
        operation: "serialize experiment record",
        detail: error.to_string(),
    })
}

// ------------------------------------------------------------------ report

/// What a selection rule picked, and from what (§15.5).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Selection {
    /// The procedure, in the specification's words.
    pub procedure: String,
    /// The rule, if the specification has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rule: Option<Select>,
    /// The condition the rule picked; none when no candidate had a
    /// complete discovery run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected: Option<String>,
    /// Each candidate's mean of the rule's measure over its complete
    /// discovery runs, and how many there were.
    pub candidates: Vec<Candidate>,
}

/// One condition a selection rule considered.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Candidate {
    /// The condition.
    pub condition: String,
    /// Its complete discovery runs.
    pub runs: usize,
    /// The measure's mean over them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean: Option<f64>,
}

fn mean(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sum = 0.0;
    for value in values {
        sum += value;
    }
    Some(sum / real(wide(values.len())))
}

/// Whether `condition` has a cataloged run of one of `seeds` in `split`.
pub(crate) fn ran_in(
    results: &[(CatalogedRun, RunResult)],
    condition: &str,
    split: &str,
    seeds: &[u64],
) -> bool {
    results.iter().any(|(run, _)| {
        run.condition == condition && run.split == split && seeds.contains(&run.seed)
    })
}

/// Every cataloged run with its result read.
pub(crate) fn results(runs: &[CatalogedRun]) -> Result<Vec<(CatalogedRun, RunResult)>, CoreError> {
    runs.iter()
        .map(|run| {
            let result: RunResult =
                serde_json::from_str(&run.result).map_err(|error| CoreError::StateConflict {
                    operation: "read experiment catalog",
                    detail: format!("run {}'s result: {error}", run.ordinal),
                })?;
            Ok((run.clone(), result))
        })
        .collect()
}

fn check_declared_result(
    result: &RunResult,
    measures: &[Measure],
    measurement_region: Option<Disk>,
) -> Result<(), String> {
    check_measurement_region(measures, measurement_region)?;
    if measurement_region.is_none() && result.measures.is_some_and(|m| m.region.is_some()) {
        return Err("has a regional payload without a declared measurement_region".into());
    }
    if !result.complete() {
        return Ok(());
    }
    if records_carriers(measures) {
        let carriers = result
            .measures
            .and_then(|measure| measure.field_carriers)
            .ok_or_else(|| "completed without the declared field_carriers payload".to_owned())?;
        if ![carriers.nutrient]
            .into_iter()
            .chain(carriers.trail)
            .all(|value| value.is_finite() && value >= 0.0)
        {
            return Err("has negative or non-finite field_carriers holdings".into());
        }
    }
    if measurement_region.is_some() {
        let holdings = result
            .measures
            .ok_or_else(|| "completed without the declared regional endpoint payload".to_owned())?;
        let region = holdings
            .region
            .ok_or_else(|| "completed without the declared regional endpoint payload".to_owned())?;
        if ![
            region.organism_energy,
            region.field_energy,
            region.field_carriers.nutrient,
            region.total_energy,
        ]
        .into_iter()
        .chain(region.field_carriers.trail)
        .all(|value| value.is_finite() && value >= 0.0)
        {
            return Err("has negative or non-finite regional holdings".into());
        }
        if region.lineages > region.organisms
            || region.organisms > holdings.final_live
            || region.lineages > holdings.lineages_alive
            || (region.organisms == 0) != (region.lineages == 0)
            || region.total_energy.to_bits()
                != (region.organism_energy + region.field_energy).to_bits()
        {
            return Err("has inconsistent regional counts or total energy".into());
        }
        if (region.organisms == 0 && region.organism_energy != 0.0)
            || (region.cells == 0
                && (region.field_energy != 0.0
                    || region.field_carriers.nutrient != 0.0
                    || region
                        .field_carriers
                        .trail
                        .is_some_and(|value| value != 0.0)))
        {
            return Err("has region energy without the organisms or field cells holding it".into());
        }
        if holdings
            .field_carriers
            .is_some_and(|whole| whole.trail.is_some() != region.field_carriers.trail.is_some())
        {
            return Err("has inconsistent regional and whole-world trail availability".into());
        }
    }
    Ok(())
}

fn check_region_cells(result: &RunResult, config: &ValidatedConfig) -> Result<(), String> {
    if let Some(region) = result.measures.and_then(|measures| measures.region) {
        let world = &config.config().world;
        let cells = u64::from(world.grid_width) * u64::from(world.grid_height);
        if region.cells > cells {
            return Err("has more region cells than its configured field grid".into());
        }
    }
    Ok(())
}

/// Completed runs must actually contain any endpoint holdings their design
/// declares. An absent payload is unrecorded evidence, not an absent carrier.
pub(crate) fn check_declared_results(
    results: &[(CatalogedRun, RunResult)],
    measures: &[Measure],
    measurement_region: Option<Disk>,
) -> Result<(), CoreError> {
    for (run, result) in results {
        check_declared_result(result, measures, measurement_region).map_err(|detail| {
            CoreError::StateConflict {
                operation: "read experiment catalog",
                detail: format!("run {} {detail}", run.ordinal),
            }
        })?;
    }
    Ok(())
}

/// A resolved experiment can also bound regional cell counts against every
/// condition's grid. Catalog-only pooling has no base configuration contents.
fn check_experiment_results(
    experiment: &Experiment,
    results: &[(CatalogedRun, RunResult)],
) -> Result<(), CoreError> {
    check_declared_results(
        results,
        experiment.measures(),
        experiment.spec.measurement_region,
    )?;
    if experiment.spec.measurement_region.is_none() {
        return Ok(());
    }
    for (index, condition) in experiment.conditions.iter().enumerate() {
        let Some((first, _)) = results
            .iter()
            .find(|(run, _)| run.condition == condition.name)
        else {
            continue;
        };
        let config = experiment.configuration(index, first.seed)?;
        for (run, result) in results
            .iter()
            .filter(|(run, _)| run.condition == condition.name)
        {
            check_region_cells(result, &config).map_err(|detail| CoreError::StateConflict {
                operation: "read experiment catalog",
                detail: format!("run {} {detail}", run.ordinal),
            })?;
        }
    }
    Ok(())
}

fn measure_of(measures: &[Measure], name: &str) -> Option<Read> {
    measures
        .iter()
        .find(|measure| measure.name == name)
        .map(|measure| measure.read)
}

/// Apply the specification's selection rule to the cataloged discovery
/// runs; none without a rule.
fn select(experiment: &Experiment, runs: &[CatalogedRun]) -> Result<Option<Selection>, CoreError> {
    let Some(rule) = &experiment.spec.select else {
        return Ok(None);
    };
    let read = measure_of(experiment.measures(), &rule.measure).ok_or_else(|| {
        spec_error(
            "select.measure",
            format!("`{}` is not a declared measure", rule.measure),
        )
    })?;
    let results = results(runs)?;
    check_experiment_results(experiment, &results)?;
    let mut candidates = Vec::new();
    let mut best: Option<(f64, &str)> = None;
    for (index, condition) in experiment.conditions.iter().enumerate() {
        if index == experiment.control {
            continue;
        }
        let values: Vec<f64> = results
            .iter()
            .filter(|(run, result)| {
                run.condition == condition.name && run.split == DISCOVERY && result.complete()
            })
            .filter_map(|(_, result)| result.measures.as_ref().and_then(read))
            .collect();
        let average = mean(&values);
        if let Some(average) = average {
            let better = best.is_none_or(|(held, _)| match rule.rule.as_str() {
                "min" => average < held,
                _ => average > held,
            });
            if better {
                best = Some((average, condition.name.as_str()));
            }
        }
        candidates.push(Candidate {
            condition: condition.name.clone(),
            runs: values.len(),
            mean: average,
        });
    }
    Ok(Some(Selection {
        procedure: experiment.spec.selection.clone(),
        rule: Some(rule.clone()),
        selected: best.map(|(_, name)| name.to_owned()),
        candidates,
    }))
}

/// One cataloged run, as the report lists it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReportedRun {
    /// Its ordinal.
    pub ordinal: u64,
    /// Its condition.
    pub condition: String,
    /// `discovery` or `held-out`.
    pub split: String,
    /// Its seed.
    pub seed: u64,
    /// Its configuration's canonical hash.
    pub config_hash: String,
    /// Its result.
    pub result: RunResult,
}

/// One measure's paired comparison of a condition with the control.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Effect {
    /// Paired seeds with the measure defined in both runs.
    pub n: usize,
    /// The control's mean over them.
    pub control_mean: f64,
    /// The condition's mean over them.
    pub condition_mean: f64,
    /// The mean of condition minus control, seed by seed.
    pub mean_difference: f64,
    /// Seeds where the condition is higher.
    pub higher: usize,
    /// Seeds where it is lower.
    pub lower: usize,
    /// Seeds where they are equal.
    pub equal: usize,
    /// The exact two-sided sign-flip p-value of the mean difference over
    /// every `2^n` sign assignment; absent above
    /// [`EXACT_TEST_MAX_SEEDS`] seeds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p_two_sided: Option<f64>,
    /// Condition minus control, seed by seed, in seed order.
    pub differences: Vec<f64>,
    /// Paired seeds left out because the measure is undefined in either
    /// run (a sampled statistic of an empty or uniform world), in order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub undefined_seeds: Vec<u64>,
}

/// One condition compared with the control over one split.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Comparison {
    /// `discovery` or `held-out`.
    pub split: String,
    /// The condition.
    pub condition: String,
    /// The control.
    pub control: String,
    /// The paired seeds, in order.
    pub seeds: Vec<u64>,
    /// Seeds left out because either run did not reach its tick, or one
    /// was not run.
    pub unpaired_seeds: Vec<u64>,
    /// Each declared measure's effect, keyed by its stable name.
    pub effects: BTreeMap<&'static str, Effect>,
}

/// Runs per condition and split, by how they ended.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Counts {
    /// Runs cataloged.
    pub runs: usize,
    /// Runs that reached their tick.
    pub reached: usize,
    /// Of those, extinct ones.
    pub extinct: usize,
    /// Runs paused at a capacity limit.
    pub capacity_paused: usize,
    /// Runs stopped by a failed tick.
    pub failed: usize,
    /// Runs refused or broken before their end record.
    pub error: usize,
}

/// An experiment's report: only scientific content, computed from its
/// catalog.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    /// [`REPORT_SCHEMA`].
    pub schema: &'static str,
    /// The experiment's name.
    pub name: String,
    /// Its question or hypothesis.
    pub hypothesis: String,
    /// Its identity.
    pub experiment: String,
    /// The base configuration's canonical hash.
    pub base_config_hash: String,
    /// Ticks per run.
    pub ticks: u64,
    /// The seeds.
    pub seeds: Seeds,
    /// The conditions as resolved.
    pub conditions: Vec<Condition>,
    /// The control.
    pub control: String,
    /// How the runs a claim rests on were chosen.
    pub selection: Selection,
    /// Run counts by condition, then split.
    pub counts: BTreeMap<String, BTreeMap<String, Counts>>,
    /// Each measure compared, in order, with its basis (§15.2).
    pub measures: Vec<ReportedMeasure>,
    /// Every comparison of a condition with the control, discovery first.
    pub comparisons: Vec<Comparison>,
    /// Every cataloged run, in run order: none left out.
    pub runs: Vec<ReportedRun>,
    /// The declared periodic disk for complete regional endpoint measures.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measurement_region: Option<Disk>,
    /// Whether the records also contain complete regional recovery time series.
    #[serde(skip_serializing_if = "is_false")]
    pub regional_metrics: bool,
}

/// A measure as the report declares it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReportedMeasure {
    /// Its name.
    pub name: &'static str,
    /// What it is computed from.
    pub basis: &'static str,
}

/// The exact two-sided sign-flip p-value of the mean of `differences`.
/// Assignments within `1e-12` relative of the observed magnitude count as
/// at least as extreme, so the observed one always counts.
#[must_use]
pub fn sign_flip_p(differences: &[f64]) -> Option<f64> {
    let n = differences.len();
    if n == 0 || n > EXACT_TEST_MAX_SEEDS {
        return None;
    }
    let observed: f64 = differences.iter().sum::<f64>().abs();
    let threshold = observed - observed * 1.0e-12;
    let total: u64 = 1 << n;
    let mut extreme: u64 = 0;
    for mask in 0..total {
        let mut sum = 0.0;
        for (index, difference) in differences.iter().enumerate() {
            if mask >> index & 1 == 1 {
                sum -= difference;
            } else {
                sum += difference;
            }
        }
        if sum.abs() >= threshold {
            extreme += 1;
        }
    }
    Some(real(extreme) / real(total))
}

/// The seeds of `split`, of `seeds` in order, where `control` and
/// `condition` both reached their tick with measures, with the two runs'
/// measures; and the seeds left out (either run incomplete, or not run).
pub(crate) fn paired(
    results: &[(CatalogedRun, RunResult)],
    control: &str,
    condition: &str,
    split: &str,
    seeds: &[u64],
) -> (Vec<(u64, Measures, Measures)>, Vec<u64>) {
    let find = |condition: &str, seed: u64| {
        results
            .iter()
            .find(|(run, _)| run.condition == condition && run.split == split && run.seed == seed)
            .map(|(_, result)| result)
    };
    let mut paired = Vec::new();
    let mut unpaired = Vec::new();
    for &seed in seeds {
        match (find(control, seed), find(condition, seed)) {
            (Some(a), Some(b)) if a.complete() && b.complete() => {
                if let (Some(a), Some(b)) = (a.measures, b.measures) {
                    paired.push((seed, a, b));
                } else {
                    unpaired.push(seed);
                }
            }
            _ => unpaired.push(seed),
        }
    }
    (paired, unpaired)
}

/// Each measure's effect over `paired` (control first in each pair), in
/// the declared order; a pair whose measure is undefined in either run is
/// left out of that measure by seed.
pub(crate) fn effects(
    paired: &[(u64, Measures, Measures)],
    measures: &[Measure],
) -> BTreeMap<&'static str, Effect> {
    measures
        .iter()
        .map(|measure| {
            let mut pairs = Vec::new();
            let mut undefined = Vec::new();
            for (seed, a, b) in paired {
                match ((measure.read)(a), (measure.read)(b)) {
                    (Some(a), Some(b)) => pairs.push((a, b)),
                    _ => undefined.push(*seed),
                }
            }
            (measure.name, effect(&pairs, undefined))
        })
        .collect()
}

fn effect(pairs: &[(f64, f64)], undefined_seeds: Vec<u64>) -> Effect {
    let differences: Vec<f64> = pairs
        .iter()
        .map(|(control, condition)| condition - control)
        .collect();
    let controls: Vec<f64> = pairs.iter().map(|pair| pair.0).collect();
    let conditions: Vec<f64> = pairs.iter().map(|pair| pair.1).collect();
    Effect {
        n: pairs.len(),
        control_mean: mean(&controls).unwrap_or(0.0),
        condition_mean: mean(&conditions).unwrap_or(0.0),
        mean_difference: mean(&differences).unwrap_or(0.0),
        higher: differences.iter().filter(|d| **d > 0.0).count(),
        lower: differences.iter().filter(|d| **d < 0.0).count(),
        equal: differences.iter().filter(|d| **d == 0.0).count(),
        p_two_sided: sign_flip_p(&differences),
        differences,
        undefined_seeds,
    }
}

impl Report {
    /// The report of `experiment` over its cataloged `runs`, with the
    /// selection already made.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a malformed cataloged result.
    pub fn of(
        experiment: &Experiment,
        runs: &[CatalogedRun],
        selection: Option<Selection>,
    ) -> Result<Self, CoreError> {
        let results = results(runs)?;
        check_experiment_results(experiment, &results)?;
        let control = &experiment.conditions[experiment.control].name;
        let mut counts: BTreeMap<String, BTreeMap<String, Counts>> = BTreeMap::new();
        for (run, result) in &results {
            let count = counts
                .entry(run.condition.clone())
                .or_default()
                .entry(run.split.clone())
                .or_default();
            count.runs += 1;
            match result.status.as_str() {
                "reached" => {
                    count.reached += 1;
                    count.extinct += usize::from(result.extinct);
                }
                "capacity-paused" => count.capacity_paused += 1,
                "failed" => count.failed += 1,
                _ => count.error += 1,
            }
        }
        let mut comparisons = Vec::new();
        for (split, seeds) in [
            (DISCOVERY, &experiment.spec.seeds.discovery),
            (HELD_OUT, &experiment.spec.seeds.held_out),
        ] {
            for condition in &experiment.conditions {
                if &condition.name == control {
                    continue;
                }
                if !ran_in(&results, &condition.name, split, seeds) {
                    continue;
                }
                let (paired, unpaired) = paired(&results, control, &condition.name, split, seeds);
                let effects = effects(&paired, experiment.measures());
                comparisons.push(Comparison {
                    split: split.to_owned(),
                    condition: condition.name.clone(),
                    control: control.clone(),
                    seeds: paired.iter().map(|(seed, _, _)| *seed).collect(),
                    unpaired_seeds: unpaired,
                    effects,
                });
            }
        }
        Ok(Self {
            schema: REPORT_SCHEMA,
            name: experiment.spec.name.clone(),
            hypothesis: experiment.spec.hypothesis.clone(),
            experiment: experiment.identity.to_hex(),
            base_config_hash: experiment.base_hash.to_hex(),
            ticks: experiment.spec.ticks,
            seeds: experiment.spec.seeds.clone(),
            conditions: experiment.conditions.clone(),
            control: control.clone(),
            selection: selection.unwrap_or_else(|| Selection {
                procedure: experiment.spec.selection.clone(),
                rule: None,
                selected: None,
                candidates: Vec::new(),
            }),
            counts,
            measures: experiment
                .measures()
                .iter()
                .map(|measure| ReportedMeasure {
                    name: measure.name,
                    basis: measure.basis,
                })
                .collect(),
            comparisons,
            runs: results
                .into_iter()
                .map(|(run, result)| ReportedRun {
                    ordinal: run.ordinal,
                    condition: run.condition,
                    split: run.split,
                    seed: run.seed,
                    config_hash: run.config_hash,
                    result,
                })
                .collect(),
            measurement_region: experiment.spec.measurement_region,
            regional_metrics: experiment.spec.regional_metrics,
        })
    }

    /// The report as pretty-printed JSON, ending in a newline.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if it cannot be serialized.
    pub fn to_json(&self) -> Result<String, CoreError> {
        let mut text =
            serde_json::to_string_pretty(self).map_err(|error| CoreError::StateConflict {
                operation: "serialize experiment report",
                detail: error.to_string(),
            })?;
        text.push('\n');
        Ok(text)
    }
}

#[cfg(test)]
mod record_tests {
    #![allow(
        clippy::expect_used,
        reason = "test failures identify the recording operation"
    )]

    use super::*;
    use serde::ser::SerializeMap as _;

    fn completion_fixture(
        directory: &Path,
    ) -> (Experiment, ExperimentWriter, PathBuf, ExperimentCatalog) {
        let spec: Spec = toml::from_str(
            r#"schema = "frankenlife.experiment.v1"
name = "supervised-completions"
hypothesis = "Independent completed worlds survive a sibling's failure."
base = "base.toml"
ticks = 2
metrics_every = 1
control = "control"
selection = "Keep every declared seed."
[seeds]
discovery = [11, 12]
held_out = []
[set]
"world.width" = 16.0
"world.height" = 16.0
"world.grid_width" = 16
"world.grid_height" = 16
"population.initial_count" = 8
"population.maximum_count" = 16
"sources.count" = 2
"sources.sigma_world_units" = 1.5
"reproduction.maximum_attempt_rate_per_second" = 0.0
"execution.cpu_workers" = 1
"execution.command_durability" = "volatile-in-memory"
[[conditions]]
name = "control"
[[conditions]]
name = "no-emission"
ablation = "no-emission"
"#,
        )
        .expect("completion specification");
        let experiment = Experiment::new(
            spec,
            include_str!("../../../presets/reference-small-world.toml"),
        )
        .expect("completion experiment");
        let writer = ExperimentWriter::open(directory).expect("experiment writer");
        let (runs, catalog) =
            open_experiment_dir(&experiment, &writer).expect("experiment directory");
        (experiment, writer, runs, catalog)
    }

    fn completion_job(ordinal: u64) -> Planned {
        Planned {
            ordinal,
            condition: 0,
            split: DISCOVERY,
            seed: ordinal + 10,
        }
    }

    fn completed_job(experiment: &Experiment, runs: &Path, ordinal: u64, retain: bool) -> Ran {
        let ran = run_one_cancellable(
            experiment,
            completion_job(ordinal),
            runs,
            ExperimentOptions {
                cpu_workers: Some(NonZeroUsize::MIN),
                controllers: ControllerChoice::Cpu,
            },
            &Host::current(),
            None,
            retain,
        )
        .expect("completed world")
        .expect("uncancelled world");
        assert_eq!(ran.result.status, "reached");
        ran
    }

    #[test]
    fn completed_worlds_are_cataloged_after_a_sibling_recording_failure() {
        let root = tempfile::tempdir().expect("directory");
        let (experiment, _writer, runs, mut catalog) = completion_fixture(root.path());
        let completed = completed_job(&experiment, &runs, 1, true);
        let row = completed.row.clone();
        let world = completed.world.clone().expect("retained endpoint");
        // Make a different job fail at its actual record-file creation, without
        // depending on permission bits, thread ordering or a full filesystem.
        std::fs::create_dir(runs.join("run-000002.partial")).expect("blocked record path");
        let error = run_one_cancellable(
            &experiment,
            completion_job(2),
            &runs,
            ExperimentOptions {
                cpu_workers: Some(NonZeroUsize::MIN),
                controllers: ControllerChoice::Cpu,
            },
            &Host::current(),
            None,
            true,
        )
        .err()
        .expect("sibling storage failure");
        assert!(matches!(error, CoreError::StorageFailed { .. }));

        let cancel = AtomicBool::new(false);
        let mut completions = StageCompletions::default();
        let mut emitted = Vec::new();
        for message in [
            WorkerMsg::Error(error.clone()),
            WorkerMsg::Cancelled,
            WorkerMsg::Completed(Box::new(completed)),
            WorkerMsg::Error(CoreError::Overflow {
                quantity: "later worker failure",
            }),
        ] {
            completions.receive(message, &mut catalog, &cancel, &mut |record| {
                emitted.push(record.clone());
            });
        }
        assert!(cancel.load(Ordering::Acquire));
        assert_eq!(completions.fatal, Some(error));
        assert!(!completions.catalog_failed);
        assert_eq!(completions.executed, 1);
        assert_eq!(completions.cancelled, 1);
        assert!(matches!(
            emitted.as_slice(),
            [
                ExperimentRecord::ExperimentWorld { ordinal: 1, world: saved, .. },
                ExperimentRecord::ExperimentRun { ordinal: 1, .. },
            ] if saved == &world
        ));

        drop(catalog);
        let mut catalog = ExperimentCatalog::open(
            &root.path().join(EXPERIMENT_CATALOG_FILE),
            &experiment.identity.to_hex(),
            experiment.design(),
        )
        .expect("reopen durable catalog");
        assert_eq!(catalog.runs().expect("durable jobs"), vec![row.clone()]);
        let records = std::fs::read(runs.join("run-000001.ndjson")).expect("published records");
        assert_eq!(Sha256Digest::of(&records).to_hex(), row.records_sha256);
        verify_retained_world(root.path(), &row, &world).expect("exact completed checkpoint");

        let mut resumed = Vec::new();
        let stats = run_stage_supervised(
            &experiment,
            &mut catalog,
            &[completion_job(1)],
            &runs,
            &EnsembleOptions::default(),
            &Host::current(),
            &mut |record| resumed.push(record.clone()),
        )
        .expect("resume completed work");
        assert_eq!(stats.executed, 0);
        assert_eq!(stats.skipped, 1);
        assert_eq!(stats.cancelled, 0);
        assert!(!stats.was_cancelled);
        assert!(resumed.is_empty(), "the completed world must not rerun");
    }

    #[test]
    fn catalog_failure_stops_later_completions_without_replacing_the_first_error() {
        for earlier_worker_error in [false, true] {
            let root = tempfile::tempdir().expect("directory");
            let (experiment, _writer, runs, mut catalog) = completion_fixture(root.path());
            let mut conflicting = completed_job(&experiment, &runs, 1, false);
            let completed = completed_job(&experiment, &runs, 2, false);
            let original = conflicting.row.clone();
            catalog.record(&original).expect("original job identity");
            conflicting.row.records_sha256 = Sha256Digest::of(b"different records").to_hex();

            let cancel = AtomicBool::new(false);
            let mut completions = StageCompletions::default();
            let mut emitted = Vec::new();
            let worker_error = CoreError::StorageFailed {
                operation: "publish sibling records",
                path: runs.join("run-000003.ndjson").display().to_string(),
                reason: "injected earlier worker failure".into(),
            };
            if earlier_worker_error {
                completions.receive(
                    WorkerMsg::Error(worker_error.clone()),
                    &mut catalog,
                    &cancel,
                    &mut |record| emitted.push(record.clone()),
                );
            }
            completions.receive(
                WorkerMsg::Completed(Box::new(conflicting)),
                &mut catalog,
                &cancel,
                &mut |record| emitted.push(record.clone()),
            );
            assert!(cancel.load(Ordering::Acquire));
            assert!(completions.catalog_failed);
            if earlier_worker_error {
                assert_eq!(completions.fatal, Some(worker_error));
            } else {
                assert!(matches!(
                    completions.fatal,
                    Some(CoreError::StateConflict {
                        operation: "catalog run",
                        ..
                    })
                ));
            }
            let first_error = completions.fatal.clone();
            for message in [
                WorkerMsg::Completed(Box::new(completed)),
                WorkerMsg::Cancelled,
                WorkerMsg::Error(CoreError::Overflow {
                    quantity: "later worker failure",
                }),
            ] {
                completions.receive(message, &mut catalog, &cancel, &mut |record| {
                    emitted.push(record.clone());
                });
            }
            assert_eq!(completions.fatal, first_error);
            assert_eq!(completions.executed, 0);
            assert_eq!(completions.cancelled, 1);
            assert!(emitted.is_empty(), "only cataloged jobs may be announced");
            drop(catalog);
            assert_eq!(
                ExperimentCatalog::read(&root.path().join(EXPERIMENT_CATALOG_FILE))
                    .expect("reopen catalog")
                    .runs()
                    .expect("unchanged jobs"),
                vec![original],
            );
        }
    }

    #[test]
    fn automatic_ensemble_workers_share_one_host_budget() {
        let nonzero = |value| NonZeroUsize::new(value).expect("positive test count");
        for (requested, pending, budget, expected_parallel, expected_workers) in [
            (1000, 1000, 8, 8, 1),
            (1000, 2, 8, 2, 4),
            (3, 20, 8, 3, 2),
            (16, 20, 1, 1, 1),
            (16, 1, 8, 1, 8),
        ] {
            assert_eq!(
                ensemble_workers(None, nonzero(requested), nonzero(pending), nonzero(budget)),
                (nonzero(expected_parallel), Some(nonzero(expected_workers))),
            );
        }
        for budget in 1..=16 {
            for requested in 2..=32 {
                for pending in 1..=32 {
                    let (parallel, workers) = ensemble_workers(
                        None,
                        nonzero(requested),
                        nonzero(pending),
                        nonzero(budget),
                    );
                    let workers = workers.expect("automatic parallel worker allowance").get();
                    let admitted = parallel.get();
                    assert!(admitted <= requested && admitted <= pending && admitted <= budget);
                    assert!(admitted * workers <= budget);
                    assert!(budget - admitted * workers < admitted);
                }
            }
        }
    }

    #[test]
    fn ensemble_workers_preserve_explicit_and_sequential_configuration_choices() {
        let nonzero = |value| NonZeroUsize::new(value).expect("positive test count");
        assert_eq!(
            ensemble_workers(None, NonZeroUsize::MIN, nonzero(5), nonzero(8)),
            (NonZeroUsize::MIN, None),
        );
        assert_eq!(
            ensemble_workers(Some(nonzero(3)), nonzero(12), nonzero(5), nonzero(2)),
            (nonzero(5), Some(nonzero(3))),
        );
        assert_eq!(
            ensemble_workers(Some(nonzero(3)), nonzero(12), NonZeroUsize::MIN, nonzero(2)),
            (NonZeroUsize::MIN, Some(nonzero(3))),
        );
    }

    #[test]
    fn writer_lease_recovers_unfinished_initialization_and_unlocks_shared_descriptors() {
        let root = tempfile::tempdir().expect("directory");
        let writer = ExperimentWriter::open(root.path()).expect("first writer");
        let inherited = writer.lock.try_clone().expect("inherited descriptor");
        assert!(!root.path().join(EXPERIMENT_CATALOG_FILE).exists());
        assert!(matches!(
            ExperimentWriter::open(root.path()),
            Err(CoreError::StateConflict { .. })
        ));
        drop(writer);
        // Only an unlocked marker survived initialization. An inherited file
        // description must not keep ownership alive after the guard is gone.
        let retry = ExperimentWriter::open(root.path()).expect("recovered writer");
        assert!(root.path().join(WRITER_LOCK_FILE).is_file());
        drop(inherited);
        drop(retry);
    }

    fn path(name: &str) -> PathBuf {
        let directory = std::env::temp_dir().join(format!(
            "flife-records-{}-{}-{name}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).expect("test directory");
        directory.join("records.ndjson")
    }

    #[test]
    fn streamed_records_preserve_ndjson_bytes_and_incremental_digest() {
        let path = path("bytes");
        let records = [
            serde_json::json!({"tick": 1, "text": "a quoted \"line\"\n🦀", "energy": -0.0}),
            serde_json::json!({"tick": 2, "payload": "x".repeat(3 * RECORD_BUFFER_BYTES)}),
            serde_json::json!({"tick": 3, "values": [null, true, 1.25, -2]}),
        ];
        // This is the former recording path, kept only as the serialization
        // compatibility oracle. The production path never holds this string.
        let mut previous = String::new();
        let mut file = RecordFile::create(&path).expect("open records");
        for record in &records {
            previous.push_str(&serde_json::to_string(record).expect("serialize"));
            previous.push('\n');
            file.record(record);
        }
        assert!(!path.exists(), "an unfinished job has no published records");
        assert!(
            std::fs::metadata(path.with_extension("partial"))
                .expect("partial")
                .len()
                > RECORD_BUFFER_BYTES as u64,
            "records reach disk before the run ends"
        );
        let hash = file.finish().expect("publish");
        assert_eq!(hash, Sha256Digest::of(previous.as_bytes()));
        assert_eq!(std::fs::read(&path).expect("records"), previous.as_bytes());
        assert!(!path.with_extension("partial").exists());
    }

    #[test]
    fn shard_import_publishes_the_verified_snapshot_without_clobbering() {
        let root = tempfile::tempdir().expect("directory");
        let source = root.path().join("source");
        let dest = root.path().join("run.ndjson");
        let bytes = b"0123456789abcdef\n".repeat(RECORD_BUFFER_BYTES);
        let hash = Sha256Digest::of(&bytes).to_hex();
        std::fs::write(&source, &bytes).expect("source records");
        let stage = || stage_import_records(&source, root.path(), "run.ndjson", &hash);
        let staged = stage().expect("stage");
        let duplicate = stage().expect("stage competing copy");
        let loser = stage().expect("stage another competing copy");
        assert!(!dest.exists());
        std::fs::write(&source, b"changed after verification").expect("replace source");
        assert!(stage().is_err());
        publish_import_records(staged, &dest, &hash).expect("publish snapshot");
        assert_eq!(std::fs::read(&dest).expect("destination"), bytes);
        publish_import_records(duplicate, &dest, &hash).expect("reuse equivalent winner");
        std::fs::write(&dest, b"another artifact").expect("replace destination");
        assert!(publish_import_records(loser, &dest, &hash).is_err());
        assert_eq!(
            std::fs::read(&dest).expect("conflict preserved"),
            b"another artifact"
        );
        assert_eq!(std::fs::read_dir(root.path()).expect("contents").count(), 2);
    }

    struct ShortWriter {
        bytes: Vec<u8>,
        limit: usize,
    }

    impl Write for ShortWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if self.bytes.len() == self.limit {
                return Err(std::io::Error::other("recording sink filled"));
            }
            let count = bytes.len().min(3).min(self.limit - self.bytes.len());
            self.bytes.extend_from_slice(&bytes[..count]);
            Ok(count)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn short_writes_hash_only_accepted_bytes_and_preserve_write_errors() {
        let mut output = HashedWriter {
            writer: ShortWriter {
                bytes: Vec::new(),
                limit: 9,
            },
            hash: Sha256Stream::new(),
        };
        let error = write_record(&mut output, &"abcdefghijklmnopqrstuvwxyz")
            .expect_err("the sink fills partway through the record");
        assert!(error.is_io());
        assert_eq!(output.writer.bytes, b"\"abcdefgh");
        assert_eq!(output.hash.finish(), Sha256Digest::of(b"\"abcdefgh"));
    }

    struct InvalidRecord;

    impl Serialize for InvalidRecord {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut map = serializer.serialize_map(Some(2))?;
            map.serialize_entry("written", &true)?;
            Err(serde::ser::Error::custom("a record cannot be serialized"))
        }
    }

    #[test]
    fn serialization_failure_is_sticky_and_preserves_previous_artifact() {
        let path = path("serialization-error");
        std::fs::write(&path, b"previous complete artifact\n").expect("previous artifact");
        {
            let mut file = RecordFile::create(&path).expect("open records");
            file.record(&InvalidRecord);
            file.record(&serde_json::json!({"ignored": true}));
            assert!(matches!(
                file.finish(),
                Err(CoreError::StateConflict {
                    operation: "serialize experiment record",
                    ..
                })
            ));
        }
        assert_eq!(
            std::fs::read(&path).expect("previous artifact"),
            b"previous complete artifact\n"
        );
        assert!(!path.with_extension("partial").exists());
    }

    #[test]
    fn interrupted_recording_discards_temporary_and_can_be_retried() {
        let path = path("interruption");
        {
            let mut file = RecordFile::create(&path).expect("open records");
            file.record(&"x".repeat(2 * RECORD_BUFFER_BYTES));
            assert!(path.with_extension("partial").exists());
        }
        assert!(!path.exists());
        assert!(!path.with_extension("partial").exists());
        // A process crash bypasses Drop; retry must replace its temporary too.
        std::fs::write(path.with_extension("partial"), b"interrupted JSON").expect("crash prefix");
        let mut file = RecordFile::create(&path).expect("retry opens records");
        file.record(&serde_json::json!({"complete": true}));
        file.finish().expect("retry publishes");
        assert_eq!(
            std::fs::read(&path).expect("records"),
            b"{\"complete\":true}\n"
        );
    }
}
