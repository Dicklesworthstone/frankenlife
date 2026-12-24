//! State-compatible parameter changes at a durable branch (plan §14.4,
//! §15.3, §16.3). A child keeps its parent's identities, random addresses,
//! controller ABI, genomes, held decisions and physical state. Only the
//! explicitly admitted rates and scientific controls below can change
//! before its next tick; changing a control never changes the mechanism
//! family or resets the inherited state.

use std::collections::{BTreeMap, BTreeSet};

use crate::{CoreError, RunConfig, ValidatedConfig, model, schema};

/// Configuration keys a checkpoint branch may change. Every other field,
/// including run name, seed, storage dtype, controller cadence, topology
/// catalog, V2 features and execution quotas, must remain equal. The model
/// identity has a separate, conditional scientific-control policy in
/// [`branch_config_changes`]. Both configurations must independently pass
/// ordinary validation.
pub const BRANCH_PARAMETER_KEYS: &[&str] = &[
    "architecture_mutation.enabled",
    "architecture_mutation.probability_per_birth",
    "costs.basal_energy_per_second",
    "costs.birth_energy",
    "costs.motion_energy_per_speed_squared_second",
    "costs.neural_energy_per_parameter_evaluation",
    "costs.sensor_energy_per_second_at_unit_scale",
    "emission.maximum_fractional_rate_per_second",
    "emission.transfer_efficiency",
    "mutation.chemistry_standard_deviation",
    "mutation.replacement_probability",
    "mutation.sensing_log_scale_standard_deviation",
    "mutation.weight_probability",
    "mutation.weight_standard_deviation",
];

/// Scientific controls may change within one mechanism family, never
/// between families. Keep explicit membership: a future registered model
/// must not gain branch compatibility merely by sharing a name prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BranchModelFamily {
    FieldEcologyV1,
    Contact,
    ContactInhibition,
    ContactSorting,
    FieldEcologyV2,
}

fn branch_model_family(name: &str) -> Option<BranchModelFamily> {
    match name {
        model::FIELD_ECOLOGY_V1
        | model::FIELD_ECOLOGY_V1_CHEMISTRY_ONLY
        | model::FIELD_ECOLOGY_V1_FRESH_OFFSPRING
        | model::FIELD_ECOLOGY_V1_FROZEN_DECISIONS
        | model::FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS
        | model::FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE => Some(BranchModelFamily::FieldEcologyV1),
        model::FIELD_ECOLOGY_V1_CONTACT
        | model::FIELD_ECOLOGY_V1_CONTACT_CHEMISTRY_ONLY
        | model::FIELD_ECOLOGY_V1_CONTACT_FRESH_OFFSPRING => Some(BranchModelFamily::Contact),
        model::FIELD_ECOLOGY_V1_CONTACT_INHIBITION
        | model::FIELD_ECOLOGY_V1_CONTACT_INHIBITION_CHEMISTRY_ONLY
        | model::FIELD_ECOLOGY_V1_CONTACT_INHIBITION_FRESH_OFFSPRING => {
            Some(BranchModelFamily::ContactInhibition)
        }
        model::FIELD_ECOLOGY_V1_CONTACT_SORTING
        | model::FIELD_ECOLOGY_V1_CONTACT_SORTING_CHEMISTRY_ONLY
        | model::FIELD_ECOLOGY_V1_CONTACT_SORTING_FRESH_OFFSPRING => {
            Some(BranchModelFamily::ContactSorting)
        }
        model::FIELD_ECOLOGY_V2
        | model::FIELD_ECOLOGY_V2_CHEMISTRY_ONLY
        | model::FIELD_ECOLOGY_V2_FRESH_OFFSPRING
        | model::FIELD_ECOLOGY_V2_FIXED_CONTROLLER
        | model::FIELD_ECOLOGY_V2_FROZEN_DECISIONS
        | model::FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS
        | model::FIELD_ECOLOGY_V2_SHUFFLED_INHERITANCE => Some(BranchModelFamily::FieldEcologyV2),
        _ => None,
    }
}

/// Check that `child` can run from `parent`'s exact committed state, and
/// return the changed parameter keys in lexical order. Equal effective
/// configurations return an empty list.
///
/// Model changes are symmetric within five explicit groups:
/// - V1 baseline and its chemistry-only, fresh-offspring, frozen-decisions,
///   shuffled-decisions and shuffled-inheritance controls;
/// - contact and its chemistry-only and fresh-offspring controls;
/// - contact-inhibition and its two corresponding controls;
/// - contact-sorting and its two corresponding controls;
/// - V2 baseline and its six registered scientific controls.
///
/// Every other model, including ungated-motion, may only keep its identity.
/// Contact settings and all V2 features stay equal, even for equal ABIs.
/// Changed model identities are reported as `model` beside any rate keys.
/// The inherited field, genomes, raw held outputs and recurrent state are
/// not transformed. Entering frozen-decisions holds the current held raw
/// outputs; it cannot reconstruct an organism's first lifetime outputs.
/// Invalid outputs still receive their normal forced first evaluation.
///
/// This compares complete typed configurations after substituting only
/// [`BRANCH_PARAMETER_KEYS`] and a model change admitted above. New or
/// non-canonicalized fields therefore remain refused unless explicitly
/// admitted here; the schema table is used only to name differences,
/// never to decide compatibility.
///
/// # Errors
/// [`CoreError::StateConflict`] for any non-admitted configuration change.
pub fn branch_config_changes(
    parent: &ValidatedConfig,
    child: &ValidatedConfig,
) -> Result<Vec<String>, CoreError> {
    let mut permitted = parent.config().clone();
    let target = child.config();
    if let Some(family) = branch_model_family(&permitted.model)
        && branch_model_family(&target.model) == Some(family)
    {
        permitted.model.clone_from(&target.model);
    }
    permitted.architecture_mutation.enabled = target.architecture_mutation.enabled;
    permitted.architecture_mutation.probability_per_birth =
        target.architecture_mutation.probability_per_birth;
    permitted.costs.basal_energy_per_second = target.costs.basal_energy_per_second;
    permitted.costs.birth_energy = target.costs.birth_energy;
    permitted.costs.motion_energy_per_speed_squared_second =
        target.costs.motion_energy_per_speed_squared_second;
    permitted.costs.neural_energy_per_parameter_evaluation =
        target.costs.neural_energy_per_parameter_evaluation;
    permitted.costs.sensor_energy_per_second_at_unit_scale =
        target.costs.sensor_energy_per_second_at_unit_scale;
    permitted.emission.maximum_fractional_rate_per_second =
        target.emission.maximum_fractional_rate_per_second;
    permitted.emission.transfer_efficiency = target.emission.transfer_efficiency;
    permitted.mutation.chemistry_standard_deviation = target.mutation.chemistry_standard_deviation;
    permitted.mutation.replacement_probability = target.mutation.replacement_probability;
    permitted.mutation.sensing_log_scale_standard_deviation =
        target.mutation.sensing_log_scale_standard_deviation;
    permitted.mutation.weight_probability = target.mutation.weight_probability;
    permitted.mutation.weight_standard_deviation = target.mutation.weight_standard_deviation;
    if permitted != *target {
        let refused = changed_keys(&permitted, target);
        return Err(CoreError::StateConflict {
            operation: "branch configuration",
            detail: if refused.is_empty() {
                "a non-admitted configuration field changed".into()
            } else {
                format!(
                    "these parameters cannot change at a checkpoint branch: {}",
                    refused.join(", ")
                )
            },
        });
    }
    Ok(changed_keys(parent.config(), target))
}

fn changed_keys(parent: &RunConfig, child: &RunConfig) -> Vec<String> {
    let parent: BTreeMap<_, _> = schema::fields(parent)
        .into_iter()
        .map(|field| (field.path(), field.value))
        .collect();
    let child: BTreeMap<_, _> = schema::fields(child)
        .into_iter()
        .map(|field| (field.path(), field.value))
        .collect();
    let keys: BTreeSet<_> = parent.keys().chain(child.keys()).cloned().collect();
    keys.into_iter()
        .filter(|key| parent.get(key) != child.get(key))
        .collect()
}
