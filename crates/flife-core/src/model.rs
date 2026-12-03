//! Fixed facts of the `field-ecology-v1` model and checked capacity
//! arithmetic (plan §6.1–§6.4, §7.5, A.2).

use crate::error::CoreError;

/// The model identity this build implements.
pub const FIELD_ECOLOGY_V1: &str = "field-ecology-v1";

/// `field-ecology-v1` with one rule changed, for the chemistry-only control
/// (plan §15.3, §21.6, H2; FL-041): every controller is evaluated, and its
/// evaluation charged, exactly as in `field-ecology-v1`, but its actions
/// are decoded from an all-zero raw output, so no organism's decisions
/// depend on what it senses or on its controller.
pub const FIELD_ECOLOGY_V1_CHEMISTRY_ONLY: &str = "field-ecology-v1-chemistry-only";

/// `field-ecology-v1` with each organism's first evaluated raw actions held
/// for its lifetime (plan §15.3, H2; FL-041). Controllers still evaluate and
/// pay their normal costs at the configured cadence, and recurrent state
/// still evolves. Only the action outputs are frozen; every newborn starts
/// without held actions and obtains its own on its forced first evaluation.
/// A checkpoint branch entering this control freezes the raw outputs held
/// at the fork; see [`crate::branch_config_changes`].
pub const FIELD_ECOLOGY_V1_FROZEN_DECISIONS: &str = "field-ecology-v1-frozen-decisions";

/// `field-ecology-v1` with a deterministic single-cycle permutation of raw
/// action vectors among each tick's due controllers (plan §15.3, H2; FL-041).
/// Every controller still evaluates on its own inputs and recurrent state,
/// and pays its normal cost. Only actions change owners; recurrent state,
/// gradients and evaluation cadence stay local. Non-due and singleton
/// cohorts are unchanged, and assigned actions are held until next due.
pub const FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS: &str = "field-ecology-v1-shuffled-decisions";

/// `field-ecology-v1` with one rule changed, for the inheritance control
/// (plan §15.3 "freshly randomized offspring", §21.6; FL-041): a newborn's
/// genome is drawn as a founder's would be at the newborn's own organism
/// identity (A.3 items 2–3), instead of mutated from its parent's. Births,
/// their energy and every other rule are unchanged.
pub const FIELD_ECOLOGY_V1_FRESH_OFFSPRING: &str = "field-ecology-v1-fresh-offspring";

/// `field-ecology-v1` with the normally mutated genomes of each tick's
/// admitted newborns shuffled among them (plan §15.3, §21.6; FL-041).
/// Cohorts of two or more use a semantic-random single-cycle permutation,
/// so no child receives its own reproductive parent's genome proposal.
/// The exact genome multiset and birth budgets are preserved. Singleton
/// cohorts are unchanged; non-genetic newborn state stays with its birth.
pub const FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE: &str = "field-ecology-v1-shuffled-inheritance";

/// `field-ecology-v1` with one rule changed (plan §5.4): the chemical
/// response's gain `g_u` is 1 instead of the tick's uptake ratio
/// `U / (Δt U_max)`, so an organism that absorbed nothing still follows the
/// field. Motion is still bounded by `maximum_acceleration` and
/// `maximum_speed` and paid at `c_v ‖v‖²` from what the organism holds, so a
/// starving organism can spend its last energy moving towards food.
pub const FIELD_ECOLOGY_V1_UNGATED_MOTION: &str = "field-ecology-v1-ungated-motion";

/// `field-ecology-v1` with one rule added (plan §5.4's "direct collisions,
/// adhesion … define later model variants"): every organism is a disk of
/// the `[contact]` table's diameter `D`, and after phase 8 each survivor is
/// displaced by `k/2` of its overlap with every other survivor, and pulled
/// towards each one within `R D` by an adhesion `k_a` scaled by the square
/// of their affinities' positive cosine, the sum clamped to
/// `min(D/2, ½ min(h_x, h_y))`. Contact moves positions only: no velocity,
/// energy or ledger entry changes. The model requires the `[contact]` table;
/// every other refuses it. See `flife_engine::contact`.
pub const FIELD_ECOLOGY_V1_CONTACT: &str = "field-ecology-v1-contact";

/// [`FIELD_ECOLOGY_V1_CONTACT`] with
/// [`FIELD_ECOLOGY_V1_CHEMISTRY_ONLY`]'s rule: its chemistry-only control.
pub const FIELD_ECOLOGY_V1_CONTACT_CHEMISTRY_ONLY: &str = "field-ecology-v1-contact-chemistry-only";

/// [`FIELD_ECOLOGY_V1_CONTACT`] with
/// [`FIELD_ECOLOGY_V1_FRESH_OFFSPRING`]'s rule: its inheritance control.
pub const FIELD_ECOLOGY_V1_CONTACT_FRESH_OFFSPRING: &str =
    "field-ecology-v1-contact-fresh-offspring";

/// [`FIELD_ECOLOGY_V1_CONTACT`] with contact inhibition of locomotion (plan
/// §5.4): after the contact model's displacement, `[contact] sweeps − 1`
/// further sweeps push overlapping bodies apart only, each from the
/// positions the last one left, and a survivor then loses the share
/// `[contact] inhibition` of the part of its velocity opposed to the push of
/// the bodies it overlapped, summed over its sweeps (adhesion's pull does
/// not count). It keeps the rest of its velocity, so no speed is added and
/// no energy or ledger entry changes.
/// See `flife_engine::contact`.
pub const FIELD_ECOLOGY_V1_CONTACT_INHIBITION: &str = "field-ecology-v1-contact-inhibition";

/// [`FIELD_ECOLOGY_V1_CONTACT_INHIBITION`] with
/// [`FIELD_ECOLOGY_V1_CHEMISTRY_ONLY`]'s rule: its chemistry-only control.
pub const FIELD_ECOLOGY_V1_CONTACT_INHIBITION_CHEMISTRY_ONLY: &str =
    "field-ecology-v1-contact-inhibition-chemistry-only";

/// [`FIELD_ECOLOGY_V1_CONTACT_INHIBITION`] with
/// [`FIELD_ECOLOGY_V1_FRESH_OFFSPRING`]'s rule: its inheritance control.
pub const FIELD_ECOLOGY_V1_CONTACT_INHIBITION_FRESH_OFFSPRING: &str =
    "field-ecology-v1-contact-inhibition-fresh-offspring";

/// [`FIELD_ECOLOGY_V1_CONTACT`] with cell sorting (plan §5.4): unlike
/// chemistry repels. Within adhesion's reach, the pull's weight `w²`, the
/// square of the affinities' positive cosine, becomes `(1 + r) w² − r` with
/// `r` the `[contact] repulsion`: bodies as alike as `w² > r / (1 + r)` still
/// pull, less strongly, and less alike ones push apart over the same shell,
/// most strongly `r` times adhesion's pull. Contact still moves positions
/// only. See `flife_engine::contact`.
pub const FIELD_ECOLOGY_V1_CONTACT_SORTING: &str = "field-ecology-v1-contact-sorting";

/// [`FIELD_ECOLOGY_V1_CONTACT_SORTING`] with
/// [`FIELD_ECOLOGY_V1_CHEMISTRY_ONLY`]'s rule: its chemistry-only control.
pub const FIELD_ECOLOGY_V1_CONTACT_SORTING_CHEMISTRY_ONLY: &str =
    "field-ecology-v1-contact-sorting-chemistry-only";

/// [`FIELD_ECOLOGY_V1_CONTACT_SORTING`] with
/// [`FIELD_ECOLOGY_V1_FRESH_OFFSPRING`]'s rule: its inheritance control.
pub const FIELD_ECOLOGY_V1_CONTACT_SORTING_FRESH_OFFSPRING: &str =
    "field-ecology-v1-contact-sorting-fresh-offspring";

/// Modular emergent animal-tissue & eusocial super-colony model family
/// (`V2-01`). Every modular feature defaults via `v2.profile = "auto"` and is
/// independently toggleable via TOML or founding CLI flags; disabling all v2
/// features reproduces `field-ecology-v1` (or `field-ecology-v1-contact` when
/// `[contact]` is present) bit-for-bit.
pub const FIELD_ECOLOGY_V2: &str = "field-ecology-v2";

/// [`FIELD_ECOLOGY_V2`] with all-zero raw controller outputs (chemistry-only control).
pub const FIELD_ECOLOGY_V2_CHEMISTRY_ONLY: &str = "field-ecology-v2-chemistry-only";

/// [`FIELD_ECOLOGY_V2`] with founder-drawn newborn genomes (inheritance control).
pub const FIELD_ECOLOGY_V2_FRESH_OFFSPRING: &str = "field-ecology-v2-fresh-offspring";

/// [`FIELD_ECOLOGY_V2`] with fixed controller weights and topology across births
/// while chemistry, motion, sensing, and v2 heritable traits mutate normally.
pub const FIELD_ECOLOGY_V2_FIXED_CONTROLLER: &str = "field-ecology-v2-fixed-controller";

/// [`FIELD_ECOLOGY_V2`] with [`FIELD_ECOLOGY_V1_FROZEN_DECISIONS`]'s rule:
/// the first evaluated actions stay fixed while recurrent state evolves.
/// Entering this control at a checkpoint freezes the currently held raw actions.
pub const FIELD_ECOLOGY_V2_FROZEN_DECISIONS: &str = "field-ecology-v2-frozen-decisions";

/// [`FIELD_ECOLOGY_V2`] with [`FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS`]'s
/// due-cohort action permutation. Each organism retains its own recurrent
/// state, including separately declared state-mediated V2 effects.
pub const FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS: &str = "field-ecology-v2-shuffled-decisions";

/// [`FIELD_ECOLOGY_V2`] with [`FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE`]'s
/// admitted-newborn genome permutation. Epigenetic state and initial
/// polarity orientation still come from the reproductive parent.
pub const FIELD_ECOLOGY_V2_SHUFFLED_INHERITANCE: &str = "field-ecology-v2-shuffled-inheritance";

/// Whether `model` names a registered `field-ecology-v2*` model.
#[must_use]
pub fn is_v2_model(model: &str) -> bool {
    matches!(
        model,
        FIELD_ECOLOGY_V2
            | FIELD_ECOLOGY_V2_CHEMISTRY_ONLY
            | FIELD_ECOLOGY_V2_FRESH_OFFSPRING
            | FIELD_ECOLOGY_V2_FIXED_CONTROLLER
            | FIELD_ECOLOGY_V2_FROZEN_DECISIONS
            | FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS
            | FIELD_ECOLOGY_V2_SHUFFLED_INHERITANCE
    )
}

/// The most contact sweeps a tick may run.
pub const MAXIMUM_CONTACT_SWEEPS: u32 = 16;

/// Chemical moment channels per field cell (§4.2).
pub const MOMENT_CHANNELS: u32 = 32;

/// Intrinsic sensor inputs: internal energy, age, vx, vy and recent energy
/// change (§6.1).
pub const INTRINSIC_INPUTS: u32 = 5;

/// Controller inputs: energy and every channel's value, x derivative and
/// y derivative, plus the intrinsic inputs: `3 (1 + 32) + 5 = 104` (§6.1).
pub const SENSOR_WIDTH: u32 = 3 * (1 + MOMENT_CHANNELS) + INTRINSIC_INPUTS;

/// Raw controller outputs (§6.3).
pub const ACTION_WIDTH: u32 = 36;

/// Maximum sensor + recurrent input width admitted by `field-ecology-v2` (`V2-01`).
pub const MAX_SENSOR_WIDTH: u32 = 128;

/// Maximum held action output width stored per organism in `HeldOutput` (`V2-01`).
pub const MAX_ACTION_WIDTH: u32 = 48;

/// Hidden layers the dense catalog admits: one or two (§6.4).
pub const MAXIMUM_HIDDEN_LAYERS: usize = 2;

/// Maximum per-organism recurrent internal state width admitted by
/// `independent-recurrent-mlp-v1` (plan §25.2; FL-054).
pub const MAXIMUM_RECURRENT_STATE_WIDTH: u32 = 16;

/// Maximum raw controller output width including `2 * S` trailing recurrent logits (`V2-01`).
pub const MAX_CONTROLLER_OUTPUT_WIDTH: u32 = MAX_ACTION_WIDTH + 2 * MAXIMUM_RECURRENT_STATE_WIDTH;

/// Parameters, weights plus biases, of a dense network
/// `input → hidden… → output` (§6.2).
///
/// # Errors
/// [`CoreError::NumericalInvalid`] for a zero width;
/// [`CoreError::Overflow`] past `u64::MAX`.
pub fn dense_parameter_count(input: u32, hidden: &[u32], output: u32) -> Result<u64, CoreError> {
    let mut total: u64 = 0;
    let mut fan_in = u64::from(input);
    for &width in hidden.iter().chain(std::iter::once(&output)) {
        if fan_in == 0 || width == 0 {
            return Err(CoreError::NumericalInvalid {
                quantity: "layer width",
                detail: "a dense layer width is zero".into(),
            });
        }
        let fan_out = u64::from(width);
        let layer = fan_in
            .checked_mul(fan_out)
            .and_then(|weights| weights.checked_add(fan_out))
            .ok_or(CoreError::Overflow {
                quantity: "parameter count",
            })?;
        total = total.checked_add(layer).ok_or(CoreError::Overflow {
            quantity: "parameter count",
        })?;
        fan_in = fan_out;
    }
    Ok(total)
}

/// Bytes for `organisms` genomes of `parameters` each at `dtype_bytes`
/// (the fixed logical genome charge of §7.5; deduplication never lowers it).
///
/// # Errors
/// [`CoreError::Overflow`] past `u64::MAX`.
pub fn genome_bank_bytes(
    organisms: u64,
    parameters: u64,
    dtype_bytes: u64,
) -> Result<u64, CoreError> {
    organisms
        .checked_mul(parameters)
        .and_then(|values| values.checked_mul(dtype_bytes))
        .ok_or(CoreError::Overflow {
            quantity: "genome bank bytes",
        })
}
