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

/// First-principles multi-scale neural biosphere (`V3-01`..`V3-12`):
/// 8-channel conserved nutrient carrier + 8-channel 4-octave dissipative
/// morphogens, continuous ambient substrate, static impermeable barriers &
/// gravity, `O(N)` CIC steric pressure, damped 2D viscous fluid momentum field
/// with flux-conservative upwind advection, 64-input SO(2) body-frame sensors,
/// per-channel nonlinear neural chemotaxis, and compact 4-aligned skip-recurrent
/// controllers. Strictly `INV-08` pure-field.
pub const FIELD_ECOLOGY_V3: &str = "field-ecology-v3";

/// [`FIELD_ECOLOGY_V3`] with all-zero raw controller outputs (chemistry-only control).
pub const FIELD_ECOLOGY_V3_CHEMISTRY_ONLY: &str = "field-ecology-v3-chemistry-only";

/// [`FIELD_ECOLOGY_V3`] with founder-drawn newborn genomes (inheritance control).
pub const FIELD_ECOLOGY_V3_FRESH_OFFSPRING: &str = "field-ecology-v3-fresh-offspring";

/// [`FIELD_ECOLOGY_V3`] with fixed controller weights across births while
/// chemistry and physiological traits mutate normally.
pub const FIELD_ECOLOGY_V3_FIXED_CONTROLLER: &str = "field-ecology-v3-fixed-controller";

/// First-principles multicellular biophysics biosphere (`field-ecology-v4`):
/// short-range selective cadherin adhesion and apical-basal PCP wedge polarity,
/// Kelvin-Voigt viscoelastic tissue coupling with Newton's-3rd-law actomyosin
/// contraction and tangential crawling shear, exact two-pass conservative
/// gap-junction ATP and bioelectric signal conduction (`Transfer::Trophallaxis`),
/// direct contact phagocytosis with physical armor shielding (`Transfer::LyticRelease`),
/// Hippo-YAP crowding-gated oriented mitosis, 4-channel conserved nutrient field
/// with 2-channel scent morphogens and drifting patchy blooms, and lean
/// SO(2)-equivariant `28 -> H -> 16` plus `E_reg[4x4]` independent F16 cellular
/// brains designed for 500K-2M live cells on RTX 4090 GPUs.
pub const FIELD_ECOLOGY_V4: &str = "field-ecology-v4";

/// [`FIELD_ECOLOGY_V4`] with all-zero raw controller outputs (chemistry-only control).
pub const FIELD_ECOLOGY_V4_CHEMISTRY_ONLY: &str = "field-ecology-v4-chemistry-only";

/// [`FIELD_ECOLOGY_V4`] with founder-drawn newborn genomes (inheritance control).
pub const FIELD_ECOLOGY_V4_FRESH_OFFSPRING: &str = "field-ecology-v4-fresh-offspring";

/// [`FIELD_ECOLOGY_V4`] with fixed controller weights across births while
/// baseline chemistry and epigenetic kick mutate normally.
pub const FIELD_ECOLOGY_V4_FIXED_CONTROLLER: &str = "field-ecology-v4-fixed-controller";

/// First-principles neural biomorphogenesis & ecological field-physics biosphere (`field-ecology-v5`).
pub const FIELD_ECOLOGY_V5: &str = "field-ecology-v5";

/// [`FIELD_ECOLOGY_V5`] with all-zero raw controller outputs (mechanics/chemistry-only control).
pub const FIELD_ECOLOGY_V5_CHEMISTRY_ONLY: &str = "field-ecology-v5-chemistry-only";

/// [`FIELD_ECOLOGY_V5`] with founder-drawn newborn genomes (inheritance control).
pub const FIELD_ECOLOGY_V5_FRESH_OFFSPRING: &str = "field-ecology-v5-fresh-offspring";

/// [`FIELD_ECOLOGY_V5`] with fixed controller weights across births while
/// baseline chemistry and morphological traits mutate normally (neural agency control).
pub const FIELD_ECOLOGY_V5_FIXED_CONTROLLER: &str = "field-ecology-v5-fixed-controller";

/// Continuum protoplasm biosphere (`field-ecology-v6`): variable-radius packed tissues,
/// 12-plane viscous fluid & 8-channel chemical moats/cross-feeding, 3-level vision & 40->H->28 brains.
pub const FIELD_ECOLOGY_V6: &str = "field-ecology-v6";

/// [`FIELD_ECOLOGY_V6`] with all-zero raw controller outputs (mechanics/chemistry-only control).
pub const FIELD_ECOLOGY_V6_CHEMISTRY_ONLY: &str = "field-ecology-v6-chemistry-only";

/// [`FIELD_ECOLOGY_V6`] with founder-drawn newborn genomes (inheritance control).
pub const FIELD_ECOLOGY_V6_FRESH_OFFSPRING: &str = "field-ecology-v6-fresh-offspring";

/// [`FIELD_ECOLOGY_V6`] with fixed controller weights across births while
/// chemistry and size traits mutate normally (neural agency control).
pub const FIELD_ECOLOGY_V6_FIXED_CONTROLLER: &str = "field-ecology-v6-fixed-controller";

/// Excitable neural particle-tissue biosphere (`field-ecology-v7`): asymmetric
/// `4x4` Particle-Life state forces, equivariant `32 -> H -> 16` F16 brains,
/// lean 6-plane field, and high-turnover Darwinian selection at `400k–1M` scale.
pub const FIELD_ECOLOGY_V7: &str = "field-ecology-v7";

/// [`FIELD_ECOLOGY_V7`] with all-zero raw controller outputs (mechanics-only control).
pub const FIELD_ECOLOGY_V7_CHEMISTRY_ONLY: &str = "field-ecology-v7-chemistry-only";

/// [`FIELD_ECOLOGY_V7`] with founder-drawn newborn genomes (no heredity control).
pub const FIELD_ECOLOGY_V7_FRESH_OFFSPRING: &str = "field-ecology-v7-fresh-offspring";

/// [`FIELD_ECOLOGY_V7`] with fixed controller weights across births while
/// `gene_id` and `interact_k` traits mutate normally (neural agency control).
pub const FIELD_ECOLOGY_V7_FIXED_CONTROLLER: &str = "field-ecology-v7-fixed-controller";

/// Pure-field ecology of 32 independent energy channels (`field-ecology-v8`):
/// inherited per-channel energy values, pushes and uptake rates, cooperative
/// shared uptake, and aimed waste. No rule names two organisms.
pub const FIELD_ECOLOGY_V8: &str = "field-ecology-v8";

/// [`FIELD_ECOLOGY_V8`] with founder-drawn newborn genomes (no heredity control).
pub const FIELD_ECOLOGY_V8_FRESH_OFFSPRING: &str = "field-ecology-v8-fresh-offspring";

/// [`FIELD_ECOLOGY_V8`] with every field push switched off (no taxis control).
pub const FIELD_ECOLOGY_V8_NO_PUSH: &str = "field-ecology-v8-no-push";

/// [`FIELD_ECOLOGY_V8`] with pressure: where the organisms standing on the grid
/// are denser than a declared rest density, each is pushed down the slope of
/// that density, so no crowd can collapse onto one point. The rule reads the
/// gridded count of organisms and names none of them.
pub const FIELD_ECOLOGY_V8_PRESSURE: &str = "field-ecology-v8-pressure";

/// [`FIELD_ECOLOGY_V8`] with a far sense: besides the slope under its feet, each
/// organism smells the difference between two points an inherited distance away
/// on either side, and an inherited signed weight says whether what draws it
/// near also draws it, or drives it off, from afar.
pub const FIELD_ECOLOGY_V8_RANGE: &str = "field-ecology-v8-range";

/// [`FIELD_ECOLOGY_V8`] in which nobody digests its own waste: a meal from the
/// channel an organism is writing to feeds it only by the share it writes
/// elsewhere. In V8 one family can eat what it has just written.
pub const FIELD_ECOLOGY_V8_CROSSFEED: &str = "field-ecology-v8-crossfeed";

/// Whether `model` names one of the six `field-ecology-v8*` models.
#[must_use]
pub fn is_v8_model(model: &str) -> bool {
    matches!(
        model,
        FIELD_ECOLOGY_V8
            | FIELD_ECOLOGY_V8_FRESH_OFFSPRING
            | FIELD_ECOLOGY_V8_NO_PUSH
            | FIELD_ECOLOGY_V8_PRESSURE
            | FIELD_ECOLOGY_V8_RANGE
            | FIELD_ECOLOGY_V8_CROSSFEED
    )
}

/// Independent energy channels in `field-ecology-v8`.
pub const V8_CHANNELS: u32 = 32;

/// `field-ecology-v8` network inputs: 32 levels, 64 relative gradients, 8 body scalars.
pub const V8_SENSOR_WIDTH: u32 = 104;

/// `field-ecology-v8` recurrent hidden width.
pub const V8_RECURRENT_WIDTH: u32 = 16;

/// `field-ecology-v8` network outputs: division, birth share, write gate,
/// write amount, 32 waste aims and 32 uptake gates.
pub const V8_ACTION_WIDTH: u32 = 68;

/// `field-ecology-v8` inherited chemistry: 32 energy values, 32 pushes,
/// 32 uptake rates, damping, push gain, sensing range and far weight. Only
/// [`FIELD_ECOLOGY_V8_RANGE`] reads the last two.
pub const V8_CHEMISTRY_GENES: u32 = 100;

/// Heritable values of one `field-ecology-v8` genome: the chemistry, then
/// input weights, recurrent weights, hidden biases, output weights and output biases.
pub const V8_GENOME_LENGTH: u32 = V8_CHEMISTRY_GENES
    + V8_RECURRENT_WIDTH * (V8_SENSOR_WIDTH + V8_RECURRENT_WIDTH + 1)
    + V8_ACTION_WIDTH * (V8_RECURRENT_WIDTH + 1);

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

/// Whether `model` names one of the four `field-ecology-v3*` models.
#[must_use]
pub fn is_v3_model(model: &str) -> bool {
    matches!(
        model,
        FIELD_ECOLOGY_V3
            | FIELD_ECOLOGY_V3_CHEMISTRY_ONLY
            | FIELD_ECOLOGY_V3_FRESH_OFFSPRING
            | FIELD_ECOLOGY_V3_FIXED_CONTROLLER
    )
}

/// Whether `model` names one of the four `field-ecology-v4*` models.
#[must_use]
pub fn is_v4_model(model: &str) -> bool {
    matches!(
        model,
        FIELD_ECOLOGY_V4
            | FIELD_ECOLOGY_V4_CHEMISTRY_ONLY
            | FIELD_ECOLOGY_V4_FRESH_OFFSPRING
            | FIELD_ECOLOGY_V4_FIXED_CONTROLLER
    )
}

/// Whether `model` names one of the four `field-ecology-v5*` models.
#[must_use]
pub fn is_v5_model(model: &str) -> bool {
    matches!(
        model,
        FIELD_ECOLOGY_V5
            | FIELD_ECOLOGY_V5_CHEMISTRY_ONLY
            | FIELD_ECOLOGY_V5_FRESH_OFFSPRING
            | FIELD_ECOLOGY_V5_FIXED_CONTROLLER
    )
}

/// Whether `model` names one of the four `field-ecology-v6*` models.
#[must_use]
pub fn is_v6_model(model: &str) -> bool {
    matches!(
        model,
        FIELD_ECOLOGY_V6
            | FIELD_ECOLOGY_V6_CHEMISTRY_ONLY
            | FIELD_ECOLOGY_V6_FRESH_OFFSPRING
            | FIELD_ECOLOGY_V6_FIXED_CONTROLLER
    )
}

/// Diffusible chemical morphogen/toxin channels in `field-ecology-v6` (`8`).
pub const V6_CHEM_CHANNELS: u32 = 8;

/// Dynamic F32 field planes in `V6FieldState`:
/// `E_ambient` + `E_organic` + `8` chemical channels + `u_x` + `u_y` = `12` planes.
pub const V6_FIELD_PLANES: u32 = 12;

/// Total 4-aligned SO(2)-invariant multi-scale sensor inputs in `field-ecology-v6` (`40`).
pub const V6_SENSOR_WIDTH: u32 = 40;

/// Per-organism recurrent bioelectric/epigenetic memory width in `field-ecology-v6` (`8`).
pub const V6_RECURRENT_WIDTH: u32 = 8;

/// Total 4-aligned linear controller output width in `field-ecology-v6` (`28`).
pub const V6_ACTION_WIDTH: u32 = 28;

/// Whether `model` names one of the four `field-ecology-v7*` models.
#[must_use]
pub fn is_v7_model(model: &str) -> bool {
    matches!(
        model,
        FIELD_ECOLOGY_V7
            | FIELD_ECOLOGY_V7_CHEMISTRY_ONLY
            | FIELD_ECOLOGY_V7_FRESH_OFFSPRING
            | FIELD_ECOLOGY_V7_FIXED_CONTROLLER
    )
}

/// Bioelectric state / scent / genetic-identity channel count in `field-ecology-v7` (`4`).
pub const V7_STATE_CHANNELS: u32 = 4;

/// Dynamic F32 field planes in `V7FieldState`: `E_amb`, `E_org`, `C_0..C_3` (`6`).
pub const V7_FIELD_PLANES: u32 = 6;

/// Total 4-aligned body-frame directional sensor inputs in `field-ecology-v7` (`32`).
pub const V7_SENSOR_WIDTH: u32 = 32;

/// Total 4-aligned linear controller outputs in `field-ecology-v7` (`16`).
pub const V7_ACTION_WIDTH: u32 = 16;

/// Entries in each cell's heritable asymmetric `4 x 4` Particle-Life matrix `K` (`16`).
pub const V7_INTERACT_PARAMS: u32 = 16;

/// Diffusible chemical signal channels in `field-ecology-v5` (`4`, SIMD `float4`-aligned).
pub const V5_CHEM_CHANNELS: u32 = 4;

/// Total planar F32 field planes in `V5FieldState`:
/// `1` conserved energy + `4` chemical signal channels + `1` barrier mask = `6` planes.
pub const V5_FIELD_PLANES: u32 = 6;

/// Maximum persistent topological bond slots per cell in `field-ecology-v5` (`4`).
pub const V5_MAX_BONDS: u32 = 4;

/// Total 4-aligned SO(2)/SO(4)-invariant multi-scale sensor inputs in `field-ecology-v5` (`36`).
pub const V5_SENSOR_WIDTH: u32 = 36;

/// Per-organism recurrent bioelectric/epigenetic state width in `field-ecology-v5` (`4`).
pub const V5_RECURRENT_WIDTH: u32 = 4;

/// Total 4-aligned linear controller output width in `field-ecology-v5` (`16`).
pub const V5_ACTION_WIDTH: u32 = 16;

/// Epigenetic regulatory matrix `E_reg` weights (`4 x 4 = 16`) at tail of V5 genome.
pub const V5_EREG_PARAMS: u32 = 16;

/// Conserved chemical moment channels in `field-ecology-v4` (`4`, SIMD `float4`-aligned).
pub const V4_MOMENT_CHANNELS: u32 = 4;

/// Diffusible scent/pheromone morphogen channels in `field-ecology-v4` (`2`: fast local + slow beacon).
pub const V4_MORPHOGEN_CHANNELS: u32 = 2;

/// Total planar F32 field planes in `V4FieldState`:
/// `1` energy + `4` chemical moments + `2` morphogens + `1` barrier mask = `8` planes.
pub const V4_FIELD_PLANES: u32 = 8;

/// Total 4-aligned SO(2)-equivariant contact-quadrant + field input width in `field-ecology-v4`
/// (`[0..4]` intrinsic, `[4..8]` bioelectric `h`, `[8..12]` local field/gradient,
/// `[12..16]` 4-quadrant contact density, `[16..20]` 4-quadrant kin/non-kin contact,
/// `[20..24]` gap-junction neighbor `h_nbr`, `[24..28]` scent + neighbor energy delta).
pub const V4_SENSOR_WIDTH: u32 = 28;

/// Per-organism recurrent bioelectric/epigenetic internal state width in `field-ecology-v4`.
pub const V4_RECURRENT_WIDTH: u32 = 4;

/// Total 4-aligned linear controller output width in `field-ecology-v4`
/// (`thrust_fwd`, `thrust_lat`, `turn`, `adhesion`, `contractile`, `shear_crawl`,
/// `armor`, `bite`, `polarity_strength`, `wedge`, `repro_gate`, `bud_angle`, `dh[0..4]`).
pub const V4_ACTION_WIDTH: u32 = 16;

/// Epigenetic regulatory matrix `E_reg` weights (`4 x 4 = 16`) stored at the tail of each
/// organism's F16 parameter block (`c_eff = normalize(c_base + alpha_epi * E_reg * h)`).
pub const V4_EREG_PARAMS: u32 = 16;

/// Conserved chemical moment channels in `field-ecology-v3` (`V3-01`, `V3-02`).
pub const V3_MOMENT_CHANNELS: u32 = 8;

/// Dissipative 4-octave morphogen channels in `field-ecology-v3` (`V3-01`, `V3-02`).
pub const V3_MORPHOGEN_CHANNELS: u32 = 8;

/// Total planar F32 field planes in `V3FieldState`:
/// `1` energy + `8` moments + `8` morphogens + `1` density + `2` fluid velocity + `1` barrier.
pub const V3_FIELD_PLANES: u32 = 21;

/// Non-recurrent SO(2) body-frame observation inputs in `field-ecology-v3` (`V3-05`).
pub const V3_OBSERVATION_WIDTH: u32 = 56;

/// Recurrent epigenetic internal state width in `field-ecology-v3` (`V3-05`).
pub const V3_RECURRENT_WIDTH: u32 = 8;

/// Total 4-aligned controller input width in `field-ecology-v3` (`56 + 8 = 64`).
pub const V3_SENSOR_WIDTH: u32 = V3_OBSERVATION_WIDTH + V3_RECURRENT_WIDTH;

/// Decoded action outputs in `field-ecology-v3` (`36 % 4 == 0`).
pub const V3_ACTION_WIDTH: u32 = 36;

/// Total linear controller outputs in `field-ecology-v3` (`36 + 2 * 8 = 52`, `52 % 4 == 0`).
pub const V3_RAW_OUTPUT_WIDTH: u32 = V3_ACTION_WIDTH + 2 * V3_RECURRENT_WIDTH;

/// Direct sensor-to-motor residual skip output width in `independent-skip-recurrent-mlp-v1` (`12 % 4 == 0`).
pub const V3_SKIP_OUTPUT_WIDTH: u32 = 12;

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

/// Parameters, weights plus biases, of a compact skip-connected recurrent MLP
/// `input -> hidden -> output` plus an optional direct linear skip matrix
/// `W_skip: [skip_output x input]` added onto `output[0..skip_output]` (`V3-06`).
///
/// # Errors
/// [`CoreError::NumericalInvalid`] for zero `input`, `hidden`, or `output`, or
/// if `skip_output > output`; [`CoreError::Overflow`] past `u64::MAX`.
pub fn skip_recurrent_parameter_count(
    input: u32,
    hidden: u32,
    output: u32,
    skip_output: u32,
) -> Result<u64, CoreError> {
    if skip_output > output {
        return Err(CoreError::NumericalInvalid {
            quantity: "skip output width",
            detail: format!("skip_output ({skip_output}) exceeds output width ({output})"),
        });
    }
    let dense = dense_parameter_count(input, &[hidden], output)?;
    let skip = u64::from(input)
        .checked_mul(u64::from(skip_output))
        .ok_or(CoreError::Overflow {
            quantity: "skip parameter count",
        })?;
    dense.checked_add(skip).ok_or(CoreError::Overflow {
        quantity: "parameter count",
    })
}

/// Parameters, weights plus biases plus trailing `4 x 4` epigenetic regulatory
/// matrix `E_reg`, of a `field-ecology-v4` cellular recurrent controller
/// `28 -> h -> 16` + `E_reg[4x4]`.
///
/// Exact count: `(28 + 1) * h + (h + 1) * 16 + 16`.
/// - `h = 16` -> `752` F16 parameters (`1,504` bytes/cell).
/// - `h = 24` -> `1,112` F16 parameters (`2,224` bytes/cell).
/// - `h = 32` -> `1,472` F16 parameters (`2,944` bytes/cell).
///
/// # Errors
/// [`CoreError::NumericalInvalid`] for zero `h`;
/// [`CoreError::Overflow`] past `u64::MAX`.
pub fn v4_brain_parameter_count(h: u32) -> Result<u64, CoreError> {
    let dense = dense_parameter_count(V4_SENSOR_WIDTH, &[h], V4_ACTION_WIDTH)?;
    dense
        .checked_add(u64::from(V4_EREG_PARAMS))
        .ok_or(CoreError::Overflow {
            quantity: "v4 parameter count",
        })
}

/// Parameters, weights plus biases plus trailing `4 x 4` epigenetic matrix `E_reg`,
/// of a `field-ecology-v5` cellular recurrent controller `36 -> h -> 16` + `E_reg[4x4]`.
///
/// Exact count: `(36 + 1) * h + (h + 1) * 16 + 16`.
/// - `h = 16` -> `880` F16 parameters (`1,760` bytes/cell).
/// - `h = 24` -> `1,304` F16 parameters (`2,608` bytes/cell).
/// - `h = 32` -> `1,728` F16 parameters (`3,456` bytes/cell).
///
/// # Errors
/// [`CoreError::NumericalInvalid`] for zero `h`;
/// [`CoreError::Overflow`] past `u64::MAX`.
pub fn v5_brain_parameter_count(h: u32) -> Result<u64, CoreError> {
    let dense = dense_parameter_count(V5_SENSOR_WIDTH, &[h], V5_ACTION_WIDTH)?;
    dense
        .checked_add(u64::from(V5_EREG_PARAMS))
        .ok_or(CoreError::Overflow {
            quantity: "v5 parameter count",
        })
}

/// Parameters (weights plus biases) of a `field-ecology-v6` protoplasm controller `40 -> h -> 28`.
/// - `h = 24` -> `1,684` F16 parameters (`3,368` bytes/cell).
/// - `h = 32` -> `2,236` F16 parameters (`4,472` bytes/cell).
///
/// # Errors
/// [`CoreError::NumericalInvalid`] for zero `h`;
/// [`CoreError::Overflow`] past `u64::MAX`.
pub fn v6_brain_parameter_count(h: u32) -> Result<u64, CoreError> {
    dense_parameter_count(V6_SENSOR_WIDTH, &[h], V6_ACTION_WIDTH)
}

/// Parameters (weights plus biases) of a `field-ecology-v7` equivariant Particle-NCA controller `32 -> h -> 16`.
/// - `h = 12` -> `604` F16 parameters (`1,208` bytes/cell).
/// - `h = 16` -> `800` F16 parameters (`1,600` bytes/cell).
///
/// # Errors
/// [`CoreError::NumericalInvalid`] for zero `h`;
/// [`CoreError::Overflow`] past `u64::MAX`.
pub fn v7_brain_parameter_count(h: u32) -> Result<u64, CoreError> {
    dense_parameter_count(V7_SENSOR_WIDTH, &[h], V7_ACTION_WIDTH)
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
