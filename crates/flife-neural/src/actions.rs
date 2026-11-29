//! The action ABI: decoding the 36 raw outputs of a linear final layer
//! (plan §6.2, §6.3, §7.4, A.1, Appendix C.11).
//!
//! The controller's final affine layer is linear. Sigmoid is applied
//! exactly once, here, with the sign-stable branch of
//! `flife_core::numerics::sigmoid`. Applying `tanh` first would confine
//! every gate to about `[0.269, 0.731]`.
//!
//! Output order follows §6.3's table:
//! - `0`: reproduction. The attempt rate is `λ = λ_max σ(o)` and the
//!   probability of an attempt this tick is `p = 1 − e^(−λΔt)`, through the
//!   stable `expm1` (§7.4, C.11).
//! - `1`: child energy share. `β = β_min + (β_max − β_min) σ(o)`, clamped to
//!   `[β_min, β_max]` as computed.
//! - `2`: emission gate, `σ(o)`. Emission needs `σ(o) > θ_emit`.
//! - `3..35`: emission direction, the 32 raw outputs normalized to a unit
//!   vector. Under `no-emission-no-charge`, a norm at or below the zero
//!   threshold means no emission and no charge.
//! - `35`: emission spending. `f = 1 − e^(−r_max σ(o) Δt)` of the energy
//!   available at the emission stage, through the stable `expm1` (A.1).
//!
//! Everything is decoded before any state changes (§6.3). A held output is
//! decoded again every tick against that tick's budget; this module returns
//! fractions, never amounts.

use std::ops::Range;

use flife_core::numerics::{
    expm1_neg, expm1_neg_2, shrink_to_left_fold_norm_limit, sigmoid, sigmoid_4, tanh, tanh_4,
};
use flife_core::{CoreError, TimeStep, V2Abi, ValidatedConfig};
use flife_field::settle::{EmissionAction, MotorSteeringInputs};
use flife_field::sources::unit_direction;
use flife_field::state::CHANNELS;

use crate::controller::{
    INDEPENDENT_DENSE_MLP_V1, INDEPENDENT_RECURRENT_MLP_V1, MAXIMUM_RECURRENT_STATE_WIDTH,
};

/// Baseline `field-ecology-v1` controller outputs (`4 + 32 = 36`).
pub const ACTION_WIDTH: usize = 4 + CHANNELS;

/// Maximum action outputs stored in `HeldOutput.outputs` across all
/// `field-ecology-v2` feature combinations.
pub const MAX_ACTION_WIDTH: usize = 48;

/// Maximum total linear output width of a controller, including up to
/// `2 * MAXIMUM_RECURRENT_STATE_WIDTH` (`32`) trailing recurrent candidate and
/// gate logits (`48 + 32 = 80`).
pub const MAX_CONTROLLER_OUTPUT_WIDTH: usize = MAX_ACTION_WIDTH + 2 * MAXIMUM_RECURRENT_STATE_WIDTH;

/// Number of extra outputs appended by `so2-motor`: `(m_e, m_c, m_perp, m_prop)`.
pub const SO2_MOTOR_OUTPUTS: usize = 4;

/// Number of extra outputs appended by `so2-budding`: `(o_rad, o_tan)`.
pub const SO2_BUDDING_OUTPUTS: usize = 2;

/// Number of extra outputs appended by `emt-gate`: `o_adh`.
pub const EMT_GATE_OUTPUTS: usize = 1;

/// Number of extra outputs appended by `wake-offset` (`polarized-pump-v1` +
/// `neural-output-v1`): `o_pump`.
pub const WAKE_PUMP_OUTPUTS: usize = 1;

/// Pure scientific action and raw controller output layout (V2-01).
///
/// Fixed slot order:
/// - `0..36`: baseline `field-ecology-v1` action logits (immutable);
/// - `+4` if `so2-motor`: `(m_e, m_c, m_perp, m_prop)`;
/// - `+2` if `so2-budding`: `(o_rad, o_tan)`;
/// - `+1` if `emt-gate`: `o_adh`;
/// - `+1` if `wake-offset` (`polarized-pump-v1` + `neural-output-v1`): `o_pump`;
/// - trailing `+2*S` if recurrent / `epigenetic-recurrence` (consumed into
///   `HeldOutput.state`, not stored in `HeldOutput.outputs`):
///   `cand[0..S]`, `gate[0..S]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ActionLayout {
    so2_motor: Option<usize>,
    so2_budding: Option<usize>,
    emt_gate: Option<usize>,
    wake_pump: Option<usize>,
    action_width: usize,
    recurrent_state_width: usize,
}

impl ActionLayout {
    /// Baseline stateless `field-ecology-v1` layout (`36` actions, `36` raw outputs).
    #[must_use]
    pub const fn v1() -> Self {
        Self {
            so2_motor: None,
            so2_budding: None,
            emt_gate: None,
            wake_pump: None,
            action_width: ACTION_WIDTH,
            recurrent_state_width: 0,
        }
    }

    /// `field-ecology-v1` layout with FL-054 recurrent state width `state_width`
    /// (`36` actions, `36 + 2S` raw outputs).
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] if `state_width` exceeds
    /// [`MAXIMUM_RECURRENT_STATE_WIDTH`].
    pub fn v1_recurrent(state_width: usize) -> Result<Self, CoreError> {
        Self::new(false, false, false, false, state_width)
    }

    /// Build a canonical [`ActionLayout`] from the active layout-affecting
    /// feature flags and recurrent state width `S`.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] if `recurrent_state_width` exceeds
    /// [`MAXIMUM_RECURRENT_STATE_WIDTH`], `action_width` exceeds
    /// [`MAX_ACTION_WIDTH`], or `raw_output_width` exceeds
    /// [`MAX_CONTROLLER_OUTPUT_WIDTH`].
    pub fn new(
        so2_motor: bool,
        so2_budding: bool,
        emt_gate: bool,
        wake_pump: bool,
        recurrent_state_width: usize,
    ) -> Result<Self, CoreError> {
        if recurrent_state_width > MAXIMUM_RECURRENT_STATE_WIDTH {
            return Err(CoreError::NumericalInvalid {
                quantity: "controller.recurrent_state_width",
                detail: format!(
                    "recurrent state width {recurrent_state_width} exceeds maximum \
                     {MAXIMUM_RECURRENT_STATE_WIDTH}"
                ),
            });
        }
        let mut cursor = ACTION_WIDTH;
        let so2_motor = if so2_motor {
            let start = cursor;
            cursor += SO2_MOTOR_OUTPUTS;
            Some(start)
        } else {
            None
        };
        let so2_budding = if so2_budding {
            let start = cursor;
            cursor += SO2_BUDDING_OUTPUTS;
            Some(start)
        } else {
            None
        };
        let emt_gate = if emt_gate {
            let start = cursor;
            cursor += EMT_GATE_OUTPUTS;
            Some(start)
        } else {
            None
        };
        let wake_pump = if wake_pump {
            let start = cursor;
            cursor += WAKE_PUMP_OUTPUTS;
            Some(start)
        } else {
            None
        };
        let action_width = cursor;
        if action_width > MAX_ACTION_WIDTH {
            return Err(CoreError::NumericalInvalid {
                quantity: "controller.action_width",
                detail: format!("action width {action_width} exceeds maximum {MAX_ACTION_WIDTH}"),
            });
        }
        let raw_output_width = action_width + 2 * recurrent_state_width;
        if raw_output_width > MAX_CONTROLLER_OUTPUT_WIDTH {
            return Err(CoreError::NumericalInvalid {
                quantity: "controller.output_width",
                detail: format!(
                    "raw output width {raw_output_width} exceeds maximum \
                     {MAX_CONTROLLER_OUTPUT_WIDTH}"
                ),
            });
        }
        Ok(Self {
            so2_motor,
            so2_budding,
            emt_gate,
            wake_pump,
            action_width,
            recurrent_state_width,
        })
    }

    /// Build an [`ActionLayout`] directly from `flife-core`'s canonical
    /// [`V2Abi`].
    ///
    /// # Errors
    /// As [`ActionLayout::new`] if `abi` carries an out-of-range state width
    /// or output width.
    pub fn from_v2_abi(abi: V2Abi) -> Result<Self, CoreError> {
        let state_width =
            usize::try_from(abi.recurrent_state_width).map_err(|_| CoreError::Overflow {
                quantity: "controller.recurrent_state_width",
            })?;
        let layout = Self::new(
            abi.so2_motor_actions,
            abi.so2_budding_actions,
            abi.emt_gate_action,
            abi.wake_pump_action,
            state_width,
        )?;
        if layout.action_width() != abi.action_width as usize
            || layout.raw_output_width() != abi.raw_output_width as usize
        {
            return Err(CoreError::LayoutMismatch {
                buffer: "action layout",
                detail: format!(
                    "V2Abi ({}/{}) disagrees with ActionLayout ({}/{})",
                    abi.action_width,
                    abi.raw_output_width,
                    layout.action_width(),
                    layout.raw_output_width()
                ),
            });
        }
        Ok(layout)
    }

    /// Resolve the action layout of a validated configuration (`v1` or `v2`).
    ///
    /// # Errors
    /// [`CoreError::UnknownAlgorithm`] for an unsupported controller family, or
    /// [`CoreError::NumericalInvalid`] for an out-of-range recurrent width.
    pub fn from_config(config: &ValidatedConfig) -> Result<Self, CoreError> {
        let controller = &config.config().controller;
        match controller.family.as_str() {
            INDEPENDENT_DENSE_MLP_V1 => {}
            INDEPENDENT_RECURRENT_MLP_V1 => {
                let width = controller.recurrent_state_width.ok_or_else(|| {
                    CoreError::NumericalInvalid {
                        quantity: "controller.recurrent_state_width",
                        detail: "independent-recurrent-mlp-v1 requires recurrent_state_width"
                            .to_owned(),
                    }
                })?;
                if width == 0 {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "controller.recurrent_state_width",
                        detail: format!(
                            "recurrent state width must lie in 1..={MAXIMUM_RECURRENT_STATE_WIDTH}, \
                             got 0"
                        ),
                    });
                }
            }
            other => {
                return Err(CoreError::UnknownAlgorithm {
                    role: "controller.family",
                    name: other.to_owned(),
                });
            }
        }
        Self::from_v2_abi(config.v2_abi())
    }

    /// Number of action logits stored in `HeldOutput.outputs` (`36..=48`).
    #[must_use]
    pub const fn action_width(&self) -> usize {
        self.action_width
    }

    /// Whether this layout includes any `field-ecology-v2` action slots beyond
    /// the 36 baseline `field-ecology-v1` outputs.
    #[must_use]
    pub const fn has_v2_slots(&self) -> bool {
        self.action_width > ACTION_WIDTH
    }

    /// Recurrent internal state width `S` (`0..=16`).
    #[must_use]
    pub const fn recurrent_state_width(&self) -> usize {
        self.recurrent_state_width
    }

    /// Total linear output width of the controller (`action_width + 2 * S`, `<= 80`).
    #[must_use]
    pub const fn raw_output_width(&self) -> usize {
        self.action_width + 2 * self.recurrent_state_width
    }

    /// Start index of the 4 `so2-motor` outputs `(m_e, m_c, m_perp, m_prop)`,
    /// if active.
    #[must_use]
    pub const fn so2_motor(&self) -> Option<usize> {
        self.so2_motor
    }

    /// Contiguous range of the 4 `so2-motor` outputs `(m_e, m_c, m_perp, m_prop)`,
    /// if active (`V2-05`).
    #[must_use]
    pub const fn motor_slots(&self) -> Option<Range<usize>> {
        match self.so2_motor {
            Some(start) => Some(start..(start + SO2_MOTOR_OUTPUTS)),
            None => None,
        }
    }

    /// Start index of the 2 `so2-budding` outputs `(o_rad, o_tan)`, if active.
    #[must_use]
    pub const fn so2_budding(&self) -> Option<usize> {
        self.so2_budding
    }

    /// Contiguous range of the 2 `so2-budding` outputs `(o_rad, o_tan)`,
    /// if active (`V2-06`).
    #[must_use]
    pub const fn budding_slots(&self) -> Option<Range<usize>> {
        match self.so2_budding {
            Some(start) => Some(start..(start + SO2_BUDDING_OUTPUTS)),
            None => None,
        }
    }

    /// Index of the `emt-gate` output `o_adh`, if active.
    #[must_use]
    pub const fn emt_gate(&self) -> Option<usize> {
        self.emt_gate
    }

    /// Index of the `emt-gate` output `o_adh`, if active (`V2-08`).
    #[must_use]
    pub const fn emt_slot(&self) -> Option<usize> {
        self.emt_gate
    }

    /// Index of the `wake-offset` neural pump output `o_pump`, if active.
    #[must_use]
    pub const fn wake_pump(&self) -> Option<usize> {
        self.wake_pump
    }

    /// Index of the `wake-offset` neural pump output `o_pump`, if active (`V2-04`).
    #[must_use]
    pub const fn pump_slot(&self) -> Option<usize> {
        self.wake_pump
    }

    /// Range of the `S` recurrent candidate pre-activations `cand[0..S]`.
    #[must_use]
    pub const fn recurrent_candidates(&self) -> Range<usize> {
        self.action_width..(self.action_width + self.recurrent_state_width)
    }

    /// Range of the `S` recurrent update-gate pre-activations `gate[0..S]`.
    #[must_use]
    pub const fn recurrent_gates(&self) -> Range<usize> {
        (self.action_width + self.recurrent_state_width)..self.raw_output_width()
    }

    /// Range of the full `2 * S` recurrent output tail `[cand..., gate...]`.
    #[must_use]
    pub const fn recurrent_tail(&self) -> Range<usize> {
        self.action_width..self.raw_output_width()
    }
}

/// Index of the reproduction output.
pub const REPRODUCTION: usize = 0;
/// Index of the child-share output.
pub const CHILD_SHARE: usize = 1;
/// Index of the emission-gate output.
pub const EMISSION_GATE: usize = 2;
/// Index of the first emission-direction output; channel `k` is at
/// `EMISSION_DIRECTION + k`.
pub const EMISSION_DIRECTION: usize = 3;
/// Index of the emission-spending output.
pub const EMISSION_SPEND: usize = EMISSION_DIRECTION + CHANNELS;

/// The zero-direction policy this module implements.
pub const NO_EMISSION_NO_CHARGE: &str = "no-emission-no-charge";

/// The decoding constants of `[reproduction]` and `[emission]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActionDecoding {
    maximum_attempt_rate: f64,
    minimum_child_fraction: f64,
    maximum_child_fraction: f64,
    gate_threshold: f64,
    maximum_spend_rate: f64,
    direction_zero_threshold: f64,
}

impl ActionDecoding {
    /// Constants: `λ_max ≥ 0` (per second), child fractions
    /// `0 < β_min ≤ β_max < 1`, gate threshold `θ ∈ [0, 1)`, `r_max ≥ 0` (per
    /// second) and a zero-direction threshold `≥ 0`.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a value outside its range.
    pub fn new(
        maximum_attempt_rate: f64,
        child_fractions: [f64; 2],
        gate_threshold: f64,
        maximum_spend_rate: f64,
        direction_zero_threshold: f64,
    ) -> Result<Self, CoreError> {
        let [minimum_child_fraction, maximum_child_fraction] = child_fractions;
        for (quantity, value, admissible) in [
            (
                "reproduction.maximum_attempt_rate_per_second",
                maximum_attempt_rate,
                maximum_attempt_rate >= 0.0,
            ),
            (
                "reproduction.minimum_child_fraction",
                minimum_child_fraction,
                minimum_child_fraction > 0.0 && minimum_child_fraction <= maximum_child_fraction,
            ),
            (
                "reproduction.maximum_child_fraction",
                maximum_child_fraction,
                maximum_child_fraction < 1.0,
            ),
            (
                "emission.gate_threshold",
                gate_threshold,
                (0.0..1.0).contains(&gate_threshold),
            ),
            (
                "emission.maximum_fractional_rate_per_second",
                maximum_spend_rate,
                maximum_spend_rate >= 0.0,
            ),
            (
                "emission.direction_zero_threshold",
                direction_zero_threshold,
                direction_zero_threshold >= 0.0,
            ),
        ] {
            if !value.is_finite() || !admissible {
                return Err(CoreError::NumericalInvalid {
                    quantity,
                    detail: format!("{value} is out of range"),
                });
            }
        }
        Ok(Self {
            maximum_attempt_rate,
            minimum_child_fraction,
            maximum_child_fraction,
            gate_threshold,
            maximum_spend_rate,
            direction_zero_threshold,
        })
    }

    /// The constants of a validated configuration.
    ///
    /// # Errors
    /// [`CoreError::UnknownAlgorithm`] for another zero-direction policy;
    /// otherwise as [`ActionDecoding::new`].
    pub fn from_config(config: &ValidatedConfig) -> Result<Self, CoreError> {
        let model = config.config();
        if model.emission.zero_direction_policy != NO_EMISSION_NO_CHARGE {
            return Err(CoreError::UnknownAlgorithm {
                role: "emission.zero_direction_policy",
                name: model.emission.zero_direction_policy.clone(),
            });
        }
        Self::new(
            model.reproduction.maximum_attempt_rate_per_second,
            [
                model.reproduction.minimum_child_fraction,
                model.reproduction.maximum_child_fraction,
            ],
            model.emission.gate_threshold,
            model.emission.maximum_fractional_rate_per_second,
            model.emission.direction_zero_threshold,
        )
    }

    /// Whether decoding the reproduction logits (`REPRODUCTION`, `CHILD_SHARE`)
    /// is guaranteed to succeed with `attempt_probability ∈ [0, 1]` and
    /// `child_fraction ∈ (0, 1)` for every finite controller output under `dt`,
    /// allowing callers whose organism is on cooldown or below minimum attempt
    /// energy to skip reproduction transcendentals bit-identically.
    #[must_use]
    pub fn can_omit_reproduction_for_dt(&self, dt: f64) -> bool {
        dt.is_finite()
            && dt > 0.0
            && (self.maximum_attempt_rate * dt).is_finite()
            && self.minimum_child_fraction > 0.0
            && self.maximum_child_fraction < 1.0
    }

    /// Whether every finite baseline-V1 `[f32; ACTION_WIDTH]` output is
    /// guaranteed to decode without rate-overflow errors under `dt`, allowing
    /// fused Pass-2/Stage-4–5 execution to preserve exact Pass-2-before-Stage-4
    /// error precedence solely by scanning raw output finiteness.
    #[must_use]
    pub fn can_decode_v1_finite_f32_for_dt(&self, dt: f64) -> bool {
        dt.is_finite()
            && dt > 0.0
            && (self.maximum_attempt_rate * dt).is_finite()
            && (self.maximum_spend_rate * dt).is_finite()
    }
}

/// An emission proposal, before any budget is consulted.
///
/// `#[repr(C)]` keeps `spend_fraction` ahead of `direction` (no padding: both
/// have 8-byte alignment) so `Option<Emission>` keeps its discriminant and
/// spending fraction in the same cache line as [`DecodedActions`]'s
/// reproduction scalars.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Emission {
    /// `f = 1 − e^(−r_max σ(o) Δt)`: the fraction of the energy available
    /// at the emission stage to spend.
    pub spend_fraction: f64,
    /// The unit direction, `||a||₂ ≤ 1` as computed.
    pub direction: [f64; CHANNELS],
}

impl From<Emission> for EmissionAction {
    /// The same emission as phase 6's port carries it (FL-032).
    fn from(emission: Emission) -> Self {
        Self {
            direction: emission.direction,
            spend_fraction: emission.spend_fraction,
        }
    }
}

/// Decoded `so2-motor` (`V2-05`) SO(2)-equivariant steering controls in `[-1, 1]`,
/// each decoded via host-independent [`flife_core::numerics::tanh`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MotorSteering {
    /// `m_e = tanh(o_0)`: energy-gradient chemotaxis modulation.
    pub energy_gradient: f64,
    /// `m_c = tanh(o_1)`: chemical-gradient chemotaxis modulation.
    pub chemical_gradient: f64,
    /// `m_perp = tanh(o_2)`: chiral contour-following modulation (`g^⊥`).
    pub chiral_contour: f64,
    /// `m_prop = tanh(o_3)`: guarded heading-propulsion modulation (`ĥ`).
    pub heading_propulsion: f64,
}

impl MotorSteering {
    /// Neutral zero steering (recovers baseline static chemotaxis bit-for-bit).
    pub const ZERO: Self = Self {
        energy_gradient: 0.0,
        chemical_gradient: 0.0,
        chiral_contour: 0.0,
        heading_propulsion: 0.0,
    };

    /// Decode the four linear `so2-motor` logits `[o_e, o_c, o_perp, o_prop]`
    /// via host-independent [`flife_core::numerics::tanh`].
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] if any logit is nonfinite.
    #[inline]
    pub fn decode(raw: [f64; SO2_MOTOR_OUTPUTS]) -> Result<Self, CoreError> {
        let values = match tanh_4(raw) {
            Some(values) => values,
            None => {
                let squash = |index: usize, value: f64| {
                    tanh(value).ok_or_else(|| CoreError::NumericalInvalid {
                        quantity: "so2-motor output",
                        detail: format!("motor output {index} is {value}"),
                    })
                };
                [
                    squash(0, raw[0])?,
                    squash(1, raw[1])?,
                    squash(2, raw[2])?,
                    squash(3, raw[3])?,
                ]
            }
        };
        Ok(Self {
            energy_gradient: values[0],
            chemical_gradient: values[1],
            chiral_contour: values[2],
            heading_propulsion: values[3],
        })
    }

    /// Whether all four steering controls are numerically zero (`±0.0`), enabling
    /// the bit-exact baseline single-loop motion fast-path.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.energy_gradient == 0.0
            && self.chemical_gradient == 0.0
            && self.chiral_contour == 0.0
            && self.heading_propulsion == 0.0
    }

    /// The four decoded controls in canonical slot order
    /// `[energy_gradient, chemical_gradient, chiral_contour, heading_propulsion]`.
    #[must_use]
    pub const fn to_array(&self) -> [f64; SO2_MOTOR_OUTPUTS] {
        [
            self.energy_gradient,
            self.chemical_gradient,
            self.chiral_contour,
            self.heading_propulsion,
        ]
    }
}

impl From<MotorSteering> for MotorSteeringInputs {
    /// Convert decoded `so2-motor` steering to phase 6's plain-data settle port (`V2-05`).
    fn from(motor: MotorSteering) -> Self {
        Self {
            energy_gradient: motor.energy_gradient,
            chemical_gradient: motor.chemical_gradient,
            chiral_contour: motor.chiral_contour,
            heading_propulsion: motor.heading_propulsion,
        }
    }
}

/// Decoded `so2-budding` (`V2-06`) local-frame budding offset
/// `u_local = clamp_radius([tanh(o_rad), tanh(o_tan)], 1.0)` in the
/// `(∇̂q, ∇̂q^⊥)` basis, guaranteed to satisfy exact left-fold
/// `radial² + tangential² <= 1.0`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BuddingSteering {
    /// Radial component along `e_1` (`∇̂q` or fallback unit axis), in `[-1, 1]`.
    pub radial: f64,
    /// Tangential component along `e_2 = [-e_1[1], e_1[0]]`, in `[-1, 1]`.
    pub tangential: f64,
}

impl BuddingSteering {
    /// Neutral zero budding offset (places daughter inside `r_local` only).
    pub const ZERO: Self = Self {
        radial: 0.0,
        tangential: 0.0,
    };

    /// Decode the two linear `so2-budding` logits `[o_rad, o_tan]` via
    /// host-independent [`flife_core::numerics::tanh`], then radially clamp to
    /// the unit disk via [`shrink_to_left_fold_norm_limit`].
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] if either logit is nonfinite.
    pub fn decode(raw: [f64; SO2_BUDDING_OUTPUTS]) -> Result<Self, CoreError> {
        let radial = tanh(raw[0]).ok_or_else(|| CoreError::NumericalInvalid {
            quantity: "so2-budding output",
            detail: format!("budding output 0 is {}", raw[0]),
        })?;
        let tangential = tanh(raw[1]).ok_or_else(|| CoreError::NumericalInvalid {
            quantity: "so2-budding output",
            detail: format!("budding output 1 is {}", raw[1]),
        })?;
        let mut local = [radial, tangential];
        shrink_to_left_fold_norm_limit(&mut local, 1.0)?;
        Ok(Self {
            radial: local[0],
            tangential: local[1],
        })
    }

    /// Whether both local components are numerically zero (`±0.0`).
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.radial == 0.0 && self.tangential == 0.0
    }

    /// The decoded local-frame offset `[radial, tangential]`.
    #[must_use]
    pub const fn to_array(&self) -> [f64; SO2_BUDDING_OUTPUTS] {
        [self.radial, self.tangential]
    }
}

/// One tick's decoded actions.
///
/// `#[repr(C)]` keeps the Phase-7 Stage 4/5 hot scalars (`attempt_probability`,
/// `child_fraction`, and `emission`'s discriminant + `spend_fraction`) inside
/// one 64-byte half-cache-line with zero added padding (every field is 8-byte
/// aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DecodedActions {
    /// `p = 1 − e^(−λΔt)`, the probability of one attempt this tick.
    pub attempt_probability: f64,
    /// `β`, the child's share of the energy after the birth cost.
    pub child_fraction: f64,
    /// `λ = λ_max σ(o_split)`, attempts per second.
    pub attempt_rate: f64,
    /// `σ(o_gate)`.
    pub emission_gate: f64,
    /// The emission proposal: present when the gate is open and the
    /// direction is valid.
    pub emission: Option<Emission>,
    /// Decoded `so2-motor` (`V2-05`) steering controls, when active in `layout`.
    pub motor: Option<MotorSteering>,
    /// Decoded `so2-budding` (`V2-06`) local-frame budding offset, when active in `layout`.
    pub budding: Option<BuddingSteering>,
    /// Decoded `emt-gate` (`V2-08`) sigmoid `σ(o_adh) ∈ [0, 1]`, when active in `layout`.
    /// (`V2-08` multiplies by `2.0` to form the adhesion multiplier `2 σ(o_adh)`.)
    pub emt_gate: Option<f64>,
    /// Decoded `wake-offset` (`V2-04`) neural pump control `tanh(o_pump) ∈ [-1, 1]`,
    /// when `mode = "polarized-pump-v1"` and `pump_direction_mode = "neural-output-v1"`.
    pub wake_pump: Option<f64>,
}

/// Decode `raw`, the 36 baseline linear outputs of one controller evaluation,
/// for a tick of `step`.
///
/// # Errors
/// [`CoreError::NumericalInvalid`] for a nonfinite output, or a direction
/// whose norm overflows.
pub fn decode(
    raw: &[f64; ACTION_WIDTH],
    step: TimeStep,
    decoding: &ActionDecoding,
) -> Result<DecodedActions, CoreError> {
    decode_slice(raw, step, decoding)
}

/// Decode the baseline `0..36` actions from a variable-width slice `raw`
/// (`raw.len() >= ACTION_WIDTH`) while checking finiteness across every entry
/// in `raw`. Optional v2 fields are `None`.
///
/// # Errors
/// [`CoreError::LayoutMismatch`] if `raw.len() < ACTION_WIDTH`;
/// [`CoreError::NumericalInvalid`] for any nonfinite output, or an emission
/// direction whose norm overflows.
pub fn decode_slice(
    raw: &[f64],
    step: TimeStep,
    decoding: &ActionDecoding,
) -> Result<DecodedActions, CoreError> {
    decode_with_layout(raw, step, decoding, &ActionLayout::v1())
}

#[cold]
#[inline(never)]
fn err_short_outputs(required: usize, got: usize) -> CoreError {
    CoreError::LayoutMismatch {
        buffer: "controller outputs",
        detail: format!("expected at least {required} outputs, got {got}"),
    }
}

#[cold]
#[inline(never)]
fn err_nonfinite_output(index: usize, value: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "controller output",
        detail: format!("output {index} is {value}"),
    }
}

#[cold]
#[inline(never)]
fn err_sigmoid_undefined(index: usize) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "controller output",
        detail: format!("σ(output {index}) is undefined"),
    }
}

#[cold]
#[inline(never)]
fn err_rate_out_of_range(rate: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "decoded rate",
        detail: format!("{rate} per second is out of range"),
    }
}

#[cold]
#[inline(never)]
fn err_direction_overflow() -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "emission direction",
        detail: "the raw direction's norm overflows".into(),
    }
}

#[cold]
#[inline(never)]
fn err_wake_pump_undefined(slot: usize) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "wake-offset pump output",
        detail: format!("tanh(output {slot}) is undefined"),
    }
}

/// Decode the baseline `0..36` actions plus any active `field-ecology-v2`
/// action slots declared by `layout` from `raw`
/// (`raw.len() >= layout.action_width()`), checking finiteness across every
/// entry in `raw`.
///
/// # Errors
/// [`CoreError::LayoutMismatch`] if `raw.len() < layout.action_width()`;
/// [`CoreError::NumericalInvalid`] for any nonfinite output, or an emission
/// direction whose norm overflows.
#[inline]
pub fn decode_with_layout(
    raw: &[f64],
    step: TimeStep,
    decoding: &ActionDecoding,
    layout: &ActionLayout,
) -> Result<DecodedActions, CoreError> {
    let required = layout.action_width();
    if raw.len() < required {
        return Err(err_short_outputs(required, raw.len()));
    }
    if let Some((index, &value)) = raw.iter().enumerate().find(|(_, value)| !value.is_finite()) {
        return Err(err_nonfinite_output(index, value));
    }
    let output = |index: usize| raw.get(index).copied().unwrap_or(0.0);
    let squash = |index: usize| sigmoid(output(index)).ok_or_else(|| err_sigmoid_undefined(index));
    let interval = |rate: f64| {
        expm1_neg(rate * step.seconds_per_tick()).ok_or_else(|| err_rate_out_of_range(rate))
    };

    // Vectorize the four baseline logistic gates through one bit-exact
    // 4-lane `sigmoid_4` (all entries in `raw` are already verified finite).
    let (sig_repro, sig_child, emission_gate, sig_spend) = match sigmoid_4([
        output(REPRODUCTION),
        output(CHILD_SHARE),
        output(EMISSION_GATE),
        output(EMISSION_SPEND),
    ]) {
        Some([r, c, g, s]) => (r, c, g, Some(s)),
        None => (
            squash(REPRODUCTION)?,
            squash(CHILD_SHARE)?,
            squash(EMISSION_GATE)?,
            None,
        ),
    };

    let attempt_rate = decoding.maximum_attempt_rate * sig_repro;
    let attempt_probability = interval(attempt_rate)?;
    let span = decoding.maximum_child_fraction - decoding.minimum_child_fraction;
    let child_fraction = (decoding.minimum_child_fraction + span * sig_child).clamp(
        decoding.minimum_child_fraction,
        decoding.maximum_child_fraction,
    );

    let mut direction = [0.0; CHANNELS];
    for (slot, index) in direction.iter_mut().zip(EMISSION_DIRECTION..) {
        *slot = output(index);
    }
    let mut squared = 0.0;
    for component in direction {
        squared += component * component;
    }
    let norm = squared.sqrt();
    if !norm.is_finite() {
        return Err(err_direction_overflow());
    }
    let emission = if emission_gate > decoding.gate_threshold
        && norm > decoding.direction_zero_threshold
        && norm > 0.0
    {
        let spend_sig = match sig_spend {
            Some(s) => s,
            None => squash(EMISSION_SPEND)?,
        };
        Some(Emission {
            direction: unit_direction(&direction)?,
            spend_fraction: interval(decoding.maximum_spend_rate * spend_sig)?,
        })
    } else {
        None
    };

    let motor = match layout.motor_slots() {
        Some(slots) => {
            let start = slots.start;
            Some(MotorSteering::decode([
                output(start),
                output(start + 1),
                output(start + 2),
                output(start + 3),
            ])?)
        }
        None => None,
    };
    let budding = match layout.budding_slots() {
        Some(slots) => {
            let start = slots.start;
            Some(BuddingSteering::decode([output(start), output(start + 1)])?)
        }
        None => None,
    };
    let emt_gate = match layout.emt_slot() {
        Some(slot) => Some(squash(slot)?),
        None => None,
    };
    let wake_pump = match layout.pump_slot() {
        Some(slot) => Some(tanh(output(slot)).ok_or_else(|| err_wake_pump_undefined(slot))?),
        None => None,
    };

    Ok(DecodedActions {
        attempt_rate,
        attempt_probability,
        child_fraction,
        emission_gate,
        emission,
        motor,
        budding,
        emt_gate,
        wake_pump,
    })
}

#[cold]
#[inline(never)]
fn verify_raw_outputs_finite(raw: &[f32]) -> Result<(), CoreError> {
    if let Some((index, &value)) = raw.iter().enumerate().find(|(_, value)| !value.is_finite()) {
        return Err(err_nonfinite_output(index, f64::from(value)));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn shrink_emission_direction(unit: &mut [f64; CHANNELS]) -> Result<(), CoreError> {
    let shrink = 1.0 - f64::EPSILON / 2.0;
    for _ in 0..63 {
        for u in unit.iter_mut() {
            *u *= shrink;
        }
        let mut sum_sq = 0.0_f64;
        for &u in unit.iter() {
            sum_sq += u * u;
        }
        if sum_sq <= 1.0 {
            return Ok(());
        }
    }
    Err(CoreError::NumericalInvalid {
        quantity: "source chemical direction",
        detail: "could not bring ||a|| within 1".into(),
    })
}

type V2DecodedActions = (
    Option<MotorSteering>,
    Option<BuddingSteering>,
    Option<f64>,
    Option<f64>,
);

#[cold]
#[inline(never)]
fn decode_v2_actions_f32(
    raw: &[f32],
    layout: &ActionLayout,
) -> Result<V2DecodedActions, CoreError> {
    let output = |index: usize| raw.get(index).copied().map_or(0.0, f64::from);
    let squash = |index: usize| sigmoid(output(index)).ok_or_else(|| err_sigmoid_undefined(index));
    let motor = match layout.motor_slots() {
        Some(slots) => {
            let start = slots.start;
            Some(MotorSteering::decode([
                output(start),
                output(start + 1),
                output(start + 2),
                output(start + 3),
            ])?)
        }
        None => None,
    };
    let budding = match layout.budding_slots() {
        Some(slots) => {
            let start = slots.start;
            Some(BuddingSteering::decode([output(start), output(start + 1)])?)
        }
        None => None,
    };
    let emt_gate = match layout.emt_slot() {
        Some(slot) => Some(squash(slot)?),
        None => None,
    };
    let wake_pump = match layout.pump_slot() {
        Some(slot) => Some(tanh(output(slot)).ok_or_else(|| err_wake_pump_undefined(slot))?),
        None => None,
    };
    Ok((motor, budding, emt_gate, wake_pump))
}

#[cold]
#[inline(never)]
fn sigmoid_4_fallback_f32(
    base: &[f32; ACTION_WIDTH],
) -> Result<(f64, f64, f64, Option<f64>), CoreError> {
    let squash =
        |index: usize| sigmoid(f64::from(base[index])).ok_or_else(|| err_sigmoid_undefined(index));
    Ok((
        squash(REPRODUCTION)?,
        squash(CHILD_SHARE)?,
        squash(EMISSION_GATE)?,
        None,
    ))
}

#[cold]
#[inline(never)]
fn expm1_neg_2_error(attempt_rate: f64, spend_rate: f64, dt: f64) -> Result<(f64, f64), CoreError> {
    let attempt_probability =
        expm1_neg(attempt_rate * dt).ok_or_else(|| err_rate_out_of_range(attempt_rate))?;
    let spend_fraction =
        expm1_neg(spend_rate * dt).ok_or_else(|| err_rate_out_of_range(spend_rate))?;
    Ok((attempt_probability, spend_fraction))
}

#[inline(always)]
fn decode_with_layout_f32_core<const CHECK_FINITE: bool>(
    raw: &[f32],
    step: TimeStep,
    decoding: &ActionDecoding,
    layout: &ActionLayout,
    out: &mut DecodedActions,
) -> Result<(), CoreError> {
    let required = layout.action_width();
    if raw.len() < required {
        return Err(err_short_outputs(required, raw.len()));
    }
    if CHECK_FINITE {
        // 4-wide NEON sum-finiteness pre-check: any `NaN` or `±Inf` poisons the
        // lane sum monotonically, so a finite reduced sum guarantees every
        // element of `raw` is finite. A nonfinite sum (including rare huge
        // finite values that overflow `f32`) delegates to the exact-index cold
        // scan.
        let mut acc = [0.0_f32; 4];
        let (chunks, rem) = raw.as_chunks::<4>();
        for chunk in chunks {
            for (a, &v) in acc.iter_mut().zip(chunk) {
                *a += v;
            }
        }
        let mut tail = 0.0_f32;
        for &v in rem {
            tail += v;
        }
        if !(((acc[0] + acc[1]) + (acc[2] + acc[3])) + tail).is_finite() {
            verify_raw_outputs_finite(raw)?;
        }
    }
    let Some(base) = raw.first_chunk::<ACTION_WIDTH>() else {
        return Err(err_short_outputs(required, raw.len()));
    };

    let dt = step.seconds_per_tick();
    let (sig_repro, sig_child, emission_gate, sig_spend) = match sigmoid_4([
        f64::from(base[REPRODUCTION]),
        f64::from(base[CHILD_SHARE]),
        f64::from(base[EMISSION_GATE]),
        f64::from(base[EMISSION_SPEND]),
    ]) {
        Some([r, c, g, s]) => (r, c, g, Some(s)),
        None => sigmoid_4_fallback_f32(base)?,
    };

    let attempt_rate = decoding.maximum_attempt_rate * sig_repro;
    let span = decoding.maximum_child_fraction - decoding.minimum_child_fraction;
    let child_fraction = (decoding.minimum_child_fraction + span * sig_child).clamp(
        decoding.minimum_child_fraction,
        decoding.maximum_child_fraction,
    );

    // Only compute the 32-channel norm and unit direction when the emission
    // gate is open; finite `f32` inputs cannot overflow `f64` norm.
    if emission_gate > decoding.gate_threshold {
        let dir_raw = &base[EMISSION_DIRECTION..EMISSION_DIRECTION + CHANNELS];
        let mut squared = 0.0_f64;
        for &[r0, r1] in dir_raw.as_chunks::<2>().0 {
            let c0 = f64::from(r0);
            let c1 = f64::from(r1);
            squared = (squared + c0 * c0) + c1 * c1;
        }
        let norm = squared.sqrt();
        if !norm.is_finite() {
            return Err(err_direction_overflow());
        }
        if norm > decoding.direction_zero_threshold && norm > 0.0 {
            let spend_sig = match sig_spend {
                Some(s) => s,
                None => sigmoid(f64::from(base[EMISSION_SPEND]))
                    .ok_or_else(|| err_sigmoid_undefined(EMISSION_SPEND))?,
            };
            let spend_rate = decoding.maximum_spend_rate * spend_sig;
            let (attempt_probability, spend_fraction) =
                match expm1_neg_2([attempt_rate * dt, spend_rate * dt]) {
                    Some([attempt_p, spend_f]) => (attempt_p, spend_f),
                    None => expm1_neg_2_error(attempt_rate, spend_rate, dt)?,
                };
            let mut unit = [0.0_f64; CHANNELS];
            let mut sum_sq = 0.0_f64;
            for (dst, &[r0, r1]) in unit
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(dir_raw.as_chunks::<2>().0)
            {
                let u0 = f64::from(r0) / norm;
                let u1 = f64::from(r1) / norm;
                *dst = [u0, u1];
                sum_sq = (sum_sq + u0 * u0) + u1 * u1;
            }
            if !(0.0..=1.0).contains(&sum_sq) {
                shrink_emission_direction(&mut unit)?;
            }
            let (motor, budding, emt_gate, wake_pump) = if layout.has_v2_slots() {
                decode_v2_actions_f32(raw, layout)?
            } else {
                (None, None, None, None)
            };
            out.attempt_rate = attempt_rate;
            out.attempt_probability = attempt_probability;
            out.child_fraction = child_fraction;
            out.emission_gate = emission_gate;
            match out.emission.as_mut() {
                Some(existing) => {
                    existing.direction = unit;
                    existing.spend_fraction = spend_fraction;
                }
                None => {
                    out.emission = Some(Emission {
                        direction: unit,
                        spend_fraction,
                    });
                }
            }
            out.motor = motor;
            out.budding = budding;
            out.emt_gate = emt_gate;
            out.wake_pump = wake_pump;
            return Ok(());
        }
    }

    let Some(attempt_probability) = expm1_neg(attempt_rate * dt) else {
        return Err(err_rate_out_of_range(attempt_rate));
    };
    let (motor, budding, emt_gate, wake_pump) = if layout.has_v2_slots() {
        decode_v2_actions_f32(raw, layout)?
    } else {
        (None, None, None, None)
    };
    out.attempt_rate = attempt_rate;
    out.attempt_probability = attempt_probability;
    out.child_fraction = child_fraction;
    out.emission_gate = emission_gate;
    out.emission = None;
    out.motor = motor;
    out.budding = budding;
    out.emt_gate = emt_gate;
    out.wake_pump = wake_pump;
    Ok(())
}

/// In-place F32-input counterpart to [`decode_with_layout`], writing directly
/// into `out` to eliminate per-organism `f64` widening buffers (`384 B`),
/// closed-gate emission-direction norm work, and `DecodedActions` return-value
/// copies (`336 B`).
///
/// Bit-identical (0 ULP) to widening `raw` to `f64` and calling
/// [`decode_with_layout`]: because every finite `f32` satisfies
/// `32 * f32::MAX² << f64::MAX`, the 32-channel emission norm can never
/// overflow `f64::MAX`, so closed-gate organisms (`emission_gate <= threshold`)
/// skip direction normalization identically.
///
/// # Errors
/// As [`decode_with_layout`]. On error, `out` is left unchanged.
#[inline]
pub fn decode_with_layout_f32_into(
    raw: &[f32],
    step: TimeStep,
    decoding: &ActionDecoding,
    layout: &ActionLayout,
    out: &mut DecodedActions,
) -> Result<(), CoreError> {
    decode_with_layout_f32_core::<true>(raw, step, decoding, layout, out)
}

/// Trusted-finite counterpart to [`decode_with_layout_f32_into`] for callers
/// whose `raw` slice is already guaranteed to contain only finite `f32` values
/// (for example `HeldOutput::outputs`, whose constructors reject nonfinite
/// entries before storage).
///
/// Bit-identical (0 ULP) to [`decode_with_layout_f32_into`] on all finite
/// inputs while skipping the redundant 36-element finiteness pre-scan on every
/// tick's action decode.
///
/// # Errors
/// [`CoreError::LayoutMismatch`] if `raw.len() < layout.action_width()`;
/// [`CoreError::NumericalInvalid`] for any invalid decoded rate, direction
/// norm overflow, or nonfinite active slot. On error, `out` is left unchanged.
#[inline]
pub fn decode_with_layout_f32_finite_into(
    raw: &[f32],
    step: TimeStep,
    decoding: &ActionDecoding,
    layout: &ActionLayout,
    out: &mut DecodedActions,
) -> Result<(), CoreError> {
    decode_with_layout_f32_core::<false>(raw, step, decoding, layout, out)
}

/// Decode only the baseline-V1 emission proposal from a 36-element `f32`
/// controller output already verified finite, writing directly into `out` and
/// returning `Ok(true)` iff emission is active.
///
/// Bit-identical (0 ULP) to `decode_with_layout(...).emission` on all finite
/// `f32` inputs while skipping `sigmoid(REPRODUCTION)`, `sigmoid(CHILD_SHARE)`,
/// `expm1_neg(attempt_rate * dt)`, and (for `gate_threshold == 0.5` outside
/// `(0, 1e-9)`) `sigmoid(EMISSION_GATE)`.
///
/// # Errors
/// [`CoreError::NumericalInvalid`] for an invalid emission spending rate or
/// direction norm failure. On `Ok(false)` or `Err`, `out` is untouched.
#[inline]
pub fn decode_v1_emission_only_f32_finite_into(
    raw: &[f32; ACTION_WIDTH],
    dt: f64,
    decoding: &ActionDecoding,
    out: &mut Emission,
) -> Result<bool, CoreError> {
    let raw_gate = raw[EMISSION_GATE];
    let gate_open = if decoding.gate_threshold == 0.5 {
        if raw_gate <= 0.0 {
            false
        } else if raw_gate >= 1.0e-9_f32 {
            true
        } else {
            sigmoid(f64::from(raw_gate)).ok_or_else(|| err_sigmoid_undefined(EMISSION_GATE))?
                > decoding.gate_threshold
        }
    } else {
        sigmoid(f64::from(raw_gate)).ok_or_else(|| err_sigmoid_undefined(EMISSION_GATE))?
            > decoding.gate_threshold
    };
    if !gate_open {
        return Ok(false);
    }

    let dir_raw = &raw[EMISSION_DIRECTION..EMISSION_DIRECTION + CHANNELS];
    let mut squared = 0.0_f64;
    for &[r0, r1] in dir_raw.as_chunks::<2>().0 {
        let c0 = f64::from(r0);
        let c1 = f64::from(r1);
        squared = (squared + c0 * c0) + c1 * c1;
    }
    let norm = squared.sqrt();
    if !norm.is_finite() {
        return Err(err_direction_overflow());
    }
    if !(norm > decoding.direction_zero_threshold && norm > 0.0) {
        return Ok(false);
    }

    let spend_sig = sigmoid(f64::from(raw[EMISSION_SPEND]))
        .ok_or_else(|| err_sigmoid_undefined(EMISSION_SPEND))?;
    let spend_rate = decoding.maximum_spend_rate * spend_sig;
    let spend_fraction =
        expm1_neg(spend_rate * dt).ok_or_else(|| err_rate_out_of_range(spend_rate))?;
    let mut unit = [0.0_f64; CHANNELS];
    let mut sum_sq = 0.0_f64;
    for (dst, &[r0, r1]) in unit
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(dir_raw.as_chunks::<2>().0)
    {
        let u0 = f64::from(r0) / norm;
        let u1 = f64::from(r1) / norm;
        *dst = [u0, u1];
        sum_sq = (sum_sq + u0 * u0) + u1 * u1;
    }
    if !(0.0..=1.0).contains(&sum_sq) {
        shrink_emission_direction(&mut unit)?;
    }
    out.direction = unit;
    out.spend_fraction = spend_fraction;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_with_layout_f32_into_matches_decode_with_layout_bit_for_bit() {
        let decoding = ActionDecoding::new(1.5, [0.2, 0.7], 0.5, 0.8, 1.0e-6).expect("decoding");
        let step = TimeStep::new(1, 128).expect("step");
        let layout = ActionLayout::v1();

        let mut open = [0.0_f32; ACTION_WIDTH];
        open[REPRODUCTION] = 0.75;
        open[CHILD_SHARE] = -0.3;
        open[EMISSION_GATE] = 1.2; // sigmoid(1.2) > 0.5 -> open
        open[EMISSION_SPEND] = 0.4;
        for c in 0..CHANNELS {
            open[EMISSION_DIRECTION + c] = (((c as f32) * 0.61 - 3.3).sin()) * 1.7;
        }
        let open_f64: Vec<f64> = open.iter().copied().map(f64::from).collect();
        let ref_open = decode_with_layout(&open_f64, step, &decoding, &layout).expect("ref open");
        let mut out = DecodedActions::default();
        decode_with_layout_f32_into(&open, step, &decoding, &layout, &mut out).expect("into open");
        assert_eq!(out, ref_open);

        // Now decode a closed-gate vector into the SAME `out` (which currently has Some(emission)).
        let mut closed = open;
        closed[EMISSION_GATE] = -1.5; // sigmoid(-1.5) < 0.5 -> closed
        let closed_f64: Vec<f64> = closed.iter().copied().map(f64::from).collect();
        let ref_closed =
            decode_with_layout(&closed_f64, step, &decoding, &layout).expect("ref closed");
        decode_with_layout_f32_into(&closed, step, &decoding, &layout, &mut out)
            .expect("into closed");
        assert_eq!(out, ref_closed);
        assert!(out.emission.is_none());

        // Huge finite f32 values that overflow the 4-wide f32 sum pre-check
        // still succeed via the cold exact scan and match `decode_with_layout`.
        let mut huge = open;
        for c in 0..CHANNELS {
            huge[EMISSION_DIRECTION + c] = 3.0e38_f32;
        }
        let huge_f64: Vec<f64> = huge.iter().copied().map(f64::from).collect();
        let ref_huge = decode_with_layout(&huge_f64, step, &decoding, &layout).expect("ref huge");
        let mut huge_out = DecodedActions::default();
        decode_with_layout_f32_into(&huge, step, &decoding, &layout, &mut huge_out)
            .expect("into huge");
        assert_eq!(huge_out, ref_huge);

        // Error case leaves `out` untouched and reports the exact nonfinite index.
        let snapshot = out;
        for (idx, bad_val) in [
            (0, f32::NEG_INFINITY),
            (5, f32::NAN),
            (ACTION_WIDTH - 1, f32::INFINITY),
        ] {
            let mut bad = open;
            bad[idx] = bad_val;
            let err = decode_with_layout_f32_into(&bad, step, &decoding, &layout, &mut out)
                .expect_err("nonfinite output refused");
            let ref_err = decode_with_layout(
                &bad.iter().copied().map(f64::from).collect::<Vec<_>>(),
                step,
                &decoding,
                &layout,
            )
            .expect_err("ref nonfinite refused");
            assert_eq!(err, ref_err);
            assert_eq!(out, snapshot);
        }
    }

    #[test]
    fn decode_v1_emission_only_f32_finite_into_matches_reference() {
        let step = TimeStep::new(1, 128).expect("step");
        let dt = step.seconds_per_tick();
        let layout = ActionLayout::v1();

        for threshold in [0.5_f64, 0.3_f64, 0.75_f64] {
            let decoding =
                ActionDecoding::new(1.5, [0.2, 0.7], threshold, 0.8, 1.0e-6).expect("decoding");
            assert!(decoding.can_omit_reproduction_for_dt(dt));
            for &gate in &[
                -100.0_f32,
                -1.0e-9_f32,
                -0.0_f32,
                0.0_f32,
                f32::from_bits(1),
                1.0e-16_f32,
                1.0e-12_f32,
                1.0e-9_f32,
                1.0e-8_f32,
                0.5_f32,
                50.0_f32,
            ] {
                for &mode in &[0_u8, 1, 2, 3] {
                    let mut raw = [0.0_f32; ACTION_WIDTH];
                    raw[REPRODUCTION] = 2.5;
                    raw[CHILD_SHARE] = -1.25;
                    raw[EMISSION_GATE] = gate;
                    raw[EMISSION_SPEND] = match mode {
                        0 => 0.4,
                        1 => -50.0,
                        2 => 80.0,
                        _ => 0.0,
                    };
                    match mode {
                        0 => {
                            for c in 0..CHANNELS {
                                raw[EMISSION_DIRECTION + c] =
                                    (((c as f32) * 0.61 - 3.3).sin()) * 1.7;
                            }
                        }
                        1 => {
                            // Zero direction: gate may be open, but norm <= threshold.
                        }
                        2 => {
                            // Huge finite values exercising f64 direction normalization.
                            for c in 0..CHANNELS {
                                raw[EMISSION_DIRECTION + c] = 3.0e38_f32;
                            }
                        }
                        _ => {
                            // Dense direction likely to trigger `shrink_emission_direction`.
                            for c in 0..CHANNELS {
                                raw[EMISSION_DIRECTION + c] = 1.0_f32 + (c as f32) * 1.0e-6;
                            }
                        }
                    }
                    let wide: Vec<f64> = raw.iter().copied().map(f64::from).collect();
                    let expected = decode_with_layout(&wide, step, &decoding, &layout)
                        .expect("ref decode")
                        .emission;
                    let sentinel = Emission {
                        direction: [42.0; CHANNELS],
                        spend_fraction: 0.99,
                    };
                    let mut got = sentinel;
                    let active =
                        decode_v1_emission_only_f32_finite_into(&raw, dt, &decoding, &mut got)
                            .expect("emission-only decode");
                    match expected {
                        Some(ref exp) => {
                            assert!(
                                active,
                                "threshold={threshold} gate={gate:?} mode={mode}: expected active"
                            );
                            assert_eq!(got.spend_fraction.to_bits(), exp.spend_fraction.to_bits());
                            for c in 0..CHANNELS {
                                assert_eq!(got.direction[c].to_bits(), exp.direction[c].to_bits());
                            }
                        }
                        None => {
                            assert!(
                                !active,
                                "threshold={threshold} gate={gate:?} mode={mode}: expected inactive"
                            );
                            assert_eq!(got, sentinel, "inactive decode must leave out untouched");
                        }
                    }
                }
            }
        }
    }
}
