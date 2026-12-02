//! Clean 4-aligned continuum-protoplasm recurrent brain ABI (`40 -> H -> 28`)
//! for `field-ecology-v6`.
//!
//! No brittle linear `E_reg` matrix: the full nonlinear `40 -> H -> 28` neural
//! network directly updates the 8D bioelectric/epigenetic memory `h[0..8]`,
//! which shapes `c_eff = norm(c_base + alpha_epi * h)`, target cell radius,
//! differential adhesion, trophic specialization, fluid propulsion, and paid
//! 8-channel chemical secretion.

use flife_core::CoreError;
use flife_core::binary16::F16;
use flife_core::model::{
    V6_ACTION_WIDTH, V6_CHEM_CHANNELS, V6_RECURRENT_WIDTH, V6_SENSOR_WIDTH,
    v6_brain_parameter_count,
};

/// Body-frame SO(2)-invariant multi-scale sensor width (`40`).
pub const V6_INPUT_LEN: usize = V6_SENSOR_WIDTH as usize;

/// Linear controller output width (`28`).
pub const V6_RAW_OUT_LEN: usize = V6_ACTION_WIDTH as usize;

/// Bioelectric/epigenetic recurrent memory width (`8`).
pub const V6_REC_LEN: usize = V6_RECURRENT_WIDTH as usize;

/// Diffusible chemical morphogen/toxin channels (`8`).
pub const V6_CHEM_LEN: usize = V6_CHEM_CHANNELS as usize;

/// Exact shape of a `field-ecology-v6` `40 -> H -> 28` F16 controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct V6BrainShape {
    /// Hidden layer width `H` (4-aligned in `8..=64`; default `24` or `32`).
    pub hidden: usize,
    /// Total F16 parameter count `(40 + 1) * H + (H + 1) * 28`.
    pub total_params: usize,
    /// Offset of `b1` (`40 * H`).
    pub off_b1: usize,
    /// Offset of `W2` (`41 * H`).
    pub off_w2: usize,
    /// Offset of `b2` (`41 * H + 28 * H`).
    pub off_b2: usize,
}

impl V6BrainShape {
    /// Construct shape from hidden width `h`.
    ///
    /// # Errors
    /// Returns [`CoreError`] on invalid `h`.
    pub fn new(h: u32) -> Result<Self, CoreError> {
        let total = usize::try_from(v6_brain_parameter_count(h)?).map_err(|_| {
            CoreError::Overflow {
                quantity: "v6 brain shape",
            }
        })?;
        let hidden = h as usize;
        let off_b1 = V6_INPUT_LEN * hidden;
        let off_w2 = off_b1 + hidden;
        let off_b2 = off_w2 + hidden * V6_RAW_OUT_LEN;
        Ok(Self {
            hidden,
            total_params: total,
            off_b1,
            off_w2,
            off_b2,
        })
    }
}

/// Decoded per-cell actions from the `28` linear neural outputs (`C.11`: sigmoid applied once).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V6DecodedAction {
    /// Forward propulsion effort in `[-1, 1]`.
    pub thrust_fwd: f32,
    /// Lateral propulsion effort in `[-1, 1]`.
    pub thrust_lat: f32,
    /// Angular turning effort in `[-1, 1]`.
    pub torque: f32,
    /// Homotypic / kin adhesion gate in `[0, 1]`.
    pub adhesion_kin: f32,
    /// Heterotypic / partner adhesion gate in `[-1, 1]` (positive attracts, negative separates).
    pub adhesion_hetero: f32,
    /// Target dynamic radius fraction in `[0, 1]` mapped across `[min_radius_mult, max_radius_mult]`.
    pub target_radius_frac: f32,
    /// Contact engulfment / bite effort in `[0, 1]`.
    pub bite_effort: f32,
    /// Armored dermal shell investment in `[0, 1]`.
    pub armor_level: f32,
    /// Mitosis propensity gate in `[0, 1]`.
    pub repro_gate: f32,
    /// Child energy share fraction in `[0, 1]`.
    pub child_share_frac: f32,
    /// Oriented mitosis cleavage angle offset in `[-pi, pi]`.
    pub divide_angle: f32,
    /// Paid chemical secretion gate in `[0, 1]`.
    pub emit_rate: f32,
    /// 8-channel chemical secretion modulation in `[-1, 1]^8`.
    pub emit_chem_delta: [f32; V6_CHEM_LEN],
    /// 8-channel recurrent bioelectric/epigenetic drive in `[-1, 1]^8`.
    pub h_drive: [f32; V6_REC_LEN],
}

/// Normalize an 8D vector onto the unit sphere `S^7` (fallback `+e_0` if degenerate).
#[must_use]
pub fn normalize8_v6(v: [f32; V6_CHEM_LEN]) -> [f32; V6_CHEM_LEN] {
    let mut n2 = 0.0_f32;
    for &x in &v {
        n2 += x * x;
    }
    if n2 > 1e-12 && n2.is_finite() {
        let inv = n2.sqrt().recip();
        [
            v[0] * inv,
            v[1] * inv,
            v[2] * inv,
            v[3] * inv,
            v[4] * inv,
            v[5] * inv,
            v[6] * inv,
            v[7] * inv,
        ]
    } else {
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }
}

/// Dot product of two 8D vectors.
#[inline]
#[must_use]
pub fn dot8_v6(a: [f32; V6_CHEM_LEN], b: [f32; V6_CHEM_LEN]) -> f32 {
    a[0] * b[0]
        + a[1] * b[1]
        + a[2] * b[2]
        + a[3] * b[3]
        + a[4] * b[4]
        + a[5] * b[5]
        + a[6] * b[6]
        + a[7] * b[7]
}

/// Compute expressed chemistry `c_eff = normalize(c_base + alpha_epi * h)` on `S^7`.
#[must_use]
pub fn expressed_chem_v6(
    c_base: [f32; V6_CHEM_LEN],
    h: [f32; V6_REC_LEN],
    alpha_epi: f32,
) -> [f32; V6_CHEM_LEN] {
    let mut out = [0.0_f32; V6_CHEM_LEN];
    for c in 0..V6_CHEM_LEN {
        out[c] = c_base[c] + alpha_epi * h[c];
    }
    normalize8_v6(out)
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-16.0, 16.0)).exp())
}

/// Evaluate one independent `40 -> H -> 28` F16 controller in exact F32 bias-first order.
#[must_use]
pub fn eval_v6_controller_f16(
    inputs: &[f32; V6_INPUT_LEN],
    weights_f16: &[u16],
    shape: V6BrainShape,
) -> [f32; V6_RAW_OUT_LEN] {
    let mut hidden = [0.0_f32; 64];
    let h_len = shape.hidden.min(64);
    for (j, h_slot) in hidden.iter_mut().enumerate().take(h_len) {
        let mut acc = F16::from_bits(weights_f16[shape.off_b1 + j]).to_f32();
        let row = j * V6_INPUT_LEN;
        for (k, &inp) in inputs.iter().enumerate() {
            acc += F16::from_bits(weights_f16[row + k]).to_f32() * inp;
        }
        *h_slot = acc.clamp(-16.0, 16.0).tanh();
    }
    let mut raw = [0.0_f32; V6_RAW_OUT_LEN];
    for (o, out_slot) in raw.iter_mut().enumerate() {
        let mut acc = F16::from_bits(weights_f16[shape.off_b2 + o]).to_f32();
        let row = shape.off_w2 + o * h_len;
        for (j, &hj) in hidden.iter().enumerate().take(h_len) {
            acc += F16::from_bits(weights_f16[row + j]).to_f32() * hj;
        }
        *out_slot = acc;
    }
    raw
}

/// Decode the 28 linear outputs into bounded physical actions (`C.11`: single activation).
#[must_use]
pub fn decode_v6_action(
    raw: &[f32; V6_RAW_OUT_LEN],
    base_radius_gene: f32,
) -> V6DecodedAction {
    let mut emit_chem_delta = [0.0_f32; V6_CHEM_LEN];
    let mut h_drive = [0.0_f32; V6_REC_LEN];
    for c in 0..V6_CHEM_LEN {
        emit_chem_delta[c] = raw[12 + c].clamp(-12.0, 12.0).tanh();
        h_drive[c] = raw[20 + c].clamp(-12.0, 12.0).tanh();
    }
    V6DecodedAction {
        thrust_fwd: raw[0].clamp(-12.0, 12.0).tanh(),
        thrust_lat: raw[1].clamp(-12.0, 12.0).tanh(),
        torque: raw[2].clamp(-12.0, 12.0).tanh(),
        adhesion_kin: sigmoid_f32(raw[3] + 0.8),
        adhesion_hetero: raw[4].clamp(-12.0, 12.0).tanh(),
        target_radius_frac: sigmoid_f32(raw[5] + base_radius_gene),
        bite_effort: sigmoid_f32(raw[6] - 0.6),
        armor_level: sigmoid_f32(raw[7] - 0.4),
        repro_gate: sigmoid_f32(raw[8] + 0.5),
        child_share_frac: sigmoid_f32(raw[9]),
        divide_angle: raw[10].clamp(-12.0, 12.0).tanh() * core::f32::consts::PI,
        emit_rate: sigmoid_f32(raw[11] - 0.5),
        emit_chem_delta,
        h_drive,
    }
}
