//! Lean, 4-aligned SO(2)-equivariant Particle-NCA ABI (`32 -> H -> 16`)
//! for `field-ecology-v7`.
//!
//! Designed for `100k–400k+` live independent cells on Apple Metal 3.0 (`H = 16`
//! -> `800` F16 weights + `20` `K_i`/`g_i` = `820` heritable params/cell):
//! - Inputs (`32`, 4-aligned): self energy/age/dE/contacts, own 4D bioelectric
//!   state `s`, local energy & 4-channel two-scale morphogens, long-morphogen
//!   center-surround Laplacians, body-frame food & kin/non-kin gradients,
//!   nematic quadrupole `(Q_ax, Q_diag)`, mean neighbor state `s_nb`, and
//!   **forward-minus-back neighbor signal gradient `s_grad_fwd`**.
//! - Outputs (`16`, 4-aligned): thrust `(fwd, lat)`, torque, short & long
//!   SO(2)-equivariant radial/chiral morphogen taxis `(cr_s, cc_s, cr_l, cc_l)`,
//!   cadherin `adhesion`, `aniso_membrane`, `share_gate`, `bite_gate`,
//!   `repro_gate`, and 4D bioelectric `s_drive`.
//! - Asymmetric Particle-Life affinity `s_i^T K_i s_j` with heritable `4 x 4` `K_i`.

use flife_core::CoreError;
use flife_core::binary16::F16;
use flife_core::model::{
    V7_ACTION_WIDTH, V7_INTERACT_PARAMS, V7_SENSOR_WIDTH, V7_STATE_CHANNELS,
    v7_brain_parameter_count,
};

/// Body-frame directional sensor width (`32`).
pub const V7_INPUT_LEN: usize = V7_SENSOR_WIDTH as usize;
/// Linear controller output width (`16`).
pub const V7_RAW_OUT_LEN: usize = V7_ACTION_WIDTH as usize;
/// Bioelectric / genetic / scent channel width (`4`).
pub const V7_STATE_LEN: usize = V7_STATE_CHANNELS as usize;
/// Entries in the heritable asymmetric `4 x 4` interaction matrix `K` (`16`).
pub const V7_K_LEN: usize = V7_INTERACT_PARAMS as usize;

/// Exact shape of a `field-ecology-v7` `32 -> H -> 16` F16 controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct V7BrainShape {
    /// Hidden layer width `H` (multiple of 4 in `8..=48`; flagship default `16`).
    pub hidden: usize,
    /// Total F16 parameter count `(32 + 1) * H + (H + 1) * 16`.
    pub total_params: usize,
    /// Offset of `b1` (`32 * H`).
    pub off_b1: usize,
    /// Offset of `W2` (`33 * H`).
    pub off_w2: usize,
    /// Offset of `b2` (`33 * H + 16 * H`).
    pub off_b2: usize,
}

impl V7BrainShape {
    /// Construct shape from hidden width `h`.
    ///
    /// # Errors
    /// Returns [`CoreError`] on invalid `h`.
    pub fn new(h: u32) -> Result<Self, CoreError> {
        let total = usize::try_from(v7_brain_parameter_count(h)?).map_err(|_| {
            CoreError::Overflow {
                quantity: "v7 brain shape",
            }
        })?;
        let hidden = h as usize;
        let off_b1 = V7_INPUT_LEN * hidden;
        let off_w2 = off_b1 + hidden;
        let off_b2 = off_w2 + hidden * V7_RAW_OUT_LEN;
        Ok(Self {
            hidden,
            total_params: total,
            off_b1,
            off_w2,
            off_b2,
        })
    }
}

/// Decoded per-cell actions from the `16` linear neural outputs (`C.11`: single activation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V7DecodedAction {
    /// Active forward/reverse swimming thrust in `[-1, 1]`.
    pub thrust_fwd: f32,
    /// Active lateral steering thrust in `[-1, 1]`.
    pub thrust_lat: f32,
    /// Angular turning rate in `[-1, 1]`.
    pub torque: f32,
    /// Exact `SO(2)`-equivariant radial contour-following gain along short morphogens `M_0..M_1`.
    pub chem_rad_short: f32,
    /// Exact `SO(2)`-equivariant chiral/orbital glide gain perpendicular to `∇M_short`.
    pub chem_chi_short: f32,
    /// Exact `SO(2)`-equivariant radial stand-off gain along long morphogens `M_2..M_3`.
    pub chem_rad_long: f32,
    /// Exact `SO(2)`-equivariant macro vortex/orbital glide gain perpendicular to `∇M_long`.
    pub chem_chi_long: f32,
    /// Neural-controlled kin contact adhesion (`>0`) or dispersal (`<0`) in `[-1, 1]`.
    pub adhesion: f32,
    /// Anisotropic `cos(2φ)` membrane/filament tension (`>0` axial filament, `<0` radial membrane wall).
    pub aniso_membrane: f32,
    /// Gap-junction ATP sharing gate in `[0, 1]`.
    pub share_gate: f32,
    /// Forward-cone directional predation effort in `[0, 1]`.
    pub bite_gate: f32,
    /// Mitosis propensity gate in `[0, 1]`.
    pub repro_gate: f32,
    /// 4D Particle-NCA bioelectric & morphogen state drive in `[-1, 1]^4`.
    pub s_drive: [f32; V7_STATE_LEN],
}

/// Normalize a 4D vector onto `S^3` (fallback `+e_0` if degenerate).
#[inline]
#[must_use]
pub fn normalize4_v7(v: [f32; V7_STATE_LEN]) -> [f32; V7_STATE_LEN] {
    let n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    if n2 > 1e-12 && n2.is_finite() {
        let inv = n2.sqrt().recip();
        [v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

/// Dot product of two 4D vectors.
#[inline]
#[must_use]
pub fn dot4_v7(a: [f32; V7_STATE_LEN], b: [f32; V7_STATE_LEN]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// Evaluate asymmetric Particle-Life affinity `s_i^T K_i s_j`, clamped to `[-2.5, 2.5]`.
#[inline]
#[must_use]
pub fn interact_affinity_v7(
    s_i: [f32; V7_STATE_LEN],
    k_i: &[f32; V7_K_LEN],
    s_j: [f32; V7_STATE_LEN],
) -> f32 {
    let mut sum = 0.0_f32;
    for (r, &sr) in s_i.iter().enumerate() {
        let row = r * V7_STATE_LEN;
        let ks = k_i[row] * s_j[0]
            + k_i[row + 1] * s_j[1]
            + k_i[row + 2] * s_j[2]
            + k_i[row + 3] * s_j[3];
        sum += sr * ks;
    }
    sum.clamp(-2.5, 2.5)
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-16.0, 16.0)).exp())
}

/// Evaluate one independent `32 -> H -> 16` F16 controller in exact F32 bias-first order.
#[must_use]
pub fn eval_v7_controller_f16(
    inputs: &[f32; V7_INPUT_LEN],
    weights_f16: &[u16],
    shape: V7BrainShape,
) -> [f32; V7_RAW_OUT_LEN] {
    let mut hidden = [0.0_f32; 48];
    let h_len = shape.hidden.min(48);
    for (j, h_slot) in hidden.iter_mut().enumerate().take(h_len) {
        let mut acc = F16::from_bits(weights_f16[shape.off_b1 + j]).to_f32();
        let row = j * V7_INPUT_LEN;
        for (k, &inp) in inputs.iter().enumerate() {
            acc += F16::from_bits(weights_f16[row + k]).to_f32() * inp;
        }
        *h_slot = acc.clamp(-16.0, 16.0).tanh();
    }
    let mut raw = [0.0_f32; V7_RAW_OUT_LEN];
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

/// Decode the `16` linear outputs into bounded physical actions (`C.11`: single activation).
#[must_use]
pub fn decode_v7_action(raw: &[f32; V7_RAW_OUT_LEN]) -> V7DecodedAction {
    V7DecodedAction {
        thrust_fwd: raw[0].clamp(-12.0, 12.0).tanh(),
        thrust_lat: raw[1].clamp(-12.0, 12.0).tanh(),
        torque: raw[2].clamp(-12.0, 12.0).tanh(),
        chem_rad_short: raw[3].clamp(-12.0, 12.0).tanh(),
        chem_chi_short: raw[4].clamp(-12.0, 12.0).tanh(),
        chem_rad_long: raw[5].clamp(-12.0, 12.0).tanh(),
        chem_chi_long: raw[6].clamp(-12.0, 12.0).tanh(),
        adhesion: raw[7].clamp(-12.0, 12.0).tanh(),
        aniso_membrane: raw[8].clamp(-12.0, 12.0).tanh(),
        share_gate: sigmoid_f32(raw[9]),
        bite_gate: sigmoid_f32(raw[10]),
        repro_gate: sigmoid_f32(raw[11] + 0.5),
        s_drive: [
            raw[12].clamp(-12.0, 12.0).tanh(),
            raw[13].clamp(-12.0, 12.0).tanh(),
            raw[14].clamp(-12.0, 12.0).tanh(),
            raw[15].clamp(-12.0, 12.0).tanh(),
        ],
    }
}
