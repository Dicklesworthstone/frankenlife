//! Clean 4-aligned cellular recurrent brain ABI (`28 -> H -> 16` + `E_reg[4x4]`)
//! for `field-ecology-v4` multicellular biophysics.

use flife_core::binary16::F16;
use flife_core::model::{
    V4_ACTION_WIDTH, V4_EREG_PARAMS, V4_MOMENT_CHANNELS, V4_RECURRENT_WIDTH, V4_SENSOR_WIDTH,
    v4_brain_parameter_count,
};
use flife_core::CoreError;

/// Body-frame SO(2)-equivariant input width (`28`).
pub const V4_INPUT_LEN: usize = V4_SENSOR_WIDTH as usize;

/// Linear controller output width (`16`).
pub const V4_RAW_OUT_LEN: usize = V4_ACTION_WIDTH as usize;

/// Bioelectric/epigenetic recurrent state width (`4`).
pub const V4_REC_LEN: usize = V4_RECURRENT_WIDTH as usize;

/// Conserved 4D chemical / cadherin moment channels (`4`).
pub const V4_MOMENTS: usize = V4_MOMENT_CHANNELS as usize;

/// Epigenetic regulatory matrix `E_reg[4x4]` parameters (`16`).
pub const V4_EREG_LEN: usize = V4_EREG_PARAMS as usize;

/// Exact shape of a `field-ecology-v4` `28 -> H -> 16` + `E_reg[4x4]` F16 brain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct V4BrainShape {
    /// Hidden layer width `H` (4-aligned in `8..=32`, default `16`).
    pub hidden: usize,
    /// Total F16 parameter count `(28+1)*H + (H+1)*16 + 16`.
    pub total_params: usize,
    /// Parameter offset of `b1` (`28 * H`).
    pub off_b1: usize,
    /// Parameter offset of `W2` (`29 * H`).
    pub off_w2: usize,
    /// Parameter offset of `b2` (`29 * H + 16 * H`).
    pub off_b2: usize,
    /// Parameter offset of `E_reg[4x4]` (`total_params - 16`).
    pub off_ereg: usize,
}

impl V4BrainShape {
    /// Construct shape from hidden width `h`.
    ///
    /// # Errors
    /// Returns [`CoreError`] on invalid `h`.
    pub fn new(h: u32) -> Result<Self, CoreError> {
        let total = usize::try_from(v4_brain_parameter_count(h)?).map_err(|_| {
            CoreError::Overflow {
                quantity: "v4 brain params",
            }
        })?;
        let hidden = h as usize;
        let off_b1 = V4_INPUT_LEN * hidden;
        let off_w2 = off_b1 + hidden;
        let off_b2 = off_w2 + hidden * V4_RAW_OUT_LEN;
        let off_ereg = off_b2 + V4_RAW_OUT_LEN;
        Ok(Self {
            hidden,
            total_params: total,
            off_b1,
            off_w2,
            off_b2,
            off_ereg,
        })
    }
}

/// Evaluate `28 -> H -> 16` F16 cellular MLP identically across CPU, Metal, and CUDA.
#[must_use]
pub fn eval_v4_brain(
    inputs: &[f32; V4_INPUT_LEN],
    weights_f16: &[u16],
    shape: V4BrainShape,
) -> [f32; V4_RAW_OUT_LEN] {
    let mut hidden = [0.0_f32; 32];
    for (h, h_slot) in hidden.iter_mut().enumerate().take(shape.hidden) {
        let mut acc = F16::from_bits(weights_f16[shape.off_b1 + h]).to_f64() as f32;
        let row_off = h * V4_INPUT_LEN;
        for (i, &x) in inputs.iter().enumerate() {
            let w = F16::from_bits(weights_f16[row_off + i]).to_f64() as f32;
            acc += w * x;
        }
        *h_slot = acc.tanh();
    }

    let mut out = [0.0_f32; V4_RAW_OUT_LEN];
    for (o, o_slot) in out.iter_mut().enumerate().take(V4_RAW_OUT_LEN) {
        let mut acc = F16::from_bits(weights_f16[shape.off_b2 + o]).to_f64() as f32;
        let row_off = shape.off_w2 + o * shape.hidden;
        for (h, &hv) in hidden.iter().enumerate().take(shape.hidden) {
            let w = F16::from_bits(weights_f16[row_off + h]).to_f64() as f32;
            acc += w * hv;
        }
        *o_slot = acc;
    }
    out
}

/// Compute epigenetically expressed 4D unit chemistry `c_eff = normalize(c_base + alpha * E_reg * h)`.
#[must_use]
pub fn express_epigenetic_chem(
    base: &[f32; V4_MOMENTS],
    h: &[f32; V4_REC_LEN],
    ereg_f16: &[u16],
    alpha: f32,
) -> [f32; V4_MOMENTS] {
    let mut raw = [0.0_f32; V4_MOMENTS];
    for (row, slot) in raw.iter_mut().enumerate() {
        let mut delta = 0.0_f32;
        for (col, &hk) in h.iter().enumerate() {
            let idx = row * V4_REC_LEN + col;
            let w = ereg_f16
                .get(idx)
                .map_or(0.0_f32, |&b| F16::from_bits(b).to_f64() as f32);
            delta += w * hk;
        }
        *slot = base[row] + alpha * delta;
    }
    normalize4_f32(raw, *base)
}

/// Normalize a 4D vector on `S^3` with finite fallback.
#[must_use]
pub fn normalize4_f32(v: [f32; V4_MOMENTS], fallback: [f32; V4_MOMENTS]) -> [f32; V4_MOMENTS] {
    let n2 = f64::from(v[0]) * f64::from(v[0])
        + f64::from(v[1]) * f64::from(v[1])
        + f64::from(v[2]) * f64::from(v[2])
        + f64::from(v[3]) * f64::from(v[3]);
    if n2 > 1e-12 {
        let inv = (1.0 / n2.sqrt()) as f32;
        [v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv]
    } else {
        fallback
    }
}
