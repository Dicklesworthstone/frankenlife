//! Compact 4-aligned skip-connected recurrent neural controller
//! (`independent-skip-recurrent-mlp-v1`) for `field-ecology-v3` (`V3-06`).
//!
//! Architecture:
//! - Input `x in R^64` (`56` body-frame multi-scale sensors + `8` recurrent states)
//! - Hidden layer `h_act = tanh(W0 * x + b0)` (`H in {16, 24, 32, ...}`, `H % 4 == 0`)
//! - Output layer `y = W1 * h_act + b1` (`52` linear outputs: `36` actions + `16` recurrent)
//! - Direct linear sensor-to-motor skip residual (when `skip_output > 0`):
//!   `y[0..skip_output] += W_skip * x` (`skip_output = 12`, directly driving
//!   forward/lateral thrust, heading turn, nutrient chemotaxis, and all 8
//!   per-channel morphogen chemotaxis gains in 1 hop!)
//!
//! Flat packed parameter layout (100% 4-aligned, matching Metal `half4` and CUDA
//! `half2`/`half4` kernels verbatim):
//! - `W0`: `[H][64]` row-major (`H * 64` params)
//! - `b0`: `[H]` (`H` params)
//! - `W1`: `[52][H]` row-major (`52 * H` params)
//! - `b1`: `[52]` (`52` params)
//! - `W_skip`: `[skip_output][64]` row-major (`skip_output * 64` params)
//!
//! Total parameters:
//! - `H = 16, skip = 12`: `2,692` params (`5,384 B` in F16 -> `3,000,000` orgs = `16.1 GB`)
//! - `H = 24, skip = 12`: `3,628` params (`7,256 B` in F16 -> `1,000,000` orgs = `7.2 GB`)
//! - `H = 32, skip = 12`: `4,564` params (`9,128 B` in F16)

use flife_core::binary16::F16;
use flife_core::model::{
    V3_RAW_OUTPUT_WIDTH, V3_SENSOR_WIDTH, V3_SKIP_OUTPUT_WIDTH, skip_recurrent_parameter_count,
};
use flife_core::numerics::tanh_f32;
use flife_core::CoreError;

use crate::v3_abi::{V3_INPUT_LEN, V3_RAW_OUTPUT_LEN};

/// Registered controller family identifier for `field-ecology-v3`.
pub const INDEPENDENT_SKIP_RECURRENT_MLP_V1: &str = "independent-skip-recurrent-mlp-v1";

/// Registered topology catalog identifier for `field-ecology-v3`.
pub const SKIP_RECURRENT_64_36_CATALOG_V1: &str = "skip-recurrent-64-36-catalog-v1";

/// Maximum admitted hidden width for stack-allocated hidden activations.
pub const MAX_V3_HIDDEN_WIDTH: usize = 128;

/// Direct skip output count (`12`: thrust, turn, nutrient & 8 morphogen chemotaxis gains).
pub const V3_SKIP_OUT_LEN: usize = V3_SKIP_OUTPUT_WIDTH as usize;

/// Exact packed parameter offsets of one [`SkipRecurrentShape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SkipRecurrentShape {
    /// Input width (`64`).
    pub input: usize,
    /// Hidden width (`H`, multiple of 4 in `4..=128`).
    pub hidden: usize,
    /// Raw linear output width (`52`).
    pub output: usize,
    /// Direct residual skip output width (`12` or `0`).
    pub skip_output: usize,
    /// Offset of `W0` (`0`).
    pub w0_offset: usize,
    /// Offset of `b0` (`hidden * input`).
    pub b0_offset: usize,
    /// Offset of `W1`.
    pub w1_offset: usize,
    /// Offset of `b1`.
    pub b1_offset: usize,
    /// Offset of `W_skip`.
    pub w_skip_offset: usize,
    /// Total parameter count (`u64`-checked).
    pub total_params: usize,
}

impl SkipRecurrentShape {
    /// Construct and validate a canonical `field-ecology-v3` controller shape.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] or [`CoreError::Overflow`] if widths are
    /// zero, unaligned, or exceed bounds.
    pub fn new(hidden: u32, skip_enabled: bool) -> Result<Self, CoreError> {
        if hidden == 0 || !hidden.is_multiple_of(4) || hidden as usize > MAX_V3_HIDDEN_WIDTH {
            return Err(CoreError::NumericalInvalid {
                quantity: "v3 controller hidden width",
                detail: format!(
                    "hidden width must be a multiple of 4 in 4..={MAX_V3_HIDDEN_WIDTH}, got {hidden}"
                ),
            });
        }
        let skip_out = if skip_enabled { V3_SKIP_OUTPUT_WIDTH } else { 0 };
        let total = skip_recurrent_parameter_count(
            V3_SENSOR_WIDTH,
            hidden,
            V3_RAW_OUTPUT_WIDTH,
            skip_out,
        )?;
        let total_params = usize::try_from(total).map_err(|_| CoreError::Overflow {
            quantity: "v3 controller parameters",
        })?;

        let input = V3_INPUT_LEN;
        let hidden_u = hidden as usize;
        let output = V3_RAW_OUTPUT_LEN;
        let skip_output = skip_out as usize;

        let w0_offset = 0;
        let b0_offset = hidden_u * input;
        let w1_offset = b0_offset + hidden_u;
        let b1_offset = w1_offset + output * hidden_u;
        let w_skip_offset = b1_offset + output;
        debug_assert_eq!(w_skip_offset + skip_output * input, total_params);

        Ok(Self {
            input,
            hidden: hidden_u,
            output,
            skip_output,
            w0_offset,
            b0_offset,
            w1_offset,
            b1_offset,
            w_skip_offset,
            total_params,
        })
    }

    /// Flat parameter index of `W0[h][i]`.
    #[must_use]
    #[inline]
    pub const fn w0_index(&self, h: usize, i: usize) -> usize {
        self.w0_offset + h * self.input + i
    }

    /// Flat parameter index of `b0[h]`.
    #[must_use]
    #[inline]
    pub const fn b0_index(&self, h: usize) -> usize {
        self.b0_offset + h
    }

    /// Flat parameter index of `W1[o][h]`.
    #[must_use]
    #[inline]
    pub const fn w1_index(&self, o: usize, h: usize) -> usize {
        self.w1_offset + o * self.hidden + h
    }

    /// Flat parameter index of `b1[o]`.
    #[must_use]
    #[inline]
    pub const fn b1_index(&self, o: usize) -> usize {
        self.b1_offset + o
    }

    /// Flat parameter index of `W_skip[o][i]` (valid when `o < self.skip_output`).
    #[must_use]
    #[inline]
    pub const fn w_skip_index(&self, o: usize, i: usize) -> usize {
        self.w_skip_offset + o * self.input + i
    }
}

/// Scalar F32 reference evaluator for `independent-skip-recurrent-mlp-v1`.
///
/// Exact declared arithmetic (identical to the scalar oracle contract):
/// - Bias first, ascending input index order, F32 rounding at each step (no implicit FMA);
/// - Hidden activation via `flife_core::numerics::tanh_f32`;
/// - Output layer strictly linear; skip terms `W_skip[o][i] * x[i]` accumulated onto `y[o]`
///   in ascending input order.
///
/// # Errors
/// [`CoreError::LayoutMismatch`] if `params.len() != shape.total_params`, or
/// [`CoreError::NumericalInvalid`] if any pre-activation or output is nonfinite.
pub fn evaluate_skip_recurrent_f32(
    shape: SkipRecurrentShape,
    params: &[f32],
    inputs: &[f32; V3_INPUT_LEN],
) -> Result<[f32; V3_RAW_OUTPUT_LEN], CoreError> {
    if params.len() != shape.total_params {
        return Err(CoreError::LayoutMismatch {
            buffer: "v3 controller params (f32)",
            detail: format!(
                "expected {} params for H={} skip={}, got {}",
                shape.total_params,
                shape.hidden,
                shape.skip_output,
                params.len()
            ),
        });
    }

    let mut hidden_act = [0.0_f32; MAX_V3_HIDDEN_WIDTH];
    // Layer 0: hidden = tanh(b0 + W0 * x)
    for (h, h_out) in hidden_act[..shape.hidden].iter_mut().enumerate() {
        let mut acc = params[shape.b0_offset + h];
        let row_start = shape.w0_offset + h * shape.input;
        let row = &params[row_start..row_start + shape.input];
        for i in 0..shape.input {
            acc += row[i] * inputs[i];
        }
        *h_out = tanh_f32(acc).ok_or_else(|| CoreError::NumericalInvalid {
            quantity: "v3 hidden pre-activation",
            detail: format!("hidden unit {h} overflowed ({acc:?})"),
        })?;
    }

    // Layer 1 + optional direct linear skip: y = b1 + W1 * hidden + W_skip * x
    let mut outputs = [0.0_f32; V3_RAW_OUTPUT_LEN];
    for (o, y_out) in outputs.iter_mut().enumerate() {
        let mut acc = params[shape.b1_offset + o];
        let row_start = shape.w1_offset + o * shape.hidden;
        let row = &params[row_start..row_start + shape.hidden];
        for h in 0..shape.hidden {
            acc += row[h] * hidden_act[h];
        }
        if o < shape.skip_output {
            let skip_start = shape.w_skip_offset + o * shape.input;
            let skip_row = &params[skip_start..skip_start + shape.input];
            for i in 0..shape.input {
                acc += skip_row[i] * inputs[i];
            }
        }
        if !acc.is_finite() {
            return Err(CoreError::NumericalInvalid {
                quantity: "v3 raw output",
                detail: format!("output {o} overflowed ({acc:?})"),
            });
        }
        *y_out = acc;
    }

    Ok(outputs)
}

/// F16-weight / F32-accumulation evaluator matching Metal `half4` and CUDA
/// `half2`/`half4` quantized weights verbatim (widens each IEEE binary16 weight
/// to F32 before F32 accumulation).
///
/// # Errors
/// As [`evaluate_skip_recurrent_f32`].
pub fn evaluate_skip_recurrent_f16(
    shape: SkipRecurrentShape,
    params_f16: &[F16],
    inputs: &[f32; V3_INPUT_LEN],
) -> Result<[f32; V3_RAW_OUTPUT_LEN], CoreError> {
    if params_f16.len() != shape.total_params {
        return Err(CoreError::LayoutMismatch {
            buffer: "v3 controller params (f16)",
            detail: format!(
                "expected {} f16 params for H={} skip={}, got {}",
                shape.total_params,
                shape.hidden,
                shape.skip_output,
                params_f16.len()
            ),
        });
    }

    let mut hidden_act = [0.0_f32; MAX_V3_HIDDEN_WIDTH];
    for (h, h_out) in hidden_act[..shape.hidden].iter_mut().enumerate() {
        let mut acc = params_f16[shape.b0_offset + h].to_f32();
        let row_start = shape.w0_offset + h * shape.input;
        let row = &params_f16[row_start..row_start + shape.input];
        for i in 0..shape.input {
            acc += row[i].to_f32() * inputs[i];
        }
        *h_out = tanh_f32(acc).ok_or_else(|| CoreError::NumericalInvalid {
            quantity: "v3 f16 hidden pre-activation",
            detail: format!("hidden unit {h} overflowed ({acc:?})"),
        })?;
    }

    let mut outputs = [0.0_f32; V3_RAW_OUTPUT_LEN];
    for (o, y_out) in outputs.iter_mut().enumerate() {
        let mut acc = params_f16[shape.b1_offset + o].to_f32();
        let row_start = shape.w1_offset + o * shape.hidden;
        let row = &params_f16[row_start..row_start + shape.hidden];
        for h in 0..shape.hidden {
            acc += row[h].to_f32() * hidden_act[h];
        }
        if o < shape.skip_output {
            let skip_start = shape.w_skip_offset + o * shape.input;
            let skip_row = &params_f16[skip_start..skip_start + shape.input];
            for i in 0..shape.input {
                acc += skip_row[i].to_f32() * inputs[i];
            }
        }
        if !acc.is_finite() {
            return Err(CoreError::NumericalInvalid {
                quantity: "v3 f16 raw output",
                detail: format!("output {o} overflowed ({acc:?})"),
            });
        }
        *y_out = acc;
    }

    Ok(outputs)
}
