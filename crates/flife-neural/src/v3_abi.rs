//! 64-input SO(2) rotation-equivariant body-frame multi-scale sensor ABI and
//! 36-action + 16-recurrent decoder for `field-ecology-v3` (`V3-05`).
//!
//! All sensor gradients, fluid velocities, organism velocities, and wall
//! gradients are projected onto the organism's orthonormal body frame
//! `(e_par, e_perp) = ((cos theta, sin theta), (-sin theta, cos theta))`, so a
//! neural reflex learned at any orientation generalizes identically to every
//! heading on SO(2).
//!
//! Per-channel nonlinear morphogen chemotaxis (`w_s[k] = tanh(o[4 + k])` acting
//! on `grad s_k`) allows a single hidden neuron computing `tanh(alpha * s_k - beta)`
//! to lock an organism smoothly onto a self-healing 1-cell-thick closed
//! iso-contour ring `s_k(x) = beta / alpha` from both inside and outside.

use std::f64::consts::PI;

use flife_core::clock::TimeStep;
use flife_core::model::{
    V3_ACTION_WIDTH, V3_MOMENT_CHANNELS, V3_MORPHOGEN_CHANNELS, V3_OBSERVATION_WIDTH,
    V3_RAW_OUTPUT_WIDTH, V3_RECURRENT_WIDTH, V3_SENSOR_WIDTH,
};
use flife_core::numerics::{expm1_neg, sigmoid, tanh};
use flife_core::v3::V3Config;
use flife_core::{CoreError, ValidatedConfig};
use flife_field::v3::{
    V3_ENERGY_PLANE, V3_FIRST_MOMENT_PLANE, V3_FIRST_MORPHOGEN_PLANE, V3_FLUID_UX_PLANE,
    V3_FLUID_UY_PLANE, V3FieldState,
};

/// Canonical `field-ecology-v3` sensor schema name.
pub const BODY_FRAME_MULTISCALE_64_V3: &str = "body-frame-multiscale-64-v3";

/// Number of conserved chemical channels in `v3` (`8`).
pub const V3_MOMENTS: usize = V3_MOMENT_CHANNELS as usize;

/// Number of dissipative multi-scale morphogen channels in `v3` (`8`).
pub const V3_MORPHOGENS: usize = V3_MORPHOGEN_CHANNELS as usize;

/// Non-recurrent body-frame observation lanes (`56`).
pub const V3_OBS_LEN: usize = V3_OBSERVATION_WIDTH as usize;

/// Recurrent epigenetic internal state lanes (`8`).
pub const V3_REC_LEN: usize = V3_RECURRENT_WIDTH as usize;

/// Total 4-aligned controller input width (`56 + 8 = 64`).
pub const V3_INPUT_LEN: usize = V3_SENSOR_WIDTH as usize;

/// Decoded action output width (`36`).
pub const V3_ACTION_LEN: usize = V3_ACTION_WIDTH as usize;

/// Total linear controller output width (`36 + 16 = 52`).
pub const V3_RAW_OUTPUT_LEN: usize = V3_RAW_OUTPUT_WIDTH as usize;

/// Fixed local normalization constants for `body-frame-multiscale-64-v3`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V3SensorScales {
    /// Energy density scale `R_scale`.
    pub energy_density_scale: f64,
    /// Composition regularizer `R_floor`.
    pub composition_floor: f64,
    /// Conserved field gradient length scale `L_grad`.
    pub gradient_length_scale: f64,
    /// Morphogen saturation scale `s_scale`.
    pub morphogen_scale: f64,
    /// Morphogen gradient length scale `L_morph`.
    pub morphogen_gradient_scale: f64,
    /// Steric density sensing scale `rho_scale`.
    pub density_scale: f64,
    /// Intrinsic organism energy scale `E_scale`.
    pub internal_energy_scale: f64,
    /// Intrinsic organism age scale `age_scale` (seconds).
    pub age_scale_seconds: f64,
    /// Velocity scale `v_scale` (world units / s).
    pub velocity_scale: f64,
    /// Recent energy delta scale `dE_scale` (energy / s).
    pub energy_change_scale: f64,
    /// Use scale-invariant Weber-Fechner `log1p` morphogen intensity & `L_k grad ln(s_k + s_0)`.
    pub weber_fechner_morphogens: bool,
    /// Characteristic diffusion lengths `L_k = sqrt(D_k / lambda_k)` per morphogen channel (`0..8`).
    pub morphogen_lengths: [f64; V3_MORPHOGENS],
}

impl V3SensorScales {
    /// Extract fixed local sensor scales from a validated `field-ecology-v3*` config.
    #[must_use]
    pub fn from_config(config: &ValidatedConfig) -> Self {
        let s = &config.config().sensors;
        let v3 = config.config().v3.as_ref();
        let mut morphogen_lengths = [1.0_f64; V3_MORPHOGENS];
        if let Some(v) = v3 {
            let params = v.morphogen_channel_params();
            for (k, &(d_k, l_k)) in params.iter().enumerate() {
                morphogen_lengths[k] = if d_k > 0.0 && l_k > 0.0 {
                    (d_k / l_k).sqrt().clamp(0.5, 128.0)
                } else {
                    1.0
                };
            }
        }
        Self {
            energy_density_scale: s.energy_density_scale,
            composition_floor: s.composition_energy_floor_density,
            gradient_length_scale: s.gradient_length_scale_world_units,
            morphogen_scale: v3.map_or(1.0, |v| v.morphogens.sensing_scale),
            morphogen_gradient_scale: v3.map_or(4.0, |v| v.morphogens.gradient_length_scale),
            density_scale: v3.map_or(4.0, |v| v.pressure.density_sensing_scale),
            internal_energy_scale: s.internal_energy_scale,
            age_scale_seconds: s.age_scale_seconds,
            velocity_scale: s.velocity_scale,
            energy_change_scale: s.energy_change_scale_per_second,
            weber_fechner_morphogens: v3.is_some_and(|v| v.morphogens.sensing_mode == "weber-fechner"),
            morphogen_lengths,
        }
    }
}

/// Organism-local state supplied to the 64-input body-frame sensor extractor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V3OrganismSenseInput {
    /// Wrapped world position `[x, y]`.
    pub position: [f64; 2],
    /// World velocity `[vx, vy]`.
    pub velocity: [f64; 2],
    /// Continuous body heading `theta` (radians).
    pub heading: f64,
    /// Current internal ecological energy `E > 0`.
    pub energy: f64,
    /// Age in simulation seconds `>= 0`.
    pub age_seconds: f64,
    /// Recent energy change rate `dE / dt`.
    pub energy_change_rate: f64,
    /// Heritable 8D unit affinity vector `a[0..8]`.
    pub affinity: [f64; V3_MOMENTS],
    /// Current 8D recurrent epigenetic state `h[0..8] in [-1, 1]`.
    pub recurrent_state: [f32; V3_REC_LEN],
}

/// Complete sensory observation plus unsaturated world-frame physical vectors
/// consumed by fluid-coupled motion and per-channel neural chemotaxis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V3Observation {
    /// 64-element 4-aligned F32 controller input vector (`[0..56]` obs + `[56..64]` `h`).
    pub inputs: [f32; V3_INPUT_LEN],
    /// Unsaturated world-frame near nutrient gradient `[d_x q_near, d_y q_near]`.
    pub grad_q_near: [f64; 2],
    /// Unsaturated world-frame normalized morphogen gradients `[d_x s_norm_k, d_y s_norm_k]`.
    pub grad_morphogens: [[f64; 2]; V3_MORPHOGENS],
    /// Unsaturated world-frame steric pressure gradient `[d_x P, d_y P]`.
    pub grad_pressure: [f64; 2],
    /// Local fluid velocity `[u_x, u_y]` at organism position.
    pub fluid_velocity: [f64; 2],
    /// Local fluid vorticity `omega = d_x u_y - d_y u_x` at organism position.
    pub fluid_vorticity: f64,
}

/// Exact 90-degree symplectic orthogonal partner of an 8D unit vector `a`:
/// `(t_{2j}, t_{2j+1}) = (-a_{2j+1}, a_{2j})`, guaranteeing `t . a == 0` and `||t|| == ||a||`.
#[must_use]
#[inline]
pub fn symplectic_partner_8(a: &[f64; V3_MOMENTS]) -> [f64; V3_MOMENTS] {
    [
        -a[1], a[0], -a[3], a[2], -a[5], a[4], -a[7], a[6],
    ]
}

#[inline]
fn project_body(gx: f64, gy: f64, cos_t: f64, sin_t: f64) -> (f64, f64) {
    let par = gx * cos_t + gy * sin_t;
    let perp = -gx * sin_t + gy * cos_t;
    (par, perp)
}

#[inline]
fn sat_tanh(x: f64) -> f32 {
    tanh(x).unwrap_or_else(|| x.signum()) as f32
}

/// Extract the canonical 64-input SO(2) body-frame multi-scale observation and
/// unsaturated world-frame physical gradients from `field` for one organism.
#[must_use]
pub fn observe_v3(
    field: &V3FieldState,
    scales: &V3SensorScales,
    org: &V3OrganismSenseInput,
) -> V3Observation {
    let pos = org.position;
    let cos_t = org.heading.cos();
    let sin_t = org.heading.sin();
    let inv_area = 1.0 / field.grid().cell_area();
    let mut inputs = [0.0_f32; V3_INPUT_LEN];

    // [0..3]: Near conserved energy q_near + body-frame derivatives
    let (e_raw, dex_raw, dey_raw) = field.sample_plane_with_grad(V3_ENERGY_PLANE, pos);
    let r0 = (e_raw * inv_area).max(0.0);
    let dr0_x = dex_raw * inv_area;
    let dr0_y = dey_raw * inv_area;
    let denom_q0 = r0 + scales.energy_density_scale;
    let q0 = r0 / denom_q0;
    let dq_dr0 = scales.energy_density_scale / (denom_q0 * denom_q0);
    let grad_q_near = [dq_dr0 * dr0_x, dq_dr0 * dr0_y];
    let (dq0_par, dq0_perp) = project_body(grad_q_near[0], grad_q_near[1], cos_t, sin_t);
    inputs[0] = q0 as f32;
    inputs[1] = sat_tanh(scales.gradient_length_scale * dq0_par);
    inputs[2] = sat_tanh(scales.gradient_length_scale * dq0_perp);

    // [3..6]: Far conserved energy q_far + body-frame derivatives
    let (ef_raw, defx_raw, defy_raw) = field.sample_slice_with_grad(field.energy_far(), pos);
    let rf = (ef_raw * inv_area).max(0.0);
    let denom_qf = rf + scales.energy_density_scale;
    let qf = rf / denom_qf;
    let dq_drf = scales.energy_density_scale / (denom_qf * denom_qf);
    let (dqf_par, dqf_perp) = project_body(
        dq_drf * defx_raw * inv_area,
        dq_drf * defy_raw * inv_area,
        cos_t,
        sin_t,
    );
    inputs[3] = qf as f32;
    inputs[4] = sat_tanh(scales.gradient_length_scale * dqf_par);
    inputs[5] = sat_tanh(scales.gradient_length_scale * dqf_perp);

    // [6..18]: Conserved 8-ch composition Z_0..Z_7 + affinity & symplectic gradients
    let inv_comp = 1.0 / (r0 + scales.composition_floor);
    let symp = symplectic_partner_8(&org.affinity);
    let mut grad_aff = [0.0_f64; 2];
    let mut grad_symp = [0.0_f64; 2];
    for k in 0..V3_MOMENTS {
        let (mk_raw, dmx_raw, dmy_raw) =
            field.sample_plane_with_grad(V3_FIRST_MOMENT_PLANE + k, pos);
        let mk = mk_raw * inv_area;
        let zk = (mk * inv_comp).clamp(-1.0, 1.0);
        let dzk_x = (dmx_raw * inv_area - zk * dr0_x) * inv_comp;
        let dzk_y = (dmy_raw * inv_area - zk * dr0_y) * inv_comp;
        inputs[6 + k] = zk as f32;
        grad_aff[0] += org.affinity[k] * dzk_x;
        grad_aff[1] += org.affinity[k] * dzk_y;
        grad_symp[0] += symp[k] * dzk_x;
        grad_symp[1] += symp[k] * dzk_y;
    }
    let (da_par, da_perp) = project_body(grad_aff[0], grad_aff[1], cos_t, sin_t);
    let (dt_par, dt_perp) = project_body(grad_symp[0], grad_symp[1], cos_t, sin_t);
    inputs[14] = sat_tanh(scales.gradient_length_scale * da_par);
    inputs[15] = sat_tanh(scales.gradient_length_scale * da_perp);
    inputs[16] = sat_tanh(scales.gradient_length_scale * dt_par);
    inputs[17] = sat_tanh(scales.gradient_length_scale * dt_perp);

    // [18..42]: 8 Multi-Scale Morphogen Channels (value + body-frame derivatives)
    let mut grad_morphogens = [[0.0_f64; 2]; V3_MORPHOGENS];
    for (k, gm_out) in grad_morphogens.iter_mut().enumerate() {
        let (sk_raw, dsx_raw, dsy_raw) =
            field.sample_plane_with_grad(V3_FIRST_MORPHOGEN_PLANE + k, pos);
        let sk = sk_raw.max(0.0);
        let denom_s = sk + scales.morphogen_scale;
        let (sn, gx, gy) = if scales.weber_fechner_morphogens {
            // Option A: Scale-invariant Weber-Fechner fold-change sensing!
            // Intensity spans 5 decades without saturation, and L_k * grad(ln(s_k + s_0))
            // yields O(1) chemotactic force across all 4 spatial octaves & colony sizes.
            let lv = (sk / scales.morphogen_scale).ln_1p();
            let sn = lv / (1.0 + lv);
            let scale_g = scales.morphogen_lengths[k] / denom_s;
            let mut gx = scale_g * dsx_raw;
            let mut gy = scale_g * dsy_raw;
            // SO(2)-equivariant radial clamp so sharp spikes never dominate motor saturation
            let g_mag = gx.hypot(gy);
            if g_mag > 4.0 && g_mag > 0.0 {
                let c = 4.0 / g_mag;
                gx *= c;
                gy *= c;
            }
            (sn, gx, gy)
        } else {
            // Option B (legacy): Michaelis-Menten s / (s + s_0) & exact derivative
            let sn = sk / denom_s;
            let dsn_ds = scales.morphogen_scale / (denom_s * denom_s);
            (sn, dsn_ds * dsx_raw, dsn_ds * dsy_raw)
        };
        *gm_out = [gx, gy];
        let (ds_par, ds_perp) = project_body(gx, gy, cos_t, sin_t);
        let base = 18 + 3 * k;
        inputs[base] = sn as f32;
        inputs[base + 1] = sat_tanh(scales.morphogen_gradient_scale * ds_par);
        inputs[base + 2] = sat_tanh(scales.morphogen_gradient_scale * ds_perp);
    }

    // [42..45]: Steric density rho + pressure gradient
    let (rho_raw, _, _) = field.sample_slice_with_grad(field.density(), pos);
    let rho = rho_raw.max(0.0);
    let (_, dpx, dpy) = field.sample_slice_with_grad(field.pressure(), pos);
    let grad_pressure = [dpx, dpy];
    let (dp_par, dp_perp) = project_body(dpx, dpy, cos_t, sin_t);
    inputs[42] = (rho / (rho + scales.density_scale)) as f32;
    inputs[43] = sat_tanh(scales.gradient_length_scale * dp_par);
    inputs[44] = sat_tanh(scales.gradient_length_scale * dp_perp);

    // [45..48]: Relative fluid flow + vorticity
    let (ux, _, _) = field.sample_plane_with_grad(V3_FLUID_UX_PLANE, pos);
    let (uy, _, _) = field.sample_plane_with_grad(V3_FLUID_UY_PLANE, pos);
    let (vort, _, _) = field.sample_slice_with_grad(field.vorticity(), pos);
    let (du_par, du_perp) = project_body(ux - org.velocity[0], uy - org.velocity[1], cos_t, sin_t);
    inputs[45] = sat_tanh(du_par / scales.velocity_scale);
    inputs[46] = sat_tanh(du_perp / scales.velocity_scale);
    inputs[47] = sat_tanh(vort * 0.5);

    // [48..51]: Smooth barrier proximity + gradient
    let (b_val, dbx, dby) = field.sample_slice_with_grad(field.wall_proximity(), pos);
    let (db_par, db_perp) = project_body(dbx, dby, cos_t, sin_t);
    inputs[48] = b_val.clamp(0.0, 1.0) as f32;
    inputs[49] = sat_tanh(scales.gradient_length_scale * db_par);
    inputs[50] = sat_tanh(scales.gradient_length_scale * db_perp);

    // [51..56]: 5 Intrinsic body states
    let (v_par, v_perp) = project_body(org.velocity[0], org.velocity[1], cos_t, sin_t);
    let e_pos = org.energy.max(0.0);
    let age_pos = org.age_seconds.max(0.0);
    inputs[51] = (e_pos / (e_pos + scales.internal_energy_scale)) as f32;
    inputs[52] = (age_pos / (age_pos + scales.age_scale_seconds)) as f32;
    inputs[53] = sat_tanh(v_par / scales.velocity_scale);
    inputs[54] = sat_tanh(v_perp / scales.velocity_scale);
    inputs[55] = sat_tanh(org.energy_change_rate / scales.energy_change_scale);

    // [56..64]: 8 Recurrent epigenetic states
    inputs[56..64].copy_from_slice(&org.recurrent_state);

    V3Observation {
        inputs,
        grad_q_near,
        grad_morphogens,
        grad_pressure,
        fluid_velocity: [ux, uy],
        fluid_vorticity: vort,
    }
}

/// Per-run decoding constants for `field-ecology-v3` actions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V3ActionDecoding {
    /// Timestep duration `dt` in simulation seconds.
    pub dt: f64,
    /// Maximum conserved emission spend rate `r_max` (1 / s).
    pub max_emission_spend_rate: f64,
    /// Emission gate activation threshold `theta_emit in (0, 1)`.
    pub emission_gate_threshold: f64,
    /// Minimum emission direction norm (`no-emission-no-charge`).
    pub zero_direction_threshold: f64,
    /// Maximum reproduction attempt rate `lambda_max` (1 / s).
    pub max_birth_rate: f64,
    /// Minimum child energy fraction `beta_min`.
    pub min_child_fraction: f64,
    /// Maximum child energy fraction `beta_max`.
    pub max_child_fraction: f64,
    /// Minimum uptake throttle floor in `[0, 1]`.
    pub uptake_throttle_floor: f64,
}

impl V3ActionDecoding {
    /// Construct decoding constants from a validated `field-ecology-v3*` config.
    #[must_use]
    pub fn from_config(config: &ValidatedConfig) -> Self {
        let cfg = config.config();
        let dt = config.report().timestep.seconds_per_tick();
        let floor = cfg
            .v3
            .as_ref()
            .map_or(0.15, |v3| v3.control.uptake_throttle_floor);
        Self {
            dt,
            max_emission_spend_rate: cfg.emission.maximum_fractional_rate_per_second,
            emission_gate_threshold: cfg.emission.gate_threshold,
            zero_direction_threshold: cfg.emission.direction_zero_threshold,
            max_birth_rate: cfg.reproduction.maximum_attempt_rate_per_second,
            min_child_fraction: cfg.reproduction.minimum_child_fraction,
            max_child_fraction: cfg.reproduction.maximum_child_fraction,
            uptake_throttle_floor: floor.clamp(0.0, 1.0),
        }
    }
}

/// Decoded closed-loop actions for one `field-ecology-v3` organism.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V3DecodedActions {
    /// Forward body-frame thrust command `[-1, 1]`.
    pub thrust_par: f64,
    /// Lateral body-frame thrust command `[-1, 1]`.
    pub thrust_perp: f64,
    /// Heading turn rate command `[-1, 1]`.
    pub turn_rate_norm: f64,
    /// Dynamic nutrient chemotaxis gain `w_q in [-1, 1]` on `grad q_near`.
    pub nutrient_chemotaxis: f64,
    /// Per-channel nonlinear morphogen chemotaxis gains `w_s[0..8] in [-1, 1]`.
    pub morphogen_chemotaxis: [f64; V3_MORPHOGENS],
    /// Morphogen secretion activations `r_sig[0..8] in [0, 1]`.
    pub morphogen_secretion: [f64; V3_MORPHOGENS],
    /// Conserved emission gate activation `sigma(o[20])`.
    pub emission_gate: f64,
    /// Conserved emission spend fraction via `expm1_neg` (`0.0` if gate closed or zero dir).
    pub emission_spend_fraction: f64,
    /// Unit 8D conserved emission direction, or `None` under `no-emission-no-charge`.
    pub emission_direction: Option<[f64; V3_MOMENTS]>,
    /// Reproduction attempt probability `1 - exp(-lambda * dt)` via `expm1_neg`.
    pub birth_probability: f64,
    /// Child energy split fraction `beta in [beta_min, beta_max]`.
    pub child_energy_fraction: f64,
    /// Oriented budding offset `Delta_theta_bud in [-pi, pi]` relative to parent heading.
    pub budding_angle_offset: f64,
    /// Asymmetric epigenetic state kick magnitude `kappa_diff in [0, 1]`.
    pub asymmetric_diff_kick: f64,
    /// Uptake harvest throttle in `[uptake_throttle_floor, 1.0]`.
    pub uptake_throttle: f64,
    /// Predatory/lytic antagonism expression in `[0, 1]`.
    pub lysis_expression: f64,
}

/// Decode the 36 linear action logits `raw[0..36]` into [`V3DecodedActions`].
///
/// Follows Appendix C.11: final layer is linear, `sigmoid`/`tanh` applied once here,
/// and hazard/spend fractions use stable `expm1_neg`.
///
/// # Errors
/// [`CoreError::LayoutMismatch`] if `raw.len() < V3_ACTION_LEN`, or
/// [`CoreError::NumericalInvalid`] on any nonfinite logit.
pub fn decode_v3_actions(
    raw: &[f32],
    decoding: &V3ActionDecoding,
) -> Result<V3DecodedActions, CoreError> {
    if raw.len() < V3_ACTION_LEN {
        return Err(CoreError::LayoutMismatch {
            buffer: "v3 raw action logits",
            detail: format!("expected at least {V3_ACTION_LEN} logits, got {}", raw.len()),
        });
    }
    for (i, &v) in raw[..V3_ACTION_LEN].iter().enumerate() {
        if !v.is_finite() {
            return Err(CoreError::NumericalInvalid {
                quantity: "v3 raw action logit",
                detail: format!("raw[{i}] is nonfinite ({v:?})"),
            });
        }
    }

    let tanh1 = |v: f32| tanh(f64::from(v)).unwrap_or_else(|| f64::from(v).signum());
    let sig1 = |v: f32| sigmoid(f64::from(v)).unwrap_or(if v >= 0.0 { 1.0 } else { 0.0 });

    let thrust_par = tanh1(raw[0]);
    let thrust_perp = tanh1(raw[1]);
    let turn_rate_norm = tanh1(raw[2]);
    let nutrient_chemotaxis = tanh1(raw[3]);

    let mut morphogen_chemotaxis = [0.0_f64; V3_MORPHOGENS];
    for k in 0..V3_MORPHOGENS {
        morphogen_chemotaxis[k] = tanh1(raw[4 + k]);
    }
    let mut morphogen_secretion = [0.0_f64; V3_MORPHOGENS];
    for k in 0..V3_MORPHOGENS {
        morphogen_secretion[k] = sig1(raw[12 + k]);
    }

    let emission_gate = sig1(raw[20]);
    let emission_rate = decoding.max_emission_spend_rate * sig1(raw[21]);
    let mut dir = [0.0_f64; V3_MOMENTS];
    let mut norm_sq = 0.0_f64;
    for k in 0..V3_MOMENTS {
        let dk = f64::from(raw[22 + k]);
        dir[k] = dk;
        norm_sq += dk * dk;
    }
    let norm = norm_sq.sqrt();
    let (emission_spend_fraction, emission_direction) =
        if emission_gate > decoding.emission_gate_threshold
            && norm > decoding.zero_direction_threshold
        {
            let inv = 1.0 / norm;
            for c in &mut dir {
                *c *= inv;
            }
            let frac = expm1_neg(emission_rate * decoding.dt).unwrap_or(1.0);
            (frac.clamp(0.0, 1.0), Some(dir))
        } else {
            (0.0, None)
        };

    let birth_rate = decoding.max_birth_rate * sig1(raw[30]);
    let birth_probability = expm1_neg(birth_rate * decoding.dt)
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);
    let beta_raw = decoding.min_child_fraction
        + (decoding.max_child_fraction - decoding.min_child_fraction) * sig1(raw[31]);
    let child_energy_fraction =
        beta_raw.clamp(decoding.min_child_fraction, decoding.max_child_fraction);
    let budding_angle_offset = PI * tanh1(raw[32]);
    let asymmetric_diff_kick = sig1(raw[33]);
    let uptake_throttle = decoding.uptake_throttle_floor
        + (1.0 - decoding.uptake_throttle_floor) * sig1(raw[34]);
    let lysis_expression = sig1(raw[35]);

    Ok(V3DecodedActions {
        thrust_par,
        thrust_perp,
        turn_rate_norm,
        nutrient_chemotaxis,
        morphogen_chemotaxis,
        morphogen_secretion,
        emission_gate,
        emission_spend_fraction,
        emission_direction,
        birth_probability,
        child_energy_fraction,
        budding_angle_offset,
        asymmetric_diff_kick,
        uptake_throttle,
        lysis_expression,
    })
}

/// Compute the organism's world-frame active motor acceleration (excluding
/// passive continuum steric `-grad P` and conservative gravity `g`) from
/// decoded neural actions and sensed world-frame gradients, radially clamped
/// to `max_accel`.
#[must_use]
pub fn active_motor_acceleration_v3(
    heading: f64,
    obs: &V3Observation,
    actions: &V3DecodedActions,
    v3: &V3Config,
    max_accel: f64,
) -> [f64; 2] {
    let cos_t = heading.cos();
    let sin_t = heading.sin();

    // 1. Body-frame active thrust rotated to world frame
    let thrust_gain = v3.control.thrust_gain;
    let mut ax = thrust_gain * (actions.thrust_par * cos_t - actions.thrust_perp * sin_t);
    let mut ay = thrust_gain * (actions.thrust_par * sin_t + actions.thrust_perp * cos_t);

    // 2. Dynamic neural nutrient chemotaxis w_q * grad(q_near)
    let q_gain = v3.control.nutrient_chemotaxis_gain * actions.nutrient_chemotaxis;
    ax += q_gain * obs.grad_q_near[0];
    ay += q_gain * obs.grad_q_near[1];

    // 3. Per-channel nonlinear neural morphogen chemotaxis sum_k w_s[k] * grad(s_k)
    if v3.morphogens.enabled && v3.control.morphogen_chemotaxis_gain > 0.0 {
        let m_gain = v3.control.morphogen_chemotaxis_gain;
        for k in 0..V3_MORPHOGENS {
            let wk = m_gain * actions.morphogen_chemotaxis[k];
            ax += wk * obs.grad_morphogens[k][0];
            ay += wk * obs.grad_morphogens[k][1];
        }
    }

    let mag = ax.hypot(ay);
    if mag > max_accel && mag > 0.0 {
        let scale = max_accel / mag;
        ax *= scale;
        ay *= scale;
    }
    [ax, ay]
}

/// Convenience helper returning `TimeStep` seconds for tests & callers.
#[must_use]
pub fn default_v3_decoding_for_step(step: TimeStep) -> V3ActionDecoding {
    V3ActionDecoding {
        dt: step.seconds_per_tick(),
        max_emission_spend_rate: 1.0,
        emission_gate_threshold: 0.5,
        zero_direction_threshold: 1e-6,
        max_birth_rate: 1.0,
        min_child_fraction: 0.25,
        max_child_fraction: 0.65,
        uptake_throttle_floor: 0.15,
    }
}
