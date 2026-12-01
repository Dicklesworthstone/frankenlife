//! 128-input SO(2)-equivariant Geometric Spatial Retina, 48-output linear action
//! ABI, 2-hidden-layer independent F16 controller (`128 -> H1 -> H2 -> 48`),
//! and clonal epigenetic gene regulation (`a_eff = normalize(a_base + alpha * E_reg * h)`)
//! for `field-ecology-v4` (`V4-03`).
//!
//! All spatial probe rings (`P_1..P_4` inner at `r_1`, `P_5..P_8` outer at `r_2`),
//! directional gradients, velocities, and fluid flows are constructed strictly in
//! the organism's orthonormal body frame `(f, l) = ((cos theta, sin theta), (-sin theta, cos theta))`,
//! guaranteeing exact SO(2) rotational equivariance across every orientation.

use std::f64::consts::PI;

use flife_core::binary16::F16;
use flife_core::clock::TimeStep;
use flife_core::model::{
    V4_ACTION_WIDTH, V4_EREG_PARAMS, V4_MOMENT_CHANNELS, V4_MORPHOGEN_CHANNELS, V4_RECURRENT_WIDTH,
    V4_SENSOR_WIDTH, v4_brain_parameter_count,
};
use flife_core::numerics::{expm1_neg, sigmoid, tanh};
use flife_core::v4::{V4Config, V4StericsConfig};
use flife_core::{CoreError, ValidatedConfig};
use flife_field::v4::{
    V4_DENSITY_PLANE, V4_ENERGY_FAR_PLANE, V4_ENERGY_PLANE, V4_FIRST_MOMENT_PLANE,
    V4_FIRST_MORPHOGEN_PLANE, V4_FLUID_UX_PLANE, V4_FLUID_UY_PLANE, V4_PROTEASE_PLANE,
    V4FieldState,
};

use crate::v3_abi::symplectic_partner_8;

/// Canonical `field-ecology-v4` sensor schema name.
pub const GEOMETRIC_RETINA_128_V4: &str = "geometric-retina-128-v4";

/// Canonical `field-ecology-v4` controller family name.
pub const INDEPENDENT_TWO_LAYER_RECURRENT_MLP_V4: &str = "independent-two-layer-recurrent-mlp-v4";

/// Number of conserved chemical channels in `v4` (`8`).
pub const V4_MOMENTS: usize = V4_MOMENT_CHANNELS as usize;

/// Number of bidirectional morphogen channels in `v4` (`8`).
pub const V4_MORPHOGENS: usize = V4_MORPHOGEN_CHANNELS as usize;

/// Total 16-aligned geometric retina + recurrent input width (`128`).
pub const V4_INPUT_LEN: usize = V4_SENSOR_WIDTH as usize;

/// Per-organism recurrent epigenetic state width (`8`).
pub const V4_REC_LEN: usize = V4_RECURRENT_WIDTH as usize;

/// Total 16-aligned linear action + recurrent output width (`48`).
pub const V4_OUTPUT_LEN: usize = V4_ACTION_WIDTH as usize;

/// Number of weights in the `8 x 8` epigenetic regulatory matrix `E_reg` (`64`).
pub const V4_EREG_LEN: usize = V4_EREG_PARAMS as usize;

/// `sqrt(3) / 2` for +/-60 degree outer retina ring probes `P_6` and `P_7`.
const SQRT3_OVER_2: f64 = 0.866_025_403_784_438_6;

/// Fixed local normalization and geometry constants for `geometric-retina-128-v4`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V4SensorScales {
    /// Option A (`true` = `geometric`) vs Option B (`false` = `pinhole` ablation).
    pub geometric_retina: bool,
    /// Inner probe ring radius `r_1` (world units).
    pub inner_radius: f64,
    /// Outer probe ring radius `r_2` (world units).
    pub outer_radius: f64,
    /// Weber-Fechner energy scale for retina energy lanes.
    pub energy_scale: f64,
    /// Composition regularizer floor `e_floor`.
    pub composition_floor: f64,
    /// World gradient length scale `L_grad`.
    pub gradient_length_scale: f64,
    /// Morphogen Weber-Fechner scale `s_0`.
    pub morphogen_scale: f64,
    /// Morphogen gradient length scale `L_morph`.
    pub morphogen_gradient_scale: f64,
    /// Organism density scale `rho_scale`.
    pub density_scale: f64,
    /// Steric pressure scale `P_scale`.
    pub pressure_scale: f64,
    /// Protease Weber-Fechner scale `L_scale`.
    pub protease_scale: f64,
    /// Intrinsic internal energy scale `E_scale`.
    pub internal_energy_scale: f64,
    /// Intrinsic age scale (seconds).
    pub age_scale_seconds: f64,
    /// Velocity scale (world units / s).
    pub velocity_scale: f64,
    /// Recent energy delta scale (energy / s).
    pub energy_change_scale: f64,
    /// Characteristic diffusion lengths `L_k = sqrt(D_k / lambda_k)` per morphogen channel.
    pub morphogen_lengths: [f64; V4_MORPHOGENS],
}

impl V4SensorScales {
    /// Extract fixed local sensor scales from a validated `field-ecology-v4*` config.
    #[must_use]
    pub fn from_config(config: &ValidatedConfig) -> Self {
        let s = &config.config().sensors;
        let v4 = config.config().v4.as_ref();
        let mut morphogen_lengths = [1.0_f64; V4_MORPHOGENS];
        if let Some(v) = v4 {
            for (k, &(d_k, l_k)) in v.morphogen_channel_params().iter().enumerate() {
                morphogen_lengths[k] = if d_k > 0.0 && l_k > 0.0 {
                    (d_k / l_k).sqrt().clamp(0.5, 128.0)
                } else {
                    1.0
                };
            }
        }
        Self {
            geometric_retina: v4.is_none_or(|v| v.retina.mode == "geometric"),
            inner_radius: v4.map_or(1.8, |v| v.retina.inner_radius),
            outer_radius: v4.map_or(5.5, |v| v.retina.outer_radius),
            energy_scale: v4.map_or(1.0, |v| v.retina.energy_scale),
            composition_floor: s.composition_energy_floor_density,
            gradient_length_scale: s.gradient_length_scale_world_units,
            morphogen_scale: v4.map_or(1.0, |v| v.morphogens.sensing_scale),
            morphogen_gradient_scale: v4.map_or(4.0, |v| v.morphogens.gradient_length_scale),
            density_scale: v4.map_or(2.5, |v| v.retina.density_scale),
            pressure_scale: v4.map_or(4.0, |v| v.retina.pressure_scale),
            protease_scale: v4.map_or(1.0, |v| v.retina.protease_scale),
            internal_energy_scale: s.internal_energy_scale,
            age_scale_seconds: s.age_scale_seconds,
            velocity_scale: s.velocity_scale,
            energy_change_scale: s.energy_change_scale_per_second,
            morphogen_lengths,
        }
    }
}

/// Organism-local state supplied to the 128-input geometric spatial retina.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V4OrganismSenseInput {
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
    /// Current expressed 8D unit chemical affinity `a_eff[0..8]`.
    pub expressed_affinity: [f64; V4_MOMENTS],
    /// Current 8D recurrent epigenetic state `h[0..8] in [-1, 1]`.
    pub recurrent_state: [f32; V4_REC_LEN],
    /// Previous tick's focal-adhesion anchor activation in `[0, 1]`.
    pub prev_anchor: f32,
    /// Previous tick's metabolic immunity armor activation in `[0, 1]`.
    pub prev_immunity: f32,
}

/// Complete 128-input geometric retina observation plus unsaturated world-frame
/// physical vectors consumed by overdamped mechanics & optional reflex assists.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V4Observation {
    /// 128-element 16-aligned F32 controller input vector.
    pub inputs: [f32; V4_INPUT_LEN],
    /// Unsaturated world-frame near nutrient gradient `[d_x q_near, d_y q_near]`.
    pub grad_q_near: [f64; 2],
    /// Unsaturated world-frame Weber-Fechner morphogen gradients `[d_x s_k, d_y s_k]`.
    pub grad_morphogens: [[f64; 2]; V4_MORPHOGENS],
    /// Unsaturated world-frame steric pressure gradient `[d_x P, d_y P]` (subgrid or 1x).
    pub grad_pressure: [f64; 2],
    /// Local fluid velocity `[u_x, u_y]`.
    pub fluid_velocity: [f64; 2],
    /// Local fluid vorticity `omega = d_x u_y - d_y u_x`.
    pub fluid_vorticity: f64,
    /// Local extracellular protease concentration `L >= 0`.
    pub local_protease: f64,
}

#[inline]
fn project_body(gx: f64, gy: f64, cos_t: f64, sin_t: f64) -> (f64, f64) {
    (gx * cos_t + gy * sin_t, -gx * sin_t + gy * cos_t)
}

#[inline]
fn sat_tanh(x: f64) -> f32 {
    tanh(x).unwrap_or_else(|| x.signum()) as f32
}

#[inline]
fn weber_fechner(val: f64, scale: f64) -> f64 {
    let lv = (val.max(0.0) / scale).ln_1p();
    lv / (1.0 + lv)
}

/// Extract the canonical 128-input SO(2)-equivariant geometric spatial retina
/// observation from `field` for one organism (`V4-03`).
///
/// When `subgrid_sterics` is `Some(cfg)` (Option A `subgrid-field`),
/// `grad_pressure` comes directly from the 2x self-subtracted variational C1 TSC
/// subgrid gradient.
#[must_use]
pub fn observe_v4(
    field: &V4FieldState,
    scales: &V4SensorScales,
    org: &V4OrganismSenseInput,
    subgrid_sterics: Option<&V4StericsConfig>,
) -> V4Observation {
    let pos = org.position;
    let cos_t = org.heading.cos();
    let sin_t = org.heading.sin();
    let f_vec = [cos_t, sin_t];
    let l_vec = [-sin_t, cos_t];
    let inv_area = 1.0 / field.grid().cell_area();
    let mut inputs = [0.0_f32; V4_INPUT_LEN];

    // 8 ring probe world positions in body frame (wrapped cleanly by sample_slice_value)
    let r1 = scales.inner_radius;
    let r2 = scales.outer_radius;
    let probes: [[f64; 2]; 8] = [
        [pos[0] + r1 * f_vec[0], pos[1] + r1 * f_vec[1]], // P_1: inner front
        [pos[0] - r1 * f_vec[0], pos[1] - r1 * f_vec[1]], // P_2: inner back
        [pos[0] + r1 * l_vec[0], pos[1] + r1 * l_vec[1]], // P_3: inner left
        [pos[0] - r1 * l_vec[0], pos[1] - r1 * l_vec[1]], // P_4: inner right
        [pos[0] + r2 * f_vec[0], pos[1] + r2 * f_vec[1]], // P_5: outer front
        [
            pos[0] + r2 * (0.5 * f_vec[0] + SQRT3_OVER_2 * l_vec[0]),
            pos[1] + r2 * (0.5 * f_vec[1] + SQRT3_OVER_2 * l_vec[1]),
        ], // P_6: outer front-left (+60 deg)
        [
            pos[0] + r2 * (0.5 * f_vec[0] - SQRT3_OVER_2 * l_vec[0]),
            pos[1] + r2 * (0.5 * f_vec[1] - SQRT3_OVER_2 * l_vec[1]),
        ], // P_7: outer front-right (-60 deg)
        [pos[0] - r2 * f_vec[0], pos[1] - r2 * f_vec[1]], // P_8: outer back
    ];

    // Sample center fluid & vorticity
    let ux = field.sample_plane_value(V4_FLUID_UX_PLANE, pos);
    let uy = field.sample_plane_value(V4_FLUID_UY_PLANE, pos);
    let vort = field.sample_slice_value(field.vorticity(), pos);
    let (v_par, v_perp) = project_body(org.velocity[0], org.velocity[1], cos_t, sin_t);
    let (du_par, du_perp) = project_body(ux - org.velocity[0], uy - org.velocity[1], cos_t, sin_t);

    // [0..8]: Intrinsic + relative fluid flow + vorticity
    let e_pos = org.energy.max(0.0);
    let age_pos = org.age_seconds.max(0.0);
    inputs[0] = (e_pos / (e_pos + scales.internal_energy_scale)) as f32;
    inputs[1] = sat_tanh(org.energy_change_rate / scales.energy_change_scale);
    inputs[2] = (age_pos / (age_pos + scales.age_scale_seconds)) as f32;
    inputs[3] = sat_tanh(v_par / scales.velocity_scale);
    inputs[4] = sat_tanh(v_perp / scales.velocity_scale);
    inputs[5] = sat_tanh(du_par / scales.velocity_scale);
    inputs[6] = sat_tanh(du_perp / scales.velocity_scale);
    inputs[7] = sat_tanh(0.5 * vort);

    // [8..16]: Recurrent epigenetic internal state h[0..8]
    inputs[8..16].copy_from_slice(&org.recurrent_state);

    // [16..24]: Own expressed chemical affinity a_eff[0..8]
    for k in 0..V4_MOMENTS {
        inputs[16 + k] = org.expressed_affinity[k] as f32;
    }

    // [24..32]: Local center 8D chemical composition z_center
    let (e_raw, dex_raw, dey_raw) = field.sample_plane_with_grad(V4_ENERGY_PLANE, pos);
    let r0 = (e_raw * inv_area).max(0.0);
    let denom_q0 = r0 + scales.energy_scale;
    let dq_dr0 = scales.energy_scale / (denom_q0 * denom_q0);
    let grad_q_near = [dq_dr0 * dex_raw * inv_area, dq_dr0 * dey_raw * inv_area];
    let inv_comp0 = 1.0 / (r0 + scales.composition_floor);
    let mut z_center = [0.0_f64; V4_MOMENTS];
    let mut align_center = 0.0_f64;
    let symp = symplectic_partner_8(&org.expressed_affinity);
    let mut align_symp = 0.0_f64;
    for k in 0..V4_MOMENTS {
        let mk = field.sample_plane_value(V4_FIRST_MOMENT_PLANE + k, pos) * inv_area;
        let zk = (mk * inv_comp0).clamp(-1.0, 1.0);
        z_center[k] = zk;
        inputs[24 + k] = zk as f32;
        align_center += zk * org.expressed_affinity[k];
        align_symp += zk * symp[k];
    }

    // [32..40] & [48..72]: Geometric multi-ring spatial probes (zeroed in Option B `pinhole`)
    if scales.geometric_retina {
        for (p_idx, &p_pos) in probes.iter().enumerate() {
            let ep = (field.sample_plane_value(V4_ENERGY_PLANE, p_pos) * inv_area).max(0.0);
            let rhop = field.sample_plane_value(V4_DENSITY_PLANE, p_pos).max(0.0);
            let inv_cp = 1.0 / (ep + scales.composition_floor);
            let mut align_p = 0.0_f64;
            for k in 0..V4_MOMENTS {
                let mk = field.sample_plane_value(V4_FIRST_MOMENT_PLANE + k, p_pos) * inv_area;
                let zk = (mk * inv_cp).clamp(-1.0, 1.0);
                if p_idx == 0 {
                    // Forward inner probe P_1 full 8D species composition -> [32..40]
                    inputs[32 + k] = zk as f32;
                }
                align_p += zk * org.expressed_affinity[k];
            }
            let base = 48 + 3 * p_idx;
            inputs[base] = weber_fechner(ep, scales.energy_scale) as f32;
            inputs[base + 1] = (rhop / (rhop + scales.density_scale)) as f32;
            inputs[base + 2] = align_p.clamp(-1.0, 1.0) as f32;
        }
    }

    // [40..48]: Center environment scalars
    let ef_raw = field.sample_plane_value(V4_ENERGY_FAR_PLANE, pos);
    let rf = (ef_raw * inv_area).max(0.0);
    let rho0 = field.sample_plane_value(V4_DENSITY_PLANE, pos).max(0.0);
    let (p_val, dpx_1x, dpy_1x) = field.sample_slice_with_grad(field.pressure(), pos);
    let p_pos = p_val.max(0.0);
    let (prot_raw, dlx, dly) = field.sample_plane_with_grad(V4_PROTEASE_PLANE, pos);
    let prot_pos = prot_raw.max(0.0);
    let wall_val = field.sample_slice_value(field.wall_proximity(), pos);

    inputs[40] = weber_fechner(r0, scales.energy_scale) as f32;
    inputs[41] = weber_fechner(rf, scales.energy_scale) as f32;
    inputs[42] = align_center.clamp(-1.0, 1.0) as f32;
    inputs[43] = align_symp.clamp(-1.0, 1.0) as f32;
    inputs[44] = (rho0 / (rho0 + scales.density_scale)) as f32;
    inputs[45] = (p_pos / (p_pos + scales.pressure_scale)) as f32;
    inputs[46] = weber_fechner(prot_pos, scales.protease_scale) as f32;
    inputs[47] = wall_val.clamp(0.0, 1.0) as f32;

    // [72..104]: 8 multi-scale morphogens x 4 (wf_val, g_par, g_perp, inner-ring radial Laplacian)
    let mut grad_morphogens = [[0.0_f64; 2]; V4_MORPHOGENS];
    for (k, gm_out) in grad_morphogens.iter_mut().enumerate() {
        let plane_idx = V4_FIRST_MORPHOGEN_PLANE + k;
        let (sk_raw, dsx_raw, dsy_raw) = field.sample_plane_with_grad(plane_idx, pos);
        let sk = sk_raw.max(0.0);
        let wf0 = weber_fechner(sk, scales.morphogen_scale);
        let scale_g = scales.morphogen_lengths[k] / (sk + scales.morphogen_scale);
        let mut gx = scale_g * dsx_raw;
        let mut gy = scale_g * dsy_raw;
        let g_mag = gx.hypot(gy);
        if g_mag > 4.0 {
            let c = 4.0 / g_mag;
            gx *= c;
            gy *= c;
        }
        *gm_out = [gx, gy];
        let (g_par, g_perp) = project_body(gx, gy, cos_t, sin_t);

        let lap_k = if scales.geometric_retina {
            let s1 = weber_fechner(
                field.sample_plane_value(plane_idx, probes[0]),
                scales.morphogen_scale,
            );
            let s2 = weber_fechner(
                field.sample_plane_value(plane_idx, probes[1]),
                scales.morphogen_scale,
            );
            let s3 = weber_fechner(
                field.sample_plane_value(plane_idx, probes[2]),
                scales.morphogen_scale,
            );
            let s4 = weber_fechner(
                field.sample_plane_value(plane_idx, probes[3]),
                scales.morphogen_scale,
            );
            (0.25 * (s1 + s2 + s3 + s4) - wf0).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        let base = 72 + 4 * k;
        inputs[base] = wf0 as f32;
        inputs[base + 1] = sat_tanh(scales.morphogen_gradient_scale * g_par);
        inputs[base + 2] = sat_tanh(scales.morphogen_gradient_scale * g_perp);
        inputs[base + 3] = lap_k as f32;
    }

    // [104..120]: 4 octaves (s_0, s_2, s_4, s_6) x 4 outer ring probes P_5..P_8
    if scales.geometric_retina {
        for oct in 0..4 {
            let plane_idx = V4_FIRST_MORPHOGEN_PLANE + 2 * oct;
            for op in 0..4 {
                let sv = field.sample_plane_value(plane_idx, probes[4 + op]);
                inputs[104 + 4 * oct + op] = weber_fechner(sv, scales.morphogen_scale) as f32;
            }
        }
    }

    // [120..128]: Body-frame physical gradients (nutrient, steric pressure, protease) + proprioception
    let grad_pressure = match subgrid_sterics {
        Some(cfg) => field.sample_subgrid_steric_gradient(pos, cfg),
        None => [dpx_1x, dpy_1x],
    };
    let (gq_par, gq_perp) = project_body(grad_q_near[0], grad_q_near[1], cos_t, sin_t);
    let (gp_par, gp_perp) = project_body(grad_pressure[0], grad_pressure[1], cos_t, sin_t);
    let scale_l = 1.0 / (prot_pos + scales.protease_scale);
    let (gl_par, gl_perp) = project_body(dlx * scale_l, dly * scale_l, cos_t, sin_t);

    inputs[120] = sat_tanh(scales.gradient_length_scale * gq_par);
    inputs[121] = sat_tanh(scales.gradient_length_scale * gq_perp);
    inputs[122] = sat_tanh(scales.gradient_length_scale * gp_par);
    inputs[123] = sat_tanh(scales.gradient_length_scale * gp_perp);
    inputs[124] = sat_tanh(scales.gradient_length_scale * gl_par);
    inputs[125] = sat_tanh(scales.gradient_length_scale * gl_perp);
    inputs[126] = org.prev_anchor.clamp(0.0, 1.0);
    inputs[127] = org.prev_immunity.clamp(0.0, 1.0);

    V4Observation {
        inputs,
        grad_q_near,
        grad_morphogens,
        grad_pressure,
        fluid_velocity: [ux, uy],
        fluid_vorticity: vort,
        local_protease: prot_pos,
    }
}

/// Per-run decoding constants for `field-ecology-v4` actions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V4ActionDecoding {
    /// Timestep duration `dt` in simulation seconds.
    pub dt: f64,
    /// Maximum conserved emission spend rate (1 / s).
    pub max_emission_spend_rate: f64,
    /// Emission gate activation threshold in `(0, 1)`.
    pub emission_gate_threshold: f64,
    /// Minimum direction norm (`no-emission-no-charge`).
    pub zero_direction_threshold: f64,
    /// Maximum reproduction attempt rate (1 / s).
    pub max_birth_rate: f64,
    /// Minimum child energy fraction.
    pub min_child_fraction: f64,
    /// Maximum child energy fraction.
    pub max_child_fraction: f64,
    /// Minimum uptake valve floor in `[0, 1]`.
    pub uptake_valve_floor: f64,
    /// Bias subtracted from recurrent gate logit (`larger = stickier cell fates`).
    pub epigenetic_gate_bias: f64,
}

impl V4ActionDecoding {
    /// Construct decoding constants from a validated `field-ecology-v4*` config.
    #[must_use]
    pub fn from_config(config: &ValidatedConfig) -> Self {
        let cfg = config.config();
        let dt = config.report().timestep.seconds_per_tick();
        let (valve_floor, gate_bias) = cfg
            .v4
            .as_ref()
            .map_or((0.05, 2.2), |v4| (v4.control.uptake_valve_floor, v4.epigenetics.gate_bias));
        Self {
            dt,
            max_emission_spend_rate: cfg.emission.maximum_fractional_rate_per_second,
            emission_gate_threshold: cfg.emission.gate_threshold,
            zero_direction_threshold: cfg.emission.direction_zero_threshold,
            max_birth_rate: cfg.reproduction.maximum_attempt_rate_per_second,
            min_child_fraction: cfg.reproduction.minimum_child_fraction,
            max_child_fraction: cfg.reproduction.maximum_child_fraction,
            uptake_valve_floor: valve_floor.clamp(0.0, 1.0),
            epigenetic_gate_bias: gate_bias,
        }
    }
}

/// Decoded closed-loop actions for one `field-ecology-v4` organism (`48` linear logits).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V4DecodedActions {
    /// Forward body-frame thrust command `[-1, 1]`.
    pub thrust_par: f64,
    /// Lateral body-frame strafe command `[-1, 1]`.
    pub thrust_perp: f64,
    /// Heading turn rate command `[-1, 1]`.
    pub turn_rate_norm: f64,
    /// Focal-adhesion substrate anchoring activation `[0, 1]`.
    pub anchor: f64,
    /// Signed morphogen sculpting commands `[-1, 1]` (`> 0` secrete, `< 0` clear in bidirectional mode).
    pub morphogen_cmd: [f64; V4_MORPHOGENS],
    /// Conserved emission gate activation `sigma(raw[12])`.
    pub emission_gate: f64,
    /// Conserved emission spend fraction via `expm1_neg` (`0.0` if closed or zero direction).
    pub emission_spend_fraction: f64,
    /// Unit 8D conserved emission direction, or `None` under `no-emission-no-charge`.
    pub emission_direction: Option<[f64; V4_MOMENTS]>,
    /// Active lysis & protease gate activation `sigma(raw[21])` in `[0, 1]`.
    pub lysis_gate: f64,
    /// Neural-directed 8D unit lytic targeting vector, or `None` if norm below threshold.
    pub lysis_direction: Option<[f64; V4_MOMENTS]>,
    /// Reproduction attempt probability `1 - exp(-lambda * dt)` via `expm1_neg`.
    pub birth_probability: f64,
    /// Child energy split fraction `beta in [beta_min, beta_max]`.
    pub child_energy_fraction: f64,
    /// Oriented budding angle offset in `[-pi, pi]`.
    pub budding_angle_offset: f64,
    /// Asymmetric epigenetic kick magnitude `[0, 1]`.
    pub asymmetric_epi_kick: f64,
    /// Uptake harvest valve `[uptake_valve_floor, 1.0]`.
    pub uptake_valve: f64,
    /// Cell-expressed tight-junction permeability sealing `[0, 1]`.
    pub tight_junction: f64,
    /// Metabolic immunity armor expression `[0, 1]`.
    pub immunity: f64,
    /// Recurrent epigenetic state targets `tanh(raw[37..45])`.
    pub h_target: [f32; V4_REC_LEN],
    /// Scalar GRU-style epigenetic update gate `sigma(raw[45] - gate_bias)`.
    pub h_gate: f32,
    /// Optional nutrient chemotaxis reflex gain `[-1, 1]`.
    pub nutrient_chemotaxis: f64,
    /// Optional morphogen chemotaxis reflex gain `[-1, 1]`.
    pub morphogen_chemotaxis: f64,
}

/// Decode the 48 linear controller outputs `raw[0..48]` into [`V4DecodedActions`].
///
/// # Errors
/// [`CoreError::LayoutMismatch`] if `raw.len() < V4_OUTPUT_LEN`, or
/// [`CoreError::NumericalInvalid`] on any nonfinite logit.
pub fn decode_v4_actions(
    raw: &[f32],
    decoding: &V4ActionDecoding,
) -> Result<V4DecodedActions, CoreError> {
    if raw.len() < V4_OUTPUT_LEN {
        return Err(CoreError::LayoutMismatch {
            buffer: "v4 raw action logits",
            detail: format!("expected at least {V4_OUTPUT_LEN} logits, got {}", raw.len()),
        });
    }
    for (i, &v) in raw[..V4_OUTPUT_LEN].iter().enumerate() {
        if !v.is_finite() {
            return Err(CoreError::NumericalInvalid {
                quantity: "v4 raw action logit",
                detail: format!("raw[{i}] is nonfinite ({v:?})"),
            });
        }
    }

    let tanh1 = |v: f32| tanh(f64::from(v)).unwrap_or_else(|| f64::from(v).signum());
    let sig1 = |v: f32| sigmoid(f64::from(v)).unwrap_or(if v >= 0.0 { 1.0 } else { 0.0 });

    let thrust_par = tanh1(raw[0]);
    let thrust_perp = tanh1(raw[1]);
    let turn_rate_norm = tanh1(raw[2]);
    let anchor = sig1(raw[3]);

    let mut morphogen_cmd = [0.0_f64; V4_MORPHOGENS];
    for k in 0..V4_MORPHOGENS {
        morphogen_cmd[k] = tanh1(raw[4 + k]);
    }

    let emission_gate = sig1(raw[12]);
    let mut emit_dir = [0.0_f64; V4_MOMENTS];
    let mut emit_sq = 0.0_f64;
    for k in 0..V4_MOMENTS {
        let dk = f64::from(raw[13 + k]);
        emit_dir[k] = dk;
        emit_sq += dk * dk;
    }
    let emit_norm = emit_sq.sqrt();
    let (emission_spend_fraction, emission_direction) =
        if emission_gate > decoding.emission_gate_threshold
            && emit_norm > decoding.zero_direction_threshold
        {
            let inv = 1.0 / emit_norm;
            for c in &mut emit_dir {
                *c *= inv;
            }
            let rate = decoding.max_emission_spend_rate * emission_gate;
            let frac = expm1_neg(rate * decoding.dt).unwrap_or(1.0).clamp(0.0, 1.0);
            (frac, Some(emit_dir))
        } else {
            (0.0, None)
        };

    let lysis_gate = sig1(raw[21]);
    let mut lyse_dir = [0.0_f64; V4_MOMENTS];
    let mut lyse_sq = 0.0_f64;
    for k in 0..V4_MOMENTS {
        let dk = f64::from(raw[22 + k]);
        lyse_dir[k] = dk;
        lyse_sq += dk * dk;
    }
    let lyse_norm = lyse_sq.sqrt();
    let lysis_direction = if lyse_norm > decoding.zero_direction_threshold {
        let inv = 1.0 / lyse_norm;
        for c in &mut lyse_dir {
            *c *= inv;
        }
        Some(lyse_dir)
    } else {
        None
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
    let asymmetric_epi_kick = sig1(raw[33]);
    let uptake_valve =
        decoding.uptake_valve_floor + (1.0 - decoding.uptake_valve_floor) * sig1(raw[34]);
    let tight_junction = sig1(raw[35]);
    let immunity = sig1(raw[36]);

    let mut h_target = [0.0_f32; V4_REC_LEN];
    for j in 0..V4_REC_LEN {
        h_target[j] = tanh1(raw[37 + j]) as f32;
    }
    let gate_arg = f64::from(raw[45]) - decoding.epigenetic_gate_bias;
    let h_gate = sigmoid(gate_arg).unwrap_or(if gate_arg >= 0.0 { 1.0 } else { 0.0 }) as f32;

    let nutrient_chemotaxis = tanh1(raw[46]);
    let morphogen_chemotaxis = tanh1(raw[47]);

    Ok(V4DecodedActions {
        thrust_par,
        thrust_perp,
        turn_rate_norm,
        anchor,
        morphogen_cmd,
        emission_gate,
        emission_spend_fraction,
        emission_direction,
        lysis_gate,
        lysis_direction,
        birth_probability,
        child_energy_fraction,
        budding_angle_offset,
        asymmetric_epi_kick,
        uptake_valve,
        tight_junction,
        immunity,
        h_target,
        h_gate,
        nutrient_chemotaxis,
        morphogen_chemotaxis,
    })
}

/// Compute the organism's active world-frame motor acceleration (radially clamped
/// to `max_accel`) from body-frame thrust, lateral strafe, and optional reflex assists.
#[must_use]
pub fn active_motor_acceleration_v4(
    heading: f64,
    obs: &V4Observation,
    actions: &V4DecodedActions,
    v4: &V4Config,
    max_accel: f64,
) -> [f64; 2] {
    let cos_t = heading.cos();
    let sin_t = heading.sin();

    // 1. Body-frame thrust + lateral strafe rotated to world frame
    let thrust_gain = v4.control.thrust_gain;
    let lat = actions.thrust_perp * v4.mechanics.lateral_thrust_ratio;
    let mut ax = thrust_gain * (actions.thrust_par * cos_t - lat * sin_t);
    let mut ay = thrust_gain * (actions.thrust_par * sin_t + lat * cos_t);

    // 2. Optional gated nutrient chemotaxis assist
    if v4.control.nutrient_chemotaxis_gain > 0.0 {
        let qg = v4.control.nutrient_chemotaxis_gain * actions.nutrient_chemotaxis;
        ax += qg * obs.grad_q_near[0];
        ay += qg * obs.grad_q_near[1];
    }

    // 3. Optional gated morphogen chemotaxis assist (signed sum over short/mid octaves 0..4)
    if v4.morphogens.enabled && v4.control.morphogen_chemotaxis_gain > 0.0 {
        let mg = v4.control.morphogen_chemotaxis_gain * actions.morphogen_chemotaxis;
        for k in 0..4 {
            // Weighted by each channel's signed sculpting polarity so organisms naturally track/repel their own signals
            let wk = mg * actions.morphogen_cmd[k];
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

/// Exact parameter-block layout for a `field-ecology-v4` 2-hidden-layer independent
/// controller (`128 -> H1 -> H2 -> 48` + `E_reg[8x8]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct V4BrainShape {
    /// Input width (`128`).
    pub input: usize,
    /// First hidden layer width `H1` (multiple of 4 in `8..=64`, default `48`).
    pub h1: usize,
    /// Second hidden layer width `H2` (multiple of 4 in `8..=64`, default `32`).
    pub h2: usize,
    /// Output width (`48`).
    pub output: usize,
    /// Offset of `b0[H1]`.
    pub b0_offset: usize,
    /// Offset of `W1[H2 x H1]`.
    pub w1_offset: usize,
    /// Offset of `b1[H2]`.
    pub b1_offset: usize,
    /// Offset of `W2[48 x H2]`.
    pub w2_offset: usize,
    /// Offset of `b2[48]`.
    pub b2_offset: usize,
    /// Offset of `E_reg[8 x 8 = 64]`.
    pub ereg_offset: usize,
    /// Total F16 parameters per organism (`(129*H1) + (H1+1)*H2 + 48*(H2+1) + 64`).
    pub total_params: usize,
}

impl V4BrainShape {
    /// Build a validated 2-layer brain shape (`128 -> h1 -> h2 -> 48` + `E_reg[8x8]`).
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] if `h1` or `h2` is not a multiple of 4 in `8..=64`.
    pub fn new(h1: u32, h2: u32) -> Result<Self, CoreError> {
        if !(8..=64).contains(&h1)
            || !h1.is_multiple_of(4)
            || !(8..=64).contains(&h2)
            || !h2.is_multiple_of(4)
        {
            return Err(CoreError::NumericalInvalid {
                quantity: "v4 brain hidden widths",
                detail: format!("H1={h1}, H2={h2} must be multiples of 4 in 8..=64"),
            });
        }
        let total_u64 = v4_brain_parameter_count(h1, h2)?;
        let total_params = usize::try_from(total_u64).map_err(|_| CoreError::Overflow {
            quantity: "v4 brain total params",
        })?;
        let input = V4_INPUT_LEN;
        let h1 = h1 as usize;
        let h2 = h2 as usize;
        let output = V4_OUTPUT_LEN;
        let b0_offset = h1 * input;
        let w1_offset = b0_offset + h1;
        let b1_offset = w1_offset + h2 * h1;
        let w2_offset = b1_offset + h2;
        let b2_offset = w2_offset + output * h2;
        let ereg_offset = b2_offset + output;
        debug_assert_eq!(ereg_offset + V4_EREG_LEN, total_params);
        Ok(Self {
            input,
            h1,
            h2,
            output,
            b0_offset,
            w1_offset,
            b1_offset,
            w2_offset,
            b2_offset,
            ereg_offset,
            total_params,
        })
    }

    /// Construct from a validated `field-ecology-v4*` config.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] if `controller.hidden_widths` is not `[H1, H2]`.
    pub fn from_config(config: &ValidatedConfig) -> Result<Self, CoreError> {
        let hw = &config.config().controller.hidden_widths;
        if hw.len() != 2 {
            return Err(CoreError::NumericalInvalid {
                quantity: "controller.hidden_widths",
                detail: format!("v4 requires [H1, H2], got {hw:?}"),
            });
        }
        Self::new(hw[0], hw[1])
    }

    /// Index of `W0[j, i]`.
    #[must_use]
    #[inline]
    pub const fn w0_index(self, j: usize, i: usize) -> usize {
        j * self.input + i
    }

    /// Index of `b0[j]`.
    #[must_use]
    #[inline]
    pub const fn b0_index(self, j: usize) -> usize {
        self.b0_offset + j
    }

    /// Index of `W1[k, j]`.
    #[must_use]
    #[inline]
    pub const fn w1_index(self, k: usize, j: usize) -> usize {
        self.w1_offset + k * self.h1 + j
    }

    /// Index of `b1[k]`.
    #[must_use]
    #[inline]
    pub const fn b1_index(self, k: usize) -> usize {
        self.b1_offset + k
    }

    /// Index of `W2[o, k]`.
    #[must_use]
    #[inline]
    pub const fn w2_index(self, o: usize, k: usize) -> usize {
        self.w2_offset + o * self.h2 + k
    }

    /// Index of `b2[o]`.
    #[must_use]
    #[inline]
    pub const fn b2_index(self, o: usize) -> usize {
        self.b2_offset + o
    }

    /// Index of `E_reg[c, j]` (`c in 0..8`, `j in 0..8`).
    #[must_use]
    #[inline]
    pub const fn ereg_index(self, c: usize, j: usize) -> usize {
        self.ereg_offset + c * V4_REC_LEN + j
    }
}

/// Evaluate one organism's independent 2-hidden-layer F16 brain (`128 -> H1 -> H2 -> 48`)
/// using bias-first ascending F32 accumulation (matching Metal & CUDA kernels to F32 ULP).
///
/// # Errors
/// [`CoreError::LayoutMismatch`] if `weights.len() != shape.total_params`.
pub fn evaluate_v4_brain_f16(
    shape: V4BrainShape,
    weights: &[F16],
    inputs: &[f32; V4_INPUT_LEN],
) -> Result<[f32; V4_OUTPUT_LEN], CoreError> {
    if weights.len() != shape.total_params {
        return Err(CoreError::LayoutMismatch {
            buffer: "v4 f16 weights",
            detail: format!("expected {}, got {}", shape.total_params, weights.len()),
        });
    }

    // Layer 1: z1[0..H1] = tanh(b0 + W0 * x)
    let mut z1 = [0.0_f32; 64];
    for j in 0..shape.h1 {
        let mut acc = weights[shape.b0_index(j)].to_f32();
        let row = j * shape.input;
        for (i, &xi) in inputs.iter().enumerate() {
            acc += weights[row + i].to_f32() * xi;
        }
        z1[j] = tanh(f64::from(acc)).unwrap_or_else(|| f64::from(acc).signum()) as f32;
    }

    // Layer 2: z2[0..H2] = tanh(b1 + W1 * z1)
    let mut z2 = [0.0_f32; 64];
    for k in 0..shape.h2 {
        let mut acc = weights[shape.b1_index(k)].to_f32();
        let row = shape.w1_offset + k * shape.h1;
        for (j, &zj) in z1.iter().take(shape.h1).enumerate() {
            acc += weights[row + j].to_f32() * zj;
        }
        z2[k] = tanh(f64::from(acc)).unwrap_or_else(|| f64::from(acc).signum()) as f32;
    }

    // Output layer (strictly LINEAR; sigmoid/tanh applied once in decoding):
    // raw[0..48] = b2 + W2 * z2
    let mut raw = [0.0_f32; V4_OUTPUT_LEN];
    for (o, out_val) in raw.iter_mut().enumerate() {
        let mut acc = weights[shape.b2_index(o)].to_f32();
        let row = shape.w2_offset + o * shape.h2;
        for (k, &zk) in z2.iter().take(shape.h2).enumerate() {
            acc += weights[row + k].to_f32() * zk;
        }
        *out_val = acc;
    }
    Ok(raw)
}

/// Update one organism's 8D recurrent epigenetic state `h` via GRU-like gated mixing:
/// `h_next[j] = (1 - g) * h_prev[j] + g * h_target[j]` clamped to `[-1, 1]`.
#[must_use]
#[inline]
pub fn update_v4_recurrent_state(
    prev: &[f32; V4_REC_LEN],
    h_target: &[f32; V4_REC_LEN],
    h_gate: f32,
) -> [f32; V4_REC_LEN] {
    let g = h_gate.clamp(0.0, 1.0);
    let keep = 1.0 - g;
    let mut next = [0.0_f32; V4_REC_LEN];
    for j in 0..V4_REC_LEN {
        let val = keep * prev[j] + g * h_target[j];
        next[j] = if val.is_finite() {
            val.clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
    next
}

/// Compute an organism's expressed 8D unit chemical affinity `a_eff` on `S^7`
/// from its heritable baseline `a_base`, its epigenetic regulatory matrix `E_reg[8x8]`
/// (stored at the tail of `weights_f16`), and its current recurrent state `h[0..8]`:
///
/// `a_eff = normalize(a_base + alpha_epi * (E_reg * h))`
///
/// When `metabolic_differentiation == false` or `alpha_epi <= 0.0` (Option B ablation),
/// returns `a_base` verbatim!
#[must_use]
pub fn compute_v4_expressed_affinity(
    a_base: &[f64; V4_MOMENTS],
    shape: V4BrainShape,
    weights: &[F16],
    h: &[f32; V4_REC_LEN],
    metabolic_differentiation: bool,
    alpha_epi: f64,
) -> [f64; V4_MOMENTS] {
    if !metabolic_differentiation || alpha_epi <= 0.0 || weights.len() < shape.total_params {
        return *a_base;
    }
    let mut v = *a_base;
    let mut norm_sq = 0.0_f64;
    for (c, vc) in v.iter_mut().enumerate() {
        let row = shape.ereg_offset + c * V4_REC_LEN;
        let mut delta = 0.0_f64;
        for (j, &hj) in h.iter().enumerate() {
            delta += f64::from(weights[row + j].to_f32()) * f64::from(hj);
        }
        *vc += alpha_epi * delta;
        norm_sq += (*vc) * (*vc);
    }
    let norm = norm_sq.sqrt();
    if norm > 1e-12 && norm.is_finite() {
        let inv = 1.0 / norm;
        for vc in &mut v {
            *vc *= inv;
        }
        v
    } else {
        *a_base
    }
}

/// Convenience default decoding helper for tests.
#[must_use]
pub fn default_v4_decoding_for_step(step: TimeStep) -> V4ActionDecoding {
    V4ActionDecoding {
        dt: step.seconds_per_tick(),
        max_emission_spend_rate: 1.0,
        emission_gate_threshold: 0.5,
        zero_direction_threshold: 1e-6,
        max_birth_rate: 1.0,
        min_child_fraction: 0.25,
        max_child_fraction: 0.65,
        uptake_valve_floor: 0.05,
        epigenetic_gate_bias: 2.2,
    }
}
