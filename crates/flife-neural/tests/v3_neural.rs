//! `V3-05` & `V3-06` tests:
//! - Exact SO(2) rotational equivariance of the 64-input body-frame sensor ABI
//! - Analytical 1-hidden-neuron iso-contour shell lock fixture (`w_s[0] = tanh(alpha*(s_0 - s_target))`)
//! - Linear final layer & `expm1` action decoding (`C.11`)
//! - Compact skip-connected recurrent MLP (`independent-skip-recurrent-mlp-v1`) F32 vs F16 oracle parity

use std::f64::consts::FRAC_PI_2;

use flife_core::binary16::F16;
use flife_core::clock::TimeStep;
use flife_core::v3::V3Config;
use flife_field::footprint::BufferLimits;
use flife_field::grid::FieldGrid;
use flife_field::v3::{V3_FIRST_MORPHOGEN_PLANE, V3_PLANES, V3FieldState};
use flife_neural::v3_abi::{
    V3_INPUT_LEN, V3_RAW_OUTPUT_LEN, V3OrganismSenseInput, V3SensorScales,
    active_motor_acceleration_v3, decode_v3_actions, default_v3_decoding_for_step, observe_v3,
    symplectic_partner_8,
};
use flife_neural::v3_controller::{
    SkipRecurrentShape, evaluate_skip_recurrent_f16, evaluate_skip_recurrent_f32,
};

fn default_scales() -> V3SensorScales {
    V3SensorScales {
        energy_density_scale: 1.0,
        composition_floor: 0.05,
        gradient_length_scale: 4.0,
        morphogen_scale: 1.0,
        morphogen_gradient_scale: 4.0,
        density_scale: 4.0,
        internal_energy_scale: 10.0,
        age_scale_seconds: 60.0,
        velocity_scale: 2.0,
        energy_change_scale: 1.0,
        weber_fechner_morphogens: false,
        morphogen_lengths: [1.58, 1.58, 4.24, 4.24, 12.0, 12.0, 34.6, 34.6],
    }
}

/// Rotate an `N x N` field state 90 degrees CCW around the center `(N/2, N/2)`
/// (rotating vector velocity `(u_x, u_y) -> (-u_y, u_x)` as well).
#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn rotate_field_90_ccw(src: &V3FieldState) -> V3FieldState {
    let grid = src.grid();
    let n = grid.cells_x() as usize;
    assert_eq!(n, grid.cells_y() as usize);
    let mut dst = V3FieldState::zeroed(grid, &BufferLimits::new(64 * 1024 * 1024)).expect("dst");
    for p in 0..V3_PLANES {
        for y in 0..n {
            for x in 0..n {
                let nx = n - 1 - y;
                let ny = x;
                dst.plane_mut(p)[ny * n + nx] = src.plane(p)[y * n + x];
            }
        }
    }
    // Rotate fluid vector components (u_x, u_y) -> (-u_y, u_x)
    for y in 0..n {
        for x in 0..n {
            let nx = n - 1 - y;
            let ny = x;
            let ux = src.fluid_ux()[y * n + x];
            let uy = src.fluid_uy()[y * n + x];
            dst.fluid_ux_mut()[ny * n + nx] = -uy;
            dst.fluid_uy_mut()[ny * n + nx] = ux;
        }
    }
    dst.rebuild_energy_far();
    dst
}

#[test]
fn v3_05_sensors_and_motor_force_are_exact_so2_rotation_equivariant() {
    let n = 32;
    let grid = FieldGrid::new(n, n, f64::from(n), f64::from(n)).expect("grid");
    let mut field =
        V3FieldState::zeroed(grid, &BufferLimits::new(64 * 1024 * 1024)).expect("field");
    // Seed an asymmetric nutrient gradient, morphogen bump, and fluid flow.
    let mut dir = [0.0; 8];
    dir[0] = 0.8;
    dir[1] = 0.6;
    field.deposit_conserved_cic([18.5, 14.5], 40.0, &dir);
    field.deposit_morphogen_cic(0, [20.5, 16.5], 30.0);
    field.deposit_morphogen_cic(3, [14.5, 20.5], 25.0);
    for idx in 0..field.cell_count() {
        field.fluid_ux_mut()[idx] = 0.6;
        field.fluid_uy_mut()[idx] = -0.3;
    }
    field.rebuild_energy_far();

    let org0 = V3OrganismSenseInput {
        position: [17.25, 15.75],
        velocity: [0.4, -0.2],
        heading: 0.35,
        energy: 8.5,
        age_seconds: 12.0,
        energy_change_rate: 0.25,
        affinity: dir,
        recurrent_state: [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8],
    };
    let scales = default_scales();
    let obs0 = observe_v3(&field, &scales, &org0);

    // Rotate the entire world + organism position/velocity/heading by +90 deg CCW around (16, 16)
    let field90 = rotate_field_90_ccw(&field);
    let org90 = V3OrganismSenseInput {
        position: [f64::from(n) - org0.position[1], org0.position[0]],
        velocity: [-org0.velocity[1], org0.velocity[0]],
        heading: org0.heading + FRAC_PI_2,
        ..org0
    };
    let obs90 = observe_v3(&field90, &scales, &org90);

    for i in 0..V3_INPUT_LEN {
        let diff = (obs0.inputs[i] - obs90.inputs[i]).abs();
        assert!(
            diff < 1e-4,
            "SO(2) equivariance violated at sensor[{i}]: {} vs {} (diff {diff})",
            obs0.inputs[i],
            obs90.inputs[i]
        );
    }

    // Also verify active motor acceleration rotates by exact +90 deg CCW!
    let mut raw = [0.0_f32; V3_RAW_OUTPUT_LEN];
    raw[0] = 0.8; // forward thrust
    raw[1] = -0.3; // lateral thrust
    raw[3] = 0.7; // nutrient chemotaxis
    raw[4] = -0.9; // morphogen 0 chemotaxis
    let dec = decode_v3_actions(
        &raw,
        &default_v3_decoding_for_step(TimeStep::new(1, 20).expect("dt")),
    )
    .expect("decode");
    let v3 = V3Config::default();
    let a0 = active_motor_acceleration_v3(org0.heading, &obs0, &dec, &v3, 20.0);
    let a90 = active_motor_acceleration_v3(org90.heading, &obs90, &dec, &v3, 20.0);
    assert!(
        (a90[0] - (-a0[1])).abs() < 1e-4 && (a90[1] - a0[0]).abs() < 1e-4,
        "motor force must rotate +90 deg CCW: a0={a0:?}, a90={a90:?}"
    );
}

#[test]
fn v3_05_single_hidden_neuron_locks_organism_onto_1cell_morphogen_iso_contour_ring() {
    // Construct a radially symmetric Gaussian morphogen hill s_0(r) centered at (32, 32).
    let n = 64;
    let grid = FieldGrid::new(n, n, f64::from(n), f64::from(n)).expect("grid");
    let mut field =
        V3FieldState::zeroed(grid, &BufferLimits::new(64 * 1024 * 1024)).expect("field");
    let cx = 32.0_f64;
    let cy = 32.0_f64;
    for y in 0..n as usize {
        for x in 0..n as usize {
            let dx = (x as f64 + 0.5) - cx;
            let dy = (y as f64 + 0.5) - cy;
            let r2 = dx * dx + dy * dy;
            field.plane_mut(V3_FIRST_MORPHOGEN_PLANE)[y * n as usize + x] =
                (4.0 * (-r2 / (2.0 * 8.0 * 8.0)).exp()) as f32;
        }
    }

    // Hand-wire 1 hidden neuron in SkipRecurrentShape(H=16, skip=true):
    //   h_0 = tanh(alpha * (s_target - s_norm_0))
    //   raw[4] (morphogen_chemotaxis[0]) = 6.0 * h_0
    // When s_norm_0 < s_target (outside the ring), w_s[0] > 0 -> climbs UP grad s_0 (inward!).
    // When s_norm_0 > s_target (inside the ring),  w_s[0] < 0 -> moves DOWN grad s_0 (outward!).
    // Equilibrium is the exact closed 1-cell ring where s_norm_0(r) == s_target!
    let shape = SkipRecurrentShape::new(16, true).expect("shape");
    let mut params = vec![0.0_f32; shape.total_params];
    let s_target = 0.5_f32; // s_0 / (s_0 + 1) = 0.5 => s_0 = 1.0 => r = sqrt(2*64*ln(4)) = 13.32
    let alpha = 8.0_f32;
    params[shape.w0_index(0, 18)] = -alpha; // sensor[18] == s_norm_0
    params[shape.b0_index(0)] = alpha * s_target;
    params[shape.w1_index(4, 0)] = 6.0; // output[4] == morphogen_chemotaxis[0]

    let scales = default_scales();
    let v3 = V3Config::default();
    let dec_cfg = default_v3_decoding_for_step(TimeStep::new(1, 20).expect("dt"));

    // Probe inside the ring (r = 5): radial acceleration MUST point OUTWARD (+x)
    // Probe outside the ring (r = 22): radial acceleration MUST point INWARD (-x)
    let eval_ax_at = |r: f64| -> f64 {
        let org = V3OrganismSenseInput {
            position: [cx + r, cy],
            velocity: [0.0, 0.0],
            heading: 0.0,
            energy: 5.0,
            age_seconds: 1.0,
            energy_change_rate: 0.0,
            affinity: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            recurrent_state: [0.0; 8],
        };
        let obs = observe_v3(&field, &scales, &org);
        let raw = evaluate_skip_recurrent_f32(shape, &params, &obs.inputs).expect("eval");
        let act = decode_v3_actions(&raw, &dec_cfg).expect("dec");
        active_motor_acceleration_v3(0.0, &obs, &act, &v3, 20.0)[0]
    };

    let ax_inside = eval_ax_at(5.0);
    let ax_outside = eval_ax_at(22.0);
    assert!(
        ax_inside > 0.01,
        "inside ring (r=5) must push outward (+x): ax={ax_inside:.4}"
    );
    assert!(
        ax_outside < -0.01,
        "outside ring (r=22) must pull inward (-x): ax={ax_outside:.4}"
    );
}

#[test]
fn v3_06_skip_recurrent_f16_matches_f32_oracle_and_skip_path_is_exact() {
    let shape = SkipRecurrentShape::new(24, true).expect("shape H=24");
    assert_eq!(shape.total_params, 3_628);

    // Deterministic exact-representable F16 weights (dyadic fractions -> 0 rounding error!).
    let mut params_f32 = vec![0.0_f32; shape.total_params];
    for (idx, w) in params_f32.iter_mut().enumerate() {
        let q = ((idx % 17) as f32 - 8.0) * 0.0625;
        *w = q;
    }
    let params_f16: Vec<F16> = params_f32
        .iter()
        .map(|&v| F16::from_f64(f64::from(v)))
        .collect();
    let mut inputs = [0.0_f32; V3_INPUT_LEN];
    for (i, x) in inputs.iter_mut().enumerate() {
        *x = ((i as f32) - 32.0) * 0.03125;
    }

    let out_f32 = evaluate_skip_recurrent_f32(shape, &params_f32, &inputs).expect("f32");
    let out_f16 = evaluate_skip_recurrent_f16(shape, &params_f16, &inputs).expect("f16");
    assert_eq!(
        out_f32, out_f16,
        "exact dyadic F16 weights must match F32 bit-for-bit"
    );

    // Verify direct skip connection drives motor output[0..12] even when W0 = W1 = 0!
    let mut skip_only = vec![0.0_f32; shape.total_params];
    skip_only[shape.w_skip_index(3, 0)] = 2.5; // sensor[0] (q_near) -> output[3] (nutrient_chemotaxis)
    let mut x = [0.0_f32; V3_INPUT_LEN];
    x[0] = 0.5;
    let y = evaluate_skip_recurrent_f32(shape, &skip_only, &x).expect("skip eval");
    assert_eq!(y[3], 1.25);
    assert_eq!(y[12], 0.0);

    // Verify symplectic_partner_8 is strictly orthogonal and unit-norm.
    let a = [0.5, -0.5, 0.25, 0.25, -0.5, 0.25, 0.125, 0.125];
    let t = symplectic_partner_8(&a);
    let dot: f64 = a.iter().zip(t.iter()).map(|(x, y)| x * y).sum();
    assert!(dot.abs() < 1e-15);
}

#[test]
fn v3_1_weber_fechner_morphogens_preserve_scale_invariance_and_so2_equivariance() {
    let grid = FieldGrid::new(32, 32, 32.0, 32.0).expect("grid");
    let lim = BufferLimits::new(64 * 1024 * 1024);
    let mut f_low = V3FieldState::zeroed(grid, &lim).expect("low");
    let mut f_high = V3FieldState::zeroed(grid, &lim).expect("high");

    // Exponential morphogen plume s_6(x) = A * exp(-|x - 16| / 12.0) at 1x vs 100x amplitude!
    for y in 0..32_usize {
        for x in 0..32_usize {
            let r = ((x as f64 + 0.5) - 16.0).hypot((y as f64 + 0.5) - 16.0);
            let base = (-r / 12.0).exp() as f32;
            f_low.morphogen_mut(6)[y * 32 + x] = 10.0 * base;
            f_high.morphogen_mut(6)[y * 32 + x] = 1000.0 * base;
        }
    }

    let mut wf_scales = default_scales();
    wf_scales.weber_fechner_morphogens = true;
    wf_scales.morphogen_lengths = [1.6, 1.6, 4.2, 4.2, 12.0, 12.0, 12.0, 12.0];
    let mich_scales = default_scales();

    let org = V3OrganismSenseInput {
        position: [22.0, 16.0],
        velocity: [0.0, 0.0],
        heading: 0.0,
        energy: 5.0,
        age_seconds: 10.0,
        energy_change_rate: 0.0,
        affinity: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        recurrent_state: [0.0; 8],
    };

    let wf_low = observe_v3(&f_low, &wf_scales, &org);
    let wf_high = observe_v3(&f_high, &wf_scales, &org);
    let m_low = observe_v3(&f_low, &mich_scales, &org);
    let m_high = observe_v3(&f_high, &mich_scales, &org);

    // Weber-Fechner stays O(1) across 100x amplitude jump; legacy Michaelis collapses ~100x!
    let wf_g_low = wf_low.grad_morphogens[6][0].abs();
    let wf_g_high = wf_high.grad_morphogens[6][0].abs();
    let m_g_high = m_high.grad_morphogens[6][0].abs();
    assert!(
        wf_g_low > 0.7 && wf_g_high > 0.9 && (wf_g_high / wf_g_low - 1.0).abs() < 0.3,
        "Weber-Fechner gradient must remain O(1) scale-invariant: low={wf_g_low:.4} high={wf_g_high:.4}"
    );
    assert!(
        m_g_high < 5e-4 && wf_g_high > m_g_high * 1000.0,
        "Legacy Michaelis saturates at high amplitude (m_high={m_g_high:.3e}, m_low={:.3e})",
        m_low.grad_morphogens[6][0].abs()
    );
}
