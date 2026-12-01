//! `V4-03` tests: 128-input SO(2)-equivariant geometric spatial retina
//! (exact rotation equivariance across all 8 ring probes, `z_front`, radial
//! morphogen Laplacians, and far-ring octaves), Option B `pinhole` ablation,
//! 48-output linear action decoding, 2-hidden-layer independent F16 brain vs
//! independent F64 oracle, and clonal epigenetic `E_reg` affinity regulation.

use std::f64::consts::FRAC_PI_2;

use flife_core::binary16::F16;
use flife_core::clock::TimeStep;
use flife_field::footprint::BufferLimits;
use flife_field::grid::FieldGrid;
use flife_field::v4::{V4_ENERGY_PLANE, V4_FIRST_MOMENT_PLANE, V4_FIRST_MORPHOGEN_PLANE, V4FieldState};
use flife_neural::v4_abi::{
    V4_INPUT_LEN, V4_OUTPUT_LEN, V4BrainShape, V4OrganismSenseInput, V4SensorScales,
    compute_v4_expressed_affinity, decode_v4_actions, default_v4_decoding_for_step,
    evaluate_v4_brain_f16, observe_v4, update_v4_recurrent_state,
};

fn make_scales(geometric: bool) -> V4SensorScales {
    V4SensorScales {
        geometric_retina: geometric,
        inner_radius: 2.0,
        outer_radius: 6.0,
        energy_scale: 1.0,
        composition_floor: 0.05,
        gradient_length_scale: 3.0,
        morphogen_scale: 1.0,
        morphogen_gradient_scale: 4.0,
        density_scale: 2.5,
        pressure_scale: 4.0,
        protease_scale: 1.0,
        internal_energy_scale: 5.0,
        age_scale_seconds: 30.0,
        velocity_scale: 4.0,
        energy_change_scale: 1.0,
        morphogen_lengths: [1.5, 1.5, 3.8, 3.8, 12.0, 12.0, 33.0, 33.0],
    }
}

#[test]
fn geometric_retina_is_exact_so2_rotation_equivariant_under_90_degree_world_rotation() {
    // Rotate BOTH the entire 32x32 field by +90 deg around the grid center AND the
    // organism's heading & velocity by +90 deg: EVERY SINGLE ONE of the 128 retina
    // inputs MUST match cleanly!
    let n = 32_usize;
    let grid = FieldGrid::new(n as u32, n as u32, n as f64, n as f64).expect("grid");
    let limits = BufferLimits::new(128 * 1024 * 1024);
    let mut f0 = V4FieldState::zeroed(grid, &limits).expect("f0");
    let mut f90 = V4FieldState::zeroed(grid, &limits).expect("f90");

    // Populate asymmetric multi-channel features around center (16.0, 16.0)
    // Cell center of (x, y) is (x + 0.5, y + 0.5). Rotating +90 deg CCW around (16.0, 16.0):
    // (x + 0.5 - 16, y + 0.5 - 16) -> (-(y + 0.5 - 16), x + 0.5 - 16)
    // => x' = 31 - y, y' = x!
    for y in 0..n {
        for x in 0..n {
            let dx = (x as f64 + 0.5) - 16.0;
            let dy = (y as f64 + 0.5) - 16.0;
            let r2 = dx * dx + dy * dy;
            let e = (0.5 + 3.0 * (-((dx - 2.0).powi(2) + (dy - 1.0).powi(2)) / 6.0).exp()
                + 1.5 * (-((dx + 5.0).powi(2) + (dy + 3.0).powi(2)) / 10.0).exp()) as f32;
            let idx0 = y * n + x;
            let idx90 = x * n + (n - 1 - y);

            f0.plane_mut(V4_ENERGY_PLANE)[idx0] = e;
            f90.plane_mut(V4_ENERGY_PLANE)[idx90] = e;
            for k in 0..8 {
                let mk = e * (0.25 * ((dx * 0.3 + k as f64).sin() * (-r2 / 90.0).exp())) as f32;
                f0.plane_mut(V4_FIRST_MOMENT_PLANE + k)[idx0] = mk;
                f90.plane_mut(V4_FIRST_MOMENT_PLANE + k)[idx90] = mk;
                let sk = (0.2 + 2.0 * (-((dx - 1.5 - 0.3 * k as f64).powi(2) + (dy + 2.0).powi(2)) / 8.0).exp()) as f32;
                f0.plane_mut(V4_FIRST_MORPHOGEN_PLANE + k)[idx0] = sk;
                f90.plane_mut(V4_FIRST_MORPHOGEN_PLANE + k)[idx90] = sk;
            }
            let prot = (1.8 * (-((dx - 2.0).powi(2) + dy * dy) / 5.0).exp()) as f32;
            f0.protease_mut()[idx0] = prot;
            f90.protease_mut()[idx90] = prot;
            let rho = (2.2 * (-((dx + 2.0).powi(2) + (dy - 4.0).powi(2)) / 7.0).exp()) as f32;
            f0.density_mut()[idx0] = rho;
            f90.density_mut()[idx90] = rho;
            let pres = (rho * rho) as f32;
            f0.pressure_mut()[idx0] = pres;
            f90.pressure_mut()[idx90] = pres;
            // Fluid velocity vector rotates: (ux', uy') = (-uy, ux)
            let ux = (0.6 * (-r2 / 40.0).exp()) as f32;
            let uy = (-0.4 * (-r2 / 30.0).exp()) as f32;
            f0.fluid_ux_mut()[idx0] = ux;
            f0.fluid_uy_mut()[idx0] = uy;
            f90.fluid_ux_mut()[idx90] = -uy;
            f90.fluid_uy_mut()[idx90] = ux;
        }
    }
    f0.rebuild_energy_far();
    f90.rebuild_energy_far();

    let org0 = V4OrganismSenseInput {
        position: [16.0, 16.0],
        velocity: [1.2, -0.7],
        heading: 0.35,
        energy: 4.5,
        age_seconds: 12.0,
        energy_change_rate: 0.25,
        expressed_affinity: [0.5, -0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
        recurrent_state: [0.2, -0.3, 0.4, -0.1, 0.0, 0.5, -0.6, 0.1],
        prev_anchor: 0.4,
        prev_immunity: 0.7,
    };
    let org90 = V4OrganismSenseInput {
        position: [16.0, 16.0],
        velocity: [0.7, 1.2], // +90 deg CCW rotated velocity
        heading: 0.35 + FRAC_PI_2,
        ..org0
    };

    let obs0 = observe_v4(&f0, &make_scales(true), &org0, None);
    let obs90 = observe_v4(&f90, &make_scales(true), &org90, None);

    for i in 0..V4_INPUT_LEN {
        assert!(
            (obs0.inputs[i] - obs90.inputs[i]).abs() < 1e-4,
            "SO(2) equivariance mismatch at retina lane {i}: {} vs {}",
            obs0.inputs[i],
            obs90.inputs[i]
        );
    }

    // Confirm geometric retina actually populates front composition [32..40], ring probes [48..72],
    // Laplacians (75, 79, ...), and outer octaves [104..120], whereas `pinhole` zeroes all of them!
    let pinhole = observe_v4(&f0, &make_scales(false), &org0, None);
    let geom_ring_energy: f32 = obs0.inputs[48..72].iter().map(|v| v.abs()).sum();
    let pin_ring_energy: f32 = pinhole.inputs[48..72].iter().map(|v| v.abs()).sum();
    assert!(geom_ring_energy > 1.0, "geometric retina must sense ring probes");
    assert_eq!(pin_ring_energy, 0.0, "pinhole ablation must zero ring probes");
    assert!(pinhole.inputs[32..40].iter().all(|&v| v == 0.0));
    assert!(pinhole.inputs[104..120].iter().all(|&v| v == 0.0));
}

#[test]
fn two_layer_f16_brain_matches_independent_f64_oracle_and_ereg_regulates_expressed_chemistry() {
    let shape = V4BrainShape::new(16, 12).expect("shape");
    let mut weights = vec![F16::ZERO; shape.total_params];
    for (idx, w) in weights.iter_mut().enumerate() {
        let raw = (((idx * 37 + 11) % 97) as f64 - 48.0) * 0.015;
        *w = F16::from_f64(raw);
    }
    let mut inputs = [0.0_f32; V4_INPUT_LEN];
    for (i, x) in inputs.iter_mut().enumerate() {
        *x = (((i * 19 + 5) % 41) as f32 - 20.0) * 0.04;
    }

    let actual = evaluate_v4_brain_f16(shape, &weights, &inputs).expect("eval");

    // Independent F64 reference oracle
    let mut z1 = vec![0.0_f64; shape.h1];
    for j in 0..shape.h1 {
        let mut s = f64::from(weights[shape.b0_index(j)].to_f32());
        for i in 0..V4_INPUT_LEN {
            s += f64::from(weights[shape.w0_index(j, i)].to_f32()) * f64::from(inputs[i]);
        }
        z1[j] = s.tanh();
    }
    let mut z2 = vec![0.0_f64; shape.h2];
    for k in 0..shape.h2 {
        let mut s = f64::from(weights[shape.b1_index(k)].to_f32());
        for j in 0..shape.h1 {
            s += f64::from(weights[shape.w1_index(k, j)].to_f32()) * z1[j];
        }
        z2[k] = s.tanh();
    }
    for o in 0..V4_OUTPUT_LEN {
        let mut s = f64::from(weights[shape.b2_index(o)].to_f32());
        for k in 0..shape.h2 {
            s += f64::from(weights[shape.w2_index(o, k)].to_f32()) * z2[k];
        }
        assert!(
            (f64::from(actual[o]) - s).abs() < 1e-4,
            "2-layer output {o} mismatch: {} vs {s}",
            actual[o]
        );
    }

    // Action decoder respects linear output layer & valid bounds
    let dec = default_v4_decoding_for_step(TimeStep::new(1, 32).expect("dt"));
    let acts = decode_v4_actions(&actual, &dec).expect("decode");
    assert!((-1.0..=1.0).contains(&acts.thrust_par));
    assert!((0.0..=1.0).contains(&acts.anchor));
    assert!((0.0..=1.0).contains(&acts.immunity));
    assert!((0.0..=1.0).contains(&acts.tight_junction));

    // Epigenetic regulation shifts a_eff on S^7 when enabled, and stays strictly static when disabled!
    let a_base = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let h_a = [1.0, -0.8, 0.6, -0.4, 0.5, -0.7, 0.9, -0.2];
    let h_b = [-1.0, 0.8, -0.6, 0.4, -0.5, 0.7, -0.9, 0.2];
    let a_static = compute_v4_expressed_affinity(&a_base, shape, &weights, &h_a, false, 0.85);
    assert_eq!(a_static, a_base);

    let a_tissue_a = compute_v4_expressed_affinity(&a_base, shape, &weights, &h_a, true, 0.85);
    let a_tissue_b = compute_v4_expressed_affinity(&a_base, shape, &weights, &h_b, true, 0.85);
    let norm_a = a_tissue_a.iter().map(|v| v * v).sum::<f64>().sqrt();
    let norm_b = a_tissue_b.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!((norm_a - 1.0).abs() < 1e-12);
    assert!((norm_b - 1.0).abs() < 1e-12);
    let diff: f64 = a_tissue_a
        .iter()
        .zip(a_tissue_b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(
        diff > 0.05,
        "distinct epigenetic states h_a vs h_b with same clonal genome must differentiate expressed chemistry"
    );

    // GRU recurrent update stays bounded in [-1, 1]
    let h_next = update_v4_recurrent_state(&h_a, &acts.h_target, acts.h_gate);
    assert!(h_next.iter().all(|&v| v.is_finite() && (-1.0..=1.0).contains(&v)));
}
