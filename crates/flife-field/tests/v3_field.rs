//! Known-answer and invariant tests for `field-ecology-v3` field mechanics:
//! - `V3-02`: 8-channel conserved carrier + 4-octave dissipative morphogens + two-pass uptake
//! - `V3-03`: Continuous ambient sunlight, static barriers (`open`/`border`/`grid`/`maze`),
//!   zero-flux Neumann conservation, and specular wall reflection
//! - `V3-04`: `O(N)` CIC steric pressure, 2D viscous fluid + Jacobi dipole vortex projection,
//!   and flux-conservative donor-cell upwind advection (Theorem D.1)

use flife_core::clock::{Tick, TimeStep};
use flife_core::v3::{
    V3AmbientConfig, V3Config, V3EnvironmentConfig, V3FluidConfig, V3PressureConfig,
};
use flife_field::footprint::BufferLimits;
use flife_field::grid::FieldGrid;
use flife_field::invariants::ConeTolerance;
use flife_field::v3::{
    V3_MOMENT_COUNT, V3FieldPair, V3FieldState, resolve_and_debit_v3_uptake,
    transport_v3_diffusion_and_decay,
};
use flife_field::v3_env::{
    apply_ambient_sunlight, build_environment_barriers, cell_of_position, snap_to_fluid_position,
    step_position_with_barriers,
};
use flife_field::v3_fluid::{
    V3FluidScratch, advect_v3_scalars_upwind, step_viscous_fluid,
    update_steric_density_and_pressure,
};

fn limits() -> BufferLimits {
    BufferLimits::new(256 * 1024 * 1024)
}

#[test]
fn v3_02_four_octave_morphogens_separate_scales_with_zero_conserved_leakage() {
    let grid = FieldGrid::new(64, 64, 64.0, 64.0).expect("grid");
    let mut pair = V3FieldPair::zeroed(grid, &limits()).expect("pair");
    let v3 = V3Config::default();
    let params = v3.morphogen_channel_params();
    let step = TimeStep::new(1, 20).expect("dt=0.05s");

    // Deposit an identical point impulse in the center of all 8 morphogen channels.
    let center = [32.5, 32.5];
    for ch in 0..8 {
        pair.current_mut().deposit_morphogen_cic(ch, center, 100.0);
    }
    assert_eq!(pair.current().conserved_energy_total(), 0.0);

    for _ in 0..30 {
        let (cur, next) = pair.split_mut();
        transport_v3_diffusion_and_decay(cur, next, 1.0, 0.0, true, &params, step).expect("step");
        pair.publish();
    }

    // Conserved energy must remain identically 0 (zero TK-01 leakage).
    assert_eq!(pair.current().conserved_energy_total(), 0.0);
    pair.current()
        .check_invariants(ConeTolerance::EXACT)
        .expect("invariants");

    // Measure RMS spatial spread of octave representatives (ch 0, 2, 4, 6).
    let rms_radius = |ch: usize| -> f64 {
        let plane = pair.current().morphogen(ch);
        let mut mass = 0.0_f64;
        let mut r2 = 0.0_f64;
        for y in 0..64 {
            for x in 0..64 {
                let v = f64::from(plane[y * 64 + x]);
                assert!(v >= 0.0 && v.is_finite());
                let dx = ((x as f64 + 0.5) - 32.5 + 32.0).rem_euclid(64.0) - 32.0;
                let dy = ((y as f64 + 0.5) - 32.5 + 32.0).rem_euclid(64.0) - 32.0;
                mass += v;
                r2 += v * (dx * dx + dy * dy);
            }
        }
        assert!(mass > 0.0);
        (r2 / mass).sqrt()
    };

    let r0 = rms_radius(0);
    let r1 = rms_radius(2);
    let r2 = rms_radius(4);
    let r3 = rms_radius(6);
    assert!(
        r0 < r1 && r1 < r2 && r2 < r3,
        "octave radii must increase strictly: r0={r0:.3}, r1={r1:.3}, r2={r2:.3}, r3={r3:.3}"
    );
}

#[test]
fn v3_02_opposite_moment_packets_cancel_moment_never_energy_and_preserve_cone() {
    let grid = FieldGrid::new(32, 32, 32.0, 32.0).expect("grid");
    let mut pair = V3FieldPair::zeroed(grid, &limits()).expect("pair");
    let params = V3Config::default().morphogen_channel_params();
    let step = TimeStep::new(1, 20).expect("dt");

    let mut pos_dir = [0.0_f64; V3_MOMENT_COUNT];
    pos_dir[0] = 1.0;
    let mut neg_dir = [0.0_f64; V3_MOMENT_COUNT];
    neg_dir[0] = -1.0;

    let c1 = pair
        .current_mut()
        .deposit_conserved_cic([15.5, 16.5], 50.0, &pos_dir);
    let c2 = pair
        .current_mut()
        .deposit_conserved_cic([16.5, 16.5], 50.0, &neg_dir);
    let initial_energy = c1 + c2;
    assert!((initial_energy - 100.0).abs() < 1e-4);

    let tol = ConeTolerance::new(1e-6, 1e-5).expect("tol");
    for _ in 0..40 {
        let (cur, next) = pair.split_mut();
        let report = transport_v3_diffusion_and_decay(cur, next, 4.0, 0.0, false, &params, step)
            .expect("transport");
        assert_eq!(report.conserved_decay_loss, 0.0);
        pair.publish();
        let summary = pair.current().check_invariants(tol).expect("cone holds");
        let rel_err = (summary.energy_total - initial_energy).abs() / initial_energy;
        assert!(rel_err < 1e-5, "energy drifted by rel_err={rel_err:.3e}");
    }

    // Opposite moments must have cancelled substantially while total energy stayed intact.
    let total_abs_m0: f64 = pair
        .current()
        .moment(0)
        .iter()
        .map(|&m| f64::from(m).abs())
        .sum();
    assert!(
        total_abs_m0 < 0.5 * initial_energy,
        "opposite moments should cancel under diffusion: |m0| sum = {total_abs_m0}"
    );
}

#[test]
fn v3_02_two_pass_contended_uptake_never_overspends_cell() {
    let grid = FieldGrid::new(16, 16, 16.0, 16.0).expect("grid");
    let mut obs = V3FieldState::zeroed(grid, &limits()).expect("obs");
    let mut dir = [0.0_f64; V3_MOMENT_COUNT];
    dir[3] = 1.0;
    let credited = obs.deposit_conserved_cic([8.5, 8.5], 10.0, &dir);
    let mut next = obs.clone();

    let positions = [[8.5, 8.5]; 10];
    let requested = [5.0; 10]; // Total demand 50.0 >> 10.0 available
    let mut scratch = Vec::new();
    let mut grants = Vec::new();
    let debited = resolve_and_debit_v3_uptake(
        &obs,
        &mut next,
        &positions,
        &requested,
        &mut scratch,
        &mut grants,
    );

    assert!((debited - credited).abs() < 1e-5);
    let granted_sum: f64 = grants.iter().map(|g| g.energy).sum();
    assert!((granted_sum - debited).abs() < 1e-10);
    // Every organism gets an equal share (~1.0) with unit moment along channel 3.
    for g in &grants {
        assert!((g.energy - 1.0).abs() < 1e-4);
        assert!((g.moments[3] - g.energy).abs() < 1e-4);
    }
    assert!(next.conserved_energy_total() < 1e-5);
    next.check_invariants(ConeTolerance::new(1e-6, 1e-5).expect("tol"))
        .expect("post-uptake invariants");
}

#[test]
fn v3_03_barriers_neumann_conservation_ambient_sunlight_and_wall_reflection() {
    let grid = FieldGrid::new(48, 48, 48.0, 48.0).expect("grid");
    let step = TimeStep::new(1, 20).expect("dt");
    let params = V3Config::default().morphogen_channel_params();
    let tol = ConeTolerance::new(1e-5, 1e-5).expect("tol");

    for layout in ["border", "grid", "maze"] {
        let mut pair = V3FieldPair::zeroed(grid, &limits()).expect("pair");
        let env = V3EnvironmentConfig {
            enabled: true,
            layout: layout.to_owned(),
            grid_cols: 4,
            grid_rows: 4,
            wall_thickness_cells: 2,
            slit_width_cells: 4,
            maze_braid_fraction: 0.25,
            wall_restitution: 0.5,
            gravity_x: 0.0,
            gravity_y: 0.0,
        };
        let solid = build_environment_barriers(pair.current_mut(), &env, 42).expect("barriers");
        assert!(solid > 0, "layout {layout} must generate solid wall cells");

        // Determinism check: rebuilding with same seed yields bit-identical mask.
        let mut check_copy = V3FieldState::zeroed(grid, &limits()).expect("copy");
        let solid2 = build_environment_barriers(&mut check_copy, &env, 42).expect("barriers 2");
        assert_eq!(solid, solid2);
        assert_eq!(pair.current().barrier(), check_copy.barrier());

        // Apply ambient sunlight (biome-mosaic) and verify exact energy credit & zero wall leakage.
        let ambient = V3AmbientConfig {
            enabled: true,
            power_per_area: 0.5,
            spatial_gradient_y: 0.3,
            wave_amplitude: 0.2,
            wave_period_seconds: 60.0,
            chemical_mode: "biome-mosaic".to_owned(),
            chemical_purity: 0.6,
            canopy_shading: 0.0,
        };
        let injected = apply_ambient_sunlight(pair.current_mut(), &ambient, Tick::ZERO, step);
        let e0 = pair.current().conserved_energy_total();
        assert!((injected - e0).abs() < 1e-9, "ambient ledger must be exact");
        pair.current().check_invariants(tol).expect("ambient cone");

        // Diffuse 60 ticks with zero decay: exact zero-flux Neumann conservation!
        for _ in 0..60 {
            let (cur, next) = pair.split_mut();
            transport_v3_diffusion_and_decay(cur, next, 3.0, 0.0, false, &params, step)
                .expect("neumann diffuse");
            pair.publish();
        }
        let summary = pair
            .current()
            .check_invariants(tol)
            .expect("post-diffusion invariants");
        let rel_err = (summary.energy_total - e0).abs() / e0;
        assert!(
            rel_err < 1e-4,
            "layout {layout} leaked energy across walls: rel_err={rel_err:.3e}"
        );

        // Specular wall reflection: launch an organism fast across the world; never enters a wall!
        let mut pos = snap_to_fluid_position(pair.current(), [24.0, 24.0]).expect("fluid pos");
        assert!(
            !pair
                .current()
                .is_solid(cell_of_position(pair.current(), pos))
        );
        let mut vel = [15.0, 11.0];
        let v0_sq = vel[0] * vel[0] + vel[1] * vel[1];
        for _ in 0..40 {
            let (np, nv) =
                step_position_with_barriers(pair.current(), pos, vel, 0.1, env.wall_restitution)
                    .expect("step");
            assert!(
                !pair
                    .current()
                    .is_solid(cell_of_position(pair.current(), np)),
                "organism entered solid wall in layout {layout} at {np:?}"
            );
            assert!(
                nv[0] * nv[0] + nv[1] * nv[1] <= v0_sq + 1e-9,
                "wall bounce must never inject kinetic energy"
            );
            pos = np;
            vel = nv;
        }
    }
}

#[test]
fn v3_04_steric_pressure_dipole_vortex_and_flux_conservative_upwind_advection() {
    let grid = FieldGrid::new(48, 48, 48.0, 48.0).expect("grid");
    let step = TimeStep::new(1, 20).expect("dt");
    let mut field = V3FieldState::zeroed(grid, &limits()).expect("field");
    let env = V3EnvironmentConfig {
        enabled: true,
        layout: "border".to_owned(),
        wall_thickness_cells: 2,
        ..V3EnvironmentConfig::default()
    };
    build_environment_barriers(&mut field, &env, 7).expect("border");

    // 1. O(N) CIC steric pressure: cluster 20 organisms at (24.5, 24.5)
    let cluster = vec![[24.5, 24.5]; 20];
    let pressure_cfg = V3PressureConfig::default();
    update_steric_density_and_pressure(&mut field, &cluster, &pressure_cfg);
    let (p_center, _, _) = field.sample_slice_with_grad(field.pressure(), [24.5, 24.5]);
    let (_, dp_dx_right, _) = field.sample_slice_with_grad(field.pressure(), [25.2, 24.5]);
    assert!(
        p_center > 0.0,
        "dense cluster must generate positive steric pressure"
    );
    assert!(
        dp_dx_right < 0.0,
        "pressure must slope down to the right so -grad P pushes outward: dp_dx={dp_dx_right}"
    );

    // 2. Dipole vortex generation under Jacobi divergence projection
    let mut scratch = V3FluidScratch::new(field.cell_count());
    let fluid_no_proj = V3FluidConfig {
        projection_sweeps: 0,
        ..V3FluidConfig::default()
    };
    let fluid_with_proj = V3FluidConfig {
        projection_sweeps: 8,
        viscosity: 0.25,
        friction_per_second: 0.05,
        ..V3FluidConfig::default()
    };

    // Compare divergence with vs without Jacobi projection on the exact same thrust jet.
    let mut field_raw = field.clone();
    scratch.clear_impulses();
    scratch.deposit_reaction_impulse(&field_raw, [24.5, 24.5], [4.0, 0.0]);
    let rep_raw =
        step_viscous_fluid(&mut field_raw, &fluid_no_proj, step, &mut scratch).expect("raw fluid");

    scratch.clear_impulses();
    scratch.deposit_reaction_impulse(&field, [24.5, 24.5], [4.0, 0.0]);
    let rep_proj = step_viscous_fluid(&mut field, &fluid_with_proj, step, &mut scratch)
        .expect("projected fluid");

    assert!(
        rep_proj.rms_divergence < rep_raw.rms_divergence * 0.25,
        "MAC Red-Black projection must cut RMS divergence dramatically: raw={:.4e} vs proj={:.4e}",
        rep_raw.rms_divergence,
        rep_proj.rms_divergence
    );
    assert!(
        rep_proj.rms_vorticity > 0.01,
        "projected jet must spin up swirling vorticity: rms_vort={:.4e}",
        rep_proj.rms_vorticity
    );
    // Counter-rotating dipole lobes above and below the eastward jet:
    let (vort_north, _, _) = field.sample_slice_with_grad(field.vorticity(), [24.5, 26.0]);
    let (vort_south, _, _) = field.sample_slice_with_grad(field.vorticity(), [24.5, 23.0]);
    assert!(
        vort_north * vort_south < 0.0,
        "jet must create counter-rotating vortex dipole: north={vort_north:.4}, south={vort_south:.4}"
    );

    // 3. Flux-conservative donor-cell upwind advection of (e, m) + morphogen s_0
    let mut dir = [0.0_f64; V3_MOMENT_COUNT];
    dir[1] = 0.6;
    dir[2] = 0.8; // unit norm
    let e_init = field.deposit_conserved_cic([24.5, 24.5], 80.0, &dir);
    field.deposit_morphogen_cic(0, [24.5, 24.5], 50.0);

    let tol = ConeTolerance::new(1e-5, 1e-5).expect("tol");
    let mut total_substeps = 0_u32;
    for _ in 0..30 {
        total_substeps +=
            advect_v3_scalars_upwind(&mut field, &fluid_with_proj, step, &mut scratch);
        let summary = field
            .check_invariants(tol)
            .expect("upwind preserves INV-01/02");
        let rel_err = (summary.energy_total - e_init).abs() / e_init;
        assert!(
            rel_err < 1e-5,
            "upwind advection must conserve energy strictly: rel_err={rel_err:.3e}"
        );
    }
    assert!(total_substeps >= 30);

    // Verify center of mass moved eastward along the jet!
    let mut cx_num = 0.0_f64;
    let mut c_den = 0.0_f64;
    for y in 0..48 {
        for x in 0..48 {
            let e = f64::from(field.energy()[y * 48 + x]);
            cx_num += e * (x as f64 + 0.5);
            c_den += e;
        }
    }
    let com_x = cx_num / c_den;
    assert!(
        com_x > 25.0,
        "energy packet should advect eastward with jet: com_x={com_x:.3}"
    );
}

#[test]
fn v3_1_tight_junctions_seal_compartment_and_beer_lambert_shading_conserves_source_power() {
    let grid = FieldGrid::new(32, 32, 32.0, 32.0).expect("grid");
    let step = TimeStep::new(1, 16).expect("step");
    let tol = ConeTolerance::new(1e-5, 1e-5).expect("tol");
    let params = [(1.0, 0.0); flife_field::v3::V3_MORPHOGEN_COUNT];

    let mut sealed = V3FieldPair::zeroed(grid, &limits()).expect("sealed");
    let mut open = V3FieldPair::zeroed(grid, &limits()).expect("open");

    // Seed a 1-cell-thick dense ring of organisms (rho = 12) around center (16, 16), radius 5
    for y in 0..32_usize {
        for x in 0..32_usize {
            let r = ((x as f64 - 16.0).hypot(y as f64 - 16.0) - 5.0).abs();
            if r < 0.75 {
                sealed.current_mut().density_mut()[y * 32 + x] = 12.0;
            }
        }
    }
    let dir = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let e0 = sealed
        .current_mut()
        .deposit_conserved_cic([16.5, 16.5], 50.0, &dir);
    let _ = open
        .current_mut()
        .deposit_conserved_cic([16.5, 16.5], 50.0, &dir);

    for _ in 0..40 {
        let rho_ring = sealed.current().density().to_vec();
        {
            let (cur, next) = sealed.split_mut();
            next.density_mut().copy_from_slice(&rho_ring);
            flife_field::v3::transport_v3_diffusion_and_decay_with_tj(
                cur, next, 4.0, 0.0, 2.0, false, &params, step,
            )
            .expect("tj diffuse");
        }
        sealed.publish();
        {
            let (cur, next) = open.split_mut();
            transport_v3_diffusion_and_decay(cur, next, 4.0, 0.0, false, &params, step)
                .expect("open diffuse");
        }
        open.publish();
    }

    let s_sum = sealed
        .current()
        .check_invariants(tol)
        .expect("sealed INV-01/02");
    let rel_err = (s_sum.energy_total - e0).abs() / e0;
    assert!(
        rel_err < 1e-4,
        "tight-junction diffusion must conserve global energy: rel={rel_err:.3e}"
    );

    let e_in_sealed = sealed.current().energy()[16 * 32 + 16];
    let e_in_open = open.current().energy()[16 * 32 + 16];
    assert!(
        e_in_sealed > e_in_open * 1.4,
        "dense ring with tight junctions must seal interior nutrient: sealed={e_in_sealed} vs open={e_in_open}"
    );

    // Beer-Lambert canopy self-shading: dense cell receives exp(-1.0 * 4.0) of empty cell's light!
    let mut shaded = V3FieldState::zeroed(grid, &limits()).expect("shaded");
    shaded.density_mut()[0] = 0.0;
    shaded.density_mut()[1] = 4.0;
    let amb = V3AmbientConfig {
        enabled: true,
        power_per_area: 1.0,
        spatial_gradient_y: 0.0,
        wave_amplitude: 0.0,
        wave_period_seconds: 60.0,
        chemical_mode: "uniform-axis".to_owned(),
        chemical_purity: 0.9,
        canopy_shading: 1.0,
    };
    let inj = apply_ambient_sunlight(&mut shaded, &amb, Tick::ZERO, step);
    let tot = shaded.conserved_energy_total();
    assert!(
        (inj - tot).abs() < 1e-6,
        "shaded ambient ledger must remain exact"
    );
    let ratio = shaded.energy()[1] / shaded.energy()[0];
    let expected = (-4.0_f32).exp();
    assert!(
        (ratio - expected).abs() < 1e-4,
        "Beer-Lambert canopy shading ratio={ratio:.5} expected={expected:.5}"
    );
}
