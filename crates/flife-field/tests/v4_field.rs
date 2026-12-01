//! `V4-02` tests: 24-plane `V4FieldState`, 2x C1 quadratic B-spline (TSC)
//! subgrid pure-field (`INV-08`) sterics (zero self-force, Newton's 3rd law,
//! sub-cell overlap repulsion), selective tight-junction permeability sealing,
//! order-independent two-pass enzymatic morphogen clearing, protease diffusion
//! and decay, and exact `INV-01`/`INV-02`/`INV-03` conservation.

use flife_core::clock::{Tick, TimeStep};
use flife_core::v4::{V4AmbientConfig, V4EnvironmentConfig, V4FluidConfig, V4StericsConfig};
use flife_field::footprint::BufferLimits;
use flife_field::grid::FieldGrid;
use flife_field::invariants::ConeTolerance;
use flife_field::v4::{
    V4_MORPHOGEN_COUNT, V4FieldPair, V4FieldState, V4FluidScratch, V4MorphogenClearingBuffer,
    advect_v4_scalars_upwind, apply_v4_ambient_sunlight, build_v4_environment_barriers,
    resolve_and_debit_v4_uptake, step_v4_viscous_fluid, transport_v4_diffusion_and_decay,
    update_v4_sterics_and_densities,
};

fn test_limits() -> BufferLimits {
    BufferLimits::new(128 * 1024 * 1024)
}

#[test]
fn subgrid_tsc_sterics_has_zero_self_force_and_repels_subcell_overlaps_symmetrically() {
    let grid = FieldGrid::new(32, 32, 32.0, 32.0).expect("grid");
    let mut field = V4FieldState::zeroed(grid, &test_limits()).expect("v4 field");
    let cfg = V4StericsConfig::default(); // subgrid-field, rest_density = 0.62 > 0.5625

    // 1. Single isolated organism at any sub-cell offset MUST experience IDENTICALLY ZERO self-force.
    for pos in [
        [10.0, 10.0],
        [10.13, 10.27],
        [10.25, 10.25],
        [10.49, 10.71],
        [15.83, 21.19],
    ] {
        update_v4_sterics_and_densities(&mut field, &[pos], &[1.0], &cfg);
        let grad = field.sample_subgrid_steric_gradient(pos, &cfg);
        assert_eq!(
            grad, [0.0, 0.0],
            "isolated organism at {pos:?} must have zero self-pressure force"
        );
    }

    // 2. Two organisms separated by 0.65 world units (< 2 * r_cell = 0.90) MUST push directly apart:
    //    - Symmetric placement around a subgrid plane gives exact mirror antisymmetry (g0 + g1 == 0).
    //    - Arbitrary asymmetric sub-cell placement also gives strong opposing repulsion with zero y-drift.
    let s0 = [15.675, 16.0];
    let s1 = [16.325, 16.0];
    update_v4_sterics_and_densities(&mut field, &[s0, s1], &[1.0, 1.0], &cfg);
    let gs0 = field.sample_subgrid_steric_gradient(s0, &cfg);
    let gs1 = field.sample_subgrid_steric_gradient(s1, &cfg);
    assert!(gs0[0] > 0.5 && gs1[0] < -0.5, "symmetric pair must strongly repel: {gs0:?} {gs1:?}");
    assert!(
        (gs0[0] + gs1[0]).abs() < 1e-5,
        "symmetric subgrid pair must satisfy exact mirror antisymmetry: gs0={gs0:?} gs1={gs1:?}"
    );
    assert!(gs0[1].abs() < 1e-6 && gs1[1].abs() < 1e-6);

    let p0 = [16.0, 16.0];
    let p1 = [16.65, 16.0];
    update_v4_sterics_and_densities(&mut field, &[p0, p1], &[1.0, 1.0], &cfg);
    let g0 = field.sample_subgrid_steric_gradient(p0, &cfg);
    let g1 = field.sample_subgrid_steric_gradient(p1, &cfg);
    assert!(
        g0[0] > 0.5 && g1[0] < -0.5,
        "asymmetric sub-cell pair must strongly repel in opposite directions: g0={g0:?} g1={g1:?}"
    );
    assert!(g0[1].abs() < 1e-6 && g1[1].abs() < 1e-6);

    // 3. Well-separated organisms (distance 2.5 world units) feel zero steric force.
    let far0 = [12.0, 12.0];
    let far1 = [14.5, 12.0];
    update_v4_sterics_and_densities(&mut field, &[far0, far1], &[1.0, 1.0], &cfg);
    assert_eq!(field.sample_subgrid_steric_gradient(far0, &cfg), [0.0, 0.0]);
    assert_eq!(field.sample_subgrid_steric_gradient(far1, &cfg), [0.0, 0.0]);
}

#[test]
fn bidirectional_morphogen_clearing_is_nonnegative_and_strictly_order_independent() {
    let grid = FieldGrid::new(16, 16, 16.0, 16.0).expect("grid");
    let mut field_a = V4FieldState::zeroed(grid, &test_limits()).expect("field a");
    field_a.deposit_morphogen_cic(3, [8.3, 8.4], 10.0);
    let field_b_init = field_a.clone();
    let mut field_b = field_b_init;

    let clearers = [
        ([8.2, 8.3], 1.5_f64),
        ([8.5, 8.6], 3.2_f64),
        ([8.1, 8.7], 8.0_f64), // huge clearing rate still stays strictly >= 0!
    ];

    let mut buf_a = V4MorphogenClearingBuffer::new(field_a.cell_count());
    for &(pos, eff) in &clearers {
        buf_a.accumulate_cic(&field_a, 3, pos, eff);
    }
    buf_a.apply_to_field(&mut field_a);

    let mut buf_b = V4MorphogenClearingBuffer::new(field_b.cell_count());
    for &(pos, eff) in clearers.iter().rev() {
        buf_b.accumulate_cic(&field_b, 3, pos, eff);
    }
    buf_b.apply_to_field(&mut field_b);

    let mut sum_after = 0.0_f64;
    for idx in 0..field_a.cell_count() {
        let va = field_a.morphogen(3)[idx];
        let vb = field_b.morphogen(3)[idx];
        assert!(va >= 0.0 && va.is_finite());
        assert!(
            (va - vb).abs() < 1e-6,
            "two-pass enzymatic clearing must be order-independent: {va} vs {vb}"
        );
        sum_after += f64::from(va);
    }
    assert!(
        sum_after > 0.0 && sum_after < 5.0,
        "clearing should strongly carve down morphogen mass without going negative: {sum_after}"
    );
}

#[test]
fn selective_tight_junctions_seal_conserved_diffusion_while_protease_and_morphogens_diffuse() {
    let grid = FieldGrid::new(16, 16, 16.0, 16.0).expect("grid");
    let step = TimeStep::new(1, 32).expect("dt");
    let morph_params = [(2.0, 0.5); V4_MORPHOGEN_COUNT];

    let mut pair_open = V4FieldPair::zeroed(grid, &test_limits()).expect("open pair");
    let mut pair_sealed = V4FieldPair::zeroed(grid, &test_limits()).expect("sealed pair");

    // Place a localized conserved energy spike + protease spike at (8.5, 8.5)
    let dir = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    pair_open
        .current_mut()
        .deposit_conserved_cic([8.5, 8.5], 20.0, &dir);
    pair_open.current_mut().deposit_protease_cic([8.5, 8.5], 5.0);
    *pair_sealed.current_mut() = pair_open.current().clone();

    let sterics_cfg = V4StericsConfig::default();
    let ring_pos = [[8.5, 8.5], [9.5, 8.5], [7.5, 8.5], [8.5, 9.5], [8.5, 7.5]];
    // Open: tj_expression = 0.0 everywhere -> full permeability
    // Sealed: tj_expression = 1.0 around spike -> high tight-junction resistance
    {
        let (cur, next) = pair_open.split_mut();
        update_v4_sterics_and_densities(next, &ring_pos, &[0.0; 5], &sterics_cfg);
        transport_v4_diffusion_and_decay(
            cur,
            next,
            8.0,
            0.0,
            8.0,
            true,
            &morph_params,
            true,
            1.6,
            2.5,
            step,
        )
        .expect("transport open");
    }
    pair_open.publish();

    {
        let (cur, next) = pair_sealed.split_mut();
        update_v4_sterics_and_densities(next, &ring_pos, &[1.0; 5], &sterics_cfg);
        transport_v4_diffusion_and_decay(
            cur,
            next,
            8.0,
            0.0,
            8.0,
            true,
            &morph_params,
            true,
            1.6,
            2.5,
            step,
        )
        .expect("transport sealed");
    }
    pair_sealed.publish();

    let center_idx = 8 * 16 + 8;
    let e_open_center = pair_open.current().energy()[center_idx];
    let e_sealed_center = pair_sealed.current().energy()[center_idx];
    assert!(
        e_sealed_center > e_open_center * 1.15,
        "selective tight junctions must retain significantly more conserved energy inside the ring: open={e_open_center}, sealed={e_sealed_center}"
    );

    // Conserved energy is strictly conserved with zero decay in both cases (INV-03)
    assert!((pair_open.current().conserved_energy_total() - 20.0).abs() < 1e-4);
    assert!((pair_sealed.current().conserved_energy_total() - 20.0).abs() < 1e-4);

    // Protease decayed and diffused identically (free diffusion regardless of tight junctions)
    let prot_open: f64 = pair_open
        .current()
        .protease()
        .iter()
        .map(|&v| f64::from(v))
        .sum();
    let prot_sealed: f64 = pair_sealed
        .current()
        .protease()
        .iter()
        .map(|&v| f64::from(v))
        .sum();
    assert!((prot_open - prot_sealed).abs() < 1e-5);
    assert!(prot_open < 5.0 && prot_open > 4.0);

    pair_open
        .current()
        .check_invariants(ConeTolerance::new(1e-5, 1e-5).expect("tol"))
        .expect("open invariants");
    pair_sealed
        .current()
        .check_invariants(ConeTolerance::new(1e-5, 1e-5).expect("tol"))
        .expect("sealed invariants");
}

#[test]
fn barriers_sunlight_fluid_advection_and_uptake_preserve_all_invariants() {
    let grid = FieldGrid::new(32, 32, 32.0, 32.0).expect("grid");
    let step = TimeStep::new(1, 32).expect("dt");
    let mut pair = V4FieldPair::zeroed(grid, &test_limits()).expect("pair");
    let env = V4EnvironmentConfig {
        enabled: true,
        layout: "grid".to_owned(),
        chamber_count_x: 2,
        chamber_count_y: 2,
        wall_thickness_cells: 2,
        slit_width_cells: 4,
        ..V4EnvironmentConfig::default()
    };
    let solid = build_v4_environment_barriers(pair.current_mut(), &env, 42).expect("barriers");
    assert!(solid > 0);
    let init_e = pair.current_mut().seed_uniform_energy(1.0).expect("seed");

    let ambient = V4AmbientConfig::default();
    let fluid_cfg = V4FluidConfig::default();
    let morph_params = [(2.0, 0.5); V4_MORPHOGEN_COUNT];
    let mut fluid_scratch = V4FluidScratch::new(pair.current().cell_count());
    let mut demands = Vec::new();
    let mut grants = Vec::new();

    // Deposit fluid recoil + protease inside fluid quadrant
    let p_fluid = [8.5, 8.5];
    fluid_scratch.deposit_reaction_impulse(pair.current(), p_fluid, [2.0, -1.5]);
    pair.current_mut().deposit_protease_cic(p_fluid, 3.0);

    let (cur, next) = pair.split_mut();
    let t_rep = transport_v4_diffusion_and_decay(
        cur,
        next,
        2.0,
        0.01,
        0.0,
        true,
        &morph_params,
        true,
        1.5,
        2.0,
        step,
    )
    .expect("transport");
    let sun_e = apply_v4_ambient_sunlight(next, &ambient, Tick::ZERO, step);
    let (max_spd, _) = step_v4_viscous_fluid(next, &fluid_cfg, step, &mut fluid_scratch).expect("fluid");
    assert!(max_spd > 0.0);
    let _adv = advect_v4_scalars_upwind(next, &fluid_cfg, true, step, &mut fluid_scratch);
    let debited = resolve_and_debit_v4_uptake(
        cur,
        next,
        &[p_fluid, [8.6, 8.5]],
        &[0.4, 0.4],
        &mut demands,
        &mut grants,
    );
    next.contract_cone_strict();
    next.rebuild_energy_far();

    let expected_end = init_e - t_rep.conserved_decay_loss + sun_e - debited;
    let actual_end = next.conserved_energy_total();
    assert!(
        (actual_end - expected_end).abs() < 1e-3,
        "conserved energy balance drift: actual={actual_end}, expected={expected_end}"
    );
    let granted_sum: f64 = grants.iter().map(|g| g.energy).sum();
    assert!((granted_sum - debited).abs() < 1e-9);
    next.check_invariants(ConeTolerance::new(1e-5, 1e-5).expect("tol"))
        .expect("all v4 field invariants hold");
}
