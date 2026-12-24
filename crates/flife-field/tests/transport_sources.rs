//! FL-004 evidence (plan §23.1): exact source totals, periodic stencil, CFL
//! and decay fixtures (Appendix C.6, C.17, §4.5, §11.5, §21.4).
//!
//! Oracles are independent: rational arithmetic for dyadic fixtures, a
//! separately written `rem_euclid` stencil for random fields, and `std`'s
//! `exp` for the host-independent exponential.

use flife_core::ids::SourceId;
use flife_core::{CoreError, TickSpan, TimeStep, ValidatedConfig};
use flife_field::numerics::exp_neg;
use flife_field::sources::deposit;
use flife_field::sources::unit_direction;
use flife_field::state::CHANNELS;
use flife_field::transport::{MAX_SUBSTEPS, transport};
use flife_field::{
    BufferLimits, Cell, ConeTolerance, DualRawSample, ExchangeStencil, FieldGrid, FieldPair,
    FieldState, FieldWork, PathSegment, RawSample, SensorPyramid, SensorQuery, Source,
    SourceKernel, SourceSupport, TransportPlan, TransportScratch, advance_field, advance_field_on,
};

const PLAN: &str = include_str!("../../../COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md");

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn appendix_a() -> ValidatedConfig {
    let appendix = &PLAN[PLAN.find("## Appendix A").expect("Appendix A heading")..];
    let start = appendix.find("```toml\n").expect("Appendix A TOML block") + "```toml\n".len();
    let length = appendix[start..].find("```").expect("closing fence");
    ValidatedConfig::from_toml(&appendix[start..start + length]).expect("Appendix A is valid")
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn grid(cells_x: u32, cells_y: u32, width: f64, height: f64) -> FieldGrid {
    FieldGrid::new(cells_x, cells_y, width, height).expect("grid")
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn tick() -> TimeStep {
    TimeStep::new(1, 128).expect("Δt")
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn zeroed(grid: FieldGrid) -> FieldState {
    FieldState::zeroed(grid, &BufferLimits::host()).expect("allocate")
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn plan(grid: FieldGrid, diffusion: f64, decay: f64) -> TransportPlan {
    TransportPlan::new(&grid, tick(), diffusion, decay).expect("plan")
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn run(plan: &TransportPlan, current: &FieldState) -> FieldState {
    let mut next = zeroed(*current.grid());
    let mut scratch =
        TransportScratch::new(current.grid(), &BufferLimits::host()).expect("scratch");
    transport(plan, current, &mut next, &mut scratch).expect("transport");
    next
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn at(state: &FieldState, plane: u32, x: u32, y: u32) -> f32 {
    let index = state.grid().cell_index(x, y).expect("cell");
    state.plane(plane).expect("plane")[index]
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn set(state: &mut FieldState, plane: u32, x: u32, y: u32, value: f32) {
    let index = state.grid().cell_index(x, y).expect("cell");
    state.plane_mut(plane).expect("plane")[index] = value;
}

fn direction(components: &[(usize, f64)]) -> [f64; CHANNELS] {
    let mut out = [0.0; CHANNELS];
    for &(channel, value) in components {
        out[channel] = value;
    }
    out
}

/// A deterministic sequence in [0, 1).
fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        f64::from(u32::try_from(state >> 40).unwrap_or(0)) / 16_777_216.0
    }
}

fn ulp(value: f32) -> f64 {
    f64::from(f32::from_bits(value.to_bits() + 1)) - f64::from(value)
}

// ------------------------------------------------------------- C.6 stencil

#[test]
fn c6_unit_impulse_gives_one_fifth_to_center_and_each_neighbor() {
    // r = D Δt / h² = 25.6 / 128 = 0.2 on unit cells.
    let grid = grid(8, 8, 8.0, 8.0);
    let plan = plan(grid, 25.6, 0.0);
    assert_eq!(plan.requested_ratios(), (0.2, 0.2));
    assert_eq!(plan.substeps(), 1);
    let mut field = zeroed(grid);
    set(&mut field, 0, 3, 4, 1.0);
    let next = run(&plan, &field);
    // The rational answer is exactly 1/5 at five cells; F32 holds the
    // nearest value, within half an ulp.
    for (x, y) in [(3, 4), (2, 4), (4, 4), (3, 3), (3, 5)] {
        let value = at(&next, 0, x, y);
        assert!(
            (f64::from(value) - 0.2).abs() <= ulp(value) / 2.0,
            "({x}, {y}): {value}"
        );
    }
    let total: f64 = next.energy().iter().map(|&value| f64::from(value)).sum();
    let others = next.energy().iter().filter(|&&value| value != 0.0).count();
    assert_eq!(others, 5);
    assert!((total - 1.0).abs() <= 5.0 * ulp(0.2) / 2.0, "sum {total}");
}

#[test]
fn c6_dyadic_stencil_is_exact_and_preserves_the_cone() {
    // r = 0.125: center 1/2, neighbors 1/8, all exact in F32.
    let grid = grid(8, 8, 8.0, 8.0);
    let plan = plan(grid, 16.0, 0.0);
    assert_eq!(plan.ratios(), (0.125, 0.125));
    assert_eq!(plan.center(), 0.5);
    let mut field = zeroed(grid);
    let mut cell = Cell::EMPTY;
    cell.energy = 1.0;
    cell.moments[7] = -1.0; // on the cone: ||m|| = e
    field.set_cell(3, 4, &cell).expect("in range");
    let next = run(&plan, &field);
    for ((x, y), value) in [
        ((3, 4), 0.5),
        ((2, 4), 0.125),
        ((4, 4), 0.125),
        ((3, 3), 0.125),
        ((3, 5), 0.125),
    ] {
        assert_eq!(at(&next, 0, x, y), value);
        assert_eq!(at(&next, 8, x, y), -value);
    }
    let summary = next
        .check_invariants(ConeTolerance::EXACT)
        .expect("cone holds exactly");
    assert_eq!(summary.energy_total, 1.0);
    assert_eq!(summary.max_cone_residual, 0.0);
}

#[test]
fn periodic_stencil_wraps_at_every_edge() {
    let grid = grid(8, 8, 8.0, 8.0);
    let plan = plan(grid, 16.0, 0.0);
    let mut field = zeroed(grid);
    set(&mut field, 0, 0, 0, 1.0);
    let next = run(&plan, &field);
    for ((x, y), value) in [
        ((0, 0), 0.5),
        ((7, 0), 0.125),
        ((1, 0), 0.125),
        ((0, 7), 0.125),
        ((0, 1), 0.125),
    ] {
        assert_eq!(at(&next, 0, x, y), value, "({x}, {y})");
    }
    assert_eq!(
        next.energy().iter().filter(|&&value| value != 0.0).count(),
        5
    );
}

#[test]
fn rectangular_stencil_matches_an_independent_oracle_and_conserves() {
    // h_x = 1, h_y = 2, so r_y = r_x / 4; random nonnegative energy and
    // signed moments.
    let grid = grid(16, 8, 16.0, 16.0);
    let plan = plan(grid, 25.6, 0.0);
    let (r_x, r_y) = plan.ratios();
    assert_eq!((r_x, r_y), (0.2, 0.05));
    let mut field = zeroed(grid);
    let mut draw = lcg(7);
    for plane in 0..33 {
        for value in field.plane_mut(plane).expect("plane") {
            let sample = draw();
            *value = if plane == 0 {
                sample as f32
            } else {
                (sample - 0.5) as f32 / 64.0
            };
        }
    }
    let next = run(&plan, &field);
    let (w, h) = (16_i64, 8_i64);
    for plane in 0..33 {
        let source = field.plane(plane).expect("plane");
        let target = next.plane(plane).expect("plane");
        let value = |x: i64, y: i64| {
            let index = usize::try_from(y.rem_euclid(h) * w + x.rem_euclid(w)).unwrap_or(0);
            f64::from(source[index])
        };
        for y in 0..h {
            for x in 0..w {
                let oracle = (1.0 - 2.0 * r_x - 2.0 * r_y) * value(x, y)
                    + r_x * value(x - 1, y)
                    + r_x * value(x + 1, y)
                    + r_y * value(x, y - 1)
                    + r_y * value(x, y + 1);
                let got = target[usize::try_from(y * w + x).unwrap_or(0)];
                assert!(
                    (f64::from(got) - oracle).abs() <= ulp(got.abs().max(f32::MIN_POSITIVE)),
                    "plane {plane} ({x}, {y}): {got} vs {oracle}"
                );
                if plane == 0 {
                    assert!(got >= 0.0);
                }
            }
        }
    }
    let before: f64 = field.energy().iter().map(|&v| f64::from(v)).sum();
    let after: f64 = next.energy().iter().map(|&v| f64::from(v)).sum();
    // Conservation up to one F32 rounding per cell.
    assert!(
        (after - before).abs() <= 128.0 * f64::from(f32::EPSILON),
        "{before} → {after}"
    );
    assert!(
        next.check_invariants(ConeTolerance::new(0.0, 1.0e-6).expect("tol"))
            .is_ok()
    );
}

// ------------------------------------------------------------ CFL, subcycle

#[test]
fn cfl_bound_subcycles_instead_of_going_negative() {
    let square = grid(8, 8, 8.0, 8.0);
    // r = 0.3 per axis (sum 0.6): two substeps of 0.15, center 0.4.
    let fast = plan(square, 38.4, 0.0);
    assert_eq!(fast.requested_ratios(), (0.3, 0.3));
    assert_eq!(fast.substeps(), 2);
    assert!(fast.center() >= 0.0);
    let half = plan(square, 19.2, 0.0);
    assert_eq!(half.substeps(), 1);
    assert_eq!(fast.ratios(), half.ratios());
    let mut field = zeroed(square);
    let mut draw = lcg(11);
    for value in field.energy_mut() {
        *value = draw() as f32;
    }
    let twice = run(&half, &run(&half, &field));
    let once = run(&fast, &field);
    assert_eq!(
        once, twice,
        "one subcycled tick equals two half ticks bit for bit"
    );

    // Exactly at the bound: one substep and a zero center coefficient.
    let edge = plan(square, 32.0, 0.0);
    assert_eq!((edge.substeps(), edge.center()), (1, 0.0));

    // Rectangular cells: the bound is r_x + r_y ≤ 1/2, not r ≤ 1/4.
    let rectangular = plan(grid(16, 8, 16.0, 16.0), 38.4, 0.0);
    assert!(rectangular.requested_ratios().0 > 0.25);
    assert_eq!(rectangular.substeps(), 1);

    // Across a sweep the substep count is minimal and the center is
    // never negative.
    let mut diffusion = 0.01;
    while diffusion < 1.0e4 {
        let p = plan(square, diffusion, 0.0);
        assert!(p.center() >= 0.0, "D = {diffusion}");
        if p.substeps() > 1 {
            let (r_x, r_y) = p.requested_ratios();
            let fewer = f64::from(p.substeps() - 1);
            assert!(
                1.0 - 2.0 * (r_x / fewer) - 2.0 * (r_y / fewer) < 0.0,
                "D = {diffusion}"
            );
        }
        diffusion *= 1.37;
    }
}

#[test]
fn moving_gaussian_runs_match_full_grid_cell_order_and_scalar_weights() {
    let grid = grid(19, 13, 19.0, 13.0);
    for (sigma, cutoff) in [(0.8, 1.0), (2.25, 2.0), (20.0, 3.0)] {
        let kernel = SourceKernel::new(sigma, cutoff).expect("kernel");
        let mut support = SourceSupport::for_kernel(&kernel, &grid).expect("reserve");
        let reserved = support.allocated_bytes();
        for center in [[0.5, 0.5], [9.1, 7.2], [18.9, 12.8], [0.5, 0.5]] {
            kernel
                .support_into(&grid, center, &mut support)
                .expect("support");
            let mut expected = Vec::new();
            let mut sum = 0.0;
            for y in 0..grid.cells_y() {
                for x in 0..grid.cells_x() {
                    if let Some(w) = kernel.weight(&grid, center, x, y).expect("scalar weight") {
                        expected.push((grid.cell_index(x, y).expect("cell"), w));
                        sum += w;
                    }
                }
            }
            assert_eq!(support.len(), expected.len());
            assert_eq!(support.weight_sum().to_bits(), sum.to_bits());
            assert_eq!(support.allocated_bytes(), reserved);
            let got: Vec<_> = support
                .normalized()
                .map(|(i, w)| (i, w.to_bits()))
                .collect();
            let want: Vec<_> = expected
                .into_iter()
                .map(|(i, w)| (i, (w / sum).to_bits()))
                .collect();
            assert_eq!(got, want, "center={center:?}, sigma={sigma}");
        }
    }
}

#[test]
fn accelerator_weights_can_form_arbitrarily_fragmented_cell_runs() {
    let grid = grid(13, 7, 13.0, 7.0);
    let center = [0.5, 0.5];
    let kernel = SourceKernel::new(20.0, 3.0).expect("kernel");
    let mut support = SourceSupport::new();
    kernel
        .candidates_into(&grid, center, &mut support)
        .expect("candidates");
    for stride in [2, 5, 1] {
        kernel
            .weigh_into(&grid, center, &mut support, |x, y| {
                Ok(((x + 13 * y) % stride == 0).then_some(1.0))
            })
            .expect("accelerator support");
        let indices: Vec<_> = support.normalized().map(|(i, _)| i).collect();
        let expected: Vec<_> = (0..91).step_by(stride as usize).collect();
        assert_eq!(indices, expected);
    }
}

#[test]
fn transport_workers_reserve_one_intermediate_plane_only_if_either_carrier_subcycles() {
    use std::num::NonZeroUsize;

    let square = grid(32, 32, 32.0, 32.0);
    let one = plan(square, 0.15, 0.0);
    let multi = plan(square, 75.0, 0.0);
    assert_eq!(one.substeps(), 1);
    assert!(multi.substeps() > 1);
    let limits = BufferLimits::host();
    let mut single = FieldWork::for_plans(&one, Some(&one), &limits, NonZeroUsize::MIN)
        .expect("single-substep work");
    let mut trail = FieldWork::for_plans(&one, Some(&multi), &limits, NonZeroUsize::MIN)
        .expect("subcycled trail work");
    let mut material = FieldWork::for_plans(&multi, None, &limits, NonZeroUsize::MIN)
        .expect("subcycled material work");
    for workers in [1, 4, 2] {
        let count = NonZeroUsize::new(workers).expect("workers");
        single.set_workers(count).expect("resize");
        trail.set_workers(count).expect("resize");
        material.set_workers(count).expect("resize");
        let planes = square.cell_count() * 4 * workers as u64;
        assert_eq!(
            material.allocated_bytes(),
            single.allocated_bytes() + planes
        );
        assert_eq!(trail.allocated_bytes(), material.allocated_bytes());
    }
}

#[test]
fn transport_refuses_what_it_cannot_run() {
    let square = grid(8, 8, 8.0, 8.0);
    let too_fast = 128.0 * 0.5 * f64::from(MAX_SUBSTEPS) * 1.5;
    for (diffusion, decay) in [
        (-1.0, 0.0),
        (f64::NAN, 0.0),
        (0.0, -0.1),
        (0.0, f64::INFINITY),
        (too_fast, 0.0),
    ] {
        assert!(
            matches!(
                TransportPlan::new(&square, tick(), diffusion, decay),
                Err(CoreError::NumericalInvalid { .. })
            ),
            "D = {diffusion:?}, λ = {decay:?}"
        );
    }
    let p = plan(square, 1.0, 0.0);
    let other = zeroed(grid(4, 4, 4.0, 4.0));
    let mut next = zeroed(square);
    let mut scratch = TransportScratch::new(&square, &BufferLimits::host()).expect("scratch");
    assert!(matches!(
        transport(&p, &other, &mut next, &mut scratch),
        Err(CoreError::LayoutMismatch { .. })
    ));
    let mut small = TransportScratch::new(other.grid(), &BufferLimits::host()).expect("scratch");
    assert!(matches!(
        transport(&p, &zeroed(square), &mut next, &mut small),
        Err(CoreError::LayoutMismatch { .. })
    ));
}

#[test]
fn appendix_a_transport_plan() {
    let plan = TransportPlan::from_config(&appendix_a()).expect("plan");
    // D Δt / h² = 0.15 / 128 on unit cells: far inside the bound.
    assert_eq!(plan.requested_ratios(), (0.15 / 128.0, 0.15 / 128.0));
    assert_eq!(plan.substeps(), 1);
    assert_eq!(plan.decay_factor(), exp_neg(0.01 / 128.0).expect("factor"));
}

// -------------------------------------------------------------------- decay

#[test]
fn host_independent_exp_matches_std() {
    assert_eq!(exp_neg(0.0), Some(1.0));
    assert_eq!(exp_neg(-1.0), None);
    assert_eq!(exp_neg(f64::NAN), None);
    assert_eq!(exp_neg(f64::INFINITY), None);
    assert_eq!(exp_neg(1.0e4), Some(0.0));
    let mut x = 1.0e-9;
    while x < 40.0 {
        let ours = exp_neg(x).expect("finite");
        let reference = (-x).exp();
        let relative = (ours - reference).abs() / reference;
        // Within 1 ulp of the correctly rounded value; `std` within 1 more.
        assert!(
            relative <= 4.0 * f64::EPSILON,
            "x = {x}: {ours} vs {reference}"
        );
        x *= 1.9;
    }
    // Cross-host guard: the bits every IEEE-754 host computes, pinned on
    // macOS arm64 and checked again on Linux x86_64. All three are the
    // correctly rounded values (Python `Decimal`, 60 digits): Appendix A's
    // decay factor, x = 0.1, and the kernel cutoff x = 8. The full table is
    // in `flife-core/tests/numerics.rs`.
    for (x, bits) in [
        (0.01 / 128.0, 0x3fef_ff5c_2a99_2df2_u64),
        (0.1, 0x3fec_f46d_99d5_2b3a),
        (8.0, 0x3f35_fc21_0410_27ad),
    ] {
        assert_eq!(exp_neg(x).map(f64::to_bits), Some(bits), "exp_neg({x:?})");
    }
}

#[test]
fn decay_charges_exactly_what_it_removes() {
    let grid = grid(4, 4, 4.0, 4.0);
    // λΔt = 0.1: the factor is exp(−0.1).
    let plan = plan(grid, 0.0, 12.8);
    let factor = plan.decay_factor();
    assert!((factor - (-0.1_f64).exp()).abs() <= 4.0 * f64::EPSILON);
    let mut field = zeroed(grid);
    let mut cell = Cell::EMPTY;
    cell.energy = 1.0;
    cell.moments[0] = 1.0;
    for y in 0..4 {
        for x in 0..4 {
            field.set_cell(x, y, &cell).expect("in range");
        }
    }
    let mut next = zeroed(grid);
    let mut scratch = TransportScratch::new(&grid, &BufferLimits::host()).expect("scratch");
    let report = transport(&plan, &field, &mut next, &mut scratch).expect("transport");
    let decayed = (1.0 * factor) as f32;
    assert!(next.energy().iter().all(|&value| value == decayed));
    assert!(
        next.moment(0)
            .expect("moment")
            .iter()
            .all(|&value| value == decayed)
    );
    assert_eq!(report.energy_before, 16.0);
    assert_eq!(report.energy_transported, 16.0);
    assert_eq!(report.transport_residual, 0.0);
    assert_eq!(report.decay_removed, 16.0 * (1.0 - f64::from(decayed)));
    assert_eq!(
        report.energy_after + report.decay_removed,
        report.energy_before
    );
    next.check_invariants(ConeTolerance::EXACT)
        .expect("a common factor keeps the cone");

    let none = run(&plan_with_no_decay(grid), &field);
    assert_eq!(none, field, "λ = 0 and D = 0 change nothing");
}

fn plan_with_no_decay(grid: FieldGrid) -> TransportPlan {
    plan(grid, 0.0, 0.0)
}

// ----------------------------------------------------------- C.17 sources

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn source(center: [f64; 2], direction: [f64; CHANNELS]) -> Source {
    Source::new(SourceId::new(0), center, direction, 80.0).expect("source")
}

/// `(σ, center, support cells, each cell's share)`.
type SupportCase<'a> = (f64, [f64; 2], &'a [(u32, u32)], f32);

#[test]
fn small_supports_deposit_exact_totals() {
    let grid = grid(8, 8, 8.0, 8.0);
    let mut support = SourceSupport::new();
    let chemistry = direction(&[(0, 0.5), (1, -0.5)]);
    // P Δt = 80/128 = 0.625, split over 1, 2 and 4 cells (the last across
    // the periodic corner).
    let cases: [SupportCase<'_>; 3] = [
        (0.1, [3.5, 2.5], &[(3, 2)], 0.625),
        (0.15, [4.0, 2.5], &[(3, 2), (4, 2)], 0.3125),
        (0.2, [0.0, 0.0], &[(0, 0), (7, 0), (0, 7), (7, 7)], 0.156_25),
    ];
    for (sigma, center, cells, share) in cases {
        let kernel = SourceKernel::new(sigma, 4.0).expect("kernel");
        let mut field = zeroed(grid);
        let report = deposit(
            &mut field,
            &kernel,
            &source(center, chemistry),
            tick(),
            &mut support,
        )
        .expect("deposit");
        assert_eq!(report.support_cells, cells.len());
        assert_eq!(report.declared, 0.625);
        // Σ k may round (3w is not always exact); the stored shares do not.
        assert!((report.normalized_total - 0.625).abs() <= 4.0 * f64::EPSILON);
        assert_eq!(report.applied, 0.625);
        for &(x, y) in cells {
            assert_eq!(at(&field, 0, x, y), share, "{center:?} ({x}, {y})");
            assert_eq!(at(&field, 1, x, y), share / 2.0);
            assert_eq!(at(&field, 2, x, y), -share / 2.0);
        }
        let summary = field
            .check_invariants(ConeTolerance::EXACT)
            .expect("inside the cone");
        assert_eq!(summary.energy_total, 0.625);
    }
}

#[test]
fn source_totals_do_not_depend_on_resolution_or_position() {
    let config = appendix_a();
    let kernel = SourceKernel::from_config(&config).expect("Appendix A kernel");
    assert_eq!((kernel.sigma(), kernel.radius()), (10.0, 40.0));
    let mut support = SourceSupport::new();
    let mut counts = Vec::new();
    for cells in [64, 128, 256] {
        let grid = grid(cells, cells, 128.0, 128.0);
        for center in [[64.0, 64.0], [0.3, 127.9], [127.99, 0.01], [31.25, 90.5]] {
            let mut field = zeroed(grid);
            let report = deposit(
                &mut field,
                &kernel,
                &source(center, direction(&[(5, 1.0)])),
                tick(),
                &mut support,
            )
            .expect("deposit");
            let weights: f64 = support.normalized().map(|(_, weight)| weight).sum();
            // Up to ~20,000 F64 terms, summed in cell order.
            assert!(
                (weights - 1.0).abs() <= 1.0e-12,
                "{cells}² {center:?}: Σw = {weights}"
            );
            assert!((report.normalized_total - 0.625).abs() <= 1.0e-12);
            // Each stored cell rounds once to F32.
            assert!((report.applied - 0.625).abs() <= 0.625 * f64::from(f32::EPSILON));
            let stored: f64 = field.energy().iter().map(|&v| f64::from(v)).sum();
            assert_eq!(stored, report.applied);
            counts.push(report.support_cells);
        }
    }
    counts.dedup();
    assert!(counts.len() >= 3, "supports of different sizes: {counts:?}");
}

#[test]
fn supports_wrap_without_duplicates_and_empty_supports_are_refused() {
    let grid = grid(8, 8, 8.0, 8.0);
    let mut support = SourceSupport::new();
    SourceKernel::new(100.0, 4.0)
        .expect("kernel")
        .support_into(&grid, [1.0, 7.0], &mut support)
        .expect("whole grid");
    assert_eq!(support.len(), 64, "every cell once");

    let tiny = SourceKernel::new(0.01, 1.0).expect("kernel");
    assert!(matches!(
        tiny.support_into(&grid, [4.0, 4.0], &mut support),
        Err(CoreError::NumericalInvalid {
            quantity: "source support",
            ..
        })
    ));
    assert!(matches!(
        tiny.support_into(&grid, [8.0, 4.0], &mut support),
        Err(CoreError::NumericalInvalid { .. })
    ));
}

#[test]
fn chemical_directions_stay_inside_the_unit_ball() {
    assert!(
        Source::new(
            SourceId::new(1),
            [0.0, 0.0],
            direction(&[(0, 0.8), (1, 0.6000001)]),
            1.0
        )
        .is_err()
    );
    assert!(Source::new(SourceId::new(1), [0.0, 0.0], [0.0; CHANNELS], -1.0).is_err());
    assert!(Source::new(SourceId::new(1), [f64::NAN, 0.0], [0.0; CHANNELS], 1.0).is_err());
    let mut draw = lcg(3);
    for _ in 0..1000 {
        let normals = [(); CHANNELS].map(|()| draw() * 2.0 - 1.0);
        let unit = unit_direction(&normals).expect("direction");
        let norm: f64 = unit.iter().map(|v| v * v).sum();
        assert!(norm <= 1.0, "||a||² = {norm}");
        assert!((norm - 1.0).abs() <= 1.0e-14);
        assert!(Source::new(SourceId::new(2), [1.0, 1.0], unit, 1.0).is_ok());
    }
    assert!(unit_direction(&[0.0; CHANNELS]).is_err());
    // fixed-per-source: moving a source keeps its chemistry.
    let moving = source([1.0, 1.0], direction(&[(3, 0.25)]));
    let moved = moving.moved_to([2.5, 6.0]).expect("move");
    assert_eq!(moved.direction(), moving.direction());
    assert_eq!(moved.center(), [2.5, 6.0]);
}

// ------------------------------------------------------------ C.17 paths

#[test]
fn smooth_paths_join_continuously_within_the_speed_limit() {
    let world = grid(128, 128, 128.0, 128.0);
    let segment_ticks = TickSpan::new(3840); // 30 s
    let first = PathSegment::new(
        &world,
        [10.0, 20.0],
        [1.0, 0.0],
        [0.0, 1.0],
        1.0,
        segment_ticks,
        tick(),
    )
    .expect("segment");
    // s(1) = vT (a + b)/2 = 30 (0.5, 0.5).
    assert_eq!(first.position(&world, 1.0).expect("end"), [25.0, 35.0]);
    assert_eq!(first.velocity(1.0).expect("end"), [0.0, 1.0]);
    let second = first.next(&world, [-1.0, 0.0], tick()).expect("next");
    assert_eq!(
        second.position(&world, 0.0).expect("start"),
        first.position(&world, 1.0).expect("end")
    );
    assert_eq!(
        second.velocity(0.0).expect("start"),
        first.velocity(1.0).expect("end")
    );
    for segment in [first, second] {
        for k in 0..segment.ticks() {
            let u = segment.mid_tick(k).expect("inside");
            let [vx, vy] = segment.velocity(u).expect("velocity");
            assert!((vx * vx + vy * vy).sqrt() <= 1.0 + 1.0e-12, "u = {u}");
        }
    }
    assert_eq!(first.mid_tick(0).expect("first"), 1.0 / 7680.0);
    assert!(first.mid_tick(3840).is_err());

    // Paths wrap on the torus.
    let edge = PathSegment::new(
        &world,
        [127.0, 64.0],
        [1.0, 0.0],
        [1.0, 0.0],
        1.0,
        segment_ticks,
        tick(),
    )
    .expect("segment");
    assert_eq!(edge.position(&world, 1.0).expect("end"), [29.0, 64.0]);

    for (anchor, start, ticks) in [
        ([128.0, 0.0], [1.0, 0.0], 1),
        ([0.0, 0.0], [0.6, 0.6], 1),
        ([0.0, 0.0], [1.0, 0.0], 0),
    ] {
        assert!(
            PathSegment::new(
                &world,
                anchor,
                start,
                [1.0, 0.0],
                1.0,
                TickSpan::new(ticks),
                tick()
            )
            .is_err()
        );
    }
}

// ------------------------------------------------- phase 2 and the ledger

#[test]
fn field_step_accounts_for_every_joule() {
    let config = appendix_a();
    let world = FieldGrid::from_config(&config).expect("grid");
    let plan = TransportPlan::from_config(&config).expect("plan");
    let kernel = SourceKernel::from_config(&config).expect("kernel");
    let step = config.report().timestep;
    let limits = BufferLimits::host();
    let mut pair = FieldPair::zeroed(world, &limits).expect("pair");
    let mut scratch = TransportScratch::new(&world, &limits).expect("scratch");
    let mut support = SourceSupport::new();
    let mut draw = lcg(5);
    let sources: Vec<Source> = (0..8_u32)
        .map(|id| {
            let normals = [(); CHANNELS].map(|()| draw() * 2.0 - 1.0);
            Source::new(
                SourceId::new(id),
                [draw() * 128.0, draw() * 128.0],
                unit_direction(&normals).expect("direction"),
                80.0,
            )
            .expect("source")
        })
        .collect();

    let first = advance_field(
        &mut pair,
        &plan,
        &kernel,
        &sources,
        step,
        &mut scratch,
        &mut support,
    )
    .expect("tick");
    assert!(
        pair.current().energy().iter().all(|&v| v == 0.0),
        "the committed field is untouched"
    );
    assert_eq!(first.injected_declared, 5.0);
    assert_eq!(first.deposits.len(), 8);
    assert!(first.residual.abs() <= 5.0 * f64::from(f32::EPSILON));
    pair.commit();

    // One simulated second of transport, decay and sources: the cumulative
    // residual stays far inside §21.4's proposed F32 budget of 1e-5 of the
    // energy plus the absolute transfers.
    // Far from every source, diffusion leaves subnormal F32 energies (about
    // 1e-40), where F32 has no relative precision: moment rounding there
    // left a 5e-45 cone residual at e = 6.4e-41. A declared cone tolerance
    // therefore needs an absolute floor at F32's subnormal scale; the
    // smallest normal F32 is used here.
    let tolerance = ConeTolerance::new(f64::from(f32::MIN_POSITIVE), 1.0e-5).expect("tolerance");
    let mut cumulative_residual = first.residual;
    let (mut injected, mut removed) = (first.injected_declared, first.transport.decay_removed);
    for _ in 1..128 {
        let report = advance_field(
            &mut pair,
            &plan,
            &kernel,
            &sources,
            step,
            &mut scratch,
            &mut support,
        )
        .expect("tick");
        assert_eq!(report.injected_declared, 5.0);
        assert!(report.transport.decay_removed > 0.0);
        cumulative_residual += report.residual;
        injected += report.injected_declared;
        removed += report.transport.decay_removed;
        pair.commit();
    }
    let summary = pair
        .current()
        .check_invariants(tolerance)
        .expect("INV-01, INV-02");
    assert_eq!(injected, 640.0);
    // The ledger closes: E_128 = I − D + ε.
    let closing = summary.energy_total - (injected - removed);
    assert!(
        (closing - cumulative_residual).abs() <= 1.0e-9,
        "{closing} vs {cumulative_residual}"
    );
    let normalized = cumulative_residual.abs() / (injected + removed);
    assert!(
        normalized < 1.0e-6,
        "normalized cumulative residual {normalized:e}"
    );
    println!(
        "128 ticks: E = {}, injected {injected}, decayed {removed}, cumulative residual {cumulative_residual:e} ({normalized:e} normalized)",
        summary.energy_total
    );
}

#[test]
fn the_field_step_on_any_number_of_workers_is_the_serial_step_bit_for_bit() {
    let config = appendix_a();
    let world = FieldGrid::from_config(&config).expect("grid");
    let kernel = SourceKernel::from_config(&config).expect("kernel");
    let step = config.report().timestep;
    let limits = BufferLimits::host();
    let mut draw = lcg(11);
    let sources: Vec<Source> = (0..8_u32)
        .map(|id| {
            let normals = [(); CHANNELS].map(|()| draw() * 2.0 - 1.0);
            Source::new(
                SourceId::new(id),
                [draw() * 128.0, draw() * 128.0],
                unit_direction(&normals).expect("direction"),
                80.0,
            )
            .expect("source")
        })
        .collect();
    // Appendix A's plan takes one substep; strong diffusion takes several,
    // which exercises each worker's own transport scratch.
    let plans = [
        TransportPlan::from_config(&config).expect("plan"),
        TransportPlan::new(&world, step, 2_000.0, 0.05).expect("plan"),
    ];
    assert!(plans[1].substeps() > 1, "the second plan substeps");
    for plan in &plans {
        let bits = |pair: &FieldPair| -> Vec<u32> {
            pair.current()
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        let mut serial = FieldPair::zeroed(world, &limits).expect("pair");
        let mut scratch = TransportScratch::new(&world, &limits).expect("scratch");
        let mut support = SourceSupport::new();
        let reference: Vec<(String, Vec<u32>)> = (0..12)
            .map(|_| {
                let report = advance_field(
                    &mut serial,
                    plan,
                    &kernel,
                    &sources,
                    step,
                    &mut scratch,
                    &mut support,
                )
                .expect("tick");
                serial.commit();
                (format!("{report:?}"), bits(&serial))
            })
            .collect();
        for workers in [1, 2, 5, 32, 33, 40] {
            let mut pair = FieldPair::zeroed(world, &limits).expect("pair");
            let mut work = FieldWork::new(
                &world,
                &limits,
                std::num::NonZeroUsize::new(workers).expect("nonzero"),
            )
            .expect("work");
            for (tick, expected) in reference.iter().enumerate() {
                let report = advance_field_on(&mut pair, plan, &kernel, &sources, step, &mut work)
                    .expect("tick");
                pair.commit();
                let got = (format!("{report:?}"), bits(&pair));
                assert!(
                    &got == expected,
                    "{workers} workers diverge at tick {tick} ({} substeps)",
                    plan.substeps()
                );
            }
        }
    }
}

/// `count` sources of power 40 with seeded directions, at `center(index)`.
#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn sources_at(count: u32, mut center: impl FnMut(u32) -> [f64; 2]) -> Vec<Source> {
    let mut draw = lcg(23);
    (0..count)
        .map(|id| {
            let normals = [(); CHANNELS].map(|()| draw() * 2.0 - 1.0);
            Source::new(
                SourceId::new(id),
                center(id),
                unit_direction(&normals).expect("direction"),
                40.0,
            )
            .expect("source")
        })
        .collect()
}

#[test]
fn source_supports_on_any_number_of_workers_are_the_serial_supports() {
    // 37 sources (prime, so runs are uneven at most counts) on a 48 x 40
    // torus, some wrapping across both edges; σ 1.5 and cutoff 4 give ~113
    // cells a support.
    let world = grid(48, 40, 48.0, 40.0);
    let limits = BufferLimits::host();
    let step = tick();
    let plan = TransportPlan::new(&world, step, 0.4, 0.05).expect("plan");
    let mut draw = lcg(5);
    let edges = [[0.2, 0.3], [47.9, 39.8], [0.0, 20.0], [24.0, 39.99]];
    let sources = sources_at(37, |id| {
        edges
            .get(id as usize % 9)
            .copied()
            .unwrap_or_else(|| [draw() * 48.0, draw() * 40.0])
    });
    let wide = SourceKernel::new(1.5, 4.0).expect("kernel");
    let bits = |pair: &FieldPair| -> Vec<u32> {
        pair.current()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };
    let mut serial = FieldPair::zeroed(world, &limits).expect("pair");
    let mut scratch = TransportScratch::new(&world, &limits).expect("scratch");
    let mut support = SourceSupport::new();
    let reference: Vec<(String, Vec<u32>)> = (0..3)
        .map(|_| {
            let report = advance_field(
                &mut serial,
                &plan,
                &wide,
                &sources,
                step,
                &mut scratch,
                &mut support,
            )
            .expect("tick");
            serial.commit();
            (format!("{report:?}"), bits(&serial))
        })
        .collect();
    let workers = [1, 2, 3, 5, 8, 16, 36, 37, 38, 64];
    for count in workers {
        let mut pair = FieldPair::zeroed(world, &limits).expect("pair");
        let mut work = FieldWork::new(
            &world,
            &limits,
            std::num::NonZeroUsize::new(count).expect("nonzero"),
        )
        .expect("work");
        for (tick, expected) in reference.iter().enumerate() {
            let report =
                advance_field_on(&mut pair, &plan, &wide, &sources, step, &mut work).expect("tick");
            pair.commit();
            let got = (format!("{report:?}"), bits(&pair));
            assert!(&got == expected, "{count} workers diverge at tick {tick}");
        }
    }

    // A radius of 0.1 holds the one cell a center sits on, and no cell from a
    // corner: sources 9 and 30 are on corners, so the step is refused at 9
    // with the serial step's error, at every worker count, and the candidate
    // the refusal leaves (sources 0 to 8's energy; no moments) does not
    // depend on the count.
    let narrow = SourceKernel::new(0.1, 1.0).expect("kernel");
    let refused = sources_at(37, |id| {
        let column = f64::from(id % 48);
        if id == 9 || id == 30 {
            [column, 7.0]
        } else {
            [column + 0.5, 7.5]
        }
    });
    let mut serial = FieldPair::zeroed(world, &limits).expect("pair");
    let error = advance_field(
        &mut serial,
        &plan,
        &narrow,
        &refused,
        step,
        &mut scratch,
        &mut support,
    )
    .expect_err("source 9 has no cell");
    assert!(
        format!("{error:?}").contains("[9.0, 7.0]"),
        "refused at source 9: {error:?}"
    );
    let refusal = |count: usize| -> (String, Vec<u32>) {
        let mut pair = FieldPair::zeroed(world, &limits).expect("pair");
        let mut work = FieldWork::new(
            &world,
            &limits,
            std::num::NonZeroUsize::new(count).expect("nonzero"),
        )
        .expect("work");
        let error = advance_field_on(&mut pair, &plan, &narrow, &refused, step, &mut work)
            .expect_err("refused");
        let candidate = pair.next().as_slice().iter().map(|v| v.to_bits()).collect();
        (format!("{error:?}"), candidate)
    };
    let one = refusal(1);
    assert_eq!(one.0, format!("{error:?}"), "the serial step's refusal");
    let cells = usize::try_from(world.cell_count()).expect("cells");
    let (energy, moments) = one.1.split_at(cells);
    assert_eq!(
        energy.iter().filter(|&&value| value != 0).count(),
        9,
        "sources 0 to 8 deposit one cell each"
    );
    assert!(moments.iter().all(|&value| value == 0), "no moments");
    for count in workers {
        let got = refusal(count);
        assert!(got == one, "{count} workers: {} against {}", got.0, one.0);
    }
}

/// `flife-ze4`: sequential per-source F32 rounding in Phase 2 multiplies
/// coherent binade rounding error by the number of overlapping sources `M`,
/// breaching the `1e-5` cumulative INV-03 allowance in energy-rich, near-empty
/// worlds. `normalized-truncated-minimum-image-gaussian-fused-v1` sums all
/// simultaneous sources per cell in F64 and rounds once to F32 per tick,
/// eliminating that bias (>100x below `1e-5`), preserving INV-01/INV-02,
/// agreeing bit-for-bit with `v1` for a single source, and staying bit-exact
/// across worker counts.
#[test]
fn fused_source_kernel_eliminates_per_source_f32_rounding_bias() {
    let grid = FieldGrid::new(32, 32, 32.0, 32.0).expect("grid");
    let limits = BufferLimits::new(1 << 28);
    let step = TimeStep::new(1, 32).expect("step");
    let plan = TransportPlan::new(&grid, step, 0.327_384, 0.008_989_29).expect("plan");

    // Seeded non-lattice source positions scaling `s3131` (128x128, M=512,
    // sigma=12.2112, power=311.335) down 4x in each dimension (16x in area and
    // power) so cell energy (~85) and per-source outer-skirt q_j / ulp(e) match
    // `s3131` exactly while running in ~1-2 seconds.
    let sources: Vec<Source> = (0_u32..512)
        .map(|i| {
            let h1 = i.wrapping_mul(2_654_435_761);
            let h2 = i.wrapping_mul(2_246_822_519).wrapping_add(326_648_991);
            let x = (f64::from(h1) / f64::from(u32::MAX)) * 32.0;
            let y = (f64::from(h2) / f64::from(u32::MAX)) * 32.0;
            let mut d = [0.0; CHANNELS];
            d[(i as usize) % CHANNELS] = if i % 2 == 0 { 1.0 } else { -1.0 };
            Source::new(SourceId::new(i), [x, y], d, 19.458_437_5).expect("source")
        })
        .collect();

    // 1. Single-source bit-exact agreement between v1 and fused-v1.
    let single_v1 = SourceKernel::new(3.0528, 4.0).expect("v1");
    let single_fused = SourceKernel::new_fused(3.0528, 4.0).expect("fused");
    let mut p_v1 = FieldPair::zeroed(grid, &limits).expect("pair");
    let mut p_fused = FieldPair::zeroed(grid, &limits).expect("pair");
    let mut s1 = TransportScratch::new(&grid, &limits).expect("scratch");
    let mut sup1 = SourceSupport::new();
    let r_v1 = advance_field(
        &mut p_v1,
        &plan,
        &single_v1,
        &sources[..1],
        step,
        &mut s1,
        &mut sup1,
    )
    .expect("v1");
    let r_fused = advance_field(
        &mut p_fused,
        &plan,
        &single_fused,
        &sources[..1],
        step,
        &mut s1,
        &mut sup1,
    )
    .expect("fused");
    assert_eq!(
        r_v1.injected_declared.to_bits(),
        r_fused.injected_declared.to_bits()
    );
    assert_eq!(r_v1.energy_after.to_bits(), r_fused.energy_after.to_bits());
    assert_eq!(
        p_v1.next()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        p_fused
            .next()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "single-source fused must equal v1 bit for bit"
    );

    // 2. High-source (M=512) energy-rich near-empty world over 290 ticks:
    //    legacy v1 accumulates coherent bias past 1e-5, while fused-v1 stays
    //    well below 1e-7 and preserves INV-01 / INV-02.
    let v1_kernel = SourceKernel::new(3.0528, 4.0).expect("v1");
    let fused_kernel = SourceKernel::new_fused(3.0528, 4.0).expect("fused");
    let run_ticks = |kernel: SourceKernel, workers: usize| -> (f64, Vec<u32>) {
        let mut pair = FieldPair::zeroed(grid, &limits).expect("pair");
        let mut work = FieldWork::new(
            &grid,
            &limits,
            std::num::NonZeroUsize::new(workers).expect("nonzero"),
        )
        .expect("work");
        work.reserve_supports(sources.len(), &kernel)
            .expect("reserve");
        let mut cum_residual = 0.0_f64;
        let mut cum_turnover = 0.0_f64;
        for _ in 0..290 {
            let report = advance_field_on(&mut pair, &plan, &kernel, &sources, step, &mut work)
                .expect("step");
            cum_residual += report.residual;
            cum_turnover += report.injected_declared + report.transport.decay_removed;
            pair.commit();
        }
        pair.current()
            .check_invariants(ConeTolerance::new(1e-6, 1e-5).expect("tol"))
            .expect("INV-01 and INV-02");
        let normalized = cum_residual.abs() / cum_turnover;
        let bits = pair
            .current()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        (normalized, bits)
    };

    let (v1_norm, _) = run_ticks(v1_kernel, 4);
    let (fused_norm_1, fused_bits_1) = run_ticks(fused_kernel, 1);
    let (fused_norm_4, fused_bits_4) = run_ticks(fused_kernel, 4);
    assert_eq!(
        fused_bits_1, fused_bits_4,
        "fused source deposition must be bit-identical across worker counts"
    );
    assert!(
        v1_norm > 1.0e-5,
        "expected legacy v1 to reproduce flife-ze4 coherent drift > 1e-5, got {v1_norm:.3e}"
    );
    assert!(
        fused_norm_4 < 1.0e-7,
        "expected fused-v1 normalized residual < 1e-7, got {fused_norm_4:.3e}"
    );
    assert!(
        v1_norm / fused_norm_4.max(1e-18) > 100.0,
        "expected >100x reduction (v1={v1_norm:.3e}, fused={fused_norm_4:.3e})"
    );
    let _ = fused_norm_1;
}

/// FL-043 / `flife-ze4`: changing worker count after `reserve_supports` on a
/// fused-source `FieldWork` must grow/shrink `fused_accum` eagerly so
/// `allocated_bytes()` is exact before the first step and steady-state steps
/// allocate zero bytes.
#[test]
fn fused_field_work_set_workers_keeps_accumulators_sized_without_step_allocation() {
    let grid = FieldGrid::new(32, 32, 32.0, 32.0).expect("grid");
    let limits = BufferLimits::new(1 << 28);
    let step = TimeStep::new(1, 32).expect("step");
    let plan = TransportPlan::new(&grid, step, 0.3, 0.01).expect("plan");
    let fused = SourceKernel::new_fused(3.0, 4.0).expect("fused");
    let sources: Vec<Source> = (0_u32..4)
        .map(|i| {
            let mut d = [0.0; CHANNELS];
            d[i as usize] = 1.0;
            Source::new(SourceId::new(i), [4.0 + 6.0 * f64::from(i), 16.0], d, 10.0)
                .expect("source")
        })
        .collect();

    let one = std::num::NonZeroUsize::new(1).expect("1");
    let four = std::num::NonZeroUsize::new(4).expect("4");
    let two = std::num::NonZeroUsize::new(2).expect("2");

    let mut work = FieldWork::new(&grid, &limits, one).expect("work");
    work.reserve_supports(sources.len(), &fused)
        .expect("reserve");
    let bytes_1 = work.allocated_bytes();

    work.set_workers(four).expect("grow to 4");
    let bytes_4 = work.allocated_bytes();
    let cells = usize::try_from(grid.cell_count()).expect("cells") as u64;
    let extra_accum_min = 3 * cells * (std::mem::size_of::<f64>() as u64);
    assert!(
        bytes_4 >= bytes_1 + extra_accum_min,
        "set_workers(4) must eagerly allocate 3 extra fused F64 cell accumulators \
         (bytes_1={bytes_1}, bytes_4={bytes_4}, min_extra={extra_accum_min})"
    );

    let mut pair_4 = FieldPair::zeroed(grid, &limits).expect("pair");
    advance_field_on(&mut pair_4, &plan, &fused, &sources, step, &mut work).expect("step on 4");
    assert_eq!(
        work.allocated_bytes(),
        bytes_4,
        "steady-state fused step at 4 workers must allocate zero bytes"
    );

    work.set_workers(two).expect("shrink to 2");
    let bytes_2 = work.allocated_bytes();
    assert!(
        bytes_2 < bytes_4,
        "shrinking workers must release excess fused accumulators"
    );
    let mut pair_2 = FieldPair::zeroed(grid, &limits).expect("pair");
    advance_field_on(&mut pair_2, &plan, &fused, &sources, step, &mut work).expect("step on 2");
    assert_eq!(
        work.allocated_bytes(),
        bytes_2,
        "steady-state fused step at 2 workers must allocate zero bytes"
    );
    assert_eq!(
        pair_4
            .next()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        pair_2
            .next()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "fused field step must remain bit-exact after resizing workers"
    );
}

/// Regression: `deposit_energy_fused` must refuse mismatched `sources` and
/// `supports` lengths with `CoreError::LayoutMismatch` instead of silently
/// truncating trailing sources via `.zip()`.
#[test]
fn deposit_energy_fused_refuses_mismatched_source_and_support_lengths() {
    let g = grid(8, 8, 8.0, 8.0);
    let mut state = zeroed(g);
    let before: Vec<u32> = state.as_slice().iter().map(|v| v.to_bits()).collect();
    let kernel = SourceKernel::new_fused(1.5, 3.0).expect("kernel");
    let mut dir = [0.0; CHANNELS];
    dir[0] = 1.0;
    let sources = [
        Source::new(SourceId::new(0), [2.0, 2.0], dir, 10.0).expect("s0"),
        Source::new(SourceId::new(1), [6.0, 6.0], dir, 10.0).expect("s1"),
    ];
    let mut supports = vec![SourceSupport::new()];
    kernel
        .support_into(&g, sources[0].center(), &mut supports[0])
        .expect("support 0");
    let mut accum = Vec::new();
    let err =
        flife_field::deposit_energy_fused(&mut state, &sources, tick(), &mut supports, &mut accum)
            .expect_err("mismatched lengths must be refused");
    assert!(
        matches!(err, CoreError::LayoutMismatch { .. }),
        "expected LayoutMismatch, got {err:?}"
    );
    let after: Vec<u32> = state.as_slice().iter().map(|v| v.to_bits()).collect();
    assert_eq!(after, before, "refused call must not mutate field");
}

#[test]
fn support_into_matches_scalar_weight_bit_for_bit_across_seams_and_wide_grids() {
    let assert_exact = |grid: &FieldGrid, kernel: &SourceKernel, center: [f64; 2], label: &str| {
        let mut fast = SourceSupport::new();
        kernel
            .support_into(grid, center, &mut fast)
            .unwrap_or_else(|e| panic!("{label}: fast support_into failed: {e}"));

        let mut oracle = SourceSupport::new();
        kernel
            .candidates_into(grid, center, &mut oracle)
            .unwrap_or_else(|e| panic!("{label}: oracle candidates_into failed: {e}"));
        kernel
            .weigh_into(grid, center, &mut oracle, |col, row| {
                kernel.weight(grid, center, col, row)
            })
            .unwrap_or_else(|e| panic!("{label}: oracle weigh_into failed: {e}"));

        assert_eq!(
            fast.weight_sum().to_bits(),
            oracle.weight_sum().to_bits(),
            "{label}: weight_sum bits differ"
        );
        assert_eq!(fast.len(), oracle.len(), "{label}: cell count differs");
        let fast_cells: Vec<(usize, u64)> = fast
            .normalized()
            .map(|(idx, w)| (idx, w.to_bits()))
            .collect();
        let oracle_cells: Vec<(usize, u64)> = oracle
            .normalized()
            .map(|(idx, w)| (idx, w.to_bits()))
            .collect();
        assert_eq!(
            fast_cells, oracle_cells,
            "{label}: normalized weights differ"
        );
        assert_eq!(fast, oracle, "{label}: raw SourceSupport differs");
    };

    // Standard torus seams, corners, and fractional positions.
    let g64 = FieldGrid::new(64, 64, 16.0, 16.0).expect("g64");
    let k_large = SourceKernel::new(2.25, 4.0).expect("k_large");
    for &(center, label) in &[
        ([0.0, 0.0], "origin seam"),
        ([0.125, 0.125], "cell center (x=0 hits exact exp_neg(0)=1)"),
        ([15.999, 15.999], "upper-right wrap seam"),
        ([7.37, 12.83], "interior off-grid"),
        ([0.05, 8.0], "x wrap only"),
        ([8.0, 15.95], "y wrap only"),
    ] {
        assert_exact(&g64, &k_large, center, label);
    }

    // Wide grid (> 512 candidate columns) exercises the heap fallback for `dx_sq`.
    let g_wide = FieldGrid::new(600, 16, 600.0, 16.0).expect("g_wide");
    let k_wide = SourceKernel::new(100.0, 4.0).expect("k_wide");
    assert_exact(&g_wide, &k_wide, [12.3, 4.7], "wide >512 cols");

    // Unwrapped coordinates must refuse identically to `weigh_into`.
    let mut scratch = SourceSupport::new();
    for bad in [[-0.1, 4.0], [16.0, 4.0], [4.0, -0.1], [4.0, 16.0]] {
        let fast_err = k_large.support_into(&g64, bad, &mut scratch).unwrap_err();
        let mut oracle = SourceSupport::new();
        k_large
            .candidates_into(&g64, bad, &mut oracle)
            .expect("finite bad center still has candidates");
        let oracle_err = k_large
            .weigh_into(&g64, bad, &mut oracle, |col, row| {
                k_large.weight(&g64, bad, col, row)
            })
            .unwrap_err();
        assert_eq!(
            format!("{fast_err}"),
            format!("{oracle_err}"),
            "unwrapped center {bad:?} refusal mismatch"
        );
    }

    // Huge finite coordinates must not saturate `as i64` into a single bogus cell.
    let mut huge_support = SourceSupport::new();
    for huge in [[1.0e20, 4.0], [-1.0e20, 4.0], [4.0, 1.0e20], [4.0, -1.0e20]] {
        k_large
            .candidates_into(&g64, huge, &mut huge_support)
            .expect("finite huge center produces candidates");
        if huge[0].abs() > 1.0e18 {
            assert_eq!(
                huge_support.columns().len(),
                g64.cells_x() as usize,
                "huge x={huge:?} must cover all columns rather than saturating i64"
            );
        } else {
            assert_eq!(
                huge_support.rows().len(),
                g64.cells_y() as usize,
                "huge y={huge:?} must cover all rows rather than saturating i64"
            );
        }
    }
}

#[test]
fn exchange_stencil_fast_path_matches_general_oracle_bit_for_bit() {
    let oracle_stencil = |grid: &FieldGrid, pos: [f64; 2]| -> (Vec<usize>, Vec<u64>) {
        let [x, y] = grid.wrap_position(pos).expect("finite pos");
        let cx_f = x / grid.cell_width() - 0.5;
        let cy_f = y / grid.cell_height() - 0.5;
        let col = cx_f.floor() as i64;
        let row = cy_f.floor() as i64;
        let fx = cx_f - cx_f.floor();
        let fy = cy_f - cy_f.floor();
        let corners = [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ];
        let mut pairs: Vec<(usize, f64)> = Vec::new();
        for (dx, dy, w) in corners {
            if w == 0.0 {
                continue;
            }
            let (wx, wy) = grid.wrap_cell(col + dx, row + dy);
            let idx = grid.cell_index(wx, wy).expect("in grid");
            if let Some((_, weight)) = pairs.iter_mut().find(|(c, _)| *c == idx) {
                *weight += w;
            } else {
                pairs.push((idx, w));
            }
        }
        pairs.sort_by_key(|&(c, _)| c);
        (
            pairs.iter().map(|&(c, _)| c).collect(),
            pairs.iter().map(|&(_, w)| w.to_bits()).collect(),
        )
    };

    for (nx, ny, lx, ly) in [
        (1, 1, 1.0, 1.0),
        (1, 4, 2.0, 8.0),
        (4, 1, 8.0, 2.0),
        (2, 2, 2.0, 2.0),
        (3, 5, 6.0, 15.0),
        (17, 19, 17.0, 19.0),
        (64, 64, 64.0, 64.0),
    ] {
        let grid = FieldGrid::new(nx, ny, lx, ly).expect("grid");
        let hx = grid.cell_width();
        let hy = grid.cell_height();
        let xs = [
            -3.7 * lx,
            -0.25 * hx,
            0.0,
            0.25 * hx,
            0.5 * hx,
            hx,
            0.5 * lx,
            lx - 0.5 * hx,
            lx - 0.1 * hx,
            lx - 1.0e-12,
            lx + 0.37 * hx,
        ];
        let ys = [
            -2.3 * ly,
            -0.25 * hy,
            0.0,
            0.25 * hy,
            0.5 * hy,
            hy,
            0.5 * ly,
            ly - 0.5 * hy,
            ly - 0.1 * hy,
            ly - 1.0e-12,
            ly + 0.61 * hy,
        ];
        for &x in &xs {
            for &y in &ys {
                let got = ExchangeStencil::at(&grid, [x, y]).expect("stencil");
                let (want_cells, want_weights) = oracle_stencil(&grid, [x, y]);
                assert_eq!(
                    got.cells(),
                    want_cells.as_slice(),
                    "grid {nx}x{ny} pos [{x}, {y}] cells mismatch"
                );
                let got_weights: Vec<u64> = got.weights().iter().map(|w| w.to_bits()).collect();
                assert_eq!(
                    got_weights, want_weights,
                    "grid {nx}x{ny} pos [{x}, {y}] weights mismatch"
                );
            }
        }
    }
}

#[test]
fn pyramid_sample_batch_each_matches_scalar_and_preserves_canonical_error_order() {
    let grid = FieldGrid::new(32, 32, 32.0, 32.0).expect("grid");
    let limits = BufferLimits::new(1 << 28);
    let mut single = FieldState::zeroed(grid, &limits).expect("single field");
    let mut dual = FieldState::zeroed_with_planes(grid, 34, &limits).expect("dual field");
    let cells = grid.cell_count() as usize;
    for (p, plane) in single.as_mut_slice().chunks_exact_mut(cells).enumerate() {
        for (c, slot) in plane.iter_mut().enumerate() {
            *slot = if p == 0 {
                1.0 + ((c * 17 + 3) % 97) as f32 * 0.05
            } else {
                (((c * (p + 5)) % 41) as f32 - 20.0) * 0.002
            };
        }
    }
    for (p, plane) in dual.as_mut_slice().chunks_exact_mut(cells).enumerate() {
        for (c, slot) in plane.iter_mut().enumerate() {
            *slot = if p == 0 || p == 25 {
                1.0 + ((c * 13 + p) % 89) as f32 * 0.04
            } else {
                (((c * (p + 3)) % 37) as f32 - 18.0) * 0.002
            };
        }
    }

    // 600 queries (> BATCH=512) mixing level-0, level-0/1 blend, and coarse levels.
    let scales = [1.0, 1.35, 2.0, 2.75, 4.0, 5.5, 8.0];
    let queries: Vec<SensorQuery> = (0..600_usize)
        .map(|i| SensorQuery {
            position: [((i * 37) % 320) as f64 * 0.1, ((i * 53) % 320) as f64 * 0.1],
            scale: scales[i % scales.len()],
        })
        .collect();

    let mut pyr_single = SensorPyramid::new(grid, 3, &limits).expect("pyr single");
    let view_single = pyr_single.build(&single).expect("rebuild single");
    let mut got_single = vec![None; queries.len()];
    view_single
        .sample_batch_each(&queries, |qi, sample| {
            got_single[qi] = Some(*sample);
            Ok(())
        })
        .expect("sample_batch_each");
    for (i, (q, got)) in queries.iter().zip(&got_single).enumerate() {
        let want = view_single.sample(q.position, q.scale).expect("scalar");
        let got = got.expect("slot filled");
        assert_eq!(
            got.values.map(f64::to_bits),
            want.values.map(f64::to_bits),
            "single values[{i}]"
        );
        assert_eq!(
            got.dx.map(f64::to_bits),
            want.dx.map(f64::to_bits),
            "single dx[{i}]"
        );
        assert_eq!(
            got.dy.map(f64::to_bits),
            want.dy.map(f64::to_bits),
            "single dy[{i}]"
        );
    }

    // Canonical first-error order when callback fails on two out-of-order indices.
    let err = view_single
        .sample_batch_each(&queries[..64], |qi, _| {
            if qi == 11 || qi == 47 {
                Err(CoreError::StateConflict {
                    operation: "test callback",
                    detail: format!("failed at {qi}"),
                })
            } else {
                Ok(())
            }
        })
        .unwrap_err();
    assert!(
        err.to_string().contains("failed at 11"),
        "expected canonical first error at query 11, got: {err}"
    );

    // Dual-carrier 34-plane `sample_dual_batch_each` matches scalar `sample_dual` bit-for-bit.
    let mut pyr_dual = SensorPyramid::new_with_planes(grid, 3, 34, &limits).expect("pyr dual");
    let view_dual = pyr_dual.build(&dual).expect("rebuild dual");
    let mut got_dual = vec![None; queries.len()];
    view_dual
        .sample_dual_batch_each(&queries, |qi, sample| {
            got_dual[qi] = Some(*sample);
            Ok(())
        })
        .expect("sample_dual_batch_each");
    for (i, (q, got)) in queries.iter().zip(&got_dual).enumerate() {
        let want = view_dual
            .sample_dual(q.position, q.scale)
            .expect("scalar dual");
        let got = got.expect("dual slot filled");
        assert_eq!(
            got.values.map(f64::to_bits),
            want.values.map(f64::to_bits),
            "dual values[{i}]"
        );
        assert_eq!(
            got.dx.map(f64::to_bits),
            want.dx.map(f64::to_bits),
            "dual dx[{i}]"
        );
        assert_eq!(
            got.dy.map(f64::to_bits),
            want.dy.map(f64::to_bits),
            "dual dy[{i}]"
        );
    }

    // Canonical first-error order when query 0 fails callback while query 1
    // has an invalid scale: the pre-prep pass must not leapfrog query 0's error
    // with query 1's scale error.
    let mut mixed_err_queries = queries[..8].to_vec();
    mixed_err_queries[1].scale = -1.0;
    let err = view_single
        .sample_batch_each(&mixed_err_queries, |qi, _| {
            if qi == 0 {
                Err(CoreError::StateConflict {
                    operation: "test callback",
                    detail: "query 0 failed first".to_owned(),
                })
            } else {
                Ok(())
            }
        })
        .unwrap_err();
    assert!(
        err.to_string().contains("query 0 failed first"),
        "expected query 0 callback error ahead of query 1 invalid scale, got: {err}"
    );

    // Non-power-of-two grid (`24x40`, non-unit cell spacing) exercises both
    // the non-pow2 unmasked path and multi-chunk batching bit-for-bit.
    let non_pow2 = FieldGrid::new(24, 40, 36.0, 60.0).expect("non-pow2 grid");
    let mut np_field = FieldState::zeroed(non_pow2, &limits).expect("np field");
    let np_cells = non_pow2.cell_count() as usize;
    for (p, plane) in np_field
        .as_mut_slice()
        .chunks_exact_mut(np_cells)
        .enumerate()
    {
        for (c, slot) in plane.iter_mut().enumerate() {
            *slot = if p == 0 {
                1.2 + ((c * 19 + 5) % 83) as f32 * 0.03
            } else {
                (((c * (p + 7)) % 31) as f32 - 15.0) * 0.003
            };
        }
    }
    let mut np_pyr = SensorPyramid::new(non_pow2, 2, &limits).expect("np pyr");
    let np_view = np_pyr.build(&np_field).expect("np view");
    let np_scales = [1.5, 2.1, 3.0, 4.2, 6.0];
    let np_queries: Vec<SensorQuery> = (0..600_usize)
        .map(|i| SensorQuery {
            position: [((i * 29) % 360) as f64 * 0.1, ((i * 47) % 600) as f64 * 0.1],
            scale: np_scales[i % np_scales.len()],
        })
        .collect();
    let mut np_got = vec![None; np_queries.len()];
    np_view
        .sample_batch_each(&np_queries, |qi, sample| {
            np_got[qi] = Some(*sample);
            Ok(())
        })
        .expect("np sample_batch_each");
    for (i, (q, got)) in np_queries.iter().zip(&np_got).enumerate() {
        let want = np_view.sample(q.position, q.scale).expect("np scalar");
        let got = got.expect("np slot filled");
        assert_eq!(
            got.values.map(f64::to_bits),
            want.values.map(f64::to_bits),
            "np values[{i}]"
        );
        assert_eq!(
            got.dx.map(f64::to_bits),
            want.dx.map(f64::to_bits),
            "np dx[{i}]"
        );
        assert_eq!(
            got.dy.map(f64::to_bits),
            want.dy.map(f64::to_bits),
            "np dy[{i}]"
        );
    }

    // Direct 2-plane `sample_l0_interior_unit` coverage across full 16-query
    // sub-batches, odd/even partial tails (31 = 16 + 15, 16, 15, 1), and both
    // odd-plane (33) and even-plane (34) unit-spacing pyramids.
    for count in [1_usize, 15, 16, 31] {
        let interior_queries: Vec<SensorQuery> = (0..count)
            .map(|i| SensorQuery {
                position: [
                    2.15 + ((i * 7) % 9) as f64 * 0.91,
                    2.25 + ((i * 5) % 9) as f64 * 0.87,
                ],
                scale: 1.0,
            })
            .collect();
        let mut got_single: Vec<Option<RawSample>> = vec![None; count];
        view_single
            .sample_batch_each(&interior_queries, |i, s| {
                got_single[i] = Some(*s);
                Ok(())
            })
            .expect("single interior batch");
        for (i, (q, got)) in interior_queries.iter().zip(&got_single).enumerate() {
            let got = got.expect("single slot filled");
            let want = view_single.sample(q.position, q.scale).expect("scalar");
            assert_eq!(
                got.values.map(f64::to_bits),
                want.values.map(f64::to_bits),
                "single interior count={count} values[{i}]"
            );
            assert_eq!(
                got.dx.map(f64::to_bits),
                want.dx.map(f64::to_bits),
                "single interior count={count} dx[{i}]"
            );
            assert_eq!(
                got.dy.map(f64::to_bits),
                want.dy.map(f64::to_bits),
                "single interior count={count} dy[{i}]"
            );
        }
        let mut got_dual: Vec<Option<DualRawSample>> = vec![None; count];
        view_dual
            .sample_dual_batch_each(&interior_queries, |i, s| {
                got_dual[i] = Some(*s);
                Ok(())
            })
            .expect("dual interior batch");
        for (i, (q, got)) in interior_queries.iter().zip(&got_dual).enumerate() {
            let got = got.expect("dual slot filled");
            let want = view_dual
                .sample_dual(q.position, q.scale)
                .expect("dual scalar");
            assert_eq!(
                got.values.map(f64::to_bits),
                want.values.map(f64::to_bits),
                "dual interior count={count} values[{i}]"
            );
            assert_eq!(
                got.dx.map(f64::to_bits),
                want.dx.map(f64::to_bits),
                "dual interior count={count} dx[{i}]"
            );
            assert_eq!(
                got.dy.map(f64::to_bits),
                want.dy.map(f64::to_bits),
                "dual interior count={count} dy[{i}]"
            );
        }
    }

    // Nonfinite field value triggers canonical fallback refusal rather than silent pass.
    single.as_mut_slice()[5 * cells + 17] = f32::NAN;
    let view_nan = pyr_single.build(&single).expect("rebuild nan");
    let nan_err = view_nan.sample_batch_each(&queries[..64], |_, _| Ok(()));
    assert!(
        matches!(nan_err, Err(CoreError::NumericalInvalid { .. })),
        "expected NumericalInvalid on NaN field, got: {nan_err:?}"
    );
}

/// Band-grouped 4-plane moment deposition (`cells >= 16_384`, `workers > 1`)
/// must match the serial path bit-for-bit across toroidal seams, zero-component
/// directions (preserving `-0.0` sign bits), and zero-power sources, with zero
/// steady-state `FieldWork` footprint drift.
#[test]
fn band_grouped_moment_deposition_matches_serial_bit_for_bit_including_signed_zero() {
    let world = grid(128, 128, 128.0, 128.0);
    let limits = BufferLimits::host();
    let step = tick();
    let plan = TransportPlan::new(&world, step, 0.35, 0.02).expect("plan");
    let kernel = SourceKernel::new(3.2, 3.5).expect("kernel");
    let mut draw = lcg(7331);
    let mut sources = Vec::new();
    for id in 0..8_u32 {
        let mut dir = [0.0_f64; CHANNELS];
        if id == 0 {
            // Exact zeros on channels 1, 3, 4..31 to test signed-zero preservation
            // across all four slots of 4-plane band groups.
            dir[0] = 0.6;
            dir[2] = -0.8;
        } else {
            let normals = [(); CHANNELS].map(|()| draw() * 2.0 - 1.0);
            dir = unit_direction(&normals).expect("dir");
        }
        let center = match id {
            0 => [0.25, 127.75], // toroidal seam wrap
            1 => [127.6, 0.4],
            _ => [draw() * 128.0, draw() * 128.0],
        };
        let power = if id == 7 { 0.0 } else { 25.0 };
        sources.push(Source::new(SourceId::new(id), center, dir, power).expect("source"));
    }

    let seed_pair = || {
        let mut pair = FieldPair::zeroed(world, &limits).expect("pair");
        let cells = world.cell_count() as usize;
        // Inject explicit `-0.0` in moment planes so any skipped zero-component
        // plane preserves `-0.0` identically between serial and band-grouped paths.
        let planes = pair.current().planes() as usize;
        for plane in 1..planes {
            let slice = &mut pair.current_mut().as_mut_slice()[plane * cells..(plane + 1) * cells];
            for (idx, cell) in slice.iter_mut().enumerate() {
                if idx % 17 == 0 {
                    *cell = -0.0_f32;
                }
            }
        }
        pair
    };
    let bits = |pair: &FieldPair| -> Vec<u32> {
        pair.current()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };

    let mut serial = seed_pair();
    let mut work1 =
        FieldWork::new(&world, &limits, std::num::NonZeroUsize::new(1).expect("1")).expect("w1");
    let rep1 =
        advance_field_on(&mut serial, &plan, &kernel, &sources, step, &mut work1).expect("serial");
    serial.commit();
    let want_bits = bits(&serial);
    let want_rep = format!("{rep1:?}");

    for workers in [2, 4, 8] {
        let mut par = seed_pair();
        let mut work = FieldWork::new(
            &world,
            &limits,
            std::num::NonZeroUsize::new(workers).expect("workers"),
        )
        .expect("work");
        let before_bytes = work.allocated_bytes();
        let rep = advance_field_on(&mut par, &plan, &kernel, &sources, step, &mut work)
            .expect("parallel");
        par.commit();
        assert_eq!(format!("{rep:?}"), want_rep, "{workers} workers report");
        assert!(bits(&par) == want_bits, "{workers} workers field bits");
        assert!(
            work.allocated_bytes() >= before_bytes,
            "FieldWork accounts for run buffers"
        );
        let steady = work.allocated_bytes();
        let _ = advance_field_on(&mut par, &plan, &kernel, &sources, step, &mut work)
            .expect("second tick");
        assert_eq!(
            work.allocated_bytes(),
            steady,
            "{workers} workers steady-state FieldWork footprint"
        );
    }
}

#[test]
fn overlapped_energy_and_moment_deposit_with_zero_power_sources_matches_serial_bit_for_bit() {
    // Exercises the overlapped energy+moment deposition path (`cells >= 16,384`,
    // `workers > 1`) with overlapping positive-power and zero-power sources.
    let world = FieldGrid::new(128, 128, 128.0, 128.0).expect("128x128 grid");
    let step = TimeStep::new(1, 128).expect("dt");
    let plan = TransportPlan::new(&world, step, 0.15, 0.01).expect("plan");
    let kernel = SourceKernel::new(10.0, 4.0).expect("kernel");
    let limits = BufferLimits::host();

    let mut sources = Vec::with_capacity(12);
    for i in 0..12_u32 {
        let mut dir = [0.0_f64; CHANNELS];
        dir[(i as usize) % CHANNELS] = 0.7;
        dir[((i as usize) * 5 + 3) % CHANNELS] = -0.5;
        let power = if i % 4 == 0 {
            0.0
        } else {
            180.0 + f64::from(i) * 19.0
        };
        sources.push(
            Source::new(
                SourceId::new(i),
                [
                    (11.3 + f64::from(i) * 9.7) % 128.0,
                    (19.1 + f64::from(i) * 11.2) % 128.0,
                ],
                dir,
                power,
            )
            .expect("source"),
        );
    }

    let mut serial = FieldPair::zeroed(world, &limits).expect("serial pair");
    let mut w1 =
        FieldWork::new(&world, &limits, std::num::NonZeroUsize::new(1).expect("1")).expect("w1");
    w1.reserve_supports(sources.len(), &kernel)
        .expect("reserve serial supports");
    let rep1 = advance_field_on(&mut serial, &plan, &kernel, &sources, step, &mut w1)
        .expect("serial advance");
    serial.commit();
    let want_bits: Vec<u32> = serial
        .current()
        .as_slice()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let want_rep = format!("{rep1:?}");

    // Second tick where previously-active sources drop to zero power, ensuring
    // read-only overlapped deposition never leaks stale support amounts.
    let mut sources_tick2 = sources.clone();
    for (idx, src) in sources_tick2.iter_mut().enumerate() {
        if idx % 2 == 1 {
            *src =
                Source::new(src.id(), src.center(), *src.direction(), 0.0).expect("zeroed source");
        }
    }
    let rep2_serial = advance_field_on(&mut serial, &plan, &kernel, &sources_tick2, step, &mut w1)
        .expect("serial advance tick 2");
    serial.commit();
    let want_bits_tick2: Vec<u32> = serial
        .current()
        .as_slice()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let want_rep_tick2 = format!("{rep2_serial:?}");

    for workers in [2, 4, 8] {
        let mut par = FieldPair::zeroed(world, &limits).expect("par pair");
        let mut work = FieldWork::new(
            &world,
            &limits,
            std::num::NonZeroUsize::new(workers).expect("workers"),
        )
        .expect("work");
        work.reserve_supports(sources.len(), &kernel)
            .expect("reserve par supports");
        let steady = work.allocated_bytes();
        let rep = advance_field_on(&mut par, &plan, &kernel, &sources, step, &mut work)
            .expect("parallel advance");
        par.commit();
        let got_bits: Vec<u32> = par
            .current()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(format!("{rep:?}"), want_rep, "w={workers} report mismatch");
        assert!(got_bits == want_bits, "w={workers} field bits mismatch");
        assert_eq!(
            work.allocated_bytes(),
            steady,
            "w={workers} steady-state FieldWork grew"
        );

        let rep2 = advance_field_on(&mut par, &plan, &kernel, &sources_tick2, step, &mut work)
            .expect("parallel advance tick 2");
        par.commit();
        let got_bits_tick2: Vec<u32> = par
            .current()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            format!("{rep2:?}"),
            want_rep_tick2,
            "w={workers} tick 2 report mismatch"
        );
        assert!(
            got_bits_tick2 == want_bits_tick2,
            "w={workers} tick 2 field bits mismatch"
        );
        assert_eq!(
            work.allocated_bytes(),
            steady,
            "w={workers} tick 2 steady-state FieldWork grew"
        );
    }
}

#[test]
fn sample_batch_each_with_scratch_and_fused_transport_deposit_edge_cases_match_serial() {
    let limits = BufferLimits::host();
    // 1. `SampleBatchScratch` reuse across multiple batches (L0, L0/L1, coarse,
    //    >512 queries) and canonical error-order fallback.
    let g = FieldGrid::new(64, 64, 64.0, 64.0).expect("64x64 grid");
    let mut state = FieldState::zeroed(g, &limits).expect("field");
    let mut seed = 0x51a7_9921_u64;
    let mut next_f = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 11) as f64) / ((1_u64 << 53) as f64)
    };
    for slot in state.as_mut_slice() {
        *slot = (next_f() * 4.0 - 1.0) as f32;
    }
    let mut pyr = flife_field::SensorPyramid::new(g, 3, &limits).expect("pyr");
    let view = pyr.build_on(&state, 4).expect("build");
    let mut scratch = flife_field::SampleBatchScratch::new();
    for batch_len in [17_usize, 512, 600] {
        let mut queries = Vec::with_capacity(batch_len);
        for i in 0..batch_len {
            let scale = match i % 4 {
                0 | 1 => 1.0,
                2 => 1.0 + next_f() * 0.99,
                _ => 2.1 + next_f() * 5.0,
            };
            queries.push(flife_field::SensorQuery {
                position: [next_f() * 64.0, next_f() * 64.0],
                scale,
            });
        }
        let mut got = vec![None; batch_len];
        view.sample_batch_each_with_scratch(&queries, &mut scratch, |qi, s| {
            got[qi] = Some(*s);
            Ok(())
        })
        .expect("reused scratch batch");
        for (i, q) in queries.iter().enumerate() {
            let g_s = got[i].expect("written");
            let w_s = view.sample(q.position, q.scale).expect("scalar");
            assert_eq!(g_s.values.map(f64::to_bits), w_s.values.map(f64::to_bits));
            assert_eq!(g_s.dx.map(f64::to_bits), w_s.dx.map(f64::to_bits));
            assert_eq!(g_s.dy.map(f64::to_bits), w_s.dy.map(f64::to_bits));
        }
    }
    // Canonical error fallback on reused scratch (bad scale at index 7 before index 19).
    let mut bad_q = vec![
        flife_field::SensorQuery {
            position: [12.3, 45.6],
            scale: 1.0,
        };
        24
    ];
    bad_q[7].scale = -1.0;
    bad_q[19].position = [f64::NAN, 1.0];
    let err = view
        .sample_batch_each_with_scratch(&bad_q, &mut scratch, |_, _| Ok(()))
        .expect_err("must report canonical first error");
    let scalar_err = view
        .sample(bad_q[7].position, bad_q[7].scale)
        .expect_err("scalar error");
    assert_eq!(format!("{err}"), format!("{scalar_err}"));

    // 2. Fused single-substep transport + deposit on non-power-of-two grid
    //    (150x120 = 18,000 >= 16,384 cells), zero decay and nonzero decay, and
    //    140 sources (> SRC_BATCH=128) matching serial advance_field_on bit-for-bit.
    let rect = FieldGrid::new(150, 120, 150.0, 120.0).expect("rect grid");
    let step = TimeStep::new(1, 128).expect("step");
    let kernel = SourceKernel::new(2.0, 3.0).expect("kernel");
    let mut sources = Vec::with_capacity(140);
    for idx in 0..140_u32 {
        let mut dir = [0.0_f64; 32];
        dir[(idx as usize) % 32] = if idx % 2 == 0 { 0.8 } else { -0.8 };
        dir[((idx as usize) + 7) % 32] = 0.6;
        let power = if idx % 19 == 0 {
            0.0
        } else {
            0.5 + f64::from(idx % 5) * 0.25
        };
        sources.push(
            Source::new(
                SourceId::new(idx + 1),
                [
                    (f64::from(idx) * 13.7) % 150.0,
                    (f64::from(idx) * 7.3) % 120.0,
                ],
                dir,
                power,
            )
            .expect("source"),
        );
    }
    for decay_rate in [0.0, 0.05] {
        let plan = TransportPlan::new(&rect, step, 0.15, decay_rate).expect("plan");
        assert_eq!(plan.substeps(), 1);
        let mut serial = FieldPair::zeroed(rect, &limits).expect("serial");
        let mut par = FieldPair::zeroed(rect, &limits).expect("par");
        for (i, slot) in serial.current_mut().as_mut_slice().iter_mut().enumerate() {
            *slot = ((i % 29) as f32) * 0.03125;
        }
        par.current_mut()
            .as_mut_slice()
            .copy_from_slice(serial.current().as_slice());

        let mut w1 =
            FieldWork::new(&rect, &limits, std::num::NonZeroUsize::new(1).expect("1")).expect("w1");
        let mut w4 =
            FieldWork::new(&rect, &limits, std::num::NonZeroUsize::new(4).expect("4")).expect("w4");
        let rep1 = advance_field_on(&mut serial, &plan, &kernel, &sources, step, &mut w1)
            .expect("serial step");
        let rep4 = advance_field_on(&mut par, &plan, &kernel, &sources, step, &mut w4)
            .expect("parallel fused step");
        serial.commit();
        par.commit();
        assert_eq!(format!("{rep4:?}"), format!("{rep1:?}"));
        let b1: Vec<u32> = serial
            .current()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let b4: Vec<u32> = par
            .current()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert!(b4 == b1, "decay={decay_rate} field bits differ");
    }
}
