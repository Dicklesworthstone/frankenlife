//! 0-ULP bit-exact parity and 400k GPU timing verification for
//! `sensors_fused.metal` (`pyramid_first_fast` + `pyramid_next_fast` +
//! `sensor_sense_encode_accel`, `flife-ksj` / Gate G7).

#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers: a failure here is a test failure"
)]

use std::time::Instant;

use flife_backend_metal::sensors_fused::{
    DYNAMIC_WORDS, FUSED_MOMENTS, FUSED_PLANES, FusedFieldGeometry, FusedSensors, SENSE_JOB_WORDS,
    TRAIT_WORDS, blend_for_scale, pack_dynamic_into, pack_traits_into,
};
use flife_backend_metal::{DeviceOwner, Limits};
use flife_core::CoreError;
use flife_engine::{Affinity, Chemistry, composition};
use flife_field::{BufferLimits, FieldGrid, FieldState, SensorPyramid};
use flife_neural::{
    FUSED_CHEMISTRY_CELL_WORDS, FUSED_CHEMISTRY_DOT_WORDS, FUSED_CHEMISTRY_SKIP_CELL, Intrinsic,
    SENSOR_WIDTH, SensorScales, observe_for_controller_f32_checked_into,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64))
    }

    fn signed(&mut self) -> f64 {
        self.unit() * 2.0 - 1.0
    }
}

fn open_fused() -> Option<FusedSensors> {
    match DeviceOwner::open(Limits::UNBOUNDED) {
        Ok(owner) => Some(FusedSensors::with_owner(owner).expect("compiles sensors_fused.metal")),
        Err(CoreError::MissingCapability { .. }) if !cfg!(target_os = "macos") => None,
        Err(error) => panic!("Metal device failed to open: {error}"),
    }
}

fn verify_regime(
    fused: &mut FusedSensors,
    label: &str,
    geom: FusedFieldGeometry,
    scales: SensorScales,
    seed: u64,
    organisms: usize,
) {
    let mut rng = SplitMix64(seed);
    let grid = FieldGrid::new(
        geom.grid_width,
        geom.grid_height,
        geom.world_width,
        geom.world_height,
    )
    .expect("valid grid");
    let mut field = FieldState::zeroed(grid, &BufferLimits::host()).expect("alloc field");
    let cells = usize::try_from(grid.cell_count()).expect("cells fit");
    {
        let data = field.as_mut_slice();
        for cell in 0..cells {
            let energy = (rng.unit() * 12.0) as f32;
            data[cell] = energy;
            // Random moments inside the chemical cone.
            let mut dir = [0.0_f64; 32];
            let mut norm_sq = 0.0_f64;
            for d in &mut dir {
                let v = rng.signed();
                *d = v;
                norm_sq += v * v;
            }
            let scale = if norm_sq > 0.0 {
                (f64::from(energy) * rng.unit() * 0.95) / norm_sq.sqrt()
            } else {
                0.0
            };
            for (k, &d) in dir.iter().enumerate() {
                data[(k + 1) * cells + cell] = (d * scale) as f32;
            }
        }
    }

    let mut pyramid =
        SensorPyramid::new(grid, geom.levels, &BufferLimits::host()).expect("pyramid");
    let view = pyramid.build(&field).expect("cpu pyramid");

    let mut dynamic_words = vec![0_u32; organisms * DYNAMIC_WORDS];
    let mut traits_words = vec![0_u32; organisms * TRAIT_WORDS];
    let mut jobs_words = vec![0_u32; organisms * SENSE_JOB_WORDS];

    let mut cpu_inputs = vec![0.0_f32; organisms * SENSOR_WIDTH];
    let mut cpu_accel = vec![[0.0_f64; 2]; organisms];
    let mut cpu_fault = vec![0_u32; organisms];

    let finest = geom.finest_scale();
    let max_scale = finest * f64::from(1_u32 << geom.levels);

    for i in 0..organisms {
        // Exercise wrapped, negative, boundary, and interior positions.
        let pos = match i % 7 {
            0 => [-0.0_f64, 0.0_f64],
            1 => [geom.world_width - 1.0e-12, geom.world_height - 1.0e-12],
            2 => [-0.37 * geom.world_width, 1.41 * geom.world_height],
            _ => [
                rng.unit() * geom.world_width,
                rng.unit() * geom.world_height,
            ],
        };
        let vel = match i % 5 {
            0 => [rng.signed() * 1.0e-6, rng.signed() * 50.0],
            _ => [rng.signed() * 4.5, rng.signed() * 4.5],
        };
        let energy = rng.unit() * 6.0;
        let age = rng.unit() * 80.0;
        let de_dt = rng.signed() * 15.0;
        let scale = match i % 6 {
            0 => finest,
            1 => max_scale,
            2 => finest * 2.0_f64.min(max_scale / finest),
            _ => finest * (max_scale / finest).powf(rng.unit()),
        };

        let mut motion_response = [0.0_f64; FUSED_PLANES];
        for c in &mut motion_response {
            *c = rng.signed() * 1.5;
        }
        let (level, blends, blend_t) = blend_for_scale(scale, finest, geom.levels).expect("blend");
        let (cpu_level, cpu_t) = view.blend(scale).expect("cpu blend");
        assert_eq!(level, cpu_level, "{label} org {i} blend level");
        assert_eq!(
            blend_t.to_bits(),
            cpu_t.to_bits(),
            "{label} org {i} blend t"
        );

        pack_dynamic_into(
            pos,
            vel,
            energy,
            age,
            de_dt,
            &mut dynamic_words[i * DYNAMIC_WORDS..(i + 1) * DYNAMIC_WORDS],
        );
        let trait_arr: &mut [u32; TRAIT_WORDS] = (&mut traits_words
            [i * TRAIT_WORDS..(i + 1) * TRAIT_WORDS])
            .try_into()
            .expect("trait slice");
        pack_traits_into(
            &motion_response,
            &[0.0; FUSED_MOMENTS],
            level,
            blends,
            blend_t,
            trait_arr,
        );
        jobs_words[i * SENSE_JOB_WORDS] = i as u32;
        jobs_words[i * SENSE_JOB_WORDS + 1] = i as u32;

        let raw = view.sample(pos, scale).expect("cpu sample");
        let intrinsic = Intrinsic {
            energy,
            age_seconds: age,
            velocity: vel,
            energy_change_per_second: de_dt,
        };
        let mut grads = [[0.0_f64; 2]; FUSED_PLANES];
        let dst: &mut [f32; SENSOR_WIDTH] = (&mut cpu_inputs
            [i * SENSOR_WIDTH..(i + 1) * SENSOR_WIDTH])
            .try_into()
            .expect("input slice");
        match observe_for_controller_f32_checked_into(&raw, &intrinsic, &scales, dst, &mut grads) {
            Ok(true) => {
                let mut sum = [0.0_f64; 2];
                for (&c, &g) in motion_response.iter().zip(&grads) {
                    sum = [sum[0] + c * g[0], sum[1] + c * g[1]];
                }
                cpu_accel[i] = sum;
                cpu_fault[i] = 0;
            }
            Ok(false) | Err(_) => {
                cpu_fault[i] = 1;
            }
        }
    }

    let mut gpu_inputs = vec![0.0_f32; organisms * SENSOR_WIDTH];
    let mut gpu_accel = vec![[0.0_f64; 2]; organisms];
    let mut gpu_fault = vec![0_u32; organisms];
    let _gpu_s = fused
        .run_standalone(
            geom,
            &scales,
            field.as_slice(),
            &dynamic_words,
            &traits_words,
            &jobs_words,
            organisms,
            &mut gpu_inputs,
            &mut gpu_accel,
            &mut gpu_fault,
        )
        .expect("gpu fused sensors");

    let mut deferred = 0_usize;
    for i in 0..organisms {
        if cpu_fault[i] != 0 {
            assert_eq!(
                gpu_fault[i], 1,
                "{label} org {i}: GPU must flag every CPU fault"
            );
            continue;
        }
        if gpu_fault[i] != 0 {
            deferred += 1;
            continue;
        }
        let base = i * SENSOR_WIDTH;
        for k in 0..SENSOR_WIDTH {
            let g = gpu_inputs[base + k].to_bits();
            let c = cpu_inputs[base + k].to_bits();
            assert_eq!(
                g,
                c,
                "{label} org {i} input[{k}]: gpu={} ({g:#010x}) != cpu={} ({c:#010x})",
                gpu_inputs[base + k],
                cpu_inputs[base + k]
            );
        }
        assert_eq!(
            gpu_accel[i][0].to_bits(),
            cpu_accel[i][0].to_bits(),
            "{label} org {i} accel[0]: gpu={:?} != cpu={:?}",
            gpu_accel[i][0],
            cpu_accel[i][0]
        );
        assert_eq!(
            gpu_accel[i][1].to_bits(),
            cpu_accel[i][1].to_bits(),
            "{label} org {i} accel[1]: gpu={:?} != cpu={:?}",
            gpu_accel[i][1],
            cpu_accel[i][1]
        );
    }
    eprintln!("[{label}] checked {organisms} orgs, deferred={deferred}");
    if label != "non-pow2-general" {
        // Out-of-range test positions (`i % 7 == 0` `-0.0` and `i % 7 == 2`
        // negative/over-width) defer cleanly; all in-range pow2 rows settle.
        assert!(
            deferred < organisms / 2,
            "{label}: unexpected excess deferrals ({deferred}/{organisms})"
        );
    }
}

#[test]
fn fused_metal_sensors_match_cpu_bit_for_bit_across_geometries_and_faults() {
    let Some(mut fused) = open_fused() else {
        return;
    };
    let scales_unit =
        SensorScales::new([8.0, 1.0, 1.0e-6, 4.0, 60.0, 1.5, 1.0], 1.0, 16.0).expect("scales_unit");
    verify_regime(
        &mut fused,
        "unit-64x64",
        FusedFieldGeometry {
            grid_width: 64,
            grid_height: 64,
            world_width: 64.0,
            world_height: 64.0,
            levels: 4,
        },
        scales_unit,
        1001,
        1024,
    );

    let scales_scaled = SensorScales::new([6.0, 0.25, 1.0e-6, 4.0, 60.0, 1.5, 1.0], 0.25, 4.0)
        .expect("scales_scaled");
    verify_regime(
        &mut fused,
        "pow2-h025",
        FusedFieldGeometry {
            grid_width: 64,
            grid_height: 64,
            world_width: 16.0,
            world_height: 16.0,
            levels: 4,
        },
        scales_scaled,
        2002,
        1024,
    );

    let scales_general = SensorScales::new([5.5, 0.37, 1.0e-5, 3.2, 45.0, 1.25, 0.75], 0.3, 4.8)
        .expect("scales_general");
    verify_regime(
        &mut fused,
        "non-pow2-general",
        FusedFieldGeometry {
            grid_width: 48,
            grid_height: 32,
            world_width: 14.4,
            world_height: 19.2,
            levels: 3,
        },
        scales_general,
        3003,
        512,
    );

    // Fault injection: negative density, NaN field, negative organism energy,
    // and non-finite velocity must all set `sensor_faults[row] = 1` and zero
    // `inputs_out[row]` so controller kernels never see NaN.
    let geom = FusedFieldGeometry {
        grid_width: 16,
        grid_height: 16,
        world_width: 16.0,
        world_height: 16.0,
        levels: 2,
    };
    let mut field = vec![1.0_f32; 16 * 16 * FUSED_PLANES];
    field[0] = -0.5; // negative density at cell (0,0)
    field[16 * 16 + 5] = f32::NAN; // NaN moment at cell (5,0)
    let n = 4_usize;
    let mut dynamic_words = vec![0_u32; n * DYNAMIC_WORDS];
    let mut traits_words = vec![0_u32; n * TRAIT_WORDS];
    let mut jobs_words = vec![0_u32; n * SENSE_JOB_WORDS];
    let cases = [
        ([0.5, 0.5], [0.0, 0.0], 1.0, 1.0, 0.0), // hits negative density
        ([5.5, 0.5], [0.0, 0.0], 1.0, 1.0, 0.0), // hits NaN moment
        ([10.5, 10.5], [0.0, 0.0], -1.0, 1.0, 0.0), // negative energy
        ([10.5, 10.5], [f64::NAN, 0.0], 1.0, 1.0, 0.0), // NaN velocity
    ];
    for (i, &(pos, vel, en, age, de)) in cases.iter().enumerate() {
        pack_dynamic_into(
            pos,
            vel,
            en,
            age,
            de,
            &mut dynamic_words[i * DYNAMIC_WORDS..(i + 1) * DYNAMIC_WORDS],
        );
        let trait_arr: &mut [u32; TRAIT_WORDS] = (&mut traits_words
            [i * TRAIT_WORDS..(i + 1) * TRAIT_WORDS])
            .try_into()
            .expect("trait slice");
        pack_traits_into(
            &[0.5; FUSED_PLANES],
            &[0.0; FUSED_MOMENTS],
            0,
            0,
            0.0,
            trait_arr,
        );
        jobs_words[i * SENSE_JOB_WORDS] = i as u32;
        jobs_words[i * SENSE_JOB_WORDS + 1] = i as u32;
    }
    let mut gpu_inputs = vec![99.0_f32; n * SENSOR_WIDTH];
    let mut gpu_accel = vec![[1.0_f64; 2]; n];
    let mut gpu_fault = vec![0_u32; n];
    fused
        .run_standalone(
            geom,
            &scales_unit,
            &field,
            &dynamic_words,
            &traits_words,
            &jobs_words,
            n,
            &mut gpu_inputs,
            &mut gpu_accel,
            &mut gpu_fault,
        )
        .expect("fault run");
    assert_eq!(gpu_fault, vec![1, 1, 1, 1], "all 4 fault cases must flag");
    assert!(
        gpu_inputs.iter().all(|&v| v == 0.0),
        "faulted rows must zero controller inputs"
    );
}

#[test]
fn benchmark_400k_fused_metal_sensors_gpu_time() {
    let Some(mut fused) = open_fused() else {
        return;
    };
    let geom = FusedFieldGeometry {
        grid_width: 1024,
        grid_height: 1024,
        world_width: 1024.0,
        world_height: 1024.0,
        levels: 4,
    };
    let scales =
        SensorScales::new([8.0, 1.0, 1.0e-6, 4.0, 60.0, 1.5, 1.0], 1.0, 16.0).expect("scales");
    let organisms = 400_000_usize;
    let cells = 1024_usize * 1024;
    let mut field = vec![0.0_f32; cells * FUSED_PLANES];
    // Populate ALL 33 planes (energy + all 32 nonzero moment channels) so the
    // benchmark measures realistic evolved chemical fields with zero all-zero skip.
    for c in 0..cells {
        let e = 0.25 + ((c % 97) as f32) * 0.08;
        field[c] = e;
        let base = ((c % 53) as f32 - 26.0) * 0.002;
        for p in 1..FUSED_PLANES {
            field[p * cells + c] = base * (if (c + p).is_multiple_of(2) { 1.0 } else { -0.7 });
        }
    }
    let mut rng = SplitMix64(400_000);
    let mut dynamic_words = vec![0_u32; organisms * DYNAMIC_WORDS];
    let mut traits_words = vec![0_u32; organisms * TRAIT_WORDS];
    let mut jobs_words = vec![0_u32; organisms * SENSE_JOB_WORDS];
    let resp = [0.05_f64; FUSED_PLANES];
    for i in 0..organisms {
        // Realistic screenshot-world mix: ~70% finest scale (level 0), ~30% blended.
        let (lvl, blends, t) = if i % 10 < 7 {
            (0_u32, 0_u32, 0.0)
        } else {
            ((i % 3) as u32, 1_u32, 0.37)
        };
        pack_dynamic_into(
            [rng.unit() * 1024.0, rng.unit() * 1024.0],
            [rng.signed() * 0.6, rng.signed() * 0.6],
            1.5,
            12.0,
            0.05,
            &mut dynamic_words[i * DYNAMIC_WORDS..(i + 1) * DYNAMIC_WORDS],
        );
        let trait_arr: &mut [u32; TRAIT_WORDS] = (&mut traits_words
            [i * TRAIT_WORDS..(i + 1) * TRAIT_WORDS])
            .try_into()
            .expect("trait slice");
        pack_traits_into(&resp, &[0.05; FUSED_MOMENTS], lvl, blends, t, trait_arr);
        jobs_words[i * SENSE_JOB_WORDS] = i as u32;
        jobs_words[i * SENSE_JOB_WORDS + 1] = i as u32;
    }

    let mut gpu_inputs = vec![0.0_f32; organisms * SENSOR_WIDTH];
    let mut gpu_accel = vec![[0.0_f64; 2]; organisms];
    let mut gpu_fault = vec![0_u32; organisms];

    // Warmup + 3 timed GPU-only sweeps (note run_standalone also allocates/copies
    // inputs_out back for testing; `gpu_s` is Metal GPUEndTime - GPUStartTime!).
    let mut gpu_ms = Vec::new();
    for iter in 0..4 {
        let t0 = Instant::now();
        let gpu_s = fused
            .run_standalone(
                geom,
                &scales,
                &field,
                &dynamic_words,
                &traits_words,
                &jobs_words,
                organisms,
                &mut gpu_inputs,
                &mut gpu_accel,
                &mut gpu_fault,
            )
            .expect("400k fused run");
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let g_ms = gpu_s * 1000.0;
        eprintln!(
            "[400k fused sensors iter {iter}] gpu_compute={g_ms:.2} ms (standalone_with_test_readback={wall_ms:.2} ms), faults={}",
            gpu_fault.iter().filter(|&&f| f != 0).count()
        );
        if iter > 0 {
            gpu_ms.push(g_ms);
        }
    }
    let deferred_400k = gpu_fault.iter().filter(|&&f| f != 0).count();
    assert!(
        deferred_400k < organisms / 500,
        "too many 400k deferrals: {deferred_400k}/{organisms}"
    );
    let mean_gpu_ms = gpu_ms.iter().sum::<f64>() / gpu_ms.len() as f64;
    eprintln!(
        "[400k fused sensors SUMMARY] mean GPU compute (transpose + pyramid + prep_energy + moments_accel) = {mean_gpu_ms:.2} ms/tick (deferred={deferred_400k}/{organisms})"
    );
    let [t_s, p_s, e_s, m_s, r_s] = fused
        .profile_stages(
            geom,
            &scales,
            &field,
            &dynamic_words,
            &traits_words,
            &jobs_words,
            organisms,
        )
        .expect("profile stages");
    eprintln!(
        "[400k fused STAGES (32 nonzero planes)] transpose={:.2} ms, pyramid={:.2} ms, prep_energy={:.2} ms, moments={:.2} ms, reduce_accel={:.2} ms (sum={:.2} ms)",
        t_s * 1000.0,
        p_s * 1000.0,
        e_s * 1000.0,
        m_s * 1000.0,
        r_s * 1000.0,
        (t_s + p_s + e_s + m_s + r_s) * 1000.0
    );
}

fn read_f64(words: &[u32], at: usize) -> f64 {
    f64::from_bits(u64::from(words[at]) | (u64::from(words[at + 1]) << 32))
}

#[test]
fn chemistry_fused_v1_matches_reference_bit_for_bit_and_times_400k() {
    let Some(mut fused) = open_fused() else {
        return;
    };

    // 1. Exhaustive 0-ULP parity of exact channel-order `a · z_k` dot products
    //    across 0..=4 packets, zero & subnormal cells, and wide random moments.
    let geom = FusedFieldGeometry {
        grid_width: 32,
        grid_height: 32,
        world_width: 32.0,
        world_height: 32.0,
        levels: 2,
    };
    let grid = FieldGrid::new(
        geom.grid_width,
        geom.grid_height,
        geom.world_width,
        geom.world_height,
    )
    .expect("grid");
    let mut field = FieldState::zeroed(grid, &BufferLimits::host()).expect("field");
    let cells = usize::try_from(grid.cell_count()).expect("cells");
    let mut rng = SplitMix64(0xC4E3_5E77);
    {
        let data = field.as_mut_slice();
        for cell in 0..cells {
            let energy = match cell % 11 {
                0 => 0.0_f32,
                1 => f32::from_bits(1),
                2 => f32::from_bits(0x0000_07FF),
                _ => (rng.unit() * 8.0 + 1.0e-5) as f32,
            };
            data[cell] = energy;
            let mut dir = [0.0_f64; FUSED_MOMENTS];
            let mut norm_sq = 0.0_f64;
            for d in &mut dir {
                let v = rng.signed();
                *d = v;
                norm_sq += v * v;
            }
            let scale = if norm_sq > 0.0 && energy > 0.0 {
                (f64::from(energy) * rng.unit() * 0.99) / norm_sq.sqrt()
            } else {
                0.0
            };
            for (c, &d) in dir.iter().enumerate() {
                data[(c + 1) * cells + cell] = (d * scale) as f32;
            }
        }
    }

    let chem = Chemistry::new(0.8, 3.0, 0.25, 1.5, 1.0).expect("chemistry");
    let n = 4096_usize;
    let mut traits_words = vec![0_u32; n * TRAIT_WORDS];
    let mut jobs_words = vec![0_u32; n * SENSE_JOB_WORDS];
    let mut cells_words = vec![FUSED_CHEMISTRY_SKIP_CELL; n * FUSED_CHEMISTRY_CELL_WORDS];
    let mut expected_dots = vec![[0.0_f64; 4]; n];

    for i in 0..n {
        let mut raw_aff = [0.0_f64; FUSED_MOMENTS];
        let mut sq = 0.0_f64;
        for a in &mut raw_aff {
            let v = rng.signed();
            *a = v;
            sq += v * v;
        }
        let target_norm = rng.unit() * 0.99;
        if sq > 0.0 {
            let s = target_norm / sq.sqrt();
            for a in &mut raw_aff {
                *a *= s;
            }
        }
        let aff = Affinity::new(raw_aff, &chem).expect("valid affinity");
        let pkt_count = match i % 9 {
            0 => 0,
            1 => 1,
            2 => 2,
            3 => 3,
            _ => 4,
        };
        let trait_arr: &mut [u32; TRAIT_WORDS] = (&mut traits_words
            [i * TRAIT_WORDS..(i + 1) * TRAIT_WORDS])
            .try_into()
            .expect("trait slice");
        pack_traits_into(&[0.0; FUSED_PLANES], aff.direction(), 0, 0, 0.0, trait_arr);
        jobs_words[i * SENSE_JOB_WORDS] = i as u32;
        jobs_words[i * SENSE_JOB_WORDS + 1] = i as u32;

        let cbase = i * FUSED_CHEMISTRY_CELL_WORDS;
        for k in 0..pkt_count {
            let cell = (rng.next_u64() as usize) % cells;
            cells_words[cbase + k] = cell as u32;
            let comp = composition(&field, cell).expect("comp");
            let mut dot = 0.0_f64;
            for (&a, &z) in aff.direction().iter().zip(&comp) {
                dot += a * z;
            }
            expected_dots[i][k] = dot;
        }
    }

    let mut gpu_dots = vec![0_u32; n * FUSED_CHEMISTRY_DOT_WORDS];
    let _gpu_s = fused
        .run_chemistry_dots_standalone(
            geom,
            field.as_slice(),
            &traits_words,
            &jobs_words,
            &cells_words,
            n,
            &mut gpu_dots,
        )
        .expect("gpu fused chemistry dots");

    for (i, exp) in expected_dots.iter().enumerate() {
        let base = i * FUSED_CHEMISTRY_DOT_WORDS;
        for (k, &want) in exp.iter().enumerate() {
            let got = read_f64(&gpu_dots, base + 2 * k);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "org {i} pkt {k}: gpu={got:?} ({:#018x}) != cpu={want:?} ({:#018x})",
                got.to_bits(),
                want.to_bits()
            );
        }
    }
    eprintln!("[chemistry_dots_v1 parity] {n}/{n} orgs 0-ULP bit-exact");

    // 2. Non-finite / out-of-bounds cell produces NaN dot so CPU settlement faults cleanly.
    let mut bad_field = field.as_slice().to_vec();
    bad_field[5] = f32::NAN;
    let bad_n = 2_usize;
    let mut bad_traits = vec![0_u32; bad_n * TRAIT_WORDS];
    let mut bad_jobs = vec![0_u32; bad_n * SENSE_JOB_WORDS];
    let mut bad_cells = vec![FUSED_CHEMISTRY_SKIP_CELL; bad_n * FUSED_CHEMISTRY_CELL_WORDS];
    for i in 0..bad_n {
        let trait_arr: &mut [u32; TRAIT_WORDS] = (&mut bad_traits
            [i * TRAIT_WORDS..(i + 1) * TRAIT_WORDS])
            .try_into()
            .expect("trait");
        pack_traits_into(
            &[0.0; FUSED_PLANES],
            &[0.1; FUSED_MOMENTS],
            0,
            0,
            0.0,
            trait_arr,
        );
        bad_jobs[i * SENSE_JOB_WORDS] = i as u32;
        bad_jobs[i * SENSE_JOB_WORDS + 1] = i as u32;
        bad_cells[i * FUSED_CHEMISTRY_CELL_WORDS] = if i == 0 { cells as u32 } else { 5 };
    }
    let mut bad_dots = vec![0_u32; bad_n * FUSED_CHEMISTRY_DOT_WORDS];
    fused
        .run_chemistry_dots_standalone(
            geom,
            &bad_field,
            &bad_traits,
            &bad_jobs,
            &bad_cells,
            bad_n,
            &mut bad_dots,
        )
        .expect("bad cases dispatch");
    assert!(read_f64(&bad_dots, 0).is_nan(), "oob cell must produce NaN");
    assert!(
        read_f64(&bad_dots, FUSED_CHEMISTRY_DOT_WORDS).is_nan(),
        "NaN field cell must produce NaN"
    );

    // 3. 400k x 4-packet spatially-tiled GPU timing on 1024x1024x33.
    let geom_400k = FusedFieldGeometry {
        grid_width: 1024,
        grid_height: 1024,
        world_width: 1024.0,
        world_height: 1024.0,
        levels: 4,
    };
    let orgs_400k = 400_000_usize;
    let cells_400k = 1024_usize * 1024;
    let mut field_400k = vec![0.0_f32; cells_400k * FUSED_PLANES];
    for c in 0..cells_400k {
        field_400k[c] = 0.25 + ((c % 97) as f32) * 0.08;
        let base = ((c % 53) as f32 - 26.0) * 0.002;
        for p in 1..FUSED_PLANES {
            field_400k[p * cells_400k + c] =
                base * (if (c + p).is_multiple_of(2) { 1.0 } else { -0.7 });
        }
    }
    let mut traits_400k = vec![0_u32; orgs_400k * TRAIT_WORDS];
    let mut jobs_400k = vec![0_u32; orgs_400k * SENSE_JOB_WORDS];
    let mut cells_400k_buf = vec![0_u32; orgs_400k * FUSED_CHEMISTRY_CELL_WORDS];
    let aff_400k = [0.1_f64; FUSED_MOMENTS];
    for i in 0..orgs_400k {
        let trait_arr: &mut [u32; TRAIT_WORDS] = (&mut traits_400k
            [i * TRAIT_WORDS..(i + 1) * TRAIT_WORDS])
            .try_into()
            .expect("trait");
        pack_traits_into(&[0.0; FUSED_PLANES], &aff_400k, 0, 0, 0.0, trait_arr);
        jobs_400k[i * SENSE_JOB_WORDS] = i as u32;
        jobs_400k[i * SENSE_JOB_WORDS + 1] = i as u32;
        let tile = (i * 256) / orgs_400k;
        let tx = tile & 15;
        let ty = tile >> 4;
        let cx = tx * 64 + ((i * 7) & 63);
        let cy = ty * 64 + ((i * 13) & 63);
        let cb = i * FUSED_CHEMISTRY_CELL_WORDS;
        cells_400k_buf[cb] = (cy * 1024 + cx) as u32;
        cells_400k_buf[cb + 1] = (cy * 1024 + ((cx + 1) & 1023)) as u32;
        cells_400k_buf[cb + 2] = (((cy + 1) & 1023) * 1024 + cx) as u32;
        cells_400k_buf[cb + 3] = (((cy + 1) & 1023) * 1024 + ((cx + 1) & 1023)) as u32;
    }
    let mut dots_400k = vec![0_u32; orgs_400k * FUSED_CHEMISTRY_DOT_WORDS];
    for iter in 0..4 {
        let gpu_s = fused
            .run_chemistry_dots_standalone(
                geom_400k,
                &field_400k,
                &traits_400k,
                &jobs_400k,
                &cells_400k_buf,
                orgs_400k,
                &mut dots_400k,
            )
            .expect("400k chem dots");
        eprintln!(
            "[400k chemistry_dots_v1 iter {iter}] gpu_compute={:.2} ms",
            gpu_s * 1000.0
        );
    }
    assert!(read_f64(&dots_400k, 0).is_finite());
}
