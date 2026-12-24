//! End-to-end tests for `flife v3` CLI orchestration, Checkpoint v4 handoff,
//! Voronoi cellular PNG rendering, cross-backend parity, and honest CUDA
//! capability refusal (`V3-11`, `INV-03`, `INV-09`).

use std::path::PathBuf;

use flife_cli::v3_cli::{
    V3InitOverrides, compare_v3_checkpoints, init_v3_checkpoint, load_v3_config,
    load_v3_epoch_or_ckpt, run_v3_cpu, run_v3_cuda_worker, run_v3_metal, write_epoch_png,
};
use flife_core::CoreError;
use flife_manim::cellular::{V3CameraStyle, V3RenderStyle};

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn v3_11_all_five_flagship_presets_load_and_validate() {
    let presets = [
        "presets/biosphere-v3.toml",
        "presets/chambers-v3.toml",
        "presets/fluid-membranes-v3.toml",
        "presets/giant-3m-v3.toml",
        "presets/multicellular-colonies-v3.toml",
    ];
    for rel in presets {
        let path = workspace_root().join(rel);
        let cfg = load_v3_config(&path, &V3InitOverrides::default())
            .unwrap_or_else(|e| panic!("preset `{rel}` failed validation: {e}"));
        assert!(
            cfg.config().v3.is_some(),
            "preset `{rel}` must validate as field-ecology-v3"
        );
    }
}

#[test]
fn v3_11_init_run_render_parity_and_honest_cuda_refusal() {
    let root = workspace_root();
    let preset = root.join("presets/chambers-v3.toml");
    let tmp = std::env::temp_dir().join(format!("flife_v3_cli_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);

    let init_ckpt = tmp.join("init.v4");
    let out_ckpt_a = tmp.join("run_a.v4");
    let out_ckpt_b = tmp.join("run_b.v4");
    let render_dir = tmp.join("frames");

    let overrides = V3InitOverrides {
        seed: Some(42),
        initial_count: Some(96),
        maximum_count: Some(256),
        grid_size: Some(32),
        ..V3InitOverrides::default()
    };

    let (init_pop, init_digest) =
        init_v3_checkpoint(&preset, &init_ckpt, &overrides).expect("init_v3_checkpoint");
    assert_eq!(init_pop, 96);
    assert!(!init_digest.is_empty());

    let camera = V3CameraStyle {
        width: 128,
        height: 128,
        zoom: 2.0,
        style: V3RenderStyle::Cellular,
        ..V3CameraStyle::default()
    };

    let mut records = Vec::new();
    let dig_a = run_v3_cpu(
        &init_ckpt,
        &V3InitOverrides::default(),
        20,
        10,
        Some(&out_ckpt_a),
        None,
        Some(&render_dir),
        10,
        &camera,
        |r| records.push(r.clone()),
    )
    .expect("run_v3_cpu A");
    assert_eq!(records.len(), 2);
    for rec in &records {
        let total_e = (rec.field_energy + rec.organism_energy).max(1.0);
        let res = rec
            .ledger_residual
            .expect("Reference CPU must report measured INV-03 ledger_residual");
        let rel_res = res.abs() / total_e;
        assert!(
            rel_res < 1e-6,
            "INV-03 relative ledger residual exceeded 1e-6: abs={res} rel={rel_res}"
        );
    }

    // Second run from the same checkpoint without rendering proves INV-09 & bit-exact parity.
    let dig_b = run_v3_cpu(
        &init_ckpt,
        &V3InitOverrides::default(),
        20,
        20,
        Some(&out_ckpt_b),
        None,
        None,
        20,
        &camera,
        |_| {},
    )
    .expect("run_v3_cpu B");
    assert_eq!(
        dig_a, dig_b,
        "INV-09: rendering must not alter scientific digest"
    );

    // INV-14: resuming a Checkpoint v4 with founding overrides must be explicitly refused!
    let bad_resume = run_v3_cpu(
        &out_ckpt_a,
        &V3InitOverrides {
            ab_switches: vec!["fluid=damped".to_owned()],
            ..V3InitOverrides::default()
        },
        5,
        5,
        None,
        None,
        None,
        5,
        &camera,
        |_| {},
    )
    .expect_err("resuming checkpoint v4 with --ab override must refuse (INV-14)");
    assert!(
        matches!(bad_resume, CoreError::IncompatibleCheckpoint { .. }),
        "expected IncompatibleCheckpoint, got {bad_resume:?}"
    );

    let parity = compare_v3_checkpoints(&out_ckpt_a, &out_ckpt_b).expect("parity report");
    assert!(parity.bit_exact, "identical runs must be bit-exact");
    assert_eq!(parity.tick_a, 20);
    assert!(parity.total_energy_rel_diff == 0.0);

    // Render all diagnostic views from the saved Checkpoint v4.
    let epoch = load_v3_epoch_or_ckpt(&out_ckpt_a).expect("load epoch from checkpoint");
    for (name, style) in [
        ("energy.png", V3RenderStyle::RawEnergy),
        ("morph0.png", V3RenderStyle::Morphogen(0)),
        ("vort.png", V3RenderStyle::Vorticity),
    ] {
        let diag_png = tmp.join(name);
        write_epoch_png(
            &epoch,
            &V3CameraStyle {
                width: 96,
                height: 96,
                style,
                ..V3CameraStyle::default()
            },
            &diag_png,
        )
        .expect("write diagnostic png");
        let bytes = std::fs::read(&diag_png).expect("read png");
        assert!(bytes.len() > 64 && &bytes[..8] == b"\x89PNG\r\n\x1a\n");
    }

    // Explicit MissingCapability refusal when CUDA binary is absent (plan §18.5).
    let cuda_err = run_v3_cuda_worker(
        &tmp.join("nonexistent_flife_cuda_v3"),
        &init_ckpt,
        None,
        None,
        10,
        10,
        10,
        0,
        false,
    )
    .expect_err("absent CUDA worker must refuse with MissingCapability");
    assert!(
        matches!(cuda_err, CoreError::MissingCapability { .. }),
        "expected MissingCapability, got {cuda_err:?}"
    );
}

#[test]
fn v3_11_modular_ab_mix_and_match_matrix_executes_cleanly() {
    let preset = workspace_root().join("presets/biosphere-v3.toml");
    // Option A vs Option B mix-and-match combinations must all validate and run conservatively!
    let combos: &[(&str, &[&str])] = &[
        (
            "A-full-projected-skip-recurrent",
            &[
                "fluid=project",
                "morphogens=on",
                "chemotaxis=gated",
                "controller=skip-recurrent",
                "pressure=quadratic",
                "mutations=correlated",
                "division=asymmetric",
                "ambient=biome-mosaic",
                "layout=open",
                "trophics=lytic",
                "hidden=16",
            ],
        ),
        (
            "B-damped-pure-recurrent-cubic-isotropic",
            &[
                "fluid=damped",
                "morphogens=on",
                "chemotaxis=direct",
                "controller=pure-recurrent",
                "pressure=cubic",
                "mutations=isotropic",
                "division=isotropic-bud",
                "ambient=bands",
                "layout=border",
                "trophics=peaceful",
                "hidden=24",
            ],
        ),
        (
            "C-no-fluid-feedforward-skip-linear-neutral",
            &[
                "fluid=off",
                "morphogens=off",
                "controller=feedforward-skip",
                "pressure=linear",
                "division=symmetric",
                "ambient=neutral",
                "layout=maze",
                "trophics=no-senescence",
                "hidden=16",
            ],
        ),
    ];

    let camera = V3CameraStyle::default();
    for (label, switches) in combos {
        let overrides = V3InitOverrides {
            seed: Some(7),
            initial_count: Some(32),
            maximum_count: Some(96),
            grid_size: Some(24),
            ab_switches: switches.iter().map(|s| (*s).to_owned()).collect(),
            ..V3InitOverrides::default()
        };
        let mut max_rel_res = 0.0_f64;
        run_v3_cpu(
            &preset,
            &overrides,
            10,
            10,
            None,
            None,
            None,
            10,
            &camera,
            |rec| {
                let tot = (rec.field_energy + rec.organism_energy).max(1.0);
                let res = rec.ledger_residual.expect("CPU ledger_residual");
                max_rel_res = max_rel_res.max(res.abs() / tot);
            },
        )
        .unwrap_or_else(|e| panic!("A/B combo `{label}` failed: {e}"));
        assert!(
            max_rel_res < 1e-6,
            "A/B combo `{label}` exceeded INV-03 relative ledger tolerance: {max_rel_res}"
        );
    }
}

#[test]
fn v3_11_metal_to_checkpoint_v4_resumes_cleanly_on_cpu_with_honest_ledger() {
    let preset = workspace_root().join("presets/multicellular-colonies-v3.toml");
    let tmp = std::env::temp_dir().join(format!("flife_v3_metal_resume_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let metal_ckpt = tmp.join("after_metal.v4");
    let epoch_dir = tmp.join("epochs");

    let overrides = V3InitOverrides {
        seed: Some(99),
        initial_count: Some(128),
        maximum_count: Some(512),
        grid_size: Some(32),
        ..V3InitOverrides::default()
    };
    let camera = V3CameraStyle::default();
    let mut metal_records = Vec::new();
    match run_v3_metal(
        &preset,
        &overrides,
        25,
        25,
        Some(&metal_ckpt),
        Some(&epoch_dir),
        None,
        25,
        &camera,
        |r| metal_records.push(r.clone()),
    ) {
        Ok(_) => {}
        Err(CoreError::MissingCapability { .. }) => return, // Honest refusal on non-Metal hosts
        Err(e) => panic!("run_v3_metal failed unexpectedly: {e}"),
    }
    assert_eq!(metal_records.len(), 1);
    assert!(
        metal_records[0].ledger_residual.is_none(),
        "GPU fast-path must omit unmeasured ledger_residual instead of fabricating 0.0"
    );
    assert!(
        metal_records[0].signaling_flow > 0.0,
        "64-bit micro-energy signaling accumulator must record positive Flow::Signaling"
    );

    // Resume the Metal-written Checkpoint v4 directly on Reference CPU and prove INV-03 closes!
    let mut cpu_records = Vec::new();
    run_v3_cpu(
        &metal_ckpt,
        &V3InitOverrides::default(),
        10,
        5,
        None,
        None,
        None,
        10,
        &camera,
        |r| cpu_records.push(r.clone()),
    )
    .expect("Reference CPU must resume a Metal-written Checkpoint v4 cleanly");
    assert_eq!(cpu_records.len(), 2);
    assert_eq!(cpu_records[0].tick, 30);
    assert_eq!(cpu_records[1].tick, 35);
    for rec in &cpu_records {
        let tot = (rec.field_energy + rec.organism_energy).max(1.0);
        let res = rec.ledger_residual.expect("CPU resumed ledger_residual");
        assert!(
            res.abs() / tot < 1e-6,
            "resumed CPU INV-03 residual exceeded 1e-6: {res}"
        );
    }
}

#[test]
fn v3_1_batch_render_with_camera_sorts_numerically_across_digit_widths_and_writes_frames_json() {
    use flife_cli::camera::CameraPath;
    use flife_cli::v3_cli::batch_render_v3_epochs_with_camera;

    let preset = workspace_root().join("presets/biosphere-v3.toml");
    let tmp = std::env::temp_dir().join(format!("flife_v3_batch_cam_{}", std::process::id()));
    let in_dir = tmp.join("epochs");
    let out_dir = tmp.join("frames");
    let frames_json = tmp.join("frames.json");
    std::fs::create_dir_all(&in_dir).expect("mkdir epochs");

    // Generate 3 tiny epochs and save with 6-digit vs 7-digit filenames to verify numeric sorting
    let overrides = V3InitOverrides {
        seed: Some(7),
        initial_count: Some(16),
        maximum_count: Some(64),
        grid_size: Some(16),
        ..V3InitOverrides::default()
    };
    let ckpt = tmp.join("seed.v4");
    init_v3_checkpoint(&preset, &ckpt, &overrides).expect("init ckpt");
    let base_ep = load_v3_epoch_or_ckpt(&ckpt).expect("load epoch");

    for (name, tick) in [
        ("epoch_1000000.v3epoch", 1_000_000_u64),
        ("epoch_999998.v3epoch", 999_998_u64),
        ("epoch_999999.v3epoch", 999_999_u64),
    ] {
        let mut ep = base_ep.clone();
        ep.tick = tick;
        std::fs::write(in_dir.join(name), ep.encode_bytes()).expect("write epoch");
    }

    let path = CameraPath::from_json(
        r#"{"keys":[
            {"tick":999998,"center":[8.0,8.0],"zoom":1.0},
            {"tick":1000000,"center":[4.0,12.0],"zoom":3.0}
        ]}"#,
    )
    .expect("parse camera path");

    let cam = V3CameraStyle {
        width: 48,
        height: 48,
        morphogen_overlay_gain: 0.04,
        ..V3CameraStyle::default()
    };
    let records = batch_render_v3_epochs_with_camera(
        &in_dir,
        &out_dir,
        &cam,
        Some(&path),
        None,
        60,
        2,
        Some(&frames_json),
    )
    .expect("batch render with camera");

    assert_eq!(records.len(), 3);
    assert_eq!(
        records.iter().map(|r| r.tick).collect::<Vec<_>>(),
        vec![999_998, 999_999, 1_000_000],
        "epochs crossing 6->7 digits must sort numerically, not lexicographically"
    );
    assert!((records[0].zoom - 1.0).abs() < 1e-6);
    assert!(
        (records[1].zoom - 3.0_f64.sqrt()).abs() < 1e-6,
        "midpoint log-zoom smoothstep should be sqrt(3), got {}",
        records[1].zoom
    );
    assert!(
        (records[1].center[0] - 6.0).abs() < 1e-6 && (records[1].center[1] - 10.0).abs() < 1e-6
    );
    assert!((records[2].zoom - 3.0).abs() < 1e-6);
    assert!(out_dir.join("frame_000002.png").exists());
    let json_text = std::fs::read_to_string(&frames_json).expect("read frames_json");
    assert!(json_text.contains("1000000"));

    // Verify unrecognized --ab error lists newly added keys such as `junctions` and `world-scale`
    let bad_err = init_v3_checkpoint(
        &preset,
        &tmp.join("bad.v4"),
        &V3InitOverrides {
            ab_switches: vec!["not-a-key=1".to_owned()],
            ..V3InitOverrides::default()
        },
    )
    .expect_err("unknown --ab key must error");
    let msg = bad_err.to_string();
    assert!(
        msg.contains("world-scale") && msg.contains("symp-waste"),
        "stale --ab help list: {msg}"
    );
}
