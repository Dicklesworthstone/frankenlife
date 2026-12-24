//! End-to-end CLI, Preset Validation, INV-14 Refusal, Scorecard, and Power-Diagram
//! Renderer tests for `field-ecology-v6` ("Continuum Protoplasm").

use std::path::PathBuf;

use flife_cli::v6_cli::{
    V6InitOverrides, V6RunOptions, init_v6_checkpoint, load_v6_epoch_or_ckpt_with_color,
    parse_v6_style, run_v6_world, score_v6_checkpoint, write_v6_epoch_png,
};
use flife_core::ValidatedConfig;
use flife_manim::v6_protoplasm::{V6CameraStyle, V6RenderStyle};

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn v6_all_presets_validate_cleanly() {
    let root = repo_root();
    for name in [
        "presets/protoplasm-v6.toml",
        "presets/kimchi-moats-v6.toml",
        "presets/sunlight-garden-v6.toml",
    ] {
        let raw = std::fs::read_to_string(root.join(name)).expect(name);
        let validated = ValidatedConfig::from_toml(&raw).expect(name);
        assert_eq!(validated.config().model, "field-ecology-v6");
        assert!(validated.config().v6.is_some());
    }
}

#[test]
fn v6_cli_init_inv14_metal_run_score_and_protoplasm_render() {
    let root = repo_root();
    let preset = root.join("presets/protoplasm-v6.toml");
    let tmp = std::env::temp_dir().join(format!("flife_v6_cli_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");
    let ckpt0 = tmp.join("t0.flv6");
    let ckpt1 = tmp.join("t32.flv6");

    let ov = V6InitOverrides {
        seed: Some(4242),
        initial_count: Some(400),
        maximum_count: Some(2048),
        grid_size: Some(48),
        world_size: Some(96.0),
        ab_switches: vec!["chem_force=12.0".into(), "adh_kin=20.0".into()],
        ..V6InitOverrides::default()
    };

    let (t0, pop0, _) = init_v6_checkpoint(&preset, &ckpt0, &ov).expect("init_v6_checkpoint");
    assert_eq!(t0, 0);
    assert_eq!(pop0, 400);

    // INV-14 refusal: mutating a sealed Checkpoint v8 must be rejected
    let bad_opts = V6RunOptions {
        backend: "cpu".into(),
        ticks: 2,
        every: 2,
        out_ckpt: None,
        ckpt_dir: None,
        ckpt_every: 0,
        epoch_dir: None,
        render_dir: None,
        render_every: 0,
        color_mode: "expressed".into(),
        camera: V6CameraStyle::default(),
    };
    let mut dummy = |_: &_| {};
    let err = run_v6_world(
        &ckpt0,
        &V6InitOverrides {
            ab_switches: vec!["chem=off".into()],
            ..V6InitOverrides::default()
        },
        &bad_opts,
        &mut dummy,
    )
    .expect_err("INV-14 must reject --ab on sealed checkpoint");
    assert!(err.to_string().contains("INV-14"), "unexpected err: {err}");

    // Run 32 ticks on Metal GPU
    let opts = V6RunOptions {
        backend: "metal".into(),
        ticks: 32,
        every: 16,
        out_ckpt: Some(ckpt1.clone()),
        ckpt_dir: None,
        ckpt_every: 0,
        epoch_dir: None,
        render_dir: None,
        render_every: 0,
        color_mode: "expressed".into(),
        camera: V6CameraStyle::default(),
    };
    let mut records = Vec::new();
    let digest = run_v6_world(&ckpt0, &V6InitOverrides::default(), &opts, |r| {
        records.push(r.clone());
    })
    .expect("metal run");
    assert!(!digest.is_empty());
    assert_eq!(records.len(), 2);
    assert_eq!(records[1].tick, 32);

    // Score Checkpoint v8 with deterministic 5-Axis Emergence Scorecard
    let sc = score_v6_checkpoint(&ckpt1).expect("score ckpt1");
    assert_eq!(sc.tick, 32);
    assert!(sc.population > 100);
    assert!(sc.composite_lifelike_score.is_finite());
    assert!(sc.field_energy > 0.0 && sc.organism_energy > 0.0);

    // Render all styles (protoplasm, field-overlay, raw-energy, raw-fluid) and seam zoom
    for (style_name, color_mode, zoom, center) in [
        ("protoplasm", "expressed", 1.0, None),
        ("protoplasm", "layer", 6.0, Some([0.0, 0.0])),
        ("field-overlay", "genome", 2.0, Some([48.0, 48.0])),
        ("raw-energy", "size", 1.0, None),
        ("raw-fluid", "trophic", 1.0, None),
    ] {
        let ep = load_v6_epoch_or_ckpt_with_color(&ckpt1, Some(color_mode)).expect("load ep");
        let out_png = tmp.join(format!("test_{style_name}_{color_mode}.png"));
        let cam = V6CameraStyle {
            width: 256,
            height: 256,
            center,
            zoom,
            style: parse_v6_style(style_name).expect("parse style"),
            show_barriers: true,
            field_overlay_alpha: 0.4,
        };
        write_v6_epoch_png(&ep, &out_png, &cam).expect("write png");
        let meta = std::fs::metadata(&out_png).expect("png meta");
        assert!(meta.len() > 200, "png too small for {style_name}");
    }

    assert_eq!(
        parse_v6_style("protoplasm").expect("style"),
        V6RenderStyle::Protoplasm
    );
}
