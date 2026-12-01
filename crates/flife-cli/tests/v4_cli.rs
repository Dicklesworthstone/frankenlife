//! `V4-05` integration tests: V4 starter presets validation, modular `--ab KEY=VALUE`
//! switchboard, Checkpoint v5 init/resume (`INV-14`), Voronoi cellular + protease PNG
//! rendering (`INV-09`), numeric tick sorting in batch rendering, and Gate G4 parity.

use std::path::PathBuf;

use flife_cli::v4_cli::{
    V4InitOverrides, batch_render_v4_epochs_with_camera, compare_v4_checkpoints,
    init_v4_checkpoint, load_v4_config, load_v4_epoch_or_ckpt, parse_v4_style, run_v4_cpu,
    write_v4_epoch_png,
};
use flife_core::ValidatedConfig;
use flife_manim::cellular::{V3CameraStyle, V3RenderStyle};

fn repo_preset(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../presets")
        .join(name)
}

#[test]
fn all_four_v4_starter_presets_validate_and_support_ab_switchboard() {
    for name in [
        "genesis-v4.toml",
        "predation-rings-v4.toml",
        "chambers-v4.toml",
        "matchboard-giant-v4.toml",
    ] {
        let path = repo_preset(name);
        let text = std::fs::read_to_string(&path).expect("read v4 preset");
        let cfg = ValidatedConfig::from_toml(&text)
            .unwrap_or_else(|e| panic!("preset {name} failed validation: {e}"));
        assert_eq!(cfg.config().model, "field-ecology-v4");
        assert!(cfg.inv08_pure_field(), "{name} default must be INV-08 pure-field");
        assert!(cfg.config().v4.is_some());
    }

    // Exercise the full modular Option A/B switchboard on genesis-v4.toml.
    let switched = load_v4_config(
        &repo_preset("genesis-v4.toml"),
        &V4InitOverrides {
            model: Some("field-ecology-v4-chemistry-only".to_owned()),
            seed: Some(99),
            initial_count: Some(64),
            maximum_count: Some(128),
            grid_size: Some(32),
            layout: Some("maze".to_owned()),
            ab_switches: vec![
                "retina=pinhole".to_owned(),
                "mechanics=inertial".to_owned(),
                "anchor=0.0".to_owned(),
                "sterics=hard-core".to_owned(),
                "morph-mode=secrete-only".to_owned(),
                "lytic-release=0.0".to_owned(),
                "protease=off".to_owned(),
                "epigenetics=static".to_owned(),
                "brain=16x16".to_owned(),
                "color=lineage".to_owned(),
            ],
        },
    )
    .expect("ab switchboard validates");
    let v4 = switched.config().v4.as_ref().expect("v4");
    assert_eq!(switched.config().model, "field-ecology-v4-chemistry-only");
    assert_eq!(switched.config().controller.hidden_widths, vec![16, 16]);
    assert_eq!(v4.retina.mode, "pinhole");
    assert_eq!(v4.mechanics.mode, "inertial");
    assert!((v4.mechanics.anchor_drag_gain - 0.0).abs() < 1e-12);
    assert_eq!(v4.sterics.mode, "hard-core");
    assert!(!switched.inv08_pure_field());
    assert_eq!(v4.morphogens.sculpt_mode, "secrete-only");
    assert!((v4.trophics.lytic_release_fraction - 0.0).abs() < 1e-12);
    assert!(!v4.trophics.protease_enabled);
    assert!(!v4.epigenetics.metabolic_differentiation);
    assert_eq!(v4.visual.color_mode, "lineage");

    // Unknown --ab key must fail explicitly.
    assert!(
        load_v4_config(
            &repo_preset("genesis-v4.toml"),
            &V4InitOverrides {
                ab_switches: vec!["nonexistent-knob=1".to_owned()],
                ..V4InitOverrides::default()
            }
        )
        .is_err()
    );
}

#[test]
fn v4_cli_init_run_render_protease_batch_numeric_sort_and_parity_end_to_end() {
    let tmp = std::env::temp_dir().join(format!("flife_v4_cli_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let ckpt0 = tmp.join("seed.v5");
    let ckpt_a = tmp.join("run_a.v5");
    let ckpt_b = tmp.join("run_b.v5");
    let epoch_dir = tmp.join("epochs");
    let batch_out = tmp.join("batch_frames");
    let png_cell = tmp.join("cellular.png");
    let png_prot = tmp.join("protease.png");

    let overrides = V4InitOverrides {
        seed: Some(777),
        initial_count: Some(48),
        maximum_count: Some(96),
        grid_size: Some(24),
        ab_switches: vec!["brain=16x12".to_owned()],
        ..V4InitOverrides::default()
    };
    let (dig0, bytes0, pop0) =
        init_v4_checkpoint(&repo_preset("genesis-v4.toml"), &ckpt0, &overrides).expect("init ckpt");
    assert_eq!(pop0, 48);
    assert!(bytes0 > 1024);
    assert!(!dig0.is_empty());

    // INV-14: resuming a checkpoint with founding overrides must be refused.
    let cam = V3CameraStyle {
        width: 128,
        height: 128,
        style: V3RenderStyle::Cellular,
        ..V3CameraStyle::default()
    };
    assert!(
        run_v4_cpu(
            &ckpt0,
            &V4InitOverrides {
                seed: Some(1),
                ..V4InitOverrides::default()
            },
            2,
            2,
            None,
            None,
            None,
            2,
            &cam,
            |_| {},
        )
        .is_err(),
        "resuming Checkpoint v5 with founding overrides must fail (INV-14)"
    );

    // Run twice from identical seed checkpoint and confirm bit-exact Gate G4 parity.
    let mut records_a = Vec::new();
    let dig_a = run_v4_cpu(
        &ckpt0,
        &V4InitOverrides::default(),
        6,
        3,
        Some(&ckpt_a),
        Some(&epoch_dir),
        None,
        3,
        &cam,
        |rec| records_a.push(rec.clone()),
    )
    .expect("run A");
    assert_eq!(records_a.len(), 2);
    assert_eq!(records_a.last().expect("last").tick, 6);
    for r in &records_a {
        let res = r.ledger_residual.expect("cpu residual");
        let total = (r.field_energy + r.organism_energy).max(1.0);
        // F32 field rounding across 24x24 cells is O(1e-6) absolute (~1e-9 relative), well inside ResidualBudget (1e-4 abs, 2e-5 rel).
        assert!(
            res.abs() <= 1e-5 && (res.abs() / total) <= 1e-7,
            "INV-03 ledger residual at tick {} was {res:.3e} (rel={:.3e}, field={}, org={})",
            r.tick,
            res.abs() / total,
            r.field_energy,
            r.organism_energy
        );
    }

    let dig_b = run_v4_cpu(
        &ckpt0,
        &V4InitOverrides::default(),
        6,
        6,
        Some(&ckpt_b),
        None,
        None,
        6,
        &cam,
        |_| {},
    )
    .expect("run B");
    assert_eq!(dig_a, dig_b);

    let parity = compare_v4_checkpoints(&ckpt_a, &ckpt_b).expect("parity");
    assert!(parity.bit_exact);
    assert_eq!(parity.tick_a, 6);
    assert_eq!(parity.pop_a, parity.pop_b);
    assert!(parity.total_energy_rel_diff == 0.0);
    assert!(parity.max_protease_diff == 0.0);
    assert!(parity.max_expressed_aff_diff == 0.0);

    // Render cellular and protease PNGs directly from Checkpoint v5.
    let ep = load_v4_epoch_or_ckpt(&ckpt_a).expect("load ckpt as epoch");
    write_v4_epoch_png(&ep, &cam, &png_cell).expect("write cellular png");
    let prot_style = parse_v4_style("protease").expect("protease style");
    assert_eq!(prot_style, V3RenderStyle::Protease);
    let cam_prot = V3CameraStyle {
        style: prot_style,
        ..cam
    };
    write_v4_epoch_png(&ep, &cam_prot, &png_prot).expect("write protease png");
    assert!(std::fs::read(&png_cell).expect("read cell png").starts_with(b"\x89PNG"));
    assert!(std::fs::read(&png_prot).expect("read prot png").starts_with(b"\x89PNG"));

    // Verify numeric tick ordering across 6-digit vs 7-digit boundary (999990 < 1000000).
    let raw_ep = std::fs::read(epoch_dir.join("epoch_0000003.v4epoch")).expect("read epoch 3");
    let mut ep_hi = flife_render::v4_projection::V4RenderEpoch::decode_bytes(&raw_ep).expect("dec");
    let sort_dir = tmp.join("sort_epochs");
    std::fs::create_dir_all(&sort_dir).expect("mkdir");
    ep_hi.base.tick = 999_990;
    std::fs::write(sort_dir.join("epoch_999990.v4epoch"), ep_hi.encode_bytes()).expect("w1");
    ep_hi.base.tick = 1_000_000;
    std::fs::write(sort_dir.join("epoch_1000000.v4epoch"), ep_hi.encode_bytes()).expect("w2");

    let batch = batch_render_v4_epochs_with_camera(
        &sort_dir,
        &batch_out,
        &cam,
        None,
        None,
        60,
        2,
        None,
    )
    .expect("batch render");
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].tick, 999_990, "numeric sort must put 999990 before 1000000");
    assert_eq!(batch[1].tick, 1_000_000);
}
