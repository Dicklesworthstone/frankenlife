//! Integration tests for `field-ecology-v5` CLI:
//! all 3 V5 presets validate, modular `--ab KEY=VALUE` switchboard, Checkpoint v7
//! (`FLV5CK07`) init/resume (`INV-14`), Reference CPU vs Apple Metal Gate G4 resume
//! continuity, pure `INV-09` darkfield rendering at both 1× wide and 24× off-screen-edge
//! macro zooms, presentation-only `--color` re-projection, numeric batch tick sorting,
//! and `v5 stats` telemetry/digest reporting.

use std::path::PathBuf;

use flife_cli::v5_cli::{
    V5InitOverrides, V5RunOptions, batch_render_v5_epochs_with_camera, init_v5_checkpoint,
    load_v5_config, load_v5_epoch_or_ckpt_with_color, parse_v5_style, run_v5_world,
    v5_checkpoint_stats, write_v5_epoch_png,
};
use flife_core::ValidatedConfig;
use flife_manim::v5_darkfield::{V5CameraStyle, V5RenderStyle};
use flife_render::v5_projection::V5RenderEpoch;

fn repo_preset(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../presets")
        .join(name)
}

#[test]
fn all_three_v5_presets_validate_and_support_ab_switchboard() {
    for name in ["genesis-v5.toml", "pelagic-v5.toml", "chambers-v5.toml"] {
        let path = repo_preset(name);
        let text = std::fs::read_to_string(&path).expect("read v5 preset");
        let cfg = ValidatedConfig::from_toml(&text)
            .unwrap_or_else(|e| panic!("preset {name} failed validation: {e}"));
        assert_eq!(cfg.config().model, "field-ecology-v5");
        assert!(cfg.config().v5.is_some());
    }

    let (switched, _) = load_v5_config(
        &repo_preset("genesis-v5.toml"),
        &V5InitOverrides {
            model: Some("field-ecology-v5-fixed-controller".to_owned()),
            seed: Some(99),
            initial_count: Some(64),
            maximum_count: Some(256),
            grid_size: Some(32),
            world_size: Some(64.0),
            layout: Some("chambers".to_owned()),
            ab_switches: vec![
                "bonds=off".to_owned(),
                "far_vision=off".to_owned(),
                "mechanics.anisotropic_drag_ratio=1.0".to_owned(),
                "predation=off".to_owned(),
                "mechanics.gravity=2.5".to_owned(),
                "color=role".to_owned(),
            ],
        },
    )
    .expect("ab switchboard validates");
    let v5 = switched.config().v5.as_ref().expect("v5");
    assert_eq!(switched.config().model, "field-ecology-v5-fixed-controller");
    assert!(!v5.bonds.enabled);
    assert!(!v5.vision.far_vision_enabled);
    assert!((v5.mechanics.anisotropic_drag_ratio - 1.0).abs() < 1e-12);
    assert!(!v5.ecology.predation_enabled);
    assert!((v5.mechanics.gravity - 2.5).abs() < 1e-12);
    assert_eq!(v5.environment.layout, "chambers");
    assert_eq!(v5.visual.color_mode, "role");

    // Unknown --ab key must fail explicitly.
    assert!(
        load_v5_config(
            &repo_preset("genesis-v5.toml"),
            &V5InitOverrides {
                ab_switches: vec!["bogus-v5-knob=1".to_owned()],
                ..V5InitOverrides::default()
            }
        )
        .is_err()
    );
}

#[test]
fn v5_cli_init_run_stats_render_edge_zoom_and_numeric_batch_sort() {
    let tmp = std::env::temp_dir().join(format!("flife_v5_cli_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let ckpt0 = tmp.join("seed.fl5");
    let ckpt_cpu = tmp.join("cpu_end.fl5");
    let ckpt_metal = tmp.join("metal_end.fl5");
    let epoch_dir = tmp.join("epochs");
    let batch_out = tmp.join("batch_frames");
    let png_wide = tmp.join("wide.png");
    let png_edge_zoom = tmp.join("edge_zoom.png");
    let png_raw = tmp.join("raw_energy.png");

    let overrides = V5InitOverrides {
        seed: Some(707),
        initial_count: Some(48),
        maximum_count: Some(256),
        grid_size: Some(32),
        world_size: Some(64.0),
        ..V5InitOverrides::default()
    };
    let (tick0, pop0, dig0) =
        init_v5_checkpoint(&repo_preset("genesis-v5.toml"), &ckpt0, &overrides).expect("init ckpt");
    assert_eq!(tick0, 0);
    assert_eq!(pop0, 48);
    assert!(dig0.starts_with("sha256:") && dig0.len() == 71);

    // INV-14: resuming a Checkpoint v7 with founding overrides must be refused.
    let run_opts = V5RunOptions {
        backend: "cpu".to_owned(),
        ticks: 4,
        every: 2,
        out_ckpt: Some(ckpt_cpu.clone()),
        ckpt_dir: None,
        ckpt_every: 0,
        epoch_dir: Some(epoch_dir.clone()),
        render_dir: None,
        render_every: 2,
        color_mode: "expressed".to_owned(),
        camera: V5CameraStyle {
            width: 128,
            height: 128,
            ..V5CameraStyle::default()
        },
    };
    assert!(
        run_v5_world(
            &ckpt0,
            &V5InitOverrides {
                seed: Some(12345),
                ..V5InitOverrides::default()
            },
            &run_opts,
            |_| {},
        )
        .is_err(),
        "resuming Checkpoint v7 with founding overrides must fail (INV-14)"
    );

    // Run CPU reference and verify INV-03 closure on every reported tick.
    let mut cpu_records = Vec::new();
    let cpu_final = run_v5_world(&ckpt0, &V5InitOverrides::default(), &run_opts, |r| {
        cpu_records.push(r.clone());
    })
    .expect("cpu run");
    assert_eq!(cpu_final.tick, 4);
    assert!(!cpu_records.is_empty());
    for rec in &cpu_records {
        let res = rec.ledger_residual.expect("cpu reports ledger_residual");
        let total = (rec.field_energy + rec.organism_energy).max(1.0);
        assert!(
            res.abs() / total < 1e-6,
            "INV-03 relative residual too large at tick {}: {:.3e}",
            rec.tick,
            res.abs() / total
        );
    }

    // Run Metal GPU from the exact same Checkpoint v7 (ensuring initial_tick & next_org_id wiring
    // works identically when resuming from a non-zero checkpoint too!).
    let metal_opts = V5RunOptions {
        backend: "metal".to_owned(),
        ticks: 4,
        every: 4,
        out_ckpt: Some(ckpt_metal.clone()),
        epoch_dir: None,
        render_every: 0,
        ..run_opts.clone()
    };
    let metal_final =
        run_v5_world(&ckpt0, &V5InitOverrides::default(), &metal_opts, |_| {}).expect("metal run");
    assert_eq!(metal_final.tick, 4);
    assert_eq!(metal_final.population, cpu_final.population);
    let e_cpu = cpu_final.field_energy + cpu_final.organism_energy;
    let e_metal = metal_final.field_energy + metal_final.organism_energy;
    let rel_e = (e_cpu - e_metal).abs() / e_cpu.max(1.0);
    assert!(
        rel_e < 1e-3,
        "CPU vs Metal energy diverged: cpu={e_cpu:.4} metal={e_metal:.4} rel={rel_e:.3e}"
    );

    // Resuming from tick 4 on Metal must advance to tick 8 (regression test for swapped tick/id args).
    let ckpt_metal_8 = tmp.join("metal_8.fl5");
    let resume_opts = V5RunOptions {
        out_ckpt: Some(ckpt_metal_8.clone()),
        ..metal_opts
    };
    let resumed = run_v5_world(
        &ckpt_metal,
        &V5InitOverrides::default(),
        &resume_opts,
        |_| {},
    )
    .expect("metal resume from tick 4");
    assert_eq!(resumed.tick, 8);

    // Check `v5 stats` report including canonical digest.
    let stats = v5_checkpoint_stats(&ckpt_cpu).expect("v5 stats");
    assert_eq!(stats.tick, 4);
    assert!(stats.digest.starts_with("sha256:") && stats.digest.len() == 71);
    assert_eq!(stats.population, cpu_final.population as usize);

    // Render 1× wide, 24× extreme off-screen corner zoom (regression test for negative-isize cast),
    // and Gate G5 RawEnergy view.
    let ep_expr =
        load_v5_epoch_or_ckpt_with_color(&ckpt_cpu, Some("expressed")).expect("expressed");
    let ep_role = load_v5_epoch_or_ckpt_with_color(&ckpt_cpu, Some("role")).expect("role");
    assert_eq!(ep_expr.cells.len(), ep_role.cells.len());
    assert!(load_v5_epoch_or_ckpt_with_color(&ckpt_cpu, Some("bogus")).is_err());

    let cam_wide = V5CameraStyle {
        width: 128,
        height: 128,
        style: parse_v5_style("darkfield").expect("darkfield"),
        ..V5CameraStyle::default()
    };
    write_v5_epoch_png(&ep_expr, &cam_wide, &png_wide).expect("wide png");
    assert!(
        std::fs::read(&png_wide)
            .expect("read wide")
            .starts_with(b"\x89PNG")
    );

    let cam_edge = V5CameraStyle {
        width: 128,
        height: 128,
        center: Some([2.0, 2.0]),
        zoom: 24.0,
        style: V5RenderStyle::Darkfield,
        ..V5CameraStyle::default()
    };
    write_v5_epoch_png(&ep_role, &cam_edge, &png_edge_zoom).expect("edge zoom png");
    assert!(
        std::fs::read(&png_edge_zoom)
            .expect("read edge")
            .starts_with(b"\x89PNG")
    );

    let cam_raw = V5CameraStyle {
        width: 128,
        height: 128,
        style: parse_v5_style("raw-energy").expect("raw-energy"),
        ..V5CameraStyle::default()
    };
    write_v5_epoch_png(&ep_expr, &cam_raw, &png_raw).expect("raw energy png");
    assert!(
        std::fs::read(&png_raw)
            .expect("read raw")
            .starts_with(b"\x89PNG")
    );

    // Numeric tick sort regression across 6-digit vs 7-digit boundary (999990 < 1000000).
    let raw_ep = std::fs::read(epoch_dir.join("epoch_000001.v5epoch")).expect("read epoch 1");
    let mut ep_hi = V5RenderEpoch::from_bytes(&raw_ep).expect("decode v5epoch");
    let sort_dir = tmp.join("sort_epochs");
    std::fs::create_dir_all(&sort_dir).expect("mkdir sort");
    ep_hi.tick = 999_990;
    std::fs::write(sort_dir.join("epoch_999990.v5epoch"), ep_hi.to_bytes()).expect("w1");
    ep_hi.tick = 1_000_000;
    std::fs::write(sort_dir.join("epoch_1000000.v5epoch"), ep_hi.to_bytes()).expect("w2");

    let batch = batch_render_v5_epochs_with_camera(
        &sort_dir, &batch_out, &cam_wide, None, None, None, 60, 2, None,
    )
    .expect("batch render");
    assert_eq!(batch.len(), 2);
    assert_eq!(
        batch[0].tick, 999_990,
        "numeric sort must put 999990 before 1000000"
    );
    assert_eq!(batch[1].tick, 1_000_000);
}
