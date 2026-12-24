//! Integration tests for `field-ecology-v4` multicellular biophysics CLI:
//! all 5 presets validate, `--ab KEY=VALUE` switchboard, Checkpoint v6 (`FLV4CK06`)
//! init/resume (`INV-14`), multi-scale & cellular PNG rendering (`INV-09`),
//! numeric tick sorting in batch rendering, and ID-keyed Gate G4 parity.

use std::path::PathBuf;

use flife_cli::v4_cli::{
    V4InitOverrides, batch_render_v4_epochs_with_camera, compare_v4_checkpoints,
    init_v4_checkpoint, load_v4_config, load_v4_epoch_or_ckpt, load_v4_epoch_or_ckpt_with_color,
    parse_v4_style, run_v4_cpu, run_v4_cuda_worker, write_v4_epoch_png,
};
use flife_core::clock::Tick;
use flife_core::{CoreError, ValidatedConfig};
use flife_manim::cellular::{V3CameraStyle, V3RenderStyle};

fn repo_preset(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../presets")
        .join(name)
}

#[test]
fn all_five_v4_presets_validate_and_support_ab_switchboard() {
    for name in [
        "genesis-v4.toml",
        "predation-rings-v4.toml",
        "chambers-v4.toml",
        "matchboard-giant-v4.toml",
        "blooms-v4.toml",
    ] {
        let path = repo_preset(name);
        let text = std::fs::read_to_string(&path).expect("read v4 preset");
        let cfg = ValidatedConfig::from_toml(&text)
            .unwrap_or_else(|e| panic!("preset {name} failed validation: {e}"));
        assert_eq!(cfg.config().model, "field-ecology-v4");
        assert!(cfg.config().v4.is_some());
    }

    // Exercise the modular biophysical ablation switchboard on genesis-v4.toml.
    let switched = load_v4_config(
        &repo_preset("genesis-v4.toml"),
        &V4InitOverrides {
            model: Some("field-ecology-v4-fixed-controller".to_owned()),
            seed: Some(99),
            initial_count: Some(64),
            maximum_count: Some(128),
            grid_size: Some(32),
            world_size: Some(64.0),
            layout: Some("maze".to_owned()),
            ab_switches: vec![
                "adhesion=off".to_owned(),
                "pcp=off".to_owned(),
                "gap=off".to_owned(),
                "predation=off".to_owned(),
                "epi=off".to_owned(),
                "hidden=12".to_owned(),
                "blooms=8".to_owned(),
                "color=trophic".to_owned(),
            ],
        },
    )
    .expect("ab switchboard validates");
    let v4 = switched.config().v4.as_ref().expect("v4");
    assert_eq!(switched.config().model, "field-ecology-v4-fixed-controller");
    assert_eq!(switched.config().controller.hidden_widths, vec![12]);
    assert!(!v4.adhesion.enabled);
    assert!(!v4.adhesion.pcp_enabled);
    assert!(!v4.gap_junctions.enabled);
    assert!(!v4.trophics.predation_enabled);
    assert!(!v4.epigenetics.enabled);
    assert_eq!(v4.ambient.bloom_count, 8);
    assert_eq!(v4.visual.color_mode, "trophic");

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
fn v4_cli_init_run_render_multiscale_batch_numeric_sort_and_parity_end_to_end() {
    let tmp = std::env::temp_dir().join(format!("flife_v4_cli_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let ckpt0 = tmp.join("seed.v6");
    let ckpt_a = tmp.join("run_a.v6");
    let ckpt_b = tmp.join("run_b.v6");
    let epoch_dir = tmp.join("epochs");
    let batch_out = tmp.join("batch_frames");
    let png_multi = tmp.join("multiscale.png");
    let png_cell = tmp.join("cellular.png");

    let overrides = V4InitOverrides {
        seed: Some(777),
        initial_count: Some(64),
        maximum_count: Some(128),
        grid_size: Some(32),
        world_size: Some(48.0),
        ab_switches: vec!["hidden=12".to_owned(), "blooms=4".to_owned()],
        ..V4InitOverrides::default()
    };
    let (dig0, bytes0, pop0) =
        init_v4_checkpoint(&repo_preset("genesis-v4.toml"), &ckpt0, &overrides).expect("init ckpt");
    assert_eq!(pop0, 64);
    assert!(bytes0 > 1024);
    assert!(!dig0.is_empty());

    // INV-14: resuming a Checkpoint v6 with founding overrides must be refused.
    let cam = V3CameraStyle {
        width: 128,
        height: 128,
        style: V3RenderStyle::Multiscale,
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
        "resuming Checkpoint v6 with founding overrides must fail (INV-14)"
    );

    // Run twice from identical seed checkpoint and confirm bit-exact determinism.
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
        assert!(
            res.abs() <= 1e-4 && (res.abs() / total) <= 1e-6,
            "INV-03 ledger residual at tick {} was {res:.3e} (rel={:.3e})",
            r.tick,
            res.abs() / total,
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
    assert!(parity.max_expressed_chem_diff == 0.0);
    assert!(parity.mean_position_diff == 0.0);

    // Render multiscale and cellular PNGs directly from Checkpoint v6.
    let ep = load_v4_epoch_or_ckpt(&ckpt_a).expect("load ckpt as epoch");
    assert_eq!(
        parse_v4_style("multiscale").expect("multiscale"),
        V3RenderStyle::Multiscale
    );
    write_v4_epoch_png(&ep, &cam, &png_multi).expect("write multiscale png");
    let cam_cell = V3CameraStyle {
        style: V3RenderStyle::Cellular,
        ..cam
    };
    write_v4_epoch_png(&ep, &cam_cell, &png_cell).expect("write cellular png");
    assert!(
        std::fs::read(&png_multi)
            .expect("read multi png")
            .starts_with(b"\x89PNG")
    );
    assert!(
        std::fs::read(&png_cell)
            .expect("read cell png")
            .starts_with(b"\x89PNG")
    );

    // Verify numeric tick ordering across 6-digit vs 7-digit boundary (999990 < 1000000).
    let raw_ep = std::fs::read(epoch_dir.join("epoch_0000003.v4epoch")).expect("read epoch 3");
    let mut ep_hi = flife_render::v4_projection::V4RenderEpoch::decode_bytes(&raw_ep).expect("dec");
    let sort_dir = tmp.join("sort_epochs");
    std::fs::create_dir_all(&sort_dir).expect("mkdir");
    ep_hi.base.tick = 999_990;
    std::fs::write(sort_dir.join("epoch_999990.v4epoch"), ep_hi.encode_bytes()).expect("w1");
    ep_hi.base.tick = 1_000_000;
    std::fs::write(sort_dir.join("epoch_1000000.v4epoch"), ep_hi.encode_bytes()).expect("w2");

    let batch =
        batch_render_v4_epochs_with_camera(&sort_dir, &batch_out, &cam, None, None, 60, 2, None)
            .expect("batch render");
    assert_eq!(batch.len(), 2);
    assert_eq!(
        batch[0].tick, 999_990,
        "numeric sort must put 999990 before 1000000"
    );
    assert_eq!(batch[1].tick, 1_000_000);

    // Parity refuses mismatched grid sizes & detects ID-matched chemistry divergence under index shift.
    let ckpt_big = tmp.join("big_grid.v6");
    init_v4_checkpoint(
        &repo_preset("genesis-v4.toml"),
        &ckpt_big,
        &V4InitOverrides {
            seed: Some(777),
            initial_count: Some(16),
            maximum_count: Some(32),
            grid_size: Some(48),
            world_size: Some(48.0),
            ab_switches: vec!["hidden=12".to_owned()],
            ..V4InitOverrides::default()
        },
    )
    .expect("init 48x48 ckpt");
    assert!(
        compare_v4_checkpoints(&ckpt_a, &ckpt_big).is_err(),
        "parity comparison must refuse mismatched grid sizes"
    );

    let mut world_shifted =
        flife_engine::v4_world::V4World::decode_checkpoint_v6(&std::fs::read(&ckpt_a).expect("r"))
            .expect("dec");
    let mut orgs = world_shifted.organisms().to_vec();
    assert!(orgs.len() >= 3);
    orgs.remove(0);
    orgs[1].expressed_chem = [
        -orgs[1].expressed_chem[0],
        -orgs[1].expressed_chem[1],
        orgs[1].expressed_chem[2],
        orgs[1].expressed_chem[3],
    ];
    let tick_val = world_shifted.tick();
    let next_id = world_shifted.next_org_id_raw();
    world_shifted
        .replace_state(Tick::new(tick_val.get()), next_id, orgs)
        .expect("replace shifted");
    let ckpt_shifted = tmp.join("shifted.v6");
    std::fs::write(&ckpt_shifted, world_shifted.encode_checkpoint_v6()).expect("write shifted");
    let shifted_parity = compare_v4_checkpoints(&ckpt_a, &ckpt_shifted).expect("shifted parity");
    assert!(
        shifted_parity.max_expressed_chem_diff > 1e-3,
        "ID-keyed parity must detect chemistry diff after index shift (got {})",
        shifted_parity.max_expressed_chem_diff
    );

    // Presentation-only --color re-projection works on Checkpoint v6 and refuses invalid modes.
    let ep_expr = load_v4_epoch_or_ckpt_with_color(&ckpt_a, Some("expressed")).expect("expressed");
    let ep_troph = load_v4_epoch_or_ckpt_with_color(&ckpt_a, Some("trophic")).expect("trophic");
    assert_eq!(ep_expr.base.cells.len(), ep_troph.base.cells.len());
    assert!(load_v4_epoch_or_ckpt_with_color(&ckpt_a, Some("bogus")).is_err());

    // Plan §18.5: --dual-gpu must explicitly refuse with MissingCapability rather than silently running 1-GPU.
    assert!(matches!(
        run_v4_cuda_worker(&ckpt_a, &ckpt_a, None, None, 1, 1, 0, 0, true),
        Err(CoreError::MissingCapability { .. })
    ));
}
