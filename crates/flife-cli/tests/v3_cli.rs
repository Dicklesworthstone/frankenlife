//! End-to-end tests for `flife v3` CLI orchestration, Checkpoint v4 handoff,
//! Voronoi cellular PNG rendering, cross-backend parity, and honest CUDA
//! capability refusal (`V3-11`, `INV-03`, `INV-09`).

use std::path::PathBuf;

use flife_cli::v3_cli::{
    V3InitOverrides, compare_v3_checkpoints, init_v3_checkpoint, load_v3_config,
    load_v3_epoch_or_ckpt, run_v3_cpu, run_v3_cuda_worker, write_epoch_png,
};
use flife_core::CoreError;
use flife_manim::cellular::{V3CameraStyle, V3RenderStyle};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn v3_11_all_four_flagship_presets_load_and_validate() {
    let presets = [
        "presets/biosphere-v3.toml",
        "presets/chambers-v3.toml",
        "presets/fluid-membranes-v3.toml",
        "presets/giant-3m-v3.toml",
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
    let tmp = std::env::temp_dir().join(format!(
        "flife_v3_cli_test_{}",
        std::process::id()
    ));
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
        Some(&render_dir),
        10,
        &camera,
        |r| records.push(r.clone()),
    )
    .expect("run_v3_cpu A");
    assert_eq!(records.len(), 2);
    for rec in &records {
        let total_e = (rec.field_energy + rec.organism_energy).max(1.0);
        let rel_res = rec.ledger_residual.abs() / total_e;
        assert!(
            rel_res < 1e-6,
            "INV-03 relative ledger residual exceeded 1e-6: abs={} rel={rel_res}",
            rec.ledger_residual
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
        20,
        &camera,
        |_| {},
    )
    .expect("run_v3_cpu B");
    assert_eq!(dig_a, dig_b, "INV-09: rendering must not alter scientific digest");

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
            10,
            &camera,
            |rec| {
                let tot = (rec.field_energy + rec.organism_energy).max(1.0);
                max_rel_res = max_rel_res.max(rec.ledger_residual.abs() / tot);
            },
        )
        .unwrap_or_else(|e| panic!("A/B combo `{label}` failed: {e}"));
        assert!(
            max_rel_res < 1e-6,
            "A/B combo `{label}` exceeded INV-03 relative ledger tolerance: {max_rel_res}"
        );
    }
}
