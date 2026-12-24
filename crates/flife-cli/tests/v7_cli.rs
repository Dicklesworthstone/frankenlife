//! End-to-end integration test for `flife v7`:
//! - preset validation + Checkpoint v10 init + `--ab KEY=VALUE` switches
//! - Metal GPU run + deterministic un-gameable scorecard (including lumen detection)
//! - Head-to-head neutral-arena Darwinian tournament (`early.flv7` vs `late.flv7`)
//! - Direct GPU PNG rendering (`darkfield` + `organic-voronoi`) & piped MP4 `batch-render`

use std::path::PathBuf;

use flife_backend_metal::v7::{V7ColorMode, V7RenderStyle};
use flife_cli::v7_cli::{
    V7InitOverrides, V7RunOptions, batch_render_v7_video, init_v7_checkpoint, render_v7_ckpt_png,
    run_v7_tournament, run_v7_world, score_v7_checkpoint,
};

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
fn v7_cli_end_to_end_presets_run_score_tournament_and_gpu_render() {
    let root = repo_root();
    let dir = std::env::temp_dir().join(format!("flife_v7_cli_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);

    // 1. Validate all 3 flagship V7 presets load cleanly via init_v7_checkpoint (scaled down for fast test)
    for name in [
        "neural-kimchi-v7.toml",
        "sunlight-garden-v7.toml",
        "baffles-ecosystem-v7.toml",
    ] {
        let preset = root.join("presets").join(name);
        let ckpt = dir.join(format!("{name}.flv7"));
        let ov = V7InitOverrides {
            initial_count: Some(500),
            maximum_count: Some(4096),
            grid_size: Some(48),
            world_size: Some(96.0),
            ..V7InitOverrides::default()
        };
        let w = init_v7_checkpoint(&preset, &ckpt, &ov).expect("init v7 preset");
        assert_eq!(w.organisms().len(), 500);
        assert!(ckpt.exists());
    }

    // 2. Run 200 ticks on Apple Silicon Metal with --ab switches and periodic preview PNG
    let preset = root.join("presets").join("neural-kimchi-v7.toml");
    let early_ckpt = dir.join("early.flv7");
    let late_ckpt = dir.join("late.flv7");
    let preview_dir = dir.join("previews");
    let ov_early = V7InitOverrides {
        initial_count: Some(800),
        maximum_count: Some(8192),
        grid_size: Some(64),
        world_size: Some(128.0),
        ab_switches: vec!["k_pl=16.0".into(), "power=0.16".into()],
        ..V7InitOverrides::default()
    };
    init_v7_checkpoint(&preset, &early_ckpt, &ov_early).expect("early ckpt");

    let run_opts = V7RunOptions {
        backend: "metal".into(),
        ticks: 200,
        report_every: 100,
        out_ckpt: Some(late_ckpt.clone()),
        snapshot_dir: None,
        snapshot_every: 0,
        render_dir: Some(preview_dir.clone()),
        render_every: 200,
        render_size: 512,
        render_style: V7RenderStyle::Darkfield,
        color_mode: V7ColorMode::Bioelectric,
        exposure: 1.35,
        show_barriers: true,
    };
    let mut reports = 0_usize;
    let summary = run_v7_world(&early_ckpt, &V7InitOverrides::default(), &run_opts, |_sc| {
        reports += 1;
    })
    .expect("metal run");
    assert_eq!(summary.end_tick, 200);
    assert!(summary.scorecard.population > 100);
    assert!(reports >= 1);
    assert!(preview_dir.join("preview_00000200.png").exists());

    // 3. Deterministic scorecard check on Checkpoint v10
    let sc = score_v7_checkpoint(&late_ckpt).expect("score late ckpt");
    assert_eq!(sc.tick, 200);
    assert_eq!(sc.population, summary.scorecard.population);
    assert!(!sc.digest.is_empty());

    // 4. Head-to-head neutral-arena Darwinian tournament (`early` vs `late`)
    let tour = run_v7_tournament(&early_ckpt, &late_ckpt, 120, 300, 99001, "metal")
        .expect("v7 tournament");
    assert_eq!(tour.sampled_per_cohort, 300);
    assert_eq!(tour.arena_ticks, 120);
    assert_eq!(tour.refused_births, 0);
    assert!(tour.early_final_pop + tour.late_final_pop > 50);

    // 5. GPU single-frame renders (darkfield + organic-voronoi) & piped MP4 batch-render
    let df_png = dir.join("df.png");
    let vor_png = dir.join("vor.png");
    let (t1, n1) = render_v7_ckpt_png(
        &late_ckpt,
        &df_png,
        512,
        512,
        None,
        1.0,
        V7RenderStyle::Darkfield,
        V7ColorMode::Bioelectric,
        true,
        1.35,
    )
    .expect("render darkfield png");
    assert_eq!(t1, 200);
    assert!(n1 > 0 && df_png.exists());

    let (_, _) = render_v7_ckpt_png(
        &late_ckpt,
        &vor_png,
        512,
        512,
        None,
        16.0,
        V7RenderStyle::OrganicVoronoi,
        V7ColorMode::Trophic,
        true,
        1.20,
    )
    .expect("render voronoi png");
    assert!(vor_png.exists());

    let mp4 = dir.join("clip.mp4");
    let fj = dir.join("frames.json");
    let frames = batch_render_v7_video(
        &late_ckpt,
        12,
        2,
        512,
        512,
        30,
        V7RenderStyle::Auto,
        V7ColorMode::Bioelectric,
        true,
        1.35,
        None,
        1.0,
        None,
        None,
        Some(&mp4),
        18,
        Some(&fj),
    )
    .expect("batch render mp4");
    assert_eq!(frames.len(), 12);
    assert!(mp4.exists() && std::fs::metadata(&mp4).expect("mp4 meta").len() > 2000);
    assert!(fj.exists());

    // 6. Explicit upfront refusals for invalid yuv420p video parameters (never spawn broken ffmpeg)
    let odd_err = batch_render_v7_video(
        &late_ckpt,
        4,
        1,
        511,
        512,
        30,
        V7RenderStyle::Darkfield,
        V7ColorMode::Bioelectric,
        true,
        1.35,
        None,
        1.0,
        None,
        None,
        Some(&dir.join("bad_odd.mp4")),
        18,
        None,
    )
    .expect_err("odd yuv420p width must be refused upfront");
    assert!(odd_err.to_string().contains("even"));

    let fps_err = batch_render_v7_video(
        &late_ckpt,
        4,
        1,
        512,
        512,
        0,
        V7RenderStyle::Darkfield,
        V7ColorMode::Bioelectric,
        true,
        1.35,
        None,
        1.0,
        None,
        None,
        Some(&dir.join("bad_fps.mp4")),
        18,
        None,
    )
    .expect_err("zero fps must be refused upfront");
    assert!(fps_err.to_string().contains("fps"));
}
