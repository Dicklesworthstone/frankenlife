//! `V3-08` tests: pure read-only (`INV-09`) Voronoi-clipped shaded cellular
//! renderer, smooth `1x..=150x` multi-scale zoom, binary `V3RenderEpoch`
//! round-trip, and raw scientific diagnostic views (Gate G5).

use flife_core::model::{
    FIELD_ECOLOGY_V3, V3_ACTION_WIDTH, V3_MOMENT_CHANNELS, V3_OBSERVATION_WIDTH, V3_RECURRENT_WIDTH,
};
use flife_core::{RunConfig, V3Config, validate};
use flife_engine::v3_world::V3World;
use flife_manim::cellular::{V3CameraStyle, V3RenderStyle, render_v3_rgba8, synthetic_v3_epoch};
use flife_render::v3_projection::{V3RenderCell, V3RenderEpoch};

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn sample_v3_world() -> V3World {
    let starter = include_str!("../../../presets/reference-small-world.toml");
    let mut cfg = RunConfig::from_toml(starter).expect("parse starter");
    cfg.model = FIELD_ECOLOGY_V3.to_owned();
    cfg.world.width = 32.0;
    cfg.world.height = 32.0;
    cfg.world.grid_width = 32;
    cfg.world.grid_height = 32;
    cfg.world.moment_channels = V3_MOMENT_CHANNELS;
    cfg.population.initial_count = 64;
    cfg.population.maximum_count = 256;
    cfg.sources.count = 0;
    cfg.sensors.schema = "body-frame-multiscale-64-v3".to_owned();
    cfg.controller.family = "independent-skip-recurrent-mlp-v1".to_owned();
    cfg.controller.input_width = V3_OBSERVATION_WIDTH;
    cfg.controller.output_width = V3_ACTION_WIDTH;
    cfg.controller.hidden_widths = vec![16];
    cfg.controller.recurrent_state_width = Some(V3_RECURRENT_WIDTH);
    cfg.controller.canonical_weight_dtype = "f16".to_owned();
    cfg.architecture_mutation.catalog = "skip-recurrent-64-36-catalog-v1".to_owned();
    cfg.architecture_mutation.maximum_parameters = 8_192;
    cfg.presentation.color_mapping = "cellular-v3".to_owned();
    let mut v3 = V3Config::default();
    v3.environment.layout = "grid".to_owned();
    v3.environment.grid_cols = 2;
    v3.environment.grid_rows = 2;
    cfg.v3 = Some(v3);
    V3World::new(validate(cfg).expect("valid")).expect("world")
}

#[test]
fn v3_08_inv09_rendering_at_all_zooms_and_styles_never_changes_world_state() {
    let mut world = sample_v3_world();
    for _ in 0..10 {
        world.step().expect("step");
    }
    let digest_before = world.state_digest();
    let epoch = V3RenderEpoch::from_world(&world);

    // Binary wire format round-trip must be exact!
    let encoded = epoch.encode_bytes();
    let decoded = V3RenderEpoch::decode_bytes(&encoded).expect("decode epoch");
    assert_eq!(epoch, decoded);

    // Render across 1x, 12x, 50x, 150x and all 5 styles (cellular + 4 raw diagnostic views).
    for style in [
        V3RenderStyle::Cellular,
        V3RenderStyle::RawEnergy,
        V3RenderStyle::Morphogen(0),
        V3RenderStyle::Pressure,
        V3RenderStyle::Vorticity,
    ] {
        for zoom in [1.0, 12.0, 50.0, 150.0] {
            let rgba = render_v3_rgba8(
                &epoch,
                &V3CameraStyle {
                    width: 128,
                    height: 128,
                    zoom,
                    style,
                    ..V3CameraStyle::default()
                },
            );
            assert_eq!(rgba.len(), 128 * 128 * 4);
            assert!(rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        }
    }

    assert_eq!(
        world.state_digest(),
        digest_before,
        "rendering must be 100% pure (INV-09)"
    );
}

#[test]
fn v3_08_voronoi_bisector_clips_close_neighbors_into_matchboard_seam_and_keeps_isolated_round() {
    // Place two adjacent cells horizontally at (15.55, 16.0) and (16.45, 16.0) with radius 0.65
    // (distance 0.90 < 2*0.65 = 1.30 -> Voronoi bisector at x = 16.0 clips both cleanly with a dark seam!)
    // Plus one isolated cell at (16.0, 18.2).
    let cells = vec![
        V3RenderCell {
            x: 15.55,
            y: 16.0,
            heading: 0.0,
            energy_norm: 0.9,
            rgb: [0.1, 0.95, 0.4],
            h0: 0.0,
            lineage_slot: 1,
        },
        V3RenderCell {
            x: 16.45,
            y: 16.0,
            heading: 0.0,
            energy_norm: 0.9,
            rgb: [0.95, 0.2, 0.8],
            h0: 0.5,
            lineage_slot: 2,
        },
        V3RenderCell {
            x: 16.0,
            y: 18.2,
            heading: 0.0,
            energy_norm: 0.9,
            rgb: [0.2, 0.7, 1.0],
            h0: -0.5,
            lineage_slot: 3,
        },
    ];
    let epoch = synthetic_v3_epoch(32.0, 32, cells);
    let cam = V3CameraStyle {
        width: 256,
        height: 256,
        center: Some([16.0, 16.5]),
        zoom: 6.4, // view_w = 5.0 -> 51.2 px/world -> cell_r_px = 33.3 px
        style: V3RenderStyle::Cellular,
        cell_radius_override: Some(0.65),
        voronoi_sharpness: 8.0,
        show_barriers: false,
        morphogen_overlay_gain: 0.0,
    };
    let rgba = render_v3_rgba8(&epoch, &cam);
    let pixel = |wx: f64, wy: f64| -> [u8; 3] {
        let px = (((wx - 16.0) / 5.0 + 0.5) * 256.0).floor() as usize;
        let py = ((0.5 - (wy - 16.5) / 5.0) * 256.0).floor() as usize;
        let i = (py * 256 + px) * 4;
        [rgba[i], rgba[i + 1], rgba[i + 2]]
    };

    let left_center = pixel(15.55, 16.0);
    let right_center = pixel(16.45, 16.0);
    let seam_mid = pixel(16.0, 16.0);
    let iso_center = pixel(16.0, 18.2);

    assert!(
        left_center[1] > 140,
        "left cell center must be bright green: {left_center:?}"
    );
    assert!(
        right_center[0] > 140,
        "right cell center must be bright magenta: {right_center:?}"
    );
    assert!(
        iso_center[2] > 140,
        "isolated cell center must be bright cyan: {iso_center:?}"
    );
    let seam_lum = u32::from(seam_mid[0]) + u32::from(seam_mid[1]) + u32::from(seam_mid[2]);
    let left_lum =
        u32::from(left_center[0]) + u32::from(left_center[1]) + u32::from(left_center[2]);
    assert!(
        seam_lum * 3 < left_lum,
        "Voronoi bisector seam between touching cells must be dark: seam={seam_mid:?} vs center={left_center:?}"
    );
}

#[test]
fn v3_08_periodic_seam_renders_both_edges_seamlessly_at_zoom_1() {
    // Cell placed at x = 0.05 on a 16x16 torus with radius 0.80 straddles the x = 0 / 16 seam.
    // At zoom = 1.0, both left border (px = 0) and right border (px = w - 1) must be illuminated!
    let cells = vec![V3RenderCell {
        x: 0.05,
        y: 8.0,
        heading: 0.0,
        energy_norm: 0.95,
        rgb: [0.2, 0.95, 0.8],
        h0: 0.0,
        lineage_slot: 1,
    }];
    let epoch = synthetic_v3_epoch(16.0, 16, cells);
    let cam = V3CameraStyle {
        width: 128,
        height: 128,
        center: Some([8.0, 8.0]),
        zoom: 1.0,
        style: V3RenderStyle::Cellular,
        cell_radius_override: Some(0.80),
        voronoi_sharpness: 6.0,
        show_barriers: false,
        morphogen_overlay_gain: 0.0,
    };
    let rgba = render_v3_rgba8(&epoch, &cam);
    let mid_row = 64;
    let left = &rgba[(mid_row * 128) * 4..(mid_row * 128) * 4 + 3];
    let right = &rgba[(mid_row * 128 + 127) * 4..(mid_row * 128 + 127) * 4 + 3];
    assert!(
        left[1] > 80 && right[1] > 80,
        "periodic seam cell must illuminate both left ({left:?}) and right ({right:?}) viewport borders"
    );
}
