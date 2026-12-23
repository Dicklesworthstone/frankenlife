//! `field-ecology-v8` on Metal holds the CPU reference's bits: founders, long
//! runs, both light modes, both controls, a full pool and a restored state.
//! Drawing a picture changes nothing (`INV-09`).

use flife_backend_metal::v8::{V8MetalWorld, V8View};
use flife_core::ValidatedConfig;
use flife_engine::v8_world::V8World;

const PRESET: &str = include_str!("../../../presets/foam-uniform-v8.toml");

fn small(changes: &[(&str, &str)]) -> ValidatedConfig {
    let mut text = PRESET.to_owned();
    for (from, to) in [
        ("grid_width = 512", "grid_width = 64"),
        ("grid_height = 512", "grid_height = 48"),
        ("\nwidth = 512.0", "\nwidth = 64.0"),
        ("\nheight = 512.0", "\nheight = 48.0"),
        ("initial_count = 160000", "initial_count = 1000"),
        ("maximum_count = 393216", "maximum_count = 1300"),
        ("spawns_per_tick = 64", "spawns_per_tick = 2"),
        ("amplitude = 0.00516145", "amplitude = 0.2"),
    ]
    .iter()
    .chain(changes)
    {
        assert_eq!(text.matches(from).count(), 1, "`{from}` must occur once");
        text = text.replace(from, to);
    }
    ValidatedConfig::from_toml(&text).expect("small world validates")
}

/// Run both engines and compare them at every stop; returns births and refusals.
fn agree(changes: &[(&str, &str)], stops: &[u64]) -> (u64, u64) {
    let mut cpu = V8World::new(small(changes)).expect("cpu world");
    let mut metal = V8MetalWorld::new(small(changes)).expect("metal world");
    let (mut births, mut refused, mut deaths) = (0, 0, 0);
    for &stop in stops {
        while cpu.state().tick < stop {
            let s = cpu.step().expect("cpu tick");
            births += s.births;
            refused += s.refused;
            deaths += s.deaths;
        }
        metal.run(stop - metal.tick()).expect("metal ticks");
        let state = metal.state().expect("readback");
        let reference = cpu.state();
        assert_eq!(state.next_id, reference.next_id, "identities at {stop}");
        for (at, (a, b)) in reference.field.iter().zip(&state.field).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "field {at} at tick {stop}: {a} {b}");
        }
        for (slot, (a, b)) in reference.cells.iter().zip(&state.cells).enumerate() {
            assert_eq!(a, b, "slot {slot} at tick {stop}");
        }
        assert_eq!(reference.digest(), state.digest(), "digest at {stop}");
        let c = metal.counters().expect("counters");
        assert_eq!(
            (c.births, c.refused, c.deaths, c.population),
            (births, refused, deaths, reference.population() as u64)
        );
    }
    (births, refused)
}

#[test]
fn uniform_light_matches_the_reference_bit_for_bit() {
    let (births, _) = agree(&[], &[0, 1, 2, 17, 200]);
    assert!(births > 100, "{births} births");
}

#[test]
fn drifting_lights_match_the_reference_bit_for_bit() {
    agree(
        &[
            ("mode = \"uniform\"", "mode = \"patches\""),
            ("source_count = 0", "source_count = 6"),
        ],
        &[1, 60],
    );
}

#[test]
fn a_full_pool_matches_the_reference_bit_for_bit() {
    let (_, refused) = agree(
        &[
            ("maximum_count = 1300", "maximum_count = 1010"),
            ("divide_minimum_energy = 1.33497", "divide_minimum_energy = 0.4"),
        ],
        &[80],
    );
    assert!(refused > 0, "the pool never filled");
}

#[test]
fn both_controls_match_the_reference_bit_for_bit() {
    for control in ["fresh-offspring", "no-push"] {
        let model = format!("model = \"field-ecology-v8-{control}\"");
        agree(&[("model = \"field-ecology-v8\"", &model)], &[80]);
    }
}

#[test]
fn a_reference_state_continues_on_metal_and_a_picture_changes_nothing() {
    let mut cpu = V8World::new(small(&[])).expect("cpu world");
    for _ in 0..30 {
        cpu.step().expect("tick");
    }
    let mut metal = V8MetalWorld::from_state(small(&[]), cpu.state()).expect("restores");
    for _ in 0..33 {
        cpu.step().expect("tick");
    }
    metal.run(20).expect("ticks");
    let view = V8View {
        width: 160,
        height: 120,
        centre: [32.0, 24.0],
        scale: 2.5,
        exposure: 1.0,
    };
    let picture = metal.render(&view).expect("picture");
    assert_eq!(picture.len(), 160 * 120 * 4);
    assert!(picture.chunks(4).any(|p| p[0] > 0 || p[1] > 0 || p[2] > 0));
    assert_eq!(picture, metal.render(&view).expect("picture"));
    metal.run(13).expect("ticks");
    assert_eq!(cpu.digest(), metal.state().expect("readback").digest());
}
