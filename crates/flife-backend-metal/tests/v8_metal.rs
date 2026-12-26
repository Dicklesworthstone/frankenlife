//! `field-ecology-v8` on Metal holds the CPU reference's bits: founders, long
//! runs, both light modes, both controls, a full pool and a restored state.
//! Drawing a picture changes nothing (`INV-09`).

use flife_backend_metal::v8::{V8MetalWorld, V8View};
use flife_core::{CoreError, ValidatedConfig};
use flife_engine::v8_world::V8World;

const PRESET: &str = include_str!("../../../presets/foam-uniform-v8.toml");

#[expect(clippy::expect_used, reason = "test helper")]
fn small(changes: &[(&str, &str)]) -> ValidatedConfig {
    let mut text = PRESET.to_owned();
    for (from, to) in [
        ("grid_width = 512", "grid_width = 64"),
        ("grid_height = 512", "grid_height = 32"),
        ("\nwidth = 512.0", "\nwidth = 64.0"),
        ("\nheight = 512.0", "\nheight = 32.0"),
        ("initial_count = 640000", "initial_count = 1000"),
        ("maximum_count = 1572864", "maximum_count = 1300"),
        ("spawns_per_tick = 64", "spawns_per_tick = 2"),
        ("amplitude = 0.0008290250601896186", "amplitude = 0.2"),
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
#[expect(clippy::expect_used, reason = "test helper")]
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
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "field {at} at tick {stop}: {a} {b}"
            );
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
            (
                "divide_minimum_energy = 0.3772483504178134",
                "divide_minimum_energy = 0.1",
            ),
        ],
        &[80],
    );
    assert!(refused > 0, "the pool never filled");
}

#[test]
fn pressure_matches_the_reference_bit_for_bit() {
    agree(
        &[
            (
                "model = \"field-ecology-v8\"",
                "model = \"field-ecology-v8-pressure\"",
            ),
            (
                "[v8.life]",
                "[v8.pressure]\nrest_density = 0.3\npressure_strength = 1.5\n\n[v8.life]",
            ),
        ],
        &[1, 40, 120],
    );
}

#[test]
fn cross_feeding_matches_the_reference_bit_for_bit() {
    agree(
        &[(
            "model = \"field-ecology-v8\"",
            "model = \"field-ecology-v8-crossfeed\"",
        )],
        &[1, 40, 120],
    );
}

#[test]
fn the_far_sense_matches_the_reference_bit_for_bit() {
    agree(
        &[
            (
                "model = \"field-ecology-v8\"",
                "model = \"field-ecology-v8-range\"",
            ),
            (
                "[v8.life]",
                "[v8.range]\nmaximum_range = 14.0\nfar_strength = 0.7\nrange_cost = 1e-5\n\n[v8.life]",
            ),
        ],
        &[1, 40, 120],
    );
}

#[test]
fn both_controls_match_the_reference_bit_for_bit() {
    for control in ["fresh-offspring", "no-push"] {
        let model = format!("model = \"field-ecology-v8-{control}\"");
        agree(&[("model = \"field-ecology-v8\"", &model)], &[80]);
    }
}

#[test]
fn a_world_larger_than_its_declared_memory_is_refused() {
    // 1,300 slots hold 8,299,200 genome bytes; the field no longer fits.
    let tight = small(&[
        (
            "maximum_logical_genome_bytes = 12884901888",
            "maximum_logical_genome_bytes = 8400000",
        ),
        (
            "maximum_allocated_genome_bytes = 12884901888",
            "maximum_allocated_genome_bytes = 8400000",
        ),
        (
            "maximum_total_bytes = 17179869184",
            "maximum_total_bytes = 8400000",
        ),
        (
            "checkpoint_retained_bytes = 268435456",
            "checkpoint_retained_bytes = 1048576",
        ),
    ]);
    let refused = V8MetalWorld::new(tight).err();
    assert!(
        matches!(refused, Some(CoreError::BudgetExhausted { .. })),
        "{refused:?}"
    );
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
        centre: [32.0, 16.0],
        scale: 2.5,
        exposure: 1.0,
    };
    let picture = metal.render(&view).expect("picture");
    assert_eq!(picture.len(), 160 * 120 * 4);
    assert!(picture.chunks(4).any(|p| p[0] > 0 || p[1] > 0 || p[2] > 0));
    assert_eq!(picture, metal.render(&view).expect("picture"));
    // Looking at single organisms reads the same bits and changes nothing.
    let state = metal.state().expect("readback");
    let (slot, cell) = (state.cells.iter().enumerate())
        .find(|(_, cell)| cell.alive())
        .expect("somebody lives");
    let one = metal.specimen(slot).expect("reads").expect("alive");
    assert_eq!((one.slot, one.cell), (slot, *cell));
    let genes = one.genome.len();
    assert_eq!(one.genome, state.genomes[slot * genes..(slot + 1) * genes]);
    let memory = one.hidden.len();
    assert_eq!(one.hidden, state.hidden[slot * memory..(slot + 1) * memory]);
    assert_eq!(metal.nearest(cell.pos, 0.0).expect("reads"), Some(slot));
    // The same place, one world further along each axis.
    let far = [cell.pos[0] + 64.0, cell.pos[1] - 32.0];
    assert_eq!(metal.nearest(far, 0.01).expect("reads"), Some(slot));
    let empty = state.cells.iter().position(|cell| !cell.alive());
    for nobody in empty.into_iter().chain([state.cells.len()]) {
        assert!(metal.specimen(nobody).expect("reads").is_none());
    }
    metal.run(13).expect("ticks");
    assert_eq!(cpu.digest(), metal.state().expect("readback").digest());
}

#[test]
fn a_reopened_world_has_its_colours_before_its_first_tick() {
    let mut cpu = V8World::new(small(&[])).expect("cpu world");
    for _ in 0..60 {
        cpu.step().expect("tick");
    }
    let view = V8View {
        width: 256,
        height: 128,
        centre: [32.0, 16.0],
        scale: 4.0,
        exposure: 1.0,
    };
    // One tick after a restore every colour is that tick's, not yet averaged,
    // so reopening that state must give it back. Only children differ: they
    // start in their parent's colour.
    let mut lived = V8MetalWorld::from_state(small(&[]), cpu.state()).expect("restores");
    lived.run(1).expect("tick");
    let births = lived.counters().expect("counters").births;
    let state = lived.state().expect("readback");
    let mut reopened = V8MetalWorld::from_state(small(&[]), &state).expect("restores");
    let shown = lived.render(&view).expect("picture");
    let again = reopened.render(&view).expect("picture");
    let pairs = || shown.chunks(4).zip(again.chunks(4));
    let lit = pairs().filter(|(a, _)| a[..3] != [0, 0, 0]).count();
    let changed = pairs().filter(|(a, b)| a != b).count();
    let colours: std::collections::BTreeSet<&[u8]> = again.chunks(4).collect();
    let organisms = state.population();
    assert!(colours.len() > 50, "{} colours", colours.len());
    assert!(
        changed * organisms <= 4 * lit * births as usize,
        "{changed} of {lit} lit pixels changed with {births} births among {organisms}"
    );
}
