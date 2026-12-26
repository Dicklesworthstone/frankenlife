//! `field-ecology-v8` on the CPU reference: the energy account closes, a run
//! depends only on its configuration, checkpoints resume exactly, a full pool
//! refuses births openly, and the two controls change what they claim to.

use std::collections::{BTreeMap, HashSet};

use flife_core::ValidatedConfig;
use flife_core::binary16::F16;
use flife_core::rng::SemanticRng;
use flife_engine::v8_world::{HIDDEN, V8State, V8World};
use flife_field::v8::{V8Cell, v8_table};
use flife_genome::v8::{
    GENOME, OUTPUT_BIASES, OUTPUT_WEIGHTS, PUSH, RATE, SENSE_FAR, SENSE_RANGE, founder,
};

const PRESET: &str = include_str!("../../../presets/foam-uniform-v8.toml");

#[expect(clippy::expect_used, reason = "test helper")]
fn small(changes: &[(&str, &str)]) -> ValidatedConfig {
    let mut text = PRESET.to_owned();
    for (from, to) in [
        ("grid_width = 512", "grid_width = 64"),
        ("grid_height = 512", "grid_height = 64"),
        ("\nwidth = 512.0", "\nwidth = 64.0"),
        ("\nheight = 512.0", "\nheight = 64.0"),
        ("initial_count = 640000", "initial_count = 1200"),
        ("maximum_count = 1572864", "maximum_count = 1500"),
        ("spawns_per_tick = 64", "spawns_per_tick = 2"),
        // A rich field, so that organisms eat, grow and divide at once.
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

#[expect(clippy::expect_used, reason = "test helper")]
fn run(config: ValidatedConfig, ticks: usize) -> V8World {
    let mut world = V8World::new(config).expect("world");
    for _ in 0..ticks {
        world.step().expect("tick");
    }
    world
}

#[test]
fn the_energy_account_closes_every_tick_and_nothing_goes_negative() {
    let mut world = V8World::new(small(&[])).expect("world");
    let (mut births, mut deaths) = (0, 0);
    for _ in 0..80 {
        let s = world.step().expect("tick");
        let held = s.field_energy + s.organism_energy;
        assert!(
            s.residual.abs() <= 2.0e-7 * held,
            "tick {}: residual {} of {held}",
            s.tick,
            s.residual
        );
        assert!(
            world
                .state()
                .field
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
        );
        assert!(world.state().cells.iter().all(|c| c.energy.is_finite()
            && c.alive() == (c.energy > 0.0)
            && c.pos.iter().all(|p| (0.0..64.0).contains(p))));
        births += s.births;
        deaths += s.deaths;
    }
    assert!(
        births > 100 && deaths > 100,
        "births {births}, deaths {deaths}"
    );
}

#[test]
fn a_run_is_a_function_of_its_configuration() {
    let first = run(small(&[]), 40).digest();
    assert_eq!(first, run(small(&[]), 40).digest());
    assert_ne!(
        first,
        run(small(&[("seed = 33", "seed = 34")]), 40).digest()
    );
}

#[test]
fn a_checkpoint_resumes_exactly_and_refuses_damage() {
    let patches = [
        ("mode = \"uniform\"", "mode = \"patches\""),
        ("source_count = 0", "source_count = 6"),
    ];
    let half = run(small(&patches), 20);
    let mut bytes = half.state().encode(half.config());
    let (config, state) = V8State::decode(&bytes).expect("decodes");
    let mut darker = state.clone();
    darker.sources.pop();
    assert!(darker.check(&config).is_err(), "a light went missing");
    let mut resumed = V8World::from_state(config, state).expect("restores");
    for _ in 0..20 {
        resumed.step().expect("tick");
    }
    assert_eq!(resumed.digest(), run(small(&patches), 40).digest());
    let middle = bytes.len() / 2;
    bytes[middle] ^= 1;
    assert!(V8State::decode(&bytes).is_err());
}

#[test]
fn a_full_pool_refuses_births_openly_and_never_reuses_an_identity() {
    // Ten spare slots and an early division, so the pool must fill.
    let mut world = V8World::new(small(&[
        ("maximum_count = 1500", "maximum_count = 1210"),
        (
            "divide_minimum_energy = 0.3772483504178134",
            "divide_minimum_energy = 0.1",
        ),
    ]))
    .expect("world");
    let mut seen: HashSet<u64> = world.state().cells.iter().map(|c| c.id).collect();
    let (mut refused, mut issued) = (0, world.state().next_id);
    for _ in 0..80 {
        let s = world.step().expect("tick");
        refused += s.refused;
        assert!(s.population <= 1210);
        assert_eq!(world.state().next_id - issued, s.births + s.spawned);
        for cell in world.state().cells.iter().filter(|c| c.id >= issued) {
            assert!(seen.insert(cell.id), "identity {} reused", cell.id);
        }
        issued = world.state().next_id;
    }
    assert!(refused > 0, "the pool never filled");
}

/// Every organism by its key, without the identity number, which slot order
/// assigns.
fn by_key(state: &V8State) -> BTreeMap<u64, (V8Cell, Vec<u16>, Vec<u16>)> {
    let live = state.cells.iter().enumerate().filter(|(_, c)| c.alive());
    live.map(|(slot, &cell)| {
        let genome = state.genomes[slot * GENOME..(slot + 1) * GENOME].to_vec();
        let hidden = state.hidden[slot * HIDDEN..(slot + 1) * HIDDEN].to_vec();
        (cell.key, (V8Cell { id: 0, ..cell }, genome, hidden))
    })
    .collect()
}

#[test]
fn permuting_slots_changes_nothing_but_identity_numbers() {
    let roomy = [("maximum_count = 1500", "maximum_count = 12000")];
    let mut world = run(small(&roomy), 20);
    let mut state = world.state().clone();
    state.cells.reverse();
    let flip = |values: &[u16], width: usize| -> Vec<u16> {
        values.chunks(width).rev().flatten().copied().collect()
    };
    state.genomes = flip(&state.genomes, GENOME);
    state.hidden = flip(&state.hidden, HIDDEN);
    let mut flipped = V8World::from_state(small(&roomy), state).expect("restores");
    let mut births = 0;
    for _ in 0..60 {
        let s = world.step().expect("tick");
        assert_eq!(s.refused, 0, "a full pool cuts its overshoot in slot order");
        births += s.births;
        flipped.step().expect("tick");
    }
    assert!(births > 50, "only {births} births to renumber");
    let (a, b) = (by_key(world.state()), by_key(flipped.state()));
    assert_eq!(a.len(), world.state().population(), "keys are distinct");
    assert!(a == b, "an organism depends on its slot");
    assert!(world.state().field == flipped.state().field);
}

/// A dark, empty field and no noise leave pressure as the only thing that can
/// move anyone. 300 organisms stand in a disc of radius 1.5 cells round (20, 20);
/// the rest stand alone, more than three cells from each other and from the disc.
#[test]
fn pressure_pushes_a_pile_apart_and_leaves_the_uncrowded_alone() {
    let centre = 20.0_f32;
    let crowd = |changes: &[(&str, &str)]| {
        let mut dark = vec![
            ("amplitude = 0.2", "amplitude = 0.0"),
            ("noise = 0.009067238762366786", "noise = 0.0"),
            ("initial_count = 1200", "initial_count = 340"),
        ];
        dark.extend_from_slice(changes);
        let config = small(&dark);
        let mut state = V8World::new(config.clone()).expect("world").into_state();
        state.field.fill(0.0);
        let mut live = 0;
        for cell in state.cells.iter_mut().filter(|c| c.alive()) {
            cell.pos = if live < 300 {
                let (turn, out) = (live as f32 * 2.399_963, (live as f32 / 300.0).sqrt() * 1.5);
                [centre + out * turn.cos(), centre + out * turn.sin()]
            } else {
                let k = live - 300;
                [3.3 + 5.9 * (k % 10) as f32, 40.6 + 5.7 * (k / 10) as f32]
            };
            cell.vel = [0.0, 0.0];
            live += 1;
        }
        assert_eq!(live, 340);
        let mut world = V8World::from_state(config, state).expect("state fits");
        world.step().expect("tick");
        world.into_state().cells
    };
    let near = |c: &V8Cell| (c.pos[0] - centre).hypot(c.pos[1] - centre) < 4.0;

    let plain = crowd(&[]);
    assert!(
        plain.iter().all(|c| c.vel == [0.0, 0.0]),
        "V8 has no pressure"
    );

    let pressed = crowd(&[
        (
            "model = \"field-ecology-v8\"",
            "model = \"field-ecology-v8-pressure\"",
        ),
        (
            "[v8.life]",
            "[v8.pressure]\nrest_density = 2.0\npressure_strength = 1.0\n\n[v8.life]",
        ),
    ]);
    let (mut inside, mut outward) = (0, 0);
    for cell in pressed.iter().filter(|c| c.alive() && c.age > 0) {
        let speed = cell.vel[0].hypot(cell.vel[1]);
        if near(cell) {
            assert!(
                speed <= 0.084_985,
                "faster than one saturated push: {speed}"
            );
            let out = cell.vel[0] * (cell.pos[0] - centre) + cell.vel[1] * (cell.pos[1] - centre);
            inside += 1;
            outward += i32::from(out > 0.0);
        } else {
            assert_eq!(cell.vel, [0.0, 0.0], "an uncrowded organism moved");
        }
    }
    assert!(inside > 250, "only {inside} left in the pile");
    assert!(
        outward * 10 > inside * 9,
        "{outward} of {inside} go outward"
    );
}

/// Four crowds stand in complete darkness, 12 cells left, right, above and below
/// a small patch of channel 0. Whoever inherits a positive far weight has to set
/// off straight towards it, whoever inherits a negative one straight away.
#[test]
fn a_far_sense_moves_organisms_that_stand_in_the_dark() {
    const ARMS: [[f32; 2]; 4] = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]];
    let half = |x: f64| F16::from_f64(x).to_bits();
    let start = |changes: &[(&str, &str)]| {
        let mut dark = vec![
            ("amplitude = 0.2", "amplitude = 0.0"),
            ("noise = 0.009067238762366786", "noise = 0.0"),
            ("initial_count = 1200", "initial_count = 80"),
        ];
        dark.extend_from_slice(changes);
        let config = small(&dark);
        let mut state = V8World::new(config.clone()).expect("world").into_state();
        state.field.fill(0.0);
        for y in 30..35 {
            for x in 30..35 {
                state.field[(y * 64 + x) * 32] = 1.0;
            }
        }
        let mut live = 0;
        for (slot, cell) in state.cells.iter_mut().enumerate() {
            if !cell.alive() {
                continue;
            }
            // `ARMS` points from the organism to the patch.
            let arm = ARMS[live % 4];
            cell.pos = [32.5 - 12.0 * arm[0], 32.5 - 12.0 * arm[1]];
            cell.vel = [0.0, 0.0];
            let genes = &mut state.genomes[slot * GENOME..(slot + 1) * GENOME];
            genes[PUSH] = half(1.0);
            genes[SENSE_RANGE] = half(1.0);
            genes[SENSE_FAR] = half(if live % 8 < 4 { 1.0 } else { -1.0 });
            live += 1;
        }
        assert_eq!(live, 80);
        let before: BTreeMap<_, _> = state
            .cells
            .iter()
            .zip(state.genomes.chunks(GENOME))
            .filter(|(c, _)| c.alive())
            .map(|(c, g)| (c.id, (c.pos, F16::from_bits(g[SENSE_FAR]).to_f32())))
            .collect();
        let mut world = V8World::from_state(config, state).expect("state fits");
        world.step().expect("tick");
        (before, world.into_state().cells)
    };

    let (known, plain) = start(&[]);
    let stayed = |c: &&V8Cell| c.alive() && known.contains_key(&c.id);
    assert!(plain.iter().filter(stayed).count() > 60);
    for cell in plain.iter().filter(stayed) {
        assert_eq!(cell.vel, [0.0, 0.0], "V8 smells nothing from here");
    }

    let model = (
        "model = \"field-ecology-v8\"",
        "model = \"field-ecology-v8-range\"",
    );
    let table = |strength: &str, cost: &str| {
        format!(
            "[v8.range]\nmaximum_range = 12.0\nfar_strength = {strength}\n\
             range_cost = {cost}\n\n[v8.life]"
        )
    };
    let (known, far) = start(&[model, ("[v8.life]", &table("1.0", "0.0"))]);
    let mut moved = 0;
    for cell in far.iter().filter(|c| c.alive()) {
        let Some((from, weight)) = known.get(&cell.id) else {
            continue;
        };
        let to_patch = [32.5 - from[0], 32.5 - from[1]];
        let along = (cell.vel[0] * to_patch[0] + cell.vel[1] * to_patch[1]) / 12.0;
        let across = (cell.vel[0] * to_patch[1] - cell.vel[1] * to_patch[0]) / 12.0;
        assert!(along * weight > 1.0e-4, "weight {weight}: speed {along}");
        assert!(across.abs() < 1.0e-6, "sideways {across}");
        moved += 1;
    }
    assert!(moved > 60, "only {moved} left");

    // With no pull from afar, two worlds that differ only in what sensing costs
    // stay alike, but for 12 cells of distance paid by each organism.
    let (_, free) = start(&[model, ("[v8.life]", &table("0.0", "0.0"))]);
    let (_, paid) = start(&[model, ("[v8.life]", &table("0.0", "0.001"))]);
    let settled = |c: &&V8Cell| c.alive() && c.age > 0 && known.contains_key(&c.id);
    let energy: BTreeMap<_, _> = free
        .iter()
        .filter(settled)
        .map(|c| (c.id, c.energy))
        .collect();
    let mut compared = 0;
    for cell in paid.iter().filter(settled) {
        let cost = energy[&cell.id] - cell.energy;
        assert!((cost - 0.012).abs() < 1.0e-5, "paid {cost}");
        compared += 1;
    }
    assert!(compared > 60, "only {compared} to compare");
}

/// Everyone here digests channel 0 only. Half of them write their waste to channel
/// 0 too, the others to channel 1. Under cross-feeding a meal is worth nothing to
/// the first half and as much as in V8 to the second.
#[test]
fn under_cross_feeding_nobody_lives_on_its_own_waste() {
    let half = |x: f64| F16::from_f64(x).to_bits();
    let after = |changes: &[(&str, &str)]| {
        let mut quiet = vec![
            ("amplitude = 0.2", "amplitude = 0.0"),
            ("initial_count = 1200", "initial_count = 80"),
        ];
        quiet.extend_from_slice(changes);
        let config = small(&quiet);
        let mut state = V8World::new(config.clone()).expect("world").into_state();
        for (at, food) in state.field.iter_mut().enumerate() {
            *food = if at % 32 == 0 { 1.0 } else { 0.0 };
        }
        let mut own_waste = BTreeMap::new();
        for (slot, cell) in state.cells.iter_mut().enumerate() {
            if !cell.alive() {
                continue;
            }
            cell.energy = 0.25; // too little to divide
            let writes = own_waste.len() % 2;
            own_waste.insert(cell.id, writes == 0);
            let genes = &mut state.genomes[slot * GENOME..(slot + 1) * GENOME];
            genes[..PUSH].fill(0);
            genes[0] = half(1.0);
            genes[RATE] = half(1.0);
            // The biases alone decide what it writes to.
            genes[OUTPUT_WEIGHTS..OUTPUT_BIASES + 36].fill(0);
            genes[OUTPUT_BIASES + 4 + writes] = half(8.0);
        }
        let mut world = V8World::from_state(config, state).expect("state fits");
        let s = world.step().expect("tick");
        assert!(s.residual.abs() <= 2.0e-7 * (s.field_energy + s.organism_energy));
        let energy: BTreeMap<_, _> = (world.state().cells.iter())
            .filter(|c| c.alive() && own_waste.contains_key(&c.id))
            .map(|c| (c.id, c.energy))
            .collect();
        (own_waste, energy)
    };

    let (own_waste, plain) = after(&[]);
    let (_, crossfeed) = after(&[(
        "model = \"field-ecology-v8\"",
        "model = \"field-ecology-v8-crossfeed\"",
    )]);
    let mut seen = [0, 0];
    for (id, &own) in &own_waste {
        let (Some(&fed), Some(&now)) = (plain.get(id), crossfeed.get(id)) else {
            continue;
        };
        if own {
            assert!(now < 0.25 && fed > now, "{id}: {fed} in V8, {now} here");
        } else {
            assert_eq!(
                now.to_bits(),
                fed.to_bits(),
                "{id}: {fed} in V8, {now} here"
            );
        }
        seen[usize::from(own)] += 1;
    }
    assert!(seen.iter().all(|&n| n > 25), "only {seen:?} to compare");
}

#[test]
fn the_controls_remove_exactly_heredity_or_the_push() {
    let fresh = run(
        small(&[(
            "model = \"field-ecology-v8\"",
            "model = \"field-ecology-v8-fresh-offspring\"",
        )]),
        60,
    );
    let v8 = v8_table(fresh.config()).expect("[v8]").clone();
    let rng = SemanticRng::from_config(fresh.config()).expect("rng");
    let mut children = 0;
    for (slot, cell) in fresh.state().cells.iter().enumerate() {
        if cell.alive() && cell.lineage != cell.id {
            let mut own = vec![0; GENOME];
            founder(&rng, cell.key, &v8, &mut own).expect("founder");
            assert_eq!(
                own,
                fresh.state().genomes[slot * GENOME..(slot + 1) * GENOME]
            );
            children += 1;
        }
    }
    assert!(children > 20, "only {children} children to check");

    let still = run(
        small(&[
            (
                "model = \"field-ecology-v8\"",
                "model = \"field-ecology-v8-no-push\"",
            ),
            ("noise = 0.009067238762366786", "noise = 0.0"),
        ]),
        40,
    );
    assert!(still.state().cells.iter().all(|c| c.vel == [0.0, 0.0]));
}
