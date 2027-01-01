//! `flife_genome::v8`: where each gene sits, and what founders and mutation may
//! and may not do. The expected positions and ranges are written out here.

use std::ops::Range;

use flife_core::ValidatedConfig;
use flife_core::binary16::F16;
use flife_core::rng::SemanticRng;
use flife_genome::v8::{
    DAMPING, GENOME, HIDDEN_BIASES, INPUT_WEIGHTS, OUTPUT_BIASES, OUTPUT_WEIGHTS, PUSH, PUSH_GAIN,
    RATE, RECURRENT_WEIGHTS, SENSE_FAR, SENSE_RANGE, founder, mutate,
};

const PRESET: &str = include_str!("../../../presets/foam-uniform-v8.toml");

/// The preset with the two mutation probabilities of `[v8.heredity]` replaced.
/// They are replaced together because another table also has a
/// `weight_probability`.
#[expect(clippy::expect_used, reason = "test helper")]
fn config(chemistry: f64, weights: f64) -> ValidatedConfig {
    let from = "chemistry_probability = 0.0213508\nweight_probability = 0.01\n";
    let to = format!("chemistry_probability = {chemistry:?}\nweight_probability = {weights:?}\n");
    assert_eq!(PRESET.matches(from).count(), 1, "`{from}` must occur once");
    ValidatedConfig::from_toml(&PRESET.replace(from, &to)).expect("validates")
}

#[expect(clippy::expect_used, reason = "test helper")]
fn born(config: &ValidatedConfig, seed: u64, id: u64) -> Vec<u16> {
    let v8 = config.config().v8.as_ref().expect("a V8 model");
    let mut genome = vec![0; GENOME];
    founder(&SemanticRng::new(seed), id, v8, &mut genome).expect("founder");
    genome
}

#[expect(clippy::expect_used, reason = "test helper")]
fn child(config: &ValidatedConfig, genome: &[u16], parent: u64, tick: u64) -> Vec<u16> {
    let v8 = config.config().v8.as_ref().expect("a V8 model");
    let mut copy = genome.to_vec();
    mutate(&SemanticRng::new(7), parent, tick, v8, &mut copy).expect("mutation");
    copy
}

fn value(bits: u16) -> f32 {
    F16::from_bits(bits).to_f32()
}

fn changed(a: &[u16], b: &[u16], genes: Range<usize>) -> usize {
    genes.filter(|&g| a[g] != b[g]).count()
}

#[test]
fn every_gene_has_one_place() {
    let starts = [
        PUSH,
        RATE,
        DAMPING,
        PUSH_GAIN,
        SENSE_RANGE,
        SENSE_FAR,
        INPUT_WEIGHTS,
        RECURRENT_WEIGHTS,
        HIDDEN_BIASES,
        OUTPUT_WEIGHTS,
        OUTPUT_BIASES,
        GENOME,
    ];
    let expected = [32, 64, 96, 97, 98, 99, 100, 1764, 2020, 2036, 3124, 3192];
    assert_eq!(starts, expected);
}

#[test]
fn founders_depend_on_seed_and_identity_and_start_in_range() {
    let config = config(0.02, 0.01);
    let one = born(&config, 7, 1);
    assert_eq!(one, born(&config, 7, 1));
    assert_ne!(one, born(&config, 7, 2));
    assert_ne!(one, born(&config, 8, 1));

    let (mut below, mut above) = ([0; 2], [0; 2]);
    for id in 1..=200 {
        let genome = born(&config, 7, id);
        assert!(genome.iter().all(|&g| value(g).is_finite()));
        assert!(genome[..32].iter().all(|&g| value(g).abs() <= 1.0));
        assert!(
            genome[64..96]
                .iter()
                .all(|&g| (0.0..=1.0).contains(&value(g)))
        );
        for (k, gene) in [98, 99].into_iter().enumerate() {
            let z = value(genome[gene]);
            assert!(z.abs() <= 1.0, "gene {gene} starts at {z}");
            below[k] += usize::from(z < 0.0);
            above[k] += usize::from(z > 0.0);
        }
    }
    // Both sensing genes start on either side of zero about equally often:
    // 100 of 200 expected, standard deviation 7.
    for n in below.into_iter().chain(above) {
        assert!((65..=135).contains(&n), "{below:?} below, {above:?} above");
    }
}

#[test]
fn mutation_touches_only_the_genes_it_is_allowed_to_and_keeps_their_ranges() {
    let parent = born(&config(0.02, 0.01), 7, 1);

    let none = config(0.0, 0.0);
    assert_eq!(child(&none, &parent, 1, 50), parent);

    let chemistry = config(1.0, 0.0);
    let mut genome = child(&chemistry, &parent, 1, 50);
    assert_eq!(genome, child(&chemistry, &parent, 1, 50));
    assert_ne!(genome, child(&chemistry, &parent, 1, 51));
    assert_ne!(genome, child(&chemistry, &parent, 2, 50));
    assert!(changed(&parent, &genome, 0..100) > 80);
    assert_eq!(changed(&parent, &genome, 100..3192), 0);
    for tick in 51..251 {
        genome = child(&chemistry, &genome, 1, tick);
    }
    assert!(genome[..32].iter().all(|&g| value(g).abs() <= 1.0));
    assert!(genome[32..64].iter().all(|&g| value(g).abs() <= 2.0));
    assert!(
        genome[64..96]
            .iter()
            .all(|&g| (0.0..=1.0).contains(&value(g)))
    );
    assert!(genome[96..100].iter().all(|&g| value(g).abs() <= 2.0));

    let weights = child(&config(0.0, 1.0), &parent, 1, 50);
    assert_eq!(changed(&parent, &weights, 0..100), 0);
    assert!(changed(&parent, &weights, 100..3192) > 2900);
}
