//! `V3-06` genome tests: deterministic founder initialization, correlated
//! hidden-neuron / sensor-channel / skip-reflex mutations, `fixed-controller`
//! ablation isolation, and semantic-RNG determinism (`INV-11`, `INV-13`).

use flife_core::ids::OrganismId;
use flife_core::v3::V3MutationConfig;
use flife_genome::v3_mutation::{founder_v3_genome, mutate_v3_genome};
use flife_neural::v3_abi::V3_INPUT_LEN;
use flife_neural::v3_controller::{SkipRecurrentShape, evaluate_skip_recurrent_f16};

#[test]
fn v3_06_founder_genomes_are_deterministic_independent_and_unit_affinity() {
    let shape = SkipRecurrentShape::new(24, true).expect("shape");
    let g1 = founder_v3_genome(12345, OrganismId::new(1), shape).expect("g1");
    let g1_again = founder_v3_genome(12345, OrganismId::new(1), shape).expect("g1b");
    let g2 = founder_v3_genome(12345, OrganismId::new(2), shape).expect("g2");

    assert_eq!(g1, g1_again, "founder genome must be purely deterministic");
    assert_ne!(
        g1.weights_f16, g2.weights_f16,
        "distinct organisms must hold independent weights (INV-13)"
    );
    assert_ne!(g1.affinity, g2.affinity);

    let norm: f64 = g1.affinity.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-12);
    let epi_norm: f64 = g1
        .epigenetic_kick_dir
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    assert!((epi_norm - 1.0).abs() < 1e-6);
}

#[test]
fn v3_06_correlated_mutations_produce_coherent_behavioral_diversity_and_respect_fixed_control() {
    let shape = SkipRecurrentShape::new(16, true).expect("shape");
    let parent_id = OrganismId::new(7);
    let parent = founder_v3_genome(99, parent_id, shape).expect("parent");
    let mut_cfg = V3MutationConfig {
        correlated_neuron_probability: 1.0,
        correlated_channel_probability: 1.0,
        skip_reflex_probability: 1.0,
        correlated_std: 0.25,
        chemistry_mutation_std: 0.15,
        epigenetic_bias_mutation_std: 0.15,
        genome_mutation_probability: 1.0,
        chemistry_mutation_probability: 1.0,
    };

    let (child_a, sum_a) =
        mutate_v3_genome(99, parent_id, 42, &parent, 0.005, 0.05, &mut_cfg, false).expect("mut a");
    let (child_b, sum_b) =
        mutate_v3_genome(99, parent_id, 42, &parent, 0.005, 0.05, &mut_cfg, false).expect("mut b");
    assert_eq!(
        child_a, child_b,
        "semantic RNG mutations must replay bit-for-bit (INV-11)"
    );
    assert_eq!(sum_a, sum_b);
    assert!(sum_a.any_changed());
    assert_eq!(sum_a.correlated_neurons, 1);
    assert_eq!(sum_a.correlated_channels, 1);
    assert_eq!(sum_a.skip_reflex_rows, 1);
    assert!(sum_a.affinity_mutated);
    assert!(sum_a.epigenetic_mutated);

    // Check that behavioral outputs shift measurably on a probe sensor input!
    let mut probe = [0.0_f32; V3_INPUT_LEN];
    for (i, x) in probe.iter_mut().enumerate() {
        *x = ((i as f32) * 0.13).sin();
    }
    let y_parent = evaluate_skip_recurrent_f16(shape, &parent.weights_f16, &probe).expect("yp");
    let y_child = evaluate_skip_recurrent_f16(shape, &child_a.weights_f16, &probe).expect("yc");
    let delta: f32 = y_parent
        .iter()
        .zip(y_child.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        delta > 0.2,
        "correlated mutations must create meaningful behavioral shifts: L1 delta={delta}"
    );

    // Fixed-controller ablation: controller weights stay 100% identical while affinity/epigenetic mutate!
    let (fixed_child, fixed_sum) =
        mutate_v3_genome(99, parent_id, 42, &parent, 0.005, 0.05, &mut_cfg, true).expect("fixed");
    assert_eq!(fixed_child.weights_f16, parent.weights_f16);
    assert_eq!(fixed_sum.point_weights, 0);
    assert_eq!(fixed_sum.correlated_neurons, 0);
    assert_eq!(fixed_sum.correlated_channels, 0);
    assert_eq!(fixed_sum.skip_reflex_rows, 0);
    assert!(fixed_sum.affinity_mutated);
    assert!(fixed_sum.epigenetic_mutated);

    // Clonal somatic fidelity: p_genome = 0, p_chem = 0 produces exact somatic clones!
    let clonal_cfg = V3MutationConfig {
        genome_mutation_probability: 0.0,
        chemistry_mutation_probability: 0.0,
        ..mut_cfg
    };
    let (clone_child, clone_sum) =
        mutate_v3_genome(99, parent_id, 42, &parent, 0.05, 0.2, &clonal_cfg, false).expect("clone");
    assert_eq!(
        clone_child, parent,
        "p=0 somatic division must be an exact clone"
    );
    assert!(!clone_sum.any_changed());
}
