//! `V4-03` genome tests: deterministic founder 2-layer F16 brains (`128->48->32->48` + `E_reg`),
//! clonal somatic fidelity (`p = 0` exact clone), correlated L1/L2 neuron & `E_reg` mutations,
//! and `fixed-controller` ablation preserving controller weights verbatim.

use flife_core::ids::OrganismId;
use flife_core::v4::V4MutationConfig;
use flife_genome::v4_mutation::{founder_v4_genome, mutate_v4_genome};
use flife_neural::v4_abi::V4BrainShape;

#[test]
fn founder_v4_genomes_are_deterministic_unit_norm_and_independent() {
    let shape = V4BrainShape::new(48, 32).expect("48x32");
    assert_eq!(shape.total_params, 9_408);

    let g1 = founder_v4_genome(12345, OrganismId::new(1), shape).expect("g1");
    let g1_again = founder_v4_genome(12345, OrganismId::new(1), shape).expect("g1b");
    let g2 = founder_v4_genome(12345, OrganismId::new(2), shape).expect("g2");

    assert_eq!(g1, g1_again);
    assert_ne!(g1.weights_f16, g2.weights_f16);
    assert_ne!(g1.affinity_base, g2.affinity_base);
    let norm = g1.affinity_base.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-12);
    assert!(g1.weights_f16.iter().all(|w| w.to_f32().is_finite()));
}

#[test]
fn clonal_fidelity_correlated_mutations_and_fixed_controller_work_cleanly() {
    let shape = V4BrainShape::new(32, 24).expect("32x24");
    let parent = founder_v4_genome(777, OrganismId::new(10), shape).expect("parent");

    // 1. Clonal somatic fidelity: p_genome = 0, p_chem = 0 -> EXACT clone
    let clone_cfg = V4MutationConfig {
        genome_mutation_probability: 0.0,
        chemistry_mutation_probability: 0.0,
        ..V4MutationConfig::default()
    };
    let (clone, sum_clone) = mutate_v4_genome(
        777,
        OrganismId::new(10),
        5,
        &parent,
        0.02,
        0.1,
        &clone_cfg,
        false,
    )
    .expect("clone");
    assert_eq!(clone, parent);
    assert!(!sum_clone.any_changed());

    // 2. Full correlated mutation (p = 1.0) hits point, L1/L2 neuron, channel, E_reg, and chemistry
    let full_cfg = V4MutationConfig {
        genome_mutation_probability: 1.0,
        chemistry_mutation_probability: 1.0,
        correlated_neuron_probability: 1.0,
        correlated_channel_probability: 1.0,
        ereg_mutation_probability: 1.0,
        ..V4MutationConfig::default()
    };
    let (child, sum_full) = mutate_v4_genome(
        777,
        OrganismId::new(10),
        5,
        &parent,
        0.005,
        0.08,
        &full_cfg,
        false,
    )
    .expect("full");
    assert!(sum_full.point_weights > 0);
    assert_eq!(sum_full.correlated_neurons, 1);
    assert_eq!(sum_full.correlated_channels, 1);
    assert_eq!(sum_full.ereg_rows, 1);
    assert!(sum_full.affinity_mutated);
    assert!(sum_full.epigenetic_mutated);
    assert_ne!(child.weights_f16, parent.weights_f16);
    assert_ne!(child.affinity_base, parent.affinity_base);
    // Verify E_reg tail actually changed!
    assert_ne!(
        child.weights_f16[shape.ereg_offset..],
        parent.weights_f16[shape.ereg_offset..]
    );

    // 3. `fixed_controller = true` preserves weights_f16 verbatim while chemistry still mutates!
    let (fixed_child, sum_fixed) = mutate_v4_genome(
        777,
        OrganismId::new(10),
        5,
        &parent,
        0.005,
        0.08,
        &full_cfg,
        true,
    )
    .expect("fixed");
    assert_eq!(fixed_child.weights_f16, parent.weights_f16);
    assert!(sum_fixed.affinity_mutated);
    assert_ne!(fixed_child.affinity_base, parent.affinity_base);
}
