//! Unit tests for `flife_genome::v4_mutation`.

use flife_core::ids::OrganismId;
use flife_core::v4::V4Config;
use flife_genome::v4_mutation::{founder_v4_genome, mutate_v4_genome};
use flife_neural::v4_abi::V4BrainShape;

#[test]
fn v4_founder_and_mutation_are_deterministic_and_respect_bounds() {
    let shape = V4BrainShape::new(16).expect("shape");
    let v4 = V4Config::default();
    let id = OrganismId::new(42);
    let g1 = founder_v4_genome(777, id, shape, &v4).expect("g1");
    let g2 = founder_v4_genome(777, id, shape, &v4).expect("g2");
    assert_eq!(g1, g2);
    assert_eq!(g1.weights_f16.len(), 752);

    let c1 = mutate_v4_genome(777, id, 10, &g1, &v4, false).expect("c1");
    let c2 = mutate_v4_genome(777, id, 10, &g1, &v4, false).expect("c2");
    assert_eq!(c1, c2);
    assert_ne!(c1, g1);

    // Fixed controller keeps weights identical while mutating traits:
    let cf = mutate_v4_genome(777, id, 10, &g1, &v4, true).expect("cf");
    assert_eq!(cf.weights_f16, g1.weights_f16);
    assert_ne!(cf.base_chem, g1.base_chem);
}
