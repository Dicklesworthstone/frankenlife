//! Unit tests for `flife_neural::v4_abi` (`28 -> H -> 16` + `E_reg[4x4]`).

use flife_core::binary16::F16;
use flife_neural::v4_abi::{
    V4_INPUT_LEN, V4_RAW_OUT_LEN, V4BrainShape, eval_v4_brain, express_epigenetic_chem,
};

#[test]
fn v4_cellular_brain_shape_linear_output_and_epigenetic_unit_norm() {
    let shape = V4BrainShape::new(16).expect("shape");
    assert_eq!(shape.total_params, 752);
    assert_eq!(shape.off_ereg, 736);

    // Zero weights + non-zero b2 verifies final layer is strictly linear (no double-sigmoid):
    let mut weights = vec![0_u16; shape.total_params];
    weights[shape.off_b2] = F16::from_f64(3.5).to_bits();
    let out = eval_v4_brain(&[0.5_f32; V4_INPUT_LEN], &weights, shape);
    assert_eq!(out.len(), V4_RAW_OUT_LEN);
    assert!((out[0] - 3.5).abs() < 1e-3);

    // Epigenetic expression always lands on unit sphere S^3:
    for idx in shape.off_ereg..shape.total_params {
        weights[idx] = F16::from_f64(0.5).to_bits();
    }
    let c_eff = express_epigenetic_chem(
        &[1.0, 0.0, 0.0, 0.0],
        &[0.5, -0.5, 0.25, 0.75],
        &weights[shape.off_ereg..],
        1.1,
    );
    let norm = (c_eff[0] * c_eff[0] + c_eff[1] * c_eff[1] + c_eff[2] * c_eff[2] + c_eff[3] * c_eff[3])
        .sqrt();
    assert!((norm - 1.0).abs() < 1e-5);
}
