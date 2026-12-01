//! Independent `field-ecology-v4` genomes (`128 -> H1 -> H2 -> 48` + `E_reg[8x8]`),
//! deterministic founder initialization, clonal somatic fidelity, and correlated
//! L1/L2 hidden-neuron, retina-probe/morphogen-channel, and `E_reg` mutations (`V4-03`).

use flife_core::CoreError;
use flife_core::binary16::F16;
use flife_core::ids::OrganismId;
use flife_core::model::V4_MOMENT_CHANNELS;
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, box_muller, half_open_unit};
use flife_core::v4::V4MutationConfig;
use flife_neural::v4_abi::{V4_INPUT_LEN, V4_MOMENTS, V4_REC_LEN, V4BrainShape};

/// Number of conserved 8D chemistry affinity components in `field-ecology-v4`.
pub const V4_AFFINITY_LEN: usize = V4_MOMENT_CHANNELS as usize;

/// Maximum parameter magnitude clamp keeping F16 weights finite and well-scaled.
const MAX_WEIGHT_MAG: f64 = 16.0;

/// One `field-ecology-v4` organism's independent heritable genome (`INV-13`).
#[derive(Debug, Clone, PartialEq)]
pub struct V4Genome {
    /// 2-hidden-layer controller shape (`128 -> H1 -> H2 -> 48` + `E_reg[8x8]`).
    pub shape: V4BrainShape,
    /// Compact IEEE binary16 weights (`W0, b0, W1, b1, W2, b2, E_reg`).
    pub weights_f16: Vec<F16>,
    /// Heritable baseline 8D unit chemical affinity `a_base` (`||a_base||_2 == 1`).
    pub affinity_base: [f64; V4_AFFINITY_LEN],
    /// Heritable 8D asymmetric epigenetic division kick direction (`||d_epi||_2 == 1`).
    pub epigenetic_kick_dir: [f32; V4_REC_LEN],
}

/// Summary of mutations applied during one birth event.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct V4MutationSummary {
    /// Sparse point weights perturbed.
    pub point_weights: u32,
    /// Correlated L1 or L2 hidden neurons mutated.
    pub correlated_neurons: u32,
    /// Correlated retina probe or morphogen channel columns mutated.
    pub correlated_channels: u32,
    /// Epigenetic regulatory matrix `E_reg` rows mutated.
    pub ereg_rows: u32,
    /// Whether baseline 8D chemical affinity mutated.
    pub affinity_mutated: bool,
    /// Whether asymmetric epigenetic kick direction mutated.
    pub epigenetic_mutated: bool,
}

impl V4MutationSummary {
    /// Whether any heritable parameter changed.
    #[must_use]
    pub const fn any_changed(self) -> bool {
        self.point_weights > 0
            || self.correlated_neurons > 0
            || self.correlated_channels > 0
            || self.ereg_rows > 0
            || self.affinity_mutated
            || self.epigenetic_mutated
    }
}

fn normal_pair(w0: u64, w1: u64) -> (f64, f64) {
    match box_muller(w0, w1) {
        Ok([a, b]) => (a, b),
        Err(_) => (0.0, 0.0),
    }
}

fn round_f16_clamped(val: f64) -> F16 {
    let clamped = if val.is_finite() {
        val.clamp(-MAX_WEIGHT_MAG, MAX_WEIGHT_MAG)
    } else {
        0.0
    };
    F16::from_f64(clamped)
}

fn normalize_unit_8(v: &mut [f64; V4_AFFINITY_LEN]) {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-12 && norm.is_finite() {
        let inv = 1.0 / norm;
        for c in v.iter_mut() {
            *c *= inv;
        }
    } else {
        *v = [0.0; V4_AFFINITY_LEN];
        v[0] = 1.0;
    }
}

fn normalize_unit_rec(v: &mut [f32; V4_REC_LEN]) {
    let norm = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-12 && norm.is_finite() {
        let inv = 1.0 / norm;
        for c in v.iter_mut() {
            *c = (f64::from(*c) * inv) as f32;
        }
    } else {
        *v = [0.0; V4_REC_LEN];
        v[0] = 1.0;
    }
}

/// Deterministic founder `V4Genome` for `organism_id` under `world_seed` (`INV-11`).
///
/// Uses fan-in-scaled symmetric initialization for `W0`, `W1`, `W2`, modest `E_reg`
/// (`sigma = 0.25 / sqrt(8)`) so epigenetic differentiation starts gently differentiable
/// without scrambling founder chemistry, plus uniform unit 8D baseline affinity and
/// epigenetic division kick direction.
///
/// # Errors
/// [`CoreError::Overflow`] if a semantic lane overflows.
pub fn founder_v4_genome(
    world_seed: u64,
    organism_id: OrganismId,
    shape: V4BrainShape,
) -> Result<V4Genome, CoreError> {
    let rng = SemanticRng::new(world_seed);
    let entity = organism_id.get();

    let mut weights_f16 = vec![F16::ZERO; shape.total_params];
    let scale_w0 = (1.0 / (shape.input as f64)).sqrt();
    let scale_w1 = (1.0 / (shape.h1 as f64)).sqrt();
    let scale_w2 = (1.0 / (shape.h2 as f64)).sqrt();
    let scale_ereg = 0.25 * (1.0 / (V4_REC_LEN as f64)).sqrt();
    let w_lane = Lane::new(0, LaneKind::Weight, 0)?;

    let mut idx = 0_usize;
    let mut draw = 0_u64;
    while idx < shape.total_params {
        let block = rng.block(Address {
            stream: Stream::Founders,
            entity,
            ordinal: 0,
            lane: w_lane,
            draw,
        });
        draw += 1;
        let (n0, n1) = normal_pair(block[0], block[1]);
        let (n2, n3) = normal_pair(block[2], block[3]);
        for n in [n0, n1, n2, n3] {
            if idx >= shape.total_params {
                break;
            }
            let val = if idx < shape.b0_offset {
                n * scale_w0
            } else if idx < shape.w1_offset {
                n * 0.22
            } else if idx < shape.b1_offset {
                n * scale_w1
            } else if idx < shape.w2_offset {
                n * 0.20
            } else if idx < shape.b2_offset {
                n * scale_w2
            } else if idx < shape.ereg_offset {
                n * 0.15
            } else {
                n * scale_ereg
            };
            weights_f16[idx] = round_f16_clamped(val);
            idx += 1;
        }
    }

    let aff_lane = Lane::new(0, LaneKind::Affinity, 0)?;
    let mut affinity_base = [0.0_f64; V4_AFFINITY_LEN];
    for pair_idx in 0..(V4_AFFINITY_LEN / 2) {
        let block = rng.block(Address {
            stream: Stream::Founders,
            entity,
            ordinal: 0,
            lane: aff_lane,
            draw: pair_idx as u64,
        });
        let (a, b) = normal_pair(block[0], block[1]);
        affinity_base[2 * pair_idx] = a;
        affinity_base[2 * pair_idx + 1] = b;
    }
    normalize_unit_8(&mut affinity_base);

    let epi_lane = Lane::new(0, LaneKind::Direction, 0)?;
    let mut epigenetic_kick_dir = [0.0_f32; V4_REC_LEN];
    for pair_idx in 0..(V4_REC_LEN / 2) {
        let block = rng.block(Address {
            stream: Stream::Founders,
            entity,
            ordinal: 0,
            lane: epi_lane,
            draw: pair_idx as u64,
        });
        let (a, b) = normal_pair(block[0], block[1]);
        epigenetic_kick_dir[2 * pair_idx] = a as f32;
        epigenetic_kick_dir[2 * pair_idx + 1] = b as f32;
    }
    normalize_unit_rec(&mut epigenetic_kick_dir);

    Ok(V4Genome {
        shape,
        weights_f16,
        affinity_base,
        epigenetic_kick_dir,
    })
}

/// Mutate a `parent` [`V4Genome`] deterministically from `(world_seed, parent_id, birth_tick)`
/// with clonal somatic fidelity gating (`LaneKind::Attempt`) and correlated structural
/// mutations across L1/L2 neurons, geometric retina/morphogen channels, and `E_reg` (`V4-03`).
///
/// # Errors
/// [`CoreError::Overflow`] if a semantic lane overflows.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit pure mutation function keeps all physical mutation rates visible"
)]
pub fn mutate_v4_genome(
    world_seed: u64,
    parent_id: OrganismId,
    birth_tick: u64,
    parent: &V4Genome,
    point_weight_prob: f64,
    point_weight_std: f64,
    v4_mut: &V4MutationConfig,
    fixed_controller: bool,
) -> Result<(V4Genome, V4MutationSummary), CoreError> {
    let rng = SemanticRng::new(world_seed);
    let entity = parent_id.get();
    let shape = parent.shape;

    let mut child = parent.clone();
    let mut summary = V4MutationSummary::default();

    // Clonal somatic fidelity gating on dedicated `LaneKind::Attempt`
    let p_gen = v4_mut.genome_mutation_probability.clamp(0.0, 1.0);
    let p_chem = v4_mut.chemistry_mutation_probability.clamp(0.0, 1.0);
    let (do_genome_mut, do_chem_mut, do_epi_mut) = if p_gen >= 1.0 && p_chem >= 1.0 {
        (true, true, true)
    } else if p_gen <= 0.0 && p_chem <= 0.0 {
        (false, false, false)
    } else {
        let lane_gate = Lane::new(0, LaneKind::Attempt, 0)?;
        let gate = rng.block(Address {
            stream: Stream::Mutation,
            entity,
            ordinal: birth_tick,
            lane: lane_gate,
            draw: 0,
        });
        (
            p_gen >= 1.0 || (p_gen > 0.0 && half_open_unit(gate[0]) < p_gen),
            p_chem >= 1.0 || (p_chem > 0.0 && half_open_unit(gate[1]) < p_chem),
            p_gen >= 1.0 || (p_gen > 0.0 && half_open_unit(gate[2]) < p_gen),
        )
    };

    if !do_genome_mut && !do_chem_mut && !do_epi_mut {
        return Ok((child, summary));
    }

    let mut draw_counter = 0_u64;
    let lane_w = Lane::new(0, LaneKind::Weight, 0)?;
    let mut next_block = || -> [u64; 4] {
        let b = rng.block(Address {
            stream: Stream::Mutation,
            entity,
            ordinal: birth_tick,
            lane: lane_w,
            draw: draw_counter,
        });
        draw_counter += 1;
        b
    };

    if !fixed_controller && do_genome_mut {
        // 1. Sparse point weight mutations across all 2-layer weights + E_reg
        let n_params = shape.total_params;
        if point_weight_prob > 0.0 && point_weight_std > 0.0 {
            let expected = (point_weight_prob * (n_params as f64))
                .round()
                .clamp(1.0, 64.0) as u32;
            for _ in 0..expected {
                let b = next_block();
                let target = (b[0] as usize) % n_params;
                let (z, _) = normal_pair(b[1], b[2]);
                let old = f64::from(child.weights_f16[target].to_f32());
                let new_val = round_f16_clamped(old + z * point_weight_std);
                if new_val != child.weights_f16[target] {
                    child.weights_f16[target] = new_val;
                    summary.point_weights += 1;
                }
            }
        }

        // 2. Correlated hidden-neuron mutation (equally picks L1 or L2 neuron!)
        let gate_b = next_block();
        if v4_mut.correlated_std > 0.0
            && half_open_unit(gate_b[0]) < v4_mut.correlated_neuron_probability
        {
            if gate_b[2] & 1 == 0 {
                // Mutate an L1 neuron: W0[j][0..128], b0[j], W1[0..H2][j]
                let j = (gate_b[1] as usize) % shape.h1;
                let std_in = v4_mut.correlated_std * (1.0 / (shape.input as f64)).sqrt() * 2.5;
                let std_out = v4_mut.correlated_std * (1.0 / (shape.h1 as f64)).sqrt() * 2.0;
                let mut i = 0_usize;
                while i < shape.input {
                    let b = next_block();
                    let (n0, n1) = normal_pair(b[0], b[1]);
                    let (n2, n3) = normal_pair(b[2], b[3]);
                    for n in [n0, n1, n2, n3] {
                        if i >= shape.input {
                            break;
                        }
                        let slot = shape.w0_index(j, i);
                        let old = f64::from(child.weights_f16[slot].to_f32());
                        child.weights_f16[slot] = round_f16_clamped(old + n * std_in);
                        i += 1;
                    }
                }
                let b_bias = next_block();
                let (nb, _) = normal_pair(b_bias[0], b_bias[1]);
                let b_slot = shape.b0_index(j);
                child.weights_f16[b_slot] = round_f16_clamped(
                    f64::from(child.weights_f16[b_slot].to_f32()) + nb * v4_mut.correlated_std,
                );
                let mut k = 0_usize;
                while k < shape.h2 {
                    let b = next_block();
                    let (n0, n1) = normal_pair(b[0], b[1]);
                    let (n2, n3) = normal_pair(b[2], b[3]);
                    for n in [n0, n1, n2, n3] {
                        if k >= shape.h2 {
                            break;
                        }
                        let slot = shape.w1_index(k, j);
                        let old = f64::from(child.weights_f16[slot].to_f32());
                        child.weights_f16[slot] = round_f16_clamped(old + n * std_out);
                        k += 1;
                    }
                }
            } else {
                // Mutate an L2 neuron: W1[k][0..H1], b1[k], W2[0..48][k]
                let k = (gate_b[1] as usize) % shape.h2;
                let std_in = v4_mut.correlated_std * (1.0 / (shape.h1 as f64)).sqrt() * 2.2;
                let std_out = v4_mut.correlated_std * (1.0 / (shape.h2 as f64)).sqrt() * 2.0;
                let mut j = 0_usize;
                while j < shape.h1 {
                    let b = next_block();
                    let (n0, n1) = normal_pair(b[0], b[1]);
                    let (n2, n3) = normal_pair(b[2], b[3]);
                    for n in [n0, n1, n2, n3] {
                        if j >= shape.h1 {
                            break;
                        }
                        let slot = shape.w1_index(k, j);
                        let old = f64::from(child.weights_f16[slot].to_f32());
                        child.weights_f16[slot] = round_f16_clamped(old + n * std_in);
                        j += 1;
                    }
                }
                let b_bias = next_block();
                let (nb, _) = normal_pair(b_bias[0], b_bias[1]);
                let b_slot = shape.b1_index(k);
                child.weights_f16[b_slot] = round_f16_clamped(
                    f64::from(child.weights_f16[b_slot].to_f32()) + nb * v4_mut.correlated_std,
                );
                let mut o = 0_usize;
                while o < shape.output {
                    let b = next_block();
                    let (n0, n1) = normal_pair(b[0], b[1]);
                    let (n2, n3) = normal_pair(b[2], b[3]);
                    for n in [n0, n1, n2, n3] {
                        if o >= shape.output {
                            break;
                        }
                        let slot = shape.w2_index(o, k);
                        let old = f64::from(child.weights_f16[slot].to_f32());
                        child.weights_f16[slot] = round_f16_clamped(old + n * std_out);
                        o += 1;
                    }
                }
            }
            summary.correlated_neurons += 1;
        }

        // 3. Correlated retina-probe / morphogen-channel column mutation:
        //    Co-mutates a contiguous 4-input sensory motif (morphogen quartet, retina
        //    probe block, front species block, or gradient pair) into one L1 neuron!
        let ch_b = next_block();
        if v4_mut.correlated_std > 0.0
            && half_open_unit(ch_b[0]) < v4_mut.correlated_channel_probability
        {
            let group_pick = (ch_b[1] as usize) % 32; // 32 aligned 4-input groups covering 0..128
            let base_in = group_pick * 4;
            let j_pick = (ch_b[2] as usize) % shape.h1;
            let b_grp = next_block();
            let (n0, n1) = normal_pair(b_grp[0], b_grp[1]);
            let (n2, n3) = normal_pair(b_grp[2], b_grp[3]);
            for (d, n) in [n0, n1, n2, n3].into_iter().enumerate() {
                let s_idx = (base_in + d).min(V4_INPUT_LEN - 1);
                let slot = shape.w0_index(j_pick, s_idx);
                let old = f64::from(child.weights_f16[slot].to_f32());
                child.weights_f16[slot] = round_f16_clamped(old + n * v4_mut.correlated_std);
            }
            summary.correlated_channels += 1;
        }

        // 4. Correlated epigenetic regulatory matrix `E_reg[c][0..8]` row mutation:
        //    Perturbs how epigenetic state `h` regulates expressed chemical channel `c`!
        let er_b = next_block();
        if v4_mut.correlated_std > 0.0
            && half_open_unit(er_b[0]) < v4_mut.ereg_mutation_probability
        {
            let c_pick = (er_b[1] as usize) % V4_MOMENTS;
            let std_er = v4_mut.correlated_std * (1.0 / (V4_REC_LEN as f64)).sqrt();
            for pair_idx in 0..(V4_REC_LEN / 2) {
                let b = next_block();
                let (n0, n1) = normal_pair(b[0], b[1]);
                for (d, n) in [n0, n1].into_iter().enumerate() {
                    let slot = shape.ereg_index(c_pick, 2 * pair_idx + d);
                    let old = f64::from(child.weights_f16[slot].to_f32());
                    child.weights_f16[slot] = round_f16_clamped(old + n * std_er);
                }
            }
            summary.ereg_rows += 1;
        }
    }

    // 5. Mutate baseline 8D chemical affinity on unit sphere S^7
    if do_chem_mut && v4_mut.chemistry_mutation_std > 0.0 {
        for pair_idx in 0..(V4_AFFINITY_LEN / 2) {
            let b = next_block();
            let (n0, n1) = normal_pair(b[0], b[1]);
            child.affinity_base[2 * pair_idx] += n0 * v4_mut.chemistry_mutation_std;
            child.affinity_base[2 * pair_idx + 1] += n1 * v4_mut.chemistry_mutation_std;
        }
        normalize_unit_8(&mut child.affinity_base);
        if child.affinity_base != parent.affinity_base {
            summary.affinity_mutated = true;
        }
    }

    // 6. Mutate 8D asymmetric epigenetic division kick direction
    if do_epi_mut && v4_mut.epigenetic_bias_mutation_std > 0.0 {
        for pair_idx in 0..(V4_REC_LEN / 2) {
            let b = next_block();
            let (n0, n1) = normal_pair(b[0], b[1]);
            child.epigenetic_kick_dir[2 * pair_idx] +=
                (n0 * v4_mut.epigenetic_bias_mutation_std) as f32;
            child.epigenetic_kick_dir[2 * pair_idx + 1] +=
                (n1 * v4_mut.epigenetic_bias_mutation_std) as f32;
        }
        normalize_unit_rec(&mut child.epigenetic_kick_dir);
        if child.epigenetic_kick_dir != parent.epigenetic_kick_dir {
            summary.epigenetic_mutated = true;
        }
    }

    Ok((child, summary))
}
