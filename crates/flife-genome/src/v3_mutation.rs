//! Compact `field-ecology-v3` genomes, deterministic founder initialization,
//! and high-evolvability correlated module/channel/reflex mutations (`V3-06`).
//!
//! Solves the `v1` evolutionary bottleneck (mutating `<= 8` weights of `9,988`
//! by `sigma = 0.02`, requiring `~10^5` generations for one coherent reflex)
//! using strictly semantic Philox RNG (`INV-11`, `INV-13`):
//! 1. **Point weight mutations** across `W0, b0, W1, b1, W_skip`
//! 2. **Correlated hidden-neuron mutations**: perturbs an entire hidden neuron's
//!    fan-in row `W0[h][*]` and fan-out column `W1[*][h]` + `b0[h]` together so
//!    new nonlinear feature detectors (e.g., iso-contour shell locks `tanh(alpha*s_k - beta)`)
//!    emerge in tens of generations instead of hundreds of thousands.
//! 3. **Correlated morphogen/sensor-channel mutations**: co-mutates weights
//!    reading a morphogen triplet `(s_k, d_par s_k, d_perp s_k)` or energy/fluid
//!    triplet into a motor/secretion/hidden unit together.
//! 4. **Skip-reflex burst mutations**: perturbs a coherent motor row of the
//!    direct `64 -> 12` sensor-to-motor skip matrix `W_skip` for rapid chemotactic
//!    and avoidance adaptation.
//! 5. **Heritable 8D chemistry affinity & asymmetric epigenetic bias mutations**.

use flife_core::CoreError;
use flife_core::binary16::F16;
use flife_core::ids::OrganismId;
use flife_core::model::V3_MOMENT_CHANNELS;
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, box_muller, half_open_unit};
use flife_core::v3::V3MutationConfig;
use flife_neural::v3_abi::{V3_INPUT_LEN, V3_REC_LEN};
use flife_neural::v3_controller::SkipRecurrentShape;

/// Number of conserved 8D chemistry affinity components in `field-ecology-v3`.
pub const V3_AFFINITY_LEN: usize = V3_MOMENT_CHANNELS as usize;

/// Maximum parameter magnitude clamp keeping F16 weights finite and well-scaled.
const MAX_WEIGHT_MAG: f64 = 16.0;

/// One `field-ecology-v3` organism's heritable genome (`INV-13`: every organism
/// owns its own independent weights — never shared policy).
#[derive(Debug, Clone, PartialEq)]
pub struct V3Genome {
    /// Controller shape (`I=64, H in {16,24,32,...}, O=52, skip_out in {0,12}`).
    pub shape: SkipRecurrentShape,
    /// Compact IEEE binary16 weights matching Metal `half4` and CUDA `half2/half4`.
    pub weights_f16: Vec<F16>,
    /// Unit-norm 8D conserved metabolic affinity vector `a` (`||a||_2 == 1`).
    pub affinity: [f64; V3_AFFINITY_LEN],
    /// Heritable 8D epigenetic asymmetric division kick direction `d_epi` (`||d_epi||_2 <= 1`).
    /// When a parent divides with neural kick `kappa_diff`, child inherits
    /// `clamp(h_parent + kappa_diff * asym_scale * d_epi, -1, 1)` enabling
    /// clonal stem-cell bilayer differentiation!
    pub epigenetic_kick_dir: [f32; V3_REC_LEN],
}

/// Summary of mutations applied during one birth event.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct V3MutationSummary {
    /// Point weights perturbed.
    pub point_weights: u32,
    /// Correlated hidden neurons mutated.
    pub correlated_neurons: u32,
    /// Correlated sensor/morphogen channel triplets mutated.
    pub correlated_channels: u32,
    /// Direct skip-reflex motor rows mutated.
    pub skip_reflex_rows: u32,
    /// Whether 8D affinity mutated.
    pub affinity_mutated: bool,
    /// Whether epigenetic kick direction mutated.
    pub epigenetic_mutated: bool,
}

impl V3MutationSummary {
    /// Whether any heritable parameter changed.
    #[must_use]
    pub const fn any_changed(self) -> bool {
        self.point_weights > 0
            || self.correlated_neurons > 0
            || self.correlated_channels > 0
            || self.skip_reflex_rows > 0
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

fn normalize_unit_8(v: &mut [f64; V3_AFFINITY_LEN]) {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-12 && norm.is_finite() {
        let inv = 1.0 / norm;
        for c in v.iter_mut() {
            *c *= inv;
        }
    } else {
        *v = [0.0; V3_AFFINITY_LEN];
        v[0] = 1.0;
    }
}

fn normalize_unit_rec(v: &mut [f32; V3_REC_LEN]) {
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
        *v = [0.0; V3_REC_LEN];
        v[0] = 1.0;
    }
}

/// Deterministic founder genome for `organism_id` under `world_seed` (`INV-11`).
///
/// Uses fan-in-scaled symmetric initialization for `W0`, `W1`, and small-gain
/// `W_skip` (so founders immediately exhibit diverse taxis/avoidance behaviors
/// without saturating into dead extremes!), plus uniform unit 8D affinity and
/// epigenetic differentiation direction.
///
/// # Errors
/// [`CoreError::Overflow`] if a semantic lane index overflows.
pub fn founder_v3_genome(
    world_seed: u64,
    organism_id: OrganismId,
    shape: SkipRecurrentShape,
) -> Result<V3Genome, CoreError> {
    let rng = SemanticRng::new(world_seed);
    let entity = organism_id.get();

    // 1. Weights (fan-in scaled uniform/normal in F16)
    let mut weights_f16 = vec![F16::ZERO; shape.total_params];
    let scale_w0 = (1.0 / (shape.input as f64)).sqrt();
    let scale_w1 = (1.0 / (shape.hidden as f64)).sqrt();
    let scale_skip = 0.35 * (1.0 / (shape.input as f64)).sqrt();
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
                // Hidden biases initialized slightly spread so neurons tile
                // morphogen concentration thresholds from generation 0!
                n * 0.25
            } else if idx < shape.b1_offset {
                n * scale_w1
            } else if idx < shape.w_skip_offset {
                // Output biases zero-centered (reproduction/emission slightly modest)
                n * 0.15
            } else {
                n * scale_skip
            };
            weights_f16[idx] = round_f16_clamped(val);
            idx += 1;
        }
    }

    // 2. Unit 8D chemical affinity direction
    let aff_lane = Lane::new(0, LaneKind::Affinity, 0)?;
    let mut affinity = [0.0_f64; V3_AFFINITY_LEN];
    for pair_idx in 0..(V3_AFFINITY_LEN / 2) {
        let block = rng.block(Address {
            stream: Stream::Founders,
            entity,
            ordinal: 0,
            lane: aff_lane,
            draw: pair_idx as u64,
        });
        let (a, b) = normal_pair(block[0], block[1]);
        affinity[2 * pair_idx] = a;
        affinity[2 * pair_idx + 1] = b;
    }
    normalize_unit_8(&mut affinity);

    // 3. Unit 8D asymmetric epigenetic differentiation kick direction
    let epi_lane = Lane::new(0, LaneKind::Direction, 0)?;
    let mut epigenetic_kick_dir = [0.0_f32; V3_REC_LEN];
    for pair_idx in 0..(V3_REC_LEN / 2) {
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

    Ok(V3Genome {
        shape,
        weights_f16,
        affinity,
        epigenetic_kick_dir,
    })
}

/// Mutate a `parent` [`V3Genome`] deterministically from `(world_seed, parent_id, birth_tick)`
/// using point mutations + correlated hidden-neuron, morphogen-channel triplet,
/// and skip-reflex mutations (`V3-06`, `INV-11`, `INV-13`).
///
/// When `fixed_controller` is `true` (`field-ecology-v3-fixed-controller` ablation),
/// controller weights are copied verbatim while 8D chemistry affinity and epigenetic
/// traits still mutate normally.
///
/// # Errors
/// [`CoreError::Overflow`] if semantic RNG lane construction overflows.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit pure mutation function keeps all physical mutation rates visible"
)]
pub fn mutate_v3_genome(
    world_seed: u64,
    parent_id: OrganismId,
    birth_tick: u64,
    parent: &V3Genome,
    point_weight_prob: f64,
    point_weight_std: f64,
    v3_mut: &V3MutationConfig,
    fixed_controller: bool,
) -> Result<(V3Genome, V3MutationSummary), CoreError> {
    let rng = SemanticRng::new(world_seed);
    let entity = parent_id.get();
    let shape = parent.shape;

    let mut child = parent.clone();
    let mut summary = V3MutationSummary::default();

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

    // Clonal somatic fidelity gating on an isolated Attempt lane so legacy
    // p == 1.0 configs draw zero extra Weight blocks and remain bit-identical!
    let p_gen = v3_mut.genome_mutation_probability.clamp(0.0, 1.0);
    let p_chem = v3_mut.chemistry_mutation_probability.clamp(0.0, 1.0);
    let (do_genome_mut, do_chem_mut, do_epi_mut) = if p_gen >= 1.0 && p_chem >= 1.0 {
        (true, true, true)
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
            p_gen >= 1.0 || half_open_unit(gate[0]) < p_gen,
            p_chem >= 1.0 || half_open_unit(gate[1]) < p_chem,
            p_gen >= 1.0 || half_open_unit(gate[2]) < p_gen,
        )
    };

    if !fixed_controller && do_genome_mut {
        // 1. Sparse point weight mutations (draw expected count via fast Bernoulli/stride)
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

        // 2. Correlated hidden-neuron mutation: perturb one hidden neuron's fan-in row,
        //    bias, and fan-out column coherently so a new nonlinear detector emerges fast!
        let gate_b = next_block();
        if v3_mut.correlated_std > 0.0
            && half_open_unit(gate_b[0]) < v3_mut.correlated_neuron_probability
        {
            let h = (gate_b[1] as usize) % shape.hidden;
            let std_in = v3_mut.correlated_std * (1.0 / (shape.input as f64)).sqrt() * 2.5;
            let std_out = v3_mut.correlated_std * (1.0 / (shape.hidden as f64)).sqrt() * 2.0;
            // Perturb W0[h][0..64]
            let mut i = 0_usize;
            while i < shape.input {
                let b = next_block();
                let (n0, n1) = normal_pair(b[0], b[1]);
                let (n2, n3) = normal_pair(b[2], b[3]);
                for n in [n0, n1, n2, n3] {
                    if i >= shape.input {
                        break;
                    }
                    let slot = shape.w0_index(h, i);
                    let old = f64::from(child.weights_f16[slot].to_f32());
                    child.weights_f16[slot] = round_f16_clamped(old + n * std_in);
                    i += 1;
                }
            }
            // Perturb b0[h]
            let b_bias = next_block();
            let (nb, _) = normal_pair(b_bias[0], b_bias[1]);
            let b_slot = shape.b0_index(h);
            child.weights_f16[b_slot] = round_f16_clamped(
                f64::from(child.weights_f16[b_slot].to_f32()) + nb * v3_mut.correlated_std,
            );
            // Perturb W1[0..52][h]
            let mut o = 0_usize;
            while o < shape.output {
                let b = next_block();
                let (n0, n1) = normal_pair(b[0], b[1]);
                let (n2, n3) = normal_pair(b[2], b[3]);
                for n in [n0, n1, n2, n3] {
                    if o >= shape.output {
                        break;
                    }
                    let slot = shape.w1_index(o, h);
                    let old = f64::from(child.weights_f16[slot].to_f32());
                    child.weights_f16[slot] = round_f16_clamped(old + n * std_out);
                    o += 1;
                }
            }
            summary.correlated_neurons += 1;
        }

        // 3. Correlated morphogen / sensor-channel triplet mutation:
        //    Pick one of the 8 morphogen channels (sensor lanes 18 + 3*k .. +3) or
        //    energy/pressure/fluid/wall triplets and co-mutate its connections across
        //    a small subset of hidden units AND direct skip motor rows!
        let ch_b = next_block();
        if v3_mut.correlated_std > 0.0
            && half_open_unit(ch_b[0]) < v3_mut.correlated_channel_probability
        {
            // 13 natural sensor triplets:
            // 0: q_near (0..3), 1: q_far (3..6), 2..10: morphogens 0..8 (18..42),
            // 10: pressure (42..45), 11: fluid (45..48), 12: walls (48..51)
            let triplet_pick = (ch_b[1] as usize) % 13;
            let base_in = match triplet_pick {
                0 => 0,
                1 => 3,
                2..=9 => 18 + 3 * (triplet_pick - 2),
                10 => 42,
                11 => 45,
                _ => 48,
            };
            let h_pick = (ch_b[2] as usize) % shape.hidden;
            let b_tri = next_block();
            let (n0, n1) = normal_pair(b_tri[0], b_tri[1]);
            let (n2, n3) = normal_pair(b_tri[2], b_tri[3]);
            for (dt, n) in [n0, n1, n2].into_iter().enumerate() {
                let s_idx = (base_in + dt).min(V3_INPUT_LEN - 1);
                let slot = shape.w0_index(h_pick, s_idx);
                let old = f64::from(child.weights_f16[slot].to_f32());
                child.weights_f16[slot] = round_f16_clamped(old + n * v3_mut.correlated_std);
            }
            // Also co-mutate the corresponding morphogen chemotaxis / motor output weight!
            if (2..=9).contains(&triplet_pick) {
                let m_ch = triplet_pick - 2;
                let motor_out = 4 + m_ch; // morphogen_chemotaxis[m_ch]
                let slot_w1 = shape.w1_index(motor_out, h_pick);
                let old_w1 = f64::from(child.weights_f16[slot_w1].to_f32());
                child.weights_f16[slot_w1] = round_f16_clamped(old_w1 + n3 * v3_mut.correlated_std);
            }
            summary.correlated_channels += 1;
        }

        // 4. Direct skip-reflex motor row burst mutation (`W_skip[motor_o][*]`)
        let sk_b = next_block();
        if shape.skip_output > 0
            && v3_mut.correlated_std > 0.0
            && half_open_unit(sk_b[0]) < v3_mut.skip_reflex_probability
        {
            let motor_o = (sk_b[1] as usize) % shape.skip_output;
            let std_skip = v3_mut.correlated_std * (1.0 / (shape.input as f64)).sqrt() * 1.8;
            let mut i = 0_usize;
            while i < shape.input {
                let b = next_block();
                let (n0, n1) = normal_pair(b[0], b[1]);
                let (n2, n3) = normal_pair(b[2], b[3]);
                for n in [n0, n1, n2, n3] {
                    if i >= shape.input {
                        break;
                    }
                    let slot = shape.w_skip_index(motor_o, i);
                    let old = f64::from(child.weights_f16[slot].to_f32());
                    child.weights_f16[slot] = round_f16_clamped(old + n * std_skip);
                    i += 1;
                }
            }
            summary.skip_reflex_rows += 1;
        }
    }

    // 5. Mutate 8D chemical affinity direction on the unit sphere S^7
    if do_chem_mut && v3_mut.chemistry_mutation_std > 0.0 {
        for pair_idx in 0..(V3_AFFINITY_LEN / 2) {
            let b = next_block();
            let (n0, n1) = normal_pair(b[0], b[1]);
            child.affinity[2 * pair_idx] += n0 * v3_mut.chemistry_mutation_std;
            child.affinity[2 * pair_idx + 1] += n1 * v3_mut.chemistry_mutation_std;
        }
        normalize_unit_8(&mut child.affinity);
        if child.affinity != parent.affinity {
            summary.affinity_mutated = true;
        }
    }

    // 6. Mutate 8D asymmetric epigenetic differentiation direction
    if do_epi_mut && v3_mut.epigenetic_bias_mutation_std > 0.0 {
        for pair_idx in 0..(V3_REC_LEN / 2) {
            let b = next_block();
            let (n0, n1) = normal_pair(b[0], b[1]);
            child.epigenetic_kick_dir[2 * pair_idx] +=
                (n0 * v3_mut.epigenetic_bias_mutation_std) as f32;
            child.epigenetic_kick_dir[2 * pair_idx + 1] +=
                (n1 * v3_mut.epigenetic_bias_mutation_std) as f32;
        }
        normalize_unit_rec(&mut child.epigenetic_kick_dir);
        if child.epigenetic_kick_dir != parent.epigenetic_kick_dir {
            summary.epigenetic_mutated = true;
        }
    }

    Ok((child, summary))
}
