//! `field-ecology-v8` genomes: 3,192 binary16 values per organism.
//!
//! Every value is a multiple of `1/128` in `[-16, 16]`, which binary16 holds
//! exactly, so storing one never rounds and the CPU and Metal engines keep the
//! same bits. Founders depend only on their own identity; a mutation depends on
//! the parent, the tick and the gene.

use flife_core::CoreError;
use flife_core::binary16::F16;
use flife_core::model::{
    V8_ACTION_WIDTH, V8_CHANNELS, V8_CHEMISTRY_GENES, V8_GENOME_LENGTH, V8_RECURRENT_WIDTH,
    V8_SENSOR_WIDTH,
};
use flife_core::rng::{Address, Block, Lane, LaneKind, SemanticRng, Stream};
use flife_core::v8::{V8Config, normal, uniform};

/// Values in one genome.
pub const GENOME: usize = V8_GENOME_LENGTH as usize;
/// First push gene. Energy values start at zero.
pub const PUSH: usize = V8_CHANNELS as usize;
/// First uptake-rate gene.
pub const RATE: usize = 2 * PUSH;
/// Damping gene, a power of two.
pub const DAMPING: usize = 3 * PUSH;
/// Overall push gene, a power of two.
pub const PUSH_GAIN: usize = DAMPING + 1;
/// Sensing range gene: -1 or less senses at one grid cell, 1 or more at the
/// declared maximum, geometric between. Only `field-ecology-v8-range` reads it.
pub const SENSE_RANGE: usize = PUSH_GAIN + 1;
/// Signed weight of the far slope. Only `field-ecology-v8-range` reads it.
pub const SENSE_FAR: usize = SENSE_RANGE + 1;
/// First input weight.
pub const INPUT_WEIGHTS: usize = V8_CHEMISTRY_GENES as usize;
/// First recurrent weight.
pub const RECURRENT_WEIGHTS: usize =
    INPUT_WEIGHTS + (V8_RECURRENT_WIDTH * V8_SENSOR_WIDTH) as usize;
/// First hidden bias.
pub const HIDDEN_BIASES: usize =
    RECURRENT_WEIGHTS + (V8_RECURRENT_WIDTH * V8_RECURRENT_WIDTH) as usize;
/// First output weight.
pub const OUTPUT_WEIGHTS: usize = HIDDEN_BIASES + V8_RECURRENT_WIDTH as usize;
/// First output bias.
pub const OUTPUT_BIASES: usize = OUTPUT_WEIGHTS + (V8_ACTION_WIDTH * V8_RECURRENT_WIDTH) as usize;

/// Round to the genome's grid.
#[inline]
#[must_use]
pub fn quantize(z: f32) -> f32 {
    (z.clamp(-16.0, 16.0) * 128.0).round_ties_even() * (1.0 / 128.0)
}

/// Hold a chemistry gene in its range; network weights pass unchanged.
#[inline]
#[must_use]
pub fn bounded(gene: usize, z: f32) -> f32 {
    match gene {
        g if g < PUSH => z.clamp(-1.0, 1.0),
        g if g < RATE => z.clamp(-2.0, 2.0),
        g if g < DAMPING => z.clamp(0.0, 1.0),
        g if g < INPUT_WEIGHTS => z.clamp(-2.0, 2.0),
        _ => z,
    }
}

fn genes(
    rng: &SemanticRng,
    stream: Stream,
    entity: u64,
    ordinal: u64,
    group: usize,
    draw: u64,
) -> Result<Block, CoreError> {
    Ok(rng.block(Address {
        stream,
        entity,
        ordinal,
        lane: Lane::new(0, LaneKind::GeneGroup, group as u64)?,
        draw,
    }))
}

/// The value of `gene` that `word` gives a random genome.
#[must_use]
pub fn founder_gene(gene: usize, word: u64, v8: &V8Config) -> f32 {
    let f = &v8.founders;
    let (low, high) = (word as u32, (word >> 32) as u32);
    let even = 2.0 * uniform(low) - 1.0;
    let z = match gene {
        g if g < PUSH => even,
        g if g < RATE => {
            if uniform(high) < f.strong_push_fraction as f32 {
                1.7 * even
            } else {
                0.1 * even
            }
        }
        g if g < DAMPING => uniform(low),
        g if g < INPUT_WEIGHTS => even,
        g if g < RECURRENT_WEIGHTS => normal(word) * f.input_weight_std as f32,
        g if g < HIDDEN_BIASES => normal(word) * f.recurrent_weight_std as f32,
        g if g < OUTPUT_WEIGHTS => normal(word) * 0.5,
        g if g < OUTPUT_BIASES => normal(word) * f.output_weight_std as f32,
        g => match g - OUTPUT_BIASES {
            0 => f.divide_bias as f32 + normal(word) * 0.5,
            1..4 => normal(word) * 0.5,
            4..36 => normal(word) * f.aim_bias_std as f32,
            _ => normal(word) * 0.7,
        },
    };
    quantize(z)
}

/// Write the random genome of organism `id` into `out`.
///
/// # Errors
/// [`CoreError`] from the random address.
pub fn founder(
    rng: &SemanticRng,
    id: u64,
    v8: &V8Config,
    out: &mut [u16],
) -> Result<(), CoreError> {
    for (group, four) in out.chunks_mut(4).enumerate() {
        let words = genes(rng, Stream::Founders, id, 0, group, 0)?;
        for (i, (gene, word)) in four.iter_mut().zip(words).enumerate() {
            let z = founder_gene(group * 4 + i, word, v8);
            *gene = F16::from_f64(f64::from(z)).to_bits();
        }
    }
    Ok(())
}

/// Mutate `genome`, just copied from organism `parent` dividing at `tick`.
///
/// # Errors
/// [`CoreError`] from the random address.
pub fn mutate(
    rng: &SemanticRng,
    parent: u64,
    tick: u64,
    v8: &V8Config,
    genome: &mut [u16],
) -> Result<(), CoreError> {
    let h = &v8.heredity;
    for (group, four) in genome.chunks_mut(4).enumerate() {
        let chances = genes(rng, Stream::Mutation, parent, tick, group, 0)?;
        let mut changes = None;
        for (i, value) in four.iter_mut().enumerate() {
            let gene = group * 4 + i;
            let probability = if gene < INPUT_WEIGHTS {
                h.chemistry_probability
            } else {
                h.weight_probability
            } as f32;
            if uniform(chances[i] as u32) >= probability {
                continue;
            }
            let words = match changes {
                Some(words) => words,
                None => *changes.insert(genes(rng, Stream::Mutation, parent, tick, group, 1)?),
            };
            let z = F16::from_bits(*value).to_f32() + normal(words[i]) * h.mutation_std as f32;
            *value = F16::from_f64(f64::from(quantize(bounded(gene, z)))).to_bits();
        }
    }
    Ok(())
}
