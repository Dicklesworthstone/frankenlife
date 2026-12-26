//! `field-ecology-v8`: a pure-field ecology of 32 independent energy channels.
//!
//! No rule names two organisms (`INV-08`). Each organism reads the field where
//! it stands, eats from it, is pushed along its gradients, and writes every
//! unit of energy it spends back into it:
//!
//! 1. **Channels.** 32 nonnegative energy densities, each with its own
//!    diffusion and decay drawn from the seed.
//! 2. **Inherited chemistry.** Per channel, every genome carries an energy
//!    value, a push and an uptake rate, beside a small recurrent network.
//! 3. **Cooperative, shared uptake.** A grant is `food * food / (food + K)`,
//!    divided among the organisms standing on that grid cell. Thin food is hard
//!    to eat, so a crowd that recycles its own waste outlives a lone organism.
//! 4. **Aimed waste.** Spent energy returns to the field along a sharp softmax
//!    over channels that the network controls.
//!
//! Lengths are grid cells and rates are per tick: `world.width` equals
//! `world.grid_width`. One table ([`V8Config::numbers`]) feeds the schema, the
//! CPU engine and the Metal kernels, so a constant cannot differ between them.

use serde::Deserialize;

use crate::config::RunConfig;
use crate::error::ConfigIssue;
use crate::model::{
    FIELD_ECOLOGY_V8_PRESSURE, FIELD_ECOLOGY_V8_RANGE, V8_ACTION_WIDTH, V8_CHANNELS,
    V8_GENOME_LENGTH, V8_RECURRENT_WIDTH, V8_SENSOR_WIDTH, is_v8_model,
};
use crate::schema::FloatBound;

/// F32 elementary functions made of exactly reproducible operations.
/// `v8_kernels.metal` repeats them operation for operation.
pub mod math {
    /// `e^x` for `x` clamped to `[-60, 60]`.
    #[inline]
    #[must_use]
    pub fn exp(x: f32) -> f32 {
        let x = x.clamp(-60.0, 60.0);
        let k = (x * core::f32::consts::LOG2_E).round_ties_even();
        let r = (x - k * 0.693_359_4) - k * -0.000_212_194_44;
        let mut p = 0.000_198_756_92;
        p = p * r + 0.001_398_2;
        p = p * r + 0.008_333_452;
        p = p * r + 0.041_665_796;
        p = p * r + 0.166_666_67;
        p = p * r + 0.5;
        p = p * r * r + r + 1.0;
        p * f32::from_bits(((k as i32 + 127) as u32) << 23)
    }

    /// `ln x` for a positive normal `x`.
    #[inline]
    #[must_use]
    pub fn ln(x: f32) -> f32 {
        let bits = x.to_bits();
        let mut e = (bits >> 23) as i32 - 126;
        let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F00_0000);
        if m < 0.707_106_77 {
            e -= 1;
            m += m;
        }
        let m = m - 1.0;
        let z = m * m;
        let mut p = 0.070_376_836;
        p = p * m - 0.115_146_1;
        p = p * m + 0.116_769_98;
        p = p * m - 0.124_201_41;
        p = p * m + 0.142_493_22;
        p = p * m - 0.166_680_58;
        p = p * m + 0.200_007_14;
        p = p * m - 0.249_999_94;
        p = p * m + 0.333_333_3;
        let e = e as f32;
        let tail = p * m * z + e * -0.000_212_194_44 - 0.5 * z;
        m + tail + e * 0.693_359_4
    }

    /// `tanh x`.
    #[inline]
    #[must_use]
    pub fn tanh(x: f32) -> f32 {
        let e = exp(2.0 * x.clamp(-12.0, 12.0));
        (e - 1.0) / (e + 1.0)
    }

    /// The logistic function.
    #[inline]
    #[must_use]
    pub fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + exp(-x))
    }
}

/// A uniform draw in `[0, 1)` from the top 24 of 32 bits, exact in F32.
#[inline]
#[must_use]
pub fn uniform(bits: u32) -> f32 {
    (bits >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// An approximately normal draw from one word: a 32-coin binomial, centred,
/// smoothed by a uniform and scaled to unit variance. Unlike Box–Muller it is
/// exact on every backend. Its tails stop at 5.8 standard deviations.
#[inline]
#[must_use]
pub fn normal(word: u64) -> f32 {
    let coins = (word as u32).count_ones() as f32 - 16.0;
    (coins + (uniform((word >> 32) as u32) - 0.5)) * 0.351_726_23
}

/// Checkpoint schema version for `field-ecology-v8`.
pub const WORLD_V8_CHUNK_VERSION: u32 = 11;

/// One numeric rule constant: where it lives, its value and its bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V8Number {
    /// The TOML table, such as `v8.uptake`.
    pub section: &'static str,
    /// The key, also the Metal macro suffix (`P_<key>`). Unique across tables.
    pub key: &'static str,
    /// The value.
    pub value: f64,
    /// Its generic bound.
    pub bound: FloatBound,
}

macro_rules! v8_table {
    ($(#[$meta:meta])* $name:ident, $section:literal { $($(#[$doc:meta])* $key:ident: $bound:ident,)* }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct $name { $($(#[$doc])* pub $key: f64,)* }

        impl $name {
            fn push_numbers(&self, out: &mut Vec<V8Number>) {
                $(out.push(V8Number {
                    section: $section,
                    key: stringify!($key),
                    value: self.$key,
                    bound: FloatBound::$bound,
                });)*
            }
        }
    };
}

v8_table! {
    /// `[v8.field]`: the ranges each channel's transport is drawn from, log-uniformly.
    V8FieldConfig, "v8.field" {
        /// Smallest diffusion, grid cells squared per tick.
        diffusion_min: Positive,
        /// Largest diffusion; at most `0.3` keeps the nine-point step positive.
        diffusion_max: Positive,
        /// Smallest fraction of a channel lost per tick.
        decay_min: UnitClosed,
        /// Largest fraction of a channel lost per tick.
        decay_max: UnitClosed,
    }
}

v8_table! {
    /// `[v8.sensing]`: how a channel is normalised before it is felt.
    V8SensingConfig, "v8.sensing" {
        /// Density added below a relative gradient, so thin traces stay quiet.
        presence_floor: Positive,
        /// Gain on the relative gradients the network sees.
        gradient_gain: NonNegative,
        /// Density at which a channel pushes at half strength.
        half_presence: Positive,
        /// Internal energy that reads as `tanh(1)`.
        energy_scale: Positive,
    }
}

v8_table! {
    /// `[v8.uptake]`: eating, and where the waste goes.
    V8UptakeConfig, "v8.uptake" {
        /// Largest fraction of a channel one grid cell yields per tick.
        absorb_fraction: UnitClosed,
        /// Largest grant from one channel per organism per tick.
        maximum_grant: Positive,
        /// Total uptake rate a genome may spread over the channels.
        diet_breadth: Positive,
        /// `K`: food density at which a grant is halved. Zero switches cooperation off.
        cooperative_half_saturation: NonNegative,
        /// Share of spent and wasted energy that returns to the field.
        recycle_fraction: UnitClosed,
        /// Sharpness of the softmax over the 32 channels that waste is aimed along.
        aim_gain: NonNegative,
    }
}

v8_table! {
    /// `[v8.motion]`: velocity from inherited pushes along relative gradients.
    V8MotionConfig, "v8.motion" {
        /// Overall push.
        push_strength: NonNegative,
        /// Saturation of one tick's push, grid cells per tick squared.
        maximum_push: Positive,
        /// How far a channel's uptake gate also scales its push.
        gate_coupling: UnitClosed,
        /// Fraction of velocity lost per tick.
        damping: UnitPositive,
        /// Standard deviation of the random velocity kick per tick.
        noise: NonNegative,
        /// Speed limit; at most `1` grid cell per tick.
        maximum_speed: UnitPositive,
    }
}

v8_table! {
    /// `[v8.range]`: only for `field-ecology-v8-range`. Each organism also
    /// senses at an inherited distance between one grid cell and
    /// `maximum_range`, and pays upkeep for that distance.
    V8RangeConfig, "v8.range" {
        /// Farthest inherited sensing distance, grid cells.
        maximum_range: Positive,
        /// Weight of the far slope for an inherited weight of one. The far
        /// slope is the relative difference across the range, so at most one.
        far_strength: NonNegative,
        /// Extra energy spent per tick for each grid cell of inherited distance.
        range_cost: NonNegative,
    }
}

v8_table! {
    /// `[v8.pressure]`: only for `field-ecology-v8-pressure`. Organisms leave
    /// places denser than `rest_density` down the slope of the density.
    V8PressureConfig, "v8.pressure" {
        /// Organisms per grid cell up to which nothing pushes.
        rest_density: Positive,
        /// Push at twice the rest density along a relative slope of one per
        /// grid cell, before the shared saturation `maximum_push`.
        pressure_strength: NonNegative,
    }
}

v8_table! {
    /// `[v8.life]`: the energy budget, division and death.
    V8LifeConfig, "v8.life" {
        /// Energy spent per tick to stay alive.
        upkeep: NonNegative,
        /// Growth of upkeep per tick of age.
        ageing_rate: NonNegative,
        /// Energy per tick per squared speed.
        movement_cost: NonNegative,
        /// Largest share of its energy an organism may write out per tick.
        write_fraction: UnitClosed,
        /// Chance of accidental death per tick.
        hazard: UnitClosed,
        /// Energy an organism needs before it may divide.
        divide_minimum_energy: Positive,
        /// Share of the parent's energy a division loses as heat.
        division_loss: UnitClosed,
        /// Distance of a newborn from its parent, grid cells (standard deviation).
        bud_distance: NonNegative,
    }
}

v8_table! {
    /// `[v8.heredity]`: mutation at division.
    V8HeredityConfig, "v8.heredity" {
        /// Chance that a birth mutates at all.
        mutating_birth_probability: UnitClosed,
        /// Per-gene chance for the inherited chemistry.
        chemistry_probability: UnitClosed,
        /// Per-weight chance for the network.
        weight_probability: UnitClosed,
        /// Standard deviation of one change.
        mutation_std: NonNegative,
    }
}

v8_table! {
    /// `[v8.founders]`: the distribution random genomes are drawn from.
    V8FoundersConfig, "v8.founders" {
        /// Standard deviation of input weights.
        input_weight_std: NonNegative,
        /// Standard deviation of recurrent weights.
        recurrent_weight_std: NonNegative,
        /// Standard deviation of output weights.
        output_weight_std: NonNegative,
        /// Standard deviation of the 32 aim biases.
        aim_bias_std: NonNegative,
        /// Mean bias of the division output.
        divide_bias: Finite,
        /// Share of channels that begin with a strong push.
        strong_push_fraction: UnitClosed,
    }
}

v8_table! {
    /// `[v8.visual]`: presentation only (`INV-09`).
    V8VisualConfig, "v8.visual" {
        /// Drawn radius of an organism, grid cells.
        cell_radius: Positive,
        /// Weight of the aim against the push genes in the colour.
        aim_tint: NonNegative,
        /// Organisms per grid cell at which a body, seen from afar, is halfway
        /// from its dimmest to its brightest.
        half_brightness_density: Positive,
    }
}

/// `[v8.light]`: the only energy that enters the world.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V8LightConfig {
    /// `uniform` lights every grid cell alike, so no light edge can draw a
    /// body's outline. `patches` uses drifting Gaussian sources.
    pub mode: String,
    /// Sources in `patches` mode; ignored by `uniform`.
    pub source_count: u32,
    /// How many of the 32 channels receive light, starting at channel 0.
    pub lit_channels: u32,
    /// Mean source radius as a share of the world's width.
    pub source_radius: f64,
    /// Source drift per tick as a share of the world's width.
    pub source_speed: f64,
    /// Energy density added per tick where the light is full.
    pub amplitude: f64,
    /// Density at which a lit channel accepts no more light.
    pub light_saturation: f64,
}

/// The complete `[v8]` table.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V8Config {
    /// Ticks after a birth before either organism may divide.
    pub cooldown_ticks: u32,
    /// Random newcomers offered a free slot each tick.
    pub spawns_per_tick: u32,
    /// Channel transport.
    pub field: V8FieldConfig,
    /// Incoming energy.
    pub light: V8LightConfig,
    /// Sensing.
    pub sensing: V8SensingConfig,
    /// The far sense; present exactly for `field-ecology-v8-range`.
    pub range: Option<V8RangeConfig>,
    /// Eating and waste.
    pub uptake: V8UptakeConfig,
    /// Motion.
    pub motion: V8MotionConfig,
    /// Pressure in crowds; present exactly for `field-ecology-v8-pressure`.
    pub pressure: Option<V8PressureConfig>,
    /// Energy budget.
    pub life: V8LifeConfig,
    /// Mutation.
    pub heredity: V8HeredityConfig,
    /// Random genomes.
    pub founders: V8FoundersConfig,
    /// Presentation.
    pub visual: V8VisualConfig,
}

impl V8Config {
    /// Every float constant, in one fixed order.
    #[must_use]
    pub fn numbers(&self) -> Vec<V8Number> {
        let mut out = Vec::with_capacity(48);
        self.field.push_numbers(&mut out);
        let light = &self.light;
        for (key, value, bound) in [
            ("source_radius", light.source_radius, FloatBound::Positive),
            ("source_speed", light.source_speed, FloatBound::NonNegative),
            ("amplitude", light.amplitude, FloatBound::NonNegative),
            (
                "light_saturation",
                light.light_saturation,
                FloatBound::Positive,
            ),
        ] {
            out.push(V8Number {
                section: "v8.light",
                key,
                value,
                bound,
            });
        }
        self.sensing.push_numbers(&mut out);
        if let Some(range) = &self.range {
            range.push_numbers(&mut out);
        }
        self.uptake.push_numbers(&mut out);
        self.motion.push_numbers(&mut out);
        if let Some(pressure) = &self.pressure {
            pressure.push_numbers(&mut out);
        }
        self.life.push_numbers(&mut out);
        self.heredity.push_numbers(&mut out);
        self.founders.push_numbers(&mut out);
        self.visual.push_numbers(&mut out);
        out
    }

    /// Compact ABI tag for the model descriptor.
    #[must_use]
    pub fn abi_tag() -> String {
        format!(
            "channels={V8_CHANNELS}:in={V8_SENSOR_WIDTH}:recurrent={V8_RECURRENT_WIDTH}:out={V8_ACTION_WIDTH}"
        )
    }
}

/// Check a `[v8]` text value. `None` when it is accepted.
#[must_use]
pub fn validate_v8_text(path: &str, text: &str) -> Option<String> {
    (path == "v8.light.mode" && !matches!(text, "uniform" | "patches"))
        .then(|| format!("expected `uniform` or `patches`, got `{text}`"))
}

/// Validate cross-key constraints for `field-ecology-v8*` models.
pub fn validate_v8(config: &RunConfig, issues: &mut Vec<ConfigIssue>) {
    let mut add = |path: &str, problem: String| {
        issues.push(ConfigIssue {
            path: path.to_owned(),
            problem,
        });
    };
    if !is_v8_model(&config.model) {
        if config.v8.is_some() {
            add(
                "v8",
                format!(
                    "[v8] requires a field-ecology-v8* model, got `{}`",
                    config.model
                ),
            );
        }
        return;
    }
    let Some(v8) = config.v8.as_ref() else {
        add(
            "v8",
            "field-ecology-v8* models require a [v8] table".to_owned(),
        );
        return;
    };
    if v8.pressure.is_some() != (config.model == FIELD_ECOLOGY_V8_PRESSURE) {
        add(
            "v8.pressure",
            format!("[v8.pressure] belongs to `{FIELD_ECOLOGY_V8_PRESSURE}`, which requires it"),
        );
    }
    if v8.range.is_some() != (config.model == FIELD_ECOLOGY_V8_RANGE) {
        add(
            "v8.range",
            format!("[v8.range] belongs to `{FIELD_ECOLOGY_V8_RANGE}`, which requires it"),
        );
    }
    if let Some(range) = &v8.range {
        let side = config.world.grid_width.min(config.world.grid_height);
        if !(1.0..=f64::from(side) / 2.0).contains(&range.maximum_range) {
            add(
                "v8.range.maximum_range",
                "must lie between 1 grid cell and half the shorter side of the world".to_owned(),
            );
        }
    }
    if config.contact.is_some() {
        add(
            "contact",
            "field-ecology-v8 has no contact rule (INV-08)".to_owned(),
        );
    }
    if config.v2.is_some()
        || config.v3.is_some()
        || config.v4.is_some()
        || config.v5.is_some()
        || config.v6.is_some()
        || config.v7.is_some()
    {
        add(
            "v8",
            "field-ecology-v8 cannot be combined with [v2]..[v7]".to_owned(),
        );
    }
    let world = &config.world;
    if world.width != f64::from(world.grid_width) || world.height != f64::from(world.grid_height) {
        add(
            "world.width",
            "field-ecology-v8 measures length in grid cells: width and height must equal \
             grid_width and grid_height"
                .to_owned(),
        );
    }
    if world.grid_width < 16 || world.grid_height < 16 {
        add("world.grid_width", "must be >= 16".to_owned());
    }
    let field = &v8.field;
    if field.diffusion_min > field.diffusion_max || field.diffusion_max > 0.3 {
        add(
            "v8.field.diffusion_max",
            "need diffusion_min <= diffusion_max <= 0.3 (the nine-point step stays positive)"
                .to_owned(),
        );
    }
    if !(field.decay_min > 0.0 && field.decay_min <= field.decay_max) {
        add(
            "v8.field.decay_max",
            "need 0 < decay_min <= decay_max (rates are drawn log-uniformly)".to_owned(),
        );
    }
    if !(1..=V8_CHANNELS).contains(&v8.light.lit_channels) {
        add(
            "v8.light.lit_channels",
            format!("must be in 1..={V8_CHANNELS}"),
        );
    }
    if v8.light.mode == "patches" && !(1..=1024).contains(&v8.light.source_count) {
        add(
            "v8.light.source_count",
            "patches need 1..=1024 sources".to_owned(),
        );
    }
    if v8.spawns_per_tick > config.population.maximum_count.min(4096) {
        add(
            "v8.spawns_per_tick",
            "must be <= 4096 and <= population.maximum_count".to_owned(),
        );
    }
    // Both engines allocate an F16 genome for every slot when a world opens.
    let genomes = u64::from(config.population.maximum_count) * u64::from(V8_GENOME_LENGTH) * 2;
    if genomes > config.execution.maximum_allocated_genome_bytes {
        add(
            "execution.maximum_allocated_genome_bytes",
            format!("population.maximum_count genomes need {genomes} bytes"),
        );
    }
    let controller = &config.controller;
    if controller.family != "independent-channel-recurrent-mlp-v8" {
        add(
            "controller.family",
            "field-ecology-v8 requires `independent-channel-recurrent-mlp-v8`".to_owned(),
        );
    }
    if controller.hidden_widths != [V8_RECURRENT_WIDTH]
        || controller.recurrent_state_width != Some(V8_RECURRENT_WIDTH)
    {
        add(
            "controller.hidden_widths",
            format!(
                "field-ecology-v8 has one recurrent layer: hidden_widths = [{V8_RECURRENT_WIDTH}] \
                 and recurrent_state_width = {V8_RECURRENT_WIDTH}"
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{Address, Lane, LaneKind, SemanticRng, Stream};

    #[test]
    fn elementary_functions_stay_close_to_the_true_ones() {
        for i in -4000..=4000 {
            let x = i as f32 * 0.01;
            let truth = f64::from(x);
            assert!(
                (f64::from(math::exp(x)) / truth.exp() - 1.0).abs() < 4.0e-7,
                "exp {x}"
            );
            assert!(
                (f64::from(math::tanh(x)) - truth.tanh()).abs() < 3.0e-7,
                "tanh {x}"
            );
            let y = truth.exp() as f32;
            assert!(
                (f64::from(math::ln(y)) - f64::from(y).ln()).abs() < 4.0e-6,
                "ln {y}"
            );
        }
    }

    #[test]
    fn normal_draws_have_zero_mean_and_unit_variance() {
        let rng = SemanticRng::new(9);
        let lane = Lane::new(0, LaneKind::Attempt, 0).unwrap();
        let (mut sum, mut squares, count) = (0.0_f64, 0.0_f64, 40_000);
        for entity in 0..count / 4 {
            for word in rng.block(Address {
                stream: Stream::Birth,
                entity,
                ordinal: 0,
                lane,
                draw: 0,
            }) {
                let z = f64::from(normal(word));
                sum += z;
                squares += z * z;
            }
        }
        let mean = sum / count as f64;
        let variance = squares / count as f64 - mean * mean;
        assert!(mean.abs() < 0.02, "mean {mean}");
        assert!((variance - 1.0).abs() < 0.03, "variance {variance}");
    }
}
