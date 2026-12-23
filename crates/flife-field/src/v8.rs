//! `field-ecology-v8` field: 32 independent energy channels, their transport,
//! the light, and the storage both V8 engines share.
//!
//! **Bit parity.** The CPU engine and the Metal kernels must agree bit for
//! bit, so every step uses only operations both compute identically: F32 add,
//! subtract, multiply, divide and square root, integer operations, and the
//! elementary functions in [`flife_core::v8::math`], which are built from those. Densities
//! below [`TINY_DENSITY`] become heat, because Apple GPUs flush subnormals.
//!
//! **Order.** A tick diffuses, decays and lights the field first. Organisms
//! then read that field, and their whole-quantum debits and deposits settle
//! into the same field. A debit therefore never lands on energy that diffusion
//! has already carried away.

use flife_core::model::V8_CHANNELS;
use flife_core::numerics::{pow_positive, sin_cos_turns};
use flife_core::rng::{Address, Block, Lane, LaneKind, SemanticRng, Stream};
use flife_core::v8::{V8Config, uniform};
use flife_core::{CoreError, ValidatedConfig};

/// Energy channels.
pub const CHANNELS: usize = V8_CHANNELS as usize;

/// Quanta per unit of energy in the per-tick debit and deposit accumulator.
pub const QUANTA: f32 = 65_536.0;

/// Densities below this become heat.
pub const TINY_DENSITY: f32 = 1.0e-12;

/// `u32` words of one [`V8Cell`] in a device buffer.
pub const CELL_WORDS: usize = 12;

/// One organism's body. `id == 0` marks an empty slot.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct V8Cell {
    /// Position in grid cells, in `[0, width) x [0, height)`.
    pub pos: [f32; 2],
    /// Velocity in grid cells per tick.
    pub vel: [f32; 2],
    /// Internal energy.
    pub energy: f32,
    /// Ticks since its last division or birth.
    pub age: u32,
    /// Stable identity, never reused.
    pub id: u64,
    /// Identity of the founder it descends from.
    pub lineage: u64,
    /// The entity its random draws are addressed by. A founder's is its
    /// identity; a newborn's is drawn from its parent's key and the tick.
    /// Identities are numbered in slot order, so drawing by them would let
    /// storage steer the world. Two equal keys would share draws, never an
    /// identity.
    pub key: u64,
}

impl V8Cell {
    /// Whether the slot holds an organism.
    #[must_use]
    pub const fn alive(&self) -> bool {
        self.id != 0
    }

    /// The device layout.
    #[must_use]
    pub const fn to_words(&self) -> [u32; CELL_WORDS] {
        [
            self.pos[0].to_bits(),
            self.pos[1].to_bits(),
            self.vel[0].to_bits(),
            self.vel[1].to_bits(),
            self.energy.to_bits(),
            self.age,
            self.id as u32,
            (self.id >> 32) as u32,
            self.lineage as u32,
            (self.lineage >> 32) as u32,
            self.key as u32,
            (self.key >> 32) as u32,
        ]
    }

    /// The inverse of [`Self::to_words`].
    #[must_use]
    pub const fn from_words(w: &[u32; CELL_WORDS]) -> Self {
        Self {
            pos: [f32::from_bits(w[0]), f32::from_bits(w[1])],
            vel: [f32::from_bits(w[2]), f32::from_bits(w[3])],
            energy: f32::from_bits(w[4]),
            age: w[5],
            id: w[6] as u64 | ((w[7] as u64) << 32),
            lineage: w[8] as u64 | ((w[9] as u64) << 32),
            key: w[10] as u64 | ((w[11] as u64) << 32),
        }
    }
}

/// One drifting light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V8Source {
    /// Centre as shares of the world's width and height.
    pub at: [f64; 2],
    /// Direction of travel in turns.
    pub heading: f64,
    /// Radius as a share of the world's width.
    pub radius: f64,
    /// Channel it feeds.
    pub channel: u32,
}

/// Transport, light and grid shape, fixed by the configuration and seed.
#[derive(Debug, Clone)]
pub struct V8Medium {
    /// Grid cells across.
    pub width: usize,
    /// Grid cells down.
    pub height: usize,
    /// Each channel's diffusion.
    pub diffusion: [f32; CHANNELS],
    /// Each channel's surviving share per tick, `1 - decay`.
    pub keep: [f32; CHANNELS],
    /// Whether light is uniform.
    pub uniform: bool,
    /// Channels that uniform light feeds.
    pub lit: usize,
    /// Energy density added per tick where the light is full.
    pub amplitude: f32,
    /// `1 / light_saturation`.
    pub inverse_saturation: f32,
    source_speed: f64,
    rng: SemanticRng,
}

/// Energy that crossed the world's edge during one field step.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FieldFlows {
    /// Light that entered.
    pub light: f64,
    /// Energy lost to decay and to [`TINY_DENSITY`].
    pub decayed: f64,
}

fn draw(
    rng: &SemanticRng,
    stream: Stream,
    entity: u64,
    ordinal: u64,
    kind: LaneKind,
) -> Result<Block, CoreError> {
    Ok(rng.block(Address {
        stream,
        entity,
        ordinal,
        lane: Lane::new(0, kind, 0)?,
        draw: 0,
    }))
}

fn share(word: u64) -> f64 {
    f64::from(uniform((word >> 32) as u32))
}

impl V8Medium {
    /// Draw the medium of a validated V8 configuration.
    ///
    /// # Errors
    /// [`CoreError`] when the configuration has no `[v8]` table or names
    /// another random family.
    pub fn new(config: &ValidatedConfig) -> Result<Self, CoreError> {
        let run = config.config();
        let v8 = v8_table(config)?;
        let rng = SemanticRng::from_config(config)?;
        let mut diffusion = [0.0; CHANNELS];
        let mut keep = [0.0; CHANNELS];
        for (channel, (d, k)) in diffusion.iter_mut().zip(&mut keep).enumerate() {
            let words = draw(
                &rng,
                Stream::SourceChemistry,
                channel as u64,
                0,
                LaneKind::Channel,
            )?;
            let between = |low: f64, high: f64, word: u64| {
                pow_positive(high / low, share(word))
                    .map(|ratio| low * ratio)
                    .ok_or_else(|| CoreError::NumericalInvalid {
                        quantity: "v8 channel rate",
                        detail: format!("no log-uniform draw in [{low}, {high}]"),
                    })
            };
            *d = between(v8.field.diffusion_min, v8.field.diffusion_max, words[0])? as f32;
            *k = 1.0 - between(v8.field.decay_min, v8.field.decay_max, words[1])? as f32;
        }
        Ok(Self {
            width: run.world.grid_width as usize,
            height: run.world.grid_height as usize,
            diffusion,
            keep,
            uniform: v8.light.mode == "uniform",
            lit: v8.light.lit_channels as usize,
            amplitude: v8.light.amplitude as f32,
            inverse_saturation: (1.0 / v8.light.light_saturation) as f32,
            source_speed: v8.light.source_speed,
            rng,
        })
    }

    /// Grid cells.
    #[must_use]
    pub const fn cells(&self) -> usize {
        self.width * self.height
    }

    /// The lights at tick zero: none when light is uniform.
    ///
    /// # Errors
    /// [`CoreError`] from the random address.
    pub fn sources(&self, v8: &V8Config) -> Result<Vec<V8Source>, CoreError> {
        let count = if self.uniform {
            0
        } else {
            v8.light.source_count
        };
        (0..count)
            .map(|s| {
                let placement =
                    |kind| draw(&self.rng, Stream::SourcePlacement, u64::from(s), 0, kind);
                let [x, y, radius, _] = placement(LaneKind::Position)?;
                let [heading, ..] = placement(LaneKind::Direction)?;
                Ok(V8Source {
                    at: [share(x), share(y)],
                    heading: share(heading),
                    radius: v8.light.source_radius * (0.5 + share(radius)),
                    channel: s % v8.light.lit_channels,
                })
            })
            .collect()
    }

    /// Move the lights through `tick` and give each as the device sees it:
    /// `[x, y, 1 / radius^2, channel]` in grid cells.
    ///
    /// # Errors
    /// [`CoreError`] from the random address or the heading's sine.
    pub fn advance_sources(
        &self,
        tick: u64,
        sources: &mut [V8Source],
    ) -> Result<Vec<[f32; 4]>, CoreError> {
        let mut out = Vec::with_capacity(sources.len());
        for (s, source) in sources.iter_mut().enumerate() {
            let [turn, ..] = draw(
                &self.rng,
                Stream::SourcePath,
                s as u64,
                tick,
                LaneKind::Direction,
            )?;
            source.heading = (source.heading + (share(turn) - 0.5) * 0.0095).rem_euclid(1.0);
            let (sine, cosine) =
                sin_cos_turns(source.heading).ok_or_else(|| CoreError::NumericalInvalid {
                    quantity: "v8 source heading",
                    detail: format!("{}", source.heading),
                })?;
            source.at[0] = (source.at[0] + cosine * self.source_speed).rem_euclid(1.0);
            source.at[1] = (source.at[1] + sine * self.source_speed).rem_euclid(1.0);
            let radius = source.radius * self.width as f64;
            out.push([
                (source.at[0] * self.width as f64) as f32,
                (source.at[1] * self.height as f64) as f32,
                (1.0 / (radius * radius)) as f32,
                source.channel as f32,
            ]);
        }
        Ok(out)
    }

    /// Diffuse, decay and light `from` into `to`. Both hold
    /// `height x width x 32` densities, channels innermost.
    pub fn step(&self, from: &[f32], to: &mut [f32], lights: &[[f32; 4]]) -> FieldFlows {
        let (w, h) = (self.width, self.height);
        let mut flows = FieldFlows::default();
        for y in 0..h {
            let (up, down) = ((y + h - 1) % h, (y + 1) % h);
            for x in 0..w {
                let (left, right) = ((x + w - 1) % w, (x + 1) % w);
                let at = |x: usize, y: usize| (y * w + x) * CHANNELS;
                let here = at(x, y);
                let near = [at(left, y), at(right, y), at(x, up), at(x, down)];
                let far = [at(left, up), at(right, up), at(left, down), at(right, down)];
                let out = &mut to[here..here + CHANNELS];
                for (c, out) in out.iter_mut().enumerate() {
                    let v = from[here + c];
                    let sides = from[near[0] + c]
                        + from[near[1] + c]
                        + from[near[2] + c]
                        + from[near[3] + c];
                    let corners =
                        from[far[0] + c] + from[far[1] + c] + from[far[2] + c] + from[far[3] + c];
                    let laplacian = (4.0 * sides + corners - 20.0 * v) * 0.166_666_67;
                    let moved = v + self.diffusion[c] * laplacian;
                    let kept = moved * self.keep[c];
                    let kept = if kept < TINY_DENSITY { 0.0 } else { kept };
                    flows.decayed += f64::from(moved) - f64::from(kept);
                    let mut lit = kept;
                    if self.uniform {
                        if c < self.lit {
                            lit += self.amplitude * (1.0 - lit * self.inverse_saturation).max(0.0);
                        }
                    } else {
                        for light in lights.iter().filter(|light| light[3] as usize == c) {
                            let dx = nearest(x as f32 + 0.5 - light[0], w as f32);
                            let dy = nearest(y as f32 + 0.5 - light[1], h as f32);
                            // `(1 - q/8)^8` follows `e^-q` and ends at `q = 8`.
                            let q = (dx * dx + dy * dy) * light[2];
                            if q < 8.0 {
                                let mut glow = 1.0 - q * 0.125;
                                glow *= glow;
                                glow *= glow;
                                glow *= glow;
                                let room = (1.0 - lit * self.inverse_saturation).max(0.0);
                                lit += self.amplitude * glow * room;
                            }
                        }
                    }
                    flows.light += f64::from(lit) - f64::from(kept);
                    *out = lit;
                }
            }
        }
        flows
    }

    /// Add a tick's whole-quantum debits and deposits to the field.
    pub fn settle(field: &mut [f32], quanta: &mut [i32]) {
        for (density, quanta) in field.iter_mut().zip(quanta) {
            if *quanta != 0 {
                *density = (*density + *quanta as f32 * (1.0 / QUANTA)).max(0.0);
                *quanta = 0;
            }
        }
    }
}

/// The shortest signed distance around a periodic axis of length `size`.
#[inline]
#[must_use]
pub fn nearest(d: f32, size: f32) -> f32 {
    let half = size * 0.5;
    if d > half {
        d - size
    } else if d < -half {
        d + size
    } else {
        d
    }
}

/// The `[v8]` table of a validated configuration.
///
/// # Errors
/// [`CoreError::StateConflict`] when the model is not `field-ecology-v8*`.
pub fn v8_table(config: &ValidatedConfig) -> Result<&V8Config, CoreError> {
    config
        .config()
        .v8
        .as_ref()
        .ok_or_else(|| CoreError::StateConflict {
            operation: "read [v8]",
            detail: format!("`{}` has no [v8] table", config.config().model),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cell_survives_its_device_layout() {
        let cell = V8Cell {
            pos: [1.5, 2.25],
            vel: [-0.5, 0.125],
            energy: 3.0,
            age: 7,
            id: 0x1234_5678_9ABC_DEF0,
            lineage: 42,
            key: 0xFEDC_BA98_7654_3210,
        };
        assert_eq!(V8Cell::from_words(&cell.to_words()), cell);
    }
}
