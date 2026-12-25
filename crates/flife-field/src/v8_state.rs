//! The state of a `field-ecology-v8` run: what both engines read and write,
//! its digest and its checkpoint file.

use flife_core::canonical::Sha256Stream;
use flife_core::model::{V8_GENOME_LENGTH, V8_RECURRENT_WIDTH};
use flife_core::v8::WORLD_V8_CHUNK_VERSION;
use flife_core::{CoreError, Sha256Digest, ValidatedConfig};

use crate::v8::{CELL_WORDS, CHANNELS, V8Cell, V8Medium, V8Source, v8_table};

const GENOME: usize = V8_GENOME_LENGTH as usize;
const HIDDEN: usize = V8_RECURRENT_WIDTH as usize;
const FILE_MAGIC: &[u8; 8] = b"FLV8FILE";

/// Everything that changes during a run. Both engines read and write it.
#[derive(Debug, Clone, PartialEq)]
pub struct V8State {
    /// Committed ticks.
    pub tick: u64,
    /// The next identity to issue; identities start at 1.
    pub next_id: u64,
    /// `height x width x 32` densities, channels innermost.
    pub field: Vec<f32>,
    /// One body per slot; `id == 0` is empty.
    pub cells: Vec<V8Cell>,
    /// 3,192 binary16 values per slot.
    pub genomes: Vec<u16>,
    /// 16 binary16 values per slot.
    pub hidden: Vec<u16>,
    /// The drifting lights.
    pub sources: Vec<V8Source>,
}

impl V8State {
    /// Refuse a state whose buffers do not fit `config`.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] naming the first buffer that differs.
    pub fn check(&self, config: &ValidatedConfig) -> Result<(), CoreError> {
        let world = &config.config().world;
        let field = world.grid_width as usize * world.grid_height as usize * CHANNELS;
        let slots = config.config().population.maximum_count as usize;
        let light = &v8_table(config)?.light;
        let lights = if light.mode == "uniform" {
            0
        } else {
            light.source_count as usize
        };
        for (buffer, got, want) in [
            ("v8 lights", self.sources.len(), lights),
            ("v8 field", self.field.len(), field),
            ("v8 cells", self.cells.len(), slots),
            ("v8 genomes", self.genomes.len(), slots * GENOME),
            ("v8 hidden", self.hidden.len(), slots * HIDDEN),
        ] {
            if got != want {
                return Err(CoreError::LayoutMismatch {
                    buffer,
                    detail: format!("expected {want} values, got {got}"),
                });
            }
        }
        Ok(())
    }

    /// Live organisms.
    #[must_use]
    pub fn population(&self) -> usize {
        self.cells.iter().filter(|c| c.alive()).count()
    }

    /// Energy in the field and in organisms.
    #[must_use]
    pub fn energies(&self) -> (f64, f64) {
        (
            self.field.iter().map(|&v| f64::from(v)).sum(),
            self.cells.iter().map(|c| f64::from(c.energy)).sum(),
        )
    }

    /// Take every living organism that `doomed` picks out of the world, and
    /// return how many left and the energy they held. No tick does this: it is
    /// an intervention, so whoever calls it must report that energy.
    pub fn remove(&mut self, doomed: impl Fn(&V8Cell) -> bool) -> (u64, f64) {
        let (mut count, mut energy) = (0, 0.0);
        for (slot, cell) in self.cells.iter_mut().enumerate() {
            if cell.alive() && doomed(cell) {
                count += 1;
                energy += f64::from(cell.energy);
                *cell = V8Cell::default();
                self.genomes[slot * GENOME..(slot + 1) * GENOME].fill(0);
                self.hidden[slot * HIDDEN..(slot + 1) * HIDDEN].fill(0);
            }
        }
        (count, energy)
    }

    /// A digest of every value that affects the future, the same for both
    /// engines. Genomes and memories of empty slots do not affect it.
    #[must_use]
    pub fn digest(&self) -> Sha256Digest {
        let mut stream = Sha256Stream::new();
        self.write_to(&mut |bytes| stream.update(bytes));
        stream.finish()
    }

    fn write_to(&self, put: &mut dyn FnMut(&[u8])) {
        put(&self.tick.to_le_bytes());
        put(&self.next_id.to_le_bytes());
        put(&(self.sources.len() as u64).to_le_bytes());
        for s in &self.sources {
            for x in [s.at[0], s.at[1], s.heading, s.radius] {
                put(&x.to_le_bytes());
            }
            put(&s.channel.to_le_bytes());
        }
        let mut bytes = Vec::with_capacity(self.field.len() * 4);
        for v in &self.field {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        put(&bytes);
        for (slot, cell) in self.cells.iter().enumerate().filter(|(_, c)| c.alive()) {
            bytes.clear();
            bytes.extend_from_slice(&(slot as u32).to_le_bytes());
            for word in cell.to_words() {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
            for v in &self.genomes[slot * GENOME..(slot + 1) * GENOME] {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            for v in &self.hidden[slot * HIDDEN..(slot + 1) * HIDDEN] {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            put(&bytes);
        }
    }

    /// Encode a checkpoint: configuration, state and a SHA-256 of both.
    #[must_use]
    pub fn encode(&self, config: &ValidatedConfig) -> Vec<u8> {
        let text = config.canonical_toml();
        let mut out = Vec::new();
        out.extend_from_slice(FILE_MAGIC);
        out.extend_from_slice(&WORLD_V8_CHUNK_VERSION.to_le_bytes());
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
        self.write_to(&mut |bytes| out.extend_from_slice(bytes));
        let digest = Sha256Digest::of(&out);
        out.extend_from_slice(digest.as_bytes());
        out
    }

    /// Whether `bytes` begin like a V8 checkpoint.
    #[must_use]
    pub fn is_checkpoint(bytes: &[u8]) -> bool {
        bytes.starts_with(FILE_MAGIC)
    }

    /// Decode [`Self::encode`].
    ///
    /// # Errors
    /// [`CoreError::IncompatibleCheckpoint`] for a damaged or foreign file, or
    /// [`CoreError::InvalidConfig`] for a configuration this build refuses.
    pub fn decode(bytes: &[u8]) -> Result<(ValidatedConfig, Self), CoreError> {
        let bad = |reason: &str| CoreError::IncompatibleCheckpoint {
            reason: format!("v8 checkpoint: {reason}"),
        };
        let body = bytes
            .len()
            .checked_sub(32)
            .ok_or_else(|| bad("truncated"))?;
        let (body, seal) = bytes.split_at(body);
        if !Self::is_checkpoint(body) {
            return Err(bad("not an FLV8FILE"));
        }
        if Sha256Digest::of(body).as_bytes() != seal {
            return Err(bad("SHA-256 mismatch"));
        }
        let mut reader = Reader(&body[FILE_MAGIC.len()..]);
        if reader.u32().ok_or_else(|| bad("truncated"))? != WORLD_V8_CHUNK_VERSION {
            return Err(bad("another chunk version"));
        }
        let length = reader.u64().ok_or_else(|| bad("truncated"))?;
        let text = usize::try_from(length)
            .ok()
            .and_then(|n| reader.take(n))
            .and_then(|b| std::str::from_utf8(b).ok())
            .ok_or_else(|| bad("unreadable configuration"))?;
        let config = ValidatedConfig::from_toml(text)?;
        let medium = V8Medium::new(&config)?;
        let slots = config.config().population.maximum_count as usize;
        let state = reader
            .state(medium.cells() * CHANNELS, slots)
            .ok_or_else(|| bad("truncated or misplaced state"))?;
        Ok((config, state))
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }

    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }

    fn u32(&mut self) -> Option<u32> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.array().map(u64::from_le_bytes)
    }

    fn f64(&mut self) -> Option<f64> {
        self.array().map(f64::from_le_bytes)
    }

    fn halves(&mut self, out: &mut [u16]) -> Option<()> {
        let bytes = self.take(out.len() * 2)?;
        for (value, pair) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *value = u16::from_le_bytes(*pair);
        }
        Some(())
    }

    fn state(&mut self, field: usize, slots: usize) -> Option<V8State> {
        let (tick, next_id) = (self.u64()?, self.u64()?);
        let lights = self.u64()?;
        let mut sources = Vec::new();
        for _ in 0..lights {
            sources.push(V8Source {
                at: [self.f64()?, self.f64()?],
                heading: self.f64()?,
                radius: self.f64()?,
                channel: self.u32()?,
            });
        }
        let field = self
            .take(field * 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let mut state = V8State {
            tick,
            next_id,
            field,
            cells: vec![V8Cell::default(); slots],
            genomes: vec![0; slots * GENOME],
            hidden: vec![0; slots * HIDDEN],
            sources,
        };
        while !self.0.is_empty() {
            let slot = self.u32()? as usize;
            let mut words = [0; CELL_WORDS];
            for word in &mut words {
                *word = self.u32()?;
            }
            *state.cells.get_mut(slot)? = V8Cell::from_words(&words);
            self.halves(&mut state.genomes[slot * GENOME..(slot + 1) * GENOME])?;
            self.halves(&mut state.hidden[slot * HIDDEN..(slot + 1) * HIDDEN])?;
        }
        Some(state)
    }
}
