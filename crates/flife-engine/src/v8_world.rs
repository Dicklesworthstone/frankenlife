//! CPU reference engine for `field-ecology-v8`.
//!
//! One tick, in order: move the lights; diffuse, decay and light the field;
//! count the organisms on each grid cell; let every organism sense, think, eat,
//! move and write back; settle those whole-quantum changes into the field; then
//! give free slots to newcomers and to newborns.
//!
//! Every draw is addressed by an organism's key, which storage never touches, so
//! permuting slots changes only which identity number each newborn gets
//! (`INV-11`). The exception is a full pool: a keyed lottery admits about as many
//! divisions as there is room, and any overshoot is cut in slot order. The Metal
//! engine must reproduce this one bit for bit.

use flife_core::binary16::F16;
use flife_core::model::{
    FIELD_ECOLOGY_V8_CROSSFEED, FIELD_ECOLOGY_V8_FRESH_OFFSPRING, FIELD_ECOLOGY_V8_NO_PUSH,
    V8_ACTION_WIDTH, V8_RECURRENT_WIDTH, V8_SENSOR_WIDTH,
};
use flife_core::rng::{Address, Block, Lane, LaneKind, SemanticRng, Stream};
use flife_core::v8::{V8Config, math, normal, uniform};
use flife_core::{CoreError, Sha256Digest, ValidatedConfig};
use flife_field::v8::{CHANNELS, QUANTA, V8Cell, V8Medium, v8_table};
pub use flife_field::v8_state::V8State;
use flife_genome::v8::{
    DAMPING, GENOME, HIDDEN_BIASES, INPUT_WEIGHTS, OUTPUT_BIASES, OUTPUT_WEIGHTS, PUSH, PUSH_GAIN,
    RATE, RECURRENT_WEIGHTS, SENSE_FAR, SENSE_RANGE, founder, mutate,
};

/// Network inputs.
pub const INPUTS: usize = V8_SENSOR_WIDTH as usize;
/// Recurrent width.
pub const HIDDEN: usize = V8_RECURRENT_WIDTH as usize;
/// Network outputs.
pub const OUTPUTS: usize = V8_ACTION_WIDTH as usize;

/// What one tick did, with its energy account (`INV-03`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct V8TickSummary {
    /// Ticks committed so far.
    pub tick: u64,
    /// Live organisms.
    pub population: usize,
    /// Newborns.
    pub births: u64,
    /// Random newcomers.
    pub spawned: u64,
    /// Deaths.
    pub deaths: u64,
    /// Divisions refused because the pool was full.
    pub refused: u64,
    /// Energy in the field.
    pub field_energy: f64,
    /// Energy in organisms.
    pub organism_energy: f64,
    /// Light that entered, plus the energy newcomers brought.
    pub injected: f64,
    /// Decay, metabolic heat and division losses.
    pub dissipated: f64,
    /// `(after - before) - (injected - dissipated)`: rounding only.
    pub residual: f64,
}

/// The CPU reference world.
#[derive(Debug, Clone)]
pub struct V8World {
    config: ValidatedConfig,
    v8: V8Config,
    medium: V8Medium,
    rng: SemanticRng,
    state: V8State,
    next_field: Vec<f32>,
    quanta: Vec<i32>,
    counts: Vec<u32>,
}

struct Act {
    heat: f64,
    birth_share: f32,
    died: bool,
}

fn organism_draw(
    rng: &SemanticRng,
    id: u64,
    tick: u64,
    kind: LaneKind,
) -> Result<Block, CoreError> {
    Ok(rng.block(Address {
        stream: Stream::Birth,
        entity: id,
        ordinal: tick,
        lane: Lane::new(0, kind, 0)?,
        draw: 0,
    }))
}

/// One grid cell near `pos`, chosen with bilinear odds, so sharing by whole
/// cells carries no grid bias on average.
fn standing_on(pos: [f32; 2], word: u64, size: [usize; 2]) -> usize {
    let axis = |p: f32, bits: u32, n: usize| {
        let q = p - 0.5;
        let floor = q.floor();
        let step = i32::from(uniform(bits) < q - floor);
        wrap(floor as i32 + step, n)
    };
    axis(pos[1], (word >> 32) as u32, size[1]) * size[0] + axis(pos[0], word as u32, size[0])
}

#[inline]
fn wrap(i: i32, n: usize) -> usize {
    i.rem_euclid(n as i32) as usize
}

#[inline]
fn around(p: f32, size: f32) -> f32 {
    let q = p - size * (p / size).floor();
    if q >= size { 0.0 } else { q }
}

/// Quadratic B-spline weights and their slopes at offset `f` in `[-0.5, 0.5]`.
#[inline]
fn spline(f: f32) -> ([f32; 3], [f32; 3]) {
    (
        [
            0.5 * (0.5 - f) * (0.5 - f),
            0.75 - f * f,
            0.5 * (0.5 + f) * (0.5 + f),
        ],
        [f - 0.5, -2.0 * f, f + 0.5],
    )
}

impl V8World {
    /// Found a world: random genomes at random places on an empty field.
    ///
    /// # Errors
    /// [`CoreError`] when the configuration is not V8 or a draw is refused.
    pub fn new(config: ValidatedConfig) -> Result<Self, CoreError> {
        let v8 = v8_table(&config)?.clone();
        let medium = V8Medium::new(&config)?;
        let rng = SemanticRng::from_config(&config)?;
        let population = &config.config().population;
        let slots = population.maximum_count as usize;
        let founders = population.initial_count as usize;
        let mut state = V8State {
            tick: 0,
            next_id: 1,
            field: vec![0.0; medium.cells() * CHANNELS],
            cells: vec![V8Cell::default(); slots],
            genomes: vec![0; slots * GENOME],
            hidden: vec![0; slots * HIDDEN],
            sources: medium.sources(&v8)?,
        };
        let energy = population.initial_energy as f32;
        for slot in 0..founders {
            newcomer(&mut state, slot, energy, &rng, &medium, &v8)?;
        }
        Self::from_state(config, state)
    }

    /// Continue from `state`.
    ///
    /// # Errors
    /// [`CoreError`] when a buffer does not match the configuration.
    pub fn from_state(config: ValidatedConfig, state: V8State) -> Result<Self, CoreError> {
        let v8 = v8_table(&config)?.clone();
        let medium = V8Medium::new(&config)?;
        let rng = SemanticRng::from_config(&config)?;
        state.check(&config)?;
        Ok(Self {
            next_field: vec![0.0; state.field.len()],
            quanta: vec![0; state.field.len()],
            counts: vec![0; medium.cells()],
            config,
            v8,
            medium,
            rng,
            state,
        })
    }

    /// The configuration.
    #[must_use]
    pub const fn config(&self) -> &ValidatedConfig {
        &self.config
    }

    /// The current state.
    #[must_use]
    pub const fn state(&self) -> &V8State {
        &self.state
    }

    /// Give up the world for its state.
    #[must_use]
    pub fn into_state(self) -> V8State {
        self.state
    }

    /// Advance one tick.
    ///
    /// # Errors
    /// [`CoreError`] when identities run out or a draw is refused.
    pub fn step(&mut self) -> Result<V8TickSummary, CoreError> {
        let tick = self.state.tick;
        let before = self.state.energies();
        let lights = self.medium.advance_sources(tick, &mut self.state.sources)?;
        let flows = self
            .medium
            .step(&self.state.field, &mut self.next_field, &lights);
        std::mem::swap(&mut self.state.field, &mut self.next_field);

        let size = [self.medium.width, self.medium.height];
        self.counts.fill(0);
        for cell in self.state.cells.iter().filter(|c| c.alive()) {
            let words = organism_draw(&self.rng, cell.key, tick, LaneKind::Step)?;
            self.counts[standing_on(cell.pos, words[2], size)] += 1;
        }

        let mut summary = V8TickSummary::default();
        let mut heat = flows.decayed;
        let mut wants = Vec::new();
        for slot in 0..self.state.cells.len() {
            if self.state.cells[slot].alive() {
                let act = self.live(slot, tick)?;
                heat += act.heat;
                summary.deaths += u64::from(act.died);
                if act.birth_share > 0.0 {
                    wants.push((slot, act.birth_share));
                }
            }
        }
        V8Medium::settle(&mut self.state.field, &mut self.quanta);

        let free: Vec<usize> = (0..self.state.cells.len())
            .filter(|&slot| !self.state.cells[slot].alive())
            .collect();
        let spawned = free.len().min(self.v8.spawns_per_tick as usize);
        let energy = self.config.config().population.initial_energy as f32;
        for &slot in &free[..spawned] {
            newcomer(
                &mut self.state,
                slot,
                energy,
                &self.rng,
                &self.medium,
                &self.v8,
            )?;
        }
        let free = &free[spawned..];
        let mut born = 0;
        for &(slot, share) in &wants {
            let words = organism_draw(
                &self.rng,
                self.state.cells[slot].key,
                tick,
                LaneKind::Attempt,
            )?;
            let drawn = wants.len() <= free.len()
                || uniform(words[0] as u32) * (wants.len() as f32) < free.len() as f32;
            if drawn && born < free.len() {
                heat += self.divide(slot, free[born], share, words, tick)?;
                born += 1;
            } else {
                summary.refused += 1;
            }
        }

        self.state.tick += 1;
        let after = self.state.energies();
        summary.tick = self.state.tick;
        summary.population = self.state.population();
        summary.births = born as u64;
        summary.spawned = spawned as u64;
        (summary.field_energy, summary.organism_energy) = after;
        summary.injected = flows.light + spawned as f64 * f64::from(energy);
        summary.dissipated = heat;
        summary.residual =
            (after.0 + after.1 - before.0 - before.1) - (summary.injected - summary.dissipated);
        Ok(summary)
    }

    /// Advance one organism: sense, think, eat, move, spend and write back.
    #[expect(
        clippy::too_many_lines,
        reason = "the organism rule reads in one order, the order the Metal kernel repeats"
    )]
    fn live(&mut self, slot: usize, tick: u64) -> Result<Act, CoreError> {
        let (w, h) = (self.medium.width, self.medium.height);
        let v8 = &self.v8;
        let mut cell = self.state.cells[slot];
        let words = organism_draw(&self.rng, cell.key, tick, LaneKind::Step)?;
        let genome = &self.state.genomes[slot * GENOME..(slot + 1) * GENOME];
        let gene = |i: usize| F16::from_bits(genome[i]).to_f32();

        // Sense: a quadratic B-spline value and its continuous gradient.
        let (qx, qy) = (cell.pos[0] - 0.5, cell.pos[1] - 0.5);
        let (bx, by) = ((qx + 0.5).floor(), (qy + 0.5).floor());
        let ((wx, sx), (wy, sy)) = (spline(qx - bx), spline(qy - by));
        let (mut level, mut gx, mut gy) =
            ([0.0_f32; CHANNELS], [0.0_f32; CHANNELS], [0.0; CHANNELS]);
        for a in 0..3 {
            let row = wrap(by as i32 + a as i32 - 1, h) * w;
            for b in 0..3 {
                let at = (row + wrap(bx as i32 + b as i32 - 1, w)) * CHANNELS;
                let (value, slope_x, slope_y) = (wx[b] * wy[a], sx[b] * wy[a], wx[b] * sy[a]);
                for (c, &z) in self.state.field[at..at + CHANNELS].iter().enumerate() {
                    level[c] += value * z;
                    gx[c] += slope_x * z;
                    gy[c] += slope_y * z;
                }
            }
        }
        let floor = v8.sensing.presence_floor as f32;
        // Far sense: on each axis, the relative difference between two points an
        // inherited distance away on either side, read bilinearly and weighed by
        // how much there is to smell out there.
        let (mut beyond, mut reach) = ([[0.0_f32; CHANNELS]; 2], 0.0_f32);
        if let Some(range) = &v8.range {
            let half = v8.sensing.half_presence as f32;
            let share = 0.5 * (gene(SENSE_RANGE).clamp(-1.0, 1.0) + 1.0);
            reach = math::exp(share * math::ln(range.maximum_range as f32));
            let weight = range.far_strength as f32 * gene(SENSE_FAR);
            for (axis, slopes) in beyond.iter_mut().enumerate() {
                let mut seen = [[0.0_f32; CHANNELS]; 2];
                for (step, sums) in [reach, -reach].into_iter().zip(&mut seen) {
                    let (x, y) = if axis == 0 {
                        (qx + step, qy)
                    } else {
                        (qx, qy + step)
                    };
                    let (x0, y0) = (x.floor(), y.floor());
                    let (u, v) = (x - x0, y - y0);
                    let (ux, uy) = ([1.0 - u, u], [1.0 - v, v]);
                    for (a, wy) in uy.into_iter().enumerate() {
                        let row = wrap(y0 as i32 + a as i32, h) * w;
                        for (b, wx) in ux.into_iter().enumerate() {
                            let at = (row + wrap(x0 as i32 + b as i32, w)) * CHANNELS;
                            let value = wx * wy;
                            for (sum, &z) in sums.iter_mut().zip(&self.state.field[at..]) {
                                *sum += value * z;
                            }
                        }
                    }
                }
                for (c, slope) in slopes.iter_mut().enumerate() {
                    let sum = seen[0][c] + seen[1][c];
                    let there = 0.5 * sum;
                    *slope = weight * (seen[0][c] - seen[1][c]) / (sum + 2.0 * floor);
                    *slope *= there / (there + half);
                }
            }
        }
        let gain = v8.sensing.gradient_gain as f32;
        let mut input = [0.0_f32; INPUTS];
        for c in 0..CHANNELS {
            let scale = 1.0 / (level[c] + floor);
            gx[c] *= scale;
            gy[c] *= scale;
            input[c] = 0.4 * math::ln(1.0 + level[c] / floor);
            input[CHANNELS + c] = (gx[c] * gain).clamp(-2.0, 2.0);
            input[2 * CHANNELS + c] = (gy[c] * gain).clamp(-2.0, 2.0);
            if v8.range.is_some() {
                input[CHANNELS + c] = ((gx[c] + beyond[0][c]) * gain).clamp(-2.0, 2.0);
                input[2 * CHANNELS + c] = ((gy[c] + beyond[1][c]) * gain).clamp(-2.0, 2.0);
            }
        }
        let here = standing_on(cell.pos, words[2], [w, h]);
        let crowd = self.counts[here].max(1) as f32;
        input[96] = math::tanh(cell.energy / v8.sensing.energy_scale as f32);
        input[97] = 1.0;
        input[98] = cell.vel[0];
        input[99] = cell.vel[1];
        input[100] = 0.3 * math::ln(crowd);
        input[101] = 2.0 * uniform((words[3] >> 32) as u32) - 1.0;
        input[102] = (cell.age as f32 * 0.0005).min(1.0);

        // Think: one recurrent layer. Hidden values are multiples of 1/1024.
        let memory = &mut self.state.hidden[slot * HIDDEN..(slot + 1) * HIDDEN];
        let mut last = [0.0_f32; HIDDEN];
        for (value, &bits) in last.iter_mut().zip(memory.iter()) {
            *value = F16::from_bits(bits).to_f32();
        }
        let mut hidden = [0.0_f32; HIDDEN];
        for (k, value) in hidden.iter_mut().enumerate() {
            let mut z = gene(HIDDEN_BIASES + k);
            for (j, x) in input.iter().enumerate() {
                z += gene(INPUT_WEIGHTS + k * INPUTS + j) * x;
            }
            for (j, x) in last.iter().enumerate() {
                z += gene(RECURRENT_WEIGHTS + k * HIDDEN + j) * x;
            }
            *value = (math::tanh(z) * 1024.0).round_ties_even() * (1.0 / 1024.0);
            memory[k] = F16::from_f64(f64::from(*value)).to_bits();
        }
        let mut output = [0.0_f32; OUTPUTS];
        for (k, value) in output.iter_mut().enumerate() {
            let mut z = gene(OUTPUT_BIASES + k);
            for (j, x) in hidden.iter().enumerate() {
                z += gene(OUTPUT_WEIGHTS + k * HIDDEN + j) * x;
            }
            *value = z;
        }

        // Aim: a sharp softmax over the channels.
        let mut best = output[4];
        for &z in &output[5..4 + CHANNELS] {
            best = best.max(z);
        }
        let (mut aim, mut total) = ([0.0_f32; CHANNELS], 0.0_f32);
        for (c, share) in aim.iter_mut().enumerate() {
            *share = math::exp(v8.uptake.aim_gain as f32 * (output[4 + c] - best));
            total += *share;
        }

        // Eat: shared among the organisms on this grid cell, in whole quanta
        // rounded down, so together they never take more than is there.
        let (mut gate, mut appetite) = ([0.0_f32; CHANNELS], 0.0_f32);
        for (c, g) in gate.iter_mut().enumerate() {
            *g = math::sigmoid(output[4 + CHANNELS + c]);
            appetite += *g * gene(RATE + c);
        }
        let diet = (v8.uptake.diet_breadth as f32 / appetite.max(1.0e-6)).min(1.0);
        let thin = v8.uptake.cooperative_half_saturation as f32 + 1.0e-9;
        let (mut taken, mut eaten, mut nourishment) = ([0_i32; CHANNELS], 0.0_f32, 0.0_f32);
        let crossfeed = self.config.config().model == FIELD_ECOLOGY_V8_CROSSFEED;
        let mut push = [0.0_f32; 2];
        for c in 0..CHANNELS {
            let food = self.state.field[here * CHANNELS + c];
            let mut grant = food * v8.uptake.absorb_fraction as f32 * gate[c] * gene(RATE + c);
            grant = grant * diet * (food / (food + thin)) / crowd;
            grant = grant.min(v8.uptake.maximum_grant as f32);
            taken[c] = (grant * QUANTA).floor() as i32;
            let grant = taken[c] as f32 * (1.0 / QUANTA);
            eaten += grant;
            nourishment += if crossfeed {
                // What it is writing itself does not feed it.
                gene(c) * grant * (1.0 - aim[c] / total)
            } else {
                gene(c) * grant
            };
            let coupling = v8.motion.gate_coupling as f32;
            let presence = level[c] / (level[c] + v8.sensing.half_presence as f32);
            let strength = gene(PUSH + c) * (1.0 + coupling * (2.0 * gate[c] - 1.0)) * presence;
            push[0] += strength * gx[c];
            push[1] += strength * gy[c];
            if v8.range.is_some() {
                let drive = gene(PUSH + c) * (1.0 + coupling * (2.0 * gate[c] - 1.0));
                push[0] += drive * beyond[0][c];
                push[1] += drive * beyond[1][c];
            }
        }

        // Move.
        let m = &v8.motion;
        let mut strength =
            m.push_strength as f32 * math::exp(gene(PUSH_GAIN) * core::f32::consts::LN_2);
        if self.config.config().model == FIELD_ECOLOGY_V8_NO_PUSH {
            strength = 0.0;
        }
        push = [push[0] * strength, push[1] * strength];
        if let Some(p) = &v8.pressure {
            // Pressure: the same spline over the count of organisms per grid cell.
            let (mut density, mut rise) = (0.0_f32, [0.0_f32; 2]);
            for a in 0..3 {
                let row = wrap(by as i32 + a as i32 - 1, h) * w;
                for b in 0..3 {
                    let n = self.counts[row + wrap(bx as i32 + b as i32 - 1, w)] as f32;
                    let (value, slope_x, slope_y) = (wx[b] * wy[a], sx[b] * wy[a], wx[b] * sy[a]);
                    density += value * n;
                    rise[0] += slope_x * n;
                    rise[1] += slope_y * n;
                }
            }
            let over = density / p.rest_density as f32 - 1.0;
            if over > 0.0 {
                let back = p.pressure_strength as f32 * over / density;
                push[0] -= back * rise[0];
                push[1] -= back * rise[1];
            }
        }
        let limit = m.maximum_push as f32;
        let squash = limit / (limit + (push[0] * push[0] + push[1] * push[1]).sqrt());
        let damping = (m.damping as f32 * math::exp(gene(DAMPING) * core::f32::consts::LN_2))
            .clamp(0.02, 1.0);
        for (axis, vel) in cell.vel.iter_mut().enumerate() {
            *vel =
                *vel * (1.0 - damping) + push[axis] * squash + normal(words[axis]) * m.noise as f32;
        }
        let speed = (cell.vel[0] * cell.vel[0] + cell.vel[1] * cell.vel[1]).sqrt();
        let top = m.maximum_speed as f32;
        if speed > top {
            cell.vel = [cell.vel[0] * (top / speed), cell.vel[1] * (top / speed)];
        }

        // Spend, and return what is recycled along the aim.
        let life = &v8.life;
        let mut spend = life.upkeep as f32 * (1.0 + cell.age as f32 * life.ageing_rate as f32);
        if let Some(range) = &v8.range {
            spend += range.range_cost as f32 * reach;
        }
        spend +=
            life.movement_cost as f32 * (cell.vel[0] * cell.vel[0] + cell.vel[1] * cell.vel[1]);
        if output[2] > 0.0 {
            spend += life.write_fraction as f32 * math::sigmoid(output[3]) * cell.energy;
        }
        let left = cell.energy + nourishment - spend;
        let died = left <= 0.0 || uniform(words[3] as u32) < life.hazard as f32;
        let kept = if died { 0.0 } else { left };
        let released = (cell.energy + eaten - kept).max(0.0);
        let recycled = released * v8.uptake.recycle_fraction as f32 / total;
        let mut returned = 0_i64;
        for c in 0..CHANNELS {
            let written = (recycled * aim[c] * QUANTA).floor() as i32;
            returned += i64::from(written);
            self.quanta[here * CHANNELS + c] += written - taken[c];
        }
        let heat = f64::from(cell.energy)
            + f64::from(taken.iter().sum::<i32>()) / f64::from(QUANTA)
            - f64::from(kept)
            - returned as f64 / f64::from(QUANTA);

        cell.pos = [
            around(cell.pos[0] + cell.vel[0], w as f32),
            around(cell.pos[1] + cell.vel[1], h as f32),
        ];
        cell.energy = kept;
        cell.age += 1;
        let ready = output[0] > 0.0
            && kept > life.divide_minimum_energy as f32
            && cell.age > self.v8.cooldown_ticks;
        if died {
            cell = V8Cell::default();
        }
        self.state.cells[slot] = cell;
        Ok(Act {
            heat,
            birth_share: if ready {
                math::sigmoid(output[1]).clamp(0.15, 0.85)
            } else {
                0.0
            },
            died,
        })
    }

    /// Divide the organism in `slot`, its child taking `child`. Returns the heat.
    fn divide(
        &mut self,
        slot: usize,
        child: usize,
        share: f32,
        words: Block,
        tick: u64,
    ) -> Result<f64, CoreError> {
        let mut parent = self.state.cells[slot];
        let before = f64::from(parent.energy);
        let shared = parent.energy * (1.0 - self.v8.life.division_loss as f32);
        let given = shared * share;
        parent.energy = shared - given;
        parent.age = 0;
        let bud = self.v8.life.bud_distance as f32;
        let [dx, dy, ..] = organism_draw(&self.rng, parent.key, tick, LaneKind::Position)?;
        let newborn = V8Cell {
            pos: [
                around(parent.pos[0] + normal(dx) * bud, self.medium.width as f32),
                around(parent.pos[1] + normal(dy) * bud, self.medium.height as f32),
            ],
            vel: parent.vel,
            energy: given,
            age: 0,
            id: issue(&mut self.state.next_id)?,
            lineage: parent.lineage,
            key: words[2],
        };
        self.state.cells[slot] = parent;
        self.state.cells[child] = newborn;
        self.state
            .genomes
            .copy_within(slot * GENOME..(slot + 1) * GENOME, child * GENOME);
        self.state
            .hidden
            .copy_within(slot * HIDDEN..(slot + 1) * HIDDEN, child * HIDDEN);
        let genome = &mut self.state.genomes[child * GENOME..(child + 1) * GENOME];
        if self.config.config().model == FIELD_ECOLOGY_V8_FRESH_OFFSPRING {
            founder(&self.rng, newborn.key, &self.v8, genome)?;
        } else if uniform(words[1] as u32) < self.v8.heredity.mutating_birth_probability as f32 {
            mutate(&self.rng, parent.key, tick, &self.v8, genome)?;
        }
        Ok(before - f64::from(parent.energy) - f64::from(newborn.energy))
    }

    /// A digest of the whole state, the same for both engines.
    #[must_use]
    pub fn digest(&self) -> Sha256Digest {
        self.state.digest()
    }
}

fn issue(next: &mut u64) -> Result<u64, CoreError> {
    let id = *next;
    *next = id.checked_add(1).ok_or(CoreError::Overflow {
        quantity: "organism id",
    })?;
    Ok(id)
}

fn newcomer(
    state: &mut V8State,
    slot: usize,
    energy: f32,
    rng: &SemanticRng,
    medium: &V8Medium,
    v8: &V8Config,
) -> Result<(), CoreError> {
    let id = issue(&mut state.next_id)?;
    let words = rng.block(Address {
        stream: Stream::Founders,
        entity: id,
        ordinal: 0,
        lane: Lane::new(0, LaneKind::Position, 0)?,
        draw: 0,
    });
    state.cells[slot] = V8Cell {
        pos: [
            around(
                uniform(words[0] as u32) * medium.width as f32,
                medium.width as f32,
            ),
            around(
                uniform(words[1] as u32) * medium.height as f32,
                medium.height as f32,
            ),
        ],
        vel: [0.0; 2],
        energy,
        age: 0,
        id,
        lineage: id,
        key: id,
    };
    state.hidden[slot * HIDDEN..(slot + 1) * HIDDEN].fill(0);
    founder(
        rng,
        id,
        v8,
        &mut state.genomes[slot * GENOME..(slot + 1) * GENOME],
    )
}
