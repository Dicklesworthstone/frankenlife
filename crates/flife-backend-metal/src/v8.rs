//! Resident Metal engine and renderer for `field-ecology-v8`.
//!
//! The whole world lives on the device; the host only moves the lights. The
//! kernels repeat the CPU reference (`flife-engine::v8_world`) operation for
//! operation, so [`V8MetalWorld::state`] has the reference's digest after any
//! number of ticks. The picture reads the world and never changes it (`INV-09`).

use std::fmt::Write as _;

use flife_core::model::{
    FIELD_ECOLOGY_V8_CROSSFEED, FIELD_ECOLOGY_V8_FRESH_OFFSPRING, FIELD_ECOLOGY_V8_NO_PUSH,
};
use flife_core::rng::{SemanticRng, Stream};
use flife_core::v8::V8Config;
use flife_core::{CoreError, ValidatedConfig};
use flife_field::v8::{CELL_WORDS, CHANNELS, V8Cell, V8Medium, V8Source, v8_table};
use flife_field::v8_state::V8State;
use ft_kernel_metal::compute::{Grid, MathMode, Pipeline};

use crate::owner::{Binding, Buffer, DeviceOwner, Kernel, Limits, Owned, metal};

const KERNELS: &str = include_str!("v8_kernels.metal");
const GENOME: usize = flife_core::model::V8_GENOME_LENGTH as usize;
const HIDDEN: usize = flife_core::model::V8_RECURRENT_WIDTH as usize;
/// Ticks in one command buffer. The screen shares this device and waits for a
/// whole command, and a tick of a million organisms takes about 20 ms.
const BATCH: usize = 2;
/// Slots tallied together; `BLOCK` in the kernels.
const BLOCK: usize = 256;
/// `u32` words of the kernels' `Clock`.
const CLOCK_WORDS: usize = 18;
/// The word of `Clock::row`, the batch's current row of lights.
const CLOCK_ROW: usize = 12;
/// The word of `Clock::newcomers`.
const CLOCK_NEWCOMERS: usize = 14;
/// The word of `View::slot`.
const VIEW_SLOT: usize = 7;
/// `u32` words of one organism: body, genome and memory.
const SPECIMEN_WORDS: usize = CELL_WORDS + (GENOME + HIDDEN) / 2;

/// Cumulative counts since the world was founded or restored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct V8Counters {
    /// Committed ticks.
    pub tick: u64,
    /// The next identity to issue.
    pub next_id: u64,
    /// Newborns.
    pub births: u64,
    /// Random newcomers.
    pub spawned: u64,
    /// Deaths.
    pub deaths: u64,
    /// Divisions refused because the pool was full.
    pub refused: u64,
    /// Live organisms.
    pub population: u64,
}

/// One organism with everything it inherited and remembers.
#[derive(Debug, Clone, PartialEq)]
pub struct V8Specimen {
    /// The slot it keeps for life.
    pub slot: usize,
    /// Its body.
    pub cell: V8Cell,
    /// Its 3,192 binary16 genes.
    pub genome: Vec<u16>,
    /// Its 16 binary16 memory values.
    pub hidden: Vec<u16>,
}

/// What one picture shows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V8View {
    /// Picture width in pixels.
    pub width: u32,
    /// Picture height in pixels.
    pub height: u32,
    /// The grid position at the picture's centre.
    pub centre: [f32; 2],
    /// Pixels per grid cell.
    pub scale: f32,
    /// Brightness multiplier.
    pub exposure: f32,
}

struct Pipelines {
    field: Pipeline,
    settle: Pipeline,
    count: Pipeline,
    live: Pipeline,
    tally: Pipeline,
    offer: Pipeline,
    admit: Pipeline,
    rank: Pipeline,
    spawn: Pipeline,
    divide: Pipeline,
    finish: Pipeline,
    clear: Pipeline,
    splat: Pipeline,
    shade: Pipeline,
    fetch: Pipeline,
}

struct Buffers {
    field: [Buffer<f32>; 2],
    quanta: Buffer<u32>,
    counts: Buffer<u32>,
    medium: Buffer<f32>,
    lights: Buffer<f32>,
    cells: Buffer<u32>,
    genomes: Buffer<u32>,
    hidden: Buffer<u32>,
    tints: Buffer<f32>,
    wants: Buffer<f32>,
    tallies: Buffer<u32>,
    open: Buffer<u32>,
    ranks: Buffer<u32>,
    clock: Buffer<u32>,
    deaths: Buffer<u32>,
    view: Buffer<u32>,
    specimen: Buffer<u32>,
}

/// One picture size's buffers, given back to the device when the size changes.
struct Canvas {
    pixels: usize,
    nearest: Owned<u32>,
    crowd: Owned<u32>,
    rgba: Owned<u32>,
}

/// A `field-ecology-v8` world resident on the Metal device.
pub struct V8MetalWorld {
    config: ValidatedConfig,
    v8: V8Config,
    medium: V8Medium,
    owner: DeviceOwner,
    pipelines: Pipelines,
    buffers: Buffers,
    canvas: Option<Canvas>,
    sources: Vec<V8Source>,
    /// Which field buffer holds the committed field.
    front: usize,
    tick: u64,
    /// Organisms alive when the device counters were zero.
    founders: u64,
}

fn prelude(config: &ValidatedConfig, v8: &V8Config, medium: &V8Medium, lights: usize) -> String {
    let run = config.config();
    let mut out = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    for (name, value) in [
        ("W", medium.width),
        ("H", medium.height),
        ("LIT", medium.lit),
        ("LIGHTS", lights),
    ] {
        let _ = writeln!(out, "constant int {name} = {value};");
    }
    for (name, value) in [
        ("SLOTS", run.population.maximum_count),
        ("SPAWNS", v8.spawns_per_tick),
        ("COOLDOWN", v8.cooldown_ticks),
    ] {
        let _ = writeln!(out, "constant uint {name} = {value}u;");
    }
    for (name, value) in [
        ("UNIFORM", medium.uniform),
        ("FRESH", run.model == FIELD_ECOLOGY_V8_FRESH_OFFSPRING),
        ("NO_PUSH", run.model == FIELD_ECOLOGY_V8_NO_PUSH),
    ] {
        let _ = writeln!(out, "constant bool {name} = {value};");
    }
    for (name, value) in [
        ("SEED", run.seed),
        ("S_FOUNDERS", Stream::Founders.code()),
        ("S_MUTATION", Stream::Mutation.code()),
        ("S_BIRTH", Stream::Birth.code()),
    ] {
        let _ = writeln!(out, "constant ulong {name} = {value}ul;");
    }
    // Absent, the kernels are V8's to the letter.
    if v8.pressure.is_some() {
        out.push_str("#define PRESSURE 1\n");
    }
    if v8.range.is_some() {
        out.push_str("#define FAR_SENSE 1\n");
    }
    if run.model == FIELD_ECOLOGY_V8_CROSSFEED {
        out.push_str("#define CROSSFEED 1\n");
    }
    let energy = ("FOUNDER_ENERGY".to_owned(), run.population.initial_energy);
    let numbers = v8.numbers();
    for (name, value) in numbers
        .iter()
        .map(|n| (format!("P_{}", n.key), n.value))
        .chain([energy])
    {
        let bits = (value as f32).to_bits();
        let _ = writeln!(out, "#define {name} as_type<float>(0x{bits:08X}u)");
    }
    out
}

fn pack(halves: &[u16]) -> Vec<u32> {
    let (pairs, _) = halves.as_chunks::<2>();
    pairs
        .iter()
        .map(|&[low, high]| u32::from(low) | (u32::from(high) << 16))
        .collect()
}

fn unpack(words: &[u32]) -> Vec<u16> {
    words
        .iter()
        .flat_map(|&word| [word as u16, (word >> 16) as u16])
        .collect()
}

fn wide(words: &[u32], at: usize) -> u64 {
    u64::from(words[at]) | (u64::from(words[at + 1]) << 32)
}

fn cover(items: usize, pipeline: &Pipeline) -> Grid {
    let threads = pipeline.max_threads_per_threadgroup().clamp(1, 256);
    Grid::linear(items.max(1).div_ceil(threads), threads)
}

impl V8MetalWorld {
    /// Found a world on the device: the reference's founders, bit for bit.
    ///
    /// # Errors
    /// [`CoreError`] when the configuration is not V8, or from the device.
    pub fn new(config: ValidatedConfig) -> Result<Self, CoreError> {
        let mut world = Self::open(config)?;
        let founders = world.config.config().population.initial_count;
        world.founders = u64::from(founders);
        let open: Vec<u32> = (0..founders).collect();
        world.owner.write_slice(world.buffers.open, 0, &open)?;
        let mut clock = [0_u32; CLOCK_WORDS];
        clock[2] = 1;
        clock[CLOCK_NEWCOMERS] = founders;
        world.owner.write_slice(world.buffers.clock, 0, &clock)?;
        world.owner.submit_batch(&[Kernel {
            pipeline: &world.pipelines.spawn,
            bindings: &world.spawn_bindings(),
            grid: cover(founders as usize, &world.pipelines.spawn),
        }])?;
        clock[2] = founders + 1;
        clock[CLOCK_NEWCOMERS] = 0;
        world.owner.write_slice(world.buffers.clock, 0, &clock)?;
        Ok(world)
    }

    /// Continue from `state`.
    ///
    /// # Errors
    /// [`CoreError`] when a buffer does not match the configuration, or from
    /// the device.
    pub fn from_state(config: ValidatedConfig, state: &V8State) -> Result<Self, CoreError> {
        state.check(&config)?;
        let mut world = Self::open(config)?;
        world.founders = state.population() as u64;
        world.tick = state.tick;
        world.sources.clone_from(&state.sources);
        let owner = &world.owner;
        let buffers = &world.buffers;
        owner.write_slice(buffers.field[0], 0, &state.field)?;
        let cells: Vec<u32> = state.cells.iter().flat_map(V8Cell::to_words).collect();
        owner.write_slice(buffers.cells, 0, &cells)?;
        owner.write_slice(buffers.genomes, 0, &pack(&state.genomes))?;
        owner.write_slice(buffers.hidden, 0, &pack(&state.hidden))?;
        let mut clock = [0_u32; CLOCK_WORDS];
        for (at, value) in [(0, state.tick), (2, state.next_id)] {
            clock[at] = value as u32;
            clock[at + 1] = (value >> 32) as u32;
        }
        owner.write_slice(buffers.clock, 0, &clock)?;
        Ok(world)
    }

    fn open(config: ValidatedConfig) -> Result<Self, CoreError> {
        let v8 = v8_table(&config)?.clone();
        let medium = V8Medium::new(&config)?;
        // The kernels take the seed alone, so refuse another random family.
        SemanticRng::from_config(&config)?;
        let sources = medium.sources(&v8)?;
        let owner = DeviceOwner::open(Limits {
            bytes: config.config().execution.maximum_total_bytes,
            ..Limits::UNBOUNDED
        })?;
        let source = prelude(&config, &v8, &medium, sources.len()) + KERNELS;
        let library = owner.library(&source, MathMode::Safe)?;
        let pipeline = |name: &str| library.pipeline(name).map_err(metal);
        let pipelines = Pipelines {
            field: pipeline("v8_field")?,
            settle: pipeline("v8_settle")?,
            count: pipeline("v8_count")?,
            live: pipeline("v8_live")?,
            tally: pipeline("v8_tally")?,
            offer: pipeline("v8_offer")?,
            admit: pipeline("v8_admit")?,
            rank: pipeline("v8_rank")?,
            spawn: pipeline("v8_spawn")?,
            divide: pipeline("v8_divide")?,
            finish: pipeline("v8_finish")?,
            clear: pipeline("v8_clear")?,
            splat: pipeline("v8_splat")?,
            shade: pipeline("v8_shade")?,
            fetch: pipeline("v8_fetch")?,
        };
        let slots = config.config().population.maximum_count as usize;
        let densities = medium.cells() * CHANNELS;
        let mut constants = Vec::with_capacity(2 * CHANNELS + 1);
        constants.extend_from_slice(&medium.diffusion);
        constants.extend_from_slice(&medium.keep);
        constants.push(medium.inverse_saturation);
        let buffers = Buffers {
            field: [owner.zeroed(densities)?, owner.zeroed(densities)?],
            quanta: owner.zeroed(densities)?,
            counts: owner.zeroed(medium.cells())?,
            medium: owner.upload(&constants)?,
            lights: owner.zeroed((sources.len() * BATCH * 4).max(4))?,
            cells: owner.zeroed(slots * CELL_WORDS)?,
            genomes: owner.zeroed(slots * GENOME / 2)?,
            hidden: owner.zeroed(slots * HIDDEN / 2)?,
            tints: owner.zeroed(slots * 3)?,
            wants: owner.zeroed(slots)?,
            tallies: owner.zeroed(slots.div_ceil(BLOCK) * 4)?,
            open: owner.zeroed(slots)?,
            ranks: owner.zeroed(slots)?,
            clock: owner.zeroed(CLOCK_WORDS)?,
            deaths: owner.zeroed(1)?,
            view: owner.zeroed(8)?,
            specimen: owner.zeroed(SPECIMEN_WORDS)?,
        };
        Ok(Self {
            config,
            v8,
            medium,
            owner,
            pipelines,
            buffers,
            canvas: None,
            sources,
            front: 0,
            tick: 0,
            founders: 0,
        })
    }

    /// The configuration.
    #[must_use]
    pub const fn config(&self) -> &ValidatedConfig {
        &self.config
    }

    /// Committed ticks.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    fn spawn_bindings(&self) -> [Binding; 5] {
        let b = &self.buffers;
        [
            b.cells.writes(),
            b.genomes.writes(),
            b.hidden.writes(),
            b.open.reads(),
            b.clock.reads(),
        ]
    }

    /// Advance `ticks` ticks.
    ///
    /// # Errors
    /// [`CoreError`] from the device or a random address.
    pub fn run(&mut self, ticks: u64) -> Result<(), CoreError> {
        let mut left = ticks;
        while left > 0 {
            let batch = left.min(BATCH as u64);
            self.run_batch(batch as usize)?;
            left -= batch;
        }
        Ok(())
    }

    fn run_batch(&mut self, ticks: usize) -> Result<(), CoreError> {
        let mut sources = self.sources.clone();
        let mut lights = Vec::with_capacity(sources.len() * ticks * 4);
        for ahead in 0..ticks as u64 {
            let row = self
                .medium
                .advance_sources(self.tick + ahead, &mut sources)?;
            lights.extend(row.iter().flatten());
        }
        if !lights.is_empty() {
            self.owner.write_slice(self.buffers.lights, 0, &lights)?;
        }
        self.owner
            .write_slice(self.buffers.clock, CLOCK_ROW, &[0])?;

        let (b, p) = (&self.buffers, &self.pipelines);
        let slots = self.config.config().population.maximum_count as usize;
        let cells = self.medium.cells();
        let blocks = slots.div_ceil(BLOCK);
        let one = Grid::linear(1, 1);
        let plane = Grid::grid_2d(
            self.medium.width.div_ceil(8),
            self.medium.height.div_ceil(8),
            8,
            8,
        );
        let mut steps: Vec<(&Pipeline, Grid, Vec<Binding>)> = Vec::with_capacity(ticks * 11);
        for ahead in 0..ticks {
            let from = b.field[(self.front + ahead) % 2];
            let to = b.field[(self.front + ahead + 1) % 2];
            steps.push((
                &p.field,
                plane,
                vec![
                    from.reads(),
                    to.writes(),
                    b.medium.reads(),
                    b.lights.reads(),
                    b.clock.reads(),
                ],
            ));
            steps.push((
                &p.count,
                cover(slots, &p.count),
                vec![b.cells.reads(), b.counts.writes(), b.clock.reads()],
            ));
            steps.push((
                &p.live,
                cover(slots, &p.live),
                vec![
                    b.cells.writes(),
                    b.genomes.reads(),
                    b.hidden.writes(),
                    to.reads(),
                    b.quanta.writes(),
                    b.counts.reads(),
                    b.wants.writes(),
                    b.tints.writes(),
                    b.clock.reads(),
                    b.deaths.writes(),
                ],
            ));
            steps.push((
                &p.settle,
                cover(cells, &p.settle),
                vec![to.writes(), b.quanta.writes(), b.counts.writes()],
            ));
            steps.push((
                &p.tally,
                cover(blocks, &p.tally),
                vec![b.cells.reads(), b.wants.reads(), b.tallies.writes()],
            ));
            steps.push((&p.offer, one, vec![b.tallies.writes(), b.clock.writes()]));
            steps.push((
                &p.admit,
                cover(blocks, &p.admit),
                vec![
                    b.cells.reads(),
                    b.wants.reads(),
                    b.tallies.writes(),
                    b.open.writes(),
                    b.ranks.writes(),
                    b.clock.reads(),
                ],
            ));
            steps.push((&p.rank, one, vec![b.tallies.writes(), b.clock.writes()]));
            steps.push((
                &p.spawn,
                cover(self.v8.spawns_per_tick as usize, &p.spawn),
                self.spawn_bindings().to_vec(),
            ));
            steps.push((
                &p.divide,
                cover(slots, &p.divide),
                vec![
                    b.cells.writes(),
                    b.genomes.writes(),
                    b.hidden.writes(),
                    b.open.reads(),
                    b.ranks.reads(),
                    b.tallies.reads(),
                    b.wants.reads(),
                    b.tints.writes(),
                    b.clock.reads(),
                ],
            ));
            steps.push((&p.finish, one, vec![b.clock.writes(), b.deaths.writes()]));
        }
        let kernels: Vec<Kernel<'_>> = steps
            .iter()
            .map(|(pipeline, grid, bindings)| Kernel {
                pipeline,
                bindings,
                grid: *grid,
            })
            .collect();
        self.owner.submit_batch(&kernels)?;
        self.sources = sources;
        self.front = (self.front + ticks) % 2;
        self.tick += ticks as u64;
        Ok(())
    }

    /// The device's name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.owner.device_name()
    }

    /// Read the cumulative counters.
    ///
    /// # Errors
    /// [`CoreError`] from the device.
    pub fn counters(&self) -> Result<V8Counters, CoreError> {
        let mut words = [0; CLOCK_WORDS];
        self.owner.read_back(self.buffers.clock, &mut words)?;
        let (births, spawned, deaths) = (wide(&words, 4), wide(&words, 6), wide(&words, 8));
        Ok(V8Counters {
            tick: wide(&words, 0),
            next_id: wide(&words, 2),
            births,
            spawned,
            deaths,
            refused: wide(&words, 10),
            population: self.founders + births + spawned - deaths,
        })
    }

    /// Read the whole state back.
    ///
    /// # Errors
    /// [`CoreError`] from the device.
    pub fn state(&self) -> Result<V8State, CoreError> {
        let b = &self.buffers;
        let slots = self.config.config().population.maximum_count as usize;
        let mut field = vec![0.0; self.medium.cells() * CHANNELS];
        self.owner.read_back(b.field[self.front], &mut field)?;
        let mut genomes = vec![0; slots * GENOME / 2];
        self.owner.read_back(b.genomes, &mut genomes)?;
        let mut hidden = vec![0; slots * HIDDEN / 2];
        self.owner.read_back(b.hidden, &mut hidden)?;
        Ok(V8State {
            tick: self.tick,
            next_id: self.counters()?.next_id,
            field,
            cells: self.cells()?,
            genomes: unpack(&genomes),
            hidden: unpack(&hidden),
            sources: self.sources.clone(),
        })
    }

    /// Read every slot's body back.
    ///
    /// # Errors
    /// [`CoreError`] from the device.
    pub fn cells(&self) -> Result<Vec<V8Cell>, CoreError> {
        let slots = self.config.config().population.maximum_count as usize;
        let mut words = vec![0; slots * CELL_WORDS];
        self.owner.read_back(self.buffers.cells, &mut words)?;
        let (cells, _) = words.as_chunks::<CELL_WORDS>();
        Ok(cells.iter().map(V8Cell::from_words).collect())
    }

    /// Read one slot back and nothing else; `None` when nobody lives there.
    ///
    /// # Errors
    /// [`CoreError`] from the device.
    pub fn specimen(&self, slot: usize) -> Result<Option<V8Specimen>, CoreError> {
        let slots = self.config.config().population.maximum_count as usize;
        if slot >= slots {
            return Ok(None);
        }
        let (b, p) = (&self.buffers, &self.pipelines);
        self.owner.write_slice(b.view, VIEW_SLOT, &[slot as u32])?;
        self.owner.submit_batch(&[Kernel {
            pipeline: &p.fetch,
            bindings: &[
                b.cells.reads(),
                b.genomes.reads(),
                b.hidden.reads(),
                b.view.reads(),
                b.specimen.writes(),
            ],
            grid: cover(SPECIMEN_WORDS, &p.fetch),
        }])?;
        let mut words = [0; SPECIMEN_WORDS];
        self.owner.read_back(b.specimen, &mut words)?;
        let Some((body, rest)) = words.split_first_chunk::<CELL_WORDS>() else {
            return Ok(None);
        };
        let cell = V8Cell::from_words(body);
        let (genome, hidden) = rest.split_at(GENOME / 2);
        Ok(cell.alive().then(|| V8Specimen {
            slot,
            cell,
            genome: unpack(genome),
            hidden: unpack(hidden),
        }))
    }

    /// The slot of the organism nearest to `at` and no farther than `reach`
    /// grid cells, across the world's edges. The lower identity wins a tie.
    ///
    /// # Errors
    /// [`CoreError`] from the device.
    pub fn nearest(&self, at: [f32; 2], reach: f32) -> Result<Option<usize>, CoreError> {
        let size = [self.medium.width as f32, self.medium.height as f32];
        let apart = |cell: &V8Cell| {
            let [dx, dy] = [0, 1].map(|axis| {
                let d = (cell.pos[axis] - at[axis]).rem_euclid(size[axis]);
                d.min(size[axis] - d)
            });
            dx * dx + dy * dy
        };
        let cells = self.cells()?;
        Ok(cells
            .iter()
            .enumerate()
            .filter(|(_, cell)| cell.alive())
            .map(|(slot, cell)| (apart(cell), cell.id, slot))
            .filter(|(d, _, _)| *d <= reach * reach)
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            .map(|(_, _, slot)| slot))
    }

    /// Draw the world as `width x height` RGBA bytes: each organism is a disc
    /// of `v8.visual.cell_radius`, cut where a neighbour is nearer. From afar,
    /// where discs overlap too much to count, crowded places are brighter.
    ///
    /// # Errors
    /// [`CoreError`] for an empty or nonfinite view, or from the device.
    pub fn render(&mut self, view: &V8View) -> Result<Vec<u8>, CoreError> {
        let sound = view.width > 0
            && view.height > 0
            && view.scale > 0.0
            && [view.centre[0], view.centre[1], view.scale, view.exposure]
                .iter()
                .all(|v| v.is_finite());
        if !sound {
            return Err(CoreError::NumericalInvalid {
                quantity: "v8 view",
                detail: format!("{view:?}"),
            });
        }
        let pixels = view.width as usize * view.height as usize;
        let canvas = match self.canvas.take() {
            Some(canvas) if canvas.pixels == pixels => canvas,
            _ => Canvas {
                pixels,
                nearest: self.owner.zeroed_owned(pixels * 2)?,
                crowd: self.owner.zeroed_owned(self.medium.cells())?,
                rgba: self.owner.zeroed_owned(pixels)?,
            },
        };
        let nearest = canvas.nearest.buffer();
        let (crowd, rgba) = (canvas.crowd.buffer(), canvas.rgba.buffer());
        let words = [
            view.centre[0].to_bits(),
            view.centre[1].to_bits(),
            view.scale.to_bits(),
            (self.v8.visual.cell_radius as f32).to_bits(),
            view.exposure.to_bits(),
            view.width,
            view.height,
            0,
        ];
        let (b, p) = (&self.buffers, &self.pipelines);
        self.owner.write_slice(b.view, 0, &words)?;
        let slots = self.config.config().population.maximum_count as usize;
        self.owner.submit_batch(&[
            Kernel {
                pipeline: &p.clear,
                bindings: &[nearest.writes(), b.view.reads(), crowd.writes()],
                grid: cover(pixels.max(self.medium.cells()), &p.clear),
            },
            Kernel {
                pipeline: &p.splat,
                bindings: &[
                    b.cells.reads(),
                    nearest.writes(),
                    b.view.reads(),
                    crowd.writes(),
                ],
                grid: cover(slots, &p.splat),
            },
            Kernel {
                pipeline: &p.shade,
                bindings: &[
                    nearest.reads(),
                    b.cells.reads(),
                    b.tints.reads(),
                    b.view.reads(),
                    rgba.writes(),
                    crowd.reads(),
                    b.genomes.reads(),
                    b.hidden.reads(),
                ],
                grid: Grid::grid_2d(
                    view.width.div_ceil(8) as usize,
                    view.height.div_ceil(8) as usize,
                    8,
                    8,
                ),
            },
        ])?;
        let mut packed = vec![0; pixels];
        self.owner.read_back(rgba, &mut packed)?;
        self.canvas = Some(canvas);
        Ok(packed.iter().flat_map(|word| word.to_le_bytes()).collect())
    }
}
