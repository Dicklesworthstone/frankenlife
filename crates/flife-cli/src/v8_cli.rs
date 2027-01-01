//! `flife v8`: headless `field-ecology-v8` runs from a preset or a checkpoint,
//! with counts, pictures, a film and a sealed checkpoint; and a saved world with
//! some of its organisms taken out, to test what they caused, and its chambers
//! counted.
//!
//! Metal runs the world resident on the device; `--backend cpu` runs the
//! reference, which holds the same bits and also reports the energy residual.
//! Pictures are drawn between ticks and never change the world (`INV-09`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Instant;

use flife_backend_metal::v8::{V8MetalWorld, V8View};
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::{CoreError, RunConfig, Sha256Digest, V8Config, ValidatedConfig};
use flife_engine::v8_world::{V8State, V8World};
use flife_field::v8::V8Cell;
use fmn_codec::CompressionLevel;
use serde::Serialize;

use crate::experiment::{assign, parse_literal};

/// Schema of [`V8Report`].
pub const V8_REPORT_SCHEMA: &str = "frankenlife.v8.report.v1";

/// Organisms on one grid cell that count as a pile. An ordinary body holds one
/// or two to a cell, and a picture draws a pile of any size as one dot.
const PILE: u32 = 10;

/// What to run and what to keep of it.
#[derive(Debug, Clone, PartialEq)]
pub struct V8RunOptions {
    /// Ticks to advance.
    pub ticks: u64,
    /// Ticks between reports; 0 for only the last.
    pub report_every: u64,
    /// The world seed, when it replaces the preset's.
    pub seed: Option<u64>,
    /// `section.key=value` replacements of a preset's values.
    pub set: Vec<String>,
    /// Run the CPU reference instead of Metal.
    pub cpu: bool,
    /// Ticks between frames, the first before any tick; 0 for only the last.
    pub frame_every: u64,
    /// Directory that receives each frame as `t<tick>.png`.
    pub pictures: Option<PathBuf>,
    /// H.264 film of the frames.
    pub video: Option<PathBuf>,
    /// Film frames per second.
    pub fps: u32,
    /// Film quality; lower is better.
    pub crf: u32,
    /// Frame size in pixels.
    pub size: [u32; 2],
    /// Magnification over the whole world fitted to the frame.
    pub zoom: f32,
    /// Grid position at the frame's centre; the world's centre by default.
    pub centre: Option<[f32; 2]>,
    /// Brightness multiplier.
    pub exposure: f32,
    /// Checkpoint written after the last tick.
    pub checkpoint: Option<PathBuf>,
}

/// Counts at one tick. Births, spawns, deaths and refusals accumulate from the
/// start of this run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct V8Report {
    /// [`V8_REPORT_SCHEMA`].
    pub schema: &'static str,
    /// `metal` or `cpu`.
    pub backend: &'static str,
    /// Committed ticks.
    pub tick: u64,
    /// Live organisms.
    pub population: u64,
    /// The population ceiling.
    pub ceiling: u32,
    /// Newborns.
    pub births: u64,
    /// Random newcomers.
    pub spawned: u64,
    /// Deaths.
    pub deaths: u64,
    /// Divisions refused because the pool was full, an imposed limit rather
    /// than an ecological result.
    pub refused: u64,
    /// Founders and newcomers with living descendants, themselves included.
    pub lineages: usize,
    /// The largest lineage's share of the live organisms.
    pub largest_lineage_share: f64,
    /// Share of grid cells that hold no organism.
    pub empty_share: f64,
    /// Share of the live organisms that stand ten or more to a grid cell, where
    /// a picture shows one dot for all of them.
    pub piled_share: f64,
    /// Largest energy residual of any tick so far, as a share of the energy
    /// held. Only the reference measures it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_residual: Option<f64>,
    /// Ticks per wall second, pictures included.
    pub ticks_per_second: f64,
}

enum Engine {
    Metal(Box<V8MetalWorld>),
    Cpu {
        world: Box<V8World>,
        counts: [u64; 4],
        worst: f64,
    },
}

impl Engine {
    fn new(config: ValidatedConfig, state: Option<V8State>, cpu: bool) -> Result<Self, CoreError> {
        Ok(match (cpu, state) {
            (false, None) => Self::Metal(Box::new(V8MetalWorld::new(config)?)),
            (false, Some(state)) => {
                Self::Metal(Box::new(V8MetalWorld::from_state(config, &state)?))
            }
            (true, state) => Self::Cpu {
                world: Box::new(match state {
                    None => V8World::new(config)?,
                    Some(state) => V8World::from_state(config, state)?,
                }),
                counts: [0; 4],
                worst: 0.0,
            },
        })
    }

    fn run(&mut self, ticks: u64) -> Result<(), CoreError> {
        match self {
            Self::Metal(world) => world.run(ticks),
            Self::Cpu {
                world,
                counts,
                worst,
            } => {
                for _ in 0..ticks {
                    let s = world.step()?;
                    for (total, new) in counts
                        .iter_mut()
                        .zip([s.births, s.spawned, s.deaths, s.refused])
                    {
                        *total += new;
                    }
                    let held = s.field_energy + s.organism_energy;
                    if held > 0.0 {
                        *worst = worst.max(s.residual.abs() / held);
                    }
                }
                Ok(())
            }
        }
    }

    fn config(&self) -> &ValidatedConfig {
        match self {
            Self::Metal(world) => world.config(),
            Self::Cpu { world, .. } => world.config(),
        }
    }

    fn tick(&self) -> u64 {
        match self {
            Self::Metal(world) => world.tick(),
            Self::Cpu { world, .. } => world.state().tick,
        }
    }

    fn report(&self, seconds: f64, ticks: u64) -> Result<V8Report, CoreError> {
        let (backend, cells, [births, spawned, deaths, refused], worst_residual) = match self {
            Self::Metal(world) => {
                let c = world.counters()?;
                let counts = [c.births, c.spawned, c.deaths, c.refused];
                ("metal", world.cells()?, counts, None)
            }
            Self::Cpu {
                world,
                counts,
                worst,
            } => ("cpu", world.state().cells.clone(), *counts, Some(*worst)),
        };
        let world = &self.config().config().world;
        let [width, height] = [world.grid_width as usize, world.grid_height as usize];
        let mut lineages: HashMap<u64, u64> = HashMap::new();
        for cell in cells.iter().filter(|cell| cell.alive()) {
            *lineages.entry(cell.lineage).or_default() += 1;
        }
        let [empty_share, piled_share] = crowding(&cells, [width, height]);
        let population: u64 = lineages.values().sum();
        let largest = lineages.values().copied().max().unwrap_or(0);
        Ok(V8Report {
            schema: V8_REPORT_SCHEMA,
            backend,
            tick: self.tick(),
            population,
            ceiling: self.config().config().population.maximum_count,
            births,
            spawned,
            deaths,
            refused,
            lineages: lineages.len(),
            largest_lineage_share: largest as f64 / population.max(1) as f64,
            empty_share,
            piled_share,
            worst_residual,
            ticks_per_second: ticks as f64 / seconds.max(1.0e-9),
        })
    }
}

/// The share of grid cells without an organism, and the share of the organisms
/// on cells that hold [`PILE`] or more.
fn crowding(cells: &[V8Cell], [width, height]: [usize; 2]) -> [f64; 2] {
    let mut standing = vec![0_u32; width * height];
    for cell in cells.iter().filter(|cell| cell.alive()) {
        let [x, y] = cell.pos.map(|p| p as usize);
        standing[y.min(height - 1) * width + x.min(width - 1)] += 1;
    }
    let empty = standing.iter().filter(|&&count| count == 0).count();
    let sum = |least: u32| -> u64 {
        let counts = standing.iter().filter(|&&count| count >= least);
        counts.map(|&count| u64::from(count)).sum()
    };
    [
        empty as f64 / standing.len() as f64,
        sum(PILE) as f64 / sum(0).max(1) as f64,
    ]
}

/// The table of the added rule that `key` sets, opened if the preset has none,
/// and the value's name in it. Plain presets leave `[v8.range]` and
/// `[v8.pressure]` out, so `--set` would refuse their keys; reading the
/// configuration still refuses an unknown name, a missing value and a table
/// that the model does not have.
fn added_rule<'a>(
    table: &'a mut toml::Table,
    key: &'a str,
) -> Option<(&'a mut toml::Table, &'a str)> {
    let (rule, name) = key.strip_prefix("v8.")?.split_once('.')?;
    if !matches!(rule, "range" | "pressure") {
        return None;
    }
    let rule = table
        .get_mut("v8")?
        .as_table_mut()?
        .entry(rule)
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    Some((rule.as_table_mut()?, name))
}

/// The world `input` describes: a preset with `seed` and `set` applied, or a
/// checkpoint, which keeps the rules it was founded with.
///
/// # Errors
/// [`CoreError`] for an unreadable file, an unknown key, an invalid value, a
/// damaged checkpoint, or a checkpoint given a new seed or value.
pub fn load_v8(
    input: &Path,
    seed: Option<u64>,
    set: &[String],
) -> Result<(ValidatedConfig, Option<V8State>), CoreError> {
    let refuse = |detail: String| CoreError::StateConflict {
        operation: "open a v8 world",
        detail,
    };
    let bytes = std::fs::read(input).map_err(|error| CoreError::StorageFailed {
        operation: "open a v8 world",
        path: input.display().to_string(),
        reason: error.to_string(),
    })?;
    if V8State::is_checkpoint(&bytes) {
        if seed.is_some() || !set.is_empty() {
            return Err(refuse(
                "a checkpoint keeps its seed and rules; `--seed` and `--set` need a preset"
                    .to_owned(),
            ));
        }
        let (config, state) = V8State::decode(&bytes)?;
        return Ok((config, Some(state)));
    }
    let text = String::from_utf8(bytes).map_err(|_| {
        refuse(format!(
            "{} is not a preset or a checkpoint",
            input.display()
        ))
    })?;
    let mut table: toml::Table =
        toml::from_str(&text).map_err(|error| refuse(error.to_string().trim().to_owned()))?;
    for item in set {
        let (key, value) = item
            .split_once('=')
            .ok_or_else(|| refuse(format!("`--set {item}` is not `section.key=value`")))?;
        let (key, value) = (key.trim(), parse_literal(value.trim())?);
        match added_rule(&mut table, key) {
            Some((rule, name)) => _ = rule.insert(name.to_owned(), value),
            None => assign(&mut table, key, value)?,
        }
    }
    if let Some(seed) = seed {
        let seed = i64::try_from(seed).map_err(|_| CoreError::Overflow { quantity: "seed" })?;
        table.insert("seed".to_owned(), toml::Value::Integer(seed));
    }
    let config: RunConfig = toml::Value::Table(table)
        .try_into()
        .map_err(|error: toml::de::Error| refuse(error.to_string().trim().to_owned()))?;
    Ok((flife_core::validate(config)?, None))
}

/// Schema of [`V8Draw`].
pub const V8_DRAW_SCHEMA: &str = "frankenlife.v8.draw.v1";

/// World constants a search moves; those listed together move by one factor.
/// `true` marks a share of one, which moves in odds and so stays inside
/// `(0, 1)`. The founders' distribution never moves.
const SEARCHED: &[(&[&str], bool)] = &[
    (&["v8.light.amplitude"], false),
    (&["v8.field.decay_min", "v8.field.decay_max"], true),
    (&["v8.sensing.presence_floor"], false),
    (&["v8.uptake.absorb_fraction"], true),
    (&["v8.uptake.diet_breadth"], false),
    (&["v8.uptake.cooperative_half_saturation"], false),
    (&["v8.uptake.recycle_fraction"], true),
    (&["v8.uptake.aim_gain"], false),
    (&["v8.motion.push_strength"], false),
    (&["v8.motion.maximum_push"], false),
    (&["v8.motion.damping"], true),
    (&["v8.motion.noise"], false),
    (&["v8.life.upkeep"], false),
    (&["v8.life.write_fraction"], true),
    (&["v8.life.divide_minimum_energy"], false),
];

/// What a wide search moves as well: the lamps, how lives turn over and how
/// births mutate. Kept apart so that a narrow draw stays the same world.
const WIDE: &[(&[&str], bool)] = &[
    (&["v8.light.source_count"], false),
    (&["v8.light.source_radius"], false),
    (&["v8.light.source_speed"], false),
    (&["v8.cooldown_ticks"], false),
    (&["v8.spawns_per_tick"], false),
    (&["v8.field.diffusion_min"], false),
    (&["v8.sensing.half_presence"], false),
    (&["v8.sensing.gradient_gain"], false),
    (&["v8.motion.gate_coupling"], true),
    (&["v8.life.hazard"], true),
    (&["v8.life.bud_distance"], false),
    (&["v8.heredity.mutating_birth_probability"], true),
    (&["v8.heredity.chemistry_probability"], true),
    (&["v8.heredity.weight_probability"], true),
    (&["v8.heredity.mutation_std"], false),
];

/// Which worlds a search draws and what it keeps of them.
#[derive(Debug, Clone, PartialEq)]
pub struct V8SearchOptions {
    /// Draws to run. A draw depends only on its number and `draw_seed`, so a
    /// search continues by asking for later numbers.
    pub draws: std::ops::Range<u64>,
    /// Seed of the draws.
    pub draw_seed: u64,
    /// Largest factor a constant moves by, up or down (log-uniform).
    pub spread: f64,
    /// Chance that a constant moves at all; `1` moves every one.
    pub share: f64,
    /// Move the lamps, turnover and mutation as well.
    pub wide: bool,
    /// Also run each lamp-lit draw under even light of about the same mean.
    pub even_twin: bool,
    /// Receives `draws.ndjson` and one directory of pictures per world.
    pub out: PathBuf,
    /// How each world runs. `set` holds for every world; its film, picture
    /// directory and checkpoint are not used.
    pub run: V8RunOptions,
}

/// One world of a search, kept whatever became of it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct V8Draw {
    /// [`V8_DRAW_SCHEMA`].
    pub schema: &'static str,
    /// The draw's number.
    pub draw: u64,
    /// Seed of the draws.
    pub draw_seed: u64,
    /// `uniform` or `patches`.
    pub light: String,
    /// The world's own seed.
    pub world_seed: u64,
    /// The preset's values this world replaced, as `flife v8 run --set` takes
    /// them.
    pub set: Vec<String>,
    /// Counts after the last tick.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report: Option<V8Report>,
    /// The numerical fault that stopped it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fault: Option<String>,
    /// Where its pictures are.
    pub pictures: PathBuf,
}

/// One drawn world.
#[derive(Debug)]
struct Drawn {
    world_seed: u64,
    set: Vec<String>,
    /// The amplitude under the preset's own lamps, before a change of their
    /// number or size was paid for.
    amplitude: f64,
}

/// The world seed and constants of draw `draw` around `base`.
fn draw_world(base: &V8Config, draw: u64, options: &V8SearchOptions) -> Result<Drawn, CoreError> {
    // Not a draw of any world: a generator of its own under the search's seed.
    let rng = SemanticRng::new(options.draw_seed);
    let word = |ordinal| {
        Ok::<_, CoreError>(rng.word0(Address {
            stream: Stream::Founders,
            entity: draw,
            ordinal,
            lane: Lane::new(0, LaneKind::Attempt, 0)?,
            draw: 0,
        }))
    };
    let numbers = base.numbers();
    let light = &base.light;
    // Whole numbers, with the largest each may be.
    let counts = [
        ("v8.light.source_count", light.source_count, 1024),
        ("v8.cooldown_ticks", base.cooldown_ticks, u32::MAX),
        ("v8.spawns_per_tick", base.spawns_per_tick, 4096),
    ];
    let mut set = Vec::new();
    let mut amplitude = light.amplitude;
    let (mut lamps, mut radius) = (light.source_count, light.source_radius);
    let wide: &[_] = if options.wide { WIDE } else { &[] };
    for (row, (keys, share)) in (1..).zip(SEARCHED.iter().chain(wide)) {
        // Drawn from ordinals of its own, so the share never changes a factor.
        if options.share < 1.0 && half_open_unit(word(1000 + row)?) >= options.share {
            continue;
        }
        let factor = options.spread.powf(2.0 * half_open_unit(word(row)?) - 1.0);
        for key in *keys {
            if light.mode != "patches" && key.starts_with("v8.light.source_") {
                continue;
            }
            if let Some((_, count, most)) = counts.iter().find(|(name, ..)| name == key) {
                // A count switched off stays off; any other keeps at least one.
                let moved = (f64::from(*count) * factor).round() as u32;
                let moved = moved.clamp((*count).min(1), *most);
                if *key == "v8.light.source_count" {
                    lamps = moved;
                }
                set.push(format!("{key}={moved}"));
                continue;
            }
            let value = numbers
                .iter()
                .find(|n| {
                    key.strip_prefix(n.section)
                        .and_then(|k| k.strip_prefix('.'))
                        == Some(n.key)
                })
                .ok_or_else(|| CoreError::NumericalInvalid {
                    quantity: "v8 search constant",
                    detail: (*key).to_owned(),
                })?
                .value;
            let moved = if *share && value < 1.0 {
                let odds = value / (1.0 - value) * factor;
                odds / (1.0 + odds)
            } else if *share {
                (value * factor).min(1.0)
            } else if *key == "v8.field.diffusion_min" {
                (value * factor).min(base.field.diffusion_max)
            } else {
                value * factor
            };
            match *key {
                "v8.light.amplitude" => amplitude = moved,
                "v8.light.source_radius" => radius = moved,
                _ => {}
            }
            set.push(format!("{key}={moved:?}"));
        }
    }
    // More or wider lamps are each dimmer: only the amplitude row changes how
    // much light a world gets, so no draw looks better just by being brighter.
    let cover =
        f64::from(lamps) / f64::from(light.source_count) * (radius / light.source_radius).powi(2);
    if light.mode == "patches" && cover != 1.0 {
        set.retain(|item| !item.starts_with("v8.light.amplitude="));
        set.push(format!("v8.light.amplitude={:?}", amplitude / cover));
    }
    Ok(Drawn {
        world_seed: word(0)? >> 33,
        set,
        amplitude,
    })
}

/// Run worlds whose constants are drawn around a preset's and record every one
/// of them, dead worlds included. A search picks between worlds and never
/// reaches into one: nothing here scores a picture or steers a population.
///
/// With `even_twin`, a preset lit by patches also runs each draw under even
/// light of about the same mean, because a light's edge can draw an outline no
/// organism made.
///
/// # Errors
/// [`CoreError`] for a checkpoint, an invalid preset or spread, a missing
/// backend, or a file that could not be written. A numerical fault is recorded
/// and the search goes on.
pub fn search_v8(
    input: &Path,
    options: &V8SearchOptions,
    mut on_draw: impl FnMut(&V8Draw),
) -> Result<(), CoreError> {
    let refuse = |detail: &str| CoreError::StateConflict {
        operation: "search v8 worlds",
        detail: detail.to_owned(),
    };
    let (config, state) = load_v8(input, options.run.seed, &options.run.set)?;
    if state.is_some() {
        return Err(refuse(
            "a checkpoint keeps its rules; a search needs a preset",
        ));
    }
    if !(options.spread.is_finite() && options.spread >= 1.0) {
        return Err(refuse("`--spread` must be a finite factor of at least 1"));
    }
    if !(options.share > 0.0 && options.share <= 1.0) {
        return Err(refuse("`--share` must be above 0 and at most 1"));
    }
    let run = config.config();
    let base = run
        .v8
        .as_ref()
        .ok_or_else(|| refuse("the preset has no [v8] table"))?;
    // Mean of exp(-d^2 / r^2) over the world, for radii drawn evenly from 0.5
    // to 1.5 of `source_radius`; saturation is ignored.
    let light = &base.light;
    let mean = f64::from(light.source_count) / f64::from(light.lit_channels)
        * std::f64::consts::PI
        * light.source_radius.powi(2)
        * (13.0 / 12.0);
    let path = options.out.join("draws.ndjson");
    let store = |error: std::io::Error| CoreError::StorageFailed {
        operation: "record a v8 draw",
        path: path.display().to_string(),
        reason: error.to_string(),
    };
    std::fs::create_dir_all(&options.out).map_err(store)?;
    let mut records = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(store)?;
    for draw in options.draws.clone() {
        let Drawn {
            world_seed,
            set: drawn,
            amplitude,
        } = draw_world(base, draw, options)?;
        let mut worlds = vec![(light.mode.clone(), Vec::new())];
        if light.mode == "patches" && options.even_twin {
            worlds.push((
                "uniform".to_owned(),
                vec![
                    "v8.light.mode=\"uniform\"".to_owned(),
                    format!("v8.light.amplitude={:?}", amplitude * mean),
                ],
            ));
        }
        for (mode, extra) in worlds {
            let pictures = options.out.join(format!("d{draw:04}-{mode}"));
            let set: Vec<String> = [&options.run.set[..], &drawn[..], &extra[..]].concat();
            let world = V8RunOptions {
                seed: Some(world_seed),
                set: set.clone(),
                pictures: Some(pictures.clone()),
                video: None,
                checkpoint: None,
                report_every: 0,
                ..options.run.clone()
            };
            let (report, fault) = match run_v8(input, &world, |_| {}) {
                Ok(report) => (Some(report), None),
                Err(fault @ CoreError::NumericalInvalid { .. }) => (None, Some(fault.to_string())),
                Err(error) => return Err(error),
            };
            let record = V8Draw {
                schema: V8_DRAW_SCHEMA,
                draw,
                draw_seed: options.draw_seed,
                light: mode,
                world_seed,
                set,
                report,
                fault,
                pictures,
            };
            let line = serde_json::to_string(&record).map_err(|e| store(e.into()))?;
            writeln!(records, "{line}").map_err(store)?;
            on_draw(&record);
        }
    }
    Ok(())
}

/// An `ffmpeg` that encodes the RGBA frames written to it.
struct Film(Child);

impl Film {
    fn open(path: &Path, options: &V8RunOptions) -> Result<Self, CoreError> {
        let [width, height] = options.size;
        crate::preflight_video_encode(options.fps, width, height)?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|error| film_error(&error.to_string()))?;
        }
        Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-f", "rawvideo"])
            .args(["-pix_fmt", "rgba", "-s", &format!("{width}x{height}")])
            .args(["-r", &options.fps.to_string(), "-i", "-"])
            .args(["-vf", crate::SRGB_TO_BT709_VF])
            .args(["-c:v", "libx264", "-preset", "medium"])
            .args(["-crf", &options.crf.to_string(), "-pix_fmt", "yuv420p"])
            .args(["-movflags", "+faststart"])
            .arg(path)
            .stdin(Stdio::piped())
            .spawn()
            .map(Self)
            .map_err(|error| film_error(&error.to_string()))
    }

    fn frame(&mut self, rgba: &[u8]) -> Result<(), CoreError> {
        self.0
            .stdin
            .as_mut()
            .ok_or_else(|| film_error("the encoder's input is closed"))?
            .write_all(rgba)
            .map_err(|error| film_error(&error.to_string()))
    }

    fn close(mut self) -> Result<(), CoreError> {
        drop(self.0.stdin.take());
        let status = self
            .0
            .wait()
            .map_err(|error| film_error(&error.to_string()))?;
        if status.success() {
            Ok(())
        } else {
            Err(film_error(&format!("ffmpeg ended with {status}")))
        }
    }
}

impl Drop for Film {
    fn drop(&mut self) {
        // After `close` the encoder has ended and both calls do nothing.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn film_error(detail: &str) -> CoreError {
    CoreError::StateConflict {
        operation: "encode a v8 film",
        detail: detail.to_owned(),
    }
}

/// Ticks from `done` to the next multiple of `every`, or `left` if sooner.
fn until_next(done: u64, every: u64, left: u64) -> u64 {
    if every == 0 {
        left
    } else {
        left.min(every - done % every)
    }
}

/// Run `input` as `options` say, reporting along the way. Returns the last
/// report.
///
/// # Errors
/// [`CoreError`] for an invalid preset, a damaged checkpoint, a backend this
/// host lacks, or a frame, film or checkpoint that could not be written.
pub fn run_v8(
    input: &Path,
    options: &V8RunOptions,
    mut on_report: impl FnMut(&V8Report),
) -> Result<V8Report, CoreError> {
    let draws = options.pictures.is_some() || options.video.is_some();
    if draws && options.cpu {
        return Err(CoreError::MissingCapability {
            capability: "v8 pictures on the CPU reference; use the Metal backend".to_owned(),
        });
    }
    let (config, state) = load_v8(input, options.seed, &options.set)?;
    let grid = [
        config.config().world.grid_width as f32,
        config.config().world.grid_height as f32,
    ];
    let [width, height] = options.size;
    let view = V8View {
        width,
        height,
        centre: options.centre.unwrap_or([grid[0] * 0.5, grid[1] * 0.5]),
        scale: (width as f32 / grid[0]).min(height as f32 / grid[1]) * options.zoom,
        exposure: options.exposure,
    };
    let mut engine = Engine::new(config, state, options.cpu)?;
    let mut film = options
        .video
        .as_deref()
        .map(|path| Film::open(path, options))
        .transpose()?;
    let start = Instant::now();
    let mut done = 0;
    loop {
        let last = done == options.ticks;
        if draws
            && (last || (options.frame_every > 0 && done.is_multiple_of(options.frame_every)))
            && let Engine::Metal(world) = &mut engine
        {
            let rgba = world.render(&view)?;
            if let Some(film) = &mut film {
                film.frame(&rgba)?;
            }
            if let Some(directory) = &options.pictures {
                let png =
                    fmn_codec::png::encode_rgba8(width, height, &rgba, CompressionLevel::Fast);
                let path = directory.join(format!("t{:07}.png", world.tick()));
                crate::write_bytes_atomic(&path, "write a v8 picture", &png)?;
            }
        }
        if last {
            break;
        }
        let left = options.ticks - done;
        let step = until_next(done, options.report_every, left).min(if draws {
            until_next(done, options.frame_every, left)
        } else {
            left
        });
        engine.run(step)?;
        done += step;
        if options.report_every > 0
            && done.is_multiple_of(options.report_every)
            && done < options.ticks
        {
            on_report(&engine.report(start.elapsed().as_secs_f64(), done)?);
        }
    }
    let report = engine.report(start.elapsed().as_secs_f64(), done)?;
    if let Some(film) = film {
        film.close()?;
    }
    if let Some(path) = &options.checkpoint {
        let bytes = match &engine {
            Engine::Metal(world) => world.state()?.encode(world.config()),
            Engine::Cpu { world, .. } => world.state().encode(world.config()),
        };
        crate::write_bytes_atomic(path, "write a v8 checkpoint", &bytes)?;
    }
    on_report(&report);
    Ok(report)
}

/// Schema of [`V8Family`].
pub const V8_FAMILY_SCHEMA: &str = "frankenlife.v8.family.v1";
/// Schema of [`V8Knockout`].
pub const V8_KNOCKOUT_SCHEMA: &str = "frankenlife.v8.knockout.v1";
/// Schema of [`V8Chambers`].
pub const V8_CHAMBERS_SCHEMA: &str = "frankenlife.v8.chambers.v1";

/// How far a member's presence spreads towards a wall: a Gaussian of 1.5 grid
/// cells along each axis, by distance, cut at 6 cells and summing to 1.
const WALL_BLUR: [f64; 7] = [
    0.265_964_257_161_070_9,
    0.212_967_528_547_853_97,
    0.109_341_174_954_530_48,
    0.035_994_348_073_708_826,
    0.007_597_402_196_596_928_5,
    0.001_028_196_578_138_908_8,
    8.922_106_863_539_23e-5,
];
/// Members counted on one cell at most, so that a pile is no wall by itself.
const WALL_MEMBERS: u32 = 3;
/// Blurred members per cell above which a cell is wall.
const WALL: f64 = 0.05;
/// Areas of a chamber, in grid cells.
const CHAMBER: std::ops::RangeInclusive<usize> = 40..=6000;

/// A disc of the wrapped world.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V8Region {
    /// Its centre, in grid cells.
    pub centre: [f32; 2],
    /// Its radius, in grid cells.
    pub radius: f32,
}

impl V8Region {
    fn holds(&self, cell: &V8Cell, grid: [f32; 2]) -> bool {
        let [x, y] = [0, 1].map(|axis| {
            let apart = (cell.pos[axis] - self.centre[axis]).rem_euclid(grid[axis]);
            apart.min(grid[axis] - apart)
        });
        x * x + y * y <= self.radius * self.radius
    }
}

/// The living descendants of one founder or newcomer.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct V8Family {
    /// [`V8_FAMILY_SCHEMA`].
    pub schema: &'static str,
    /// The saved world's committed ticks.
    pub tick: u64,
    /// The first ancestor's identity, which names the family.
    pub lineage: u64,
    /// Living members inside the region, or anywhere when none was given.
    pub organisms: u64,
    /// Their share of all organisms there.
    pub share: f64,
    /// Energy they hold.
    pub energy: f64,
    /// Living members in the whole world.
    pub in_world: u64,
}

/// Which organisms a knockout takes out.
#[derive(Debug, Clone, PartialEq)]
pub struct V8KnockoutOptions {
    /// Families by [`V8Family::lineage`].
    pub lineages: Vec<u64>,
    /// Instead take as many *other* organisms, picked by hashing this number
    /// with each identity: the comparison that shows whether it mattered who
    /// left or only how many.
    pub control: Option<u64>,
    /// Touch only organisms in here.
    pub region: Option<V8Region>,
    /// Receives the changed world.
    pub out: PathBuf,
}

/// What a knockout did.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct V8Knockout {
    /// [`V8_KNOCKOUT_SCHEMA`].
    pub schema: &'static str,
    /// The saved world's committed ticks.
    pub tick: u64,
    /// The families named.
    pub lineages: Vec<u64>,
    /// The control's number, when others left in their place.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub control: Option<u64>,
    /// Organisms taken out.
    pub removed: u64,
    /// Energy that left the world with them.
    pub energy_removed: f64,
    /// Organisms left.
    pub population: usize,
    /// State digest of the world as saved.
    pub from: String,
    /// State digest of the world written.
    pub digest: String,
}

/// A saved world and its grid, with `region` checked.
fn open_saved(
    input: &Path,
    region: Option<V8Region>,
    operation: &'static str,
) -> Result<(ValidatedConfig, V8State, [f32; 2]), CoreError> {
    let refuse = |detail: String| CoreError::StateConflict { operation, detail };
    let (config, state) = load_v8(input, None, &[])?;
    let state = state.ok_or_else(|| {
        refuse(format!(
            "{} is a preset, not a saved world",
            input.display()
        ))
    })?;
    if region.is_some_and(|region| {
        !region.centre.iter().all(|x| x.is_finite())
            || !region.radius.is_finite()
            || region.radius <= 0.0
    }) {
        return Err(refuse(
            "the region needs a finite centre and a positive radius".to_owned(),
        ));
    }
    let world = &config.config().world;
    let grid = [world.grid_width as f32, world.grid_height as f32];
    Ok((config, state, grid))
}

/// Report the `limit` largest families of the saved world `input`, largest
/// first, counted inside `region`.
///
/// # Errors
/// [`CoreError`] for an unreadable or damaged checkpoint, a preset, or a region
/// without a finite centre and a positive radius.
pub fn families_v8(
    input: &Path,
    region: Option<V8Region>,
    limit: usize,
    mut on_family: impl FnMut(&V8Family),
) -> Result<(), CoreError> {
    let (_, state, grid) = open_saved(input, region, "list v8 families")?;
    let mut families: BTreeMap<u64, (u64, f64, u64)> = BTreeMap::new();
    for cell in state.cells.iter().filter(|cell| cell.alive()) {
        let family = families.entry(cell.lineage).or_default();
        family.2 += 1;
        if region.is_none_or(|region| region.holds(cell, grid)) {
            family.0 += 1;
            family.1 += f64::from(cell.energy);
        }
    }
    let total: u64 = families.values().map(|family| family.0).sum();
    let mut families: Vec<_> = families.into_iter().filter(|(_, f)| f.0 > 0).collect();
    // The sort is stable, so families of one size stay in order of identity.
    families.sort_by_key(|(_, family)| std::cmp::Reverse(family.0));
    for (lineage, (organisms, energy, in_world)) in families.into_iter().take(limit) {
        on_family(&V8Family {
            schema: V8_FAMILY_SCHEMA,
            tick: state.tick,
            lineage,
            organisms,
            share: organisms as f64 / total as f64,
            energy,
            in_world,
        });
    }
    Ok(())
}

/// Write a copy of the saved world `input` without the organisms `options`
/// names. Everything else, the field included, stays as it was, so running both
/// worlds on shows what those organisms caused.
///
/// # Errors
/// [`CoreError`] for an unreadable or damaged checkpoint, a preset, families
/// with no living member there, too few others for a control, or an output that
/// is the input or cannot be written.
pub fn knockout_v8(input: &Path, options: &V8KnockoutOptions) -> Result<V8Knockout, CoreError> {
    const OPERATION: &str = "take organisms out of a v8 world";
    let refuse = |detail: &str| CoreError::StateConflict {
        operation: OPERATION,
        detail: detail.to_owned(),
    };
    if let (Ok(from), Ok(to)) = (input.canonicalize(), options.out.canonicalize())
        && from == to
    {
        return Err(refuse("the changed world needs a file of its own"));
    }
    let (config, mut state, grid) = open_saved(input, options.region, OPERATION)?;
    let from = state.digest();
    let (named, others): (Vec<&V8Cell>, Vec<&V8Cell>) = state
        .cells
        .iter()
        .filter(|cell| cell.alive())
        .filter(|cell| options.region.is_none_or(|region| region.holds(cell, grid)))
        .partition(|cell| options.lineages.contains(&cell.lineage));
    if named.is_empty() {
        return Err(refuse("no living organism there belongs to those families"));
    }
    let doomed: BTreeSet<u64> = match options.control {
        None => named.iter().map(|cell| cell.id).collect(),
        Some(control) => {
            if others.len() < named.len() {
                return Err(refuse("too few other organisms there for a control"));
            }
            let mut ranked: Vec<_> = others
                .iter()
                .map(|cell| {
                    let key = [control.to_le_bytes(), cell.id.to_le_bytes()].concat();
                    (Sha256Digest::of(&key), cell.id)
                })
                .collect();
            ranked.sort_unstable();
            ranked.truncate(named.len());
            ranked.into_iter().map(|(_, id)| id).collect()
        }
    };
    let (removed, energy_removed) = state.remove(|cell| doomed.contains(&cell.id));
    crate::write_bytes_atomic(
        &options.out,
        "write a v8 checkpoint",
        &state.encode(&config),
    )?;
    Ok(V8Knockout {
        schema: V8_KNOCKOUT_SCHEMA,
        tick: state.tick,
        lineages: options.lineages.clone(),
        control: options.control,
        removed,
        energy_removed,
        population: state.population(),
        from: from.to_hex(),
        digest: state.digest().to_hex(),
    })
}

/// The chambers that the crowd of some families walls off.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct V8Chambers {
    /// [`V8_CHAMBERS_SCHEMA`].
    pub schema: &'static str,
    /// The saved world's committed ticks.
    pub tick: u64,
    /// The families whose crowd is the wall.
    pub lineages: Vec<u64>,
    /// Their living members.
    pub organisms: u64,
    /// Chambers found.
    pub chambers: usize,
    /// Each one's area in grid cells, largest first.
    pub cells: Vec<usize>,
}

/// Count the chambers that the families `lineages` wall off in the saved world
/// `input`: regions of 40 to 6,000 cells that are not wall, joined edge to edge
/// on the torus, the largest region of all being the outside. A pinhole in a
/// broad body counts as well as a room between thin walls, so look at a picture
/// too.
///
/// # Errors
/// [`CoreError`] for an unreadable or damaged checkpoint, a preset, or families
/// with no living member.
pub fn chambers_v8(input: &Path, lineages: &[u64]) -> Result<V8Chambers, CoreError> {
    const OPERATION: &str = "count chambers in a v8 world";
    let (config, state, _) = open_saved(input, None, OPERATION)?;
    let world = &config.config().world;
    let grid = [world.grid_width, world.grid_height].map(|side| side as usize);
    let mut members = vec![0_u32; grid[0] * grid[1]];
    let mut organisms = 0;
    for cell in state
        .cells
        .iter()
        .filter(|cell| cell.alive() && lineages.contains(&cell.lineage))
    {
        let [x, y] = [0, 1].map(|axis| {
            // The remainder can round up to the side itself.
            f64::from(cell.pos[axis]).rem_euclid(grid[axis] as f64) as usize % grid[axis]
        });
        members[y * grid[0] + x] += 1;
        organisms += 1;
    }
    if organisms == 0 {
        return Err(CoreError::StateConflict {
            operation: OPERATION,
            detail: "no living organism belongs to those families".to_owned(),
        });
    }
    let cells = walled_off(&members, grid);
    Ok(V8Chambers {
        schema: V8_CHAMBERS_SCHEMA,
        tick: state.tick,
        lineages: lineages.to_vec(),
        organisms,
        chambers: cells.len(),
        cells,
    })
}

/// The areas of the chambers in a torus with `members` organisms per cell, row
/// by row, largest first.
fn walled_off(members: &[u32], [width, height]: [usize; 2]) -> Vec<usize> {
    // The cells `d` to the right of, left of, below and above a cell.
    let around = |cell: usize, d: usize| {
        let (x, y) = (cell % width, cell / width);
        [
            y * width + (x + d) % width,
            y * width + (x + width - d % width) % width,
            (y + d) % height * width + x,
            (y + height - d % height) % height * width + x,
        ]
    };
    let blurred = |from: &[f64], axis: usize| -> Vec<f64> {
        (0..from.len())
            .map(|cell| {
                (1..WALL_BLUR.len()).fold(WALL_BLUR[0] * from[cell], |sum, d| {
                    let near = around(cell, d);
                    sum + WALL_BLUR[d] * (from[near[2 * axis]] + from[near[2 * axis + 1]])
                })
            })
            .collect()
    };
    let crowd: Vec<f64> = members
        .iter()
        .map(|&n| f64::from(n.min(WALL_MEMBERS)))
        .collect();
    let mut open: Vec<bool> = blurred(&blurred(&crowd, 1), 0)
        .into_iter()
        .map(|crowd| crowd <= WALL)
        .collect();
    let mut regions = Vec::new();
    let mut reached = Vec::new();
    for first in 0..open.len() {
        if !std::mem::take(&mut open[first]) {
            continue;
        }
        reached.push(first);
        let mut area = 0;
        while let Some(cell) = reached.pop() {
            area += 1;
            for next in around(cell, 1) {
                if std::mem::take(&mut open[next]) {
                    reached.push(next);
                }
            }
        }
        regions.push(area);
    }
    regions.sort_unstable_by_key(|&area| std::cmp::Reverse(area));
    regions
        .into_iter()
        .skip(1)
        .filter(|area| CHAMBER.contains(area))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chamber_is_a_closed_room_of_some_size() {
        const GRID: [usize; 2] = [64, 80];
        let mut members = vec![0; GRID[0] * GRID[1]];
        let mut wall = |corner: [usize; 2], side: usize, count: u32, gap: bool| {
            for t in 0..=side {
                for (x, y) in [(t, 0), (t, side), (0, t), (side, t)] {
                    let open = gap && x == side && (6..13).contains(&y);
                    let (x, y) = ((corner[0] + x) % GRID[0], (corner[1] + y) % GRID[1]);
                    members[y * GRID[0] + x] = if open { 0 } else { count };
                }
            }
        };
        // One member a cell makes a wall that reaches 2 cells to either side. This
        // room, across both edges of the world, is 17 cells wide inside its line:
        // 13 x 13 are left, less the corners, where two walls add up.
        wall([56, 72], 18, 1, false);
        // The same with a gap in one side is part of the outside.
        wall([20, 20], 18, 1, true);
        // 7 cells wide inside: too small.
        wall([44, 24], 8, 1, false);
        // Five a cell count as three, whose wall reaches 3 cells: 9 x 9 of 15 x 15.
        wall([20, 48], 16, 5, false);
        assert_eq!(walled_off(&members, GRID), [13 * 13 - 4, 9 * 9]);
        assert!(walled_off(&vec![0; 64 * 80], GRID).is_empty());
        assert!(walled_off(&vec![1; 64 * 80], GRID).is_empty());
    }

    #[test]
    fn a_pile_is_ten_organisms_or_more_on_one_cell() {
        let at = |count: usize, x: f32, y: f32| {
            let cell = V8Cell {
                pos: [x, y],
                id: 1,
                ..V8Cell::default()
            };
            vec![cell; count]
        };
        // 8 x 4 cells: ten share one, nine another, and one stands in the far
        // corner. Slots without an organism count for nothing.
        let mut cells = [at(10, 2.0, 1.5), at(9, 3.0, 1.0), at(1, 7.9, 3.9)].concat();
        cells.extend(vec![V8Cell::default(); 12]);
        assert_eq!(crowding(&cells, [8, 4]), [29.0 / 32.0, 10.0 / 20.0]);
        assert_eq!(crowding(&at(9, 0.0, 0.0), [8, 4]), [31.0 / 32.0, 0.0]);
        assert_eq!(crowding(&[], [8, 4]), [1.0, 0.0]);
    }

    #[test]
    fn a_region_reaches_across_the_edges_of_the_world() {
        let region = V8Region {
            centre: [1.0, 126.0],
            radius: 5.0,
        };
        for (pos, held) in [
            ([1.0, 126.0], true),
            // 4 cells to the left and 3 down, each across an edge.
            ([61.0, 1.0], true),
            ([60.0, 1.0], false),
            ([6.0, 126.0], true),
            ([33.0, 126.0], false),
            ([1.0, 62.0], false),
        ] {
            let cell = V8Cell {
                pos,
                ..V8Cell::default()
            };
            assert_eq!(region.holds(&cell, [64.0, 128.0]), held, "{pos:?}");
        }
    }

    fn preset(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../presets")
            .join(name)
    }

    fn constants(name: &str) -> V8Config {
        let (config, _) = load_v8(&preset(name), None, &[]).expect("preset");
        config.config().v8.clone().expect("[v8]")
    }

    fn search(spread: f64, share: f64, wide: bool) -> V8SearchOptions {
        V8SearchOptions {
            draws: 0..1,
            draw_seed: 1,
            spread,
            share,
            wide,
            even_twin: false,
            out: PathBuf::new(),
            run: V8RunOptions {
                ticks: 0,
                report_every: 0,
                seed: None,
                set: Vec::new(),
                cpu: true,
                frame_every: 0,
                pictures: None,
                video: None,
                fps: 30,
                crf: 18,
                size: [64, 64],
                zoom: 1.0,
                centre: None,
                exposure: 1.0,
                checkpoint: None,
            },
        }
    }

    fn values(set: &[String]) -> HashMap<&str, f64> {
        set.iter()
            .map(|item| item.split_once('=').expect("key=value"))
            .map(|(key, value)| (key, value.parse().expect("number")))
            .collect()
    }

    fn close(a: f64, b: f64) -> bool {
        (a / b - 1.0).abs() < 1.0e-12
    }

    /// Draw 0 of `flife v8 search presets/foam-uniform-v8.toml`, copied from
    /// the record that the build of 2026-12-23, before `--wide`, wrote on Metal.
    /// `base` holds that preset's constants at the time (commit 0e1642d); they
    /// changed later that day.
    #[test]
    fn a_narrow_draw_is_the_world_it_was_before_wide_searches() {
        let base = [
            "v8.light.amplitude=0.00516145",
            "v8.field.decay_min=0.000217517",
            "v8.field.decay_max=0.00516367",
            "v8.sensing.presence_floor=0.153361",
            "v8.uptake.absorb_fraction=0.229783",
            "v8.uptake.diet_breadth=1.91033",
            "v8.uptake.cooperative_half_saturation=0.4",
            "v8.uptake.recycle_fraction=0.987669",
            "v8.uptake.aim_gain=31.7498",
            "v8.motion.push_strength=1.32113",
            "v8.motion.maximum_push=0.110477",
            "v8.motion.damping=0.562447",
            "v8.motion.noise=0.0111951",
            "v8.life.upkeep=0.0387162",
            "v8.life.write_fraction=0.054869",
            "v8.life.divide_minimum_energy=1.33497",
        ]
        .map(str::to_owned);
        let recorded = [
            "v8.light.amplitude=0.003386538362499934",
            "v8.field.decay_min=0.00030296128981731194",
            "v8.field.decay_max=0.0071780957477036965",
            "v8.sensing.presence_floor=0.17160640957856085",
            "v8.uptake.absorb_fraction=0.3071919534030303",
            "v8.uptake.diet_breadth=1.2408820435453471",
            "v8.uptake.cooperative_half_saturation=0.598961495284989",
            "v8.uptake.recycle_fraction=0.9936683348319291",
            "v8.uptake.aim_gain=24.2247698313798",
            "v8.motion.push_strength=2.3926461871042757",
            "v8.motion.maximum_push=0.09813082987903271",
            "v8.motion.damping=0.5698836673915365",
            "v8.motion.noise=0.0068105351621307155",
            "v8.life.upkeep=0.03236804649826063",
            "v8.life.write_fraction=0.0652064769276193",
            "v8.life.divide_minimum_energy=1.0510677554581767",
        ]
        .map(str::to_owned);
        let (config, _) = load_v8(&preset("foam-uniform-v8.toml"), None, &base).expect("preset");
        let base = config.config().v8.clone().expect("[v8]");
        let drawn = draw_world(&base, 0, &search(2.0, 1.0, false)).expect("draws");
        assert_eq!(drawn.world_seed, 1_867_655_681);
        assert_eq!(drawn.set.len(), recorded.len());
        for (now, then) in drawn.set.iter().zip(&recorded) {
            let (key, value) = now.split_once('=').expect("key=value");
            let (old_key, old) = then.split_once('=').expect("key=value");
            assert_eq!(key, old_key);
            assert!(
                close(value.parse().expect("f64"), old.parse().expect("f64")),
                "{now} was {then}"
            );
        }
    }

    #[test]
    fn set_switches_on_a_rule_the_preset_leaves_out() {
        let open = |set: &[&str]| {
            let set: Vec<String> = set.iter().map(|&item| item.to_owned()).collect();
            load_v8(&preset("anatomy-lamps-v8.toml"), None, &set)
        };
        let range = [
            "model=\"field-ecology-v8-range\"",
            "v8.range.maximum_range=24.0",
            "v8.range.far_strength=0.3",
            "v8.range.range_cost=2.5e-6",
        ];
        let (config, _) = open(&range).expect("the far sense");
        let far = config.config().v8.as_ref().and_then(|v8| v8.range.as_ref());
        assert_eq!(
            far.expect("[v8.range]").maximum_range.to_bits(),
            24.0_f64.to_bits()
        );
        open(&[
            "model=\"field-ecology-v8-pressure\"",
            "v8.pressure.rest_density=20.0",
            "v8.pressure.pressure_strength=4.0",
        ])
        .expect("pressure in crowds");

        // A missing value, a misspelt name, another model's table, a key that is
        // no value and an unknown table are all refused.
        assert!(open(&range[..3]).is_err());
        assert!(open(&[&range[..], &["v8.range.far_strenght=0.3"]].concat()).is_err());
        assert!(open(&range[1..]).is_err());
        assert!(open(&[&range[..], &["v8.range.range_cost.x=1.0"]].concat()).is_err());
        assert!(open(&["v8.ranges.maximum_range=24.0"]).is_err());
    }

    #[test]
    fn a_wide_draw_adds_to_the_narrow_one_and_keeps_the_light() {
        let base = constants("mosaic-lamps-v8.toml");
        let glow = |lamps: f64, radius: f64, amplitude: f64| lamps * radius.powi(2) * amplitude;
        for draw in 0..100 {
            let narrow = draw_world(&base, draw, &search(4.0, 1.0, false)).expect("draws");
            let wide = draw_world(&base, draw, &search(4.0, 1.0, true)).expect("draws");
            assert_eq!(narrow.world_seed, wide.world_seed);
            assert_eq!(wide.set.len(), narrow.set.len() + WIDE.len());
            let (few, many) = (values(&narrow.set), values(&wide.set));
            for (key, value) in &few {
                assert!(*key == "v8.light.amplitude" || many[key] == *value, "{key}");
            }
            // The light a world gets moves only as the narrow draw moves it.
            assert!(close(
                glow(
                    many["v8.light.source_count"],
                    many["v8.light.source_radius"],
                    many["v8.light.amplitude"],
                ),
                glow(
                    f64::from(base.light.source_count),
                    base.light.source_radius,
                    few["v8.light.amplitude"],
                ),
            ));
            assert_eq!(wide.amplitude, few["v8.light.amplitude"]);
            load_v8(
                &preset("mosaic-lamps-v8.toml"),
                Some(wide.world_seed),
                &wide.set,
            )
            .expect("every drawn world is a valid one");
        }
    }

    #[test]
    fn a_share_moves_that_part_of_the_constants_and_by_the_same_factors() {
        let base = constants("mosaic-lamps-v8.toml");
        let (mut moved, mut all) = (0, 0);
        for draw in 0..200 {
            let whole = draw_world(&base, draw, &search(3.0, 1.0, true)).expect("draws");
            let part = draw_world(&base, draw, &search(3.0, 0.4, true)).expect("draws");
            let whole = values(&whole.set);
            let part = values(&part.set);
            for (key, value) in &part {
                assert!(
                    *key == "v8.light.amplitude" || whole[key] == *value,
                    "{key}"
                );
            }
            moved += part.len();
            all += whole.len();
        }
        let share = f64::from(moved as u32) / f64::from(all as u32);
        assert!((0.37..0.45).contains(&share), "moved {share} of them");
    }

    #[test]
    fn even_light_has_no_lamps_to_move() {
        let base = constants("foam-uniform-v8.toml");
        let drawn = draw_world(&base, 3, &search(3.0, 1.0, true)).expect("draws");
        assert!(
            !drawn
                .set
                .iter()
                .any(|item| item.starts_with("v8.light.source_"))
        );
        assert_eq!(values(&drawn.set)["v8.light.amplitude"], drawn.amplitude);
    }
}
