//! `flife v8`: headless `field-ecology-v8` runs from a preset or a checkpoint,
//! with counts, pictures, a film and a sealed checkpoint.
//!
//! Metal runs the world resident on the device; `--backend cpu` runs the
//! reference, which holds the same bits and also reports the energy residual.
//! Pictures are drawn between ticks and never change the world (`INV-09`).

use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Instant;

use flife_backend_metal::v8::{V8MetalWorld, V8View};
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::{CoreError, RunConfig, V8Config, ValidatedConfig};
use flife_engine::v8_world::{V8State, V8World};
use fmn_codec::CompressionLevel;
use serde::Serialize;

use crate::experiment::{assign, parse_literal};

/// Schema of [`V8Report`].
pub const V8_REPORT_SCHEMA: &str = "frankenlife.v8.report.v1";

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
        let mut occupied = vec![false; width * height];
        for cell in cells.iter().filter(|cell| cell.alive()) {
            *lineages.entry(cell.lineage).or_default() += 1;
            let [x, y] = cell.pos.map(|p| p as usize);
            occupied[y.min(height - 1) * width + x.min(width - 1)] = true;
        }
        let empty = occupied.iter().filter(|held| !**held).count();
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
            empty_share: empty as f64 / occupied.len() as f64,
            worst_residual,
            ticks_per_second: ticks as f64 / seconds.max(1.0e-9),
        })
    }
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
        assign(&mut table, key.trim(), parse_literal(value.trim())?)?;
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
/// `(0, 1)`. Mutation and the founders' distribution never move.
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

/// The world seed and constants of draw `draw` around `base`.
fn draw_world(
    base: &V8Config,
    draw: u64,
    draw_seed: u64,
    spread: f64,
) -> Result<(u64, Vec<String>), CoreError> {
    // Not a draw of any world: a generator of its own under the search's seed.
    let rng = SemanticRng::new(draw_seed);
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
    let mut set = Vec::new();
    for (row, (keys, share)) in (1..).zip(SEARCHED) {
        let factor = spread.powf(2.0 * half_open_unit(word(row)?) - 1.0);
        for key in *keys {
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
            } else {
                value * factor
            };
            set.push(format!("{key}={moved:?}"));
        }
    }
    Ok((word(0)? >> 33, set))
}

/// Run worlds whose constants are drawn around a preset's and record every one
/// of them, dead worlds included. A search picks between worlds and never
/// reaches into one: nothing here scores a picture or steers a population.
///
/// A preset lit by patches also runs each draw under even light of about the
/// same mean, because a light's edge can draw an outline no organism made.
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
        let (world_seed, drawn) = draw_world(base, draw, options.draw_seed, options.spread)?;
        let mut worlds = vec![(light.mode.clone(), Vec::new())];
        if light.mode == "patches" {
            let amplitude = drawn
                .iter()
                .find_map(|item| item.strip_prefix("v8.light.amplitude="))
                .and_then(|value| value.parse::<f64>().ok())
                .unwrap_or(light.amplitude);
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
