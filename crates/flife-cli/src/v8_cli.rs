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

#[cfg(test)]
mod tests {
    use super::*;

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
