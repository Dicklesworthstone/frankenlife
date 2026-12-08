//! The Studio's on-screen text (FL-024's metric overlay, plan §12.2): what
//! the session is doing, the honest clocks and what a click will do, as
//! lines the view draws in the drawable's top-left corner
//! ([`flife_manim::HudText`]). The persistent telemetry of plan §14.1
//! follows the clocks, from the shown epoch. The colour mapping's key is
//! one of the lines (FL-019's legend, plan §13.4), and while an organism is
//! selected its last inspection follows (FL-021's panel, plan §14.2).
//! While a brush is armed, a line says what a click at the pointer would
//! do (FL-022's preview, plan §14.3), and while the measuring tool is, what
//! its disk holds (plan §14.3's temporary measurement region).

use std::fmt::Write as _;

use flife_core::ids::OrganismId;
use flife_core::memory::MemoryAdmission;
use flife_core::{CoreError, Tick, ValidatedConfig};
use flife_engine::{
    Activations, Descendants, Disposition, LocalChemistry, OrganismSnapshot, RegionMeasurement,
    ReproductionOutcome, Sensed, Transactions,
};
use flife_genome::TopologyCatalog;
use flife_manim::{ColorMapping, Legend, Style};
use flife_render::Metrics;

use crate::{Brush, ClockReading, Disk, MeasurePreview, Preview, SourceEditor, Stroke};

/// The field's key for a frame drawn in `style` (FL-019 and `V2-16`): the
/// field mapping's legend when the frame draws the field
/// ([`Style::field_drawn`]), none otherwise. The energy field, which the
/// field palette explains, has none.
#[must_use]
pub fn field_key(style: Style) -> Option<Legend> {
    style
        .field_drawn()
        .then(|| style.field_mapping.legend())
        .flatten()
}

/// Every colour mapping's key for the run `config` configures, in
/// [`ColorMapping::ALL`]'s order: the topology key labels the run's catalog
/// members with their hidden widths.
///
/// # Errors
/// As [`TopologyCatalog::from_config`].
pub fn legends(config: &ValidatedConfig) -> Result<Vec<(ColorMapping, Legend)>, CoreError> {
    let catalog = TopologyCatalog::from_config(config)?;
    let widths: Vec<&[u32]> = catalog
        .ids()
        .filter_map(|id| catalog.topology(id))
        .map(|topology| topology.hidden_widths())
        .collect();
    Ok(ColorMapping::ALL
        .into_iter()
        .map(|mapping| (mapping, mapping.legend(&widths)))
        .collect())
}

/// What the overlay shows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlayState<'a> {
    /// Whether the session last reported itself paused (`Some(true)`) or
    /// running; `None` before it has reported either.
    pub paused: Option<bool>,
    /// The shown epoch's tick.
    pub shown: Option<Tick>,
    /// The last clock reading, while `[presentation] show_clock_telemetry`
    /// is set.
    pub clock: Option<&'a ClockReading>,
    /// The colour mapping's key: its swatches are the only
    /// [`flife_manim::HUD_SWATCH`]es in the text, so its `swatches` colour
    /// them in order.
    pub legend: &'a Legend,
    /// The field mapping's key ([`flife_manim::FieldMapping::legend`]),
    /// while the field is drawn in a mapping that has one: the line after
    /// the colour mapping's, its swatches after that key's.
    pub field_key: Option<&'a Legend>,
    /// The armed brush.
    pub brush: Option<Brush>,
    /// What a click of the armed brush at the pointer would do.
    pub preview: Option<BrushPreview>,
    /// While the measuring tool is armed, its disk and what it holds.
    pub measuring: Option<Measuring<'a>>,
    /// The selected organism.
    pub selected: Option<OrganismId>,
    /// The selected organism's last inspection; `None` until one answers.
    pub inspected: Option<Inspected<'a>>,
    /// The persistent telemetry (plan §14.1); `None` shows none.
    pub telemetry: Option<Telemetry<'a>>,
}

/// What the persistent telemetry shows (FL-024, plan §14.1), besides the
/// tick and the clocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Telemetry<'a> {
    /// The shown epoch's summary of its world.
    pub metrics: &'a Metrics,
    /// The run's model identity.
    pub model: &'a str,
    /// The run's seed.
    pub seed: u64,
    /// The configured neural cadence: `[controller]
    /// evaluation_interval_ticks`.
    pub evaluation_interval_ticks: u32,
    /// The peak-memory admission the Studio opened under (FL-043): the
    /// genome quota and the budget's headroom.
    pub memory: &'a MemoryAdmission,
    /// Capacity shortfalls the session reported: under
    /// `pause-before-commit` a birth the quotas cannot cover pauses the
    /// run. Under `refuse-excess-births-v1` it is refused instead, and the
    /// tally counts it as a refused birth.
    pub capacity_pauses: u64,
    /// The newest durable checkpoint's tick, if the session has one.
    pub checkpoint: Option<Tick>,
}

/// What a click of the armed brush at the pointer would do, or a release
/// of the removal disk being drawn, as the overlay says it (FL-022, plan
/// §14.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrushPreview {
    /// The host's preview ([`crate::preview`]).
    pub preview: Preview,
    /// `[death] residual_energy_recycle_fraction`: the share of a removed
    /// organism's residual energy the removal brush, recycling as a death
    /// does, returns to the field; the rest dissipates.
    pub recycle_fraction: f64,
}

/// What the armed measuring tool shows, as the overlay says it (plan
/// §14.3's temporary measurement region).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measuring<'a> {
    /// The host's preview ([`crate::measure::preview`]).
    pub preview: MeasurePreview,
    /// The session's newest measurement: shown only while it is of the
    /// disk placed, so a disk placed again reads as awaiting its own.
    pub measurement: Option<&'a RegionMeasurement>,
}

/// An inspection's answer, as the overlay shows it (FL-021).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Inspected<'a> {
    /// The organism at the session's committed boundary.
    Read(&'a OrganismSnapshot),
    /// The committed world no longer holds it.
    Gone,
}

/// The overlay's lines:
///
/// - `running · tick 1,024` (or `paused`, or `opening` before the session
///   has said);
/// - with a clock reading, `128 ticks/s · 1.00× real time · 60 fps`: the
///   ticks committed per wall second (one decimal below 100), simulated
///   seconds per wall second and frames presented per second;
/// - the colour mapping's key ([`ColorMapping::legend`]), such as
///   `energy ■ 0 ■ 1 ■ 2 ■ 4 ■ 8 ■ 16`;
/// - with a field key, the field's, such as `field composition ■ none
///   ■■■■■■ as affinity, darker is less energy`;
/// - with telemetry, its lines ([`telemetry_lines`]);
/// - `energy brush` while a brush is armed, `measuring` while the measuring
///   tool is, and `organism 42` while one is selected, joined by ` · `;
/// - with a brush's preview, what a click would do ([`preview_line`]);
/// - with the measuring tool armed, its disk and what it holds
///   ([`measuring_lines`]);
/// - while one is selected and an inspection has answered, the panel
///   ([`inspector_lines`]).
///
/// A count of a trillion or more, and a magnitude of 100,000 or more, is
/// written in scientific notation, so no line grows without bound.
#[must_use]
pub fn overlay_text(state: &OverlayState<'_>) -> String {
    let run = match state.paused {
        Some(true) => "paused",
        Some(false) => "running",
        None => "opening",
    };
    let mut text = match state.shown {
        Some(tick) => format!("{run} · tick {}", grouped(tick.get())),
        None => run.to_owned(),
    };
    if let Some(clock) = state.clock {
        let places = if clock.ticks_per_second >= 100.0 {
            0
        } else {
            1
        };
        text.push_str(&format!(
            "\n{} ticks/s · {}× real time · {} fps",
            decimal(clock.ticks_per_second, places),
            decimal(clock.simulation_rate, 2),
            decimal(clock.frames_per_second, 0)
        ));
    }
    if let Some(telemetry) = &state.telemetry {
        text.push('\n');
        text.push_str(&telemetry_lines(telemetry, state.clock));
    }
    text.push('\n');
    text.push_str(&state.legend.text);
    if let Some(key) = state.field_key {
        text.push('\n');
        text.push_str(&key.text);
    }
    let mut doing = Vec::new();
    if let Some(brush) = state.brush {
        doing.push(format!("{} brush", brush.name()));
    }
    if state.measuring.is_some() {
        doing.push("measuring".to_owned());
    }
    if let Some(organism) = state.selected {
        doing.push(format!("organism {}", grouped(organism.get())));
    }
    if !doing.is_empty() {
        text.push('\n');
        text.push_str(&doing.join(" · "));
    }
    if let Some(preview) = &state.preview {
        text.push('\n');
        text.push_str(&preview_line(preview));
    }
    if let Some(measuring) = &state.measuring {
        text.push('\n');
        text.push_str(&measuring_lines(measuring));
    }
    if state.selected.is_some()
        && let Some(inspected) = state.inspected
    {
        text.push('\n');
        text.push_str(&inspector_lines(inspected));
    }
    text
}

/// Source identity, sampled geometry, explicit draft and exact drag preview.
/// The snapshot's tick distinguishes its last observed position from live
/// state. Clicking fixes absolute power, including a time-varying oasis.
#[must_use]
pub fn source_lines(editor: &SourceEditor, drag: Option<[f64; 2]>) -> String {
    let Some(source) = editor.selected() else {
        return "This world has no sources. S closes the source editor.".to_owned();
    };
    let mut text = format!(
        "source #{source} of {} · [ / ] choose · S closes",
        editor.count()
    );
    if let Some(snapshot) = editor.snapshot() {
        text.push_str(&format!(
            "\nnext deposit from tick {}: {} energy/s · center [{}, {}] · ring: 1 sigma",
            grouped(snapshot.tick.get()),
            decimal(snapshot.power, places(snapshot.power)),
            decimal(snapshot.center[0], 2),
            decimal(snapshot.center[1], 2),
        ));
    }
    if let Some(draft) = editor.draft() {
        let chemistry = if editor
            .snapshot()
            .is_some_and(|snapshot| snapshot.direction != draft.direction)
        {
            "edited chemistry"
        } else {
            "source chemistry"
        };
        text.push_str(&format!(
            "\ndraft: {} energy/s · {chemistry} · - / = halves/doubles; minimum is off",
            decimal(draft.power, places(draft.power))
        ));
        text.push_str(
            "\nclick applies constant power and chemistry · / copies selected affinity",
        );
    } else {
        text.push_str("\nreading source; clicks do nothing until the snapshot arrives");
    }
    if let Some(delta) = drag {
        text.push_str(&format!(
            "\nrelease shifts path by [{}, {}] world units; no direct energy transfer",
            decimal(delta[0], 2),
            decimal(delta[1], 2)
        ));
    } else {
        text.push_str("\ndrag shifts the source path; power and motion phase stay unchanged");
    }
    if let Some(problem) = editor.problem() {
        text.push('\n');
        text.push_str(problem);
    }
    text
}

/// The persistent telemetry's lines (plan §14.1), from the shown epoch's
/// [`Metrics`]:
///
/// - `4,612 live · 9,124,000 parameters`: the live population and its
///   logical neural parameters;
/// - `controllers every tick · 127.5 full evaluations/s`: the configured
///   neural cadence and, with a clock reading that counted evaluations, the
///   controller evaluations per wall second over the live population;
/// - `genomes 38.2 MiB of 1.13 GiB · 412 MiB headroom`: the bytes allocated
///   to live genomes' parameters, the allocated genome quota, and what the
///   memory budget leaves above the Studio's admitted peak;
/// - `18,586 births · 3 introduced · 18,255 deaths · no capacity pause · no
///   fault`, from the epoch's tally (the introductions, and
///   `N refused for capacity`, only when there are any); a tally from a later tick than the founding says
///   `from tick 512:` first, and without one the counts read `births and
///   deaths not counted`;
/// - `injected 1234.5 · uptake 456.7 · dissipated 789.1 · residual
///   1.2e-12`: the run ledger's cumulative injection (and `removed`, when
///   any was), the energy organisms gained by uptake from the tally
///   (`from tick 512` likewise, and left out without a tally), its
///   dissipation and its residual `Σ ε`;
/// - `field-ecology-v1 · seed 42 · no checkpoint`, or `checkpoint at tick
///   3,840`.
#[must_use]
pub fn telemetry_lines(telemetry: &Telemetry<'_>, clock: Option<&ClockReading>) -> String {
    let metrics = telemetry.metrics;
    let mut neural = match telemetry.evaluation_interval_ticks {
        1 => "controllers every tick".to_owned(),
        ticks => format!("controllers every {} ticks", grouped(u64::from(ticks))),
    };
    if let Some(rate) = clock.and_then(|clock| clock.evaluations_per_second)
        && metrics.live > 0
    {
        neural.push_str(&format!(
            " · {} full evaluations/s",
            decimal(rate / metrics.live as f64, 1)
        ));
    }
    let memory = telemetry.memory;
    let headroom = memory.budget_bytes.saturating_sub(memory.peak_bytes);
    let pauses = match telemetry.capacity_pauses {
        0 => "no capacity pause".to_owned(),
        1 => "1 capacity pause".to_owned(),
        pauses => format!("{} capacity pauses", grouped(pauses)),
    };
    let fault = if metrics.faulted {
        "a numerical fault stopped the run"
    } else {
        "no fault"
    };
    let from = |tally: &flife_render::Tally| {
        (tally.since != Tick::ZERO).then(|| format!("from tick {}", grouped(tally.since.get())))
    };
    let lifecycle = metrics.tally.as_ref().map_or_else(
        || "births and deaths not counted".to_owned(),
        |tally| {
            let mut counts = vec![format!("{} births", grouped(tally.births))];
            if tally.introductions > 0 {
                counts.push(format!("{} introduced", grouped(tally.introductions)));
            }
            if tally.refused_births > 0 {
                counts.push(format!(
                    "{} refused for capacity",
                    grouped(tally.refused_births)
                ));
            }
            counts.push(format!("{} deaths", grouped(tally.deaths)));
            let counts = counts.join(" · ");
            match from(tally) {
                Some(from) => format!("{from}: {counts}"),
                None => counts,
            }
        },
    );
    let ledger = &metrics.ledger;
    let mut energy = vec![format!("injected {}", decimal(ledger.injected, 1))];
    if ledger.removed > 0.0 {
        energy.push(format!("removed {}", decimal(ledger.removed, 1)));
    }
    if let Some(tally) = &metrics.tally {
        let uptake = format!("uptake {}", decimal(tally.uptake, 1));
        energy.push(match from(tally) {
            Some(from) => format!("{uptake} {from}"),
            None => uptake,
        });
    }
    energy.push(format!("dissipated {}", decimal(ledger.dissipated, 1)));
    energy.push(format!("residual {:.1e}", ledger.residual));
    let checkpoint = telemetry.checkpoint.map_or_else(
        || "no checkpoint".to_owned(),
        |tick| format!("checkpoint at tick {}", grouped(tick.get())),
    );
    format!(
        "{} live · {} parameters\n\
         {neural}\n\
         genomes {} of {} · {} headroom\n\
         {lifecycle} · {pauses} · {fault}\n\
         {}\n\
         {} · seed {} · {checkpoint}",
        grouped(metrics.live),
        grouped(metrics.parameters),
        bytes(metrics.genome_allocated_bytes),
        bytes(memory.genomes),
        bytes(headroom),
        energy.join(" · "),
        telemetry.model,
        telemetry.seed,
    )
}

/// `value` bytes in binary units to three significant figures: `512 B`,
/// `38.2 MiB`, `1.13 GiB`.
fn bytes(value: u64) -> String {
    const UNITS: [&str; 7] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"];
    let mut scaled = value as f64;
    let mut unit = 0;
    while scaled >= 1024.0 && unit + 1 < UNITS.len() {
        scaled /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        return format!("{value} B");
    }
    let places = if scaled >= 100.0 {
        0
    } else if scaled >= 10.0 {
        1
    } else {
        2
    };
    format!("{scaled:.places$} {}", UNITS[unit])
}

/// What a click would do (plan §14.3): the energy it adds or removes, in
/// the model's energy units, and the region it affects, in world units.
///
/// - `a click adds 64.0 energy to cell 12, 30 (x 12.00 to 13.00, y 30.00
///   to 31.00 world units)`;
/// - `a click adds 64.0 energy of the selected organism's material to cell
///   12, 30 (…)`;
/// - `a click adds 8 organisms of 2.00 energy, 16.0 in all, to cell 12, 30
///   (…)`;
/// - `a click removes the organisms within 1.23 world units of the
///   pointer: 50% of their energy to the field, the rest dissipated, none
///   out of the world`, recycled as deaths are; dissipated, `…: all their
///   energy dissipated, none to the field, none out of the world`; taken
///   out of the modeled world, `…: all their energy out of the world, none
///   to the field, none dissipated`;
/// - `a click does nothing: the pointer is off the world`, or `…: select
///   an organism for its material`;
/// - while the removal brush's disk is being drawn, what its release
///   would do: `a release removes the organisms within 4.56 world units of
///   the press: …`, or `a release does nothing: the press was off the
///   world`.
///
/// A cell's bounds have three significant figures of its width, and a
/// radius three of its own; from 100,000 a figure is in scientific
/// notation.
#[must_use]
pub fn preview_line(preview: &BrushPreview) -> String {
    let place = |cell: [u32; 2], region: Option<[[f64; 2]; 2]>| {
        let at = format!(
            "cell {}, {}",
            grouped(u64::from(cell[0])),
            grouped(u64::from(cell[1]))
        );
        match region {
            Some([[x0, x1], [y0, y1]]) => {
                let [x, y] = [x1 - x0, y1 - y0].map(places);
                format!(
                    "{at} (x {} to {}, y {} to {} world units)",
                    decimal(x0, x),
                    decimal(x1, x),
                    decimal(y0, y),
                    decimal(y1, y)
                )
            }
            None => at,
        }
    };
    // A click acts at the pointer; a drawn disk's release, about the press.
    let (stroke, region, gesture, about) = match preview.preview {
        Preview::Stroke { stroke, region } => (stroke, region, "a click", "the pointer"),
        Preview::Drawn {
            stroke: Some(stroke),
        } => (stroke, None, "a release", "the press"),
        Preview::Drawn { stroke: None } => {
            return "a release does nothing: the press was off the world".to_owned();
        }
        Preview::OffWorld => {
            return "a click does nothing: the pointer is off the world".to_owned();
        }
        Preview::NoMaterial => {
            return "a click does nothing: select an organism for its material".to_owned();
        }
        Preview::NoDonor => {
            return "a click does nothing: select an organism to clone its genome".to_owned();
        }
        Preview::DrawnNoMaterial => {
            return "a release does nothing: select an organism for its material".to_owned();
        }
        Preview::TrailUnavailable => {
            return "trail brush unavailable: this world has no trail carrier".to_owned();
        }
        Preview::TrailDepletionUnavailable => {
            return "trail depletion unavailable: this world has no trail carrier".to_owned();
        }
        Preview::NoTrailMaterial => {
            return "a click does nothing: select an organism with a nonzero affinity in trail channels".to_owned();
        }
        Preview::DrawnNoTrailMaterial => {
            return "a release does nothing: select an organism with a nonzero affinity in trail channels".to_owned();
        }
    };
    match stroke {
        Stroke::SourceEdit { source, power, .. } => format!(
            "{gesture} sets source #{source} to {} energy/s with the draft chemistry",
            decimal(power, places(power))
        ),
        Stroke::SourceShift { source, displacement } => format!(
            "{gesture} shifts source #{source}'s path by [{}, {}] world units",
            decimal(displacement[0], 2),
            decimal(displacement[1], 2)
        ),
        Stroke::Energy { cell, amount } => format!(
            "{gesture} adds {} energy to {}",
            decimal(amount, 1),
            place(cell, region)
        ),
        Stroke::EnergyRegion { radius, amount, .. } => format!(
            "{gesture} adds {} total energy across cells within {} world units of {about}",
            decimal(amount, 1),
            decimal(radius, places(radius))
        ),
        Stroke::Material { cell, amount, .. } => format!(
            "{gesture} adds {} energy of the selected organism's material to {}",
            decimal(amount, 1),
            place(cell, region)
        ),
        Stroke::MaterialRegion { radius, amount, .. } => format!(
            "{gesture} adds {} total energy of the selected organism's material across cells \
             within {} world units of {about}",
            decimal(amount, 1),
            decimal(radius, places(radius))
        ),
        Stroke::TrailRegion {
            radius,
            amount,
            direction,
            ..
        } => {
            let composition = [0, 4].map(|first| {
                direction[first..first + 4]
                    .iter()
                    .enumerate()
                    .map(|(offset, value)| format!("{}={value:+.3}", first + offset))
                    .collect::<Vec<_>>()
                    .join(", ")
            });
            format!(
                "{gesture} adds {} total trail energy within {} world units of {about}\n\
                 Carrier 1, selected affinity tail: {}\ntrail channels: {}",
                decimal(amount, 1),
                decimal(radius, places(radius)),
                composition[0],
                composition[1],
            )
        }
        Stroke::DepleteField {
            radius,
            fraction,
            carrier,
            ..
        } => format!(
            "{gesture} removes {}% of {} field energy and moments within {} world units of {about}; organisms stay",
            decimal(fraction * 100.0, 0),
            carrier.name(),
            decimal(radius, places(radius))
        ),
        Stroke::Introduction {
            cell,
            count,
            energy,
        } => format!(
            "{gesture} adds {} organisms of {} energy, {} in all, to {}",
            grouped(u64::from(count)),
            decimal(energy, 2),
            decimal(f64::from(count) * energy, 1),
            place(cell, region)
        ),
        Stroke::Cloning {
            donor,
            cell,
            count,
            energy,
        } => format!(
            "clone #{}: {} x {} = +{} energy; cell [{}, {}]",
            donor.get(),
            grouped(u64::from(count)),
            decimal(energy, 2),
            decimal(f64::from(count) * energy, 1),
            cell[0],
            cell[1]
        ),
        Stroke::Removal {
            radius,
            disposition,
            ..
        } => {
            let within = format!(
                "{gesture} removes the organisms within {} world units of {about}",
                decimal(radius, places(radius))
            );
            match disposition {
                Disposition::Recycle => format!(
                    "{within}: {}% of their energy to the field, the rest dissipated, none out \
                     of the world",
                    decimal(preview.recycle_fraction * 100.0, 0)
                ),
                Disposition::Dissipate => format!(
                    "{within}: all their energy dissipated, none to the field, none out of the \
                     world"
                ),
                Disposition::Remove => format!(
                    "{within}: all their energy out of the world, none to the field, none \
                     dissipated"
                ),
            }
        }
    }
}

/// The measuring tool's lines (plan §14.3's temporary measurement region):
///
/// - with no disk placed, `a click measures within 1.23 world units of the
///   pointer; a drag draws the disk`, or `a click measures nothing: the
///   pointer is off the world`;
/// - while a disk is being drawn, `a release measures within 4.56 world
///   units of the press`, or `a release measures nothing: the press was off
///   the world`;
/// - with one placed and its measurement in, `r 4.56 world units  tick
///   5,120  3 lineages  1,064 cells` and `energy: 17 organisms = 41.2
///   nutrient 700.2  trail 112.2`: what a removal of that disk at that
///   committed boundary would take, and the field cells whose centres the
///   disk holds;
/// - with one placed and its measurement not yet in, `radius 4.56 world
///   units: measuring`.
///
/// The disk's place is its outline on the world, and its centre exactly
/// the `measured` record's, so the lines leave it out, as a brush's
/// preview does. A radius has three significant figures; from 100,000 a
/// figure is in scientific notation. `r` is the radius in world units. An
/// unavailable trail carrier is written `off`, distinct from an enabled
/// but empty carrier's `0.0`.
/// The aggregate field energy remains in the `measured` record.
#[must_use]
pub fn measuring_lines(measuring: &Measuring<'_>) -> String {
    let units = |disk: Disk| format!("{} world units", decimal(disk.radius, places(disk.radius)));
    let within = |disk: Disk| format!("within {}", units(disk));
    match measuring.preview {
        MeasurePreview::Click(Some(disk)) => format!(
            "a click measures {} of the pointer; a drag draws the disk",
            within(disk)
        ),
        MeasurePreview::Click(None) => {
            "a click measures nothing: the pointer is off the world".to_owned()
        }
        MeasurePreview::Release(Some(disk)) => {
            format!("a release measures {} of the press", within(disk))
        }
        MeasurePreview::Release(None) => {
            "a release measures nothing: the press was off the world".to_owned()
        }
        MeasurePreview::Placed(disk) => {
            let about = format!("radius {}", units(disk));
            match measuring
                .measurement
                .filter(|measured| measured.center == disk.center && measured.radius == disk.radius)
            {
                Some(measured) => {
                    let trail = measured.carrier_energy.trail.map_or_else(
                        || "off".to_owned(),
                        |energy| decimal(energy, 1),
                    );
                    format!(
                        "r {}  tick {}  {} lineages  {} cells\n\
                         energy: {} organisms = {}  nutrient {}  trail {trail}",
                        units(disk),
                        grouped(measured.tick.get()),
                        grouped(measured.lineages),
                        grouped(measured.cells),
                        grouped(measured.organisms),
                        decimal(measured.organism_energy, 1),
                        decimal(measured.carrier_energy.nutrient, 1),
                    )
                }
                None => format!("{about}: measuring"),
            }
        }
    }
}

/// The decimal places that give `scale` three significant figures, from 0
/// to 9; 2 for a scale that is not positive and finite.
fn places(scale: f64) -> usize {
    if !(scale.is_finite() && scale > 0.0) {
        return 2;
    }
    // A finite positive scale's floor(log10) is within ±400.
    (2.0 - scale.log10().floor()).clamp(0.0, 9.0) as usize
}

/// The inspector panel's lines for an answer:
///
/// - `read at tick 5,120 · lineage 17 · generation 42`: the committed
///   boundary it was read at, so a running world's panel says how old it is;
/// - `energy 3.21 · +0.012/s · age 1,024 ticks`: its energy, the energy's
///   change per simulated second over its last tick, and ticks since its
///   birth;
/// - `speed 0.84/s · heading 135°` in world units per simulated second, the
///   heading counter-clockwise on screen from east as the motion mapping's
///   wheel turns, or `still`;
/// - `here: η -0.120 to +0.450 · gain 0.225 · toxicity 0.012 a unit · asks
///   0.0123 a tick`: what the committed field offers it where it stands
///   ([`LocalChemistry`]): the lowest and highest efficiency of its
///   exchange footprint's cells for its affinity (one value when they
///   agree), the gain and the toxicity per unit of energy taken in the
///   footprint's proportions, and what it would request in a tick there;
/// - `hidden 64, 32 · 9,124 parameters`: its controller's hidden widths, in
///   evaluation order, and parameter count;
/// - `reproduction 3.1% a tick · emission gate 0.72` from the output it
///   holds (followed by active `field-ecology-v2` `motor`, `bud`, `emt`, and
///   `pump` clauses when decoded), or `no controller output held`;
/// - when any `field-ecology-v2` organism state (`polarity`, `cohesion`,
///   `h0`, `notch`, `ready`) is present, one compact line listing only the
///   active clauses (omitted on `field-ecology-v1*`);
/// - `sensed at tick 5,119 · scale 1.50 · field 0.412` and `gradient 0.031
///   toward 45° · affinity·Z +0.112`: what it observed in the newest tick
///   the world recorded for it ([`Sensed`]), at its sensing scale: the
///   field input `q = R/(R + R_scale)`, the length of its unsaturated
///   gradient and its direction as the heading's, and its effective affinity
///   direction's dot product with the composition inputs `Z`; or `sensed
///   from its next tick` before the world has recorded one;
/// - `activations at tick 5,120 · max |a| 0.98, 0.97 · mean |a| 0.31, 0.44`:
///   each hidden layer's largest and mean activation magnitude, in
///   evaluation order, of the evaluation its held output came from
///   ([`Activations`]); or `activations at its next evaluation`;
/// - the transactions' lines ([`Recent`]);
/// - `children 3 born, 2 alive · descendants 41 born, 17 alive` and
///   `ancestors 455 (gen 41, 204 alive) ← 301 (gen 38, dead, 1,022 alive) ←
///   2 more`: its [`Descendants`], births counted from the tick the world
///   began tracing its ancestry (` since tick 1,024` follows when that is
///   not its founding), and the [`PANEL_ANCESTORS`] nearest ancestors its
///   line passes through, each with its generation and live descendants and
///   marked when dead, then how many more; or `ancestors: none alive or
///   where lines meet`; or `descendants not traced` when the world does not
///   trace its ancestry.
///
/// Or `not in the committed world` when it is gone. A magnitude of 100,000
/// or more is written in scientific notation, so no line grows without
/// bound.
#[must_use]
pub fn inspector_lines(inspected: Inspected<'_>) -> String {
    let Inspected::Read(snapshot) = inspected else {
        return "not in the committed world".to_owned();
    };
    let organism = &snapshot.organism;
    let [vx, vy] = organism.velocity;
    let speed = vx.hypot(vy);
    let motion = if speed > 0.0 && speed.is_finite() {
        format!(
            "speed {}/s · heading {:.0}°",
            decimal(speed, 2),
            degrees([vx, vy])
        )
    } else {
        "still".to_owned()
    };
    let local = local_line(&snapshot.local);
    let hidden = snapshot
        .hidden_widths
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let actions = snapshot.decoded.map_or_else(
        || "no controller output held".to_owned(),
        |decoded| {
            let mut line = format!(
                "reproduction {}% a tick · emission gate {}",
                decimal(100.0 * decoded.attempt_probability, 1),
                decimal(decoded.emission_gate, 2)
            );
            if let Some(motor) = decoded.motor {
                let _ = write!(
                    line,
                    " · motor {},{},{},{}",
                    signed(motor.energy_gradient, 2),
                    signed(motor.chemical_gradient, 2),
                    signed(motor.chiral_contour, 2),
                    signed(motor.heading_propulsion, 2)
                );
            }
            if let Some(budding) = decoded.budding {
                let _ = write!(
                    line,
                    " · bud {},{}",
                    signed(budding.radial, 2),
                    signed(budding.tangential, 2)
                );
            }
            if let Some(emt) = decoded.emt_gate {
                let _ = write!(line, " · emt {}", decimal(emt, 2));
            }
            if let Some(pump) = decoded.wake_pump {
                let _ = write!(line, " · pump {}", signed(pump, 2));
            }
            line
        },
    );
    let v2_state = v2_state_line(snapshot).map_or_else(String::new, |line| format!("\n{line}"));
    let active_affinity = snapshot
        .effective_affinity
        .as_ref()
        .unwrap_or_else(|| snapshot.traits.affinity());
    let sensed = snapshot.sensed.as_ref().map_or_else(
        || "sensed from its next tick".to_owned(),
        |sensed| sensed_lines(sensed, active_affinity),
    );
    let activations = snapshot.activations.as_ref().map_or_else(
        || "activations at its next evaluation".to_owned(),
        activation_line,
    );
    let transactions = recent(&snapshot.transactions).map_or_else(
        || "transactions from its next tick".to_owned(),
        |recent| transaction_lines(&recent),
    );
    let descendants = snapshot
        .descendants
        .as_ref()
        .map_or_else(|| "descendants not traced".to_owned(), descendant_lines);
    format!(
        "read at tick {} · lineage {} · generation {}\n\
         energy {} · {}/s · age {} ticks\n\
         {motion}\n\
         {local}\n\
         hidden {hidden} · {} parameters\n\
         {actions}{v2_state}\n\
         {sensed}\n\
         {activations}\n\
         {transactions}\n\
         {descendants}",
        grouped(snapshot.tick.get()),
        grouped(organism.lineage.get()),
        grouped(u64::from(organism.generation.get())),
        decimal(organism.energy, 2),
        signed(organism.energy_change_rate, 3),
        grouped(snapshot.age_ticks),
        grouped(u64::try_from(snapshot.parameters).unwrap_or(u64::MAX)),
    )
}

/// Optional compact line of active `field-ecology-v2` organism state for
/// [`inspector_lines`]; returns `None` on `field-ecology-v1*` snapshots so the
/// baseline panel layout is unchanged.
fn v2_state_line(snapshot: &OrganismSnapshot) -> Option<String> {
    let mut parts = Vec::new();
    if snapshot.traits.polarity_strength().is_some() {
        let [px, py] = snapshot.organism.polarity;
        if px.is_finite() && py.is_finite() && px.hypot(py) > 0.0 {
            parts.push(format!("polarity {:.0}°", degrees([px, py])));
        }
    }
    if let Some(cohesiveness) = snapshot.cohesiveness() {
        parts.push(format!("cohesion {}", decimal(cohesiveness, 2)));
    }
    if let Some(&h0) = snapshot.organism.held.recurrent_state().first() {
        parts.push(format!("h0 {}", signed(f64::from(h0), 2)));
    }
    if let Some(neighbor_h0) = snapshot.last_neighbor_h0 {
        parts.push(format!("notch {}", signed(neighbor_h0, 2)));
    }
    if let Some(readiness) = snapshot.secretory_readiness {
        parts.push(format!("ready {}", decimal(readiness, 2)));
    }
    (!parts.is_empty()).then(|| parts.join(" · "))
}

/// The most ancestors the inspector panel names; the Studio's record names
/// every one a [`Descendants`] path holds.
pub const PANEL_ANCESTORS: usize = 2;

/// [`inspector_lines`]' two lines for an organism's descendants and the
/// ancestors its line passes through.
fn descendant_lines(descendants: &Descendants) -> String {
    let since = if descendants.since == Tick::ZERO {
        String::new()
    } else {
        format!(" since tick {}", grouped(descendants.since.get()))
    };
    let mut ancestors: Vec<String> = descendants
        .path
        .iter()
        .take(PANEL_ANCESTORS)
        .map(|ancestor| {
            format!(
                "{} (gen {}, {}{} alive)",
                grouped(ancestor.organism.get()),
                grouped(u64::from(ancestor.generation.get())),
                if ancestor.alive { "" } else { "dead, " },
                grouped(ancestor.living)
            )
        })
        .collect();
    let more = (descendants.path.len().saturating_sub(PANEL_ANCESTORS) as u64)
        .saturating_add(descendants.beyond);
    if more > 0 {
        ancestors.push(format!("{} more", grouped(more)));
    }
    let line = if ancestors.is_empty() {
        "ancestors: none alive or where lines meet".to_owned()
    } else {
        format!("ancestors {}", ancestors.join(" ← "))
    };
    format!(
        "children {} born, {} alive · descendants {} born, {} alive{since}\n{line}",
        grouped(descendants.children_born),
        grouped(descendants.children_living),
        grouped(descendants.born),
        grouped(descendants.living),
    )
}

/// A direction in degrees counter-clockwise on screen from east, as a
/// heading is written; world y points down.
fn degrees([x, y]: [f64; 2]) -> f64 {
    // Adding zero turns a direction of -0 into 0.
    (-y).atan2(x).to_degrees().rem_euclid(360.0).round() % 360.0 + 0.0
}

/// [`inspector_lines`]' line for what the committed field offers an
/// organism where it stands.
fn local_line(local: &LocalChemistry) -> String {
    let efficiencies = local.cells.iter().map(|cell| cell.efficiency);
    let low = signed(efficiencies.clone().fold(f64::INFINITY, f64::min), 3);
    let high = signed(efficiencies.fold(f64::NEG_INFINITY, f64::max), 3);
    let range = if local.cells.is_empty() {
        "no footprint".to_owned()
    } else if low == high {
        format!("η {low}")
    } else {
        format!("η {low} to {high}")
    };
    format!(
        "here: {range} · gain {} · toxicity {} a unit · asks {} a tick",
        decimal(local.gain, 3),
        decimal(local.toxicity, 3),
        decimal(local.request, 4),
    )
}

/// [`inspector_lines`]' two lines for what an organism sensed.
fn sensed_lines(sensed: &Sensed, affinity: &[f64]) -> String {
    let inputs = &sensed.observation.inputs;
    let field = inputs.first().copied().unwrap_or(0.0);
    let [gx, gy] = sensed
        .observation
        .gradients
        .first()
        .copied()
        .unwrap_or([0.0; 2]);
    let length = gx.hypot(gy);
    let gradient = if length > 0.0 && length.is_finite() {
        format!(
            "gradient {} toward {:.0}°",
            decimal(length, 3),
            degrees([gx, gy])
        )
    } else {
        "no gradient".to_owned()
    };
    // The composition inputs Z_0, …, Z_31 follow the field input.
    let along: f64 = inputs
        .iter()
        .skip(1)
        .zip(affinity)
        .map(|(z, a)| z * a)
        .sum();
    format!(
        "sensed at tick {} · scale {} · field {}\n{gradient} · affinity·Z {}",
        grouped(sensed.tick.get()),
        decimal(sensed.scale, 2),
        decimal(field, 3),
        signed(along, 3),
    )
}

/// [`inspector_lines`]' line for a held output's hidden activations.
fn activation_line(activations: &Activations) -> String {
    let magnitudes = |summary: fn(&[f32]) -> f64| {
        activations
            .hidden
            .iter()
            .map(|layer| decimal(summary(layer), 2))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let largest = magnitudes(|layer| {
        layer
            .iter()
            .map(|value| f64::from(value.abs()))
            .fold(0.0, f64::max)
    });
    let mean = magnitudes(|layer| {
        let total: f64 = layer.iter().map(|value| f64::from(value.abs())).sum();
        // A layer's width is a few hundred at most: the count is exact.
        total / layer.len().max(1) as f64
    });
    format!(
        "activations at tick {} · max |a| {largest} · mean |a| {mean}",
        grouped(activations.tick.get())
    )
}

/// What a watched organism's recorded steps add up to: plan §14.2's
/// Transactions, as the inspector panel and the Studio's record show them.
/// Each sum runs in step order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Recent {
    /// How many steps were recorded.
    pub steps: usize,
    /// The first recorded step's start tick, and the newest's.
    pub ticks: [Tick; 2],
    /// `Σ (gain − toxicity paid)`: chemistry's net change.
    pub uptake: f64,
    /// `Σ` maintenance paid: basal, sensor and controller.
    pub maintenance: f64,
    /// `Σ` motion paid.
    pub motion: f64,
    /// `Σ` emission paid.
    pub emission: f64,
    /// Children born.
    pub births: usize,
    /// `Σ` what their splits debited: the endowments and the birth costs.
    pub endowed: f64,
    /// `Σ` energy staged as obligate symplectic metabolic waste (`V2-11`);
    /// zero when `symplectic-waste` is disabled.
    pub byproduct_staged: f64,
    /// `Σ` signed net energy moved by passive exact-quantum kin trophallaxis
    /// (`V2-13`); zero when `trophallaxis` is disabled.
    pub trophallaxis: f64,
    /// The newest step's closing energy minus the first's opening energy.
    pub net: f64,
    /// What the newest step's reproduction stage came to.
    pub reproduction: Option<ReproductionOutcome>,
}

/// What `transactions`, oldest first, add up to; `None` if there are none.
#[must_use]
pub fn recent(transactions: &[Transactions]) -> Option<Recent> {
    let (first, newest) = (transactions.first()?, transactions.last()?);
    let mut recent = Recent {
        steps: transactions.len(),
        ticks: [first.tick, newest.tick],
        uptake: 0.0,
        maintenance: 0.0,
        motion: 0.0,
        emission: 0.0,
        births: 0,
        endowed: 0.0,
        byproduct_staged: 0.0,
        trophallaxis: 0.0,
        net: newest.closing - first.opening,
        reproduction: newest.reproduction,
    };
    for step in transactions {
        recent.uptake += step.uptake.net();
        recent.byproduct_staged += step.byproduct_staged;
        recent.maintenance += step
            .maintenance
            .map_or(0.0, |maintenance| maintenance.cost.paid);
        recent.motion += step.motion.map_or(0.0, |motion| motion.cost.paid);
        recent.emission += step.emission.map_or(0.0, |emission| emission.cost.paid);
        recent.trophallaxis += step.trophallaxis_delta;
        if let Some(ReproductionOutcome::Born { split, .. }) = step.reproduction {
            recent.births += 1;
            recent.endowed += split.debited();
        }
    }
    Some(recent)
}

/// [`inspector_lines`]' two lines for an organism's recent transactions:
/// what each stage added (+) or removed (-) over the recorded steps, the
/// net change, and what its newest reproduction stage came to.
fn transaction_lines(recent: &Recent) -> String {
    let births = match recent.births {
        0 => "no births".to_owned(),
        1 => format!("1 birth {}", signed(-recent.endowed, 3)),
        count => format!("{count} births {}", signed(-recent.endowed, 3)),
    };
    let reproduction = match recent.reproduction {
        Some(ReproductionOutcome::CoolingDown { deadline }) => {
            format!("cooling to tick {}", grouped(deadline.get()))
        }
        Some(ReproductionOutcome::NoAttempt) => "no attempt".to_owned(),
        Some(ReproductionOutcome::Unviable(_)) => "attempt unviable".to_owned(),
        Some(ReproductionOutcome::Born { child, .. }) => {
            format!("bore organism {}", grouped(child.get()))
        }
        Some(ReproductionOutcome::Rejected { candidates, .. }) => {
            format!("{candidates} candidates rejected")
        }
        Some(ReproductionOutcome::Refused { .. }) => "birth refused for capacity".to_owned(),
        None => "no reproduction stage".to_owned(),
    };
    let steps = if recent.steps == 1 {
        "last step".to_owned()
    } else {
        format!(
            "last {} steps",
            grouped(u64::try_from(recent.steps).unwrap_or(u64::MAX))
        )
    };
    let waste = if recent.byproduct_staged > 0.0 {
        format!(" · waste {}", decimal(recent.byproduct_staged, 3))
    } else {
        String::new()
    };
    let trophallaxis = if recent.trophallaxis != 0.0 {
        format!(" · trophallaxis {}", signed(recent.trophallaxis, 3))
    } else {
        String::new()
    };
    format!(
        "{steps}: uptake {} · maintenance {} · motion {}\n\
         emission {} · {births}{waste}{trophallaxis} · net {} · {reproduction}",
        signed(recent.uptake, 3),
        signed(-recent.maintenance, 3),
        signed(-recent.motion, 3),
        signed(-recent.emission, 3),
        signed(recent.net, 3),
    )
}

/// `value` to `places` decimals, or in scientific notation from 100,000.
fn decimal(value: f64, places: usize) -> String {
    if value.abs() >= 1e5 {
        format!("{value:.2e}")
    } else {
        format!("{value:.places$}")
    }
}

/// [`decimal`] with its sign.
fn signed(value: f64, places: usize) -> String {
    let text = decimal(value, places);
    if text.starts_with('-') {
        text
    } else {
        format!("+{text}")
    }
}

/// The smallest count [`grouped`] writes in scientific notation.
const TRILLION: u64 = 1_000_000_000_000;

/// `value` with its thousands separated by commas, or in scientific
/// notation from a trillion: no tick, identity or count of a run reaches
/// one, and the line stays bounded if one does.
fn grouped(value: u64) -> String {
    if value >= TRILLION {
        // Three significant digits are shown, so the cast loses nothing seen.
        return format!("{:.2e}", value as f64);
    }
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

#[cfg(test)]
mod source_editor_tests {
    use super::*;
    use flife_engine::SourceSnapshot;
    use flife_manim::{HUD_MAX_TRIANGLES, HUD_MAX_VERTICES, HUD_TEXT_POINTS, HudFont};

    #[test]
    fn source_overlay_distinguishes_observed_power_draft_and_drag_units() {
        assert!(source_lines(&SourceEditor::new(0, 80.0), None).contains("no sources"));
        let mut editor = SourceEditor::new(2, 80.0);
        editor.reload();
        assert_eq!(editor.request(), Some(0));
        editor.receive(
            0,
            Some(SourceSnapshot {
                source: 0,
                tick: Tick::new(12),
                center: [4.0, 8.0],
                power: 80.0,
                direction: [0.0; 32],
                sigma: 2.0,
            }),
        );
        editor.scale_power(false);
        let text = source_lines(&editor, Some([1.25, -2.5]));
        assert!(text.contains("source #0 of 2"), "{text}");
        assert!(text.contains("tick 12: 80"), "{text}");
        assert!(text.contains("draft: 40"), "{text}");
        assert!(text.contains("constant power"), "{text}");
        assert!(
            text.contains("world units; no direct energy transfer"),
            "{text}"
        );
        assert!(text.contains("ring: 1 sigma"), "{text}");

        // Lay out wide values and an actionable problem at both native
        // densities. The source panel replaces the organism inspector.
        let mut widest = SourceEditor::new(u32::MAX, 99_999.99);
        widest.cycle(false);
        let source = widest.request().expect("selected source");
        widest.receive(
            source,
            Some(SourceSnapshot {
                source,
                tick: Tick::new(999_999_999_999),
                center: [-99_999.99; 2],
                power: 99_999.99,
                direction: [0.0; 32],
                sigma: 99_999.99,
            }),
        );
        widest.use_material(None);
        let text = source_lines(&widest, Some([-99_999.99; 2]));
        let glyphs = text
            .chars()
            .filter(|character| !character.is_whitespace())
            .count();
        let font = HudFont::bundled().expect("bundled HUD font");
        for scale in [2.0, 3.0] {
            let laid = font
                .text(&text, HUD_TEXT_POINTS * scale)
                .expect("source panel lays out");
            assert_eq!(laid.glyphs(), glyphs, "{text}");
            assert_eq!(laid.refused(), 0, "{text}");
            assert_eq!(laid.left_out(), 0, "{text}");
            assert!(laid.vertices().len() <= HUD_MAX_VERTICES);
            assert!(laid.triangles().len() <= HUD_MAX_TRIANGLES);
        }
    }
}
