//! The Studio's honest clocks (plan §12.2): achieved scientific steps per
//! wall second and the simulation-time to wall-time ratio, beside the
//! presentation clock's frames, for `[presentation] show_clock_telemetry`.
//!
//! The scientific tick and the presentation clock are separate: the
//! display draws the latest committed world at its own rate, and a slow
//! world is reported slow, never stretched. A [`ClockMeter`] reads them
//! over windows of wall time: how far the session's committed tick (the
//! newest epoch in the render feed) and the presented frames advanced, how
//! far the shown epoch lags the committed one, and how many controller
//! evaluations the shown epoch's tally gained (plan §14.1).

use std::time::Instant;

use flife_core::{Tick, TickSpan, TimeStep};
use flife_render::{Metrics, Tally};
use serde::Serialize;

/// The clocks over one window of wall time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClockReading {
    /// Work over the displayed scientific boundaries, when both have a contiguous tally.
    pub controller_work: Option<ControllerWork>,
    /// The window's length in wall seconds.
    pub wall_seconds: f64,
    /// Scientific ticks committed in it.
    pub ticks: u64,
    /// Ticks committed per wall second.
    pub ticks_per_second: f64,
    /// Simulated seconds per wall second: the window's ticks times `Δt`,
    /// over its wall seconds. 1 is real time.
    pub simulation_rate: f64,
    /// Frames presented in it.
    pub frames: u64,
    /// Frames presented per wall second.
    pub frames_per_second: f64,
    /// The newest committed tick at its end.
    pub committed: Tick,
    /// The tick of the epoch shown at its end.
    pub shown: Option<Tick>,
    /// How many ticks the shown epoch is behind the committed one: the
    /// display's backlog.
    pub behind: Option<u64>,
    /// Controller evaluations in it: how far the shown epoch's count
    /// ([`flife_render::Tally::evaluations`]) advanced; `None` unless both
    /// ends had one.
    pub evaluations: Option<u64>,
    /// Controller evaluations per wall second.
    pub evaluations_per_second: Option<f64>,
}

/// Actual controller work between the two render epochs sampled by the clock (plan §19.5).
/// Equivalent sweeps use the mean input bank over these exact scientific ticks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ControllerWork {
    /// First input tick in the work interval.
    pub from_tick: u64,
    /// Committed boundary following the last input.
    pub to_tick: u64,
    /// Parameters evaluated by the due controllers.
    pub parameter_evaluations: u128,
    /// Actual parameter evaluations per wall second.
    pub parameter_evaluations_per_second: f64,
    /// Tick-mean input population. Absent when no scientific boundary advanced.
    pub mean_input_population: Option<f64>,
    /// Tick-mean input canonical parameter count.
    pub mean_input_parameters: Option<f64>,
    /// Individual evaluations per second divided by the tick-mean population.
    pub full_evaluations_per_second: Option<f64>,
    /// Parameter evaluations per second divided by the tick-mean parameter bank.
    pub parameter_sweeps_per_second: Option<f64>,
}

impl ControllerWork {
    fn between(open: (Tick, Tally), close: (Tick, Tally), seconds: f64) -> Option<Self> {
        let (from, a) = open;
        let (to, b) = close;
        if a.since != b.since {
            return None;
        }
        let ticks = to.get().checked_sub(from.get())?;
        let mean = |sum: u128| (ticks > 0).then(|| sum as f64 / ticks as f64);
        let population = mean(b.input_organism_ticks.checked_sub(a.input_organism_ticks)?);
        let parameters = mean(
            b.input_parameter_ticks
                .checked_sub(a.input_parameter_ticks)?,
        );
        let evaluations = b.evaluations.checked_sub(a.evaluations)?;
        let parameter_evaluations = b
            .parameter_evaluations
            .checked_sub(a.parameter_evaluations)?;
        let parameter_rate = parameter_evaluations as f64 / seconds;
        Some(Self {
            from_tick: from.get(),
            to_tick: to.get(),
            parameter_evaluations,
            parameter_evaluations_per_second: parameter_rate,
            mean_input_population: population,
            mean_input_parameters: parameters,
            full_evaluations_per_second: population
                .filter(|&n| n > 0.0)
                .map(|n| evaluations as f64 / seconds / n),
            parameter_sweeps_per_second: parameters
                .filter(|&n| n > 0.0)
                .map(|n| parameter_rate / n),
        })
    }
}

/// Where a window opened.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Mark {
    at: Instant,
    committed: Tick,
    presented: u64,
    evaluated: Option<u64>,
    tally: Option<(Tick, Tally)>,
}

/// Reads the clocks over successive windows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClockMeter {
    step: TimeStep,
    opened: Option<Mark>,
}

impl ClockMeter {
    /// A meter for a world of timestep `step` that has read nothing.
    #[must_use]
    pub const fn new(step: TimeStep) -> Self {
        Self { step, opened: None }
    }

    /// Read at `now`, with the session's newest committed tick
    /// `committed`, `presented` frames presented so far, the shown epoch's
    /// tick and the controller evaluations its tally counts, if it has one.
    /// The first read opens a window and returns `None`; each later one
    /// closes the window since the previous read into a reading and opens
    /// the next. A read no later than the window's start returns `None` and
    /// keeps the window open.
    pub fn read(
        &mut self,
        now: Instant,
        committed: Tick,
        presented: u64,
        shown: Option<Tick>,
        evaluated: Option<u64>,
    ) -> Option<ClockReading> {
        self.read_mark(
            Mark {
                at: now,
                committed,
                presented,
                evaluated,
                tally: None,
            },
            shown,
        )
    }

    /// Sample both clocks and actual neural work from the displayed epoch.
    pub fn read_epoch(
        &mut self,
        now: Instant,
        committed: Tick,
        presented: u64,
        shown: Option<Tick>,
        metrics: &Metrics,
    ) -> Option<ClockReading> {
        self.read_mark(
            Mark {
                at: now,
                committed,
                presented,
                evaluated: metrics.tally.map(|t| t.evaluations),
                tally: metrics.tally.map(|t| (metrics.tick, t)),
            },
            shown,
        )
    }

    fn read_mark(&mut self, mark: Mark, shown: Option<Tick>) -> Option<ClockReading> {
        let Mark {
            at: now,
            committed,
            presented,
            evaluated,
            tally,
        } = mark;
        let Some(opened) = self.opened else {
            self.opened = Some(mark);
            return None;
        };
        let wall_seconds = now.checked_duration_since(opened.at)?.as_secs_f64();
        if wall_seconds <= 0.0 {
            return None;
        }
        self.opened = Some(mark);
        // Both counters only advance; a counter that went back reads zero.
        let ticks = committed.get().saturating_sub(opened.committed.get());
        let frames = presented.saturating_sub(opened.presented);
        let evaluations = evaluated
            .zip(opened.evaluated)
            .map(|(now, then)| now.saturating_sub(then));
        let controller_work = opened
            .tally
            .zip(tally)
            .and_then(|(a, b)| ControllerWork::between(a, b, wall_seconds));
        Some(ClockReading {
            controller_work,
            wall_seconds,
            ticks,
            ticks_per_second: ticks as f64 / wall_seconds,
            simulation_rate: self.step.seconds(TickSpan::new(ticks)) / wall_seconds,
            frames,
            frames_per_second: frames as f64 / wall_seconds,
            committed,
            shown,
            behind: shown.map(|shown| committed.get().saturating_sub(shown.get())),
            evaluations,
            evaluations_per_second: evaluations.map(|count| count as f64 / wall_seconds),
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::float_cmp,
    reason = "test with exact known rates"
)]
mod tests {
    use super::*;

    #[test]
    fn equivalent_work_uses_the_input_banks_over_the_shown_interval() {
        let opening = Tally::from(Tick::new(7));
        // Two ticks, with changing population and topology banks, crossed in one render frame.
        let closing = Tally {
            evaluations: 6,
            parameter_evaluations: 80,
            input_organism_ticks: 10,
            input_parameter_ticks: 200,
            ..opening
        };
        let a = (Tick::new(20), opening);
        let b = (Tick::new(22), closing);
        let work = ControllerWork::between(a, b, 2.0).expect("contiguous work");
        assert_eq!(work.mean_input_population, Some(5.0));
        assert_eq!(work.mean_input_parameters, Some(100.0));
        assert_eq!(work.full_evaluations_per_second, Some(0.6));
        assert_eq!(work.parameter_sweeps_per_second, Some(0.4));
        assert_eq!(work.parameter_evaluations_per_second, 40.0);
        let paused = ControllerWork::between(b, b, 1.0).expect("paused");
        assert_eq!(paused.parameter_evaluations, 0);
        assert_eq!(paused.full_evaluations_per_second, None);
        assert_eq!(paused.parameter_sweeps_per_second, None);
        let restarted = (Tick::new(23), Tally::from(Tick::new(22)));
        assert!(ControllerWork::between(b, restarted, 1.0).is_none());
    }
}
