//! A sustained observation of a real native window. The feed counts the science
//! independently of display publication. Presentation times come from the return
//! of the native presentation call and include pacing and periods of occlusion.

use std::ops::Range;
use std::time::{Duration, Instant};

use flife_core::{CoreError, TickSpan, TimeStep};
use flife_render::feed::WorkWindow;
use flife_studio::{CameraInput, CameraTimes, FrameTimeSummary, FrameTimes, STUDIO_SCHEMA, Studio};
use serde::Serialize;

pub(super) struct LiveStudy {
    work: WorkWindow,
    warmup: Duration,
    duration: Duration,
    display: Presentations,
}

impl LiveStudy {
    pub(super) fn start(
        studio: &Studio,
        warmup: Duration,
        duration: Duration,
    ) -> Result<Self, CoreError> {
        let cadence = FrameTimes::new()?;
        let camera = CameraTimes::new()?;
        let work = studio.measure_work(warmup, duration)?;
        let display = Presentations {
            interval: work.interval(),
            previous: None,
            first: None,
            frames: 0,
            observed_camera_polls: 0,
            completed_camera_polls: 0,
            visible_camera_polls: 0,
            cadence,
            camera,
        };
        Ok(Self {
            work,
            warmup,
            duration,
            display,
        })
    }

    pub(super) fn deadline(&self) -> Instant {
        self.display.interval.end
    }

    pub(super) fn frame(
        &mut self,
        submitted: CameraInput,
        completed: Option<CameraInput>,
        drawn_at: Option<Instant>,
    ) {
        self.display.frame(submitted, completed, drawn_at);
    }

    pub(super) fn finish(self, step: TimeStep, window_closed: bool) -> LiveRecord {
        let (elapsed, work) = self.work.finish();
        let seconds = elapsed.as_secs_f64();
        let rate = |value: f64| (seconds > 0.0).then(|| value / seconds);
        let since_last = self.display.previous.unwrap_or(self.display.interval.start);
        let end = self.display.interval.start + elapsed;
        // Include leading and trailing waits, and the entire duration if occluded throughout.
        let longest_wait = self
            .display
            .cadence
            .longest()
            .max(end.saturating_duration_since(since_last))
            .max(self.display.first_wait());
        LiveRecord {
            schema: STUDIO_SCHEMA,
            record: "live-interval",
            stop: if window_closed {
                "window_closed"
            } else {
                "duration_reached"
            },
            warmup_seconds: self.warmup.as_secs_f64(),
            requested_seconds: self.duration.as_secs_f64(),
            measured_seconds: seconds,
            frames_presented: self.display.frames,
            frames_per_second: rate(self.display.frames as f64),
            inter_present: self.display.cadence.summary(),
            longest_without_present_ms: longest_wait.as_secs_f64() * 1e3,
            camera_changing_polls: self.display.observed_camera_polls,
            camera_polls_awaiting_presentation: self.display.observed_camera_polls
                - self.display.visible_camera_polls,
            camera_response: self.display.camera.response(),
            camera_latency_bound: self.display.camera.bound(),
            input_and_closing_tick: work.boundaries,
            ticks: work.ticks,
            ticks_per_second: rate(work.ticks as f64),
            simulation_seconds_per_wall_second: rate(step.seconds(TickSpan::new(work.ticks))),
            fully_evaluated_ticks: work.fully_evaluated_ticks,
            contiguous_reports: !work.discontinuous,
            live_range: work.live_range,
            input_mean_parameter_range: work.input_mean_parameter_range,
            organism_ticks: work.organism_ticks,
            parameter_ticks: work.parameter_ticks,
            evaluations: work.evaluations,
            parameter_evaluations: work.parameter_evaluations,
            births: work.births,
            deaths: work.deaths,
            refused_births: work.refused_births,
        }
    }
}

struct Presentations {
    interval: Range<Instant>,
    previous: Option<Instant>,
    first: Option<Instant>,
    frames: u64,
    observed_camera_polls: u64,
    completed_camera_polls: u64,
    visible_camera_polls: u64,
    cadence: FrameTimes,
    camera: CameraTimes,
}

impl Presentations {
    fn frame(
        &mut self,
        submitted: CameraInput,
        completed: Option<CameraInput>,
        drawn_at: Option<Instant>,
    ) {
        if submitted
            .observed
            .is_some_and(|at| self.interval.contains(&at))
        {
            self.observed_camera_polls += 1;
        }
        let Some(mut input) = completed else { return };
        let draw = drawn_at.filter(|at| self.interval.contains(at));
        input.observed = input.observed.filter(|at| self.interval.contains(at));
        self.completed_camera_polls += u64::from(input.observed.is_some());
        self.camera.account(input, draw);
        if let Some(at) = draw {
            // A successful frame also makes earlier occluded camera changes visible.
            self.visible_camera_polls = self.completed_camera_polls;
            self.first.get_or_insert(at);
            if let Some(previous) = self.previous.replace(at) {
                self.cadence.record(at.duration_since(previous));
            }
            self.frames += 1;
        }
    }

    fn first_wait(&self) -> Duration {
        self.first
            .map_or(Duration::ZERO, |at| at.duration_since(self.interval.start))
    }
}

#[derive(Serialize)]
pub(super) struct LiveRecord {
    schema: &'static str,
    record: &'static str,
    stop: &'static str,
    warmup_seconds: f64,
    requested_seconds: f64,
    measured_seconds: f64,
    frames_presented: u64,
    frames_per_second: Option<f64>,
    inter_present: Option<FrameTimeSummary>,
    longest_without_present_ms: f64,
    camera_changing_polls: u64,
    camera_polls_awaiting_presentation: u64,
    camera_response: Option<FrameTimeSummary>,
    camera_latency_bound: Option<FrameTimeSummary>,
    input_and_closing_tick: Option<[u64; 2]>,
    ticks: u64,
    ticks_per_second: Option<f64>,
    simulation_seconds_per_wall_second: Option<f64>,
    fully_evaluated_ticks: u64,
    contiguous_reports: bool,
    live_range: Option<[usize; 2]>,
    input_mean_parameter_range: Option<[f64; 2]>,
    organism_ticks: u128,
    parameter_ticks: u128,
    evaluations: u128,
    parameter_evaluations: u128,
    births: u128,
    deaths: u128,
    refused_births: u128,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(
        clippy::expect_used,
        clippy::float_cmp,
        reason = "exact integer millisecond fixture"
    )]
    fn paced_completions_include_occlusion_and_exclude_both_window_edges_correctly() {
        let t = Instant::now();
        let ms = |n| t + Duration::from_millis(n);
        let mut frames = Presentations {
            interval: ms(100)..ms(500),
            previous: None,
            first: None,
            frames: 0,
            observed_camera_polls: 0,
            completed_camera_polls: 0,
            visible_camera_polls: 0,
            cadence: FrameTimes::new().expect("cadence"),
            camera: CameraTimes::new().expect("camera"),
        };
        let input = |n, moved: bool| CameraInput {
            polled: ms(n),
            observed: moved.then_some(ms(n)),
            posted: None,
        };
        // The first call only submits. A delayed or occluded completion belongs
        // to the previous poll, including when the deadline passes in flight.
        frames.frame(input(75, true), None, None);
        frames.frame(input(90, true), Some(input(75, true)), Some(ms(90)));
        frames.frame(input(100, true), Some(input(90, true)), Some(ms(100)));
        frames.frame(input(110, true), Some(input(100, true)), None);
        frames.frame(input(275, false), Some(input(110, true)), None);
        frames.frame(input(480, true), Some(input(275, false)), Some(ms(300)));
        frames.frame(input(490, true), Some(input(480, true)), Some(ms(500)));
        assert_eq!(frames.observed_camera_polls, 4);
        assert_eq!(frames.visible_camera_polls, 2);
        assert_eq!(frames.completed_camera_polls, 3);
        assert_eq!(frames.frames, 2);
        assert!(frames.first_wait().is_zero());
        let cadence = frames.cadence.summary().expect("one interval");
        assert_eq!((cadence.frames, cadence.max_ms), (1, 200.0));
        let camera = frames
            .camera
            .response()
            .expect("one move from the interval");
        assert_eq!((camera.frames, camera.max_ms), (1, 200.0));
    }
}
