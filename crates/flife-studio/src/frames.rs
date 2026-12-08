//! Frame times (FL-024's G6 evidence, plan §13.7): how long each frame's
//! work takes, as a bounded histogram, so a run of any length reports its
//! percentiles in fixed memory; and a bound on a camera move's latency in a
//! window, whose input carries no event time ([`MoveLatencyBound`]).

use std::time::{Duration, Instant};

use flife_core::CoreError;
use serde::Serialize;

/// The histogram's resolution: a frame's time is counted in the bucket of
/// whole tenths of a millisecond below it.
pub const FRAME_TIME_BUCKET: Duration = Duration::from_micros(100);

/// The longest frame time the histogram resolves; longer frames are counted
/// above it, and the longest is kept exactly.
pub const FRAME_TIME_RANGE: Duration = Duration::from_secs(1);

const BUCKETS: usize = 10_000;

/// Each frame's time, counted in [`FRAME_TIME_BUCKET`]s up to
/// [`FRAME_TIME_RANGE`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameTimes {
    buckets: Vec<u64>,
    above: u64,
    frames: u64,
    longest: Duration,
}

/// A [`FrameTimes`]' percentiles ([`FrameTimes::percentile`]), in
/// milliseconds: each at most [`FRAME_TIME_BUCKET`] above the frame time
/// it stands for.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct FrameTimeSummary {
    /// Frames counted.
    pub frames: u64,
    /// The median.
    pub p50_ms: f64,
    /// The 95th percentile.
    pub p95_ms: f64,
    /// The 99th percentile.
    pub p99_ms: f64,
    /// The longest frame, exactly.
    pub max_ms: f64,
}

impl FrameTimes {
    /// An empty histogram.
    ///
    /// # Errors
    /// [`CoreError::AllocationFailed`] when its buckets cannot be reserved.
    pub fn new() -> Result<Self, CoreError> {
        let mut buckets = Vec::new();
        buckets
            .try_reserve_exact(BUCKETS)
            .map_err(|_| CoreError::AllocationFailed {
                buffer: "frame-time buckets",
                bytes: (BUCKETS * size_of::<u64>()) as u64,
            })?;
        buckets.resize(BUCKETS, 0);
        Ok(Self {
            buckets,
            above: 0,
            frames: 0,
            longest: Duration::ZERO,
        })
    }

    /// Count one frame that took `time`.
    pub fn record(&mut self, time: Duration) {
        self.frames += 1;
        self.longest = self.longest.max(time);
        let index = time.as_nanos() / FRAME_TIME_BUCKET.as_nanos();
        match usize::try_from(index) {
            Ok(index) if index < BUCKETS => self.buckets[index] += 1,
            _ => self.above += 1,
        }
    }

    /// Frames counted.
    #[must_use]
    pub const fn frames(&self) -> u64 {
        self.frames
    }

    /// The longest frame's time.
    #[must_use]
    pub const fn longest(&self) -> Duration {
        self.longest
    }

    /// The time a fraction `p` of frames take at most: the upper edge of
    /// the bucket holding the `⌈p · frames⌉`-th shortest frame (or the
    /// longest frame's time, when that is shorter), and the longest frame's
    /// time when that frame took [`FRAME_TIME_RANGE`] or more. `None`
    /// before a frame, or for a `p` outside (0, 1].
    #[must_use]
    pub fn percentile(&self, p: f64) -> Option<Duration> {
        if self.frames == 0 || !(p > 0.0 && p <= 1.0) {
            return None;
        }
        // The rank of the frame the percentile stands for, from 1.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "p is in (0, 1], so the rank is in [1, frames]"
        )]
        let rank = ((p * self.frames as f64).ceil() as u64).clamp(1, self.frames);
        let mut seen = 0;
        for (index, &count) in self.buckets.iter().enumerate() {
            seen += count;
            if seen >= rank {
                let edge = FRAME_TIME_BUCKET * u32::try_from(index + 1).unwrap_or(u32::MAX);
                return Some(edge.min(self.longest));
            }
        }
        Some(self.longest)
    }

    /// The median, 95th and 99th percentiles and the longest frame.
    /// `None` before a frame.
    #[must_use]
    pub fn summary(&self) -> Option<FrameTimeSummary> {
        let ms = |time: Duration| time.as_secs_f64() * 1e3;
        Some(FrameTimeSummary {
            frames: self.frames,
            p50_ms: ms(self.percentile(0.5)?),
            p95_ms: ms(self.percentile(0.95)?),
            p99_ms: ms(self.percentile(0.99)?),
            max_ms: ms(self.longest),
        })
    }
}

/// The earliest camera change that still awaits a draw.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum PendingMove {
    #[default]
    None,
    /// No earlier poll bounded the queue when the first poll moved the camera.
    BeforeFirstPoll,
    Since(Instant),
}

/// An upper bound on each drawn camera move's latency (FL-024's G6, plan
/// §13.7) where input carries no event time, as in a window.
///
/// A frame's poll drains every input event queued since the previous poll.
/// So an event a frame drains reached the Studio's queue after the previous
/// frame's poll began, and a camera move took at most from that poll to the
/// end of the frame that drew it. A frame that moved the view but was not
/// drawn hands its bound to the next drawn frame. Several moves drawn by one
/// frame give one bound, the earliest's.
///
/// What it leaves out: the window server's delivery before the event
/// reaches the Studio's queue, and the display's present and scan-out after
/// the frame's work.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MoveLatencyBound {
    /// When the latest frame polled its input.
    previous_poll: Option<Instant>,
    /// The start of the bound for the earliest move not yet drawn.
    pending: PendingMove,
}

impl MoveLatencyBound {
    /// No frame seen yet.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            previous_poll: None,
            pending: PendingMove::None,
        }
    }

    /// Account for a frame that polled its input at `polled` and ended its
    /// work at `ended`, whether a camera move changed its view (`moved`),
    /// and whether it was drawn.
    ///
    /// Returns the bound for the moves a drawn frame drew: from the poll
    /// before the one that drained the earliest of them to `ended`. `None`
    /// when it drew no move, and for a move in the first frame, before
    /// which no poll bounds the event's arrival.
    pub fn frame(
        &mut self,
        polled: Instant,
        ended: Instant,
        moved: bool,
        drawn: bool,
    ) -> Option<Duration> {
        let previous = self.previous_poll.replace(polled);
        if moved && self.pending == PendingMove::None {
            self.pending = previous.map_or(PendingMove::BeforeFirstPoll, PendingMove::Since);
        }
        if drawn && let PendingMove::Since(from) = std::mem::take(&mut self.pending) {
            return Some(ended.saturating_duration_since(from));
        }
        None
    }
}

/// Camera input drained while preparing one frame, retained until its draw is known.
#[derive(Debug, Clone, Copy)]
pub struct CameraInput {
    /// Before its call polled its input.
    pub polled: Instant,
    /// When this poll finished draining the input that changed its camera.
    pub observed: Option<Instant>,
    /// Known arrival for a posted probe. Native input has no arrival timestamp.
    pub posted: Option<Instant>,
}

/// Cumulative camera timings over successful presentations or offscreen readbacks.
#[derive(Debug)]
pub struct CameraTimes {
    /// Earliest change awaiting a draw. Occluded frames may coalesce.
    pending: Option<(Instant, Option<Instant>)>,
    bound: MoveLatencyBound,
    bounds: FrameTimes,
    response: FrameTimes,
    latency: FrameTimes,
}

impl CameraTimes {
    /// Empty histograms.
    ///
    /// # Errors
    /// Returns the bucket allocation error from [`FrameTimes::new`].
    pub fn new() -> Result<Self, CoreError> {
        Ok(Self {
            pending: None,
            bound: MoveLatencyBound::new(),
            bounds: FrameTimes::new()?,
            response: FrameTimes::new()?,
            latency: FrameTimes::new()?,
        })
    }

    /// Finish the submission that consumed `prepared`. Pass its own successful
    /// draw time, or `None` when that submission did not draw.
    pub fn account(&mut self, prepared: CameraInput, drawn_at: Option<Instant>) {
        if let Some(observed) = prepared.observed {
            self.pending.get_or_insert((observed, prepared.posted));
        }
        if let Some(took) = self.bound.frame(
            prepared.polled,
            drawn_at.unwrap_or(prepared.polled),
            prepared.observed.is_some(),
            drawn_at.is_some(),
        ) {
            self.bounds.record(took);
        }
        if let Some(drawn_at) = drawn_at
            && let Some((observed, posted)) = self.pending.take()
        {
            self.response.record(drawn_at.duration_since(observed));
            if let Some(at) = posted {
                self.latency.record(drawn_at.duration_since(at));
            }
        }
    }

    /// Observed input drain to draw, including any time awaiting a visible drawable.
    #[must_use]
    pub fn response(&self) -> Option<FrameTimeSummary> {
        self.response.summary()
    }

    /// Known probe arrival to draw.
    #[must_use]
    pub fn latency(&self) -> Option<FrameTimeSummary> {
        self.latency.summary()
    }

    /// Previous poll to draw, an upper bound on queue residence plus response.
    #[must_use]
    pub fn bound(&self) -> Option<FrameTimeSummary> {
        self.bounds.summary()
    }
}
