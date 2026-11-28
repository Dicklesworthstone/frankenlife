//! FL-034: a pipelined Studio ([`Studio::set_pipelined`]) prepares each
//! frame while FrankenManim's renderer draws the one before on a thread of
//! its own (`ThreeDPipeline`), and shows a frame one call later. It draws
//! what an unpipelined Studio draws. An offscreen Studio, pipelined and
//! recording its timeline, restyles, zooms, runs with the camera moving,
//! pauses and steps. Each frame it drew comes back from the timeline's
//! replay at the tick it showed, byte for byte, so every `Draw` record
//! sits where its frame's records end. A call completes the frame the call
//! before submitted, its prepare and device times with it;
//! [`Studio::drain`] completes the last. While a frame is in flight the
//! Studio cannot be unpipelined.
//!
//! No window opens: headless Metal. Without a Metal device the test
//! returns early.

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "test: a failure is a test failure; figures are printed"
)]

use std::hash::{DefaultHasher, Hash, Hasher};
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

use flife_core::ValidatedConfig;
use flife_studio::{
    ControllerChoice, KEY_C, KEY_DIGITS, KEY_PERIOD, KEY_SPACE, KEY_ZERO, Status, Studio,
    StudioOptions, Surface, TimelineRecord, read_timeline, replay,
};
use fmn_render::metal::{InputEvent, LogicalPoint, MetalRenderer, Modifiers, ScrollUnit};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");
const SIZE: [u32; 2] = [320, 200];

fn key(code: u16, text: &str) -> [InputEvent; 2] {
    [true, false].map(|pressed| InputEvent::Key {
        code,
        text: text.to_owned(),
        pressed,
        repeat: false,
        modifiers: Modifiers::NONE,
    })
}

fn scroll(at: [f64; 2], delta: f64) -> InputEvent {
    InputEvent::Scroll {
        delta: [0.0, delta],
        unit: ScrollUnit::Points,
        position: LogicalPoint { x: at[0], y: at[1] },
        modifiers: Modifiers::NONE,
    }
}

fn digest(bytes: &[u8]) -> u64 {
    let mut hasher = DefaultHasher::new();
    bytes.hash(&mut hasher);
    hasher.finish()
}

/// A pipelined, recording Studio and what it has recorded: its timeline,
/// with the session's statuses in, each drawn frame's tick and pixels'
/// hash, and the tick the frame in flight shows.
struct Recording {
    studio: Studio,
    records: Vec<TimelineRecord>,
    drawn: Vec<(u64, u64)>,
    statuses: Vec<Status>,
    in_flight: Option<u64>,
    calls: u64,
}

impl Recording {
    fn post(&mut self, events: impl IntoIterator<Item = InputEvent>) {
        for event in events {
            self.studio.post_input(event).expect("posts");
        }
    }

    fn frame(&mut self) {
        let frame = self.studio.frame().expect("a frame");
        self.calls += 1;
        self.records.extend(self.studio.take_recorded());
        for status in self.studio.take_statuses() {
            self.records.extend(TimelineRecord::status(&status));
            self.statuses.push(status);
        }
        // Offscreen, every call submits its frame and completes the one
        // the call before submitted: the first completes none.
        let completed = self
            .in_flight
            .replace(frame.shown.expect("an epoch is shown").tick.get());
        assert_eq!(frame.drawn, completed.is_some(), "call {}", self.calls);
        assert_eq!(frame.prepare.is_some(), frame.drawn, "call {}", self.calls);
        assert_eq!(frame.device.is_some(), frame.drawn, "call {}", self.calls);
        assert!(frame.outcome.is_none(), "offscreen");
        if let Some(tick) = completed {
            let pixels = self.studio.last_frame().expect("the frame read back");
            self.drawn.push((tick, digest(pixels.as_bytes())));
        } else {
            assert!(self.studio.last_frame().is_none(), "nothing read back yet");
        }
        assert!(
            self.studio.set_pipelined(false).is_err(),
            "a frame is in flight"
        );
    }

    /// Frames until `done` holds for the statuses so far, within 30 s.
    fn until(&mut self, what: &str, done: impl Fn(&[Status]) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !done(&self.statuses) {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            self.frame();
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

#[test]
fn a_pipelined_session_draws_and_replays_frame_for_frame() {
    if !MetalRenderer::is_available() {
        println!("no Metal device: skipped");
        return;
    }
    let config = ValidatedConfig::from_toml(PRESET).expect("the preset is valid");
    let options = StudioOptions {
        size: Some(SIZE),
        cpu_workers: NonZeroUsize::new(2),
        controllers: ControllerChoice::Cpu,
        surface: Surface::Offscreen {
            scale: NonZeroU32::new(2).expect("nonzero"),
        },
        record: true,
        ..StudioOptions::default()
    };
    let mut studio = Studio::open(&config, &options).expect("opens offscreen");
    assert!(!studio.pipelined(), "a Studio opens unpipelined");
    assert_eq!(studio.drain().expect("nothing in flight"), None);
    studio.set_pipelined(true).expect("nothing in flight");
    assert!(studio.pipelined());
    let mut recording = Recording {
        studio,
        records: Vec::new(),
        drawn: Vec::new(),
        statuses: Vec::new(),
        in_flight: None,
        calls: 0,
    };
    let centre = [160.0, 100.0];

    recording.frame();
    recording
        .studio
        .set_overlay("FrankenLife ■ pipelined", &[[230, 120, 40]])
        .expect("an overlay");
    recording.frame();
    // Key 3: the generation mapping; C: the field's composition.
    recording.post(key(KEY_DIGITS[2], "3"));
    recording.frame();
    recording.post(key(KEY_C, "c"));
    recording.frame();
    recording.post([scroll([100.0, 60.0], 40.0)]);
    recording.frame();
    // Run, the camera moving every third frame, then pause.
    recording.post(key(KEY_SPACE, " "));
    for index in 0..30 {
        if index % 3 == 0 {
            let delta = if index % 6 == 0 { 12.0 } else { -9.0 };
            recording.post([scroll(centre, delta)]);
        }
        recording.frame();
        std::thread::sleep(Duration::from_millis(12));
    }
    recording.post(key(KEY_SPACE, " "));
    recording.until("the pause", |statuses| {
        statuses
            .iter()
            .any(|status| matches!(status, Status::Paused { .. }))
    });
    recording.post(key(KEY_PERIOD, "."));
    let stepped = recording.statuses.len();
    recording.until("the step", |statuses| {
        statuses[stepped..]
            .iter()
            .any(|status| matches!(status, Status::Stepped { .. }))
    });
    recording.post(key(KEY_ZERO, "0"));
    for _ in 0..3 {
        recording.frame();
    }
    let Recording {
        mut studio,
        mut records,
        mut drawn,
        in_flight,
        calls,
        ..
    } = recording;
    // The last frame, still in flight, completed as the next call would.
    let drew = studio.drain().expect("drains").expect("a frame in flight");
    assert!(drew.drawn && drew.prepare.is_some() && drew.device.is_some());
    drawn.push((
        in_flight.expect("a frame in flight"),
        digest(studio.last_frame().expect("read back").as_bytes()),
    ));
    assert_eq!(studio.drain().expect("drained"), None);
    let tally = studio.tally();
    assert_eq!(tally.frames, calls);
    assert_eq!(tally.rendered, calls, "every call's frame was drawn");
    assert_eq!(drawn.len() as u64, calls);
    // Drained, it can be unpipelined, and then draws a frame in its call.
    studio.set_pipelined(false).expect("nothing in flight");
    let frame = studio.frame().expect("a frame");
    assert!(frame.drawn && frame.prepare.is_some());
    drawn.push((
        frame.shown.expect("shown").tick.get(),
        digest(studio.last_frame().expect("read back").as_bytes()),
    ));
    records.extend(studio.take_recorded());
    let closed = studio.close().expect("closes");
    records.push(TimelineRecord::end(&closed.session));

    let draws = records
        .iter()
        .filter(|record| matches!(record, TimelineRecord::Draw { .. }))
        .count();
    assert_eq!(draws, drawn.len());
    let moved = records
        .iter()
        .filter(|record| matches!(record, TimelineRecord::View { .. }))
        .count();
    println!(
        "{} records, {} frames drawn over {calls} pipelined calls, {moved} views",
        records.len(),
        drawn.len()
    );
    assert!(moved > 5, "the camera moved");

    let text: String = records
        .iter()
        .map(|record| serde_json::to_string(record).expect("a record") + "\n")
        .collect();
    let read = read_timeline(&text).expect("reads");
    let mut replayed_frames = 0_usize;
    replay(&config, &read, NonZeroUsize::new(2), |frame| {
        let index = usize::try_from(frame.frame).expect("an index");
        assert_eq!(index, replayed_frames, "frames in order");
        let (shown, hash) = drawn[index];
        assert_eq!(frame.tick.get(), shown, "frame {index}'s tick");
        assert_eq!(
            digest(frame.pixels.as_bytes()),
            hash,
            "frame {index}'s pixels"
        );
        replayed_frames += 1;
        Ok(())
    })
    .expect("replays");
    assert_eq!(replayed_frames, drawn.len());
}
