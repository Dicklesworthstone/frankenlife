//! FrankenLife's interactive Studio shell (FL-018, plan §13.6).
//!
//! The live world in a native window: FrankenManim's Metal 3D route draws
//! one particle cloud ([`flife_manim`]) straight into frankentorch's
//! `CAMetalLayer` drawable, and the window's real AppKit events arrive as
//! typed input. The process main thread owns the window, input, viewport
//! and presentation ([`Studio`]); the FL-014 session owner runs on its own
//! Asupersync thread ([`SessionThread`]) behind a bounded intent lane.
//!
//! Keys: Space runs or pauses, → or `.` steps one tick while paused, and
//! Esc or ⌘W closes. 1 to 7 colour the organisms by lineage, energy,
//! generation, motion, topology, chemical affinity, or lineage lit by
//! energy; R cycles the glow, raw and sphere looks, D switches points and density, and F shows or hides the
//! field.
//! The pointer reports the world point under it. Scrolling zooms about the
//! pointer, a primary drag pans across the torus's seams, a click selects
//! the organism drawn under it by identity, and 0 shows the whole torus
//! again (FL-020). E arms the energy brush, X the removal brush, M the
//! material brush (the selected organism's affinity direction) and I the
//! introduction brush; with one armed, a click becomes a world-space
//! command the session applies at its next open boundary, and the Studio
//! reports the tick it applied at and the energy it moved ([`brush`],
//! FL-022). G arms the measuring tool instead: a click or a drag places a
//! disk the session measures, changing nothing ([`measure`], plan §14.3's
//! temporary measurement region).
//!
//! The display runs one committed state behind the world: each new epoch's
//! organisms move from where the previous epoch had them, matched by
//! identity, over about the interval at which epochs arrive ([`Pacer`]),
//! and the organisms that died fade out (FL-020, plan §13.5).
//!
//! The clocks are honest (plan §12.2): a [`ClockMeter`] reads the achieved
//! scientific ticks per wall second and the simulation-time to wall-time
//! ratio beside the frames presented, which the binary reports while
//! `[presentation] show_clock_telemetry` is set. The window draws them,
//! what the session is doing and what a click will do as text in its
//! top-left corner ([`overlay_text`], [`Studio::set_overlay`]), and under
//! them the selected organism's last inspection ([`inspector_lines`]),
//! which [`Studio::inspect_selected`] refreshes.
//!
//! A recording Studio ([`StudioOptions::record`]) keeps its presentation
//! timeline: every change a frame makes to the view, and every frame drawn
//! ([`TimelineRecord`], FL-023, plan §13.8). [`replay`] steps the
//! configuration's world again with the session's commands at their ticks
//! (from the checkpoint a resumed Studio started from, which its timeline
//! names and pins, [`TimelineStart`]). It redraws each of those frames,
//! byte for byte, and closes on the world the Studio closed on. [`export`] writes a replay out through
//! FrankenManim's frame and encoding paths: each frame as a PNG, the
//! frames on a constant clock as y4m video (and, asked, that video as
//! H.264 MP4 through ffmpeg), and a manifest of their provenance (plan
//! §13.8's live capture).

#![forbid(unsafe_code)]

pub mod brush;
pub mod cellular_live;
mod clock;
mod controls;
mod export;
mod frames;
mod host;
mod keep;
pub mod measure;
pub mod memory;
mod overlay;
mod pacing;
mod session;
mod sources;
mod timeline;

pub use brush::{
    BRUSH_ENERGY, BRUSH_INTRODUCTION, BRUSH_RADIUS_POINTS, Brush, BrushSettings, ENERGY_STEPS,
    INTRODUCTION_STEPS, Preview, Stroke, Supplies, cell_region, clicked, drawing, drawn,
    material_for, preview, preview_region, stroke,
};
pub use clock::{ClockMeter, ClockReading, ControllerWork};
pub use controls::{
    CLICK_SLOP_POINTS, CameraMove, Controls, InputTally, Intent, KEY_8, KEY_9, KEY_B, KEY_C, KEY_D,
    KEY_DIGITS, KEY_E, KEY_EQUAL, KEY_ESCAPE, KEY_F, KEY_G, KEY_H, KEY_I, KEY_K, KEY_LEFT_BRACKET,
    KEY_M, KEY_MINUS, KEY_P, KEY_PERIOD, KEY_R, KEY_RIGHT, KEY_RIGHT_BRACKET, KEY_S, KEY_SLASH,
    KEY_SPACE, KEY_T, KEY_V2_DIGITS, KEY_W, KEY_X, KEY_ZERO, ZOOM_PER_LINE, ZOOM_PER_POINT,
    ZOOM_STEP_LIMIT, scroll_zoom,
};
pub use export::{
    CINEMA_4K, CINEMA_4K_SQUARE, CINEMA_1080P, CinemaOptions, ENCODED_FILE, EXPORT_SCHEMA,
    ExportManifest, ExportMode, ExportOptions, ExportedEncoding, ExportedFrame, ExportedVideo,
    MANIFEST_FILE, SimulationSample, VIDEO_FILE, export, export_cinema, export_cinema_streamed_mp4,
    parse_cinema_resolution, plan_simulation_samples, slot_counts,
};
pub use flife_backend_metal::ControllerChoice;
pub use flife_cli::{CameraKey, CameraPath, CameraView};
pub use flife_manim::{
    ColorMapping, FieldComponent, FieldMapping, FieldOverlayKind, Look, Motion, Particles, Style,
    V2ColorMapping,
};
pub use frames::{
    CameraInput, CameraTimes, FRAME_TIME_BUCKET, FRAME_TIME_RANGE, FrameTimeSummary, FrameTimes,
    MoveLatencyBound,
};
pub use host::{
    Frame, FrameDraw, FrameTally, PICK_RADIUS_POINTS, Resumed, STUDIO_SESSION, Studio,
    StudioClosed, StudioOptions, Surface,
};
pub use keep::Keeping;
pub use measure::{Disk, MeasurePreview};
pub use overlay::{
    BrushPreview, Inspected, Measuring, OverlayState, PANEL_ANCESTORS, Recent, Telemetry,
    field_key, inspector_lines, legends, measuring_lines, overlay_text, preview_line, recent,
    source_lines, telemetry_lines,
};
pub use pacing::{ARRIVAL_SMOOTHING, MOTION_MAX, Pacer};
pub use session::{End, INTENT_CAPACITY, OUTCOME_POLL, SessionThread, Status};
pub use sources::{SourceDraft, SourceEditor, source_displacement};
pub use timeline::{
    AppliedCommand, Exact, PlannedDraw, REPLAY_SLOTS, ReplayFrame, Replayed, TIMELINE_SCHEMA,
    TimelineCheckpoint, TimelineIntervention, TimelineProjection, TimelineRecord, TimelineRegion,
    TimelineStart, TimelineStyle, ValidatedTimeline, peak_observer_bytes, peak_observer_bytes_for,
    read_timeline, replay, validate_timeline, validate_v2_style, write_timeline_record,
};

/// The schema of the Studio's NDJSON records.
pub const STUDIO_SCHEMA: &str = "frankenlife.studio.v1";
