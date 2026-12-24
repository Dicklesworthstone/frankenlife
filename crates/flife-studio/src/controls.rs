//! Typed native input to Studio intents (plan §13.6).
//!
//! [`Controls`] is a pure state machine over the native host's
//! [`InputEvent`]s. It turns keys into [`Intent`]s for the session and keeps
//! what the presentation owner needs itself: the pointer, held buttons,
//! focus and the surface geometry. It turns pointer gestures into
//! [`CameraMove`]s, in logical points, which the presentation owner applies
//! to its viewport and hit tests (FL-020). Nothing here reaches the world: a
//! click of an armed [`Brush`] is a [`CameraMove::Brush`], which the
//! presentation owner maps through its viewport to a world-space
//! [`Stroke`](crate::Stroke) and offers the session as
//! [`Intent::Intervene`] (FL-022). A drag of the armed removal brush is a
//! [`CameraMove::Drawn`], the disk it drew, mapped the same way. An energy,
//! material or trail drag is [`CameraMove::DrawnRegion`], adding its total amount
//! across that disk. With the
//! measuring tool armed, a click or a drag places a disk to measure
//! instead, [`CameraMove::Measure`] (plan §14.3's temporary measurement
//! region), which the presentation owner offers the session as
//! [`Intent::Measure`].
//!
//! Pointer gestures:
//!
//! | Gesture | Move |
//! |---|---|
//! | primary drag (beyond [`CLICK_SLOP_POINTS`]) | pan: the world follows the pointer; with the energy, material or removal brush, or the measuring tool armed, draw its disk instead, centred where the press went down, out to where it is released |
//! | primary click (press and release within the slop) | select what is drawn under the press, or with a brush armed, brush there, or with the measuring tool armed, measure there |
//! | vertical scroll | zoom about the pointer by [`scroll_zoom`]; up zooms in |
//!
//! Keys, by virtual key code (`kVK_*`), so they do not depend on layout:
//!
//! | Key | Intent |
//! |---|---|
//! | Space | run or pause |
//! | → or `.` (held: repeats) | step one tick while paused |
//! | Esc, or ⌘W | close |
//! | 0 | the whole torus again (zoom 1, centred) |
//! | E | arm the energy brush, or disarm it (FL-022) |
//! | Shift+E | arm nutrient-field depletion, without removing organisms |
//! | Shift+R | arm trail-field depletion when `dual-carrier-trails` is enabled |
//! | X | arm the removal brush, or disarm it (FL-022) |
//! | M | arm the material brush, or disarm it (FL-022) |
//! | Shift+M | arm the trail-carrier brush when `dual-carrier-trails` is enabled; otherwise report its unavailability |
//! | I | arm the introduction brush, or disarm it (FL-022) |
//! | K | arm the selected-genome cloning brush, or disarm it (FL-022) |
//! | S | arm the source editor; click applies its draft, drag translates its path |
//! | `-` or `=` | halve or double the armed energy, material or trail brush's amount, or the introduction or cloning brush's own count, within [`ENERGY_STEPS`](crate::brush::ENERGY_STEPS) or [`INTRODUCTION_STEPS`](crate::brush::INTRODUCTION_STEPS) of its default (FL-022) |
//! | `/` | with the removal brush armed, send what it removes to the next disposition: recycled as a death's, dissipated, or taken out of the world ([`BrushSettings::next_disposition`]) (FL-022) |
//! | `[` or `]` with a depletion brush | decrease or increase the removed fraction in 25% steps |
//! | G | arm the measuring tool, or put it and its disk away (plan §14.3) |
//! | W | dump the selected organism's whole controller (FL-021) |
//! | T | track the selected organism, the camera keeping it centred, or stop (plan §14.3) |
//!
//! and, for the presentation owner alone (FL-019's [`Style`] and `V2-16`'s
//! modular `v2-visual-mappings` overlays):
//!
//! | Key | Style |
//! |---|---|
//! | 1 to 7 | colour by lineage, energy, generation, motion, topology, chemical affinity or lineage and energy |
//! | 8, 9 | when `v2-visual-mappings` is enabled: colour by recurrent cell state (`cell-state-v1`) or apical-basal polarity (`polarity-v1`); no-op on v1 or when disabled |
//! | R | glow, raw or sphere |
//! | D | points or density |
//! | F | field on or off |
//! | C | the field's energy, its chemical composition, or its chosen component, in turn ([`FieldMapping`](flife_manim::FieldMapping)); when `v2-visual-mappings` is enabled, also cycles `trail-carrier` and `vascular-conductance` ([`FieldMapping::next_v2`](flife_manim::FieldMapping::next_v2)) |
//! | `[` or `]` | the field's chosen component: shown, then the previous or next channel ([`FieldComponent`](flife_manim::FieldComponent)) |
//!
//! With the source editor armed, `[`/`]` select a source, `-`/`=` halve/double
//! its draft power and `/` copies the selected organism's chemical direction
//! into the draft. These keys change no science until a click applies it.

use flife_core::Tick;
use flife_core::ids::OrganismId;
use flife_manim::{ColorMapping, FieldComponent, FieldMapping, Look, Particles, Style, Viewport};
use fmn_render::metal::{
    ButtonSet, InputEvent, LogicalPoint, PointerButton, ScrollUnit, SurfaceMetrics,
};

use flife_engine::Disposition;

use crate::{Brush, BrushSettings, Status, Stroke};

/// `kVK_Space`.
pub const KEY_SPACE: u16 = 49;
/// `kVK_RightArrow`.
pub const KEY_RIGHT: u16 = 124;
/// `kVK_ANSI_Period`.
pub const KEY_PERIOD: u16 = 47;
/// `kVK_Escape`.
pub const KEY_ESCAPE: u16 = 53;
/// `kVK_ANSI_W`.
pub const KEY_W: u16 = 13;
/// `kVK_ANSI_8`, for [`ColorMapping::CellState`] when `v2-visual-mappings` is enabled.
pub const KEY_8: u16 = 28;
/// `kVK_ANSI_9`, for [`ColorMapping::Polarity`] when `v2-visual-mappings` is enabled.
pub const KEY_9: u16 = 25;
/// `kVK_ANSI_8` and `kVK_ANSI_9`, the two `V2-16` colour-mapping digit keys.
pub const KEY_V2_DIGITS: [u16; 2] = [KEY_8, KEY_9];
/// `kVK_ANSI_1` to `kVK_ANSI_9`, for [`ColorMapping::ALL`] in order (`8` and `9`
/// act only when `v2-visual-mappings` is enabled).
pub const KEY_DIGITS: [u16; 9] = [18, 19, 20, 21, 23, 22, 26, KEY_8, KEY_9];
/// `kVK_ANSI_R`.
pub const KEY_R: u16 = 15;
/// `kVK_ANSI_D`.
pub const KEY_D: u16 = 2;
/// `kVK_ANSI_F`.
pub const KEY_F: u16 = 3;
/// `kVK_ANSI_H`.
pub const KEY_H: u16 = 4;
/// `kVK_ANSI_C`.
pub const KEY_C: u16 = 8;
/// `kVK_ANSI_B`.
pub const KEY_B: u16 = 11;
/// `kVK_ANSI_S`.
pub const KEY_S: u16 = 1;
/// `kVK_ANSI_0`.
pub const KEY_ZERO: u16 = 29;
/// `kVK_ANSI_E`.
pub const KEY_E: u16 = 14;
/// `kVK_ANSI_X`.
pub const KEY_X: u16 = 7;
/// `kVK_ANSI_M`.
pub const KEY_M: u16 = 46;
/// `kVK_ANSI_I`.
pub const KEY_I: u16 = 34;
/// `kVK_ANSI_P`.
pub const KEY_P: u16 = 35;
/// `kVK_ANSI_K`.
pub const KEY_K: u16 = 40;
/// `kVK_ANSI_T`.
pub const KEY_T: u16 = 17;
/// `kVK_ANSI_G`.
pub const KEY_G: u16 = 5;
/// `kVK_ANSI_LeftBracket`.
pub const KEY_LEFT_BRACKET: u16 = 33;
/// `kVK_ANSI_RightBracket`.
pub const KEY_RIGHT_BRACKET: u16 = 30;
/// `kVK_ANSI_Minus`.
pub const KEY_MINUS: u16 = 27;
/// `kVK_ANSI_Equal`.
pub const KEY_EQUAL: u16 = 24;
/// `kVK_ANSI_Slash`.
pub const KEY_SLASH: u16 = 44;

/// How far, in logical points, a primary press may move and still be a
/// click; beyond it the press is a drag.
pub const CLICK_SLOP_POINTS: f64 = 4.0;
/// The zoom per point of precise (trackpad) vertical scroll, as a natural
/// logarithm: 100 points zoom by e.
pub const ZOOM_PER_POINT: f64 = 0.01;
/// The zoom per line of notched-wheel vertical scroll, as a natural
/// logarithm: one line is about 10.5 %.
pub const ZOOM_PER_LINE: f64 = 0.1;
/// The largest zoom one scroll event may make, as a natural logarithm.
pub const ZOOM_STEP_LIMIT: f64 = 8.0;

/// The zoom factor of a vertical scroll of `delta_y` in `unit`: positive
/// (up) zooms in, negative out; `exp(rate · delta_y)`, the exponent limited
/// to ±[`ZOOM_STEP_LIMIT`]. `None` for no movement or a non-finite delta.
#[must_use]
pub fn scroll_zoom(delta_y: f64, unit: ScrollUnit) -> Option<f64> {
    if !delta_y.is_finite() || delta_y == 0.0 {
        return None;
    }
    let rate = match unit {
        ScrollUnit::Points => ZOOM_PER_POINT,
        ScrollUnit::Lines => ZOOM_PER_LINE,
    };
    Some(
        (rate * delta_y)
            .clamp(-ZOOM_STEP_LIMIT, ZOOM_STEP_LIMIT)
            .exp(),
    )
}

/// A camera or selection change for the presentation owner, in the logical
/// points the window reports.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CameraMove {
    /// Zoom by `factor` about the logical point `anchor`, keeping the world
    /// under it.
    Zoom {
        /// The pointer.
        anchor: LogicalPoint,
        /// Above 1 zooms in.
        factor: f64,
    },
    /// The pointer dragged by `delta` logical points: the world follows.
    Pan {
        /// Right and down are positive.
        delta: [f64; 2],
    },
    /// The whole torus again.
    Reset,
    /// Select what is drawn under the logical point `at`, or nothing.
    Select {
        /// Where the click pressed.
        at: LogicalPoint,
    },
    /// Apply `brush` under the logical point `at` (FL-022).
    Brush {
        /// Where the click pressed.
        at: LogicalPoint,
        /// The brush armed then.
        brush: Brush,
        /// The brushes' amounts and disposition then: a key pressed after
        /// the click, in the same poll, does not change what it applies.
        settings: BrushSettings,
    },
    /// Measure a disk (plan §14.3's temporary measurement region): the
    /// removal brush's click disk under the logical point `center`, or with
    /// an `edge`, the disk a drag drew, centred under `center` with its
    /// radius on screen the drag's length.
    Measure {
        /// Where the click or the drag pressed.
        center: LogicalPoint,
        /// Where a drag was released; `None` for a click.
        edge: Option<LogicalPoint>,
    },
    /// Apply the removal brush's disk drawn by a drag (FL-022, plan §2.2's
    /// "draw an intervention region"): centred under the logical point
    /// `center`, its radius on screen the drag's length.
    Drawn {
        /// Where the drag pressed.
        center: LogicalPoint,
        /// Where it was released: on the disk's edge.
        edge: LogicalPoint,
        /// Where the removal brush sent what it removes at the release.
        disposition: Disposition,
    },
    /// Apply a field brush across the disk drawn by a drag, with the same
    /// geometry as [`Self::Drawn`]. Adds one total energy amount or removes
    /// the captured fraction of the chosen carrier.
    DrawnRegion {
        /// Where the drag pressed.
        center: LogicalPoint,
        /// Where it was released: on the disk's edge.
        edge: LogicalPoint,
        /// The field brush that drew it.
        brush: Brush,
        /// The amount or fraction at release, unaffected by later keys in the poll.
        settings: BrushSettings,
    },
    /// Dump the selected organism's whole controller (FL-021, plan §14.2's
    /// on-demand weight dump): the presentation owner asks the session for
    /// whatever is selected when it takes the move.
    Weights,
    /// Track the selected organism, or stop tracking (plan §14.3's
    /// camera-follow target): while tracking, the presentation owner centres
    /// its view on the selected organism where each frame draws it, at the
    /// zoom it has. A pan, a reset or losing the selection stops it.
    Track,
    /// Read the source editor's selected source at a committed boundary.
    InspectSource,
    /// Select the adjacent source, wrapping within the world's source count.
    CycleSource {
        /// Next (`true`) or previous (`false`) source.
        next: bool,
    },
    /// Change the source editor's draft, without submitting a command.
    SourcePower {
        /// Double (`true`) or halve (`false`) its total power.
        up: bool,
    },
    /// Copy the selected organism's chemical direction into the source draft.
    SourceMaterial,
    /// Translate the selected source's whole path by the world-space delta
    /// represented by this drag. The host fixes the payload at release.
    ShiftSource {
        /// Where the press began in logical points.
        from: LogicalPoint,
        /// Where it was released in logical points.
        to: LogicalPoint,
    },
}

/// What the presentation owner asks of the session.
#[derive(Debug, Clone, Copy, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "a material stroke's 32 components keep the intent `Copy` and unboxed; the lane holds 16"
)]
pub enum Intent {
    /// Run until paused.
    Resume,
    /// Pause at the next committed boundary.
    Pause,
    /// Advance one tick while paused.
    Step,
    /// Inspect an organism selected on screen (FL-021): a bounded snapshot
    /// of it at the session's committed boundary. The presentation owner
    /// sends this on a selection, not on a key.
    Inspect {
        /// The selected organism.
        organism: OrganismId,
        /// The source tick of the epoch it was selected on. A running
        /// session's committed boundary can be past it.
        seen: Tick,
    },
    /// Read one source for the source editor; never read all sources or
    /// copy the field for a presentation frame.
    InspectSource {
        /// The zero-based source identity.
        source: u32,
        /// The source tick of the shown epoch when it was requested.
        seen: Tick,
    },
    /// Follow an organism's line of descent (plan §2.2, "Follow
    /// descendants of a selected organism"): from the session's committed
    /// boundary on, when the organism that has the line dies the line
    /// passes to its heir, which the session's epochs then name. The
    /// presentation owner sends this on a selection, with
    /// [`Intent::Inspect`], and while it tracks hands its selection to the
    /// heir as the epoch it shows names one.
    Follow {
        /// The selected organism.
        organism: OrganismId,
        /// The source tick of the epoch it was selected on.
        seen: Tick,
    },
    /// Dump an organism's whole controller (FL-021, plan §14.2): its
    /// genome's parameters at the session's committed boundary. The
    /// presentation owner sends this for the selected organism on a
    /// [`CameraMove::Weights`].
    DumpWeights {
        /// The selected organism.
        organism: OrganismId,
        /// The source tick of the epoch it was shown on.
        seen: Tick,
    },
    /// Measure a disk of the world (plan §14.3's temporary measurement
    /// region): what it holds at the session's committed boundary. The
    /// presentation owner sends this when the measuring tool places a disk,
    /// and again to read it as the world moves on; nothing is submitted.
    Measure {
        /// The disk's centre, a world position.
        center: [f64; 2],
        /// Its radius in world units.
        radius: f64,
        /// The source tick of the epoch it was placed or measured on.
        seen: Tick,
    },
    /// Apply a brush's stroke (FL-022): submitted as a command for the next
    /// boundary not yet sealed. The presentation owner sends this on a
    /// brush click, not on a key.
    Intervene {
        /// The world-space stroke.
        stroke: Stroke,
        /// The source tick of the epoch it was made on.
        seen: Tick,
    },
    /// Close the session.
    Close,
}

/// Counts of every typed input event the controls have seen, by kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InputTally {
    /// Pointer motion.
    pub pointer_moves: u64,
    /// Button presses and releases.
    pub buttons: u64,
    /// Scrolls.
    pub scrolls: u64,
    /// Key downs and ups.
    pub keys: u64,
    /// Modifier changes.
    pub modifier_changes: u64,
    /// Focus gained.
    pub focus_gained: u64,
    /// Focus lost.
    pub focus_lost: u64,
    /// Pointer capture lost.
    pub capture_lost: u64,
    /// Surface geometry changes.
    pub resizes: u64,
    /// Camera and selection moves made.
    pub moves: u64,
}

/// What a drag draws a disk for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Drawer {
    /// The brush's disk, to add energy or material, or remove organisms.
    Brush(Brush),
    /// The measuring tool's, to measure.
    Measuring,
}

/// The presentation owner's input state.
#[derive(Debug, Clone, Default)]
pub struct Controls {
    running: bool,
    run: Option<u64>,
    close: bool,
    focused: bool,
    pointer: Option<LogicalPoint>,
    buttons: ButtonSet,
    metrics: Option<SurfaceMetrics>,
    tally: InputTally,
    style: Style,
    /// Where the primary button went down, while it is held.
    press: Option<LogicalPoint>,
    /// Whether the held press has moved beyond the click slop.
    dragging: bool,
    /// What that drag draws a disk for rather than panning: the removal
    /// brush or the measuring tool, whichever was armed when it left the
    /// slop. Only a release with that one still armed takes the disk.
    drawing: Option<Drawer>,
    moves: Vec<CameraMove>,
    /// The armed brush: a click brushes instead of selecting.
    brush: Option<Brush>,
    /// Whether the measuring tool is armed: a click or a drag measures
    /// instead of selecting. Never with a brush armed.
    measuring: bool,
    /// The brushes' amounts and the removal's disposition, which `-`, `=`
    /// and `/` change; kept while a brush is disarmed.
    settings: BrushSettings,
    /// The field component C and the bracket keys show: the last chosen.
    component: FieldComponent,
    /// Whether `V2-16` (`v2-visual-mappings`) keys `8`, `9` and extended `C`
    /// field overlays are enabled for this world. Always `false` on v1 or
    /// when `--disable v2-visual-mappings` is set.
    v2_visual_enabled: bool,
    /// Whether this world's model has the Carrier-1 trail field. Independent
    /// of the optional V2 presentation mappings.
    trail_enabled: bool,
    /// The last trail-brush request was unavailable. The host presents this
    /// through the normal brush preview until another tool is selected.
    unavailable_trail: Option<Brush>,
}

impl Controls {
    /// Paused, unfocused, with no geometry yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply one event in delivery order, returning the intent it makes.
    pub fn apply(&mut self, event: &InputEvent) -> Option<Intent> {
        match event {
            InputEvent::PointerMoved {
                position, buttons, ..
            } => {
                self.tally.pointer_moves += 1;
                let last = self.pointer.replace(*position);
                self.buttons = *buttons;
                self.drag(*position, last);
                None
            }
            InputEvent::Button {
                button,
                pressed,
                position,
                ..
            } => {
                self.tally.buttons += 1;
                self.pointer = Some(*position);
                self.buttons = if *pressed {
                    self.buttons.with(*button)
                } else {
                    self.buttons.without(*button)
                };
                if *button == PointerButton::Primary {
                    self.press_or_release(*pressed, *position);
                }
                None
            }
            InputEvent::Scroll {
                delta,
                unit,
                position,
                ..
            } => {
                self.tally.scrolls += 1;
                self.pointer = Some(*position);
                if let Some(factor) = scroll_zoom(delta[1], *unit) {
                    self.push(CameraMove::Zoom {
                        anchor: *position,
                        factor,
                    });
                }
                None
            }
            InputEvent::Key {
                code,
                pressed,
                repeat,
                modifiers,
                ..
            } => {
                self.tally.keys += 1;
                if !*pressed {
                    return None;
                }
                match *code {
                    KEY_SPACE if !*repeat && !modifiers.command => {
                        self.running = !self.running;
                        Some(if self.running {
                            Intent::Resume
                        } else {
                            Intent::Pause
                        })
                    }
                    KEY_RIGHT | KEY_PERIOD if !self.running && !modifiers.command => {
                        Some(Intent::Step)
                    }
                    KEY_ESCAPE => self.request_close(),
                    KEY_W if modifiers.command => self.request_close(),
                    _ if *repeat || modifiers.command => None,
                    KEY_ZERO => {
                        self.push(CameraMove::Reset);
                        None
                    }
                    KEY_E if modifiers.shift => {
                        self.lose_press();
                        self.arm(Brush::DepleteNutrient);
                        None
                    }
                    KEY_R if modifiers.shift => {
                        self.arm_trail(Brush::DepleteTrail);
                        None
                    }
                    KEY_E => {
                        self.arm(Brush::Energy);
                        None
                    }
                    KEY_X => {
                        self.arm(Brush::Removal);
                        None
                    }
                    KEY_M if modifiers.shift => {
                        self.arm_trail(Brush::Trail);
                        None
                    }
                    KEY_M => {
                        self.arm(Brush::Material);
                        None
                    }
                    KEY_I => {
                        self.arm(Brush::Introduction);
                        None
                    }
                    KEY_K => {
                        self.arm(Brush::Cloning);
                        None
                    }
                    KEY_S => {
                        // A press made for another tool must not turn
                        // into a source edit on release, or vice versa.
                        self.lose_press();
                        self.arm(Brush::Source);
                        if self.brush == Some(Brush::Source) {
                            self.push(CameraMove::InspectSource);
                        }
                        None
                    }
                    KEY_MINUS | KEY_EQUAL => {
                        if self.brush == Some(Brush::Source) {
                            self.push(CameraMove::SourcePower {
                                up: *code == KEY_EQUAL,
                            });
                        } else if let Some(brush) = self.brush {
                            self.settings = self.settings.scaled(brush, *code == KEY_EQUAL);
                        }
                        None
                    }
                    KEY_SLASH => {
                        if self.brush == Some(Brush::Removal) {
                            self.settings = self.settings.next_disposition();
                        } else if self.brush == Some(Brush::Source) {
                            self.push(CameraMove::SourceMaterial);
                        }
                        None
                    }
                    KEY_LEFT_BRACKET | KEY_RIGHT_BRACKET if self.brush == Some(Brush::Source) => {
                        // Do not apply a held drag to a different source
                        // from the one selected when the press began.
                        self.lose_press();
                        self.push(CameraMove::CycleSource {
                            next: *code == KEY_RIGHT_BRACKET,
                        });
                        None
                    }
                    KEY_LEFT_BRACKET | KEY_RIGHT_BRACKET
                        if matches!(
                            self.brush,
                            Some(Brush::DepleteNutrient | Brush::DepleteTrail)
                        ) =>
                    {
                        if let Some(brush) = self.brush {
                            self.settings = self
                                .settings
                                .adjusted_depletion(brush, *code == KEY_RIGHT_BRACKET);
                        }
                        None
                    }
                    KEY_G => {
                        if matches!(
                            self.brush,
                            Some(
                                Brush::Source
                                    | Brush::Trail
                                    | Brush::DepleteNutrient
                                    | Brush::DepleteTrail
                            )
                        ) {
                            self.lose_press();
                        }
                        self.measuring = !self.measuring;
                        self.unavailable_trail = None;
                        if self.measuring {
                            self.brush = None;
                        }
                        None
                    }
                    KEY_W => {
                        self.push(CameraMove::Weights);
                        None
                    }
                    KEY_T => {
                        self.push(CameraMove::Track);
                        None
                    }
                    code => {
                        self.restyle(code);
                        None
                    }
                }
            }
            InputEvent::ModifiersChanged { .. } => {
                self.tally.modifier_changes += 1;
                None
            }
            InputEvent::FocusGained => {
                self.tally.focus_gained += 1;
                self.focused = true;
                None
            }
            InputEvent::FocusLost => {
                self.tally.focus_lost += 1;
                self.focused = false;
                // The window gets no release once it has lost focus, so a
                // press still held is lost, as with a lost capture.
                self.lose_press();
                None
            }
            InputEvent::PointerCaptureLost { .. } => {
                self.tally.capture_lost += 1;
                self.lose_press();
                None
            }
            InputEvent::Resized(metrics) => {
                self.tally.resizes += 1;
                self.metrics = Some(*metrics);
                None
            }
        }
    }

    fn push(&mut self, change: CameraMove) {
        self.tally.moves += 1;
        self.moves.push(change);
    }

    /// The primary button went down (start a press) or up (a press that
    /// never left the slop is a click; a drag drawing a brush's
    /// disk applies it, if that brush is still armed, and one drawing the
    /// measuring tool's measures it, if that tool is still armed: never
    /// the one's disk by the other).
    fn press_or_release(&mut self, pressed: bool, position: LogicalPoint) {
        let drawing = self.drawing.take();
        if pressed {
            self.press = Some(position);
            self.dragging = false;
            return;
        }
        if let Some(at) = self.press.take() {
            if !self.dragging {
                self.push(match (self.brush, self.measuring) {
                    (Some(brush), _) => CameraMove::Brush {
                        at,
                        brush,
                        settings: self.settings,
                    },
                    (None, true) => CameraMove::Measure {
                        center: at,
                        edge: None,
                    },
                    (None, false) => CameraMove::Select { at },
                });
            } else if let Some(Drawer::Brush(brush)) = drawing
                && self.brush == Some(brush)
            {
                match brush {
                    Brush::Removal => self.push(CameraMove::Drawn {
                        center: at,
                        edge: position,
                        disposition: self.settings.disposition(),
                    }),
                    Brush::Energy
                    | Brush::Material
                    | Brush::Trail
                    | Brush::DepleteNutrient
                    | Brush::DepleteTrail => self.push(CameraMove::DrawnRegion {
                        center: at,
                        edge: position,
                        brush,
                        settings: self.settings,
                    }),
                    Brush::Source => self.push(CameraMove::ShiftSource {
                        from: at,
                        to: position,
                    }),
                    Brush::Introduction | Brush::Cloning => {}
                }
            } else if drawing == Some(Drawer::Measuring) && self.measuring {
                self.push(CameraMove::Measure {
                    center: at,
                    edge: Some(position),
                });
            }
        }
        self.dragging = false;
    }

    /// Arm `brush`, putting the measuring tool away, or disarm it if it is
    /// the one armed.
    fn arm(&mut self, brush: Brush) {
        if matches!(
            self.brush,
            Some(Brush::Source | Brush::Trail | Brush::DepleteNutrient | Brush::DepleteTrail)
        ) {
            self.lose_press();
        }
        self.unavailable_trail = None;
        self.measuring = false;
        self.brush = if self.brush == Some(brush) {
            None
        } else {
            Some(brush)
        };
    }

    /// A missing carrier disarms the previous tool and cancels its gesture.
    /// The preview names the operation that was actually requested.
    fn arm_trail(&mut self, brush: Brush) {
        self.lose_press();
        if self.trail_enabled {
            self.arm(brush);
        } else {
            self.brush = None;
            self.measuring = false;
            self.unavailable_trail = Some(brush);
        }
    }

    /// Whether the measuring tool is armed (plan §14.3).
    #[must_use]
    pub const fn measuring(&self) -> bool {
        self.measuring
    }

    /// The armed brush, if any.
    #[must_use]
    pub const fn brush(&self) -> Option<Brush> {
        self.brush
    }

    /// The brushes' amounts and the removal's disposition now: what a click
    /// or a release would apply.
    #[must_use]
    pub const fn settings(&self) -> BrushSettings {
        self.settings
    }

    /// The logical press point while the source tool is drawing a path
    /// translation. A tool/source change, focus loss or release clears
    /// it; ordinary region previews stay separate.
    #[must_use]
    pub fn source_drag(&self) -> Option<[f64; 2]> {
        if self.brush == Some(Brush::Source) && self.drawing == Some(Drawer::Brush(Brush::Source)) {
            self.press.map(|point| [point.x, point.y])
        } else {
            None
        }
    }

    /// Pointer motion while the primary press is held: once beyond the
    /// slop it is a drag, panning by the whole motion since the press and
    /// then by each move. With the energy, material or removal brush, or the measuring tool
    /// armed as it leaves the slop, it draws a disk instead and pans
    /// nothing.
    fn drag(&mut self, position: LogicalPoint, last: Option<LogicalPoint>) {
        let Some(press) = self.press else {
            return;
        };
        if !self.buttons.contains(PointerButton::Primary) || self.drawing.is_some() {
            return;
        }
        let from = if self.dragging {
            match last {
                Some(last) => last,
                None => return,
            }
        } else {
            let (dx, dy) = (position.x - press.x, position.y - press.y);
            let distance = dx.hypot(dy);
            if !(distance.is_finite() && distance > CLICK_SLOP_POINTS) {
                return;
            }
            self.dragging = true;
            self.drawing = match (self.brush, self.measuring) {
                (
                    Some(
                        brush @ (Brush::Energy
                        | Brush::Material
                        | Brush::Trail
                        | Brush::DepleteNutrient
                        | Brush::DepleteTrail
                        | Brush::Removal
                        | Brush::Source),
                    ),
                    _,
                ) => Some(Drawer::Brush(brush)),
                (None, true) => Some(Drawer::Measuring),
                _ => None,
            };
            if self.drawing.is_some() {
                return;
            }
            press
        };
        let delta = [position.x - from.x, position.y - from.y];
        if delta.iter().all(|value| value.is_finite()) && delta != [0.0, 0.0] {
            self.push(CameraMove::Pan { delta });
        }
    }

    /// Take the camera and selection moves made since the last take, in
    /// the order they were made.
    pub fn take_moves(&mut self) -> std::vec::Drain<'_, CameraMove> {
        self.moves.drain(..)
    }

    /// Reserve room for `capacity` moves, so draining one poll's events
    /// (each makes at most one move) never allocates.
    ///
    /// # Errors
    /// [`flife_core::CoreError::AllocationFailed`] when it cannot be
    /// reserved.
    pub fn reserve_moves(&mut self, capacity: usize) -> Result<(), flife_core::CoreError> {
        let wanted = capacity.saturating_sub(self.moves.len());
        self.moves
            .try_reserve_exact(wanted)
            .map_err(|_| flife_core::CoreError::AllocationFailed {
                buffer: "studio camera moves",
                bytes: u64::try_from(capacity.saturating_mul(size_of::<CameraMove>()))
                    .unwrap_or(u64::MAX),
            })
    }

    /// Whether a primary press is dragging.
    #[must_use]
    pub const fn dragging(&self) -> bool {
        self.dragging
    }

    /// Forget the held buttons and the press: a lost press is neither a
    /// click nor the rest of a drag, and draws no disk.
    fn lose_press(&mut self) {
        self.buttons = ButtonSet::EMPTY;
        self.press = None;
        self.dragging = false;
        self.drawing = None;
    }

    /// Where the drag drawing a disk pressed, its centre, while it is held
    /// and the brush or the measuring tool that draws it is still
    /// armed: a release then applies the brush ([`CameraMove::Drawn`],
    /// [`CameraMove::DrawnRegion`])
    /// or measures the disk ([`CameraMove::Measure`]).
    #[must_use]
    pub const fn drawing(&self) -> Option<LogicalPoint> {
        match (self.drawing, self.brush, self.measuring) {
            (Some(Drawer::Brush(Brush::Removal)), Some(Brush::Removal), _)
            | (Some(Drawer::Brush(Brush::Energy)), Some(Brush::Energy), _)
            | (Some(Drawer::Brush(Brush::Material)), Some(Brush::Material), _)
            | (Some(Drawer::Brush(Brush::Trail)), Some(Brush::Trail), _)
            | (Some(Drawer::Brush(Brush::DepleteNutrient)), Some(Brush::DepleteNutrient), _)
            | (Some(Drawer::Brush(Brush::DepleteTrail)), Some(Brush::DepleteTrail), _)
            | (Some(Drawer::Measuring), None, true) => self.press,
            _ => None,
        }
    }

    /// A style key's change, if `code` is one.
    fn restyle(&mut self, code: u16) {
        if let Some(slot) = KEY_DIGITS.iter().position(|&digit| digit == code) {
            let mapping = ColorMapping::ALL[slot];
            if !mapping.is_v2() || self.v2_visual_enabled {
                self.style.mapping = mapping;
            }
            return;
        }
        match code {
            KEY_R => {
                self.style.look = match self.style.look {
                    Look::Glow => Look::Raw,
                    Look::Raw => Look::Sphere,
                    Look::Sphere => Look::Glow,
                };
            }
            KEY_D => {
                self.style.particles = match self.style.particles {
                    Particles::Points => Particles::Density,
                    Particles::Density => Particles::Points,
                };
            }
            KEY_F => self.style.field = !self.style.field,
            KEY_C => {
                self.style.field_mapping = if self.v2_visual_enabled {
                    self.style.field_mapping.next_v2(self.component)
                } else {
                    self.style.field_mapping.next(self.component)
                };
            }
            KEY_LEFT_BRACKET | KEY_RIGHT_BRACKET => {
                // The first press shows the chosen component; later ones
                // step through the channels.
                if self.style.field_mapping.component().is_some() {
                    self.component = if code == KEY_RIGHT_BRACKET {
                        self.component.next()
                    } else {
                        self.component.previous()
                    };
                }
                self.style.field_mapping = FieldMapping::Component(self.component);
            }
            _ => {}
        }
    }

    /// The style the presentation owner should draw in.
    #[must_use]
    pub const fn style(&self) -> Style {
        self.style
    }

    /// Start from `style`, as the Studio opens; a component it shows is
    /// the chosen one.
    pub const fn set_style(&mut self, style: Style) {
        self.style = style;
        if let Some(component) = style.field_mapping.component() {
            self.component = component;
        }
    }

    /// Whether `V2-16` (`v2-visual-mappings`) keys `8`, `9` and extended `C`
    /// field overlays are enabled.
    #[must_use]
    pub const fn v2_visual_enabled(&self) -> bool {
        self.v2_visual_enabled
    }

    /// Whether this world supports scientific trail-carrier interventions.
    #[must_use]
    pub const fn trail_enabled(&self) -> bool {
        self.trail_enabled
    }

    /// Whether the preview should explain an unavailable trail-brush request.
    #[must_use]
    pub const fn trail_unavailable(&self) -> bool {
        matches!(self.unavailable_trail, Some(Brush::Trail))
    }

    /// Whether a requested trail-depletion operation lacks its field carrier.
    #[must_use]
    pub const fn trail_depletion_unavailable(&self) -> bool {
        matches!(self.unavailable_trail, Some(Brush::DepleteTrail))
    }

    /// Configure trail-brush capability from the world's `dual-carrier-trails`
    /// model feature. Disabling an armed trail brush discards its held gesture.
    pub fn set_trail_enabled(&mut self, enabled: bool) {
        self.trail_enabled = enabled;
        if enabled {
            self.unavailable_trail = None;
        } else if matches!(self.brush, Some(Brush::Trail | Brush::DepleteTrail)) {
            self.lose_press();
            self.unavailable_trail = self.brush;
            self.brush = None;
        }
    }

    /// Enable or disable `V2-16` (`v2-visual-mappings`) key bindings.
    /// Disabling resets any active v2 colour mapping or v2 field overlay back
    /// to its v1 default (`ColorMapping::Lineage` / `FieldMapping::Energy`).
    pub const fn set_v2_visual_enabled(&mut self, enabled: bool) {
        self.v2_visual_enabled = enabled;
        if !enabled {
            if self.style.mapping.is_v2() {
                self.style.mapping = ColorMapping::Lineage;
            }
            if self.style.field_mapping.is_v2_overlay() {
                self.style.field_mapping = FieldMapping::Energy;
            }
        }
    }

    fn request_close(&mut self) -> Option<Intent> {
        if self.close {
            return None;
        }
        self.close = true;
        Some(Intent::Close)
    }

    /// Follow the session: it runs, or it stopped (paused on request, by a
    /// capacity shortfall, or a failed tick).
    pub fn set_running(&mut self, running: bool) {
        self.running = running;
    }

    /// Follow one status from the session, in the order it arrived. A run
    /// that starts makes the controls run. Only the end of the current run
    /// stops them: an older run's end can arrive after a newer run started.
    /// A refused resume stops them too.
    pub fn follow(&mut self, status: &Status) {
        match status {
            Status::Running { run, .. } => {
                self.run = Some(*run);
                self.running = true;
            }
            Status::Ended { run, .. } if self.run == Some(*run) => {
                self.run = None;
                self.running = false;
            }
            Status::Refused {
                intent: Intent::Resume,
                ..
            } => self.running = false,
            _ => {}
        }
    }

    /// An intent the session never received, because its lane was full or
    /// gone. A refused resume leaves the controls paused.
    pub fn refused(&mut self, intent: Intent) {
        if intent == Intent::Resume {
            self.running = false;
        }
    }

    /// The run the controls last saw start and not yet end.
    #[must_use]
    pub const fn run(&self) -> Option<u64> {
        self.run
    }

    /// Whether the controls last asked the session to run.
    #[must_use]
    pub const fn running(&self) -> bool {
        self.running
    }

    /// Whether a close was asked for.
    #[must_use]
    pub const fn close_requested(&self) -> bool {
        self.close
    }

    /// Whether the window has keyboard focus.
    #[must_use]
    pub const fn focused(&self) -> bool {
        self.focused
    }

    /// The last pointer position, in logical points.
    #[must_use]
    pub const fn pointer(&self) -> Option<LogicalPoint> {
        self.pointer
    }

    /// The buttons held.
    #[must_use]
    pub const fn buttons(&self) -> ButtonSet {
        self.buttons
    }

    /// The last reported surface geometry.
    #[must_use]
    pub const fn metrics(&self) -> Option<SurfaceMetrics> {
        self.metrics
    }

    /// Restore the admitted surface geometry after an offscreen resize refusal
    /// so pointer, camera, brush and measurement coordinates stay aligned with
    /// the admitted surface.
    pub(crate) const fn set_metrics(&mut self, metrics: SurfaceMetrics) {
        self.metrics = Some(metrics);
    }

    /// Every event seen, by kind.
    #[must_use]
    pub const fn tally(&self) -> InputTally {
        self.tally
    }

    /// The drawable size the next frame should have: the content area at
    /// the screen's density ([`SurfaceMetrics::backing_size`]), one drawable
    /// pixel per device pixel. `None` before the geometry is known or while
    /// it is empty.
    #[must_use]
    pub fn drawable_size(&self) -> Option<[u32; 2]> {
        self.metrics?.backing_size()
    }

    /// The world point under the pointer in `viewport`, or `None` off the
    /// world or before the geometry is known.
    #[must_use]
    pub fn hover(&self, viewport: &Viewport) -> Option<[f64; 2]> {
        let pointer = self.pointer?;
        let metrics = self.metrics?;
        viewport.logical_to_world(
            [pointer.x, pointer.y],
            [metrics.logical_width, metrics.logical_height],
        )
    }
}
