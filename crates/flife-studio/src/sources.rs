//! One source's read-only inspection and explicit edit draft (plan §14.3).
//! Changing the draft is presentation only; a click submits its exact payload.

use flife_engine::{MATERIAL_CHANNELS, SourceSnapshot};
use flife_manim::Viewport;

use crate::Stroke;

/// The exact power and chemistry a click will submit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceDraft {
    /// Stable, zero-based source identity.
    pub source: u32,
    /// Absolute external energy per simulation second, including zero.
    pub power: f64,
    /// Signed composition per unit of injected energy.
    pub direction: [f64; MATERIAL_CHANNELS],
}

/// Bounded presentation state for one source. At most one inspection is
/// outstanding. A reply from before a selection change cannot seed the
/// new draft, even when cycling returns to the same source.
#[derive(Debug)]
pub struct SourceEditor {
    count: u32,
    selected: u32,
    default_power: f64,
    snapshot: Option<SourceSnapshot>,
    draft: Option<SourceDraft>,
    power_unit: f64,
    power_step: i8,
    pending: Option<u32>,
    stale: bool,
    refresh: bool,
    problem: Option<&'static str>,
}

impl SourceEditor {
    /// An editor without a snapshot. The configured default power is used
    /// to turn an initially disabled source on.
    #[must_use]
    pub fn new(count: u32, default_power: f64) -> Self {
        Self {
            count,
            selected: 0,
            default_power: if default_power.is_finite() && default_power > 0.0 {
                default_power
            } else {
                1.0
            },
            snapshot: None,
            draft: None,
            power_unit: 1.0,
            power_step: 0,
            pending: None,
            stale: false,
            refresh: false,
            problem: None,
        }
    }

    /// Number of existing sources; the tool never creates a source.
    #[must_use]
    pub const fn count(&self) -> u32 {
        self.count
    }

    /// Selected zero-based source, or none in a source-free world.
    #[must_use]
    pub const fn selected(&self) -> Option<u32> {
        if self.count == 0 {
            None
        } else {
            Some(self.selected)
        }
    }

    /// Last observation, at its stated committed boundary.
    #[must_use]
    pub const fn snapshot(&self) -> Option<&SourceSnapshot> {
        self.snapshot.as_ref()
    }

    /// The payload a click would submit, distinct from observed state.
    #[must_use]
    pub const fn draft(&self) -> Option<SourceDraft> {
        self.draft
    }

    /// A refused local edit or inspection, if any.
    #[must_use]
    pub const fn problem(&self) -> Option<&'static str> {
        self.problem
    }

    /// Discard the local draft and request the selected source anew.
    pub fn reload(&mut self) {
        self.snapshot = None;
        self.draft = None;
        self.stale |= self.pending.is_some();
        self.refresh = self.count > 0;
        self.problem = None;
    }

    /// Choose the adjacent source, wrapping at either end and discarding
    /// the old draft. No edit is applied by changing selection.
    pub fn cycle(&mut self, next: bool) {
        if self.count == 0 {
            return;
        }
        self.selected = if next {
            (self.selected + 1) % self.count
        } else if self.selected == 0 {
            self.count - 1
        } else {
            self.selected - 1
        };
        self.reload();
    }

    /// Request a fresh observation while preserving any explicit draft.
    pub fn refresh(&mut self) {
        self.refresh = self.count > 0;
    }

    pub(crate) fn request(&mut self) -> Option<u32> {
        if !self.refresh || self.pending.is_some() {
            return None;
        }
        self.refresh = false;
        self.pending = self.selected();
        self.stale = false;
        self.pending
    }

    pub(crate) fn receive(&mut self, source: u32, snapshot: Option<SourceSnapshot>) {
        if self.pending != Some(source) {
            return;
        }
        self.pending = None;
        if self.stale {
            self.stale = false;
            return;
        }
        self.snapshot = snapshot.filter(|snapshot| snapshot.source == self.selected);
        let Some(snapshot) = self.snapshot else {
            self.draft = None;
            self.problem = Some("This source is unavailable. Press S twice to read it again.");
            return;
        };
        if self.draft.is_none() {
            self.power_unit = if snapshot.power > 0.0 {
                snapshot.power
            } else {
                self.default_power
            };
            self.power_step = if snapshot.power == 0.0 { -9 } else { 0 };
            self.draft = Some(SourceDraft {
                source,
                power: snapshot.power,
                direction: snapshot.direction,
            });
        }
        self.problem = None;
    }

    pub(crate) fn refused(&mut self, source: u32) {
        if self.pending != Some(source) {
            return;
        }
        self.pending = None;
        if self.stale {
            self.stale = false;
        } else {
            self.problem = Some("Source inspection was refused. Press S twice to retry.");
        }
    }

    /// Halve/double the draft power within eight steps of the inspected
    /// power. One step below the minimum turns the source off.
    pub fn scale_power(&mut self, up: bool) {
        let Some(draft) = &mut self.draft else {
            return;
        };
        let step = (self.power_step + if up { 1 } else { -1 }).clamp(-9, 8);
        let power = if step == -9 {
            0.0
        } else {
            self.power_unit * 2.0_f64.powi(i32::from(step))
        };
        if !power.is_finite() {
            self.problem = Some("That source power is too large.");
            return;
        }
        self.power_step = step;
        draft.power = power;
        self.problem = None;
    }

    /// Copy an inspected organism's admitted affinity direction into the
    /// draft. Without one, preserve the current chemistry.
    pub fn use_material(&mut self, direction: Option<[f64; MATERIAL_CHANNELS]>) {
        let Some(draft) = &mut self.draft else {
            return;
        };
        let Some(direction) = direction else {
            self.problem = Some("Select and inspect an organism before copying its chemistry.");
            return;
        };
        draft.direction = direction;
        self.problem = None;
    }

    /// Freeze the draft as a command payload; later keys cannot rewrite it.
    #[must_use]
    pub fn stroke(&self) -> Option<Stroke> {
        self.draft.map(|draft| Stroke::SourceEdit {
            source: draft.source,
            power: draft.power,
            direction: draft.direction,
        })
    }
}

/// A drag's displacement in world units through its camera. Subtract
/// unwrapped screen positions so crossing the torus seam follows the hand.
/// Both endpoints must lie over the world rather than a letterbox margin.
#[must_use]
pub fn source_displacement(
    viewport: &Viewport,
    logical: [f64; 2],
    from: [f64; 2],
    to: [f64; 2],
) -> Option<[f64; 2]> {
    viewport.logical_to_world(from, logical)?;
    viewport.logical_to_world(to, logical)?;
    let from = viewport.logical_to_drawable(from, logical)?;
    let to = viewport.logical_to_drawable(to, logical)?;
    let displacement = [0, 1].map(|axis| (to[axis] - from[axis]) / viewport.scale());
    (displacement.iter().all(|value| value.is_finite()) && displacement != [0.0; 2])
        .then_some(displacement)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flife_core::Tick;

    fn snapshot(source: u32, power: f64) -> SourceSnapshot {
        let mut direction = [0.0; MATERIAL_CHANNELS];
        direction[0] = 1.0;
        SourceSnapshot {
            source,
            tick: Tick::new(12),
            center: [4.0, 8.0],
            power,
            direction,
            sigma: 2.0,
        }
    }

    #[test]
    fn cycling_back_rejects_old_replies_with_one_request_in_flight() {
        let mut editor = SourceEditor::new(2, 80.0);
        editor.reload();
        assert_eq!(editor.request(), Some(0));
        editor.cycle(true);
        editor.cycle(true);
        assert_eq!(editor.request(), None);
        editor.receive(0, Some(snapshot(0, 40.0)));
        assert_eq!(editor.draft(), None);
        assert_eq!(editor.request(), Some(0));
        editor.receive(0, Some(snapshot(0, 80.0)));
        assert_eq!(editor.draft().unwrap().power, 80.0);
        editor.cycle(false);
        assert_eq!(editor.selected(), Some(1));
        assert_eq!(editor.stroke(), None);
    }

    #[test]
    fn draft_edits_are_explicit_and_refresh_cannot_overwrite_them() {
        let mut editor = SourceEditor::new(1, 80.0);
        editor.reload();
        assert_eq!(editor.request(), Some(0));
        editor.receive(0, Some(snapshot(0, 80.0)));
        editor.scale_power(false);
        let first = editor.stroke().unwrap();
        editor.scale_power(false);
        editor.use_material(Some([0.0; MATERIAL_CHANNELS]));
        editor.refresh();
        assert_eq!(editor.request(), Some(0));
        editor.receive(0, Some(snapshot(0, 120.0)));
        assert_eq!(editor.snapshot().unwrap().power, 120.0);
        assert_eq!(editor.draft().unwrap().power, 20.0);
        assert_eq!(editor.draft().unwrap().direction, [0.0; MATERIAL_CHANNELS]);
        assert!(matches!(first, Stroke::SourceEdit { power: 40.0, .. }));
        editor.use_material(None);
        assert!(editor.problem().is_some());
        assert_eq!(editor.draft().unwrap().direction, [0.0; MATERIAL_CHANNELS]);
    }

    #[test]
    fn power_can_turn_off_and_on_and_stays_bounded() {
        let mut editor = SourceEditor::new(1, 80.0);
        editor.reload();
        assert_eq!(editor.request(), Some(0));
        editor.receive(0, Some(snapshot(0, 0.0)));
        editor.scale_power(true);
        assert_eq!(editor.draft().unwrap().power, 80.0 / 256.0);
        for _ in 0..100 {
            editor.scale_power(true);
        }
        assert_eq!(editor.draft().unwrap().power, 80.0 * 256.0);
        for _ in 0..100 {
            editor.scale_power(false);
        }
        assert_eq!(editor.draft().unwrap().power, 0.0);
        let mut empty = SourceEditor::new(0, 0.0);
        empty.reload();
        empty.cycle(false);
        assert_eq!(empty.request(), None);
        assert_eq!(empty.stroke(), None);
    }

    #[test]
    fn overflowing_power_preserves_the_draft_and_can_be_lowered() {
        let mut editor = SourceEditor::new(1, 1.0);
        editor.reload();
        assert_eq!(editor.request(), Some(0));
        editor.receive(0, Some(snapshot(0, f64::MAX)));
        editor.scale_power(true);
        assert_eq!(editor.draft().unwrap().power, f64::MAX);
        assert!(editor.problem().is_some());
        editor.scale_power(false);
        assert_eq!(editor.draft().unwrap().power, f64::MAX / 2.0);
        assert_eq!(editor.problem(), None);
    }

    #[test]
    fn refusal_releases_the_request_for_a_new_selection() {
        let mut editor = SourceEditor::new(2, 1.0);
        editor.reload();
        assert_eq!(editor.request(), Some(0));
        editor.cycle(true);
        editor.refused(0);
        assert_eq!(editor.request(), Some(1));
        editor.refused(1);
        assert!(editor.problem().is_some());
        editor.reload();
        assert_eq!(editor.request(), Some(1));
    }

    #[test]
    fn drag_uses_zoom_and_pixel_density_without_a_seam_jump() {
        let viewport = Viewport::fit([100.0, 50.0], [800, 800]).unwrap();
        let viewport = viewport.with_view([0.0, 25.0], 2.0).unwrap();
        assert_eq!(
            source_displacement(&viewport, [400.0, 400.0], [190.0, 200.0], [210.0, 200.0]),
            Some([2.5, 0.0])
        );
        let fitted = viewport.refit();
        assert_eq!(
            source_displacement(&fitted, [400.0, 400.0], [200.0, 0.0], [210.0, 200.0]),
            None
        );
    }
}
