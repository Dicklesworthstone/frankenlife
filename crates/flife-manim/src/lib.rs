//! FrankenLife's FrankenManim bulk world adapter (FL-018, FL-019, plan §13).
//!
//! The live ecology enters a FrankenManim scene as a few bulk primitives,
//! never as one scene object per organism (§13.2):
//!
//! - [`Viewport`]: the exact map between world units, FrankenManim's scene,
//!   drawable pixels and logical window points (§13.6), and the 3D camera
//!   whose frame it is; it pans and zooms across the torus's seams (FL-020).
//! - [`pick`]: the organism drawn under the pointer, by stable identity, and
//!   [`selection_ring`], the mark around the selected one.
//! - [`ParticleCloud`]: the `ParticleCloudView`, one bounded cloud lowered
//!   from a render epoch onto FrankenManim's 3D camera route.
//! - [`FieldLayer`]: the energy field under the organisms.
//! - [`DensityLayer`]: organism counts and mean colours per screen bin, for
//!   worlds denser than their pixels (§2.3, §13.3).
//! - [`Style`] and its parts: §13.4's colour mappings ([`ColorMapping`]),
//!   the glow, raw and sphere looks ([`Look`]), points or density
//!   ([`Particles`]).
//! - [`HudFont`] and [`HudText`]: lines of text over the world, fixed to
//!   the drawable's corner, as triangles the 3D route draws (FL-024's
//!   metric overlay).
//! - [`WorldView`]: all of them, with the per-frame
//!   [`fmn_render::ThreeDJob`], drawn at rest or part of the way from one
//!   committed epoch to the next ([`Motion`], FL-020).
//!
//! Nothing here reads or writes the world: everything comes from an
//! immutable [`flife_render::Epoch`]. The camera track is FL-024 work.

#![forbid(unsafe_code)]

pub mod cellular;
pub mod v5_darkfield;
pub mod v6_protoplasm;
mod cloud;
mod density;
mod field;
mod hud;
mod mapping;
mod region;
mod selection;
mod v2;
mod viewport;
mod world;

pub use cloud::{
    BODY_RADIUS_MAX_FRAME, DOT_RADIUS, DOT_RADIUS_MAX_POINTS, DOT_RADIUS_MIN_POINTS, HALO_ALPHA,
    HALO_HALF_ENERGY, ParticleCloud, SPHERE_SHADING, dot_radius, dot_radius_at_least,
    dot_radius_with, halo_factor,
};
pub use density::{
    DENSITY_BIN_POINTS, DENSITY_BINS_MAX, DensityLayer, density_bins, density_level,
};
pub use field::{
    COMPONENT_PALETTE, FIELD_PALETTE, FieldLayer, SCALE_DECAY, component_rgb8, corner_component,
    corner_composition, display_value, palette, raw_value,
};
pub use hud::{
    HUD_FLATNESS_PIXELS, HUD_MARGIN_POINTS, HUD_MAX_CURVE_SEGMENTS, HUD_MAX_RINGS,
    HUD_MAX_SWATCHES, HUD_MAX_TRIANGLES, HUD_MAX_VERTICES, HUD_PADDING_POINTS, HUD_PLATE_COLOR,
    HUD_PLATE_OPACITY, HUD_SWATCH, HUD_TEXT_COLOR, HUD_TEXT_POINTS, HudFont, HudText,
    flatten_quadratic, hud_glyphs, hud_origin, hud_plate, hud_plate_rect, hud_scene_point,
};
pub use mapping::{
    AFFINITY_CHROMA, AFFINITY_GAIN, AFFINITY_LIGHTNESS, ColorMapping, ENERGY_HALF, ENERGY_RAMP,
    FIELD_COMPONENTS, FieldComponent, FieldMapping, GENERATION_RAMP, GENERATION_SCALE,
    LEGEND_ATTEMPT_FRACTIONS, LEGEND_ENERGIES, LEGEND_GENERATIONS, LEGEND_HEADINGS,
    LINEAGE_ENERGY_LIGHTNESS, LINEAGE_PALETTE, Legend, Look, MOTION_STILL, MOTION_WHEEL, Particles,
    Style, TOPOLOGY_PALETTE, Traits, affinity_rgb8, energy_level, generation_level, heading,
    legend_affinities, lineage_color, lineage_energy_rgb8, lineage_slot, linear, mapped_color,
    mapped_rgb8, mix, ramp, speed_level, traits, wheel,
};
pub use region::{
    REGION_ADDS_COLOR, REGION_MEASURES_COLOR, REGION_REMOVES_COLOR, REGION_SEGMENTS,
    REGION_WIDTH_POINTS, Region, RegionEffect, RegionShape, region_outline,
};
pub use selection::{
    PICK_RADIUS_PIXELS, SELECTION_RING_COLOR, SELECTION_RING_GAP_POINTS, SELECTION_RING_SEGMENTS,
    SELECTION_RING_WIDTH_POINTS, pick, selection_ring, selection_ring_around,
};
pub use v2::{
    APICAL_TICK_COLOR, APICAL_TICK_END_RATIO, APICAL_TICK_HALF_WIDTH_RATIO,
    APICAL_TICK_START_RATIO, CELL_STATE_HUE_TWIST_RADIANS, CELL_STATE_LIGHTNESS_RANGE,
    CELL_STATE_MAPPING_NAME, CELL_STATE_REGISTRY_NAME, CELL_STATE_STEPS, FieldOverlayKind,
    FieldOverlayLayer, LEGEND_CELL_STATES, OVERLAY_LOG_GAIN, POLARITY_ANGLE_SCALE,
    POLARITY_MAPPING_NAME, POLARITY_REGISTRY_NAME, POLARITY_UNPOLARIZED,
    POLARITY_UNPOLARIZED_COLOR, POLARITY_WHEEL_CHROMA, POLARITY_WHEEL_LIGHTNESS,
    TRAIL_CARRIER_NAME, TRAIL_CARRIER_PALETTE, V2ColorMapping, VASCULAR_CONDUCTANCE_NAME,
    VASCULAR_CONDUCTANCE_PALETTE, apical_tick_draw, apical_tick_quad, apical_ticks_mesh,
    build_composite_overlay_texture, build_overlay_texture, cell_state_color, cell_state_legend,
    cell_state_rgb8, decode_cell_state, decode_polarity_radians, lower_cell_state_colors,
    lower_polarity_colors, overlay_blend_linear, overlay_level, overlay_log_value, polarity_color,
    polarity_legend, polarity_rgb8, polarity_scene_direction, polarity_turn, polarity_wheel_rgb8,
    quantize_cell_state, quantize_polarity, trail_carrier_rgb8, vascular_conductance_rgb8,
};
pub use viewport::{MAXIMUM_ZOOM, Viewport};
pub use world::{
    BLOOM_SIGMA_POINTS, BLOOM_WIDEST_REACH_PIXELS, JOB_BYTES_PER_DRAW, Motion,
    PREPARATION_BYTES_FIXED, PREPARATION_BYTES_PER_DOT, PREPARATION_BYTES_PER_TRIANGLE, WorldView,
    hex_rgb,
};
