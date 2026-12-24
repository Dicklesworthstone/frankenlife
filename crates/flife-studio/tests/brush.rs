//! FL-022 evidence (plan §14.3, §12.3): a brush click becomes a world-space
//! command payload through the view it was made on, and the Studio's
//! session thread submits it for the next open boundary, reports where it
//! will apply, then reports the tick it applied at and the energy it
//! moved. Those are what a world stepped directly with the same
//! intervention at the same tick gives, bit for bit, and the session ends
//! on that world's digest.
//!
//! No window opens: strokes are made from viewports directly, and the
//! session thread is driven through its intent lane, as the Studio host
//! drives it after a brush click.

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "test helpers: a failure in one is a test failure; exact equality is the claim"
)]

use std::time::{Duration, Instant};

use flife_core::ids::{CommandId, OrganismId, SessionId};
use flife_core::{Tick, ValidatedConfig, validate};
use flife_engine::{
    AppliedIntervention, Arrangement, Disposition, Intervention, MATERIAL_CHANNELS,
    NumericalProfile, Stepped, TRAIL_CHANNELS, World,
};
use flife_manim::{Region, RegionEffect, RegionShape, Viewport};
use flife_runtime::Outcome;
use flife_studio::brush::{drawing_brush, drawn_brush, trail_for};
use flife_studio::{
    BRUSH_ENERGY, BRUSH_INTRODUCTION, BRUSH_RADIUS_POINTS, Brush, BrushSettings, Intent,
    OUTCOME_POLL, Preview, SessionThread, Status, Stroke, Supplies, cell_region, drawing, drawn,
    material_for, preview, preview_region, stroke,
};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");

/// No material, the preset's founder endowment, and the brushes' defaults.
const NONE: Supplies = Supplies {
    material: None,
    donor: None,
    founder_energy: 2.0,
    settings: BrushSettings::DEFAULT,
};

/// The preset at 32 × 32 world units on a 32 × 32 grid with 96 founders.
fn small() -> ValidatedConfig {
    let mut lines: Vec<String> = PRESET.lines().map(str::to_owned).collect();
    for (section, key, value) in [
        ("world", "width", "32.0"),
        ("world", "height", "32.0"),
        ("world", "grid_width", "32"),
        ("world", "grid_height", "32"),
        ("population", "initial_count", "96"),
        ("population", "maximum_count", "1024"),
    ] {
        let header = format!("[{section}]");
        let at = lines
            .iter()
            .position(|line| line.trim() == header)
            .unwrap_or_else(|| panic!("no section {header}"));
        let line = lines[at + 1..]
            .iter()
            .take_while(|line| !line.starts_with('['))
            .position(|line| line.split('=').next().map(str::trim) == Some(key))
            .map(|offset| at + 1 + offset)
            .unwrap_or_else(|| panic!("no key {key} in {header}"));
        lines[line] = format!("{key} = {value}");
    }
    ValidatedConfig::from_toml(&lines.join("\n")).expect("a valid configuration")
}

fn found(config: &ValidatedConfig) -> World {
    World::found(
        config,
        Arrangement::FreeList,
        NumericalProfile::reference_f32().expect("profile"),
    )
    .expect("founds")
}

/// One published tick with `interventions` at its boundary, and what they
/// applied.
fn step_with(world: &mut World, interventions: &[Intervention]) -> Vec<AppliedIntervention> {
    match world.step_with(interventions).expect("steps") {
        Stepped::Published(report) => report.interventions,
        Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    }
}

fn spawn(config: &ValidatedConfig) -> SessionThread {
    let (owner, handle) =
        flife_runtime::open(found(config), config, SessionId::new(1)).expect("the session opens");
    SessionThread::spawn(owner, handle).expect("the session thread starts")
}

/// Statuses until `done` holds for the ones gathered, within 60 seconds.
fn gather(
    session: &SessionThread,
    mut statuses: Vec<Status>,
    done: impl Fn(&[Status]) -> bool,
) -> Vec<Status> {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !done(&statuses) {
        assert!(Instant::now() < deadline, "only {statuses:?}");
        statuses.extend(session.statuses());
        std::thread::sleep(Duration::from_millis(1));
    }
    statuses
}

fn count(statuses: &[Status], which: fn(&Status) -> bool) -> usize {
    statuses.iter().filter(|status| which(status)).count()
}

fn is_submitted(status: &Status) -> bool {
    matches!(status, Status::Submitted { .. })
}

fn is_finished(status: &Status) -> bool {
    matches!(status, Status::Finished { .. })
}

/// Each submission: its command, stroke, seen tick and effective tick.
fn submissions(statuses: &[Status]) -> Vec<(CommandId, Stroke, Tick, Tick)> {
    statuses
        .iter()
        .filter_map(|status| match status {
            Status::Submitted {
                command,
                stroke,
                seen,
                effective,
            } => Some((*command, *stroke, *seen, *effective)),
            _ => None,
        })
        .collect()
}

/// Each applied command: its command, applied tick, published tick and
/// energy. Any other outcome fails.
fn applied(statuses: &[Status]) -> Vec<(CommandId, Tick, Tick, f64)> {
    let mut applied: Vec<_> = statuses
        .iter()
        .filter_map(|status| match status {
            Status::Finished { command, outcome } => match outcome {
                Outcome::Applied {
                    tick,
                    published,
                    applied,
                    ..
                } => Some((*command, *tick, *published, *applied)),
                other => panic!("{command:?} finished as {other:?}"),
            },
            _ => None,
        })
        .collect();
    applied.sort_by_key(|(command, ..)| *command);
    applied
}

/// A logical point, the world point under it and the stroke made there.
type Click = ([f64; 2], Option<[f64; 2]>, Option<Stroke>);

/// The world point under each logical point of a lattice over the content
/// area, with the energy stroke there.
fn lattice(viewport: &Viewport, logical: [f64; 2], cells: [u32; 2]) -> Vec<Click> {
    let mut made = Vec::new();
    let mut y = 0.25;
    while y < logical[1] {
        let mut x = 0.4;
        while x < logical[0] {
            let at = [x, y];
            made.push((
                at,
                viewport.logical_to_world(at, logical),
                stroke(Brush::Energy, viewport, logical, cells, at, &NONE),
            ));
            x += 3.7;
        }
        y += 4.3;
    }
    made
}

/// The energy brush names the cell whose square holds the world point
/// under the click — at fit, zoomed and panned across the seams, on a grid
/// whose cells are not square — and nothing in the letterbox margin.
#[test]
fn an_energy_click_names_the_cell_under_it() {
    let extent = [32.0, 32.0];
    let cells = [64, 16];
    let width = [0.5, 2.0];
    // A 2× drawable, letterboxed left and right at fit.
    let logical = [800.0, 600.0];
    let fit = Viewport::fit(extent, [1600, 1200]).expect("fits");
    let zoomed = fit.with_view([3.3, 30.1], 2.75).expect("views");
    let seam = fit.with_view([0.0, 0.0], 2.0).expect("views");
    let mut margins = 0;
    let mut seen = [[false; 2]; 2];
    for viewport in [fit, zoomed, seam] {
        for (at, world, made) in lattice(&viewport, logical, cells) {
            let Some(world) = world else {
                assert_eq!(made, None, "{at:?}");
                margins += 1;
                continue;
            };
            let Some(Stroke::Energy { cell, amount }) = made else {
                panic!("{at:?} made {made:?}");
            };
            assert_eq!(amount, BRUSH_ENERGY);
            for axis in 0..2 {
                let low = f64::from(cell[axis]) * width[axis];
                assert!(
                    low <= world[axis] && world[axis] < low + width[axis],
                    "{at:?}: {world:?} is not in {cell:?}"
                );
                seen[axis][0] |= cell[axis] == 0;
                seen[axis][1] |= cell[axis] == cells[axis] - 1;
            }
        }
    }
    assert!(margins > 0, "the fit view's margin was clicked");
    assert_eq!(seen, [[true; 2]; 2], "both ends of both axes were clicked");

    // Either side of the seams the view is centred on: the last cells and
    // the first.
    let cell_at = |at| match stroke(Brush::Energy, &seam, logical, cells, at, &NONE) {
        Some(Stroke::Energy { cell, .. }) => cell,
        made => panic!("{at:?} made {made:?}"),
    };
    let before = cell_at([399.5, 299.5]);
    let after = cell_at([400.5, 300.5]);
    assert_eq!([before[0], after[0]], [63, 0]);
    let mut rows = [before[1], after[1]];
    rows.sort_unstable();
    assert_eq!(rows, [0, 15]);

    assert_eq!(
        stroke(Brush::Energy, &fit, [0.0, 0.0], cells, [1.0, 1.0], &NONE),
        None
    );
    assert_eq!(
        stroke(Brush::Energy, &fit, logical, [0, 16], [400.0, 300.0], &NONE),
        None
    );
}

/// A brush's preview at a pointer (plan §14.3) is the stroke a click there
/// makes, for every brush, at fit, zoomed and across the seams: for a cell,
/// with that cell's world rectangle, which holds the world point under the
/// pointer. Without a pointer or a content area, and in the letterbox
/// margin, it is off the world; the material brush over the world with no
/// material says so.
#[test]
fn a_preview_is_the_stroke_a_click_there_makes() {
    let extent = [32.0, 32.0];
    let cells = [64, 16];
    let logical = [800.0, 600.0];
    let fit = Viewport::fit(extent, [1600, 1200]).expect("fits");
    let zoomed = fit.with_view([3.3, 30.1], 2.75).expect("views");
    let seam = fit.with_view([0.0, 0.0], 2.0).expect("views");
    let material = material_for(&[0.5; flife_engine::MATERIAL_CHANNELS]);
    let supplied = Supplies { material, ..NONE };
    let brushes = [
        Brush::Energy,
        Brush::Removal,
        Brush::Material,
        Brush::Introduction,
    ];
    let (mut strokes, mut off, mut unsupplied) = (0, 0, 0);
    for viewport in [fit, zoomed, seam] {
        for (at, world, _) in lattice(&viewport, logical, cells) {
            for brush in brushes {
                for supplies in [supplied, NONE] {
                    let shown =
                        preview(brush, &viewport, Some(logical), cells, Some(at), &supplies);
                    match stroke(brush, &viewport, logical, cells, at, &supplies) {
                        Some(made) => {
                            let region = made.cell().map(|cell| cell_region(extent, cells, cell));
                            assert_eq!(
                                shown,
                                Preview::Stroke {
                                    stroke: made,
                                    region
                                }
                            );
                            if let (Some([[x0, x1], [y0, y1]]), Some([x, y])) = (region, world) {
                                assert!(
                                    x0 <= x && x < x1 && y0 <= y && y < y1,
                                    "{at:?}: {world:?} outside {region:?}"
                                );
                            }
                            // Outlined: the cell, or the removal's disc,
                            // and whether the stroke removes energy.
                            let shape = match (made, region) {
                                (_, Some(bounds)) => RegionShape::Rectangle(bounds),
                                (Stroke::Removal { center, radius, .. }, None) => {
                                    RegionShape::Disc { center, radius }
                                }
                                _ => panic!("{made:?} has neither a cell nor a disc"),
                            };
                            assert_eq!(
                                preview_region(&shown),
                                Some(Region {
                                    shape,
                                    effect: if brush == Brush::Removal {
                                        RegionEffect::Removes
                                    } else {
                                        RegionEffect::Adds
                                    }
                                })
                            );
                            strokes += 1;
                        }
                        None if world.is_some() => {
                            assert_eq!((brush, supplies.material), (Brush::Material, None));
                            assert_eq!(shown, Preview::NoMaterial, "{at:?}");
                            assert_eq!(preview_region(&shown), None);
                            unsupplied += 1;
                        }
                        None => {
                            assert_eq!(shown, Preview::OffWorld, "{brush:?} at {at:?}");
                            assert_eq!(preview_region(&shown), None);
                            off += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(
        strokes > 0 && off > 0 && unsupplied > 0,
        "{strokes} {off} {unsupplied}"
    );
    for brush in brushes {
        let at = Some([400.0, 300.0]);
        assert_eq!(
            preview(brush, &fit, Some(logical), cells, None, &supplied),
            Preview::OffWorld
        );
        assert_eq!(
            preview(brush, &fit, None, cells, at, &supplied),
            Preview::OffWorld
        );
    }
    assert_eq!(
        cell_region(extent, cells, [63, 15]),
        [[31.5, 32.0], [30.0, 32.0]]
    );
}

/// The removal brush is a disk about the world point under the click whose
/// radius is [`BRUSH_RADIUS_POINTS`] on screen: the world distance from the
/// click to the point that many points to its right, at any zoom. It is at
/// most half the shorter world side.
#[test]
fn a_removal_click_is_a_disk_of_fixed_screen_radius() {
    let extent = [32.0, 32.0];
    let logical = [800.0, 600.0];
    let fit = Viewport::fit(extent, [1600, 1200]).expect("fits");
    let mut radii = Vec::new();
    for zoom in [1.0, 4.0, 13.5] {
        let viewport = fit.with_view([12.0, 9.0], zoom).expect("views");
        let at = [380.0, 290.0];
        let Some(Stroke::Removal {
            center,
            radius,
            disposition: Disposition::Recycle,
        }) = stroke(Brush::Removal, &viewport, logical, [32, 32], at, &NONE)
        else {
            panic!("no recycled removal at zoom {zoom}");
        };
        let world = viewport.logical_to_world(at, logical).expect("inside");
        assert_eq!(center, world);
        let right = viewport
            .logical_to_world([at[0] + BRUSH_RADIUS_POINTS, at[1]], logical)
            .expect("inside");
        assert!(right[0] > world[0], "no seam between them");
        let screen = right[0] - world[0];
        assert!(
            (radius - screen).abs() <= 1e-12 * screen,
            "zoom {zoom}: {radius} vs {screen}"
        );
        radii.push(radius);
    }
    assert!((radii[0] / radii[1] - 4.0).abs() < 1e-12, "{radii:?}");

    // A 16-point window shows 32 world units: 12 points is 24 units, held
    // to 16.
    let tiny = Viewport::fit(extent, [32, 32]).expect("fits");
    assert_eq!(
        stroke(
            Brush::Removal,
            &tiny,
            [16.0, 16.0],
            [32, 32],
            [8.0, 8.0],
            &NONE
        ),
        Some(Stroke::Removal {
            center: tiny
                .logical_to_world([8.0, 8.0], [16.0, 16.0])
                .expect("inside"),
            radius: 16.0,
            disposition: Disposition::Recycle,
        })
    );
    assert_eq!(
        stroke(
            Brush::Removal,
            &fit,
            logical,
            [32, 32],
            [10.0, 300.0],
            &NONE
        ),
        None,
        "the margin"
    );
}

/// A drag of the removal brush draws a disk about the world point under its
/// press whose radius is the drag's length on screen, in any direction:
/// the world distance from the press to the point that far to its right,
/// at any zoom, and for a drag of [`BRUSH_RADIUS_POINTS`] exactly a
/// click's disk there. It is at most half the shorter world side, and the
/// release may be anywhere; a press in the margin, a drag of no length and
/// a nonfinite one draw nothing. While drawn, its preview is that disk,
/// outlined as a click's is.
#[test]
fn a_removal_drag_draws_a_disk_of_its_length() {
    let extent = [32.0, 32.0];
    let logical = [800.0, 600.0];
    let fit = Viewport::fit(extent, [1600, 1200]).expect("fits");
    let at = [380.0, 290.0];
    for zoom in [1.0, 4.0, 13.5] {
        let viewport = fit.with_view([12.0, 9.0], zoom).expect("views");
        let world = viewport.logical_to_world(at, logical).expect("inside");
        for (length, [dx, dy]) in [(30.0, [0.6, 0.8]), (57.5, [-1.0, 0.0]), (5.0, [0.0, -1.0])] {
            let edge = [at[0] + length * dx, at[1] + length * dy];
            let Some(Stroke::Removal {
                center,
                radius,
                disposition: Disposition::Recycle,
            }) = drawn(&viewport, logical, at, edge)
            else {
                panic!("no recycled disk at zoom {zoom}, length {length}");
            };
            assert_eq!(center, world);
            let right = viewport
                .logical_to_world([at[0] + length, at[1]], logical)
                .expect("inside");
            assert!(right[0] > world[0], "no seam between them");
            let screen = right[0] - world[0];
            assert!(
                (radius - screen).abs() <= 1e-12 * screen,
                "zoom {zoom}, length {length}: {radius} vs {screen}"
            );
            // Its preview while drawn, with each disposition the release
            // would apply, and the region outlined: the same disc.
            for disposition in Disposition::ALL {
                let shown = drawing(&viewport, Some(logical), at, Some(edge), disposition);
                assert_eq!(
                    shown,
                    Preview::Drawn {
                        stroke: Some(Stroke::Removal {
                            center,
                            radius,
                            disposition
                        })
                    }
                );
                assert_eq!(
                    preview_region(&shown),
                    Some(Region {
                        shape: RegionShape::Disc { center, radius },
                        effect: RegionEffect::Removes
                    })
                );
            }
        }
        assert_eq!(
            drawn(&viewport, logical, at, [at[0], at[1] + BRUSH_RADIUS_POINTS]),
            stroke(Brush::Removal, &viewport, logical, [32, 32], at, &NONE),
            "zoom {zoom}"
        );
    }

    // A 16-point window shows 32 world units: a 12-point drag is 24 units,
    // held to 16, released off the window.
    let tiny = Viewport::fit(extent, [32, 32]).expect("fits");
    assert_eq!(
        drawn(&tiny, [16.0, 16.0], [8.0, 8.0], [8.0, 20.0]),
        Some(Stroke::Removal {
            center: tiny
                .logical_to_world([8.0, 8.0], [16.0, 16.0])
                .expect("inside"),
            radius: 16.0,
            disposition: Disposition::Recycle,
        })
    );
    let margin = [10.0, 300.0];
    assert_eq!(
        drawn(&fit, logical, margin, [60.0, 300.0]),
        None,
        "the margin"
    );
    assert_eq!(drawn(&fit, logical, at, at), None, "no length");
    for edge in [[f64::NAN, at[1]], [f64::INFINITY, at[1]]] {
        assert_eq!(drawn(&fit, logical, at, edge), None, "{edge:?}");
    }
    // Pressed in the margin, or with no content area or pointer, the
    // preview names no disk and outlines nothing.
    for shown in [
        drawing(
            &fit,
            Some(logical),
            margin,
            Some([60.0, 300.0]),
            Disposition::Recycle,
        ),
        drawing(&fit, None, at, Some([400.0, 300.0]), Disposition::Remove),
        drawing(&fit, Some(logical), at, None, Disposition::Dissipate),
    ] {
        assert_eq!(shown, Preview::Drawn { stroke: None });
        assert_eq!(preview_region(&shown), None);
    }
}

/// Energy and material drags share the removal disk's zoom and torus
/// geometry. They carry a total amount and a fixed composition, and their
/// amber preview is precisely the stroke a release makes.
#[test]
fn area_brushes_draw_the_same_disk_with_their_total_supplies() {
    let logical = [800.0, 600.0];
    let at = [380.0, 290.0];
    let mut direction = [0.0; 32];
    direction[0] = 0.6;
    direction[7] = -0.0;
    direction[31] = -0.8;
    let supplies = Supplies {
        material: Some(direction),
        settings: BrushSettings::DEFAULT
            .scaled(Brush::Energy, true)
            .scaled(Brush::Material, false),
        ..NONE
    };
    for density in [1, 2] {
        let fit = Viewport::fit([32.0, 32.0], [800 * density, 600 * density]).expect("fits");
        for zoom in [1.0, 4.0, 13.5] {
            let viewport = fit
                .with_view([0.1, 31.9], zoom)
                .expect("views across seams");
            for edge in [[410.0, 330.0], [900.0, -200.0]] {
                let Some(Stroke::Removal { center, radius, .. }) =
                    drawn(&viewport, logical, at, edge)
                else {
                    panic!("a valid disk");
                };
                let energy = Stroke::EnergyRegion {
                    center,
                    radius,
                    amount: 128.0,
                };
                let material = Stroke::MaterialRegion {
                    center,
                    radius,
                    amount: 32.0,
                    direction,
                };
                for (brush, expected) in [(Brush::Energy, energy), (Brush::Material, material)] {
                    assert_eq!(
                        drawn_brush(brush, &viewport, logical, at, edge, &supplies),
                        Some(expected)
                    );
                    assert_eq!(expected.brush(), brush);
                    assert_eq!(expected.cell(), None);
                    assert_eq!(expected.disposed(Disposition::Remove), expected);
                    let shown =
                        drawing_brush(brush, &viewport, Some(logical), at, Some(edge), &supplies);
                    assert_eq!(
                        shown,
                        Preview::Drawn {
                            stroke: Some(expected)
                        }
                    );
                    assert_eq!(
                        preview_region(&shown),
                        Some(Region {
                            shape: RegionShape::Disc { center, radius },
                            effect: RegionEffect::Adds,
                        })
                    );
                }
                assert_eq!(
                    energy.intervention(),
                    Intervention::InjectEnergyRegion {
                        center,
                        radius,
                        amount: 128.0,
                    }
                );
                let Intervention::InjectMaterialRegion {
                    direction: recorded,
                    ..
                } = material.intervention()
                else {
                    panic!("a material region");
                };
                assert_eq!(recorded.map(f64::to_bits), direction.map(f64::to_bits));
            }
        }
    }
    let viewport = Viewport::fit([32.0, 32.0], [1600, 1200]).expect("fits");
    let edge = [410.0, 330.0];
    assert_eq!(
        drawn_brush(Brush::Material, &viewport, logical, at, edge, &NONE),
        None
    );
    let missing = drawing_brush(
        Brush::Material,
        &viewport,
        Some(logical),
        at,
        Some(edge),
        &NONE,
    );
    assert_eq!(missing, Preview::DrawnNoMaterial);
    assert_eq!(preview_region(&missing), None);
    assert_eq!(
        drawn_brush(Brush::Introduction, &viewport, logical, at, edge, &supplies),
        None
    );
    for brush in [Brush::Energy, Brush::Material] {
        for (center, edge) in [([10.0, 300.0], edge), (at, at), (at, [f64::NAN, 300.0])] {
            assert_eq!(
                drawn_brush(brush, &viewport, logical, center, edge, &supplies),
                None
            );
        }
        assert_eq!(
            drawing_brush(brush, &viewport, None, at, Some(edge), &supplies),
            Preview::Drawn { stroke: None }
        );
    }
}

/// A drawn disk follows the ordinary Studio intent lane. Both commands
/// wait while paused, apply at the next boundary, and close on the exact
/// world produced by applying the same interventions directly.
#[test]
fn a_paused_studio_session_applies_drawn_energy_and_material_regions() {
    let config = small();
    let mut direct = found(&config);
    let viewport = Viewport::fit([32.0, 32.0], [640, 640]).expect("fits");
    let mut direction = [0.0; 32];
    direction[3] = -1.0;
    let supplies = Supplies {
        material: Some(direction),
        ..NONE
    };
    let strokes = [Brush::Energy, Brush::Material].map(|brush| {
        drawn_brush(
            brush,
            &viewport,
            [640.0, 640.0],
            [10.0, 10.0],
            [110.0, 10.0],
            &supplies,
        )
        .expect("a disk crossing both world seams")
    });
    let session = spawn(&config);
    for stroke in strokes {
        session
            .send(Intent::Intervene {
                stroke,
                seen: Tick::new(0),
            })
            .expect("offered");
    }
    let statuses = gather(&session, Vec::new(), |statuses| {
        count(statuses, is_submitted) == 2
    });
    assert_eq!(count(&statuses, is_finished), 0);
    for (index, (_, stroke, seen, effective)) in submissions(&statuses).iter().enumerate() {
        assert_eq!(*stroke, strokes[index]);
        assert_eq!((*seen, *effective), (Tick::new(0), Tick::new(0)));
    }
    session.send(Intent::Step).expect("offered");
    let statuses = gather(&session, statuses, |statuses| {
        count(statuses, is_finished) == 2
    });
    let reports = step_with(&mut direct, &strokes.map(Stroke::intervention));
    for ((_, tick, published, energy), report) in applied(&statuses).iter().zip(&reports) {
        assert_eq!((*tick, *published), (Tick::new(0), Tick::new(1)));
        assert_eq!(energy.to_bits(), report.applied.to_bits());
        assert!(*energy > 0.0 && *energy <= BRUSH_ENERGY);
    }
    let closed = session.close().expect("closes");
    assert_eq!(closed.boundary.tick, Tick::new(1));
    assert_eq!(closed.world.digest(), direct.digest());
}

/// The material and introduction brushes name the cell the energy brush
/// names under every click. The material brush carries the supplied
/// composition and makes nothing without one; the introduction brush
/// carries [`BRUSH_INTRODUCTION`] organisms at the supplied endowment.
#[test]
fn material_and_introduction_clicks_carry_their_supplies() {
    let logical = [800.0, 600.0];
    let cells = [64, 16];
    let viewport = Viewport::fit([32.0, 32.0], [1600, 1200])
        .expect("fits")
        .with_view([5.0, 27.0], 1.7)
        .expect("views");
    let mut direction = [0.0; 32];
    direction[3] = 0.6;
    direction[17] = -0.8;
    let supplied = Supplies {
        material: Some(direction),
        donor: None,
        founder_energy: 2.5,
        settings: BrushSettings::DEFAULT,
    };
    let mut made = 0;
    for (at, _, energy) in lattice(&viewport, logical, cells) {
        let material = stroke(Brush::Material, &viewport, logical, cells, at, &supplied);
        let introduction = stroke(
            Brush::Introduction,
            &viewport,
            logical,
            cells,
            at,
            &supplied,
        );
        assert_eq!(
            stroke(Brush::Material, &viewport, logical, cells, at, &NONE),
            None,
            "{at:?}"
        );
        let Some(Stroke::Energy { cell, .. }) = energy else {
            assert_eq!((material, introduction), (None, None), "{at:?}");
            continue;
        };
        assert_eq!(
            material,
            Some(Stroke::Material {
                cell,
                amount: BRUSH_ENERGY,
                direction
            })
        );
        assert_eq!(
            introduction,
            Some(Stroke::Introduction {
                cell,
                count: BRUSH_INTRODUCTION,
                energy: 2.5
            })
        );
        made += 1;
    }
    assert!(made > 100, "{made}");
}

/// An organism's material is its affinity's unit direction: within the
/// unit ball as the engine checks it (`‖·‖₂² ≤ 1`, summed in channel
/// order), parallel to the affinity, and so the composition of unit norm
/// with the largest `a·z`. A zero or nonfinite affinity has none.
#[test]
fn an_organisms_material_is_its_affinity_direction() {
    let config = small();
    let world = found(&config);
    let mut checked = 0;
    for id in world.population().ids().take(24) {
        let snapshot = world
            .organism_snapshot(id)
            .expect("inspects")
            .expect("alive");
        let affinity = *snapshot.traits.affinity();
        let norm = affinity.iter().map(|a| a * a).sum::<f64>().sqrt();
        let Some(material) = material_for(&affinity) else {
            assert_eq!(norm, 0.0, "{id:?}");
            continue;
        };
        let squared = material.iter().fold(0.0, |total, &z| total + z * z);
        assert!(squared <= 1.0 && squared > 1.0 - 1e-14, "{squared}");
        for (z, a) in material.iter().zip(&affinity) {
            assert!((z * norm - a).abs() <= 1e-14 * norm, "{z} vs {a}/{norm}");
        }
        let along: f64 = material.iter().zip(&affinity).map(|(z, a)| z * a).sum();
        assert!(
            (along - norm).abs() <= 1e-14 * norm.max(1.0),
            "{along} vs {norm}"
        );
        checked += 1;
    }
    assert!(checked > 0);
    assert_eq!(material_for(&[0.0; 32]), None);
    let mut broken = [0.1; 32];
    broken[9] = f64::NAN;
    assert_eq!(material_for(&broken), None);
}

/// FL-022's amount, count and disposition: under every click, each
/// setting the keys give a brush makes the stroke the defaults make, at
/// that setting's amount, count or disposition, and nothing else changes:
/// the cell, the disk, the material and the endowment are the click's.
/// The amounts are exact powers of two of the defaults: 1 to 4,096 energy
/// and 1 to 64 organisms.
#[test]
fn each_setting_scales_its_brush_and_sends_the_removal() {
    let logical = [800.0, 600.0];
    let cells = [64, 16];
    let viewport = Viewport::fit([32.0, 32.0], [1600, 1200])
        .expect("fits")
        .with_view([5.0, 27.0], 1.7)
        .expect("views");
    let mut direction = [0.0; 32];
    direction[3] = 0.6;
    direction[17] = -0.8;
    let defaults = Supplies {
        material: Some(direction),
        donor: None,
        founder_energy: 2.5,
        settings: BrushSettings::DEFAULT,
    };
    // Every setting of each brush, from the lowest up.
    let every = |brush: Brush| {
        let mut lowest = BrushSettings::DEFAULT;
        while lowest.scaled(brush, false) != lowest {
            lowest = lowest.scaled(brush, false);
        }
        let mut all = vec![lowest];
        while all[all.len() - 1].scaled(brush, true) != all[all.len() - 1] {
            all.push(all[all.len() - 1].scaled(brush, true));
        }
        all
    };
    let amounts: Vec<f64> = (-6..=6).map(|step| 64.0 * 2.0_f64.powi(step)).collect();
    for brush in [Brush::Energy, Brush::Material, Brush::Trail] {
        let seen: Vec<_> = every(brush)
            .iter()
            .map(|settings| settings.amount(brush).expect("an amount"))
            .collect();
        assert_eq!(seen, amounts, "{brush:?}");
        assert_eq!((seen[0], seen[12]), (1.0, 4_096.0));
    }
    let counts: Vec<u32> = every(Brush::Introduction)
        .iter()
        .map(|settings| settings.count())
        .collect();
    assert_eq!(counts, [1, 2, 4, 8, 16, 32, 64]);
    assert_eq!(every(Brush::Removal), [BrushSettings::DEFAULT]);
    let dispositions = [
        BrushSettings::DEFAULT,
        BrushSettings::DEFAULT.next_disposition(),
        BrushSettings::DEFAULT.next_disposition().next_disposition(),
    ];
    assert_eq!(
        dispositions.map(BrushSettings::disposition),
        [
            Disposition::Recycle,
            Disposition::Dissipate,
            Disposition::Remove
        ]
    );
    assert_eq!(
        dispositions[2].next_disposition(),
        BrushSettings::DEFAULT,
        "round again"
    );
    // A brush's settings move only its own amount.
    let doubled = BrushSettings::DEFAULT.scaled(Brush::Energy, true);
    assert_eq!(doubled.amount(Brush::Material), Some(BRUSH_ENERGY));
    assert_eq!(doubled.amount(Brush::Trail), Some(BRUSH_ENERGY));
    assert_eq!(doubled.count(), BRUSH_INTRODUCTION);
    assert_eq!(doubled.disposition(), Disposition::Recycle);
    let trail_doubled = BrushSettings::DEFAULT.scaled(Brush::Trail, true);
    assert_eq!(trail_doubled.amount(Brush::Trail), Some(2.0 * BRUSH_ENERGY));
    assert_eq!(trail_doubled.amount(Brush::Energy), Some(BRUSH_ENERGY));
    assert_eq!(trail_doubled.amount(Brush::Material), Some(BRUSH_ENERGY));
    assert_eq!(trail_doubled.count(), BRUSH_INTRODUCTION);
    assert_eq!(trail_doubled.clone_count(), BRUSH_INTRODUCTION);

    let settings = [Brush::Energy, Brush::Material, Brush::Introduction].map(every);
    let mut made = 0;
    // Every seventh click of the lattice: thousands of cells, both seams.
    for (at, _, energy) in lattice(&viewport, logical, cells).into_iter().step_by(7) {
        let Some(Stroke::Energy { cell, .. }) = energy else {
            continue;
        };
        let click = |brush, settings| {
            stroke(
                brush,
                &viewport,
                logical,
                cells,
                at,
                &Supplies {
                    settings,
                    ..defaults
                },
            )
        };
        for &set in &settings[0] {
            let amount = set.amount(Brush::Energy).expect("an amount");
            assert_eq!(
                click(Brush::Energy, set),
                Some(Stroke::Energy { cell, amount })
            );
        }
        for &set in &settings[1] {
            let amount = set.amount(Brush::Material).expect("an amount");
            assert_eq!(
                click(Brush::Material, set),
                Some(Stroke::Material {
                    cell,
                    amount,
                    direction
                })
            );
        }
        for &set in &settings[2] {
            assert_eq!(
                click(Brush::Introduction, set),
                Some(Stroke::Introduction {
                    cell,
                    count: set.count(),
                    energy: 2.5
                })
            );
        }
        let Some(Stroke::Removal { center, radius, .. }) =
            click(Brush::Removal, BrushSettings::DEFAULT)
        else {
            panic!("no removal at {at:?}");
        };
        for set in dispositions {
            let removal = click(Brush::Removal, set).expect("a removal");
            assert_eq!(
                removal,
                Stroke::Removal {
                    center,
                    radius,
                    disposition: set.disposition()
                }
            );
            assert_eq!(
                removal.intervention(),
                Intervention::RemoveOrganisms {
                    center,
                    radius,
                    disposition: set.disposition()
                }
            );
        }
        made += 1;
    }
    assert!(made > 100, "{made}");
}

/// The payloads are the canonical interventions: an injection of the
/// stroke's energy, or a removal with its disposition, recycled as deaths
/// are by default.
#[test]
fn a_stroke_is_its_canonical_intervention() {
    let energy = Stroke::Energy {
        cell: [3, 29],
        amount: BRUSH_ENERGY,
    };
    assert_eq!(energy.brush(), Brush::Energy);
    assert_eq!(
        energy.intervention(),
        Intervention::InjectEnergy {
            cell: [3, 29],
            amount: 64.0
        }
    );
    let removal = Stroke::Removal {
        center: [1.5, 30.25],
        radius: 2.5,
        disposition: Disposition::Recycle,
    };
    assert_eq!(removal.brush(), Brush::Removal);
    assert_eq!(
        removal.intervention(),
        Intervention::RemoveOrganisms {
            center: [1.5, 30.25],
            radius: 2.5,
            disposition: Disposition::Recycle,
        }
    );
    // `disposed` sends a removal elsewhere, and leaves any other stroke.
    for disposition in Disposition::ALL {
        assert_eq!(
            removal.disposed(disposition).intervention(),
            Intervention::RemoveOrganisms {
                center: [1.5, 30.25],
                radius: 2.5,
                disposition,
            }
        );
        assert_eq!(energy.disposed(disposition), energy);
    }
    let mut direction = [0.0; 32];
    direction[0] = -1.0;
    let material = Stroke::Material {
        cell: [7, 8],
        amount: 12.5,
        direction,
    };
    assert_eq!(material.brush(), Brush::Material);
    assert_eq!(
        material.intervention(),
        Intervention::InjectMaterial {
            cell: [7, 8],
            amount: 12.5,
            direction,
        }
    );
    let introduction = Stroke::Introduction {
        cell: [30, 1],
        count: 8,
        energy: 2.0,
    };
    assert_eq!(introduction.brush(), Brush::Introduction);
    assert_eq!(
        introduction.intervention(),
        Intervention::IntroduceOrganisms {
            cell: [30, 1],
            count: 8,
            energy: 2.0,
        }
    );
    assert_eq!(
        [
            Brush::Energy,
            Brush::Removal,
            Brush::Material,
            Brush::Introduction
        ]
        .map(Brush::name),
        ["energy", "removal", "material", "introduction"]
    );
}

/// Paused at tick 3, a material stroke of a living organism's affinity
/// direction and an introduction apply at the next step with what the
/// direct world stepped with both reports: the energy each moved, bit for
/// bit, and eight introduced organisms; the session ends on that world.
#[test]
fn a_paused_studio_session_applies_material_and_introduction_strokes() {
    let config = small();
    let mut direct = found(&config);
    for _ in 0..3 {
        step_with(&mut direct, &[]);
    }
    let session = spawn(&config);
    for _ in 0..3 {
        session.send(Intent::Step).expect("offered");
    }
    let statuses = gather(&session, Vec::new(), |statuses| {
        statuses.contains(&Status::Stepped { tick: Tick::new(3) })
    });
    let organism = direct.population().ids().nth(11).expect("an organism");
    let affinity = *direct
        .organism_snapshot(organism)
        .expect("inspects")
        .expect("alive")
        .traits
        .affinity();
    let material = Stroke::Material {
        cell: [20, 6],
        amount: BRUSH_ENERGY,
        direction: material_for(&affinity).expect("a direction"),
    };
    let introduction = Stroke::Introduction {
        cell: [2, 29],
        count: BRUSH_INTRODUCTION,
        energy: config.config().population.initial_energy,
    };
    for stroke in [material, introduction] {
        session
            .send(Intent::Intervene {
                stroke,
                seen: Tick::new(3),
            })
            .expect("offered");
    }
    let statuses = gather(&session, statuses, |statuses| {
        count(statuses, is_submitted) == 2
    });
    assert_eq!(
        submissions(&statuses),
        [
            (CommandId::new(1), material, Tick::new(3), Tick::new(3)),
            (CommandId::new(2), introduction, Tick::new(3), Tick::new(3)),
        ]
    );
    session.send(Intent::Step).expect("offered");
    let statuses = gather(&session, statuses, |statuses| {
        count(statuses, is_finished) == 2
    });
    let reports = match direct
        .step_with(&[material.intervention(), introduction.intervention()])
        .expect("steps")
    {
        Stepped::Published(report) => {
            assert_eq!(report.introductions.len(), 8);
            report.interventions
        }
        Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    };
    let finished = applied(&statuses);
    assert_eq!(finished.len(), 2);
    for ((command, tick, published, energy), report) in finished.iter().zip(&reports) {
        assert_eq!(
            (*tick, *published),
            (Tick::new(3), Tick::new(4)),
            "{command:?}"
        );
        assert_eq!(energy.to_bits(), report.applied.to_bits(), "{command:?}");
    }
    assert_eq!(reports[1].introduced, 8);
    assert_eq!(
        finished[1].3,
        8.0 * config.config().population.initial_energy
    );
    let closed = session.close().expect("closes");
    assert_eq!(closed.boundary.tick, Tick::new(4));
    assert_eq!(closed.world.digest(), direct.digest());
}

/// Paused at tick 2, two strokes are accepted for the boundary of tick 2
/// and wait there; the next step applies both, and each reports what the
/// direct world stepped with both at tick 2 reports.
#[test]
fn a_paused_studio_session_applies_strokes_at_its_next_boundary() {
    let config = small();
    let mut direct = found(&config);
    step_with(&mut direct, &[]);
    step_with(&mut direct, &[]);
    let session = spawn(&config);
    session.send(Intent::Step).expect("offered");
    session.send(Intent::Step).expect("offered");
    let statuses = gather(&session, Vec::new(), |statuses| {
        statuses.contains(&Status::Stepped { tick: Tick::new(2) })
    });

    let target = direct.population().ids().nth(5).expect("an organism");
    let center = direct.population().get(target).expect("alive").position;
    let energy = Stroke::Energy {
        cell: [5, 9],
        amount: BRUSH_ENERGY,
    };
    let removal = Stroke::Removal {
        center,
        radius: 3.0,
        disposition: Disposition::Recycle,
    };
    session
        .send(Intent::Intervene {
            stroke: energy,
            seen: Tick::new(1),
        })
        .expect("offered");
    session
        .send(Intent::Intervene {
            stroke: removal,
            seen: Tick::new(2),
        })
        .expect("offered");
    let statuses = gather(&session, statuses, |statuses| {
        count(statuses, is_submitted) == 2
    });
    assert_eq!(
        submissions(&statuses),
        [
            (CommandId::new(1), energy, Tick::new(1), Tick::new(2)),
            (CommandId::new(2), removal, Tick::new(2), Tick::new(2)),
        ]
    );
    // Paused, the commands wait at their boundary.
    std::thread::sleep(OUTCOME_POLL * 10);
    let statuses = gather(&session, statuses, |_| true);
    assert_eq!(count(&statuses, is_finished), 0, "{statuses:?}");

    session.send(Intent::Step).expect("offered");
    let statuses = gather(&session, statuses, |statuses| {
        count(statuses, is_finished) == 2
    });
    assert!(statuses.contains(&Status::Stepped { tick: Tick::new(3) }));
    let reports = step_with(
        &mut direct,
        &[energy.intervention(), removal.intervention()],
    );
    let finished = applied(&statuses);
    assert_eq!(finished.len(), 2);
    for ((command, tick, published, energy), report) in finished.iter().zip(&reports) {
        assert_eq!(
            (*tick, *published),
            (Tick::new(2), Tick::new(3)),
            "{command:?}"
        );
        assert_eq!(energy.to_bits(), report.applied.to_bits(), "{command:?}");
    }
    assert!(finished[0].3 > 0.0 && finished[1].3 > 0.0, "{finished:?}");
    assert!(reports[1].removed >= 1);
    assert_eq!(direct.population().get(target), None, "removed");

    let closed = session.close().expect("closes");
    assert_eq!(closed.boundary.tick, Tick::new(3));
    assert_eq!(closed.world.digest(), direct.digest());
}

/// While the session runs, every stroke applies at the boundary it was
/// accepted for and is published by the next tick; replaying the applied
/// strokes at their ticks, in command order, on a direct world reproduces
/// every reported energy bit for bit and the session's final world. The
/// strokes take amounts the keys set and each removal disposition.
#[test]
fn a_running_studio_session_applies_strokes_where_it_reports() {
    let config = small();
    let session = spawn(&config);
    session.send(Intent::Resume).expect("offered");
    let mut offered = 0;
    for index in 0..16_u32 {
        let stroke = if index % 2 == 0 {
            Stroke::Energy {
                cell: [(index * 7) % 32, (index * 11) % 32],
                amount: BRUSH_ENERGY * f64::from(1_u32 << (index % 6)) / 4.0,
            }
        } else {
            Stroke::Removal {
                center: [f64::from(index) * 1.9, 31.0 - f64::from(index) * 1.3],
                radius: 1.5,
                disposition: Disposition::ALL[(index as usize / 2) % 3],
            }
        };
        if session
            .send(Intent::Intervene {
                stroke,
                seen: Tick::new(0),
            })
            .is_ok()
        {
            offered += 1;
        }
        std::thread::sleep(Duration::from_millis(3));
    }
    // Every stroke applies while the session runs, and only then is it
    // paused: a paused session holds a stroke accepted for the boundary it
    // paused at until a step or a run reaches it, so a pause sent with the
    // last stroke could leave that stroke waiting.
    let statuses = gather(&session, Vec::new(), |statuses| {
        count(statuses, is_submitted) == offered && count(statuses, is_finished) == offered
    });
    session.send(Intent::Pause).expect("offered");
    let statuses = gather(&session, statuses, |statuses| {
        statuses
            .iter()
            .any(|status| matches!(status, Status::Paused { .. }))
    });
    assert!(
        !statuses
            .iter()
            .any(|status| matches!(status, Status::Refused { .. })),
        "{statuses:?}"
    );
    let closed = session.close().expect("closes");

    let submitted = submissions(&statuses);
    let finished = applied(&statuses);
    assert_eq!(submitted.len(), finished.len());
    let mut ticks = Vec::new();
    for ((command, stroke, _, effective), (finished, tick, published, _)) in
        submitted.iter().zip(&finished)
    {
        assert_eq!(command, finished);
        assert_eq!(tick, effective, "{stroke:?}");
        assert_eq!(published.get(), tick.get() + 1);
        ticks.push(*tick);
    }
    ticks.dedup();
    assert!(ticks.len() > 1, "the strokes met more than one boundary");

    let mut direct = found(&config);
    while direct.tick() < closed.boundary.tick {
        let at = direct.tick();
        let here: Vec<_> = submitted
            .iter()
            .zip(&finished)
            .filter(|(_, (_, tick, _, _))| *tick == at)
            .collect();
        let interventions: Vec<_> = here
            .iter()
            .map(|((_, stroke, _, _), _)| stroke.intervention())
            .collect();
        let reports = step_with(&mut direct, &interventions);
        assert_eq!(reports.len(), here.len(), "tick {at:?}");
        for (report, (_, (command, _, _, energy))) in reports.iter().zip(&here) {
            assert_eq!(energy.to_bits(), report.applied.to_bits(), "{command:?}");
        }
    }
    assert_eq!(closed.world.digest(), direct.digest());
}

/// A stroke off the grid, or a disk wider than half the world, is refused
/// with the engine's reason and takes no identity; a stroke still waiting
/// at close never applies, and the close does not wait for it.
#[test]
fn a_studio_session_refuses_bad_strokes_and_closes_with_one_pending() {
    let config = small();
    let undisturbed = found(&config).digest();
    let session = spawn(&config);
    let off = Stroke::Energy {
        cell: [32, 0],
        amount: BRUSH_ENERGY,
    };
    let wide = Stroke::Removal {
        center: [4.0, 4.0],
        radius: 16.5,
        disposition: Disposition::Remove,
    };
    let held = Stroke::Energy {
        cell: [31, 31],
        amount: BRUSH_ENERGY,
    };
    for stroke in [off, wide, held] {
        session
            .send(Intent::Intervene {
                stroke,
                seen: Tick::new(0),
            })
            .expect("offered");
    }
    let statuses = gather(&session, Vec::new(), |statuses| statuses.len() == 3);
    for (status, stroke) in statuses.iter().zip([off, wide]) {
        let Status::Refused {
            intent,
            kind,
            detail,
        } = status
        else {
            panic!("{status:?}");
        };
        assert_eq!(
            *intent,
            Intent::Intervene {
                stroke,
                seen: Tick::new(0)
            }
        );
        assert_eq!(*kind, "numerical-invalid", "{detail}");
    }
    assert_eq!(
        submissions(&statuses),
        [(CommandId::new(1), held, Tick::new(0), Tick::new(0))]
    );
    let started = Instant::now();
    let closed = session.close().expect("closes");
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!(closed.boundary.tick, Tick::new(0));
    assert_eq!(closed.world.digest(), undisturbed);
}

/// Cloning uses the selected stable identity without an affinity or genome
/// readback, and the same cell under a click at every display density.
#[test]
fn cloning_previews_the_selected_donor_count_and_external_endowment() {
    let donor = OrganismId::new(u64::MAX);
    let supplies = Supplies {
        donor: Some(donor),
        founder_energy: 2.25,
        settings: BrushSettings::DEFAULT.scaled(Brush::Cloning, true),
        ..NONE
    };
    let expected = Stroke::Cloning {
        donor,
        cell: [10, 13],
        count: 16,
        energy: 2.25,
    };
    assert_eq!(expected.brush(), Brush::Cloning);
    assert_eq!(expected.brush().name(), "cloning");
    assert_eq!(expected.cell(), Some([10, 13]));
    assert_eq!(
        expected.intervention(),
        Intervention::IntroduceClones {
            donor,
            cell: [10, 13],
            count: 16,
            energy: 2.25,
        }
    );
    assert_eq!(supplies.settings.count(), BRUSH_INTRODUCTION);
    assert_eq!(supplies.settings.amount(Brush::Cloning), None);
    let region = [[5.0, 5.5], [26.0, 28.0]];
    for density in [1, 2, 3] {
        let fitted = Viewport::fit([32.0, 32.0], [800 * density, 600 * density]).expect("fits");
        let viewport = fitted.with_view([5.0, 27.0], 1.7).expect("views");
        let logical = [800.0, 600.0];
        let cells = [64, 16];
        let at = [400.0, 300.0];
        assert_eq!(
            stroke(Brush::Cloning, &viewport, logical, cells, at, &supplies),
            Some(expected)
        );
        let shown = preview(
            Brush::Cloning,
            &viewport,
            Some(logical),
            cells,
            Some(at),
            &supplies,
        );
        assert_eq!(
            shown,
            Preview::Stroke {
                stroke: expected,
                region: Some(region),
            }
        );
        assert_eq!(
            preview_region(&shown),
            Some(Region {
                shape: RegionShape::Rectangle(region),
                effect: RegionEffect::Adds,
            })
        );
        let absent = Supplies {
            donor: None,
            ..supplies
        };
        assert_eq!(
            stroke(Brush::Cloning, &viewport, logical, cells, at, &absent),
            None
        );
        assert_eq!(
            preview(
                Brush::Cloning,
                &viewport,
                Some(logical),
                cells,
                Some(at),
                &absent,
            ),
            Preview::NoDonor
        );
        assert_eq!(preview_region(&Preview::NoDonor), None);
        // The fitted square leaves a 100-point margin, which the zoomed torus fills.
        let left = [10.0, 300.0];
        assert_eq!(
            stroke(Brush::Cloning, &viewport, logical, cells, left, &supplies)
                .and_then(|stroke| stroke.cell()),
            Some([49, 13])
        );
        for supplied in [&supplies, &absent] {
            assert_eq!(
                preview(
                    Brush::Cloning,
                    &fitted,
                    Some(logical),
                    cells,
                    Some(left),
                    supplied,
                ),
                Preview::OffWorld
            );
        }
        assert_eq!(
            drawn_brush(
                Brush::Cloning,
                &viewport,
                logical,
                at,
                [450.0, 350.0],
                &supplies,
            ),
            None
        );
    }
}

/// Real session admission and publication preserve the chosen genome. A donor
/// absent at the command boundary applies zero energy rather than substituting
/// a random founder or another live organism.
#[test]
fn a_paused_studio_session_clones_the_donor_and_reports_absence() {
    let config = small();
    let mut direct = found(&config);
    let donor = direct.population().ids().nth(11).expect("a living donor");
    let session = spawn(&config);
    let strokes = [donor, OrganismId::new(u64::MAX)].map(|donor| Stroke::Cloning {
        donor,
        cell: [2, 29],
        count: 3,
        energy: 2.25,
    });
    for stroke in strokes {
        session
            .send(Intent::Intervene {
                stroke,
                seen: Tick::ZERO,
            })
            .expect("offered");
    }
    let statuses = gather(&session, Vec::new(), |statuses| {
        count(statuses, is_submitted) == 2
    });
    assert_eq!(
        submissions(&statuses),
        [
            (CommandId::new(1), strokes[0], Tick::ZERO, Tick::ZERO),
            (CommandId::new(2), strokes[1], Tick::ZERO, Tick::ZERO),
        ]
    );
    session.send(Intent::Step).expect("offered");
    let statuses = gather(&session, statuses, |statuses| {
        count(statuses, is_finished) == 2
    });
    let expected = [donor, OrganismId::new(u64::MAX)].map(|donor| Intervention::IntroduceClones {
        donor,
        cell: [2, 29],
        count: 3,
        energy: 2.25,
    });
    let reports = step_with(&mut direct, &expected);
    assert_eq!(reports[0].introduced, 3);
    assert_eq!(reports[0].applied.to_bits(), 6.75_f64.to_bits());
    assert_eq!(reports[1].introduced, 0);
    assert_eq!(reports[1].applied.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        applied(&statuses),
        [
            (CommandId::new(1), Tick::ZERO, Tick::new(1), 6.75),
            (CommandId::new(2), Tick::ZERO, Tick::new(1), 0.0),
        ]
    );
    let closed = session.close().expect("closes");
    assert_eq!(closed.boundary.tick, Tick::new(1));
    assert_eq!(closed.world.digest(), direct.digest());
}

/// Closing an unkept paused session uses its existing cancellation path;
/// an accepted clone stroke that has not reached publication creates nothing.
#[test]
fn closing_with_a_pending_clone_stroke_leaves_the_world_unchanged() {
    let config = small();
    let direct = found(&config);
    let donor = direct.population().ids().next().expect("a living donor");
    let session = spawn(&config);
    session
        .send(Intent::Intervene {
            stroke: Stroke::Cloning {
                donor,
                cell: [4, 5],
                count: 8,
                energy: 2.0,
            },
            seen: Tick::ZERO,
        })
        .expect("offered");
    let statuses = gather(&session, Vec::new(), |statuses| {
        count(statuses, is_submitted) == 1
    });
    assert_eq!(count(&statuses, is_finished), 0);
    let closed = session.close().expect("closes");
    assert_eq!(closed.boundary.tick, Tick::ZERO);
    assert_eq!(closed.world.digest(), direct.digest());
}

/// Source edits carry absolute power/composition, while path shifts carry
/// a relative displacement. Neither masquerades as an immediate injection.
#[test]
fn source_strokes_preserve_the_exact_edit_and_translation_payloads() {
    let mut direction = [0.0; 32];
    direction[3] = 1.0;
    direction[17] = -0.0;
    let edit = Stroke::SourceEdit {
        source: 2,
        power: 42.5,
        direction,
    };
    let shift = Stroke::SourceShift {
        source: 2,
        displacement: [-65.0, 3.25],
    };
    for stroke in [edit, shift] {
        assert_eq!(stroke.brush(), Brush::Source);
        assert_eq!(stroke.cell(), None);
        assert_eq!(stroke.disposed(Disposition::Remove), stroke);
    }
    let Intervention::EditSource {
        source,
        power,
        direction: copied,
    } = edit.intervention()
    else {
        panic!("source edits have their own command");
    };
    assert_eq!(source, 2);
    assert_eq!(power.to_bits(), 42.5_f64.to_bits());
    assert_eq!(copied.map(f64::to_bits), direction.map(f64::to_bits));
    assert_eq!(
        shift.intervention(),
        Intervention::ShiftSource {
            source: 2,
            displacement: [-65.0, 3.25],
        }
    );
    let view = Viewport::fit([32.0, 32.0], [800, 600]).expect("fits");
    assert_eq!(
        stroke(
            Brush::Source,
            &view,
            [800.0, 600.0],
            [32, 32],
            [400.0, 300.0],
            &NONE,
        ),
        None,
        "ordinary supplies must not fabricate a source draft"
    );
}

/// The real Studio session thread reads committed source snapshots and
/// applies source edits through the scientific lane. Editing a paused
/// world does nothing until its accepted boundary is published.
#[test]
fn studio_source_edits_and_shifts_apply_at_the_reported_boundary() {
    let config = small();
    let mut direct = found(&config);
    let original = direct.source_snapshot(2).expect("reads").expect("source 2");
    let session = spawn(&config);
    let inspected = |statuses: &[Status]| {
        statuses
            .iter()
            .filter(|status| matches!(status, Status::SourceInspected { .. }))
            .count()
    };
    for source in [2, u32::MAX] {
        session
            .send(Intent::InspectSource {
                source,
                seen: Tick::ZERO,
            })
            .expect("offered");
    }
    let mut statuses = gather(&session, Vec::new(), |statuses| inspected(statuses) == 2);
    assert!(statuses.iter().any(|status| matches!(
        status,
        Status::SourceInspected {
            source: 2,
            seen: Tick::ZERO,
            snapshot: Some(snapshot),
        } if snapshot.tick == Tick::ZERO && snapshot.power.to_bits() == original.power.to_bits()
    )));
    assert!(statuses.iter().any(|status| matches!(
        status,
        Status::SourceInspected {
            source: u32::MAX,
            snapshot: None,
            ..
        }
    )));

    let mut direction = [0.0; 32];
    direction[31] = -1.0;
    let strokes = [
        Stroke::SourceEdit {
            source: 2,
            power: 150.25,
            direction,
        },
        Stroke::SourceShift {
            source: 2,
            displacement: [70.0, -15.0],
        },
    ];
    for stroke in strokes {
        session
            .send(Intent::Intervene {
                stroke,
                seen: Tick::ZERO,
            })
            .expect("offered");
    }
    statuses = gather(&session, statuses, |statuses| {
        count(statuses, is_submitted) == 2
    });
    assert_eq!(
        submissions(&statuses),
        [
            (CommandId::new(1), strokes[0], Tick::ZERO, Tick::ZERO),
            (CommandId::new(2), strokes[1], Tick::ZERO, Tick::ZERO),
        ]
    );
    session
        .send(Intent::InspectSource {
            source: 2,
            seen: Tick::ZERO,
        })
        .expect("offered");
    statuses = gather(&session, statuses, |statuses| inspected(statuses) == 3);
    let pending_snapshot = statuses
        .iter()
        .rev()
        .find_map(|status| match status {
            Status::SourceInspected {
                source: 2,
                snapshot: Some(snapshot),
                ..
            } => Some(snapshot),
            _ => None,
        })
        .expect("source read while command pending");
    assert_eq!(pending_snapshot.power.to_bits(), original.power.to_bits());
    assert_eq!(
        pending_snapshot.direction.map(f64::to_bits),
        original.direction.map(f64::to_bits)
    );
    assert_eq!(
        pending_snapshot.center.map(f64::to_bits),
        original.center.map(f64::to_bits)
    );
    assert_eq!(count(&statuses, is_finished), 0);

    session.send(Intent::Step).expect("offered");
    statuses = gather(&session, statuses, |statuses| {
        count(statuses, is_finished) == 2
    });
    assert_eq!(
        applied(&statuses),
        [
            (CommandId::new(1), Tick::ZERO, Tick::new(1), 0.0),
            (CommandId::new(2), Tick::ZERO, Tick::new(1), 0.0),
        ]
    );
    step_with(
        &mut direct,
        &[
            Intervention::EditSource {
                source: 2,
                power: 150.25,
                direction,
            },
            Intervention::ShiftSource {
                source: 2,
                displacement: [70.0, -15.0],
            },
        ],
    );
    session
        .send(Intent::InspectSource {
            source: 2,
            seen: Tick::new(1),
        })
        .expect("offered");
    statuses = gather(&session, statuses, |statuses| inspected(statuses) == 4);
    let edited = statuses
        .iter()
        .rev()
        .find_map(|status| match status {
            Status::SourceInspected {
                source: 2,
                snapshot: Some(snapshot),
                ..
            } => Some(snapshot),
            _ => None,
        })
        .expect("committed source read");
    assert_eq!(edited.tick, Tick::new(1));
    assert_eq!(edited.power.to_bits(), 150.25_f64.to_bits());
    assert_eq!(
        edited.direction.map(f64::to_bits),
        direction.map(f64::to_bits)
    );
    let expected = direct.source_snapshot(2).expect("reads").expect("source 2");
    assert_eq!(
        edited.center.map(f64::to_bits),
        expected.center.map(f64::to_bits)
    );
    let closed = session.close().expect("closes");
    assert_eq!(closed.boundary.tick, Tick::new(1));
    assert_eq!(
        closed.world.digest(),
        direct.digest(),
        "inspection changes no scientific state"
    );
}

/// The source editor cannot admit a non-existent source, negative power,
/// invalid chemical packet or non-finite displacement.
#[test]
fn invalid_source_strokes_are_refused_without_changing_the_world() {
    let config = small();
    let direct = found(&config);
    let session = spawn(&config);
    let mut invalid_direction = [0.0; 32];
    invalid_direction[0] = 2.0;
    let strokes = [
        Stroke::SourceEdit {
            source: u32::MAX,
            power: 1.0,
            direction: [0.0; 32],
        },
        Stroke::SourceEdit {
            source: 0,
            power: -1.0,
            direction: [0.0; 32],
        },
        Stroke::SourceEdit {
            source: 0,
            power: 1.0,
            direction: invalid_direction,
        },
        Stroke::SourceShift {
            source: 0,
            displacement: [f64::NAN, 0.0],
        },
    ];
    for stroke in strokes {
        session
            .send(Intent::Intervene {
                stroke,
                seen: Tick::ZERO,
            })
            .expect("offered");
    }
    let statuses = gather(&session, Vec::new(), |statuses| {
        statuses
            .iter()
            .filter(|status| matches!(status, Status::Refused { .. }))
            .count()
            == 4
    });
    assert_eq!(count(&statuses, is_submitted), 0);
    let closed = session.close().expect("closes");
    assert_eq!(closed.boundary.tick, Tick::ZERO);
    assert_eq!(closed.world.digest(), direct.digest());
}

/// The inspected affinity's tail is an explicit trail template. Metabolic
/// components never enter it, and an absent direction never becomes neutral
/// energy or material on the other carrier.
#[test]
fn trail_templates_normalize_only_the_eight_trail_components() {
    let mut material = [0.0; MATERIAL_CHANNELS];
    material[0] = 0.125;
    material[23] = -0.25;
    material[24] = 0.3;
    material[27] = -0.0;
    material[31] = -0.4;
    let expected: [f64; TRAIL_CHANNELS] = [0.6, 0.0, 0.0, -0.0, 0.0, 0.0, 0.0, -0.8];
    assert_eq!(
        trail_for(&material)
            .expect("the 3-4-5 direction")
            .map(f64::to_bits),
        expected.map(f64::to_bits)
    );
    material[0] = -0.5;
    material[23] = 0.125;
    assert_eq!(
        trail_for(&material)
            .expect("metabolic channels are independent")
            .map(f64::to_bits),
        expected.map(f64::to_bits)
    );
    material[24..].fill(0.0);
    assert_eq!(
        trail_for(&material),
        None,
        "no fallback to the metabolic prefix"
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        material[31] = bad;
        assert_eq!(trail_for(&material), None);
    }
}

/// Known camera geometry fixes the radius independently of the brush helper:
/// at this square view, one logical point spans 1/(10*zoom) world units.
#[test]
fn trail_clicks_and_drags_capture_periodic_disks_and_one_total_energy() {
    let logical = [320.0, 320.0];
    let at = [160.0, 160.0];
    let center = [31.75, 0.25];
    let mut material = [0.0; MATERIAL_CHANNELS];
    material[0] = 0.125;
    material[24] = 0.3;
    material[27] = -0.0;
    material[31] = -0.4;
    let direction: [f64; TRAIL_CHANNELS] = [0.6, 0.0, 0.0, -0.0, 0.0, 0.0, 0.0, -0.8];
    let supplies = Supplies {
        material: Some(material),
        settings: BrushSettings::DEFAULT
            .scaled(Brush::Trail, true)
            .scaled(Brush::Material, false),
        ..NONE
    };
    assert_eq!(Brush::Trail.name(), "trail");
    for density in [1, 2] {
        let fit = Viewport::fit([32.0, 32.0], [320 * density, 320 * density]).expect("fit");
        for zoom in [1.0, 2.0, 8.0] {
            let viewport = fit.with_view(center, zoom).expect("periodic camera");
            let radius = BRUSH_RADIUS_POINTS / (10.0 * zoom);
            let expected = Stroke::TrailRegion {
                center,
                radius,
                amount: 128.0,
                direction,
            };
            for cells in [[1, 1], [64, 16]] {
                let made = stroke(Brush::Trail, &viewport, logical, cells, at, &supplies)
                    .expect("a trail disk");
                assert_eq!(made, expected, "density {density}, zoom {zoom}");
                assert_eq!(made.cell(), None);
                assert_eq!(made.brush(), Brush::Trail);
                assert_eq!(made.disposed(Disposition::Remove), made);
                assert_eq!(
                    made.intervention(),
                    Intervention::InjectTrailRegion {
                        center,
                        radius,
                        amount: 128.0,
                        direction
                    }
                );
                let Intervention::InjectTrailRegion {
                    direction: recorded,
                    ..
                } = made.intervention()
                else {
                    panic!("the trail carrier");
                };
                assert_eq!(recorded.map(f64::to_bits), direction.map(f64::to_bits));
                let shown = preview(
                    Brush::Trail,
                    &viewport,
                    Some(logical),
                    cells,
                    Some(at),
                    &supplies,
                );
                assert_eq!(
                    shown,
                    Preview::Stroke {
                        stroke: expected,
                        region: None
                    }
                );
                assert_eq!(
                    preview_region(&shown),
                    Some(Region {
                        shape: RegionShape::Disc { center, radius },
                        effect: RegionEffect::Adds
                    })
                );
            }
            for points in [BRUSH_RADIUS_POINTS, 20.0, 2000.0] {
                let radius = (points / (10.0 * zoom)).min(16.0);
                let edge = [at[0] + points, at[1]];
                let expected = Stroke::TrailRegion {
                    center,
                    radius,
                    amount: 128.0,
                    direction,
                };
                assert_eq!(
                    drawn_brush(Brush::Trail, &viewport, logical, at, edge, &supplies),
                    Some(expected)
                );
                let shown = drawing_brush(
                    Brush::Trail,
                    &viewport,
                    Some(logical),
                    at,
                    Some(edge),
                    &supplies,
                );
                assert_eq!(
                    shown,
                    Preview::Drawn {
                        stroke: Some(expected)
                    }
                );
                assert_eq!(
                    preview_region(&shown),
                    Some(Region {
                        shape: RegionShape::Disc { center, radius },
                        effect: RegionEffect::Adds
                    })
                );
            }
            let Some(Stroke::Material {
                direction: unchanged,
                amount,
                ..
            }) = stroke(Brush::Material, &viewport, logical, [32, 32], at, &supplies)
            else {
                panic!("ordinary material is still a cell brush");
            };
            assert_eq!(unchanged.map(f64::to_bits), material.map(f64::to_bits));
            assert_eq!(amount, 32.0);
        }
    }
}

#[test]
fn unavailable_trail_compositions_never_produce_a_stroke_or_outline() {
    let logical = [800.0, 600.0];
    let viewport = Viewport::fit([32.0, 32.0], [1600, 1200]).expect("fit");
    let at = [400.0, 300.0];
    let edge = [440.0, 300.0];
    let mut metabolic_only = [0.0; MATERIAL_CHANNELS];
    metabolic_only[0] = 1.0;
    let mut invalid_tail = metabolic_only;
    invalid_tail[31] = f64::NAN;
    for material in [None, Some(metabolic_only), Some(invalid_tail)] {
        let supplies = Supplies { material, ..NONE };
        assert_eq!(
            stroke(Brush::Trail, &viewport, logical, [32, 32], at, &supplies),
            None
        );
        assert_eq!(
            drawn_brush(Brush::Trail, &viewport, logical, at, edge, &supplies),
            None
        );
        let click = preview(
            Brush::Trail,
            &viewport,
            Some(logical),
            [32, 32],
            Some(at),
            &supplies,
        );
        let drawing = drawing_brush(
            Brush::Trail,
            &viewport,
            Some(logical),
            at,
            Some(edge),
            &supplies,
        );
        assert_eq!(click, Preview::NoTrailMaterial);
        assert_eq!(drawing, Preview::DrawnNoTrailMaterial);
        assert_eq!(preview_region(&click), None);
        assert_eq!(preview_region(&drawing), None);
        assert_eq!(
            preview(
                Brush::Trail,
                &viewport,
                Some(logical),
                [32, 32],
                Some([10.0, 300.0]),
                &supplies
            ),
            Preview::OffWorld
        );
        for bad_edge in [at, [f64::NAN, 300.0], [f64::INFINITY, 300.0]] {
            assert_eq!(
                drawing_brush(
                    Brush::Trail,
                    &viewport,
                    Some(logical),
                    at,
                    Some(bad_edge),
                    &supplies
                ),
                Preview::Drawn { stroke: None }
            );
        }
    }
    assert_eq!(preview_region(&Preview::TrailUnavailable), None);
}

/// The UI mapping has no model dependency; the session owns admission and
/// the exact application boundary. Direct-world oracles use hand-set payloads.
#[test]
fn trail_strokes_apply_on_the_real_dual_carrier_session_and_refuse_single_carrier() {
    let mut raw = small().config().clone();
    raw.model = "field-ecology-v2".into();
    raw.v2 = Some(flife_core::V2Config {
        profile: "minimal".into(),
        enabled_features: vec!["dual-carrier-trails".into()],
        ..Default::default()
    });
    let config = validate(raw).expect("dual-carrier world");
    let mut direct = found(&config);
    let viewport = Viewport::fit([32.0, 32.0], [640, 640]).expect("fits");
    let mut material = [0.0; MATERIAL_CHANNELS];
    material[24] = 0.3;
    material[31] = -0.4;
    let supplies = Supplies {
        material: Some(material),
        ..NONE
    };
    let direction: [f64; TRAIL_CHANNELS] = [0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.8];
    let strokes = [
        stroke(
            Brush::Trail,
            &viewport,
            [640.0, 640.0],
            [32, 32],
            [5.0, 5.0],
            &supplies,
        )
        .expect("clicked trail"),
        drawn_brush(
            Brush::Trail,
            &viewport,
            [640.0, 640.0],
            [630.0, 5.0],
            [670.0, 5.0],
            &supplies,
        )
        .expect("drawn trail across a seam"),
    ];
    let oracle = [
        Intervention::InjectTrailRegion {
            center: [0.25, 0.25],
            radius: 0.6,
            amount: 64.0,
            direction,
        },
        Intervention::InjectTrailRegion {
            center: [31.5, 0.25],
            radius: 2.0,
            amount: 64.0,
            direction,
        },
    ];
    let session = spawn(&config);
    for stroke in strokes {
        session
            .send(Intent::Intervene {
                stroke,
                seen: Tick::ZERO,
            })
            .expect("offered");
    }
    let statuses = gather(&session, Vec::new(), |statuses| {
        count(statuses, is_submitted) == 2
    });
    assert_eq!(count(&statuses, is_finished), 0);
    for (index, (_, stroke, seen, effective)) in submissions(&statuses).iter().enumerate() {
        assert_eq!(*stroke, strokes[index]);
        assert_eq!((*seen, *effective), (Tick::ZERO, Tick::ZERO));
    }
    session.send(Intent::Step).expect("offered");
    let statuses = gather(&session, statuses, |statuses| {
        count(statuses, is_finished) == 2
    });
    let reports = step_with(&mut direct, &oracle);
    for ((_, tick, published, energy), report) in applied(&statuses).iter().zip(&reports) {
        assert_eq!((*tick, *published), (Tick::ZERO, Tick::new(1)));
        assert_eq!(energy.to_bits(), report.applied.to_bits());
        assert!(*energy > 0.0 && *energy <= BRUSH_ENERGY);
    }
    let closed = session.close().expect("closes");
    assert_eq!(closed.boundary.tick, Tick::new(1));
    assert_eq!(closed.world.digest(), direct.digest());

    let single = small();
    let before = found(&single).digest();
    let session = spawn(&single);
    session
        .send(Intent::Intervene {
            stroke: strokes[0],
            seen: Tick::ZERO,
        })
        .expect("offered");
    let statuses = gather(&session, Vec::new(), |statuses| {
        statuses
            .iter()
            .any(|status| matches!(status, Status::Refused { .. }))
    });
    assert_eq!(count(&statuses, is_submitted), 0);
    let closed = session.close().expect("closes");
    assert_eq!(closed.boundary.tick, Tick::ZERO);
    assert_eq!(closed.world.digest(), before);
}

#[test]
fn field_depletion_disks_capture_fraction_without_needing_a_selected_organism() {
    let viewport = Viewport::fit([32.0, 32.0], [640, 640]).expect("fit");
    for (brush, carrier) in [
        (Brush::DepleteNutrient, flife_engine::FieldCarrier::Nutrient),
        (Brush::DepleteTrail, flife_engine::FieldCarrier::Trail),
    ] {
        let settings = BrushSettings::DEFAULT
            .adjusted_depletion(brush, false)
            .adjusted_depletion(brush, false);
        let supplies = Supplies { settings, ..NONE };
        let clicked = stroke(
            brush,
            &viewport,
            [640.0, 640.0],
            [32, 32],
            [5.0, 5.0],
            &supplies,
        )
        .expect("click needs no composition or donor");
        let expected = Stroke::DepleteField {
            center: [0.25, 0.25],
            radius: 0.6,
            fraction: 0.5,
            carrier,
        };
        assert_eq!(clicked, expected);
        assert_eq!(clicked.cell(), None);
        assert_eq!(clicked.brush(), brush);
        assert_eq!(clicked.disposed(Disposition::Recycle), expected);
        assert_eq!(
            clicked.intervention(),
            Intervention::RemoveFieldRegion {
                center: [0.25, 0.25],
                radius: 0.6,
                fraction: 0.5,
                carrier,
            }
        );
        let shown = preview(
            brush,
            &viewport,
            Some([640.0, 640.0]),
            [32, 32],
            Some([5.0, 5.0]),
            &supplies,
        );
        assert_eq!(
            shown,
            Preview::Stroke {
                stroke: expected,
                region: None
            }
        );
        assert_eq!(
            preview_region(&shown),
            Some(Region {
                shape: RegionShape::Disc {
                    center: [0.25, 0.25],
                    radius: 0.6
                },
                effect: RegionEffect::Removes,
            })
        );
        let drawn = drawn_brush(
            brush,
            &viewport,
            [640.0, 640.0],
            [630.0, 5.0],
            [670.0, 5.0],
            &supplies,
        );
        assert_eq!(
            drawn,
            Some(Stroke::DepleteField {
                center: [31.5, 0.25],
                radius: 2.0,
                fraction: 0.5,
                carrier,
            })
        );
        assert_eq!(settings.scaled(brush, true), settings);
        assert_eq!(settings.amount(brush), None);
    }
    assert_eq!(preview_region(&Preview::TrailDepletionUnavailable), None);
}

#[test]
fn field_depletion_strokes_match_the_real_session_and_preserve_carrier_admission() {
    let viewport = Viewport::fit([32.0, 32.0], [640, 640]).expect("fit");
    for (brush, carrier) in [
        (Brush::DepleteNutrient, flife_engine::FieldCarrier::Nutrient),
        (Brush::DepleteTrail, flife_engine::FieldCarrier::Trail),
    ] {
        let mut raw = small().config().clone();
        if carrier == flife_engine::FieldCarrier::Trail {
            raw.model = "field-ecology-v2".into();
            raw.v2 = Some(flife_core::V2Config {
                profile: "minimal".into(),
                enabled_features: vec!["dual-carrier-trails".into()],
                ..Default::default()
            });
        }
        let config = validate(raw).expect("world");
        let mut direct = found(&config);
        let injection = if carrier == flife_engine::FieldCarrier::Nutrient {
            Stroke::EnergyRegion {
                center: [0.25, 0.25],
                radius: 2.0,
                amount: 64.0,
            }
        } else {
            Stroke::TrailRegion {
                center: [0.25, 0.25],
                radius: 2.0,
                amount: 64.0,
                direction: [0.0; TRAIL_CHANNELS],
            }
        };
        let supplies = Supplies {
            settings: BrushSettings::DEFAULT
                .adjusted_depletion(brush, false)
                .adjusted_depletion(brush, false),
            ..NONE
        };
        let strokes = [
            injection,
            stroke(
                brush,
                &viewport,
                [640.0, 640.0],
                [32, 32],
                [5.0, 5.0],
                &supplies,
            )
            .expect("click"),
            drawn_brush(
                brush,
                &viewport,
                [640.0, 640.0],
                [630.0, 5.0],
                [670.0, 5.0],
                &NONE,
            )
            .expect("drawn disk"),
        ];
        // Independent world-space payloads: the UI conversion does not
        // compute the oracle's geometry or captured removal fractions.
        let oracle = [
            injection.intervention(),
            Intervention::RemoveFieldRegion {
                center: [0.25, 0.25],
                radius: 0.6,
                fraction: 0.5,
                carrier,
            },
            Intervention::RemoveFieldRegion {
                center: [31.5, 0.25],
                radius: 2.0,
                fraction: 1.0,
                carrier,
            },
        ];
        let session = spawn(&config);
        for stroke in strokes {
            session
                .send(Intent::Intervene {
                    stroke,
                    seen: Tick::ZERO,
                })
                .expect("offered");
        }
        let statuses = gather(&session, Vec::new(), |statuses| {
            count(statuses, is_submitted) == 3
        });
        assert_eq!(count(&statuses, is_finished), 0);
        session.send(Intent::Step).expect("step offered");
        let statuses = gather(&session, statuses, |statuses| {
            count(statuses, is_finished) == 3
        });
        let reports = step_with(&mut direct, &oracle);
        for ((_, tick, published, energy), report) in applied(&statuses).iter().zip(&reports) {
            assert_eq!((*tick, *published), (Tick::ZERO, Tick::new(1)));
            assert_eq!(energy.to_bits(), report.applied.to_bits());
            assert!(*energy > 0.0);
            assert_eq!(report.removed, 0, "field depletion removes no organisms");
        }
        let closed = session.close().expect("closes");
        assert_eq!(closed.boundary.tick, Tick::new(1));
        assert_eq!(closed.world.digest(), direct.digest());
    }
    let config = small();
    let before = found(&config).digest();
    let session = spawn(&config);
    session
        .send(Intent::Intervene {
            stroke: Stroke::DepleteField {
                center: [0.25, 0.25],
                radius: 0.6,
                fraction: 1.0,
                carrier: flife_engine::FieldCarrier::Trail,
            },
            seen: Tick::ZERO,
        })
        .expect("offered");
    let statuses = gather(&session, Vec::new(), |statuses| {
        statuses
            .iter()
            .any(|status| matches!(status, Status::Refused { .. }))
    });
    assert_eq!(count(&statuses, is_submitted), 0);
    let closed = session.close().expect("closes");
    assert_eq!(closed.world.digest(), before);
    assert_eq!(closed.boundary.tick, Tick::ZERO);
}
