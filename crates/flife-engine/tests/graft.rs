//! FL-042 evidence (plan §14.5): `World::graft` puts a local package's
//! matter into a founding host.
//!
//! The oracles are this file's own: minimum-image displacements computed
//! with `rem_euclid` on the package's torus, positions and cells placed on
//! the host's torus the same way, and the host's and the package's
//! populations, genomes and fields read directly before the graft.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers: a failure in one is a test failure"
)]

use std::collections::BTreeMap;

use flife_core::ValidatedConfig;
use flife_core::checkpoint::{CheckpointReader, CheckpointWriter};
use flife_engine::{
    Arrangement, Graft, GraftContents, HeldOutput, NumericalProfile, Organism, Stepped,
    WORLD_CHECKPOINT_CHUNKS, World,
};
use flife_field::Cell;

const PLAN: &str = include_str!("../../../COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md");

/// Appendix A's 32 × 32 test ecology with `extra` overrides.
fn ecology(extra: &[(&str, &str, &str)]) -> ValidatedConfig {
    let appendix = PLAN.find("## Appendix A").map_or("", |at| &PLAN[at..]);
    let start = appendix
        .find("```toml\n")
        .map_or(0, |at| at + "```toml\n".len());
    let length = appendix[start..].find("```").unwrap_or(0);
    let mut lines: Vec<String> = appendix[start..start + length]
        .lines()
        .map(str::to_owned)
        .collect();
    let mut overrides = vec![
        ("world", "width", "32.0"),
        ("world", "height", "32.0"),
        ("world", "grid_width", "32"),
        ("world", "grid_height", "32"),
        ("population", "initial_count", "48"),
        ("population", "maximum_count", "1024"),
        ("population", "initial_energy", "3.0"),
        ("sources", "count", "4"),
        ("sources", "power_per_source", "120.0"),
        ("sources", "sigma_world_units", "3.0"),
        ("sources", "path_direction_interval_seconds", "2.0"),
        ("chemistry", "uptake_capacity_per_second", "8.0"),
        ("costs", "basal_energy_per_second", "0.6"),
        (
            "reproduction",
            "minimum_parent_energy_before_attempt",
            "2.2",
        ),
        ("reproduction", "maximum_attempt_rate_per_second", "4.0"),
        ("reproduction", "cooldown_seconds", "0.25"),
        // Controllers every four ticks, so a founder's phase depends
        // on its identity.
        ("controller", "evaluation_interval_ticks", "4"),
    ];
    overrides.extend_from_slice(extra);
    for (section, key, value) in overrides {
        // An empty section names a top-level key, before the first header.
        let first = if section.is_empty() {
            0
        } else {
            let header = format!("[{section}]");
            lines
                .iter()
                .position(|line| line.trim() == header)
                .expect("a section")
                + 1
        };
        let line = lines[first..]
            .iter()
            .take_while(|line| !line.starts_with('['))
            .position(|line| line.split('=').next().map(str::trim) == Some(key))
            .map(|offset| first + offset)
            .expect("a key");
        lines[line] = format!("{key} = {value}");
    }
    ValidatedConfig::from_toml(&lines.join("\n")).expect("a valid configuration")
}

/// A 48 × 48 host of one-unit cells, seeded otherwise.
fn wide() -> ValidatedConfig {
    ecology(&[
        ("world", "width", "48.0"),
        ("world", "height", "48.0"),
        ("world", "grid_width", "48"),
        ("world", "grid_height", "48"),
        ("", "seed", "7"),
    ])
}

fn profile() -> NumericalProfile {
    NumericalProfile::reference_f32().expect("profile")
}

fn found(config: &ValidatedConfig) -> World {
    World::found(config, Arrangement::FreeList, profile()).expect("founds")
}

fn step(world: &mut World) {
    match world.step().expect("the tick advances") {
        Stepped::Published(_) => {}
        Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    }
}

fn world_at(config: &ValidatedConfig, tick: u64) -> World {
    let mut world = found(config);
    while world.tick().get() < tick {
        step(&mut world);
    }
    world
}

/// The minimum-image component `to − from` on a period of `side`.
fn wrapped(from: f64, to: f64, side: f64) -> f64 {
    (to - from + side / 2.0).rem_euclid(side) - side / 2.0
}

/// Whether `position` lies within `radius` of `center` on a torus of
/// `sides`.
fn inside(center: [f64; 2], radius: f64, position: [f64; 2], sides: [f64; 2]) -> bool {
    let dx = wrapped(center[0], position[0], sides[0]);
    let dy = wrapped(center[1], position[1], sides[1]);
    dx * dx + dy * dy <= radius * radius
}

/// A world's sides, cells and cell size, read from its grid.
struct Shape {
    sides: [f64; 2],
    cells: [u32; 2],
    cell: [f64; 2],
}

impl Shape {
    fn of(world: &World) -> Self {
        let grid = world.field().grid();
        Self {
            sides: [grid.world_width(), grid.world_height()],
            cells: [grid.cells_x(), grid.cells_y()],
            cell: [grid.cell_width(), grid.cell_height()],
        }
    }
}

fn bits(cell: Cell) -> Vec<u32> {
    std::iter::once(cell.energy)
        .chain(cell.moments)
        .map(f32::to_bits)
        .collect()
}

fn field_cell_bits(world: &World, x: u32, y: u32) -> Vec<u32> {
    let field = world.field();
    let mut values = bits(field.cell(x, y).expect("a cell"));
    if let Some((energy, moments)) = field.trail_cell(x, y) {
        values.push(energy.to_bits());
        values.extend(moments.into_iter().map(f32::to_bits));
    }
    if let Some((east, south)) = field.vascular_edges() {
        let index = field.grid().cell_index(x, y).expect("cell index");
        values.extend([east[index].to_bits(), south[index].to_bits()]);
    }
    values
}

fn round_trip(world: &World) -> World {
    let mut writer = CheckpointWriter::new(&world.config().config().model);
    world.write_checkpoint(&mut writer).expect("checkpoints");
    let bytes = writer.finish().expect("seals");
    let reader = CheckpointReader::parse(&bytes, &WORLD_CHECKPOINT_CHUNKS).expect("parses");
    World::read_checkpoint(&reader, profile()).expect("restores")
}

/// Graft the crop of `center`/`radius` of a world of `source` at tick 75
/// into a founding host of `host` moved by `offset`, and check it against
/// the oracle: the field, the host's survivors, the grafted founders and
/// their genomes, the holdings, and a checkpoint that restores and runs on
/// identically. Each axis has its own sides and cell size.
fn grafts_as_the_oracle_says(
    source: &ValidatedConfig,
    host: &ValidatedConfig,
    center: [f64; 2],
    radius: f64,
    offset: [i64; 2],
    contents: GraftContents,
) {
    let source = world_at(source, 75);
    let (package, _) = source.cropped(center, radius).expect("a crop");
    let mut before = found(host);
    // Give selective grafts an already populated field and nontrivial
    // identity cursors while retaining the required founding boundary.
    if contents != GraftContents::Whole {
        before
            .graft(&package, center, radius, [0, 0])
            .expect("seed host");
        assert!(before.field().energy_total() > 0.0);
    }
    let mut world = round_trip(&before);
    let report: Graft = if contents == GraftContents::Whole {
        let report = world
            .graft(&package, center, radius, offset)
            .expect("grafts");
        let mut explicit = round_trip(&before);
        assert_eq!(
            explicit
                .graft_with_contents(&package, center, radius, offset, contents)
                .expect("explicit whole"),
            report
        );
        assert_eq!(
            world.digest(),
            explicit.digest(),
            "whole wrapper is unchanged"
        );
        report
    } else {
        world
            .graft_with_contents(&package, center, radius, offset, contents)
            .expect("selected graft")
    };
    let takes_field = contents != GraftContents::Organisms;
    let takes_organisms = contents != GraftContents::Field;

    let (from, to) = (Shape::of(&package), Shape::of(&world));
    assert_eq!(from.cell, to.cell, "one cell size");
    let target = [0, 1].map(|axis| {
        (center[axis] + offset[axis] as f64 * to.cell[axis]).rem_euclid(to.sides[axis])
    });
    assert_eq!(report.center, target);
    let place = |position: [f64; 2]| {
        [0, 1].map(|axis| {
            (target[axis] + wrapped(center[axis], position[axis], from.sides[axis]))
                .rem_euclid(to.sides[axis])
        })
    };

    // The field: package cells to their places, the rest the host's.
    let mut landed = BTreeMap::new();
    for y in 0..from.cells[1] {
        for x in 0..from.cells[0] {
            let at = [
                (f64::from(x) + 0.5) * from.cell[0],
                (f64::from(y) + 0.5) * from.cell[1],
            ];
            if takes_field && inside(center, radius, at, from.sides) {
                let placed = place(at);
                let [hx, hy] = [0, 1].map(|axis| (placed[axis] / to.cell[axis]).floor() as u32);
                assert!(
                    landed.insert((hx, hy), (x, y)).is_none(),
                    "one cell per place"
                );
            }
        }
    }
    assert_eq!(
        !landed.is_empty(),
        takes_field,
        "only selected field cells land"
    );
    assert_eq!(report.cells, landed.len() as u64);
    let mut displaced_field = 0.0;
    for y in 0..to.cells[1] {
        for x in 0..to.cells[0] {
            let grafted = field_cell_bits(&world, x, y);
            let host_cell = before.field().cell(x, y).expect("a cell");
            match landed.get(&(x, y)) {
                Some(&(px, py)) => {
                    displaced_field += f64::from(host_cell.energy);
                    if let Some((energy, _)) = before.field().trail_cell(x, y) {
                        displaced_field += f64::from(energy);
                    }
                    assert_eq!(grafted, field_cell_bits(&package, px, py));
                }
                None => assert_eq!(grafted, field_cell_bits(&before, x, y)),
            }
        }
    }
    assert!((report.displaced_field - displaced_field).abs() <= 1e-12 * displaced_field.max(1.0));

    // The host's founders outside the disk, unchanged; those in it, gone.
    let survivors: Vec<Organism> = before
        .population()
        .iter()
        .filter(|organism| !takes_organisms || !inside(target, radius, organism.position, to.sides))
        .collect();
    let displaced: Vec<Organism> = before
        .population()
        .iter()
        .filter(|organism| takes_organisms && inside(target, radius, organism.position, to.sides))
        .collect();
    assert_eq!(report.displaced_organisms, displaced.len() as u64);
    assert_eq!(
        report.displaced_organism_energy.to_bits(),
        displaced
            .iter()
            .fold(0.0, |total, organism| total + organism.energy)
            .to_bits()
    );
    let rows: Vec<Organism> = world.population().iter().collect();
    assert_eq!(&rows[..survivors.len()], survivors.as_slice());
    for organism in &survivors {
        assert_eq!(
            world.population().genome(organism.id),
            before.population().genome(organism.id)
        );
    }

    // The package's organisms as founders with the host's next identities.
    let founder = before.population().iter().next().expect("a founder");
    let grafted = &rows[survivors.len()..];
    let packed: Vec<Organism> = package
        .population()
        .iter()
        .filter(|_| takes_organisms)
        .collect();
    assert_eq!(grafted.len(), packed.len());
    assert!(!package.population().is_empty(), "the crop holds organisms");
    assert_eq!(report.organisms, packed.len() as u64);
    let first = before.population().latest().expect("founders").get() + 1;
    let mut lineages = BTreeMap::new();
    for (index, (new, old)) in grafted.iter().zip(&packed).enumerate() {
        let id = first + index as u64;
        assert_eq!(new.id.get(), id);
        let lineage = *lineages.entry(old.lineage).or_insert(id);
        assert_eq!(new.lineage.get(), lineage, "kin stay kin");
        assert_eq!(
            (new.parent, new.generation.get(), new.birth_tick.get()),
            (None, 0, 0)
        );
        assert_eq!(new.cooldown_deadline, founder.cooldown_deadline);
        assert_eq!(
            u64::from(new.phase),
            id % u64::from(host.config().controller.evaluation_interval_ticks),
            "a founder's stable phase"
        );
        assert_eq!(new.held, HeldOutput::INVALID);
        assert_eq!(new.energy_change_rate, 0.0);
        assert_eq!(
            (new.velocity, new.energy.to_bits()),
            (old.velocity, old.energy.to_bits())
        );
        let placed = place(old.position);
        for axis in 0..2 {
            assert!(
                (new.position[axis] - placed[axis]).abs() < 1e-9,
                "{} at {:?}, not {placed:?}",
                new.id,
                new.position
            );
        }
        let genome = world.population().genome(new.id).expect("a genome");
        let original = package.population().genome(old.id).expect("a genome");
        assert_eq!(genome.id(), new.genome);
        assert_eq!(genome.parent(), None);
        assert_eq!(genome.topology(), original.topology());
        assert_eq!(genome.traits(), original.traits());
        assert_eq!(genome.parameters(), original.parameters());
    }
    assert_eq!(report.lineages, lineages.len() as u64);
    if !takes_organisms {
        assert_eq!(world.identities(), before.identities());
        assert_eq!(
            world.quota().allocated_bytes(),
            before.quota().allocated_bytes()
        );
        assert_eq!(
            world.quota().logical_bytes(),
            before.quota().logical_bytes()
        );
    }

    // Holdings: the host's, less what was displaced, plus the endowment.
    let expected =
        report.before.total() - report.displaced_field - report.displaced_organism_energy
            + report.endowment.total();
    assert!(
        (report.after.total() - expected).abs() <= 1e-9 * expected,
        "{report:?}"
    );
    assert_eq!(
        world.ledger().holdings().total().to_bits(),
        report.after.total().to_bits()
    );
    assert_eq!(
        report.endowment.field().to_bits(),
        if takes_field {
            package.ledger().holdings().field()
        } else {
            0.0
        }
        .to_bits()
    );
    assert_eq!(
        report.endowment.organisms().to_bits(),
        if takes_organisms {
            package.ledger().holdings().organisms()
        } else {
            0.0
        }
        .to_bits()
    );

    // It is a world: its checkpoint restores and runs on identically.
    let mut restored = round_trip(&world);
    assert_eq!(restored.digest(), world.digest());
    for _ in 0..30 {
        step(&mut world);
        step(&mut restored);
        assert_eq!(restored.digest(), world.digest());
    }
}

/// Into a host of the source's size, moved 8 cells east and 4 north.
#[test]
fn a_crop_grafts_into_a_host_of_its_size() {
    grafts_as_the_oracle_says(
        &ecology(&[]),
        &ecology(&[("", "seed", "7")]),
        [16.0, 16.0],
        6.0,
        [8, -4],
        GraftContents::Whole,
    );
}

/// Into a wider host, across both of the source's seams: a cell or an
/// organism the source wrapped lands beside the disk's centre in the host,
/// not a source-width away.
#[test]
fn a_crop_across_the_seams_grafts_into_a_wider_host() {
    grafts_as_the_oracle_says(
        &ecology(&[]),
        &wide(),
        [0.5, 0.5],
        5.0,
        [20, 30],
        GraftContents::Whole,
    );
}

/// Cells half a unit wide and a unit tall, from a square source into an
/// oblong host (40 × 48), across both of the source's seams: each axis
/// moves by its own cell size and wraps on its own side.
#[test]
fn a_crop_of_oblong_cells_grafts_into_an_oblong_host() {
    let source = ecology(&[("world", "grid_width", "64")]);
    let host = ecology(&[
        ("world", "width", "40.0"),
        ("world", "height", "48.0"),
        ("world", "grid_width", "80"),
        ("world", "grid_height", "48"),
        ("", "seed", "7"),
    ]);
    grafts_as_the_oracle_says(
        &source,
        &host,
        [31.75, 0.5],
        5.0,
        [7, 30],
        GraftContents::Whole,
    );
}

#[test]
fn selected_components_cross_the_seams_without_changing_the_other_component() {
    for contents in [GraftContents::Organisms, GraftContents::Field] {
        grafts_as_the_oracle_says(&ecology(&[]), &wide(), [0.5, 0.5], 5.0, [20, 30], contents);
    }
}

#[test]
fn selected_components_preserve_dual_carriers_and_vascular_edges() {
    let config = v2_ecology("");
    let initial = found(&config);
    assert!(initial.field().trail_energy().is_some());
    assert!(initial.field().has_vascular());
    for contents in [GraftContents::Organisms, GraftContents::Field] {
        grafts_as_the_oracle_says(&config, &config, [0.5, 0.5], 5.0, [20, 24], contents);
    }
}

#[test]
fn field_only_grafts_do_not_consume_genome_or_population_capacity() {
    let center = [16.0, 16.0];
    let radius = 6.0;
    let source = found(&ecology(&[
        ("population", "initial_count", "192"),
        ("field_initialization", "energy_per_cell", "2.5"),
    ]));
    let package = source.cropped(center, radius).expect("dense crop").0;
    let limit = found(&ecology(&[])).quota().logical_bytes().to_string();
    for (overrides, kind, why) in [
        (
            vec![("controller", "canonical_weight_dtype", "\"f16\"")],
            "state-conflict",
            "parameter type",
        ),
        (
            vec![("chemistry", "motion_response_norm_limit", "0.01")],
            "numerical-invalid",
            "motion response",
        ),
        (
            vec![("population", "maximum_count", "48")],
            "budget-exhausted",
            "live population",
        ),
        (
            vec![("execution", "maximum_logical_genome_bytes", limit.as_str())],
            "budget-exhausted",
            "logical genome bytes",
        ),
    ] {
        let config = ecology(&overrides);
        let mut world = found(&config);
        let before = found(&config);
        assert!(
            package.population().len() as u64
                > world
                    .measure_region(center, radius)
                    .expect("measure")
                    .organisms
        );
        let error = world
            .graft_with_contents(&package, center, radius, [0, 0], GraftContents::Organisms)
            .expect_err("selected organisms are incompatible or exceed capacity");
        assert_eq!(error.kind(), kind, "{error}");
        assert!(error.to_string().contains(why), "{error}");
        assert_eq!(world.digest(), before.digest(), "refusal is atomic");

        let field_bytes = world.graft_bytes_with_contents(&package, GraftContents::Field);
        assert_eq!(
            field_bytes,
            world.field().allocated_bytes() * 2 + world.field().grid().cell_count()
        );
        assert_eq!(
            field_bytes,
            world.graft_bytes_with_contents(&before, GraftContents::Field),
            "ignored package genomes require no staging"
        );
        assert_eq!(
            world.graft_bytes(&package),
            field_bytes + world.graft_bytes_with_contents(&package, GraftContents::Organisms)
        );

        let report = world
            .graft_with_contents(&package, center, radius, [0, 0], GraftContents::Field)
            .expect("field fits regardless of organism limits");
        assert_eq!(
            world.population().iter().collect::<Vec<_>>(),
            before.population().iter().collect::<Vec<_>>()
        );
        for organism in before.population().iter() {
            assert_eq!(
                world.population().genome(organism.id),
                before.population().genome(organism.id)
            );
        }
        assert_eq!(world.identities(), before.identities());
        assert_eq!(
            world.quota().logical_bytes(),
            before.quota().logical_bytes()
        );
        assert_eq!(
            world.quota().allocated_bytes(),
            before.quota().allocated_bytes()
        );
        assert_eq!(
            (
                report.displaced_organisms,
                report.organisms,
                report.lineages
            ),
            (0, 0, 0)
        );
        assert_eq!(report.displaced_organism_energy, 0.0);
        assert_eq!(report.endowment.organisms(), 0.0);
        assert_eq!(report.after.organisms(), report.before.organisms());
        assert_eq!(
            report.endowment.field(),
            package.ledger().holdings().field()
        );
        assert!(report.after.field() > report.before.field());
        assert_eq!(round_trip(&world).digest(), world.digest());
    }
}

#[test]
fn field_only_refuses_invalid_field_geometry_and_layout_atomically() {
    let source = found(&ecology(&[(
        "field_initialization",
        "energy_per_cell",
        "2.5",
    )]));
    let package = source.cropped([16.0, 16.0], 6.0).expect("crop").0;
    let duplicate = source.cropped([16.5, 16.5], 8.0).expect("larger crop").0;
    let dual = world_at(&v2_ecology(""), 4)
        .cropped([16.0, 16.0], 6.0)
        .expect("dual crop")
        .0;
    let vascular = world_at(
        &v2_ecology("[v2]\nprofile = \"minimal\"\n[v2.vascular]\nenabled = true\n"),
        4,
    )
    .cropped([16.0, 16.0], 6.0)
    .expect("vascular crop")
    .0;
    for (config, donor, center, radius, why) in [
        (
            ecology(&[("world", "grid_width", "64")]),
            &package,
            [16.0, 16.0],
            6.0,
            "the package's cells are",
        ),
        (
            ecology(&[]),
            &source,
            [16.0, 16.0],
            6.0,
            "outside its disk and is not empty",
        ),
        (
            ecology(&[
                ("world", "width", "16.0"),
                ("world", "height", "16.0"),
                ("world", "grid_width", "16"),
                ("world", "grid_height", "16"),
            ]),
            &duplicate,
            [16.5, 16.5],
            8.0,
            "land on the host's cell",
        ),
        (
            ecology(&[]),
            &dual,
            [16.0, 16.0],
            6.0,
            "the package's field",
        ),
        (
            v2_ecology("[v2]\nprofile = \"minimal\"\n"),
            &vascular,
            [16.0, 16.0],
            6.0,
            "the package's field",
        ),
    ] {
        let mut host = found(&config);
        let digest = host.digest();
        let error = host
            .graft_with_contents(donor, center, radius, [0, 0], GraftContents::Field)
            .expect_err("selected field must be compatible");
        assert_eq!(error.kind(), "state-conflict", "{error}");
        assert!(error.to_string().contains(why), "{error}");
        assert_eq!(host.digest(), digest);
    }
}

#[test]
fn organism_only_grafts_preserve_a_different_field_resolution_and_vascular_layout() {
    let source_config = v2_ecology("[v2]\nprofile = \"minimal\"\n[v2.vascular]\nenabled = true\n");
    let source = world_at(&source_config, 4);
    let center = [16.0, 16.0];
    let radius = 6.0;
    let package = source.cropped(center, radius).expect("crop").0;
    let mut host_config = v2_ecology("[v2]\nprofile = \"minimal\"\n").config().clone();
    host_config.world.grid_width = 64;
    host_config.field_initialization.energy_per_cell = 1.25;
    let host_config = flife_core::validate(host_config).expect("valid host");
    let before = found(&host_config);
    let mut host = found(&host_config);
    assert!(!package.population().is_empty());
    assert_ne!(
        host.field().grid().cell_width(),
        package.field().grid().cell_width()
    );
    assert_ne!(host.field().has_vascular(), package.field().has_vascular());
    let report = host
        .graft_with_contents(&package, center, radius, [4, 3], GraftContents::Organisms)
        .expect("only organism compatibility matters");
    assert_eq!(
        report.center,
        [18.0, 19.0],
        "offset uses the host's cell dimensions"
    );
    assert_eq!(
        (
            report.cells,
            report.displaced_field,
            report.endowment.field()
        ),
        (0, 0.0, 0.0)
    );
    assert_eq!(report.organisms, package.population().len() as u64);
    assert_eq!(report.after.field(), report.before.field());
    for y in 0..host.field().grid().cells_y() {
        for x in 0..host.field().grid().cells_x() {
            assert_eq!(field_cell_bits(&host, x, y), field_cell_bits(&before, x, y));
        }
    }
    let mut restored = round_trip(&host);
    assert_eq!(restored.digest(), host.digest());
    for _ in 0..8 {
        step(&mut host);
        step(&mut restored);
        assert_eq!(restored.digest(), host.digest());
    }
}

/// Refused: a host that has run, cells of another size, genomes of another
/// parameter type, a package holding matter outside its disk, cells that
/// would land twice, a host whose limits refuse the package's organisms,
/// and too many organisms for the host. Each leaves the host as it was.
#[test]
fn a_refused_graft_leaves_the_host_as_it_was() {
    let source = world_at(&ecology(&[]), 75);
    let (package, _) = source.cropped([16.0, 16.0], 6.0).expect("a crop");
    // `kind` is the refusal's kind and `why` a fragment of its message, so
    // each case is refused for its own reason and not an earlier one.
    let refused = |host: &mut World,
                   package: &World,
                   center: [f64; 2],
                   radius: f64,
                   kind: &str,
                   why: &str| {
        let digest = host.digest();
        let holdings = host.ledger().holdings().total().to_bits();
        let rows: Vec<Organism> = host.population().iter().collect();
        let error = host
            .graft(package, center, radius, [0, 0])
            .expect_err("refused");
        assert_eq!(error.kind(), kind, "{why}: {error}");
        assert!(error.to_string().contains(why), "{why}: {error}");
        assert_eq!(host.digest(), digest, "the host is unchanged");
        assert_eq!(host.ledger().holdings().total().to_bits(), holdings);
        assert_eq!(host.population().iter().collect::<Vec<_>>(), rows);
    };

    let mut ran = found(&ecology(&[]));
    step(&mut ran);
    refused(
        &mut ran,
        &package,
        [16.0, 16.0],
        6.0,
        "state-conflict",
        "only a founding world",
    );

    let mut halves = found(&ecology(&[
        ("world", "grid_width", "64"),
        ("world", "grid_height", "64"),
    ]));
    refused(
        &mut halves,
        &package,
        [16.0, 16.0],
        6.0,
        "state-conflict",
        "the package's cells are",
    );

    let mut halved = found(&ecology(&[(
        "controller",
        "canonical_weight_dtype",
        "\"f16\"",
    )]));
    refused(
        &mut halved,
        &package,
        [16.0, 16.0],
        6.0,
        "state-conflict",
        "parameter type",
    );

    let mut host = found(&ecology(&[("", "seed", "7")]));
    refused(
        &mut host,
        &source,
        [16.0, 16.0],
        6.0,
        "state-conflict",
        "outside the package's disk",
    );

    // Founders' motion responses lie on the sphere of the configured norm,
    // 1 in the source: a host allowing a hundredth of it founds its own
    // founders and refuses the package's.
    let mut timid = found(&ecology(&[(
        "chemistry",
        "motion_response_norm_limit",
        "0.01",
    )]));
    refused(
        &mut timid,
        &package,
        [16.0, 16.0],
        6.0,
        "numerical-invalid",
        "motion response",
    );

    // A disk 17 cells across on a host 16 cells wide: its row through the
    // centre wraps onto itself.
    let (half, _) = source.cropped([16.5, 16.5], 8.0).expect("a crop");
    let mut narrow = found(&ecology(&[
        ("world", "width", "16.0"),
        ("world", "height", "16.0"),
        ("world", "grid_width", "16"),
        ("world", "grid_height", "16"),
    ]));
    refused(
        &mut narrow,
        &half,
        [16.5, 16.5],
        8.0,
        "state-conflict",
        "land on the host's cell",
    );

    let mut full = found(&ecology(&[("population", "maximum_count", "48")]));
    let crowded = [16.0, 16.0];
    assert!(
        full.measure_region(crowded, 6.0)
            .expect("measures")
            .organisms
            < package.population().len() as u64,
        "more arrive than leave"
    );
    refused(
        &mut full,
        &package,
        crowded,
        6.0,
        "budget-exhausted",
        "live population budget exhausted",
    );
}

fn v2_ecology(tail: &str) -> ValidatedConfig {
    let appendix = PLAN.find("## Appendix A").map_or("", |at| &PLAN[at..]);
    let start = appendix
        .find("```toml\n")
        .map_or(0, |at| at + "```toml\n".len());
    let length = appendix[start..].find("```").unwrap_or(0);
    let mut lines: Vec<String> = appendix[start..start + length]
        .lines()
        .map(str::to_owned)
        .collect();
    for (section, key, value) in [
        ("", "model", "\"field-ecology-v2\""),
        ("world", "width", "32.0"),
        ("world", "height", "32.0"),
        ("world", "grid_width", "32"),
        ("world", "grid_height", "32"),
        ("population", "initial_count", "32"),
        ("population", "maximum_count", "512"),
        ("population", "initial_energy", "3.0"),
        ("sources", "count", "4"),
        ("sources", "power_per_source", "120.0"),
        ("sources", "sigma_world_units", "3.0"),
        ("sources", "path_direction_interval_seconds", "2.0"),
        ("chemistry", "uptake_capacity_per_second", "8.0"),
        ("costs", "basal_energy_per_second", "0.6"),
        (
            "reproduction",
            "minimum_parent_energy_before_attempt",
            "2.2",
        ),
        ("reproduction", "maximum_attempt_rate_per_second", "4.0"),
        ("reproduction", "cooldown_seconds", "0.25"),
    ] {
        let first = if section.is_empty() {
            0
        } else {
            let header = format!("[{section}]");
            lines
                .iter()
                .position(|line| line.trim() == header)
                .expect("a section")
                + 1
        };
        let line = lines[first..]
            .iter()
            .take_while(|line| !line.starts_with('['))
            .position(|line| line.split('=').next().map(str::trim) == Some(key))
            .map(|offset| first + offset)
            .expect("a key");
        lines[line] = format!("{key} = {value}");
    }
    let mut text = lines.join("\n");
    text.push('\n');
    text.push_str(tail);
    ValidatedConfig::from_toml(&text).expect("valid v2 configuration")
}

/// Grafting across mismatched `pcp-polarity` or `cadherin-4d` heritable trait
/// schemas, or across equal-width but semantically distinct controller ABIs
/// (e.g., `emt-gate` `+1 action` vs `wake-offset` neural polarized pump
/// `+1 action`), must fail atomically before mutating the host or producing a
/// world whose checkpoint fails or loses traits on round-trip.
#[test]
fn v2_graft_refuses_polarity_cadherin_and_abi_mismatches_atomically() {
    let contact = r#"
[contact]
diameter = 0.5
stiffness = 0.75
adhesion = 0.35
adhesion_range = 2.0
sweeps = 1

[v2]
profile = "minimal"
"#;
    let base_cfg = v2_ecology(contact);
    let pcp_cfg = v2_ecology(&format!("{contact}\n[v2.polarity]\nenabled = true\n"));
    let cad_cfg = v2_ecology(&format!(
        "{contact}\n[v2.contact.cadherin]\nenabled = true\n"
    ));
    let emt_cfg = v2_ecology(
        r#"
[contact]
diameter = 0.5
stiffness = 0.75
adhesion = 0.35
adhesion_range = 2.0
sweeps = 1

[v2]
profile = "minimal"
enabled_features = ["emt-gate"]
"#,
    );
    let pump_cfg = v2_ecology(&format!(
        "{contact}\n[v2.emission.offset]\nenabled = true\nmode = \"polarized-pump-v1\"\npump_direction_mode = \"neural-output-v1\"\n"
    ));
    // Confirm the ABI collision hazard: both topologies have identical
    // `(input_width, raw_output_width)` = `(104, 37)` yet different `V2Abi`.
    assert_eq!(emt_cfg.v2_abi().input_width, pump_cfg.v2_abi().input_width);
    assert_eq!(
        emt_cfg.v2_abi().raw_output_width,
        pump_cfg.v2_abi().raw_output_width
    );
    assert_ne!(emt_cfg.v2_abi(), pump_cfg.v2_abi());

    let crop_of = |cfg: &ValidatedConfig| {
        let world = world_at(cfg, 4);
        world.cropped([16.0, 16.0], 6.0).expect("crop").0
    };
    let base_pkg = crop_of(&base_cfg);
    let pcp_pkg = crop_of(&pcp_cfg);
    let cad_pkg = crop_of(&cad_cfg);
    let emt_pkg = crop_of(&emt_cfg);

    let assert_refused = |host_cfg: &ValidatedConfig, pkg: &World, why: &str| {
        let mut host = found(host_cfg);
        let before = found(host_cfg);
        let digest = host.digest();
        let holdings = host.ledger().holdings().total().to_bits();
        let rows: Vec<Organism> = host.population().iter().collect();
        let err = host
            .graft(pkg, [16.0, 16.0], 6.0, [0, 0])
            .expect_err("mismatched v2 graft must be refused");
        assert_eq!(err.kind(), "state-conflict", "{why}: {err}");
        assert!(err.to_string().contains(why), "{why}: {err}");
        assert_eq!(host.digest(), digest, "host unchanged on refusal");
        assert_eq!(host.ledger().holdings().total().to_bits(), holdings);
        assert_eq!(host.population().iter().collect::<Vec<_>>(), rows);

        let field = host
            .graft_with_contents(pkg, [16.0, 16.0], 6.0, [0, 0], GraftContents::Field)
            .expect("matching field storage needs no shared genetic ABI");
        assert_eq!(host.population().iter().collect::<Vec<_>>(), rows);
        assert_eq!(host.identities(), before.identities());
        for organism in before.population().iter() {
            assert_eq!(
                host.population().genome(organism.id),
                before.population().genome(organism.id)
            );
        }
        assert_eq!(field.endowment.organisms(), 0.0);
        assert_eq!(field.displaced_organisms, 0);
        assert_eq!(round_trip(&host).digest(), host.digest());
    };

    assert_refused(&pcp_cfg, &base_pkg, "v2 heritable traits");
    assert_refused(&base_cfg, &pcp_pkg, "v2 heritable traits");
    assert_refused(&cad_cfg, &base_pkg, "v2 heritable traits");
    assert_refused(&base_cfg, &cad_pkg, "v2 heritable traits");
    assert_refused(&pump_cfg, &emt_pkg, "controller/field ABI");

    // Matching polarity/cadherin schemas still graft cleanly and round-trip
    // bit-identically through checkpoints.
    for (cfg, pkg) in [(&pcp_cfg, &pcp_pkg), (&cad_cfg, &cad_pkg)] {
        let mut host = found(cfg);
        host.graft(pkg, [16.0, 16.0], 6.0, [0, 0])
            .expect("matching v2 graft succeeds");
        let restored = round_trip(&host);
        assert_eq!(restored.digest(), host.digest());
    }
}
