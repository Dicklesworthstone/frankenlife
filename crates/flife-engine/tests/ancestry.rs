//! FL-021 evidence (plan §14.2's Descendants, §21.2 INV-09): a world that
//! traces its ancestry gives each live organism's snapshot its children and
//! descendants, born and alive, and the ancestors its line passes through;
//! tracing changes nothing a run computes; and the index stays in the room
//! reserved for it, which the world's footprint charges.
//!
//! The oracle is not the index: it keeps every organism the run ever had,
//! from the founding population and each published report (births with
//! their parents, deaths, introductions), never pruning, and works out each
//! live organism's counts and the ancestors on its line by walking whole
//! parent chains. An ancestor is on the line when it lives, or when two or
//! more of its children's lines still have live members.
//!
//! The world is Appendix A at 32 × 32 world units with 48 founders, eight
//! rich sources and cheap upkeep, so it breeds for generations; a removal
//! brush every 100 ticks kills whole neighbourhoods, ending lines, and an
//! introduction adds founders of new lineages.

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::print_stdout,
    reason = "test helpers: a failure in one is a test failure; figures are printed"
)]

use std::collections::BTreeMap;

use flife_core::checkpoint::{ByteReader, CheckpointReader, CheckpointWriter, ChunkFamily};
use flife_core::ids::{Generation, OrganismId};
use flife_core::model::FIELD_ECOLOGY_V1;
use flife_core::{Tick, ValidatedConfig};
use flife_engine::{
    ANCESTRY_PATH, Ancestor, Arrangement, Descendants, Disposition, Followed, Intervention,
    NumericalProfile, ROOM_PER_ORGANISM, Stepped, TickReport, WORLD_CHECKPOINT_CHUNKS, World,
};

const PLAN: &str = include_str!("../../../COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md");

/// The most organisms the test world holds.
const MAXIMUM: usize = 512;

/// Appendix A at 32 × 32 world units with 48 founders, at most
/// [`MAXIMUM`], eight sources and cheap upkeep: it breeds for generations.
fn config() -> ValidatedConfig {
    let appendix = PLAN.find("## Appendix A").map_or("", |at| &PLAN[at..]);
    let start = appendix
        .find("```toml\n")
        .map_or(0, |at| at + "```toml\n".len());
    let length = appendix[start..].find("```").unwrap_or(0);
    let mut lines: Vec<String> = appendix[start..start + length]
        .lines()
        .map(str::to_owned)
        .collect();
    let maximum = MAXIMUM.to_string();
    for (section, key, value) in [
        ("world", "width", "32.0"),
        ("world", "height", "32.0"),
        ("world", "grid_width", "32"),
        ("world", "grid_height", "32"),
        ("population", "initial_count", "48"),
        ("population", "maximum_count", maximum.as_str()),
        ("population", "initial_energy", "3.0"),
        ("sources", "count", "8"),
        ("sources", "power_per_source", "240.0"),
        ("sources", "sigma_world_units", "3.0"),
        ("sources", "path_direction_interval_seconds", "2.0"),
        ("chemistry", "uptake_capacity_per_second", "8.0"),
        ("costs", "basal_energy_per_second", "0.2"),
        (
            "reproduction",
            "minimum_parent_energy_before_attempt",
            "1.6",
        ),
        ("reproduction", "maximum_attempt_rate_per_second", "4.0"),
        ("reproduction", "cooldown_seconds", "0.1"),
        ("controller", "evaluation_interval_ticks", "1"),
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
    let model_line = lines
        .iter()
        .position(|line| line.starts_with("model = "))
        .expect("the model key");
    lines[model_line] = format!("model = \"{FIELD_ECOLOGY_V1}\"");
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

/// The brushes sealed at the boundary of committed tick `tick`: a removal
/// of every organism within five world units of one of four places every
/// 100 ticks, and six founders introduced at tick 150.
fn brushes(tick: u64) -> Vec<Intervention> {
    let mut brushes = Vec::new();
    if tick % 100 == 50 {
        let places = [[8.0, 8.0], [24.0, 8.0], [24.0, 24.0], [8.0, 24.0]];
        brushes.push(Intervention::RemoveOrganisms {
            center: places[(tick / 100 % 4) as usize],
            radius: 5.0,
            disposition: Disposition::Recycle,
        });
    }
    if tick == 150 {
        brushes.push(Intervention::IntroduceOrganisms {
            cell: [15, 17],
            count: 6,
            energy: 2.5,
        });
    }
    brushes
}

fn step(world: &mut World) -> TickReport {
    let brushes = brushes(world.tick().get());
    match world.step_with(&brushes).expect("steps") {
        Stepped::Published(report) => *report,
        Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    }
}

/// One organism the oracle knows.
#[derive(Debug, Clone, Copy)]
struct Known {
    /// Its parent when the oracle knows it: alive at `since` or later.
    parent: Option<OrganismId>,
    generation: Generation,
    birth_tick: Tick,
    /// Born after `since`.
    counted: bool,
    alive: bool,
}

/// Every organism alive at `since` or born or introduced after it.
struct Genealogy {
    since: Tick,
    known: BTreeMap<OrganismId, Known>,
}

impl Genealogy {
    /// From `world`'s live population: each under its parent when that
    /// parent lives too, none counted.
    fn begin(world: &World) -> Self {
        let population = world.population();
        let known = population
            .iter()
            .map(|organism| {
                (
                    organism.id,
                    Known {
                        parent: organism
                            .parent
                            .filter(|&parent| population.contains(parent)),
                        generation: organism.generation,
                        birth_tick: organism.birth_tick,
                        counted: false,
                        alive: true,
                    },
                )
            })
            .collect();
        Self {
            since: world.tick(),
            known,
        }
    }

    /// Fold a published report, checking each newcomer's row in `world`,
    /// which published it.
    fn fold(&mut self, report: &TickReport, world: &World) {
        for birth in &report.births {
            let parent = self.known[&birth.parent];
            assert!(parent.alive, "{} bore a child dead", birth.parent);
            let row = world.population().get(birth.child).expect("a live child");
            assert_eq!(row.parent, Some(birth.parent));
            assert_eq!(
                row.generation,
                parent.generation.child().expect("a generation")
            );
            assert_eq!(row.birth_tick, report.tick);
            self.known.insert(
                birth.child,
                Known {
                    parent: Some(birth.parent),
                    generation: row.generation,
                    birth_tick: row.birth_tick,
                    counted: true,
                    alive: true,
                },
            );
        }
        for death in &report.deaths {
            self.known
                .get_mut(&death.id)
                .expect("a known organism")
                .alive = false;
        }
        for introduction in &report.introductions {
            let row = world
                .population()
                .get(introduction.organism)
                .expect("a live introduction");
            assert_eq!(row.parent, None);
            self.known.insert(
                introduction.organism,
                Known {
                    parent: None,
                    generation: row.generation,
                    birth_tick: row.birth_tick,
                    counted: true,
                    alive: true,
                },
            );
        }
    }

    /// Whether `organism` descends from `ancestor` along known parents.
    fn descends(&self, mut organism: OrganismId, ancestor: OrganismId) -> bool {
        while let Some(parent) = self.known[&organism].parent {
            if parent == ancestor {
                return true;
            }
            organism = parent;
        }
        false
    }

    /// The heir of `organism`: its descendant alive now, fewest generations
    /// below it and then the eldest.
    fn heir(&self, organism: OrganismId) -> Option<OrganismId> {
        self.known
            .iter()
            .filter(|&(&id, known)| known.alive && self.descends(id, organism))
            .min_by_key(|&(&id, known)| (known.generation, id))
            .map(|(&id, _)| id)
    }

    /// What a snapshot must say of every live organism.
    fn expected(&self) -> BTreeMap<OrganismId, Descendants> {
        let mut children: BTreeMap<OrganismId, Vec<OrganismId>> = BTreeMap::new();
        for (&id, known) in &self.known {
            if let Some(parent) = known.parent {
                children.entry(parent).or_default().push(id);
            }
        }
        // (born below, living below, lines with live members); a child's
        // identity is above its parent's, so descending order sees children
        // first.
        let mut below: BTreeMap<OrganismId, (u64, u64, u32)> = BTreeMap::new();
        for &id in self.known.keys().rev() {
            let (mut born, mut living, mut lines) = (0, 0, 0);
            for child in children.get(&id).into_iter().flatten() {
                let known = &self.known[child];
                let (child_born, child_living, child_lines) = below[child];
                born += child_born + u64::from(known.counted);
                living += child_living + u64::from(known.alive);
                if known.alive || child_lines > 0 {
                    lines += 1;
                }
            }
            below.insert(id, (born, living, lines));
        }
        let mut expected = BTreeMap::new();
        for (&organism, known) in &self.known {
            if !known.alive {
                continue;
            }
            let mine = children.get(&organism).map_or(&[][..], Vec::as_slice);
            let mut path = Vec::new();
            let mut parent = known.parent;
            while let Some(id) = parent {
                let ancestor = &self.known[&id];
                let (born, living, lines) = below[&id];
                if ancestor.alive || lines >= 2 {
                    path.push(Ancestor {
                        organism: id,
                        generation: ancestor.generation,
                        birth_tick: ancestor.birth_tick,
                        alive: ancestor.alive,
                        born,
                        living,
                    });
                }
                parent = ancestor.parent;
            }
            let beyond = path.len().saturating_sub(ANCESTRY_PATH) as u64;
            path.truncate(ANCESTRY_PATH);
            let (born, living, _) = below[&organism];
            let count = |keep: fn(&Known) -> bool| {
                mine.iter().filter(|child| keep(&self.known[child])).count() as u64
            };
            expected.insert(
                organism,
                Descendants {
                    since: self.since,
                    children_born: count(|known| known.counted),
                    children_living: count(|known| known.alive),
                    born,
                    living,
                    path,
                    beyond,
                },
            );
        }
        expected
    }
}

/// What the checks saw.
#[derive(Debug, Default)]
struct Seen {
    checks: usize,
    organisms: usize,
    most_living: u64,
    longest_path: usize,
    dead_ancestors: usize,
    births: usize,
    deaths: usize,
}

/// Step `world` to committed tick `until`, folding each report into
/// `genealogy`, and every 25 ticks check every live organism's snapshot
/// against it.
fn run(world: &mut World, genealogy: &mut Genealogy, until: u64, seen: &mut Seen) {
    while world.tick().get() < until {
        let report = step(world);
        seen.births += report.births.len();
        seen.deaths += report.deaths.len();
        genealogy.fold(&report, world);
        if !world.tick().get().is_multiple_of(25) {
            continue;
        }
        let expected = genealogy.expected();
        assert_eq!(expected.len(), world.population().len());
        for (&id, expected) in &expected {
            let snapshot = world
                .organism_snapshot(id)
                .expect("inspects")
                .expect("a live organism");
            let descendants = snapshot.descendants.expect("the world traces its ancestry");
            assert_eq!(&descendants, expected, "tick {}: {id}", world.tick().get());
            seen.organisms += 1;
            seen.most_living = seen.most_living.max(descendants.living);
            seen.longest_path = seen.longest_path.max(descendants.path.len());
            seen.dead_ancestors += descendants
                .path
                .iter()
                .filter(|ancestor| !ancestor.alive)
                .count();
        }
        seen.checks += 1;
    }
}

/// A world traced from its founding: every live organism's snapshot, every
/// 25 ticks for 1,200, says what the whole genealogy says. Each birth's
/// child is its parent's next generation, born at the report's tick.
#[test]
fn a_snapshot_says_what_the_whole_genealogy_says() {
    let config = config();
    let mut world = found(&config);
    world.trace_ancestry().expect("traces");
    let mut genealogy = Genealogy::begin(&world);
    assert_eq!(genealogy.since, Tick::ZERO);
    let mut seen = Seen::default();
    run(&mut world, &mut genealogy, 1_200, &mut seen);
    println!("{seen:?}");
    // What the run exercised: births and deaths, a lineage with many live
    // descendants, a long line, and lines meeting at dead ancestors.
    assert_eq!(seen.checks, 48);
    assert!(seen.births > 200 && seen.deaths > 50, "{seen:?}");
    assert!(seen.most_living >= 20, "{seen:?}");
    assert!(seen.longest_path >= 4, "{seen:?}");
    assert!(seen.dead_ancestors > 0, "{seen:?}");
}

/// A world traced from the first tick past 300 at which some live
/// organism's parent has died starts from its live population: births
/// count from then, and that organism starts a line of its own. Before
/// tracing, a snapshot carries no descendants.
#[test]
fn a_world_traced_later_starts_from_its_live_population() {
    let config = config();
    let mut world = found(&config);
    let orphaned = |world: &World| {
        world.population().iter().any(|organism| {
            organism
                .parent
                .is_some_and(|parent| !world.population().contains(parent))
        })
    };
    while world.tick().get() < 300 || !orphaned(&world) {
        assert!(
            world.tick().get() < 1_200,
            "no live organism outlived its parent"
        );
        step(&mut world);
    }
    let since = world.tick();
    let id = world.population().ids().next().expect("an organism");
    let untraced = world
        .organism_snapshot(id)
        .expect("inspects")
        .expect("live");
    assert_eq!(untraced.descendants, None);
    assert_eq!(world.ancestry_held(), None);
    world.trace_ancestry().expect("traces");
    let mut genealogy = Genealogy::begin(&world);
    assert_eq!(genealogy.since, since);
    let mut seen = Seen::default();
    let until = since.get() + 500;
    run(&mut world, &mut genealogy, until, &mut seen);
    println!("traced from {since:?}: {seen:?}");
    assert_eq!(seen.checks as u64, until / 25 - since.get() / 25);
    assert!(seen.longest_path >= 2, "{seen:?}");
    // Tracing again keeps what the index has.
    world.trace_ancestry().expect("traces");
    assert_eq!(world.ancestry_held().expect("traced").since, since);
}

/// Tracing changes nothing a run computes: a traced world and a plain one
/// publish the same reports and digests, tick for tick. The index stays in
/// the room reserved for it, [`ROOM_PER_ORGANISM`] entries an organism the
/// population can hold, which the footprint's state and the memory
/// admission charge; it never holds more than twice the live population
/// less one, and its dead are fewer than its live.
#[test]
fn tracing_changes_nothing_and_stays_in_its_room() {
    let config = config();
    let mut plain = found(&config);
    let mut traced = found(&config);
    traced.trace_ancestry().expect("traces");
    let held = traced.ancestry_held().expect("traced");
    assert_eq!(held.room, MAXIMUM * ROOM_PER_ORGANISM);
    assert_eq!(held.members, 48);
    assert_eq!(
        traced.footprint().state,
        plain.footprint().state + held.bytes
    );
    let plain_admission = plain.admit_memory(false, 0, 0).expect("admits");
    let traced_admission = traced.admit_memory(false, 0, 0).expect("admits");
    assert_eq!(traced_admission.state, plain_admission.state + held.bytes);
    let bytes = held.bytes;
    let mut most = 0;
    while plain.tick().get() < 1_200 {
        let expected = step(&mut plain);
        let report = step(&mut traced);
        assert_eq!(report, expected, "tick {}", report.tick.get());
        assert_eq!(
            traced.digest(),
            plain.digest(),
            "tick {}",
            report.tick.get()
        );
        let held = traced.ancestry_held().expect("traced");
        let live = traced.population().len();
        assert_eq!(held.members - held.dead, live);
        assert!(held.members < 2 * live.max(1), "{held:?} for {live}");
        assert!(held.entries <= held.room);
        assert_eq!(held.room, MAXIMUM * ROOM_PER_ORGANISM);
        assert_eq!(held.bytes, bytes);
        most = most.max(held.dead);
    }
    println!("most dead ancestors held: {most}");
    assert!(most > 0);
}

/// Plan §2.2, "Follow descendants of a selected organism": a followed line
/// passes, in the tick its organism dies, to the heir the whole genealogy
/// names (its descendant alive once that tick is published, fewest
/// generations below and then the eldest), or ends with none alive. A new
/// line is followed whenever one ends, from the live organism a first run
/// saw die soonest among those with a live descendant (or any, with none).
/// A world that does not trace its ancestry follows nothing. Following
/// changes nothing a run computes: the followed world publishes a plain
/// world's reports and digests, tick for tick.
#[test]
fn a_followed_line_passes_to_the_heir_the_genealogy_names() {
    const UNTIL: u64 = 1_200;
    let config = config();
    let mut foresight = found(&config);
    let mut dies = BTreeMap::new();
    while foresight.tick().get() < UNTIL {
        let report = step(&mut foresight);
        for death in &report.deaths {
            dies.insert(death.id, report.tick);
        }
    }
    let mut plain = found(&config);
    let first = plain.population().ids().next().expect("an organism");
    assert!(plain.follow(Some(first)).is_err());
    assert_eq!(plain.follow(None).expect("follows none"), None);
    assert_eq!(plain.followed(), None);
    let mut world = found(&config);
    world.trace_ancestry().expect("traces");
    let mut genealogy = Genealogy::begin(&world);
    let (mut lines, mut handoffs, mut ended, mut deeper) = (0, 0, 0, 0);
    while world.tick().get() < UNTIL {
        if world.followed().is_none_or(|line| !line.alive) {
            let soonest = |with_descendant: bool| {
                world
                    .population()
                    .ids()
                    .filter_map(|id| dies.get(&id).map(|&tick| (tick, id)))
                    .filter(|&(_, id)| {
                        !with_descendant
                            || genealogy
                                .known
                                .iter()
                                .any(|(&other, known)| known.alive && genealogy.descends(other, id))
                    })
                    .min()
                    .map(|(_, id)| id)
            };
            let Some(pick) = soonest(true).or_else(|| soonest(false)) else {
                break;
            };
            let line = world.follow(Some(pick)).expect("follows");
            assert_eq!(
                line,
                Some(Followed {
                    origin: pick,
                    organism: pick,
                    since: world.tick(),
                    handoffs: 0,
                    alive: true,
                })
            );
            assert_eq!(world.followed(), line);
            lines += 1;
        }
        let before = world.followed().expect("a line");
        let expected = step(&mut plain);
        let report = step(&mut world);
        let tick = report.tick;
        assert_eq!(report, expected, "tick {}", tick.get());
        assert_eq!(world.digest(), plain.digest(), "tick {}", tick.get());
        genealogy.fold(&report, &world);
        let line = world.followed().expect("a line");
        if !report
            .deaths
            .iter()
            .any(|death| death.id == before.organism)
        {
            assert_eq!(line, before, "tick {}", tick.get());
            continue;
        }
        match genealogy.heir(before.organism) {
            Some(heir) => {
                assert_eq!(
                    line,
                    Followed {
                        organism: heir,
                        since: tick,
                        handoffs: before.handoffs + 1,
                        ..before
                    },
                    "tick {}",
                    tick.get()
                );
                assert!(world.population().contains(heir));
                let dead = genealogy.known[&before.organism].generation;
                if genealogy.known[&heir].generation > dead.child().expect("a generation") {
                    deeper += 1;
                }
                handoffs += 1;
            }
            None => {
                assert_eq!(
                    line,
                    Followed {
                        alive: false,
                        ..before
                    },
                    "tick {}",
                    tick.get()
                );
                ended += 1;
            }
        }
    }
    println!("lines {lines}, handoffs {handoffs}, ended {ended}, deeper {deeper}");
    // What the run exercised: lines passed on and lines ended. (The
    // index's unit tests pass lines past dead children thousands of times
    // against the same rule; this world, 97 deaths in 1,200 ticks, rarely
    // does.)
    assert!(handoffs >= 3, "handoffs {handoffs}");
    assert!(ended >= 1, "ended {ended}");
}

/// A checkpoint made through the same writer used by sessions.
fn checkpoint(world: &World) -> Vec<u8> {
    let mut writer = CheckpointWriter::new(FIELD_ECOLOGY_V1);
    world.write_checkpoint(&mut writer).expect("checkpoints");
    writer.finish().expect("seals")
}

fn restored(bytes: &[u8]) -> World {
    let reader = CheckpointReader::parse(bytes, &WORLD_CHECKPOINT_CHUNKS).expect("parses");
    World::read_checkpoint(&reader, NumericalProfile::reference_f32().expect("profile"))
        .expect("restores")
}

fn assert_genealogy(world: &World, genealogy: &Genealogy) {
    let expected = genealogy.expected();
    assert_eq!(expected.len(), world.population().len());
    for (&id, descendants) in &expected {
        assert_eq!(
            world.descendants(id).as_ref(),
            Some(descendants),
            "tick {}: {id}",
            world.tick().get()
        );
    }
}

/// Repeated resumes, including a retained dead ancestor and compacted
/// tombstones, retain the complete-history oracle's answers. Subsequent
/// reports, digests and canonical checkpoints match an uninterrupted run.
#[test]
fn checkpoints_preserve_genealogy_and_continuation() {
    let config = config();
    let mut uninterrupted = found(&config);
    uninterrupted.trace_ancestry().expect("traces");
    let mut genealogy = Genealogy::begin(&uninterrupted);
    let mut resumed = restored(&checkpoint(&uninterrupted));
    let mut saved_dead_ancestor = false;
    let mut compacted = false;
    while uninterrupted.tick().get() < 1_200 {
        let report = step(&mut uninterrupted);
        assert_eq!(step(&mut resumed), report);
        assert_eq!(resumed.digest(), uninterrupted.digest());
        genealogy.fold(&report, &uninterrupted);
        let held = uninterrupted.ancestry_held().expect("traced");
        if report.tick.get().is_multiple_of(125) || (!saved_dead_ancestor && held.dead > 0) {
            assert_genealogy(&uninterrupted, &genealogy);
            assert_genealogy(&resumed, &genealogy);
            let bytes = checkpoint(&uninterrupted);
            assert_eq!(checkpoint(&resumed), bytes);
            resumed = restored(&bytes);
            assert_eq!(checkpoint(&resumed), bytes);
            assert_eq!(resumed.restored_bytes(), bytes.len() as u64);
            let after = resumed.ancestry_held().expect("restored ancestry");
            assert_eq!(after.since, held.since);
            assert_eq!(after.members, held.members);
            assert_eq!(after.dead, held.dead);
            assert_eq!(after.room, held.room);
            assert_eq!(after.bytes, held.bytes);
            assert_eq!(after.entries, after.members);
            compacted |= held.entries > after.entries;
            saved_dead_ancestor |= held.dead > 0;
            assert_genealogy(&resumed, &genealogy);
        }
    }
    assert!(
        saved_dead_ancestor,
        "checkpointed a dead branching ancestor"
    );
    assert!(compacted, "checkpointed an index with discarded tombstones");
    assert_genealogy(&resumed, &genealogy);
}

/// Begin observing at the very tick a child is born while its parent
/// lives: the existing live relation counts, but that birth predates the
/// observation boundary. Resume must keep that boundary and its zeros.
#[test]
fn late_trace_checkpoint_preserves_its_observation_boundary() {
    let config = config();
    let mut world = found(&config);
    let parent = loop {
        assert!(world.tick().get() < 1_200, "a living parent bears a child");
        let report = step(&mut world);
        if let Some(parent) = report.births.iter().find_map(|birth| {
            (world.population().contains(birth.parent) && world.population().contains(birth.child))
                .then_some(birth.parent)
        }) {
            break parent;
        }
    };
    let since = world.tick();
    world.trace_ancestry().expect("traces");
    let mut genealogy = Genealogy::begin(&world);
    let counts = world.descendants(parent).expect("living parent");
    assert!(counts.children_living > 0);
    assert_eq!(counts.children_born, 0);
    assert_eq!(counts.born, 0);
    let bytes = checkpoint(&world);
    // Selection belongs to the view; the persisted index does not hold it.
    world.follow(Some(parent)).expect("follows");
    assert_eq!(checkpoint(&world), bytes);
    let mut resumed = restored(&bytes);
    assert_eq!(resumed.followed(), None);
    resumed.trace_ancestry().expect("idempotent trace");
    assert_eq!(resumed.ancestry_held().expect("traced").since, since);
    assert_genealogy(&resumed, &genealogy);
    while world.tick().get() < since.get() + 200 {
        let report = step(&mut world);
        assert_eq!(step(&mut resumed), report);
        assert_eq!(resumed.digest(), world.digest());
        genealogy.fold(&report, &world);
    }
    assert_genealogy(&resumed, &genealogy);
    assert_eq!(checkpoint(&resumed), checkpoint(&world));
}

/// An empty retained graph still remembers tracing and the last identity
/// it saw. A resumed extinction can accept fresh founders and keep counting.
#[test]
fn extinct_trace_checkpoint_preserves_identity_watermark() {
    let config = config();
    let mut world = found(&config);
    world.trace_ancestry().expect("traces");
    let newest = world.population().ids().last().expect("founders");
    // Each 16 × 16 quadrant lies within 8√2 world units of its centre.
    let removals = [[8.0, 8.0], [8.0, 24.0], [24.0, 8.0], [24.0, 24.0]].map(|center| {
        Intervention::RemoveOrganisms {
            center,
            radius: 12.0,
            disposition: Disposition::Recycle,
        }
    });
    match world.step_with(&removals).expect("removes every founder") {
        Stepped::Published(report) => assert!(report.births.is_empty()),
        Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    }
    assert_eq!(world.population().len(), 0);
    let bytes = checkpoint(&world);
    let reader = CheckpointReader::parse(&bytes, &WORLD_CHECKPOINT_CHUNKS).expect("parses");
    let chunk = reader.chunk(ChunkFamily::Ancestry).expect("ancestry");
    assert_eq!(chunk.items, 0);
    let mut input = ByteReader::new(chunk.bytes, "ancestry test");
    assert_eq!(input.u64().expect("since"), 0);
    assert_eq!(input.option_u64().expect("newest"), Some(newest.get()));
    assert_eq!(input.u64().expect("members"), 0);
    input.finish().expect("no records");
    let mut resumed = restored(&bytes);
    assert_eq!(resumed.ancestry_held().expect("traced").members, 0);
    assert_eq!(checkpoint(&resumed), bytes);
    let introduction = [Intervention::IntroduceOrganisms {
        cell: [1, 1],
        count: 2,
        energy: 2.5,
    }];
    let report = match world.step_with(&introduction).expect("introduces") {
        Stepped::Published(report) => *report,
        Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    };
    match resumed
        .step_with(&introduction)
        .expect("introduces after resume")
    {
        Stepped::Published(after) => assert_eq!(*after, report),
        Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    }
    assert_eq!(report.introductions.len(), 2);
    for introduction in &report.introductions {
        assert!(introduction.organism > newest);
        let counts = resumed.descendants(introduction.organism).expect("traced");
        assert_eq!(counts.since, Tick::ZERO);
        assert_eq!(counts.born, 0);
        assert_eq!(counts.living, 0);
    }
    assert_eq!(resumed.digest(), world.digest());
    assert_eq!(checkpoint(&resumed), checkpoint(&world));
}

/// Replace just the ancestry payload, rehashing and sealing the container,
/// so a refusal below tests semantic decoding rather than a stale checksum.
fn replaced_ancestry(bytes: &[u8], version: u16, items: u64, payload: &[u8]) -> Vec<u8> {
    let reader = CheckpointReader::parse(bytes, &WORLD_CHECKPOINT_CHUNKS).expect("parses");
    let mut writer = CheckpointWriter::new(FIELD_ECOLOGY_V1);
    for family in reader.families() {
        let chunk = reader.chunk(family).expect("chunk");
        let (version, items, bytes) = if family == ChunkFamily::Ancestry {
            (version, items, payload)
        } else {
            (chunk.version, chunk.items, chunk.bytes)
        };
        writer
            .chunk(family, version, items, bytes.to_vec(), &[])
            .expect("writes");
    }
    writer.finish().expect("seals")
}

/// An untraced checkpoint keeps exactly the original required families
/// and scientific bytes. A traced checkpoint is refused on malformed
/// metadata, bounds, identities, live rows or historical totals.
#[test]
fn ancestry_chunk_is_optional_and_rejects_malformed_history() {
    let config = config();
    let mut world = found(&config);
    let plain = checkpoint(&world);
    let plain_reader = CheckpointReader::parse(&plain, &WORLD_CHECKPOINT_CHUNKS).expect("parses");
    assert_eq!(
        plain_reader.families().collect::<Vec<_>>(),
        WORLD_CHECKPOINT_CHUNKS.to_vec()
    );
    let untraced = restored(&plain);
    assert_eq!(untraced.ancestry_held(), None);
    assert_eq!(checkpoint(&untraced), plain);
    let before = world.digest();
    world.trace_ancestry().expect("traces");
    let bytes = checkpoint(&world);
    let reader = CheckpointReader::parse(&bytes, &WORLD_CHECKPOINT_CHUNKS).expect("parses");
    for family in WORLD_CHECKPOINT_CHUNKS {
        assert_eq!(
            reader.chunk(family).expect("scientific chunk"),
            plain_reader.chunk(family).expect("original chunk")
        );
    }
    assert_eq!(world.digest(), before);
    let resumed = restored(&bytes);
    let held = resumed.ancestry_held().expect("traced");
    assert_eq!(resumed.restored_bytes(), bytes.len() as u64);
    assert_eq!(
        resumed.footprint().state,
        untraced.footprint().state + held.bytes
    );

    let chunk = reader.chunk(ChunkFamily::Ancestry).expect("ancestry");
    assert_eq!(chunk.version, 1);
    // v1 header: since, optional newest, count. Founders have neither
    // parent nor link, so each record occupies exactly 39 bytes.
    assert_eq!(chunk.bytes.len(), 25 + 39 * 48);
    let refuse = |name: &str, version: u16, items: u64, payload: &[u8]| {
        let damaged = replaced_ancestry(&bytes, version, items, payload);
        let reader =
            CheckpointReader::parse(&damaged, &WORLD_CHECKPOINT_CHUNKS).expect("valid container");
        assert!(
            World::read_checkpoint(&reader, NumericalProfile::reference_f32().expect("profile"))
                .is_err(),
            "accepted {name}"
        );
    };
    refuse("unknown version", 2, chunk.items, chunk.bytes);
    refuse("wrong manifest count", 1, chunk.items - 1, chunk.bytes);
    refuse(
        "truncated record",
        1,
        chunk.items,
        &chunk.bytes[..chunk.bytes.len() - 1],
    );
    let mut trailing = chunk.bytes.to_vec();
    trailing.push(0);
    refuse("trailing byte", 1, chunk.items, &trailing);
    let first_id = world.population().ids().next().expect("founder").get();
    for (name, offset, replacement) in [
        ("future observation boundary", 0, 1_u64),
        ("unissued identity watermark", 9, u64::MAX),
        ("unbounded member count", 17, u64::MAX),
        ("duplicate identity", 64, first_id),
        ("future birth", 39, 1),
        ("births before observation starts", 56, 1),
        ("children exceed descendants", 48, 1),
    ] {
        let mut payload = chunk.bytes.to_vec();
        payload[offset..offset + 8].copy_from_slice(&replacement.to_le_bytes());
        refuse(name, 1, chunk.items, &payload);
    }
    for (name, offset, value) in [
        ("invalid optional identity", 8, 2),
        ("dead live row", 47, 0),
        ("invalid standing", 47, 2),
        ("founder generation mismatch", 35, 1),
    ] {
        let mut payload = chunk.bytes.to_vec();
        payload[offset] = value;
        refuse(name, 1, chunk.items, &payload);
    }
    let mut omitted = chunk.bytes[..chunk.bytes.len() - 39].to_vec();
    omitted[17..25].copy_from_slice(&(chunk.items - 1).to_le_bytes());
    refuse("omitted live organism", 1, chunk.items - 1, &omitted);
}
