//! FL-039 evidence in the store (plan §14.4, §16.6, §16.7, Appendix B.1):
//! a checkpoint published from a donor store links the donor's verified
//! chunk files instead of writing them, writes any it cannot share, leaves
//! nothing behind when cancelled, and survives the donor's retention; a
//! streamed one (FL-043) links them in place of the pages it wrote, with
//! the same refusals and cancellations; and a branch's catalog records its
//! lineage and origin and starts its journal with exactly the history it
//! inherited.

#![cfg(unix)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers: a failure in one is a test failure"
)]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use flife_core::checkpoint::CheckpointManifest;
use flife_core::ids::{CommandId, ResourceEpoch, SessionId};
use flife_core::{CoreError, Sha256Digest, Tick, ValidatedConfig};
use flife_engine::{Arrangement, Intervention, NumericalProfile, Stepped, World};
use flife_runtime::{
    Accepted, CancelReason, Command, CommandBook, Durability as CommandDurability, Fork, Journal,
    JournalContents, JournalRecord, Outcome, Target, Watermarks, checkpoint, checkpoint_into,
    restore,
};
use flife_store::{
    BranchOrigin, ChunkStore, CommandJournal, Durability, Flow, IndexedCheckpoint, Step,
};

const PLAN: &str = include_str!("../../../COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md");
const PARENT: SessionId = SessionId::new(7);
const BRANCH: SessionId = SessionId::new(8);
const BOTH: [Durability; 2] = [Durability::ProcessCrash, Durability::PowerLoss];

/// FL-013's small ecology from Appendix A.
fn ecology() -> ValidatedConfig {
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
        ("world", "width", "32.0"),
        ("world", "height", "32.0"),
        ("world", "grid_width", "32"),
        ("world", "grid_height", "32"),
        ("population", "initial_count", "48"),
        ("population", "maximum_count", "1024"),
        ("population", "initial_energy", "3.0"),
        ("sources", "count", "4"),
        ("execution", "command_durability", "\"volatile-in-memory\""),
    ] {
        let header = format!("[{section}]");
        let first = lines
            .iter()
            .position(|line| line.trim() == header)
            .expect("a section");
        let line = lines[first + 1..]
            .iter()
            .take_while(|line| !line.starts_with('['))
            .position(|line| line.split('=').next().map(str::trim) == Some(key))
            .map(|offset| first + 1 + offset)
            .expect("a key");
        lines[line] = format!("{key} = {value}");
    }
    ValidatedConfig::from_toml(&lines.join("\n")).expect("a valid configuration")
}

fn profile() -> NumericalProfile {
    NumericalProfile::reference_f32().expect("profile")
}

/// Checkpoints of the ecology's world after each of `ticks`, with each
/// world's tick and digest.
fn checkpoints(ticks: &[u64]) -> Vec<(Vec<u8>, (u64, Sha256Digest))> {
    let config = ecology();
    let book = CommandBook::new(PARENT, config.config_hash(), 16);
    let mut world =
        World::found(&config, Arrangement::FreeList, profile()).expect("the world founds");
    let mut out = Vec::new();
    for &tick in ticks {
        while world.tick().get() < tick {
            match world.step_with(&[]).expect("the tick advances") {
                Stepped::Published(_) => {}
                Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
            }
        }
        out.push((
            checkpoint(&world, &book).expect("checkpoints"),
            (world.tick().get(), world.digest()),
        ));
    }
    out
}

fn fresh(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("flife-store-branch")
        .join(name);
    if path.exists() {
        fs::remove_dir_all(&path).expect("clears the last run's directory");
    }
    fs::create_dir_all(path.parent().expect("a parent")).expect("creates the parent");
    path
}

/// A catalog path in a directory of its own, with nothing left from an
/// earlier run (its write-ahead log included).
fn catalog(name: &str) -> PathBuf {
    let directory = fresh(name);
    fs::create_dir_all(&directory).expect("creates");
    directory.join("catalog.db")
}

/// What a store's checkpoint `sequence` restores to.
fn restored(store: &ChunkStore, sequence: u64) -> Result<(u64, Sha256Digest), CoreError> {
    let bytes = store.load(sequence)?;
    restore(&bytes, profile())
        .map(|restored| (restored.world.tick().get(), restored.world.digest()))
}

/// The chunk files a store holds: digest to (device, inode).
fn files(root: &Path) -> BTreeMap<String, (u64, u64)> {
    let mut files = BTreeMap::new();
    for shard in fs::read_dir(root.join("chunks")).expect("chunks") {
        for chunk in fs::read_dir(shard.expect("a shard").path()).expect("a shard") {
            let chunk = chunk.expect("a chunk");
            let metadata = chunk.metadata().expect("inspects");
            files.insert(
                chunk.file_name().to_string_lossy().into_owned(),
                (metadata.dev(), metadata.ino()),
            );
        }
    }
    files
}

fn digests(checkpoint: &[u8]) -> Vec<Sha256Digest> {
    CheckpointManifest::parse(checkpoint)
        .expect("parses")
        .entries()
        .iter()
        .map(|entry| entry.digest)
        .collect()
}

#[test]
fn a_donors_verified_chunks_are_linked_not_written() {
    let [(a, a_world), (b, b_world), (c, c_world)] =
        <[_; 3]>::try_from(checkpoints(&[8, 16, 24])).unwrap_or_else(|_| panic!("three"));
    for durability in BOTH {
        let (donor_root, root) = (
            fresh(&format!("donor-{}", durability.name())),
            fresh(&format!("recipient-{}", durability.name())),
        );
        let mut donor = ChunkStore::open(&donor_root, durability).expect("opens");
        for bytes in [&a, &b, &c] {
            donor.publish(bytes).expect("publishes");
        }
        let mut store = ChunkStore::open(&root, durability).expect("opens");

        // Every chunk of `a` is the donor's file under the same name.
        let first = store.publish_sharing(&a, &donor).expect("publishes");
        let count = digests(&a).len();
        assert_eq!(
            (first.written, first.linked, first.shared, first.repaired),
            (count, count, 0, 0)
        );
        assert_eq!(first.bytes_written, 0, "no chunk bytes written");
        let (theirs, ours) = (files(&donor_root), files(&root));
        for digest in digests(&a) {
            assert_eq!(ours[&digest.to_hex()], theirs[&digest.to_hex()], "{digest}");
        }
        assert_eq!(restored(&store, 1).expect("restores"), a_world);

        // `b`: chunks already held are shared, the rest linked; none written.
        let mut steps = Vec::new();
        let second = store
            .publish_sharing_observed(&b, &donor, &mut |step| {
                steps.push(step);
                Flow::Continue
            })
            .expect("publishes");
        assert_eq!(second.written, second.linked);
        assert!(second.linked > 0 && second.shared > 0, "{second:?}");
        assert!(
            steps
                .iter()
                .any(|step| matches!(step, Step::ChunkLinked { .. }))
        );
        assert!(
            !steps
                .iter()
                .any(|step| matches!(step, Step::ChunkWritten { .. }))
        );
        assert_eq!(
            steps
                .iter()
                .filter(|step| matches!(step, Step::ChunkFlushed { .. }))
                .count(),
            if durability == Durability::PowerLoss {
                second.linked
            } else {
                0
            },
            "a linked chunk is flushed as a written one is"
        );
        assert_eq!(restored(&store, 2).expect("restores"), b_world);

        // A chunk the donor holds damaged is written, never linked: the
        // damage stays the donor's.
        let damaged = digests(&c)
            .into_iter()
            .find(|digest| !files(&root).contains_key(&digest.to_hex()))
            .expect("a chunk only c has");
        let path = donor.chunk_path(&damaged);
        let mut bytes = fs::read(&path).expect("reads");
        bytes[0] ^= 1;
        fs::write(&path, bytes).expect("damages the donor's chunk");
        let third = store.publish_sharing(&c, &donor).expect("publishes");
        assert_eq!(third.written, third.linked + 1);
        assert!(third.bytes_written > 0);
        assert_ne!(
            files(&root)[&damaged.to_hex()],
            files(&donor_root)[&damaged.to_hex()],
            "its own file"
        );
        assert_eq!(restored(&store, 3).expect("restores"), c_world);
        assert!(restored(&donor, 3).is_err(), "the donor's copy is damaged");

        // The donor's retention removes its names, not the recipient's (the
        // donor's damaged 3 does not count, so it keeps 2 and drops 1).
        let retention = donor.retain(1, |_, _| Ok(())).expect("retains");
        assert_eq!(retention.removed, [1]);
        assert!(retention.chunks_removed > 0);
        assert!(restored(&donor, 1).is_err(), "gone from the donor");
        assert_eq!(restored(&store, 1).expect("still whole"), a_world);
        assert_eq!(restored(&store, 2).expect("still whole"), b_world);
    }
}

/// Stream the world and book `checkpoint` holds into `store`, sharing
/// `donor`'s chunks, reporting each step to `observe`; the stream's commit.
fn stream_sharing(
    store: &mut ChunkStore,
    donor: &ChunkStore,
    checkpoint: &[u8],
    observe: flife_store::Observer,
) -> Result<flife_store::Publication, CoreError> {
    let restored = restore(checkpoint, profile()).expect("restores");
    let mut stream = store
        .stream_sharing_observed(donor, observe)
        .expect("opens a stream");
    let sealed = checkpoint_into(&restored.world, &restored.book, &mut stream)?;
    store.commit(stream, &sealed)
}

/// A streamed checkpoint (a branch's founding one, FL-043) shares a donor's
/// verified chunks as a whole one does: each chunk the donor holds intact
/// is the donor's file once the stream ends, counted linked and not
/// written, and the checkpoint is the whole one byte for byte. A chunk the
/// donor holds damaged is kept as written. No temporary file is left.
#[test]
fn a_streamed_checkpoint_links_a_donors_verified_chunks() {
    let [(a, a_world), (b, b_world), (c, c_world)] =
        <[_; 3]>::try_from(checkpoints(&[8, 16, 24])).unwrap_or_else(|_| panic!("three"));
    for durability in BOTH {
        let (donor_root, root) = (
            fresh(&format!("stream-donor-{}", durability.name())),
            fresh(&format!("stream-recipient-{}", durability.name())),
        );
        let mut donor = ChunkStore::open(&donor_root, durability).expect("opens");
        for bytes in [&a, &b, &c] {
            donor.publish(bytes).expect("publishes");
        }
        let mut store = ChunkStore::open(&root, durability).expect("opens");
        let steps = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        // What `tmp/` holds as each chunk is stored: one chunk is open at a
        // time, so nothing of it may be left there, neither the pages
        // written nor the link.
        let leftovers = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let observer = |steps: &std::sync::Arc<std::sync::Mutex<Vec<Step>>>| {
            let steps = std::sync::Arc::clone(steps);
            let leftovers = std::sync::Arc::clone(&leftovers);
            let tmp = root.join("tmp");
            Box::new(move |step| {
                if matches!(step, Step::ChunkStored { .. }) {
                    leftovers
                        .lock()
                        .expect("unpoisoned")
                        .push(fs::read_dir(&tmp).map_or(usize::MAX, Iterator::count));
                }
                steps.lock().expect("unpoisoned").push(step);
                Flow::Continue
            }) as flife_store::Observer
        };

        let first = stream_sharing(&mut store, &donor, &a, observer(&steps)).expect("streams");
        let count = digests(&a).len();
        assert_eq!(
            (first.written, first.linked, first.shared, first.repaired),
            (count, count, 0, 0)
        );
        assert_eq!(first.bytes_written, 0, "no chunk kept as written");
        let (theirs, ours) = (files(&donor_root), files(&root));
        for digest in digests(&a) {
            assert_eq!(ours[&digest.to_hex()], theirs[&digest.to_hex()], "{digest}");
        }
        assert_eq!(store.load(1).expect("loads"), a, "byte for byte");
        assert_eq!(restored(&store, 1).expect("restores"), a_world);
        {
            let steps = steps.lock().expect("unpoisoned");
            assert_eq!(
                steps
                    .iter()
                    .filter(|step| matches!(step, Step::ChunkLinked { .. }))
                    .count(),
                count
            );
            assert!(
                !steps
                    .iter()
                    .any(|step| matches!(step, Step::ChunkWritten { .. }))
            );
            assert_eq!(
                steps
                    .iter()
                    .filter(|step| matches!(step, Step::ChunkFlushed { .. }))
                    .count(),
                if durability == Durability::PowerLoss {
                    count
                } else {
                    0
                },
                "a linked chunk is flushed as a written one is"
            );
        }

        // `b`: chunks already held are shared, the rest linked.
        let second = stream_sharing(&mut store, &donor, &b, observer(&steps)).expect("streams");
        assert_eq!(second.written, second.linked);
        assert!(second.linked > 0 && second.shared > 0, "{second:?}");
        assert_eq!(store.load(2).expect("loads"), b, "byte for byte");
        assert_eq!(restored(&store, 2).expect("restores"), b_world);

        // A chunk the donor holds damaged is kept as written.
        let damaged = digests(&c)
            .into_iter()
            .find(|digest| !files(&root).contains_key(&digest.to_hex()))
            .expect("a chunk only c has");
        let path = donor.chunk_path(&damaged);
        let mut bytes = fs::read(&path).expect("reads");
        bytes[0] ^= 1;
        fs::write(&path, bytes).expect("damages the donor's chunk");
        let third = stream_sharing(&mut store, &donor, &c, observer(&steps)).expect("streams");
        assert_eq!(third.written, third.linked + 1);
        assert!(third.bytes_written > 0);
        assert_ne!(
            files(&root)[&damaged.to_hex()],
            files(&donor_root)[&damaged.to_hex()],
            "its own file"
        );
        assert_eq!(store.load(3).expect("loads"), c, "byte for byte");
        assert_eq!(restored(&store, 3).expect("restores"), c_world);
        assert_eq!(
            fs::read_dir(root.join("tmp")).expect("tmp").count(),
            0,
            "no temporaries left"
        );
        let leftovers = leftovers.lock().expect("unpoisoned");
        assert!(
            leftovers.len() > count && leftovers.iter().all(|left| *left == 0),
            "tmp/ holds nothing of a chunk once it is stored: {leftovers:?}"
        );
    }
}

/// A cancellation at any step of a sharing stream before the manifest is
/// linked leaves the recipient as it was, with no temporary file, and the
/// donor untouched.
#[test]
fn cancelling_a_sharing_stream_at_any_step_leaves_both_stores_as_they_were() {
    let [(a, a_world), (b, b_world)] =
        <[_; 2]>::try_from(checkpoints(&[8, 16])).unwrap_or_else(|_| panic!("two"));
    for durability in BOTH {
        let donor_root = fresh(&format!("stream-cancel-donor-{}", durability.name()));
        let mut donor = ChunkStore::open(&donor_root, durability).expect("opens");
        donor.publish(&b).expect("publishes");
        let donor_files = files(&donor_root);
        let mut cancelled = 0;
        let mut linked = 0;
        for stop in 0.. {
            let root = fresh(&format!("stream-cancel-recipient-{}", durability.name()));
            let mut store = ChunkStore::open(&root, durability).expect("opens");
            store.publish(&a).expect("publishes");
            let before = files(&root);
            let last = std::sync::Arc::new(std::sync::Mutex::new(None));
            let seen = std::sync::Arc::clone(&last);
            let mut count = 0;
            let outcome = stream_sharing(
                &mut store,
                &donor,
                &b,
                Box::new(move |step| {
                    let here = count == stop;
                    count += 1;
                    if here {
                        *seen.lock().expect("unpoisoned") = Some(step);
                        Flow::Cancel
                    } else {
                        Flow::Continue
                    }
                }),
            );
            let Some(step) = last.lock().expect("unpoisoned").take() else {
                outcome.expect("publishes");
                break;
            };
            if matches!(step, Step::Published | Step::DirectoryFlushed) {
                outcome.expect("too late to cancel");
                assert_eq!(restored(&store, 2).expect("published"), b_world);
                continue;
            }
            assert!(
                matches!(outcome, Err(CoreError::Cancelled { .. })),
                "{step:?}: {outcome:?}"
            );
            cancelled += 1;
            if matches!(step, Step::ChunkLinked { .. }) {
                linked += 1;
            }
            assert_eq!(
                fs::read_dir(root.join("tmp")).expect("tmp").count(),
                0,
                "{step:?}: no temporaries left"
            );
            assert_eq!(store.sequences().expect("lists"), [1]);
            assert_eq!(restored(&store, 1).expect("restores"), a_world);
            assert!(before.keys().all(|name| files(&root).contains_key(name)));
        }
        assert!(cancelled >= 3, "{cancelled}");
        assert!(linked >= 1, "a cancellation once a chunk was linked");
        assert_eq!(files(&donor_root), donor_files, "the donor is untouched");
        assert_eq!(restored(&donor, 1).expect("restores"), b_world);
    }
}

/// A cancellation at any step of a sharing publication before the manifest
/// is linked leaves the recipient as it was and the donor untouched.
#[test]
fn cancelling_a_sharing_publication_at_any_step_leaves_both_stores_as_they_were() {
    let [(a, a_world), (b, b_world)] =
        <[_; 2]>::try_from(checkpoints(&[8, 16])).unwrap_or_else(|_| panic!("two"));
    for durability in BOTH {
        let donor_root = fresh(&format!("cancel-donor-{}", durability.name()));
        let mut donor = ChunkStore::open(&donor_root, durability).expect("opens");
        donor.publish(&b).expect("publishes");
        let donor_files = files(&donor_root);
        let mut cancelled = 0;
        for stop in 0.. {
            let root = fresh(&format!("cancel-recipient-{}", durability.name()));
            let mut store = ChunkStore::open(&root, durability).expect("opens");
            store.publish(&a).expect("publishes");
            let before = files(&root);
            let mut count = 0;
            let mut last = None;
            let outcome = store.publish_sharing_observed(&b, &donor, &mut |step| {
                let here = count == stop;
                count += 1;
                if here {
                    last = Some(step);
                    Flow::Cancel
                } else {
                    Flow::Continue
                }
            });
            let Some(step) = last else {
                outcome.expect("publishes");
                break;
            };
            if matches!(step, Step::Published | Step::DirectoryFlushed) {
                outcome.expect("too late to cancel");
                assert_eq!(restored(&store, 2).expect("published"), b_world);
                continue;
            }
            assert!(
                matches!(outcome, Err(CoreError::Cancelled { .. })),
                "{step:?}: {outcome:?}"
            );
            cancelled += 1;
            assert_eq!(
                fs::read_dir(root.join("tmp")).expect("tmp").count(),
                0,
                "{step:?}: no temporaries left"
            );
            assert_eq!(store.sequences().expect("lists"), [1]);
            assert_eq!(restored(&store, 1).expect("restores"), a_world);
            // Linked chunks stored before the cancellation stay, unreferenced
            // and harmless, as written ones do.
            assert!(before.keys().all(|name| files(&root).contains_key(name)));
        }
        assert!(cancelled >= 3, "{cancelled}");
        assert_eq!(files(&donor_root), donor_files, "the donor is untouched");
        assert_eq!(restored(&donor, 1).expect("restores"), b_world);
    }
}

fn brush(session: SessionId, id: u64, tick: u64) -> Command {
    Command {
        session,
        id: CommandId::new(id),
        target: Target::At {
            tick: Tick::new(tick),
            retarget: false,
        },
        expected_revision: None,
        intervention: Intervention::InjectEnergy {
            cell: [1, 2],
            amount: 1.0,
        },
    }
}

const fn accepted(order: u64, tick: u64) -> Accepted {
    Accepted {
        order,
        effective: Tick::new(tick),
        retargeted: false,
        durability: CommandDurability::WriteAhead,
    }
}

const fn applied(tick: u64, cursor: u64) -> Outcome {
    Outcome::Applied {
        tick: Tick::new(tick),
        published: Tick::new(tick + 1),
        epoch: ResourceEpoch::new(tick + 1),
        applied: 1.0,
        cursor,
    }
}

#[test]
fn a_branch_catalog_records_its_lineage_and_starts_with_its_inherited_history() {
    let revision = ecology().config_hash();
    let fork = Fork {
        parent: PARENT,
        admitted: 2,
        tick: Tick::new(4),
        checkpoint: Sha256Digest::of(b"the parent checkpoint"),
    };
    let origin = BranchOrigin {
        name: "control".into(),
        parent_run: "runs/parent".into(),
        parent_sequence: 3,
        created_unix_seconds: 1_800_000_000,
    };
    let history = JournalContents {
        accepted: vec![
            (brush(PARENT, 1, 2), accepted(0, 2)),
            (brush(PARENT, 2, 6), accepted(1, 6)),
        ],
        outcomes: vec![(CommandId::new(1), applied(2, 0))],
    };
    let path = catalog("catalog");
    {
        let mut journal = CommandJournal::open(&path).expect("opens");
        journal
            .open_branch(BRANCH, revision, &[fork], &origin, &history)
            .expect("records the branch");
        assert_eq!(
            journal.watermarks().expect("reads"),
            Watermarks {
                admitted: 2,
                outcomes: 1
            }
        );
        // The branch appends its own acceptance after the inherited ones,
        // and the inherited pending command's outcome.
        journal
            .append(&JournalRecord::Accepted {
                command: brush(BRANCH, 3, 9),
                accepted: accepted(2, 9),
            })
            .expect("its own");
        journal
            .append(&JournalRecord::Ended {
                id: CommandId::new(2),
                outcome: applied(6, 1),
            })
            .expect("an inherited command ends in the branch");
        assert!(matches!(
            journal.append(&JournalRecord::Accepted {
                command: brush(PARENT, 4, 9),
                accepted: accepted(3, 9),
            }),
            Err(CoreError::StateConflict { .. })
        ));
        assert!(matches!(
            journal.open_branch(BRANCH, revision, &[fork], &origin, &history),
            Err(CoreError::StateConflict { .. })
        ));
    }
    let mut journal = CommandJournal::open(&path).expect("reopens");
    let contents = journal
        .open_run(BRANCH, revision)
        .expect("the branch's run");
    assert_eq!(
        contents
            .accepted
            .iter()
            .map(|(command, accepted)| (command.session, command.id.get(), accepted.order))
            .collect::<Vec<_>>(),
        [(PARENT, 1, 0), (PARENT, 2, 1), (BRANCH, 3, 2)]
    );
    assert_eq!(contents.outcomes.len(), 2);
    assert_eq!(journal.lineage().expect("reads"), [fork]);
    assert_eq!(
        journal.branch_origin().expect("reads"),
        Some(origin.clone())
    );
    assert_eq!(journal.runs().expect("lists"), [(BRANCH, revision)]);

    let snapshot_path = catalog("branch-catalog-snapshot");
    journal
        .snapshot_to(&snapshot_path)
        .expect("snapshot branch");
    let mut snapshot = CommandJournal::open(&snapshot_path).expect("open branch snapshot");
    assert_eq!(
        snapshot
            .open_run(BRANCH, revision)
            .expect("snapshot history"),
        contents
    );
    assert_eq!(snapshot.lineage().expect("copied lineage"), [fork]);
    assert_eq!(
        snapshot.branch_origin().expect("copied origin"),
        Some(origin.clone())
    );
    assert_eq!(snapshot.runs().expect("copied run"), [(BRANCH, revision)]);
    snapshot
        .append(&JournalRecord::Ended {
            id: CommandId::new(3),
            outcome: applied(9, 2),
        })
        .expect("the copied branch finishes its pending command");
    assert_eq!(
        journal.watermarks().expect("source branch unchanged"),
        Watermarks {
            admitted: 3,
            outcomes: 2
        }
    );

    // Refusals, each recording nothing.
    let other = SessionId::new(11);
    let mut wrong = history.clone();
    wrong.accepted[1].0.session = other;
    let mut misnumbered = history.clone();
    misnumbered.outcomes[0].1 = applied(2, 5);
    let mut orphan_outcome = history.clone();
    orphan_outcome.outcomes[0].0 = CommandId::new(99);
    let mut duplicate_accepted = history.clone();
    duplicate_accepted.accepted[1].0.id = CommandId::new(1);
    let mut duplicate_outcome = history.clone();
    duplicate_outcome
        .outcomes
        .push((CommandId::new(1), applied(3, 1)));
    for (index, (lineage, history, why)) in [
        (&[][..], &history, "no fork"),
        (
            &[fork][..],
            &wrong,
            "an inherited acceptance of the branch's session",
        ),
        (&[fork][..], &misnumbered, "an outcome out of turn"),
        (
            &[fork][..],
            &orphan_outcome,
            "an inherited outcome for an unaccepted command",
        ),
        (
            &[fork][..],
            &duplicate_accepted,
            "duplicate inherited accepted command identity",
        ),
        (
            &[fork][..],
            &duplicate_outcome,
            "duplicate inherited outcome command identity",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let path = catalog(&format!("refused-{index}"));
        let mut journal = CommandJournal::open(&path).expect("opens");
        assert!(
            matches!(
                journal.open_branch(other, revision, lineage, &origin, history),
                Err(CoreError::StateConflict { .. })
            ),
            "{why}"
        );
        assert_eq!(journal.runs().expect("lists"), [], "{why}");
    }
}

#[test]
fn ancestor_checkpoint_candidates_match_session_tick_and_digest() {
    let revision = Sha256Digest::of(b"configuration");
    let mut journal = CommandJournal::open(&catalog("ancestor-index")).expect("catalog");
    let saved = IndexedCheckpoint {
        sequence: 1,
        tick: Tick::new(4),
        epoch: ResourceEpoch::new(4),
        digest: Sha256Digest::of(b"exact fork"),
    };
    journal.open_run(BRANCH, revision).expect("other session");
    journal
        .index_checkpoint(saved)
        .expect("other session checkpoint");
    journal.open_run(PARENT, revision).expect("parent");
    for checkpoint in [
        IndexedCheckpoint {
            sequence: 2,
            ..saved
        },
        IndexedCheckpoint {
            sequence: 3,
            tick: Tick::new(5),
            ..saved
        },
        IndexedCheckpoint {
            sequence: 4,
            digest: Sha256Digest::of(b"other state"),
            ..saved
        },
        IndexedCheckpoint {
            sequence: 5,
            ..saved
        },
    ] {
        journal.index_checkpoint(checkpoint).expect("checkpoint");
    }
    assert_eq!(
        journal
            .matching_checkpoints(saved.tick, saved.digest)
            .expect("matches"),
        [5, 2]
    );
}

#[test]
fn checkpoint_sequence_high_water_is_unsigned_and_session_local() {
    let path = catalog("sequence-high-water");
    let revision = Sha256Digest::of(b"revision");
    let mut journal = CommandJournal::open(&path).expect("catalog");
    assert!(journal.bind_existing_run(PARENT, revision).is_err());
    assert!(journal.runs().expect("runs").is_empty());
    for (session, sequences) in [(PARENT, &[4, 9][..]), (BRANCH, &[1, 1 << 63, u64::MAX][..])] {
        journal.open_run(session, revision).expect("run");
        assert_eq!(journal.highest_checkpoint_sequence().expect("empty"), None);
        for &sequence in sequences {
            journal
                .index_checkpoint(IndexedCheckpoint {
                    sequence,
                    tick: Tick::new(1),
                    epoch: ResourceEpoch::new(1),
                    digest: revision,
                })
                .expect("index");
        }
    }
    drop(journal);
    let mut reopened = CommandJournal::open(&path).expect("reopen");
    assert!(
        reopened
            .bind_existing_run(PARENT, Sha256Digest::of(b"wrong revision"))
            .is_err()
    );
    for (session, expected) in [(PARENT, 9), (BRANCH, u64::MAX)] {
        reopened.bind_existing_run(session, revision).expect("bind");
        assert_eq!(
            reopened.highest_checkpoint_sequence().expect("sequence"),
            Some(expected)
        );
    }
}

#[test]
fn journal_snapshots_preserve_pending_history_and_accept_independent_writes() {
    let revision = Sha256Digest::of(b"snapshot configuration");
    let source_path = catalog("snapshot-source");
    let destination = catalog("snapshot-destination");
    let mut source = CommandJournal::open(&source_path).expect("source");
    source
        .open_run(BRANCH, Sha256Digest::of(b"unrelated session"))
        .expect("another run in the same database");
    source.open_run(PARENT, revision).expect("bound run");
    for (order, id, tick) in [(0, 1, 40), (1, 2, 12), (2, 3, 70)] {
        source
            .append(&JournalRecord::Accepted {
                command: brush(PARENT, id, tick),
                accepted: accepted(order, tick),
            })
            .expect("acceptance");
    }
    source
        .append(&JournalRecord::Ended {
            id: CommandId::new(2),
            outcome: applied(12, 0),
        })
        .expect("later acceptance ends first");
    source
        .append(&JournalRecord::Ended {
            id: CommandId::new(3),
            outcome: Outcome::Cancelled {
                boundary: Tick::new(13),
                reason: CancelReason::Requested,
                cursor: 1,
            },
        })
        .expect("cancellation");
    let indexed = [
        IndexedCheckpoint {
            sequence: 3,
            tick: Tick::new(13),
            epoch: ResourceEpoch::new(13),
            digest: Sha256Digest::of(b"checkpoint thirteen"),
        },
        IndexedCheckpoint {
            sequence: 7,
            tick: Tick::new(20),
            epoch: ResourceEpoch::new(20),
            digest: Sha256Digest::of(b"checkpoint twenty"),
        },
    ];
    for checkpoint in indexed {
        source.index_checkpoint(checkpoint).expect("index");
    }
    let expected = source.open_run(PARENT, revision).expect("source history");
    source
        .snapshot_to(&destination)
        .expect("snapshot live journal");
    let mut copy = CommandJournal::open(&destination).expect("independent snapshot");
    assert_eq!(copy.open_run(PARENT, revision).expect("history"), expected);
    assert_eq!(copy.runs().expect("copied sessions"), [(PARENT, revision)]);
    assert_eq!(copy.checkpoints().expect("index"), indexed);
    assert!(copy.lineage().expect("root lineage").is_empty());
    assert_eq!(copy.branch_origin().expect("root origin"), None);
    assert_eq!(copy.modes().expect("durability"), ("wal".to_owned(), 2));

    copy.append(&JournalRecord::Ended {
        id: CommandId::new(1),
        outcome: applied(40, 2),
    })
    .expect("copied pending command ends independently");
    assert_eq!(source.open_run(PARENT, revision).expect("source"), expected);
    source
        .append(&JournalRecord::Accepted {
            command: brush(PARENT, 4, 90),
            accepted: accepted(3, 90),
        })
        .expect("source continues independently");
    assert_eq!(
        copy.watermarks().expect("copy"),
        Watermarks {
            admitted: 3,
            outcomes: 3
        }
    );
    assert_eq!(
        source.watermarks().expect("source"),
        Watermarks {
            admitted: 4,
            outcomes: 2
        }
    );
    drop(copy);
    let mut reopened = CommandJournal::open(&destination).expect("reopen snapshot");
    let copied = reopened.open_run(PARENT, revision).expect("copied history");
    assert_eq!(copied.accepted, expected.accepted);
    assert_eq!(
        copied.outcomes.last(),
        Some(&(CommandId::new(1), applied(40, 2)))
    );
    assert_eq!(reopened.checkpoints().expect("reopened index"), indexed);
}

#[test]
fn journal_snapshots_refuse_unbound_and_existing_destinations() {
    let source_path = catalog("snapshot-refusals");
    let parent = source_path.parent().expect("catalog directory");
    let mut source = CommandJournal::open(&source_path).expect("source");
    let unused = parent.join("unbound.db");
    assert!(matches!(
        source.snapshot_to(&unused),
        Err(CoreError::StateConflict { .. })
    ));
    assert!(!unused.exists());
    let revision = Sha256Digest::of(b"snapshot configuration");
    source.open_run(PARENT, revision).expect("bind source");
    for (name, bytes) in [
        ("empty.db", &b""[..]),
        ("occupied.db", &b"keep these bytes"[..]),
    ] {
        let destination = parent.join(name);
        fs::write(&destination, bytes).expect("existing file");
        assert!(matches!(
            source.snapshot_to(&destination),
            Err(CoreError::StateConflict { .. })
        ));
        assert_eq!(fs::read(&destination).expect("preserved file"), bytes);
    }
    let directory = parent.join("directory");
    fs::create_dir(&directory).expect("existing directory");
    let dangling = parent.join("dangling.db");
    std::os::unix::fs::symlink("missing-target.db", &dangling).expect("dangling link");
    for destination in [&source_path, &directory, &dangling] {
        assert!(matches!(
            source.snapshot_to(destination),
            Err(CoreError::StateConflict { .. })
        ));
    }
    assert!(
        fs::symlink_metadata(&dangling)
            .expect("preserved link")
            .is_symlink()
    );
    assert!(directory.is_dir());
    assert_eq!(
        source.runs().expect("source remains intact"),
        [(PARENT, revision)]
    );
}
