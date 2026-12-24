//! FL-021 evidence (plan §14.2, §21.2 INV-09): a session inspects one
//! organism at its committed boundary, paused, running or closing, and the
//! answer is the snapshot a world stepped directly to that tick gives; it
//! dumps one organism's whole controller the same way. Inspecting and
//! dumping change nothing the session commits.
//!
//! The owner and its clients run as separate tasks in Asupersync's Lab, so
//! each seed is one reproducible interleaving.

mod common;

use std::future::Future;
use std::task::Poll;

use asupersync::runtime::yield_now;
use common::{Client, at, command, cx, ecology, found, lab, publish, reference};
use flife_core::ids::OrganismId;
use flife_core::{CoreError, Tick};
use flife_engine::{ControllerWeights, Intervention, OrganismSnapshot, SourceSnapshot, World};
use flife_runtime::{Admission, Boundary, RunEnd};

/// An identity no world here holds.
const UNKNOWN: OrganismId = OrganismId::new(1 << 40);

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn snapshot(world: &World, id: OrganismId) -> Option<OrganismSnapshot> {
    world.organism_snapshot(id).expect("inspects")
}

/// Paused at tick 6, the session answers every live organism with the
/// direct world's snapshot at tick 6, an unknown identity with none, and
/// commits what a session never inspected commits.
#[test]
fn a_paused_session_inspects_an_organism_at_its_boundary() {
    let config = ecology(&[]);
    let direct = reference(&config, 6, &[]);
    let expected: Vec<(OrganismId, OrganismSnapshot)> = direct
        .population()
        .ids()
        .filter_map(|id| snapshot(&direct, id).map(|snapshot| (id, snapshot)))
        .collect();
    assert!(expected.len() >= 40, "{}", expected.len());
    assert!(expected.iter().any(|(_, s)| s.decoded.is_some()));
    for seed in 0..4 {
        let expected = expected.clone();
        let (results, closed) = lab(seed, &config, |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                for _ in 0..6 {
                    handle.step(&cx).await.expect("step");
                }
                let boundary = handle.inspect(&cx).await.expect("inspect").boundary;
                assert_eq!(boundary.tick, Tick::new(6));
                for (id, snapshot) in &expected {
                    let answer = handle.inspect_organism(&cx, *id).await.expect("inspects");
                    assert_eq!(answer.as_ref(), Some(snapshot), "organism {id:?}");
                    assert_eq!(answer.map(|s| s.tick), Some(boundary.tick));
                }
                assert_eq!(
                    handle
                        .inspect_organism(&cx, UNKNOWN)
                        .await
                        .expect("inspects"),
                    None
                );
                // Inspecting moved nothing.
                assert_eq!(
                    handle.inspect(&cx).await.expect("inspect").boundary,
                    boundary
                );
                handle.close(&cx).await.expect("close")
            }) as Client<Boundary>]
        });
        assert_eq!(closed.boundary, results[0]);
        assert_eq!(closed.boundary.tick, Tick::new(6));
        assert_eq!(closed.world.digest(), direct.digest(), "seed {seed}");
    }
}

/// While a bounded run is going, every inspection is answered between
/// ticks: a snapshot is the direct world's at the snapshot's own tick, an
/// organism the session answers with none is dead by the run's end, and
/// the run ends where an uninspected run ends, at the same digest.
#[test]
fn a_running_session_answers_an_inspection_between_ticks() {
    const UNTIL: u64 = 24;
    let config = ecology(&[]);
    let founders: Vec<OrganismId> = found(&config).population().ids().collect();
    let end = reference(&config, UNTIL, &[]);
    let mut answered: Vec<OrganismSnapshot> = Vec::new();
    for seed in 0..4 {
        let founders = founders.clone();
        let (mut results, closed) = lab(seed, &config, |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                let running = handle
                    .start(&cx, Some(Tick::new(UNTIL)))
                    .await
                    .expect("start");
                let (mut snapshots, mut gone) = (Vec::new(), Vec::new());
                for id in founders.iter().cycle() {
                    match handle.inspect_organism(&cx, *id).await.expect("inspects") {
                        Some(snapshot) => {
                            assert_eq!(snapshot.organism.id, *id);
                            snapshots.push(snapshot);
                        }
                        None => gone.push(*id),
                    }
                    if !handle.inspect(&cx).await.expect("inspect").running {
                        break;
                    }
                }
                let RunEnd::Reached(reached) = running.ended(&cx).await.expect("end") else {
                    panic!("the run did not reach its tick");
                };
                assert_eq!(reached.tick, Tick::new(UNTIL));
                handle.close(&cx).await.expect("close");
                (snapshots, gone)
            })
                as Client<(Vec<OrganismSnapshot>, Vec<OrganismId>)>]
        });
        let (snapshots, gone) = results.remove(0);
        assert_eq!(closed.boundary.tick, Tick::new(UNTIL), "seed {seed}");
        assert_eq!(closed.world.digest(), end.digest(), "seed {seed}");
        for id in gone {
            assert_eq!(
                snapshot(&end, id),
                None,
                "seed {seed}: {id:?} answered none"
            );
        }
        answered.extend(snapshots);
    }
    // Every snapshot against the direct world at its own tick.
    answered.sort_by_key(|snapshot| snapshot.tick);
    let mut direct = found(&config);
    for answer in &answered {
        while direct.tick() < answer.tick {
            publish(&mut direct, &[]);
        }
        assert_eq!(
            snapshot(&direct, answer.organism.id).as_ref(),
            Some(answer),
            "tick {:?}",
            answer.tick
        );
    }
    let ticks: std::collections::BTreeSet<Tick> =
        answered.iter().map(|snapshot| snapshot.tick).collect();
    assert!(
        ticks
            .iter()
            .any(|tick| Tick::new(0) < *tick && *tick < Tick::new(UNTIL)),
        "answered only at {ticks:?}"
    );
}

/// An inspection that reaches a running owner together with a close is
/// answered at the closed boundary, and a closed session refuses the next.
#[test]
fn a_closing_session_answers_a_queued_inspection_at_its_boundary() {
    const UNTIL: u64 = 30;
    let config = ecology(&[]);
    // A founder alive at every tick the run can close at, and the direct
    // world's digest and snapshot of it at each of those ticks.
    let mut direct = found(&config);
    let mut alive: Vec<OrganismId> = direct.population().ids().collect();
    while direct.tick() < Tick::new(UNTIL) {
        publish(&mut direct, &[]);
        alive.retain(|id| direct.population().get(*id).is_some());
    }
    let id = *alive.first().expect("a founder lives through the run");
    let mut direct = found(&config);
    let mut at_tick = vec![(direct.digest(), snapshot(&direct, id))];
    while direct.tick() < Tick::new(UNTIL) {
        publish(&mut direct, &[]);
        at_tick.push((direct.digest(), snapshot(&direct, id)));
    }
    for seed in 0..6 {
        let (results, closed) = lab(seed, &config, |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                handle
                    .start(&cx, Some(Tick::new(UNTIL)))
                    .await
                    .expect("start");
                while !handle.inspect(&cx).await.expect("inspect").running {
                    yield_now().await;
                }
                for _ in 0..(2 * seed) {
                    yield_now().await;
                }
                // Both requests are queued before the owner runs.
                let closer = handle.clone();
                let mut inspect = std::pin::pin!(handle.inspect_organism(&cx, id));
                let mut close = std::pin::pin!(closer.close(&cx));
                let (mut inspected, mut closed) = (None, None);
                std::future::poll_fn(|context| {
                    if inspected.is_none()
                        && let Poll::Ready(answer) = inspect.as_mut().poll(context)
                    {
                        inspected = Some(answer);
                    }
                    if closed.is_none()
                        && let Poll::Ready(answer) = close.as_mut().poll(context)
                    {
                        closed = Some(answer);
                    }
                    if inspected.is_some() && closed.is_some() {
                        Poll::Ready(())
                    } else {
                        Poll::Pending
                    }
                })
                .await;
                let refused = handle.inspect_organism(&cx, id).await;
                (
                    inspected.expect("answered"),
                    closed.expect("answered"),
                    refused,
                )
            })
                as Client<(
                    Result<Option<OrganismSnapshot>, CoreError>,
                    Result<Boundary, CoreError>,
                    Result<Option<OrganismSnapshot>, CoreError>,
                )>]
        });
        let (inspected, boundary, refused) = results.into_iter().next().expect("one client");
        let boundary = boundary.expect("closed");
        assert_eq!(closed.boundary, boundary);
        let (digest, expected) = &at_tick[usize::try_from(boundary.tick.get()).expect("small")];
        assert_eq!(closed.world.digest(), *digest, "seed {seed}");
        let inspected = inspected.expect("answered").expect("alive");
        assert_eq!(inspected.tick, boundary.tick, "seed {seed}");
        assert_eq!(Some(&inspected), expected.as_ref(), "seed {seed}");
        assert!(refused.is_err(), "seed {seed}: {refused:?}");
    }
}

/// FL-021 (plan §14.2's Inputs and Brain): the organism a session inspects
/// is watched from the owner's next tick on. Inspected again three steps
/// later, it carries what it sensed and the activations of its newest
/// evaluation: exactly what a direct world that watched it from the same
/// tick gives, and the session commits what that world commits.
#[test]
fn a_session_watches_the_organism_it_inspected() {
    let config = ecology(&[]);
    let mut direct = reference(&config, 6, &[]);
    let id = direct.population().ids().next().expect("an organism");
    direct.watch(Some(id));
    for _ in 0..3 {
        publish(&mut direct, &[]);
    }
    let expected = snapshot(&direct, id).expect("it lives");
    assert!(expected.sensed.is_some(), "a recorded observation");
    assert!(expected.activations.is_some(), "recorded activations");
    for seed in 0..4 {
        let expected = expected.clone();
        let (mut results, closed) = lab(seed, &config, |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                for _ in 0..6 {
                    handle.step(&cx).await.expect("step");
                }
                let first = handle
                    .inspect_organism(&cx, id)
                    .await
                    .expect("inspects")
                    .expect("it lives");
                assert_eq!((first.sensed, first.activations), (None, None));
                for _ in 0..3 {
                    handle.step(&cx).await.expect("step");
                }
                let answer = handle.inspect_organism(&cx, id).await.expect("inspects");
                handle.close(&cx).await.expect("close");
                answer
            }) as Client<Option<OrganismSnapshot>>]
        });
        assert_eq!(results.remove(0), Some(expected), "seed {seed}");
        assert_eq!(closed.world.digest(), direct.digest(), "seed {seed}");
    }
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn weights(world: &World, id: OrganismId) -> Option<ControllerWeights> {
    world.organism_weights(id).expect("dumps")
}

/// FL-021 (plan §14.2's on-demand weight dump): paused at tick 6, the
/// session dumps every live organism's whole controller as the direct
/// world does at tick 6, and none for an unknown identity. A dump watches
/// nothing: the organism dumped last, inspected for the first time three
/// steps later, has neither what it sensed nor activations. The session
/// commits what a session never asked commits.
#[test]
fn a_paused_session_dumps_an_organisms_weights_at_its_boundary() {
    let config = ecology(&[]);
    let direct = reference(&config, 6, &[]);
    let expected: Vec<(OrganismId, ControllerWeights)> = direct
        .population()
        .ids()
        .filter_map(|id| weights(&direct, id).map(|dump| (id, dump)))
        .collect();
    assert!(expected.len() >= 40, "{}", expected.len());
    assert!(expected.iter().all(|(_, dump)| !dump.parameters.is_empty()));
    let end = reference(&config, 9, &[]);
    let survivor = expected
        .iter()
        .map(|(id, _)| *id)
        .find(|id| end.population().get(*id).is_some())
        .expect("an organism lives to tick 9");
    for seed in 0..4 {
        let expected = expected.clone();
        let (mut results, closed) = lab(seed, &config, |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                for _ in 0..6 {
                    handle.step(&cx).await.expect("step");
                }
                for (id, dump) in &expected {
                    let answer = handle.organism_weights(&cx, *id).await.expect("dumps");
                    assert_eq!(answer.as_ref(), Some(dump), "organism {id:?}");
                    assert_eq!(answer.map(|dump| dump.tick), Some(Tick::new(6)));
                }
                assert_eq!(
                    handle.organism_weights(&cx, UNKNOWN).await.expect("dumps"),
                    None
                );
                // The survivor dumped again, last.
                let again = handle.organism_weights(&cx, survivor).await.expect("dumps");
                assert_eq!(again.map(|dump| dump.organism), Some(survivor));
                for _ in 0..3 {
                    handle.step(&cx).await.expect("step");
                }
                let first = handle
                    .inspect_organism(&cx, survivor)
                    .await
                    .expect("inspects");
                handle.close(&cx).await.expect("close");
                first
            }) as Client<Option<OrganismSnapshot>>]
        });
        let first = results.remove(0).expect("it lives");
        assert_eq!(
            (first.sensed, first.activations),
            (None, None),
            "seed {seed}: the dump watched it"
        );
        assert_eq!(closed.boundary.tick, Tick::new(9));
        assert_eq!(closed.world.digest(), end.digest(), "seed {seed}");
    }
}

/// While a bounded run is going, every weight dump is answered between
/// ticks, as the direct world dumps it at the dump's own tick. A dump and a
/// close that reach a second run together are answered at the closed
/// boundary, the dump as the session shuts down when the run's step
/// deferred it, and a closed session refuses the next dump.
#[test]
fn a_running_or_closing_session_dumps_weights_between_ticks() {
    const UNTIL: u64 = 24;
    const LATER: u64 = 48;
    let config = ecology(&[]);
    let founders: Vec<OrganismId> = found(&config).population().ids().collect();
    // A founder alive at every tick the second run can close at, and the
    // direct world's digest at each of those ticks.
    let mut direct = found(&config);
    let mut alive = founders.clone();
    let mut digests = vec![direct.digest()];
    while direct.tick() < Tick::new(LATER) {
        publish(&mut direct, &[]);
        alive.retain(|id| direct.population().get(*id).is_some());
        digests.push(direct.digest());
    }
    let survivor = *alive.first().expect("a founder lives through both runs");
    let mut answered: Vec<ControllerWeights> = Vec::new();
    for seed in 0..6 {
        let founders = founders.clone();
        let (mut results, closed) = lab(seed, &config, |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                let running = handle
                    .start(&cx, Some(Tick::new(UNTIL)))
                    .await
                    .expect("start");
                let mut dumps = Vec::new();
                for id in founders.iter().cycle() {
                    if let Some(dump) = handle.organism_weights(&cx, *id).await.expect("dumps") {
                        assert_eq!(dump.organism, *id);
                        dumps.push(dump);
                    }
                    if !handle.inspect(&cx).await.expect("inspect").running {
                        break;
                    }
                }
                let RunEnd::Reached(reached) = running.ended(&cx).await.expect("end") else {
                    panic!("the run did not reach its tick");
                };
                assert_eq!(reached.tick, Tick::new(UNTIL));
                handle
                    .start(&cx, Some(Tick::new(LATER)))
                    .await
                    .expect("start");
                while !handle.inspect(&cx).await.expect("inspect").running {
                    yield_now().await;
                }
                for _ in 0..(2 * seed) {
                    yield_now().await;
                }
                // Both requests are queued before the owner runs.
                let closer = handle.clone();
                let mut dump = std::pin::pin!(handle.organism_weights(&cx, survivor));
                let mut close = std::pin::pin!(closer.close(&cx));
                let (mut dumped, mut boundary) = (None, None);
                std::future::poll_fn(|context| {
                    if dumped.is_none()
                        && let Poll::Ready(answer) = dump.as_mut().poll(context)
                    {
                        dumped = Some(answer);
                    }
                    if boundary.is_none()
                        && let Poll::Ready(answer) = close.as_mut().poll(context)
                    {
                        boundary = Some(answer);
                    }
                    if dumped.is_some() && boundary.is_some() {
                        Poll::Ready(())
                    } else {
                        Poll::Pending
                    }
                })
                .await;
                let refused = handle.organism_weights(&cx, survivor).await;
                assert!(refused.is_err(), "{refused:?}");
                let boundary = boundary.expect("answered").expect("closed");
                let last = dumped
                    .expect("answered")
                    .expect("dumps")
                    .expect("it lives at the close");
                assert_eq!(last.tick, boundary.tick);
                dumps.push(last);
                dumps
            }) as Client<Vec<ControllerWeights>>]
        });
        let tick = closed.boundary.tick;
        assert!(
            Tick::new(UNTIL) <= tick && tick <= Tick::new(LATER),
            "seed {seed}: {tick:?}"
        );
        assert_eq!(
            closed.world.digest(),
            digests[usize::try_from(tick.get()).expect("small")],
            "seed {seed}"
        );
        answered.extend(results.remove(0));
    }
    // Every dump against the direct world at its own tick.
    answered.sort_by_key(|dump| dump.tick);
    let mut direct = found(&config);
    for answer in &answered {
        while direct.tick() < answer.tick {
            publish(&mut direct, &[]);
        }
        assert_eq!(
            weights(&direct, answer.organism).as_ref(),
            Some(answer),
            "tick {:?}",
            answer.tick
        );
    }
    let ticks: std::collections::BTreeSet<Tick> = answered.iter().map(|dump| dump.tick).collect();
    assert!(
        ticks
            .iter()
            .any(|tick| Tick::new(0) < *tick && *tick < Tick::new(UNTIL)),
        "answered only at {ticks:?}"
    );
}

/// A pending edit and path translation remain invisible until their
/// scheduled tick commits. Repeated source reads leave the boundary and
/// eventual scientific result unchanged.
#[test]
fn a_paused_session_inspects_only_committed_source_edits() {
    let config = ecology(&[]);
    let mut direction = [0.0; 32];
    direction[3] = -0.5;
    let commands = [
        Intervention::EditSource {
            source: 0,
            power: 19.0,
            direction,
        },
        Intervention::ShiftSource {
            source: 0,
            displacement: [7.0, -40.0],
        },
    ];
    let mut direct = found(&config);
    let mut expected = Vec::new();
    for tick in 0..=3 {
        expected.push(direct.source_snapshot(0).expect("inspect").expect("source"));
        if tick < 3 {
            publish(&mut direct, if tick == 2 { &commands } else { &[] });
        }
    }
    for seed in 0..4 {
        let expected = expected.clone();
        let (_, closed) = lab(seed, &config, |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                for (index, intervention) in commands.into_iter().enumerate() {
                    let id = u64::try_from(index).expect("two commands") + 1;
                    assert!(matches!(
                        handle
                            .submit(&cx, command(id, at(2), intervention))
                            .await
                            .expect("admit"),
                        Admission::Accepted { retry: false, .. }
                    ));
                }
                for snapshot in expected {
                    let before = handle.inspect(&cx).await.expect("boundary").boundary;
                    assert_eq!(
                        handle.inspect_source(&cx, 0).await.expect("inspect"),
                        Some(snapshot)
                    );
                    assert_eq!(handle.inspect_source(&cx, 4).await.expect("inspect"), None);
                    assert_eq!(
                        handle.inspect_source(&cx, u32::MAX).await.expect("inspect"),
                        None
                    );
                    assert_eq!(
                        handle.inspect(&cx).await.expect("boundary").boundary,
                        before
                    );
                    if snapshot.tick < Tick::new(3) {
                        handle.step(&cx).await.expect("step");
                    }
                }
                handle.close(&cx).await.expect("close");
            })]
        });
        assert_eq!(closed.boundary.tick, Tick::new(3));
        assert_eq!(closed.world.digest(), direct.digest(), "seed {seed}");
        assert_eq!(closed.book.admitted(), 2);
        assert_eq!(closed.book.outcome_cursor(), 2);
    }
}

/// Running and already-queued closing requests see complete boundaries,
/// including path segments reached while the owner was advancing.
#[test]
fn running_and_closing_source_inspections_match_the_direct_world() {
    const UNTIL: u64 = 12;
    const LATER: u64 = 24;
    let config = ecology(&[("sources", "path_direction_interval_seconds", "0.0625")]);
    let mut answered: Vec<SourceSnapshot> = Vec::new();
    for seed in 0..4 {
        let (mut results, closed) = lab(seed, &config, |handle| {
            vec![Box::pin(async move {
                let cx = cx();
                let run = handle
                    .start(&cx, Some(Tick::new(UNTIL)))
                    .await
                    .expect("start");
                let mut snapshots = Vec::new();
                loop {
                    snapshots.push(
                        handle
                            .inspect_source(&cx, 2)
                            .await
                            .expect("inspect")
                            .expect("source"),
                    );
                    if !handle.inspect(&cx).await.expect("boundary").running {
                        break;
                    }
                }
                assert!(matches!(
                    run.ended(&cx).await.expect("end"),
                    RunEnd::Reached(_)
                ));
                handle
                    .start(&cx, Some(Tick::new(LATER)))
                    .await
                    .expect("start");
                for _ in 0..(2 * seed) {
                    yield_now().await;
                }
                // Both requests enter the control lane before the owner
                // resumes, exercising its closing drain as well as reads.
                let closer = handle.clone();
                let mut inspection = std::pin::pin!(handle.inspect_source(&cx, 2));
                let mut close = std::pin::pin!(closer.close(&cx));
                let (mut inspected, mut boundary) = (None, None);
                std::future::poll_fn(|context| {
                    if inspected.is_none()
                        && let Poll::Ready(answer) = inspection.as_mut().poll(context)
                    {
                        inspected = Some(answer);
                    }
                    if boundary.is_none()
                        && let Poll::Ready(answer) = close.as_mut().poll(context)
                    {
                        boundary = Some(answer);
                    }
                    if inspected.is_some() && boundary.is_some() {
                        Poll::Ready(())
                    } else {
                        Poll::Pending
                    }
                })
                .await;
                let boundary = boundary.expect("answered").expect("closed");
                let last = inspected
                    .expect("answered")
                    .expect("inspect")
                    .expect("source");
                assert_eq!(last.tick, boundary.tick);
                snapshots.push(last);
                assert!(handle.inspect_source(&cx, 2).await.is_err());
                snapshots
            }) as Client<Vec<SourceSnapshot>>]
        });
        let tick = closed.boundary.tick;
        assert!(Tick::new(UNTIL) <= tick && tick <= Tick::new(LATER));
        let expected = reference(&config, tick.get(), &[]);
        assert_eq!(closed.world.digest(), expected.digest(), "seed {seed}");
        answered.extend(results.remove(0));
    }
    answered.sort_by_key(|s| s.tick);
    let mut direct = found(&config);
    for snapshot in &answered {
        while direct.tick() < snapshot.tick {
            publish(&mut direct, &[]);
        }
        assert_eq!(
            direct.source_snapshot(snapshot.source).expect("inspect"),
            Some(*snapshot)
        );
    }
    assert!(
        answered
            .iter()
            .any(|s| Tick::new(0) < s.tick && s.tick < Tick::new(UNTIL)),
        "at least one running inspection must answer before its endpoint"
    );
}
