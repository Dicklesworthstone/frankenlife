//! Same-tick population turnover must use prospective logical genome space
//! while retaining every old parameter allocation until publication (§7.5).

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test assertions and fixtures"
)]

use std::num::NonZeroUsize;

use flife_core::ids::GenomeId;
use flife_core::{CoreError, RunConfig, ValidatedConfig, validate};
use flife_engine::{
    Advance, Arrangement, BudgetStage, Capacity, DeathCause, Disposition, Intervention,
    NumericalProfile, Stepped, TickReport, World,
};
use flife_genome::{
    ALLOCATED_GENOME_BYTES, Genome, GenomeQuota, TopologyCatalog, TraitLimits, Traits, WeightDtype,
};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");
const POLICIES: [&str; 2] = ["pause-before-commit", "refuse-excess-births-v1"];
const PARAMETERS: u64 = (104 + 1) * 8 + (8 + 1) * 36;

fn config(dtype: &str, policy: &str, logical: u64, allocated: u64) -> ValidatedConfig {
    let mut model = RunConfig::from_toml(PRESET).expect("preset");
    model.world.width = 32.0;
    model.world.height = 32.0;
    model.world.grid_width = 32;
    model.world.grid_height = 32;
    model.population.initial_count = 4;
    model.population.maximum_count = 8;
    model.population.initial_energy = 8.0;
    model.population.capacity_policy = policy.to_owned();
    model.sources.count = 1;
    model.sources.sigma_world_units = 3.0;
    model.controller.hidden_widths = vec![8];
    model.controller.canonical_weight_dtype = dtype.to_owned();
    model.architecture_mutation.enabled = false;
    model.reproduction.maximum_attempt_rate_per_second = 1_000_000.0;
    model.reproduction.cooldown_seconds = 0.0;
    model.emission.maximum_fractional_rate_per_second = 0.0;
    let bytes = PARAMETERS * WeightDtype::named(dtype).expect("dtype").bytes();
    model.execution.maximum_logical_genome_bytes = logical * bytes;
    model.execution.maximum_allocated_genome_bytes = allocated * bytes;
    validate(model).expect("valid turnover configuration")
}

fn found(config: &ValidatedConfig, workers: usize) -> World {
    let mut world = World::found(
        config,
        Arrangement::FreeList,
        NumericalProfile::reference_f32().expect("profile"),
    )
    .expect("founded world");
    world
        .set_cpu_workers(NonZeroUsize::new(workers).expect("workers"))
        .expect("worker configuration");
    world
}

fn removals(world: &World, count: usize) -> Vec<Intervention> {
    world
        .population()
        .iter()
        .take(count)
        .map(|organism| Intervention::RemoveOrganisms {
            center: organism.position,
            radius: 0.0001,
            disposition: Disposition::Remove,
        })
        .collect()
}

fn publish(world: &mut World, commands: &[Intervention]) -> TickReport {
    match world.step_with(commands).expect("tick succeeds") {
        Stepped::Published(report) => *report,
        Stepped::Paused(shortfall) => panic!("unexpected capacity pause: {shortfall:?}"),
    }
}

fn assert_charges(world: &World) {
    let (mut logical, mut allocated) = (0, 0);
    for organism in world.population().iter() {
        let genome = world.population().genome(organism.id).expect("live genome");
        logical += genome.logical_bytes();
        allocated += genome.allocated_bytes();
    }
    assert_eq!(world.quota().logical_bytes(), logical);
    assert_eq!(world.quota().allocated_bytes(), allocated);
    assert_eq!(world.quota().live(), world.population().len() as u64);
}

#[test]
fn same_tick_deaths_make_room_for_births_in_both_capacity_policies() {
    for dtype in ["f32", "f16"] {
        for policy in POLICIES {
            let mut tight = found(&config(dtype, policy, 4, 8), 4);
            let mut roomy = found(&config(dtype, policy, 8, 8), 1);
            let commands = removals(&tight, 2);
            let report = publish(&mut tight, &commands);
            assert_eq!(report.deaths.len(), 2);
            assert_eq!(report.births.len(), 2);
            assert!(report.refused.is_empty());
            assert_eq!(report, publish(&mut roomy, &commands));
            assert_eq!(tight.digest(), roomy.digest());
            assert_charges(&tight);
            assert_eq!(tight.quota().live(), 4);
        }
    }
}

#[test]
fn cancelling_turnover_preserves_the_old_genomes_and_retry_is_identical() {
    let config = config("f32", POLICIES[0], 4, 8);
    let mut world = found(&config, 1);
    let mut control = found(&config, 4);
    let commands = removals(&world, 2);
    let before = (
        world.digest(),
        world.quota().clone(),
        world.identities().clone(),
    );
    let Advance::Ready(candidate) = world.advance_with(&commands).expect("prepare") else {
        panic!("replacement births should fit");
    };
    let staged = candidate.report().clone();
    assert_eq!(staged.births.len(), 2);
    candidate.cancel();
    assert_eq!(world.digest(), before.0);
    assert_eq!(*world.quota(), before.1);
    assert_eq!(*world.identities(), before.2);
    let actual = publish(&mut world, &commands);
    assert_eq!(actual, staged);
    assert_eq!(actual, publish(&mut control, &commands));
    assert_eq!(world.digest(), control.digest());
    assert_charges(&world);
}

#[test]
fn physical_exhaustion_still_rolls_back_every_birth_in_both_policies() {
    for dtype in ["f32", "f16"] {
        for policy in POLICIES {
            // One replacement fits physically, but two require six live
            // buffers until publication. Logical credit cannot hide that.
            let mut world = found(&config(dtype, policy, 4, 5), 1);
            let commands = removals(&world, 2);
            let before = (
                world.digest(),
                world.quota().clone(),
                world.identities().clone(),
            );
            for _ in 0..2 {
                assert!(matches!(
                    world.step_with(&commands),
                    Err(CoreError::BudgetExhausted {
                        budget: ALLOCATED_GENOME_BYTES,
                        available: 0,
                        ..
                    })
                ));
                assert_eq!(world.digest(), before.0);
                assert_eq!(*world.quota(), before.1);
                assert_eq!(*world.identities(), before.2);
            }
            let commands = removals(&world, 4);
            assert_eq!(publish(&mut world, &commands).live, 0);
            assert_charges(&world);
        }
    }
}

#[test]
fn a_real_logical_shortfall_still_pauses_or_refuses_after_the_death_credit() {
    let mut research = found(&config("f32", POLICIES[0], 4, 8), 1);
    let commands = removals(&research, 1);
    let before = (research.digest(), research.quota().clone());
    let Stepped::Paused(shortfall) = research.step_with(&commands).expect("capacity result") else {
        panic!("three replacements do not fit one logical vacancy");
    };
    assert_eq!(shortfall.resource, Capacity::LogicalGenomeBytes);
    assert_eq!(shortfall.covered, 1, "the death funds exactly one birth");
    assert_eq!(research.digest(), before.0);
    assert_eq!(*research.quota(), before.1);

    let mut exhibition = found(&config("f32", POLICIES[1], 4, 8), 4);
    let report = publish(&mut exhibition, &commands);
    assert_eq!(report.births.len(), 1);
    assert_eq!(report.refused.len(), 2);
    assert!(
        report
            .refused
            .iter()
            .all(|birth| birth.resource == Capacity::LogicalGenomeBytes)
    );
    assert_eq!(report.live, 4);
    assert_charges(&exhibition);
}

#[test]
fn introductions_can_replace_removed_genomes_at_the_same_boundary() {
    for dtype in ["f32", "f16"] {
        let mut tight = found(&config(dtype, POLICIES[0], 4, 8), 1);
        let mut roomy = found(&config(dtype, POLICIES[0], 8, 8), 4);
        let mut commands = removals(&tight, 4);
        commands.push(Intervention::IntroduceOrganisms {
            cell: [2, 2],
            count: 4,
            energy: 8.0,
        });
        let report = publish(&mut tight, &commands);
        assert_eq!(report.introductions.len(), 4);
        assert_eq!(report, publish(&mut roomy, &commands));
        assert_eq!(tight.digest(), roomy.digest());
        assert_charges(&tight);
    }
}

#[test]
fn natural_deaths_free_capacity_on_serial_and_parallel_fate_paths() {
    // 1,024 rows reaches phase 8's actual parallel fate threshold. The
    // smallest catalog topology bounds this test's live parameter storage.
    for (count, workers) in [(4, 1), (1_024, 4)] {
        let mut model = config("f32", POLICIES[0], 4, 8).config().clone();
        model.population.initial_count = count;
        model.population.maximum_count = count;
        model.population.initial_energy = 0.0001;
        model.sources.count = 0;
        model.costs.basal_energy_per_second = 1.0;
        let bytes = PARAMETERS * 4;
        model.execution.maximum_logical_genome_bytes = u64::from(count) * bytes;
        model.execution.maximum_allocated_genome_bytes = (u64::from(count) + 1) * bytes;
        let tight = validate(model.clone()).expect("natural turnover configuration");
        model.execution.maximum_logical_genome_bytes += bytes;
        let roomy = validate(model).expect("room for an overlapping genome");
        let commands = [Intervention::IntroduceOrganisms {
            cell: [2, 2],
            count: 1,
            energy: 8.0,
        }];
        let (report, digest) = {
            let mut world = found(&tight, workers);
            let report = publish(&mut world, &commands);
            assert_eq!(report.deaths.len(), count as usize);
            assert!(
                report
                    .deaths
                    .iter()
                    .all(|death| matches!(death.cause, DeathCause::Exhausted(_)))
            );
            assert_eq!(report.introductions.len(), 1);
            assert_charges(&world);
            (report, world.digest())
        };
        // Release the first world's buffers before founding its control.
        let mut control = found(&roomy, 1);
        assert_eq!(report, publish(&mut control, &commands));
        assert_eq!(digest, control.digest());
    }
}

#[test]
fn a_parent_dying_after_its_split_frees_capacity_for_a_later_introduction() {
    let mut model = config("f32", POLICIES[0], 8, 9).config().clone();
    model.population.initial_energy = 4.0;
    model.sources.count = 0;
    model.world.tiny_energy_threshold = 1.0;
    model.reproduction.minimum_child_fraction = 0.89;
    model.reproduction.maximum_child_fraction = 0.9;
    let tight = validate(model.clone()).expect("late parent death configuration");
    model.execution.maximum_logical_genome_bytes += PARAMETERS * 4;
    let roomy = validate(model).expect("room for the extra overlapping genome");
    let commands = [Intervention::IntroduceOrganisms {
        cell: [2, 2],
        count: 1,
        energy: 8.0,
    }];
    let mut world = found(&tight, 1);
    let mut control = found(&roomy, 4);
    let report = publish(&mut world, &commands);
    assert_eq!(report.births.len(), 4);
    assert_eq!(report.deaths.len(), 4);
    assert!(report.deaths.iter().all(|death| {
        matches!(
            death.cause,
            DeathCause::Exhausted(BudgetStage::TinyReservoir)
        )
    }));
    assert_eq!(report.introductions.len(), 1);
    assert_eq!(report.live, 5);
    assert_eq!(report, publish(&mut control, &commands));
    assert_eq!(world.digest(), control.digest());
    assert_charges(&world);
}

fn genome(quota: &mut GenomeQuota, config: &ValidatedConfig, raw: u64) -> Genome {
    let catalog = TopologyCatalog::from_config(config).expect("catalog");
    let limits = TraitLimits::from_config(config).expect("limits");
    let mut affinity = [0.0; 32];
    affinity[0] = 1.0;
    let traits = Traits::new(affinity, [0.0; 33], 1.0, &limits).expect("traits");
    let buffer = quota
        .allocate(&catalog, catalog.default_topology())
        .expect("charged buffer");
    Genome::seal(buffer, GenomeId::new(raw), &catalog, traits, None, &limits)
        .map_err(|unsealed| unsealed.error)
        .expect("sealed genome")
}

#[test]
fn birth_rollback_cannot_consume_an_old_genomes_retirement_credit() {
    for dtype in ["f32", "f16"] {
        let config = config(dtype, POLICIES[0], 4, 8);
        let dtype = WeightDtype::named(dtype).expect("dtype");
        let bytes = PARAMETERS * dtype.bytes();
        let empty = GenomeQuota::new(2 * bytes, 4 * bytes)
            .expect("quota")
            .with_dtype(dtype);
        let mut quota = empty.clone();
        let first = genome(&mut quota, &config, 0);
        let second = genome(&mut quota, &config, 1);
        quota.stage_retirements(&[&first]).expect("known death");
        let before_birth = quota.clone();
        let abandoned = genome(&mut quota, &config, 2);
        quota.retire(abandoned).expect("rollback staged birth");
        assert_eq!(quota, before_birth);
        let catalog = TopologyCatalog::from_config(&config).expect("catalog");
        let buffer = quota
            .allocate(&catalog, catalog.default_topology())
            .expect("retry buffer");
        quota.abandon(buffer).expect("rollback unsealed proposal");
        assert_eq!(quota, before_birth);

        quota
            .stage_retirements(&[&second])
            .expect("later known death");
        let child_a = genome(&mut quota, &config, 3);
        let child_b = genome(&mut quota, &config, 4);
        assert_eq!(quota.allocated_bytes(), 4 * bytes);
        quota
            .retire(second)
            .expect("publish death in reverse order");
        quota.retire(first).expect("publish other death");
        assert_eq!(quota.logical_bytes(), 2 * bytes);
        assert_eq!(quota.allocated_bytes(), 2 * bytes);
        assert_eq!(quota.live(), 2);
        let topology = catalog
            .topology(catalog.default_topology())
            .expect("topology");
        assert_eq!(quota.capacity_for(topology).expect("capacity"), 0);
        quota.retire(child_a).expect("retire replacement");
        quota.retire(child_b).expect("retire replacement");
        assert_eq!(
            quota, empty,
            "publication consumes all retirement metadata once"
        );
    }
}

#[test]
fn invalid_retirement_plans_leave_every_charge_unchanged() {
    let config = config("f32", POLICIES[0], 4, 8);
    let bytes = PARAMETERS * 4;
    let mut quota = GenomeQuota::new(bytes, bytes).expect("quota");
    let old = genome(&mut quota, &config, 0);
    let before = quota.clone();
    assert!(quota.stage_retirements(&[&old, &old]).is_err());
    assert_eq!(quota, before);
    let mut uncharged = GenomeQuota::new(bytes, bytes).expect("quota");
    let empty = uncharged.clone();
    assert!(uncharged.stage_retirements(&[&old]).is_err());
    assert_eq!(uncharged, empty);

    quota.stage_retirements(&[&old]).expect("known death");
    let before = quota.clone();
    assert!(quota.stage_retirements(&[&old]).is_err());
    assert_eq!(quota, before);
    let catalog = TopologyCatalog::from_config(&config).expect("catalog");
    assert!(matches!(
        quota.allocate(&catalog, catalog.default_topology()),
        Err(CoreError::BudgetExhausted {
            budget: ALLOCATED_GENOME_BYTES,
            ..
        })
    ));
    assert_eq!(quota, before, "old physical bytes remain charged");
    quota.retire(old).expect("actual retirement");
    assert_eq!(quota, empty);
}
