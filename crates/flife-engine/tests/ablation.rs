//! FL-041 evidence (plan §15.3, §21.6, H2): the ablation models change
//! exactly the rule they name.
//!
//! - `field-ecology-v1-chemistry-only` evaluates and charges every
//!   controller as `field-ecology-v1` does, and decodes its actions from an
//!   all-zero raw output. The oracle is the plan's decoding (§6.3) of zero:
//!   `σ(0) = 1/2` everywhere, so the emission gate sits exactly at Appendix
//!   A's threshold of 1/2 and never opens, and every birth gives its child
//!   the midpoint share `β = 0.1 + 0.8 / 2 = 0.5` of what remains after the
//!   birth cost.
//! - `field-ecology-v1-fresh-offspring` gives each newborn the genome a
//!   founder with the newborn's identity would have (A.3 items 2–3). The
//!   oracle builds that founder genome directly with `flife_genome::founder`
//!   and compares it bit for bit; nothing of the parent's parameters
//!   survives in it.
//!
//! - `field-ecology-v1-ungated-motion` (plan §5.4) follows the field with
//!   gain 1 instead of the tick's uptake ratio. The oracle is §5.4's first
//!   step from rest, computed here with the platform's `exp`: with no uptake
//!   capacity the baseline's organisms stay put and the variant's move by
//!   exactly that step.
//!
//! - The v1/v2 `frozen-decisions` controls retain each organism's first raw
//!   actions while still evaluating, charging and evolving recurrent state
//!   on its normal cadence. Newborns obtain their own first actions.
//!
//! - The v1/v2 `shuffled-inheritance` controls permute normally mutated
//!   genomes among admitted newborns, preserving the exact genome cohort
//!   and reproductive budgets while breaking parental genome assignment.
//!
//! Each is compared with its baseline from the same founding, so a
//! test that would also pass on the baseline proves nothing: each has a
//! baseline counterpart that must differ.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers: a failure in one is a test failure"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use flife_core::checkpoint::{CheckpointReader, CheckpointWriter};
use flife_core::config::ChemistryConfig;
use flife_core::model::{
    FIELD_ECOLOGY_V1, FIELD_ECOLOGY_V1_CHEMISTRY_ONLY, FIELD_ECOLOGY_V1_CONTACT,
    FIELD_ECOLOGY_V1_FRESH_OFFSPRING, FIELD_ECOLOGY_V1_FROZEN_DECISIONS,
    FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS, FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE,
    FIELD_ECOLOGY_V1_UNGATED_MOTION, FIELD_ECOLOGY_V2, FIELD_ECOLOGY_V2_CHEMISTRY_ONLY,
    FIELD_ECOLOGY_V2_FIXED_CONTROLLER, FIELD_ECOLOGY_V2_FRESH_OFFSPRING,
    FIELD_ECOLOGY_V2_FROZEN_DECISIONS, FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS,
    FIELD_ECOLOGY_V2_SHUFFLED_INHERITANCE,
};
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream};
use flife_core::{FeatureOverride, Flow, RunConfig, ValidatedConfig, validate};
use flife_engine::{
    Advance, Arrangement, ModelVariant, NumericalProfile, Stepped, TickReport,
    WORLD_CHECKPOINT_CHUNKS, World,
};
use flife_genome::{GenomeQuota, TopologyCatalog, TraitLimits, founder, initial_scale};

const PLAN: &str = include_str!("../../../COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md");

/// Appendix A's 32 × 32 test ecology (the FL-013 world tests' values) under
/// `model`, with `extra` replacing `(section, key, value)`.
fn ecology(model: &str, extra: &[(&str, &str, &str)]) -> ValidatedConfig {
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
    ];
    overrides.extend_from_slice(extra);
    for (section, key, value) in overrides {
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
    let model_line = lines
        .iter()
        .position(|line| line.starts_with("model = "))
        .expect("the model key");
    lines[model_line] = format!("model = \"{model}\"");
    ValidatedConfig::from_toml(&lines.join("\n")).expect("a valid configuration")
}

fn found(config: &ValidatedConfig) -> World {
    World::found(
        config,
        Arrangement::FreeList,
        NumericalProfile::reference_f32().expect("profile"),
    )
    .expect("the world founds")
}

fn publish(world: &mut World) -> TickReport {
    match world.step().expect("the tick advances") {
        Stepped::Published(report) => *report,
        Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    }
}

/// Every parameter bit pattern of every live organism, in identity order.
fn genomes(world: &World) -> Vec<(u64, Vec<u32>)> {
    world
        .population()
        .iter()
        .map(|organism| {
            let genome = world.population().genome(organism.id).expect("a genome");
            (
                organism.id.get(),
                genome
                    .parameters()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect(),
            )
        })
        .collect()
}

/// What 240 ticks of a world did: emitters, and each birth's child share
/// `child / (child + parent)` of the committed energies right after it.
struct Course {
    emitters: usize,
    evaluations: usize,
    shares: Vec<f64>,
}

fn course(world: &mut World, ticks: usize) -> Course {
    let mut emitters = 0;
    let mut evaluations = 0;
    let mut shares = Vec::new();
    for _ in 0..ticks {
        let report = publish(world);
        emitters += report.emitted;
        evaluations += report.evaluated;
        for birth in &report.births {
            let child = world.population().get(birth.child).expect("the child");
            let parent = world.population().get(birth.parent).expect("the parent");
            shares.push(child.energy / (child.energy + parent.energy));
        }
    }
    Course {
        emitters,
        evaluations,
        shares,
    }
}

#[test]
fn the_model_key_names_each_variant_and_refuses_others() {
    for (name, variant) in [
        (FIELD_ECOLOGY_V1, ModelVariant::Baseline),
        (FIELD_ECOLOGY_V1_CHEMISTRY_ONLY, ModelVariant::ChemistryOnly),
        (
            FIELD_ECOLOGY_V1_FRESH_OFFSPRING,
            ModelVariant::FreshOffspring,
        ),
        (
            FIELD_ECOLOGY_V1_FROZEN_DECISIONS,
            ModelVariant::FrozenDecisions,
        ),
        (
            FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE,
            ModelVariant::ShuffledInheritance,
        ),
        (
            FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS,
            ModelVariant::ShuffledDecisions,
        ),
        (FIELD_ECOLOGY_V1_UNGATED_MOTION, ModelVariant::UngatedMotion),
        (FIELD_ECOLOGY_V2, ModelVariant::V2),
        (
            FIELD_ECOLOGY_V2_CHEMISTRY_ONLY,
            ModelVariant::V2ChemistryOnly,
        ),
        (
            FIELD_ECOLOGY_V2_FRESH_OFFSPRING,
            ModelVariant::V2FreshOffspring,
        ),
        (
            FIELD_ECOLOGY_V2_FIXED_CONTROLLER,
            ModelVariant::V2FixedController,
        ),
        (
            FIELD_ECOLOGY_V2_FROZEN_DECISIONS,
            ModelVariant::V2FrozenDecisions,
        ),
        (
            FIELD_ECOLOGY_V2_SHUFFLED_INHERITANCE,
            ModelVariant::V2ShuffledInheritance,
        ),
        (
            FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS,
            ModelVariant::V2ShuffledDecisions,
        ),
    ] {
        assert_eq!(ModelVariant::of(name), Ok(variant));
        // Each validates under its registered name.
        let config = ecology(name, &[]);
        assert_eq!(config.config().model, name);
    }
    assert!(ModelVariant::of("field-ecology-v99").is_err());
    let text = PLAN.replace(
        "model = \"field-ecology-v1\"",
        "model = \"field-ecology-v1-shuffled\"",
    );
    let appendix = text.find("## Appendix A").map_or("", |at| &text[at..]);
    let start = appendix.find("```toml\n").map_or(0, |at| at + 8);
    let length = appendix[start..].find("```").unwrap_or(0);
    assert!(
        ValidatedConfig::from_toml(&appendix[start..start + length]).is_err(),
        "an unregistered model is refused"
    );
}

#[test]
fn a_chemistry_only_world_pays_the_same_evaluations_and_decides_from_zero() {
    let mut baseline = found(&ecology(FIELD_ECOLOGY_V1, &[]));
    let mut ablated = found(&ecology(FIELD_ECOLOGY_V1_CHEMISTRY_ONLY, &[]));
    // One founding: the model name changes no founder.
    assert_eq!(genomes(&baseline), genomes(&ablated));

    // The first tick starts from identical state, and decisions act only
    // after the costs: every controller is evaluated and charged, every
    // sensor and every motion paid, exactly as in the baseline.
    let first = publish(&mut baseline);
    let other = publish(&mut ablated);
    assert_eq!(first.evaluated, other.evaluated);
    assert!(first.evaluated > 0);
    for flow in [
        Flow::ControllerCost,
        Flow::SensorCost,
        Flow::MotionCost,
        Flow::Maintenance,
    ] {
        assert_eq!(
            first.closure.flow(flow).to_bits(),
            other.closure.flow(flow).to_bits(),
            "{flow:?}"
        );
    }
    assert!(first.closure.flow(Flow::ControllerCost) > 0.0);

    let baseline = course(&mut baseline, 239);
    let ablated = course(&mut ablated, 239);
    // σ(0) = 1/2 is not above Appendix A's gate threshold of 1/2.
    assert_eq!(ablated.emitters + other.emitted, 0);
    assert!(baseline.emitters + first.emitted > 0, "the baseline emits");
    assert!(ablated.evaluations > 0);
    // Every birth splits at β = 0.1 + 0.8 σ(0) = 1/2 (rounded split, so
    // within a relative 1e-12); the baseline's controllers choose others.
    assert!(ablated.shares.len() >= 5, "{} births", ablated.shares.len());
    for share in &ablated.shares {
        assert!((share - 0.5).abs() < 1.0e-12, "share {share}");
    }
    assert!(baseline.shares.len() >= 5);
    assert!(
        baseline
            .shares
            .iter()
            .any(|share| (share - 0.5).abs() > 1.0e-3),
        "the baseline's shares vary"
    );
}

#[test]
fn a_fresh_offspring_child_holds_the_founder_genome_of_its_own_identity() {
    for (model, fresh) in [
        (FIELD_ECOLOGY_V1_FRESH_OFFSPRING, true),
        (FIELD_ECOLOGY_V1, false),
    ] {
        let config = ecology(model, &[]);
        let mut world = found(&config);
        let rng = SemanticRng::from_config(&config).expect("rng");
        let catalog = TopologyCatalog::from_config(&config).expect("catalog");
        let limits = TraitLimits::from_config(&config).expect("limits");
        let mut quota = GenomeQuota::from_config(&config).expect("quota");
        let mut checked = 0;
        let mut identical_to_parent = 0_u64;
        let mut compared = 0_u64;
        for _ in 0..240 {
            let report = publish(&mut world);
            for birth in &report.births {
                let child = world
                    .population()
                    .genome(birth.child)
                    .expect("the child's genome");
                let oracle = founder(
                    &rng,
                    birth.child,
                    birth.genome,
                    &catalog,
                    &mut quota,
                    &limits,
                    initial_scale(&config),
                )
                .expect("the founder genome");
                let same = child.topology() == oracle.topology()
                    && child
                        .parameters()
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(oracle.parameters().iter().map(|v| v.to_bits()))
                    && child.traits() == oracle.traits();
                assert_eq!(
                    same, fresh,
                    "{model}: child {} against its founder genome",
                    birth.child
                );
                if fresh {
                    assert_eq!(
                        (
                            birth.record.perturbed,
                            birth.record.replaced,
                            birth.record.topology
                        ),
                        (0, 0, None)
                    );
                }
                // A genome never changes, so the parent's, read after the
                // tick, is the one the child was made from.
                let parent = world.population().genome(birth.parent).expect("the parent");
                if parent.topology() == child.topology() {
                    compared += u64::try_from(parent.parameters().len()).expect("a count");
                    identical_to_parent += u64::try_from(
                        parent
                            .parameters()
                            .bits()
                            .zip(child.parameters().bits())
                            .filter(|(a, b)| a == b)
                            .count(),
                    )
                    .expect("a count");
                }
                checked += 1;
            }
        }
        assert!(checked >= 5, "{model}: {checked} births");
        // Inherited children copy all but a few parameters; fresh children
        // share little more than the founders' zero biases with their
        // parents.
        if fresh {
            assert!(
                identical_to_parent * 4 < compared,
                "{identical_to_parent} of {compared} identical"
            );
        } else {
            assert!(
                identical_to_parent * 10 > compared * 9,
                "{identical_to_parent} of {compared} identical"
            );
        }
    }
}

/// Small action-shuffle assays keep all other rules matched. The v2 case
/// includes recurrent differentiation and the wider motor action layout.
fn decision_shuffle_config(model: &str, founders: u32, dtype: &str, recurrent: bool) -> RunConfig {
    let v2 = model.starts_with("field-ecology-v2");
    let tail = if v2 {
        r#"
[v2]
profile = "minimal"

[v2.differentiation]
enabled = true
state_width = 4
state_inheritance = "asymmetric-stem-v1"

[v2.motor]
enabled = true
"#
    } else {
        ""
    };
    let mut cfg = RunConfig::from_toml(&ecology_toml(model, &[], tail)).expect("assay parses");
    cfg.population.initial_count = founders;
    cfg.population.maximum_count = 64;
    cfg.population.initial_energy = 100.0;
    cfg.population.capacity_policy = "refuse-excess-births-v1".to_owned();
    cfg.controller.hidden_widths = vec![8];
    cfg.controller.evaluation_interval_ticks = 4;
    cfg.controller.canonical_weight_dtype = dtype.to_owned();
    cfg.architecture_mutation.enabled = false;
    cfg.emission.maximum_fractional_rate_per_second = 0.0;
    cfg.reproduction.maximum_attempt_rate_per_second = 0.0;
    cfg.execution.cpu_workers = 1;
    if recurrent && !v2 {
        cfg.controller.family = "independent-recurrent-mlp-v1".to_owned();
        cfg.controller.recurrent_state_width = Some(4);
        cfg.architecture_mutation.catalog = "recurrent-104-36-catalog-v1".to_owned();
    }
    cfg
}

fn shuffle_action_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Use upstream Philox's full block and spell out the exact integer choice,
/// independently of the engine's word-0 and choose helpers.
fn shuffled_decision_donors(
    config: &ValidatedConfig,
    cohort: &[flife_core::ids::OrganismId],
    from: flife_core::Tick,
) -> Vec<usize> {
    let rng = SemanticRng::from_config(config).expect("rng");
    let lane = Lane::new(0, LaneKind::DecisionShuffle, 0).expect("decision shuffle lane");
    let mut donors: Vec<_> = (0..cohort.len()).collect();
    for i in (1..donors.len()).rev() {
        let word = rng.block_via_fnp(Address {
            stream: Stream::Controls,
            entity: cohort[i].get(),
            ordinal: from.get(),
            lane,
            draw: 0,
        })[0];
        let upper = u128::try_from(i).expect("prefix fits");
        let j = usize::try_from((u128::from(word >> 12) * upper) >> 52).expect("donor fits");
        donors.swap(i, j);
    }
    donors
}

fn publish_decision_commands(
    world: &mut World,
    commands: &[flife_engine::Intervention],
) -> TickReport {
    match world.step_with(commands).expect("the tick advances") {
        Stepped::Published(report) => *report,
        Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    }
}

/// The ordinary world's first evaluation is an independent oracle for each
/// complete action vector and each organism's new recurrent state. Include
/// sparse identities so physical/cohort indices cannot replace stable IDs.
#[test]
fn shuffled_decisions_preserve_action_cohorts_and_own_recurrent_state() {
    for (base_model, shuffled_model, dtype, recurrent) in [
        (
            FIELD_ECOLOGY_V1,
            FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS,
            "f32",
            false,
        ),
        (
            FIELD_ECOLOGY_V1,
            FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS,
            "f16",
            true,
        ),
        (
            FIELD_ECOLOGY_V2,
            FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS,
            "f32",
            true,
        ),
    ] {
        for (founders, remove_middle) in [(0, false), (1, false), (8, false), (8, true)] {
            let mut cfg = decision_shuffle_config(base_model, founders, dtype, recurrent);
            let base_cfg = validate(cfg.clone()).expect("baseline");
            cfg.model = shuffled_model.to_owned();
            let shuffled_cfg = validate(cfg).expect("shuffled control");
            assert_ne!(base_cfg.config_hash(), shuffled_cfg.config_hash());
            let mut baseline = found(&base_cfg);
            let mut shuffled = found(&shuffled_cfg);
            assert_eq!(genomes(&baseline), genomes(&shuffled));
            let watched = shuffled
                .population()
                .iter()
                .next()
                .map(|organism| organism.id);
            baseline.watch(watched);
            shuffled.watch(watched);
            let commands = if remove_middle {
                let removed = shuffled.population().iter().nth(3).expect("middle founder");
                vec![flife_engine::Intervention::RemoveOrganisms {
                    center: removed.position,
                    radius: 1e-6,
                    disposition: flife_engine::Disposition::Recycle,
                }]
            } else {
                Vec::new()
            };
            let normal = publish_decision_commands(&mut baseline, &commands);
            let permuted = publish_decision_commands(&mut shuffled, &commands);
            assert!(normal.births.is_empty() && permuted.births.is_empty());
            assert_eq!(normal.deaths.len(), usize::from(remove_middle));
            assert_eq!(permuted.deaths, normal.deaths);
            let originals: Vec<_> = baseline.population().iter().collect();
            let cohort: Vec<_> = originals.iter().map(|organism| organism.id).collect();
            assert_eq!(normal.evaluated, cohort.len());
            assert_eq!(permuted.evaluated, normal.evaluated);
            assert_eq!(genomes(&baseline), genomes(&shuffled));
            for flow in [Flow::ControllerCost, Flow::SensorCost, Flow::Maintenance] {
                assert_eq!(
                    permuted.closure.flow(flow).to_bits(),
                    normal.closure.flow(flow).to_bits(),
                    "{shuffled_model}/{dtype}: {flow:?}"
                );
            }
            if !cohort.is_empty() {
                assert!(permuted.closure.flow(Flow::ControllerCost) > 0.0);
            }
            let donors = shuffled_decision_donors(&shuffled_cfg, &cohort, normal.from);
            let mut expected_multiset = Vec::new();
            let mut actual_multiset = Vec::new();
            let mut changed_actions = 0;
            let mut different_donor_states = 0;
            for (i, own) in originals.iter().enumerate() {
                let donor = &originals[donors[i]];
                let actual = shuffled
                    .population()
                    .get(own.id)
                    .expect("recipient survives");
                let own_actions = shuffle_action_bits(own.held.outputs().expect("own actions"));
                let donor_actions =
                    shuffle_action_bits(donor.held.outputs().expect("donor actions"));
                let actual_actions =
                    shuffle_action_bits(actual.held.outputs().expect("selected actions"));
                assert_eq!(
                    actual_actions, donor_actions,
                    "{shuffled_model}/{dtype}: exact donor for {}",
                    own.id
                );
                assert_eq!(
                    shuffle_action_bits(actual.held.recurrent_state()),
                    shuffle_action_bits(own.held.recurrent_state()),
                    "recurrent physiology belongs to the recipient"
                );
                assert_eq!(actual.held.evaluated_at(), own.held.evaluated_at());
                assert_eq!(actual.held.evaluated_at(), Some(normal.tick));
                if recurrent {
                    assert_eq!(actual.held.recurrent_state().len(), 4);
                }
                if cohort.len() > 1 {
                    assert_ne!(donors[i], i, "a multi-organism cohort has no self-donor");
                }
                changed_actions += usize::from(actual_actions != own_actions);
                different_donor_states += usize::from(
                    shuffle_action_bits(own.held.recurrent_state())
                        != shuffle_action_bits(donor.held.recurrent_state()),
                );
                expected_multiset.push(own_actions);
                actual_multiset.push(actual_actions);
            }
            expected_multiset.sort();
            actual_multiset.sort();
            assert_eq!(
                actual_multiset, expected_multiset,
                "no output is copied or lost"
            );
            if cohort.len() > 1 {
                assert!(
                    changed_actions > 0,
                    "the baseline assignment must fail this oracle"
                );
                if recurrent {
                    assert!(
                        different_donor_states > 0,
                        "the fixture must distinguish own state from donor state"
                    );
                }
            } else {
                assert_eq!(changed_actions, 0, "empty/singleton cohorts are unchanged");
            }
            if let Some(watched) = watched {
                let before = shuffled.digest();
                let snapshot = shuffled
                    .organism_snapshot(watched)
                    .expect("shuffled actions remain inspectable")
                    .expect("watched founder");
                let own = baseline
                    .organism_snapshot(watched)
                    .expect("own trace")
                    .expect("own founder");
                let donor = baseline
                    .organism_snapshot(cohort[donors[0]])
                    .expect("donor actions")
                    .expect("donor founder");
                assert_eq!(
                    snapshot
                        .sensed
                        .as_ref()
                        .expect("own sensors")
                        .observation
                        .gradients,
                    own.sensed
                        .as_ref()
                        .expect("baseline sensors")
                        .observation
                        .gradients,
                    "gradients stay local"
                );
                assert_eq!(
                    snapshot
                        .activations
                        .as_ref()
                        .expect("own activations")
                        .hidden,
                    own.activations
                        .as_ref()
                        .expect("baseline activations")
                        .hidden,
                    "the trace is the recipient's actual computation"
                );
                assert_eq!(
                    snapshot.decoded, donor.decoded,
                    "inspection shows selected actions"
                );
                assert_eq!(shuffled.digest(), before, "inspection is read-only");
            }
        }
    }
}

/// Holding the permuted raw outputs is not enough: phase 7 must consume
/// their decoded actions. With emission disabled, v1's pre-split budgets
/// are matched, so each recipient must choose its donor's child share.
#[test]
fn shuffled_decisions_apply_the_donor_actions_to_reproduction() {
    let mut cfg = decision_shuffle_config(FIELD_ECOLOGY_V1, 8, "f32", false);
    cfg.reproduction.maximum_attempt_rate_per_second = 1_000_000.0;
    cfg.reproduction.cooldown_seconds = 0.0;
    let base_cfg = validate(cfg.clone()).expect("baseline");
    cfg.model = FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS.to_owned();
    let shuffled_cfg = validate(cfg).expect("shuffled");
    let mut baseline = found(&base_cfg);
    let mut shuffled = found(&shuffled_cfg);
    let cohort: Vec<_> = baseline.population().ids().collect();
    let normal = publish(&mut baseline);
    let permuted = publish(&mut shuffled);
    assert_eq!(normal.births.len(), cohort.len());
    assert_eq!(permuted.births.len(), cohort.len());
    assert!(normal.deaths.is_empty() && permuted.deaths.is_empty());
    let shares = |world: &World, report: &TickReport| -> BTreeMap<_, _> {
        report
            .births
            .iter()
            .map(|birth| {
                let child = world.population().get(birth.child).expect("child");
                let parent = world.population().get(birth.parent).expect("parent");
                (birth.parent, child.energy / (child.energy + parent.energy))
            })
            .collect()
    };
    let normal_shares = shares(&baseline, &normal);
    let selected_shares = shares(&shuffled, &permuted);
    let donors = shuffled_decision_donors(&shuffled_cfg, &cohort, normal.from);
    let mut changed = 0;
    for (i, id) in cohort.iter().enumerate() {
        let actual = selected_shares[id];
        let expected = normal_shares[&cohort[donors[i]]];
        assert!((actual - expected).abs() < 1e-12, "donor share for {id}");
        changed += usize::from((actual - normal_shares[id]).abs() > 1e-6);
    }
    assert!(changed > 0, "unchanged decoded decisions must fail");
}

/// Due cohorts are selected at normal cadence; a newborn still forces its
/// first evaluation. All held actions and own state survive cancellation,
/// storage rearrangement, worker changes and checkpoint continuation.
#[test]
fn shuffled_decisions_preserve_cadence_and_replay_with_newborns() {
    for (model, dtype) in [
        (FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS, "f16"),
        (FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS, "f32"),
    ] {
        let mut cfg = decision_shuffle_config(model, 8, dtype, true);
        cfg.reproduction.maximum_attempt_rate_per_second = 1_000_000.0;
        cfg.reproduction.cooldown_seconds = 0.125;
        let cfg = validate(cfg).expect("recurrent shuffled control");
        let profile = NumericalProfile::reference_f32().expect("profile");
        let mut world = World::found(&cfg, Arrangement::FreeList, profile).expect("free list");
        let mut compact = World::found(&cfg, Arrangement::Compact, profile).expect("compact");
        compact
            .set_cpu_workers(NonZeroUsize::new(4).expect("four"))
            .expect("workers");
        let watched = world.population().ids().next().expect("founder");
        world.watch(Some(watched));
        let mut resumed = None;
        let mut births = 0;
        let mut forced_newborns = 0;
        let mut held_ticks = 0;
        let mut changed_due_actions = 0;
        for tick in 1..=40_u64 {
            let mut previous: BTreeMap<_, _> =
                world.population().iter().map(|o| (o.id, o)).collect();
            let commands = if tick == 9 {
                let removed = world.population().iter().nth(3).expect("middle founder");
                previous.remove(&removed.id);
                vec![flife_engine::Intervention::RemoveOrganisms {
                    center: removed.position,
                    radius: 1e-6,
                    disposition: flife_engine::Disposition::Recycle,
                }]
            } else {
                Vec::new()
            };
            let expected_evaluations = previous
                .values()
                .filter(|o| !o.held.is_valid() || u64::from(o.phase) == tick % 4)
                .count();
            let prepared = if tick == 17 {
                let before = world.digest();
                let Advance::Ready(candidate) = world
                    .advance_with(&commands)
                    .expect("prepare shuffled birth cohort")
                else {
                    panic!("unexpected pause");
                };
                let report = candidate.report().clone();
                candidate.cancel();
                assert_eq!(
                    world.digest(),
                    before,
                    "cancel preserves actions and recurrent state"
                );
                Some(report)
            } else {
                None
            };
            let report = publish_decision_commands(&mut world, &commands);
            if let Some(prepared) = prepared {
                assert_eq!(report, prepared, "retry has the same semantic shuffle");
            }
            assert_eq!(report.evaluated, expected_evaluations);
            assert_eq!(report, publish_decision_commands(&mut compact, &commands));
            assert_eq!(
                world.digest(),
                compact.digest(),
                "layout/workers at tick {tick}"
            );
            if let Some(restored) = resumed.as_mut() {
                assert_eq!(report, publish_decision_commands(restored, &commands));
                assert_eq!(
                    world.digest(),
                    restored.digest(),
                    "checkpoint at tick {tick}"
                );
            }
            if tick == 9 {
                assert_eq!(report.deaths.len(), 1, "create a real storage hole");
            }
            for birth in &report.births {
                births += 1;
                let child = world.population().get(birth.child).expect("child");
                assert_eq!(child.held.outputs(), None, "actions are not inherited");
                assert_eq!(
                    child.held.evaluated_at(),
                    None,
                    "first evaluation remains due"
                );
            }
            for organism in world.population().iter() {
                let Some(before) = previous.get(&organism.id) else {
                    continue;
                };
                let due = !before.held.is_valid() || u64::from(before.phase) == tick % 4;
                if due {
                    assert_eq!(organism.held.evaluated_at().map(|at| at.get()), Some(tick));
                    assert_eq!(organism.held.recurrent_state().len(), 4);
                    if let Some(old) = before.held.outputs() {
                        changed_due_actions += usize::from(
                            shuffle_action_bits(old)
                                != shuffle_action_bits(
                                    organism.held.outputs().expect("new actions"),
                                ),
                        );
                    } else if organism.parent.is_some() && u64::from(organism.phase) != tick % 4 {
                        forced_newborns += 1;
                    }
                } else {
                    assert_eq!(
                        organism.held, before.held,
                        "off-phase actions/state stay held"
                    );
                    held_ticks += 1;
                }
            }
            if let Some(snapshot) = world
                .organism_snapshot(watched)
                .expect("own recurrent trace")
            {
                assert_eq!(
                    snapshot.activations.as_ref().map(|trace| trace.tick),
                    snapshot.organism.held.evaluated_at()
                );
            }
            if tick == 17 {
                assert!(
                    report.births.len() > 1,
                    "checkpoint a newborn cohort before evaluation"
                );
                let mut writer = CheckpointWriter::new(model);
                world
                    .write_checkpoint(&mut writer)
                    .expect("write checkpoint");
                let bytes = writer.finish().expect("finish checkpoint");
                let reader =
                    CheckpointReader::parse(&bytes, &WORLD_CHECKPOINT_CHUNKS).expect("parse");
                let restored = World::read_checkpoint(&reader, profile).expect("restore");
                assert_eq!(restored.config().config().model, model);
                assert_eq!(restored.digest(), world.digest());
                resumed = Some(restored);
            }
        }
        assert!(
            births > 0 && forced_newborns > 0,
            "exercise off-phase newborns"
        );
        assert!(
            held_ticks > 0 && changed_due_actions > 0,
            "preserve the configured cadence"
        );
    }
}

/// §5.4's step from rest, from the plan with the platform's `exp`: the
/// response `gain Σ_k χ_k ∇_k` clamped radially to the maximum
/// acceleration, times the drag integral `(1 − e^(−γΔt)) / γ`, clamped
/// radially to the maximum speed.
fn step_from_rest(
    gain: f64,
    response: &[f64],
    gradients: &[[f64; 2]],
    seconds: f64,
    chemistry: &ChemistryConfig,
) -> [f64; 2] {
    let clamp = |v: [f64; 2], limit: f64| {
        let norm = v[0].hypot(v[1]);
        if norm > limit {
            [v[0] * limit / norm, v[1] * limit / norm]
        } else {
            v
        }
    };
    assert_eq!(response.len(), gradients.len());
    let mut sum = [0.0_f64; 2];
    for (chi, gradient) in response.iter().zip(gradients) {
        sum[0] += chi * gradient[0];
        sum[1] += chi * gradient[1];
    }
    let force = clamp(
        [gain * sum[0], gain * sum[1]],
        chemistry.maximum_acceleration,
    );
    let gamma = chemistry.drag_per_second;
    let coefficient = if gamma == 0.0 {
        seconds
    } else {
        -(-gamma * seconds).exp_m1() / gamma
    };
    clamp(
        [coefficient * force[0], coefficient * force[1]],
        chemistry.maximum_speed,
    )
}

#[test]
fn an_ungated_motion_world_moves_an_organism_that_absorbed_nothing() {
    // No uptake capacity: no organism absorbs anything, so the baseline's
    // g_u is zero for all of them.
    let starved = [("chemistry", "uptake_capacity_per_second", "0.0")];
    let mut moved = 0;
    for (model, gated) in [
        (FIELD_ECOLOGY_V1, true),
        (FIELD_ECOLOGY_V1_UNGATED_MOTION, false),
    ] {
        let config = ecology(model, &starved);
        let chemistry = &config.config().chemistry;
        let world_config = &config.config().world;
        let seconds =
            f64::from(world_config.tick_numerator) / f64::from(world_config.tick_denominator);
        let ids: Vec<_> = found(&config).population().ids().take(12).collect();
        for id in ids {
            let mut world = found(&config);
            let from = world.population().get(id).expect("a founder");
            assert_eq!(from.velocity, [0.0, 0.0], "founders start at rest");
            world.watch(Some(id));
            publish(&mut world);
            let snapshot = world
                .organism_snapshot(id)
                .expect("inspects")
                .expect("lives");
            let sensed = snapshot.sensed.as_ref().expect("recorded");
            let step = snapshot.transactions.last().expect("a watched step");
            assert_eq!(sensed.tick, step.tick);
            assert_eq!(step.uptake.absorbed.to_bits(), 0.0_f64.to_bits());
            let motion = step.motion.expect("it was alive to move");
            let oracle = step_from_rest(
                if gated { 0.0 } else { 1.0 },
                snapshot.traits.motion_response(),
                &sensed.observation.gradients,
                seconds,
                chemistry,
            );
            if gated {
                assert_eq!(motion.proposed, [0.0, 0.0], "{model}: {id} stays put");
                assert_eq!(snapshot.organism.position, from.position);
                assert_eq!(motion.cost.requested.to_bits(), 0.0_f64.to_bits());
            } else {
                for axis in 0..2 {
                    let tolerance = 1e-12 * oracle[axis].abs().max(1e-300);
                    assert!(
                        (motion.proposed[axis] - oracle[axis]).abs() <= tolerance,
                        "{model}: {id} proposed {:?}, the oracle {oracle:?}",
                        motion.proposed
                    );
                }
                if oracle != [0.0, 0.0] {
                    moved += 1;
                    assert!(motion.cost.paid > 0.0, "{id} paid for its motion");
                    assert_ne!(snapshot.organism.position, from.position);
                }
            }
        }
    }
    assert!(moved >= 10, "only {moved} of 12 starved organisms moved");
}

/// A settle backend whose every stage fails, counting the calls that reach
/// it.
#[derive(Debug, Default)]
struct Refusing {
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Refusing {
    fn refuse(&self) -> Result<(), flife_core::CoreError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Err(flife_core::CoreError::MissingCapability {
            capability: "a test backend's settle".into(),
        })
    }
}

impl flife_field::settle::SettleBackend for Refusing {
    fn describe(&self) -> String {
        "refusing".into()
    }
    fn chemistry(
        &mut self,
        _: &flife_field::FieldState,
        _: &flife_field::settle::ChemistryConstants,
        _: &[flife_field::settle::ChemistryOrganism],
        _: &[flife_field::settle::ChemistryPacket],
        _: &mut Vec<flife_field::settle::ChemistryOutcome>,
    ) -> Result<(), flife_core::CoreError> {
        self.refuse()
    }
    fn motion(
        &mut self,
        _: &flife_field::settle::MotionConstants,
        _: &[flife_field::settle::MotionOrganism],
        _: &mut Vec<flife_field::settle::MotionOutcome>,
    ) -> Result<(), flife_core::CoreError> {
        self.refuse()
    }
    fn emission(
        &mut self,
        _: &flife_field::FieldGrid,
        _: f64,
        _: &[flife_field::settle::EmissionOrganism],
        _: &mut Vec<flife_field::settle::EmissionOutcome>,
    ) -> Result<(), flife_core::CoreError> {
        self.refuse()
    }
    fn proposal(
        &mut self,
        _: &flife_field::settle::ProposalConstants,
        _: &[flife_field::settle::ProposalOrganism],
        _: &mut Vec<flife_field::settle::ProposalOutcome>,
    ) -> Result<(), flife_core::CoreError> {
        self.refuse()
    }
    fn mutation(
        &mut self,
        _: &flife_field::settle::MutationConstants,
        _: &[flife_field::settle::MutationBirth],
        _: flife_field::settle::MutationValues<'_>,
        _: &mut Vec<flife_field::settle::MutationCounts>,
    ) -> Result<(), flife_core::CoreError> {
        self.refuse()
    }
}

#[test]
fn a_settle_backend_never_settles_an_ungated_motion_tick() {
    // The port's motion scales by the uptake ratio and the host does not
    // recompute its velocities, so the variant must never reach it: the
    // first tick is refused before any dispatch, runs on the reference, and
    // the backend is dropped. The baseline's backend is called.
    for (model, ungated) in [
        (FIELD_ECOLOGY_V1_UNGATED_MOTION, true),
        (FIELD_ECOLOGY_V1, false),
    ] {
        let config = ecology(model, &[]);
        let mut reference = found(&config);
        let mut served = found(&config);
        let backend = Refusing::default();
        let calls = std::sync::Arc::clone(&backend.calls);
        served.set_settle_backend(Some(Box::new(backend)));
        for _ in 0..24 {
            publish(&mut reference);
            publish(&mut served);
        }
        assert_eq!(served.digest(), reference.digest(), "{model}");
        let report = served.settle_report();
        assert_eq!((report.ticks, report.reference_ticks), (0, 1), "{model}");
        let failure = report.failure.as_deref().expect("the backend was dropped");
        let calls = calls.load(std::sync::atomic::Ordering::SeqCst);
        if ungated {
            assert_eq!(calls, 0, "no stage reached the backend");
            assert!(
                failure.contains(FIELD_ECOLOGY_V1_UNGATED_MOTION),
                "{failure}"
            );
        } else {
            assert_eq!(calls, 1, "the baseline's chemistry reached it");
        }
    }
}

/// Build TOML text for `ecology` with optional appended sections (e.g. `[contact]`).
fn ecology_toml(model: &str, extra: &[(&str, &str, &str)], append: &str) -> String {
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
    ];
    overrides.extend_from_slice(extra);
    for (section, key, value) in overrides {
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
    let model_line = lines
        .iter()
        .position(|line| line.starts_with("model = "))
        .expect("the model key");
    lines[model_line] = format!("model = \"{model}\"");
    let mut text = lines.join("\n");
    if !append.is_empty() {
        text.push('\n');
        text.push_str(append);
    }
    text
}

/// V2-01 E2E: `field-ecology-v2 --v1-compat` matches `field-ecology-v1` bit
/// for bit over 256 ticks on `64×64`, and `field-ecology-v2` with `[contact]`
/// plus `--v1-compat` matches `field-ecology-v1-contact` bit for bit over 256
/// ticks on `64×64`.
#[test]
fn e2e_v2_disable_all_matches_v1_and_v1_contact_bit_for_bit() {
    let grid64 = [
        ("world", "width", "64.0"),
        ("world", "height", "64.0"),
        ("world", "grid_width", "64"),
        ("world", "grid_height", "64"),
        ("population", "initial_count", "64"),
        ("sources", "power_per_source", "240.0"),
    ];

    // 1. Pure-field v1 vs v2 --v1-compat.
    let v1_cfg =
        ValidatedConfig::from_toml(&ecology_toml(FIELD_ECOLOGY_V1, &grid64, "")).expect("v1");
    let v2_cfg = ValidatedConfig::from_toml_with_overrides(
        &ecology_toml(FIELD_ECOLOGY_V2, &grid64, ""),
        &[FeatureOverride::V1Compat],
    )
    .expect("v2 compat");
    assert!(v2_cfg.inv08_pure_field());
    assert_eq!(v2_cfg.v2_feature_bitmask(), 0);
    let mut w_v1 = found(&v1_cfg);
    let mut w_v2 = found(&v2_cfg);
    assert_eq!(w_v1.digest(), w_v2.digest(), "tick 0 pure-field parity");
    let mut births = 0usize;
    let mut emitted = 0usize;
    for tick in 1..=256 {
        let r1 = publish(&mut w_v1);
        let r2 = publish(&mut w_v2);
        births += r1.births.len();
        emitted += r1.emitted;
        assert_eq!(
            r1.births.len(),
            r2.births.len(),
            "birth count parity at tick {tick}"
        );
        assert_eq!(
            w_v1.digest(),
            w_v2.digest(),
            "pure-field WorldDigest parity at tick {tick}"
        );
    }
    assert!(births > 0, "expected births over 256 ticks");
    assert!(emitted > 0, "expected emissions over 256 ticks");

    // 2. Contact v1-contact vs v2 + [contact] --v1-compat.
    let contact =
        "\n[contact]\ndiameter = 0.25\nstiffness = 0.5\nadhesion = 0.25\nadhesion_range = 2.0\n";
    let v1c_cfg =
        ValidatedConfig::from_toml(&ecology_toml(FIELD_ECOLOGY_V1_CONTACT, &grid64, contact))
            .expect("v1-contact");
    let v2c_cfg = ValidatedConfig::from_toml_with_overrides(
        &ecology_toml(FIELD_ECOLOGY_V2, &grid64, contact),
        &[FeatureOverride::V1Compat],
    )
    .expect("v2-contact compat");
    assert!(!v2c_cfg.inv08_pure_field());
    assert_eq!(v2c_cfg.v2_feature_bitmask(), 0);
    let mut w_v1c = found(&v1c_cfg);
    let mut w_v2c = found(&v2c_cfg);
    assert_eq!(w_v1c.digest(), w_v2c.digest(), "tick 0 contact parity");
    for tick in 1..=256 {
        let _ = publish(&mut w_v1c);
        let _ = publish(&mut w_v2c);
        assert_eq!(
            w_v1c.digest(),
            w_v2c.digest(),
            "contact WorldDigest parity at tick {tick}"
        );
    }
}

/// V2-01 evidence for `field-ecology-v2-chemistry-only` and
/// `field-ecology-v2-fresh-offspring` (cited in `flife-core::registry`).
#[test]
fn v2_chemistry_only_and_fresh_offspring_controls() {
    let base_cfg = ValidatedConfig::from_toml_with_overrides(
        &ecology_toml(FIELD_ECOLOGY_V2, &[], ""),
        &[FeatureOverride::V1Compat],
    )
    .expect("v2 base");
    let chem_cfg = ValidatedConfig::from_toml_with_overrides(
        &ecology_toml(FIELD_ECOLOGY_V2_CHEMISTRY_ONLY, &[], ""),
        &[FeatureOverride::V1Compat],
    )
    .expect("v2 chemistry-only");
    let mut baseline = found(&base_cfg);
    let mut ablated = found(&chem_cfg);
    assert_eq!(genomes(&baseline), genomes(&ablated));

    let first = publish(&mut baseline);
    let other = publish(&mut ablated);
    assert_eq!(first.evaluated, other.evaluated);
    assert!(first.evaluated > 0);
    for flow in [
        Flow::ControllerCost,
        Flow::SensorCost,
        Flow::MotionCost,
        Flow::Maintenance,
    ] {
        assert_eq!(
            first.closure.flow(flow).to_bits(),
            other.closure.flow(flow).to_bits(),
            "{flow:?}"
        );
    }
    let baseline_course = course(&mut baseline, 239);
    let ablated_course = course(&mut ablated, 239);
    assert_eq!(ablated_course.emitters + other.emitted, 0);
    assert!(baseline_course.emitters + first.emitted > 0);
    assert!(ablated_course.shares.len() >= 5);
    for share in &ablated_course.shares {
        assert!((share - 0.5).abs() < 1.0e-12, "share {share}");
    }

    // Fresh offspring draws each child's genome as a founder at its own identity.
    let fresh_cfg = ValidatedConfig::from_toml_with_overrides(
        &ecology_toml(FIELD_ECOLOGY_V2_FRESH_OFFSPRING, &[], ""),
        &[FeatureOverride::V1Compat],
    )
    .expect("v2 fresh-offspring");
    let mut fresh_world = found(&fresh_cfg);
    let rng = SemanticRng::from_config(&fresh_cfg).expect("rng");
    let catalog = TopologyCatalog::from_config(&fresh_cfg).expect("catalog");
    let limits = TraitLimits::from_config(&fresh_cfg).expect("limits");
    let mut quota = GenomeQuota::from_config(&fresh_cfg).expect("quota");
    let scale = initial_scale(&fresh_cfg);
    let mut checked_births = 0usize;
    for _ in 0..240 {
        let report = publish(&mut fresh_world);
        for birth in &report.births {
            let child_genome = fresh_world
                .population()
                .genome(birth.child)
                .expect("child genome");
            let expected = founder(
                &rng,
                birth.child,
                birth.genome,
                &catalog,
                &mut quota,
                &limits,
                scale,
            )
            .expect("oracle founder");
            assert_eq!(child_genome.topology(), expected.topology());
            assert_eq!(child_genome.traits(), expected.traits());
            assert!(child_genome.parameters().same_bits(&expected.parameters()));
            checked_births += 1;
        }
        if checked_births >= 8 {
            break;
        }
    }
    assert!(
        checked_births >= 8,
        "expected at least 8 fresh-offspring births"
    );
}

/// V2-01 E2E: `field-ecology-v2-fixed-controller` preserves controller weights
/// and topology 100% across inheritance over 512 ticks while still mutating
/// chemical/sensing traits, and survives checkpoint v3 round-trip bit-for-bit.
#[test]
fn e2e_v2_fixed_controller_control_mutates_traits_not_weights() {
    let config = ValidatedConfig::from_toml_with_overrides(
        &ecology_toml(FIELD_ECOLOGY_V2_FIXED_CONTROLLER, &[], ""),
        &[FeatureOverride::V1Compat],
    )
    .expect("v2 fixed-controller");
    let profile = NumericalProfile::reference_f32().expect("profile");
    let mut world = World::found(&config, Arrangement::FreeList, profile).expect("found");

    // Snapshot every founder's controller topology + exact weight bits by lineage.
    let mut founder_controllers: BTreeMap<u64, (usize, Vec<u32>)> = BTreeMap::new();
    let mut known_traits: BTreeMap<u64, (Vec<u64>, Vec<u64>, u64)> = BTreeMap::new();
    for organism in world.population().iter() {
        let genome = world
            .population()
            .genome(organism.id)
            .expect("founder genome");
        let bits: Vec<u32> = genome.parameters().iter().map(f32::to_bits).collect();
        founder_controllers.insert(organism.lineage.get(), (genome.topology().index(), bits));
        let traits = genome.traits();
        known_traits.insert(
            organism.id.get(),
            (
                traits.affinity().iter().map(|v| v.to_bits()).collect(),
                traits
                    .motion_response()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect(),
                traits.sensing_scale().to_bits(),
            ),
        );
    }

    let mut total_births = 0usize;
    let mut trait_mutations = 0usize;
    let mut checkpoint_bytes = None;

    for tick in 1..=512 {
        let report = publish(&mut world);
        for birth in &report.births {
            total_births += 1;
            let child = world.population().get(birth.child).expect("child row");
            let genome = world
                .population()
                .genome(birth.child)
                .expect("child genome");
            let child_bits: Vec<u32> = genome.parameters().iter().map(f32::to_bits).collect();
            let (want_topo, want_bits) = founder_controllers
                .get(&child.lineage.get())
                .expect("lineage recorded");
            assert_eq!(
                genome.topology().index(),
                *want_topo,
                "fixed-controller must preserve topology for child {}",
                birth.child
            );
            assert_eq!(
                &child_bits, want_bits,
                "fixed-controller must preserve 100% of weights for child {}",
                birth.child
            );
            let traits = genome.traits();
            let child_traits = (
                traits
                    .affinity()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                traits
                    .motion_response()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                traits.sensing_scale().to_bits(),
            );
            if let Some(parent_traits) = known_traits.get(&birth.parent.get())
                && *parent_traits != child_traits
            {
                trait_mutations += 1;
            }
            known_traits.insert(birth.child.get(), child_traits);
        }
        if tick == 256 {
            let mut writer = CheckpointWriter::new(&config.config().model);
            world
                .write_checkpoint(&mut writer)
                .expect("writes v3 checkpoint");
            checkpoint_bytes = Some(writer.finish().expect("finishes checkpoint"));
        }
    }

    assert!(
        total_births >= 10,
        "expected >= 10 births, got {total_births}"
    );
    assert!(
        trait_mutations > 0,
        "expected > 0 trait mutations under fixed-controller"
    );

    // Restore tick-256 v3 checkpoint and step to tick 512: must match bit-for-bit.
    let bytes = checkpoint_bytes.expect("checkpoint at tick 256");
    let reader = CheckpointReader::parse(&bytes, &WORLD_CHECKPOINT_CHUNKS).expect("parses v3");
    let mut resumed = World::read_checkpoint(&reader, profile).expect("restores v3");
    assert_eq!(resumed.tick().get(), 256);
    for _ in 257..=512 {
        publish(&mut resumed);
    }
    assert_eq!(
        resumed.digest(),
        world.digest(),
        "v3 checkpoint resume must reproduce tick-512 WorldDigest bit-for-bit"
    );
}

/// Frozen decisions cut sensor-to-action adaptation without removing the
/// controller's scheduled work or maintenance bill. Exercise the wider v2
/// motor ABI as well as v1, and both single-rate and multirate evaluation.
#[test]
fn frozen_decisions_keep_first_actions_but_compute_and_charge_due_evaluations() {
    for (baseline_model, frozen_model, tail) in [
        (FIELD_ECOLOGY_V1, FIELD_ECOLOGY_V1_FROZEN_DECISIONS, ""),
        (
            FIELD_ECOLOGY_V2,
            FIELD_ECOLOGY_V2_FROZEN_DECISIONS,
            "\n[v2]\nprofile = \"minimal\"\n[v2.motor]\nenabled = true\n",
        ),
    ] {
        for interval in [1_u32, 4] {
            let text = ecology_toml(
                baseline_model,
                &[
                    ("controller", "hidden_widths", "[8]"),
                    ("population", "initial_energy", "100.0"),
                    ("reproduction", "maximum_attempt_rate_per_second", "0.0"),
                ],
                tail,
            );
            let mut cfg = ValidatedConfig::from_toml(&text)
                .expect("baseline config")
                .config()
                .clone();
            cfg.controller.evaluation_interval_ticks = interval;
            cfg.execution.cpu_workers = 1;
            let baseline_cfg = validate(cfg.clone()).expect("baseline validates");
            cfg.model = frozen_model.to_owned();
            let frozen_cfg = validate(cfg).expect("frozen control validates");
            let mut baseline = found(&baseline_cfg);
            let mut frozen = found(&frozen_cfg);
            assert_eq!(genomes(&baseline), genomes(&frozen));
            let watched = frozen.population().iter().next().expect("founder").id;
            frozen.watch(Some(watched));

            let mut first_actions = BTreeMap::new();
            let mut first_decoded = None;
            let mut baseline_changed = false;
            let mut evaluations = 0;
            for tick in 1..=24_u64 {
                let expected_evaluations = frozen
                    .population()
                    .iter()
                    .filter(|o| {
                        !o.held.is_valid() || u64::from(o.phase) == tick % u64::from(interval)
                    })
                    .count();
                let base_report = publish(&mut baseline);
                let frozen_report = publish(&mut frozen);
                assert_eq!(frozen_report.evaluated, expected_evaluations);
                assert_eq!(base_report.evaluated, frozen_report.evaluated);
                assert!(base_report.births.is_empty() && frozen_report.births.is_empty());
                assert!(base_report.deaths.is_empty() && frozen_report.deaths.is_empty());
                evaluations += frozen_report.evaluated;
                for flow in [Flow::ControllerCost, Flow::SensorCost, Flow::Maintenance] {
                    assert_eq!(
                        base_report.closure.flow(flow).to_bits(),
                        frozen_report.closure.flow(flow).to_bits(),
                        "{frozen_model}, interval={interval}, tick={tick}: {flow:?}"
                    );
                }

                for organism in frozen.population().iter() {
                    let bits: Vec<_> = organism
                        .held
                        .outputs()
                        .expect("every founder evaluated")
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    let initial = first_actions
                        .entry(organism.id)
                        .or_insert_with(|| bits.clone());
                    assert_eq!(
                        bits.as_slice(),
                        initial.as_slice(),
                        "frozen actions changed at tick {tick}"
                    );
                    if tick == 1 || u64::from(organism.phase) == tick % u64::from(interval) {
                        assert_eq!(organism.held.evaluated_at().map(|at| at.get()), Some(tick));
                    }
                    let other = baseline
                        .population()
                        .get(organism.id)
                        .expect("baseline founder");
                    let other_bits: Vec<_> = other
                        .held
                        .outputs()
                        .expect("baseline evaluated")
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    if tick == 1 {
                        assert_eq!(other_bits, bits, "first actions must match the baseline");
                    } else {
                        baseline_changed |= other_bits != bits;
                    }
                }

                let digest = frozen.digest();
                let snapshot = frozen
                    .organism_snapshot(watched)
                    .expect("latest computed trace remains inspectable")
                    .expect("watched founder survives");
                assert_eq!(
                    snapshot.activations.as_ref().map(|trace| trace.tick),
                    snapshot.organism.held.evaluated_at()
                );
                if tick == 1 {
                    first_decoded = snapshot.decoded;
                } else {
                    assert_eq!(
                        snapshot.decoded, first_decoded,
                        "selected actions stay frozen"
                    );
                }
                assert_eq!(frozen.digest(), digest, "inspection is read-only");
            }
            assert!(
                evaluations > first_actions.len(),
                "controllers must keep evaluating"
            );
            assert!(
                baseline_changed,
                "{baseline_model} must react to changed observations"
            );
        }
    }
}

/// Frozen actions share the existing held-output checkpoint closure. The
/// evolving state, ordinary genetic mutation, forced newborn evaluation and
/// cancellation/replay rules must all remain active.
#[test]
fn frozen_decisions_preserve_recurrence_newborn_evaluation_and_checkpoint_replay() {
    for (model, tail) in [
        (FIELD_ECOLOGY_V1_FROZEN_DECISIONS, ""),
        (
            FIELD_ECOLOGY_V2_FROZEN_DECISIONS,
            "\n[v2]\nprofile = \"minimal\"\n\
             [v2.differentiation]\nenabled = true\nstate_width = 4\n\
             state_inheritance = \"asymmetric-stem-v1\"\n",
        ),
    ] {
        let text = ecology_toml(
            model,
            &[
                ("controller", "hidden_widths", "[8]"),
                ("controller", "evaluation_interval_ticks", "4"),
                ("population", "initial_count", "128"),
                ("population", "maximum_count", "512"),
                ("population", "initial_energy", "6.0"),
                ("reproduction", "maximum_attempt_rate_per_second", "8.0"),
                ("reproduction", "cooldown_seconds", "0.125"),
                ("execution", "cpu_workers", "1"),
            ],
            tail,
        );
        let mut cfg = ValidatedConfig::from_toml(&text)
            .expect("config")
            .config()
            .clone();
        if model == FIELD_ECOLOGY_V1_FROZEN_DECISIONS {
            cfg.controller.family = "independent-recurrent-mlp-v1".to_owned();
            cfg.controller.recurrent_state_width = Some(4);
            cfg.architecture_mutation.catalog = "recurrent-104-36-catalog-v1".to_owned();
        }
        let cfg = validate(cfg).expect("recurrent frozen config");
        let profile = NumericalProfile::reference_f32().expect("profile");
        let mut world = World::found(&cfg, Arrangement::FreeList, profile).expect("free list");
        let watched = world.population().iter().next().expect("founder").id;
        world.watch(Some(watched));
        let mut compact = World::found(&cfg, Arrangement::Compact, profile).expect("compact");
        compact
            .set_cpu_workers(NonZeroUsize::new(4).expect("four"))
            .expect("four workers");

        let mut first_actions = BTreeMap::new();
        let mut resumed = None;
        let mut births = 0;
        let mut state_changes = 0;
        let mut held_ticks = 0;
        let mut forced_newborns = 0;
        let mut independent_child_actions = 0;
        let mut mutated_children = 0;
        for tick in 1..=192_u64 {
            let previous: BTreeMap<_, _> =
                world.population().iter().map(|o| (o.id, o.held)).collect();
            if tick == 31 {
                let before = world.digest();
                let Advance::Ready(candidate) = world.advance().expect("prepare") else {
                    panic!("unexpected pause");
                };
                candidate.cancel();
                assert_eq!(
                    world.digest(),
                    before,
                    "cancel retains frozen actions and state"
                );
            }
            let report = publish(&mut world);
            publish(&mut compact);
            assert_eq!(
                world.digest(),
                compact.digest(),
                "layout/workers at tick {tick}"
            );
            if let Some(snapshot) = world.organism_snapshot(watched).expect("recurrent trace") {
                assert_eq!(
                    snapshot.activations.as_ref().map(|trace| trace.tick),
                    snapshot.organism.held.evaluated_at()
                );
            }
            if let Some(restored) = resumed.as_mut() {
                publish(restored);
                assert_eq!(
                    world.digest(),
                    restored.digest(),
                    "checkpoint at tick {tick}"
                );
            }

            for birth in &report.births {
                births += 1;
                let child = world.population().get(birth.child).expect("child");
                assert_eq!(
                    child.held.outputs(),
                    None,
                    "a child never inherits held actions"
                );
                assert_eq!(
                    child.held.evaluated_at(),
                    None,
                    "first evaluation stays due"
                );
                let child_genome = world
                    .population()
                    .genome(birth.child)
                    .expect("child genome");
                let parent_genome = world
                    .population()
                    .genome(birth.parent)
                    .expect("parent genome");
                if !child_genome
                    .parameters()
                    .iter()
                    .map(f32::to_bits)
                    .eq(parent_genome.parameters().iter().map(f32::to_bits))
                {
                    mutated_children += 1;
                }
            }
            for organism in world.population().iter() {
                if previous
                    .get(&organism.id)
                    .is_some_and(|held| !held.is_valid())
                {
                    assert!(
                        organism.held.is_valid(),
                        "every invalid survivor must evaluate"
                    );
                }
                let Some(outputs) = organism.held.outputs() else {
                    continue;
                };
                let bits: Vec<_> = outputs.iter().map(|v| v.to_bits()).collect();
                if let Some(first) = first_actions.get(&organism.id) {
                    assert_eq!(&bits, first, "lifetime actions at tick {tick}");
                } else {
                    if let Some(parent) = organism.parent
                        && let Some(parent_actions) = first_actions.get(&parent)
                        && &bits != parent_actions
                    {
                        independent_child_actions += 1;
                    }
                    first_actions.insert(organism.id, bits);
                }
                let Some(before) = previous.get(&organism.id) else {
                    continue;
                };
                if !before.is_valid() {
                    assert_eq!(organism.held.evaluated_at().map(|at| at.get()), Some(tick));
                    if organism.parent.is_some() && u64::from(organism.phase) != tick % 4 {
                        forced_newborns += 1;
                    }
                } else if before.evaluated_at() == organism.held.evaluated_at() {
                    assert_eq!(before, &organism.held, "off-phase state is held exactly");
                    held_ticks += 1;
                } else {
                    assert_eq!(organism.held.evaluated_at().map(|at| at.get()), Some(tick));
                    let same_state = before
                        .recurrent_state()
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(organism.held.recurrent_state().iter().map(|v| v.to_bits()));
                    state_changes += usize::from(!same_state);
                }
                assert_eq!(organism.held.recurrent_state().len(), 4);
            }

            if tick == 63 {
                let mut writer = CheckpointWriter::new(&cfg.config().model);
                world
                    .write_checkpoint(&mut writer)
                    .expect("write checkpoint");
                let bytes = writer.finish().expect("finish checkpoint");
                let reader =
                    CheckpointReader::parse(&bytes, &WORLD_CHECKPOINT_CHUNKS).expect("parse");
                let restored = World::read_checkpoint(&reader, profile).expect("restore");
                assert_eq!(restored.config().config().model, model);
                assert_eq!(restored.digest(), world.digest());
                resumed = Some(restored);
            }
        }
        assert!(
            births > 0 && forced_newborns > 0,
            "exercise newborns off their phase"
        );
        assert!(
            independent_child_actions > 0,
            "children must obtain their own actions"
        );
        assert!(
            mutated_children > 0,
            "frozen decisions must preserve genetic evolution"
        );
        assert!(
            state_changes > 0 && held_ticks > 0,
            "state must evolve only when due"
        );
    }
}

/// A small forced-birth assay. V2 also exercises inherited cell state,
/// polarity orientation and the full heritable polarity/cadherin genome.
fn shuffled_config(model: &str, founders: u32, maximum: u32) -> RunConfig {
    let tail = if model.starts_with("field-ecology-v2") {
        r#"
[contact]
diameter = 0.5
stiffness = 0.75
adhesion = 0.35
adhesion_range = 1.6
sweeps = 2

[v2]
profile = "minimal"

[v2.differentiation]
enabled = true
state_width = 4
state_inheritance = "asymmetric-stem-v1"

[v2.polarity]
enabled = true

[v2.contact.cadherin]
enabled = true
"#
    } else {
        ""
    };
    let mut cfg = RunConfig::from_toml(&ecology_toml(model, &[], tail)).expect("assay parses");
    cfg.population.initial_count = founders;
    cfg.population.maximum_count = maximum;
    cfg.population.initial_energy = 100.0;
    cfg.population.capacity_policy = "refuse-excess-births-v1".to_owned();
    cfg.controller.hidden_widths = vec![8];
    cfg.controller.evaluation_interval_ticks = 4;
    cfg.architecture_mutation.enabled = true;
    cfg.architecture_mutation.probability_per_birth = 1.0;
    cfg.emission.maximum_fractional_rate_per_second = 0.0;
    cfg.reproduction.maximum_attempt_rate_per_second = 1_000_000.0;
    cfg.reproduction.cooldown_seconds = 0.0;
    cfg.execution.cpu_workers = 1;
    cfg
}

/// The baseline is an independent oracle for every accepted genome and
/// mutation record, as well as the complete energy ledger and birth rows.
/// Include no births, a singleton, a larger cohort and a capacity-limited
/// cohort: only the admitted genomes may participate in the permutation.
#[test]
fn shuffled_inheritance_preserves_the_admitted_genome_cohort_and_birth_budgets() {
    for (base_model, shuffled_model) in [
        (FIELD_ECOLOGY_V1, FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE),
        (FIELD_ECOLOGY_V2, FIELD_ECOLOGY_V2_SHUFFLED_INHERITANCE),
    ] {
        for (founders, maximum, rate, expected_births) in [
            (8, 32, 0.0, 0_usize),
            (1, 32, 1_000_000.0, 1),
            (8, 32, 1_000_000.0, 8),
            (8, 10, 1_000_000.0, 2),
        ] {
            let mut cfg = shuffled_config(base_model, founders, maximum);
            cfg.reproduction.maximum_attempt_rate_per_second = rate;
            let baseline_cfg = validate(cfg.clone()).expect("baseline");
            cfg.model = shuffled_model.to_owned();
            let shuffled_cfg = validate(cfg).expect("shuffled control");
            let mut baseline = found(&baseline_cfg);
            let mut shuffled = found(&shuffled_cfg);
            assert_eq!(genomes(&baseline), genomes(&shuffled));

            let normal = publish(&mut baseline);
            let permuted = publish(&mut shuffled);
            assert_eq!(normal.births.len(), expected_births);
            assert_eq!(permuted.births.len(), expected_births);
            assert_eq!(permuted.refused, normal.refused);
            assert_eq!(permuted.rejected, normal.rejected);
            assert_eq!(permuted.evaluated, normal.evaluated);
            assert_eq!(
                permuted.closure, normal.closure,
                "all energy budgets are matched"
            );
            assert_eq!(shuffled.field().as_slice(), baseline.field().as_slice());
            assert_eq!(
                shuffled.held_bytes(),
                baseline.held_bytes(),
                "same resident charges"
            );

            // The oracle uses FrankenNumPy's full Philox block rather than
            // the production word-0 path, and spells out the integer choice.
            let rng = SemanticRng::from_config(&shuffled_cfg).expect("rng");
            let lane = Lane::new(0, LaneKind::InheritanceShuffle, 0).expect("shuffle lane");
            let mut donor_at: Vec<_> = (0..normal.births.len()).collect();
            for i in (1..donor_at.len()).rev() {
                let word = rng.block_via_fnp(Address {
                    stream: Stream::Birth,
                    entity: normal.births[i].child.get(),
                    ordinal: normal.from.get(),
                    lane,
                    draw: 0,
                })[0];
                let upper = u128::try_from(i).expect("prefix fits");
                let j = usize::try_from((u128::from(word >> 12) * upper) >> 52)
                    .expect("chosen donor fits");
                donor_at.swap(i, j);
            }
            let mut moved_genomes = BTreeSet::new();
            for (i, birth) in permuted.births.iter().enumerate() {
                let original = &normal.births[i];
                let donor = &normal.births[donor_at[i]];
                let actual = shuffled
                    .population()
                    .genome(birth.child)
                    .expect("child genome");
                let expected = baseline
                    .population()
                    .genome(donor.child)
                    .expect("donor genome");
                assert_eq!(birth.child, original.child);
                assert_eq!(birth.parent, original.parent);
                assert_eq!(birth.genome, donor.genome);
                assert_eq!(birth.inherited_from, Some(donor.parent));
                assert_eq!(birth.topology, actual.topology());
                assert_eq!(birth.record, donor.record);
                assert_eq!(
                    actual, expected,
                    "every sealed genome bit and trait moves together"
                );
                assert!(
                    moved_genomes.insert(actual.id()),
                    "a genome cannot be copied"
                );

                let child = shuffled.population().get(birth.child).expect("child");
                let mut physical_birth = baseline.population().get(birth.child).expect("birth");
                physical_birth.genome = child.genome;
                assert_eq!(
                    child, physical_birth,
                    "energy, ancestry, position, phase, polarity and cell state stay with the birth"
                );
                assert_eq!(child.held.outputs(), None);
                assert_eq!(child.held.evaluated_at(), None);
                if expected_births > 1 {
                    assert_ne!(
                        birth.genome, original.genome,
                        "no self-donor in a multi-birth cohort"
                    );
                    assert_ne!(birth.inherited_from, Some(birth.parent));
                }
            }
            assert_eq!(
                moved_genomes,
                normal.births.iter().map(|birth| birth.genome).collect(),
                "the exact admitted genome multiset is preserved"
            );
            for parent in baseline.population().iter().filter(|o| o.parent.is_none()) {
                assert_eq!(shuffled.population().get(parent.id), Some(parent));
            }
        }
    }
}

/// Genomic donors can have different hidden topologies. Non-genetic state
/// remains attached to the physical birth, and the existing checkpoint
/// mapping must preserve unequal organism/genome IDs and donor ancestry.
#[test]
fn shuffled_inheritance_preserves_newborn_state_and_replays_across_workers_and_checkpoints() {
    for (model, dtype) in [
        (FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE, "f16"),
        (FIELD_ECOLOGY_V2_SHUFFLED_INHERITANCE, "f32"),
    ] {
        let mut cfg = shuffled_config(model, 48, 256);
        cfg.controller.canonical_weight_dtype = dtype.to_owned();
        cfg.reproduction.cooldown_seconds = 0.125;
        if model == FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE {
            cfg.controller.family = "independent-recurrent-mlp-v1".to_owned();
            cfg.controller.recurrent_state_width = Some(4);
            cfg.architecture_mutation.catalog = "recurrent-104-36-catalog-v1".to_owned();
        }
        let cfg = validate(cfg).expect("recurrent shuffled control");
        let profile = NumericalProfile::reference_f32().expect("profile");
        let mut world = World::found(&cfg, Arrangement::FreeList, profile).expect("free list");
        let mut parallel = World::found(&cfg, Arrangement::Compact, profile).expect("compact");
        parallel
            .set_cpu_workers(NonZeroUsize::new(4).expect("four"))
            .expect("four workers");
        let mut resumed = None;
        let mut births = 0;
        let mut cross_topology_donors = 0;
        let mut forced_off_phase = 0;
        for tick in 1..=65_u64 {
            let previous: BTreeMap<_, _> =
                world.population().iter().map(|o| (o.id, o.held)).collect();
            if tick == 17 {
                let before = world.digest();
                let Advance::Ready(candidate) = world.advance().expect("prepare births") else {
                    panic!("unexpected pause");
                };
                candidate.cancel();
                assert_eq!(
                    world.digest(),
                    before,
                    "discard the entire shuffled candidate"
                );
            }
            let report = publish(&mut world);
            let other = publish(&mut parallel);
            assert_eq!(
                report.births, other.births,
                "birth provenance at tick {tick}"
            );
            assert_eq!(
                world.digest(),
                parallel.digest(),
                "layout/workers at tick {tick}"
            );
            if let Some(restored) = resumed.as_mut() {
                let after = publish(restored);
                assert_eq!(
                    report.births, after.births,
                    "resumed provenance at tick {tick}"
                );
                assert_eq!(
                    world.digest(),
                    restored.digest(),
                    "checkpoint at tick {tick}"
                );
            }

            for birth in &report.births {
                births += 1;
                let child = world.population().get(birth.child).expect("child");
                let genome = world
                    .population()
                    .genome(birth.child)
                    .expect("child genome");
                let donor_id = birth.inherited_from.expect("inherited genome donor");
                let donor = world.population().genome(donor_id).expect("donor genome");
                let parent = world
                    .population()
                    .genome(birth.parent)
                    .expect("parent genome");
                assert_eq!(genome.parent(), Some(donor.id()));
                assert_eq!(birth.genome, genome.id());
                assert_eq!(birth.topology, genome.topology());
                if let Some(change) = &birth.record.topology {
                    assert_eq!(change.from, donor.topology());
                    assert_eq!(change.to, genome.topology());
                } else {
                    assert_eq!(donor.topology(), genome.topology());
                }
                if report.births.len() > 1 {
                    assert_ne!(
                        donor_id, birth.parent,
                        "multi-birth cohorts have no self-donors"
                    );
                } else {
                    assert_eq!(donor_id, birth.parent, "a singleton stays inherited");
                }
                cross_topology_donors += usize::from(donor.topology() != parent.topology());
                assert_eq!(child.parent, Some(birth.parent));
                assert_eq!(child.held.outputs(), None, "never inherit action outputs");
                assert_eq!(
                    child.held.evaluated_at(),
                    None,
                    "first evaluation remains due"
                );
                let expected_state = if model == FIELD_ECOLOGY_V2_SHUFFLED_INHERITANCE {
                    4
                } else {
                    0
                };
                assert_eq!(child.held.recurrent_state().len(), expected_state);
            }
            for child in world.population().iter() {
                if previous.get(&child.id).is_some_and(|held| !held.is_valid()) {
                    assert!(child.held.is_valid(), "every invalid survivor evaluates");
                    assert_eq!(child.held.evaluated_at().map(|at| at.get()), Some(tick));
                    if child.parent.is_some() && u64::from(child.phase) != tick % 4 {
                        forced_off_phase += 1;
                    }
                }
            }

            // Founders finish their initial cooldown at input tick 16.
            // Checkpoint their first newborn cohort before it evaluates.
            if tick == 17 {
                assert!(report.births.len() > 1, "exercise a real permutation");
                assert!(
                    report
                        .births
                        .iter()
                        .any(|birth| { birth.child.get() != birth.genome.get() })
                );
                let mut writer = CheckpointWriter::new(model);
                world
                    .write_checkpoint(&mut writer)
                    .expect("write checkpoint");
                let bytes = writer.finish().expect("finish checkpoint");
                let reader =
                    CheckpointReader::parse(&bytes, &WORLD_CHECKPOINT_CHUNKS).expect("parse");
                let restored = World::read_checkpoint(&reader, profile).expect("restore");
                assert_eq!(restored.config().config().model, model);
                assert_eq!(restored.digest(), world.digest());
                for organism in world.population().iter() {
                    assert_eq!(
                        restored.population().genome(organism.id),
                        world.population().genome(organism.id),
                        "genome identity, parameters, traits and donor parent survive restore"
                    );
                }
                resumed = Some(restored);
            }
        }
        assert!(births > 48, "exercise later generations");
        assert!(
            cross_topology_donors > 0,
            "donor topology must differ from reproductive parent"
        );
        assert!(
            forced_off_phase > 0,
            "newborn activation is independent of its stable phase"
        );
    }
}

#[test]
fn shuffled_inheritance_does_not_change_capacity_pause_or_retry() {
    for (base_model, shuffled_model) in [
        (FIELD_ECOLOGY_V1, FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE),
        (FIELD_ECOLOGY_V2, FIELD_ECOLOGY_V2_SHUFFLED_INHERITANCE),
    ] {
        // Two births stage before the third exceeds the population quota;
        // all staged mutation buffers and identities must roll back.
        let mut cfg = shuffled_config(base_model, 8, 10);
        cfg.population.capacity_policy = "pause-before-commit".to_owned();
        let mut baseline = found(&validate(cfg.clone()).expect("baseline"));
        cfg.model = shuffled_model.to_owned();
        let mut shuffled = found(&validate(cfg).expect("shuffled"));
        let before = shuffled.digest();
        let held_before = shuffled.held_bytes();
        let mut previous = None;
        for _ in 0..2 {
            let Stepped::Paused(expected) = baseline.step().expect("baseline pause") else {
                panic!("baseline should pause");
            };
            let Stepped::Paused(actual) = shuffled.step().expect("shuffled pause") else {
                panic!("shuffled control should pause");
            };
            assert_eq!(actual, expected);
            assert_eq!(actual.covered, 2);
            if let Some(last) = &previous {
                assert_eq!(&actual, last, "retry repeats the same quota refusal");
            }
            previous = Some(actual);
            assert_eq!(shuffled.digest(), before);
            assert_eq!(
                shuffled.held_bytes(),
                held_before,
                "no retained mutation allocation"
            );
        }
    }
}
