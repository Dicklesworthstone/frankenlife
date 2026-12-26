//! The named-algorithm registry (plan Appendix A, A.3).
//!
//! Every algorithm, policy, schema and dtype that a configuration names
//! resolves here to one entry. Each entry gives the configuration key it may
//! appear under, the plan section that defines it, the work item that
//! implements it, and its status. An unknown name, or a known name used
//! under the wrong key, is an error, never permission to pick an arbitrary
//! algorithm. Changing a definition needs a new versioned name, because
//! renaming nothing would silently change model identity (A.3).

use crate::error::CoreError;

/// The configuration key a named algorithm may appear under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
#[expect(
    missing_docs,
    reason = "each variant is documented by its `key()` configuration path"
)]
pub enum Role {
    Model,
    Boundary,
    FieldDtype,
    TransportScheme,
    StabilityPolicy,
    ExchangeKernel,
    TinyEnergyPolicy,
    InitialVelocity,
    InitialPositions,
    CapacityPolicy,
    FieldComposition,
    SourceNormalization,
    SourceKernel,
    SourceChemistry,
    SourceChemistryPolicy,
    SourcePath,
    ChemistryFamily,
    HeritableTrait,
    ChemistryEvaluation,
    SensorSchema,
    SensorNormalization,
    PyramidFilter,
    PyramidBlend,
    ControllerFamily,
    HiddenActivation,
    OutputActivation,
    WeightDtype,
    AccumulationDtype,
    PhasePolicy,
    Initializer,
    TopologyCatalog,
    InheritanceMap,
    DepthChangeMap,
    TargetSelection,
    MutationRng,
    ExhaustedProposals,
    ZeroDirection,
    EmissionPosition,
    EmissionVisibility,
    NewbornActivation,
    CorpseDirection,
    NumericalFaultPolicy,
    Backend,
    Determinism,
    MathMode,
    CommandDurability,
    ObserverPressure,
    PresentationEngine,
    ColorMapping,
    Interpolation,
    RecordingClock,
    PersistenceCatalog,
    CheckpointMode,
}

impl Role {
    /// The configuration key, as `section.key`.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Boundary => "world.boundary",
            Self::FieldDtype => "world.field_dtype",
            Self::TransportScheme => "world.transport_scheme",
            Self::StabilityPolicy => "world.stability_policy",
            Self::ExchangeKernel => "world.exchange_kernel",
            Self::TinyEnergyPolicy => "world.tiny_energy_policy",
            Self::InitialVelocity => "population.initial_velocity",
            Self::InitialPositions => "population.initial_positions",
            Self::CapacityPolicy => "population.capacity_policy",
            Self::FieldComposition => "field_initialization.composition",
            Self::SourceNormalization => "sources.spatial_normalization",
            Self::SourceKernel => "sources.kernel",
            Self::SourceChemistry => "sources.chemical_directions",
            Self::SourceChemistryPolicy => "sources.chemical_direction_policy",
            Self::SourcePath => "sources.path",
            Self::ChemistryFamily => "chemistry.family",
            Self::HeritableTrait => "chemistry.heritable_traits",
            Self::ChemistryEvaluation => "chemistry.chemistry_evaluation",
            Self::SensorSchema => "sensors.schema",
            Self::SensorNormalization => "sensors.normalization",
            Self::PyramidFilter => "sensors.pyramid_filter",
            Self::PyramidBlend => "sensors.pyramid_scale_blend",
            Self::ControllerFamily => "controller.family",
            Self::HiddenActivation => "controller.hidden_activation",
            Self::OutputActivation => "controller.output_activation",
            Self::WeightDtype => "controller.canonical_weight_dtype",
            Self::AccumulationDtype => "controller.accumulation_dtype",
            Self::PhasePolicy => "controller.phase_policy",
            Self::Initializer => "controller.initializer",
            Self::TopologyCatalog => "architecture_mutation.catalog",
            Self::InheritanceMap => "architecture_mutation.inheritance_map",
            Self::DepthChangeMap => "architecture_mutation.depth_change_map",
            Self::TargetSelection => "architecture_mutation.target_selection",
            Self::MutationRng => "mutation.rng",
            Self::ExhaustedProposals => "mutation.exhausted_proposals_policy",
            Self::ZeroDirection => "emission.zero_direction_policy",
            Self::EmissionPosition => "emission.position",
            Self::EmissionVisibility => "emission.visibility",
            Self::NewbornActivation => "reproduction.newborn_activation",
            Self::CorpseDirection => "death.corpse_direction",
            Self::NumericalFaultPolicy => "death.numerical_fault_policy",
            Self::Backend => "execution.backend",
            Self::Determinism => "execution.determinism",
            Self::MathMode => "execution.math_mode",
            Self::CommandDurability => "execution.command_durability",
            Self::ObserverPressure => "execution.observer_pressure_policy",
            Self::PresentationEngine => "presentation.engine",
            Self::ColorMapping => "presentation.color_mapping",
            Self::Interpolation => "presentation.interpolation",
            Self::RecordingClock => "recording.clock",
            Self::PersistenceCatalog => "persistence.catalog",
            Self::CheckpointMode => "persistence.checkpoint_mode",
        }
    }
}

/// How far a registered definition has been carried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Defined in the plan; its owner has not yet implemented it or frozen
    /// its known-answer vectors. A run naming it cannot pass G1 or G3 yet.
    Specified,
    /// Implemented with executable evidence.
    Implemented {
        /// A typed reference to the implementation's evidence.
        evidence: &'static str,
    },
}

/// One registered name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlgorithmEntry {
    /// The versioned name as written in a configuration.
    pub name: &'static str,
    /// The one key it may appear under.
    pub role: Role,
    /// Where the plan defines it.
    pub contract: &'static str,
    /// The work item that implements it.
    pub owner: &'static str,
    /// Its status.
    pub status: Status,
}

const fn entry(
    name: &'static str,
    role: Role,
    contract: &'static str,
    owner: &'static str,
) -> AlgorithmEntry {
    AlgorithmEntry {
        name,
        role,
        contract,
        owner,
        status: Status::Specified,
    }
}

/// Every name a `frankenlife.config.v1` configuration may use.
pub static REGISTRY: &[AlgorithmEntry] = &[
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-core::tests/core_fixtures.rs::appendix_a_starter_validates",
        },
        ..entry("field-ecology-v1", Role::Model, "§4, Appendix A", "FL-002")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/ablation.rs::a_chemistry_only_world_pays_the_same_evaluations_and_decides_from_zero",
        },
        ..entry(
            "field-ecology-v1-chemistry-only",
            Role::Model,
            "§15.3, §21.6",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/ablation.rs::a_fresh_offspring_child_holds_the_founder_genome_of_its_own_identity",
        },
        ..entry(
            "field-ecology-v1-fresh-offspring",
            Role::Model,
            "§15.3, §21.6",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/ablation.rs::frozen_decisions_keep_first_actions_but_compute_and_charge_due_evaluations",
        },
        ..entry(
            "field-ecology-v1-frozen-decisions",
            Role::Model,
            "§15.3, H2",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/ablation.rs::an_ungated_motion_world_moves_an_organism_that_absorbed_nothing",
        },
        ..entry(
            "field-ecology-v1-ungated-motion",
            Role::Model,
            "§5.4",
            "FL-006",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/ablation.rs::shuffled_decisions_preserve_action_cohorts_and_own_recurrent_state",
        },
        ..entry(
            "field-ecology-v1-shuffled-decisions",
            Role::Model,
            "§15.3, H2",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/ablation.rs::shuffled_inheritance_preserves_the_admitted_genome_cohort_and_birth_budgets",
        },
        ..entry(
            "field-ecology-v1-shuffled-inheritance",
            Role::Model,
            "§15.3, §21.6",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/contact.rs::a_contact_world_separates_overlapping_organisms_and_keeps_the_ledger",
        },
        ..entry("field-ecology-v1-contact", Role::Model, "§5.4", "FL-006")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/contact.rs::the_contact_controls_combine_contact_with_their_one_rule",
        },
        ..entry(
            "field-ecology-v1-contact-chemistry-only",
            Role::Model,
            "§5.4, §15.3, §21.6",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/contact.rs::the_contact_controls_combine_contact_with_their_one_rule",
        },
        ..entry(
            "field-ecology-v1-contact-fresh-offspring",
            Role::Model,
            "§5.4, §15.3, §21.6",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/contact.rs::a_contact_inhibition_world_packs_and_never_speeds_a_body_up",
        },
        ..entry(
            "field-ecology-v1-contact-inhibition",
            Role::Model,
            "§5.4",
            "FL-006",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/contact.rs::the_contact_inhibition_controls_combine_inhibition_with_their_one_rule",
        },
        ..entry(
            "field-ecology-v1-contact-inhibition-chemistry-only",
            Role::Model,
            "§5.4, §15.3, §21.6",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/contact.rs::the_contact_inhibition_controls_combine_inhibition_with_their_one_rule",
        },
        ..entry(
            "field-ecology-v1-contact-inhibition-fresh-offspring",
            Role::Model,
            "§5.4, §15.3, §21.6",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/contact.rs::sorting_pushes_unlike_bodies_apart_and_is_contact_without_repulsion",
        },
        ..entry(
            "field-ecology-v1-contact-sorting",
            Role::Model,
            "§5.4",
            "FL-006",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/contact.rs::the_contact_sorting_controls_combine_sorting_with_their_one_rule",
        },
        ..entry(
            "field-ecology-v1-contact-sorting-chemistry-only",
            Role::Model,
            "§5.4, §15.3, §21.6",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/contact.rs::the_contact_sorting_controls_combine_sorting_with_their_one_rule",
        },
        ..entry(
            "field-ecology-v1-contact-sorting-fresh-offspring",
            Role::Model,
            "§5.4, §15.3, §21.6",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/ablation.rs::e2e_v2_disable_all_matches_v1_and_v1_contact_bit_for_bit",
        },
        ..entry("field-ecology-v2", Role::Model, "V2-EPIC, §17.2", "V2-01")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/ablation.rs::v2_chemistry_only_and_fresh_offspring_controls",
        },
        ..entry(
            "field-ecology-v2-chemistry-only",
            Role::Model,
            "V2-EPIC, §15.3, §21.6",
            "V2-01",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/ablation.rs::v2_chemistry_only_and_fresh_offspring_controls",
        },
        ..entry(
            "field-ecology-v2-fresh-offspring",
            Role::Model,
            "V2-EPIC, §15.3, §21.6",
            "V2-01",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/ablation.rs::e2e_v2_fixed_controller_control_mutates_traits_not_weights",
        },
        ..entry(
            "field-ecology-v2-fixed-controller",
            Role::Model,
            "V2-EPIC, §15.3, §21.6",
            "V2-01",
        )
    },
    entry("field-ecology-v3", Role::Model, "V3-EPIC, §17.2", "V3-01"),
    entry(
        "field-ecology-v3-chemistry-only",
        Role::Model,
        "V3-EPIC, §15.3, §21.6",
        "V3-01",
    ),
    entry(
        "field-ecology-v3-fresh-offspring",
        Role::Model,
        "V3-EPIC, §15.3, §21.6",
        "V3-01",
    ),
    entry(
        "field-ecology-v3-fixed-controller",
        Role::Model,
        "V3-EPIC, §15.3, §21.6",
        "V3-01",
    ),
    entry("field-ecology-v4", Role::Model, "V4-EPIC, §17.2", "V4-01"),
    entry(
        "field-ecology-v4-chemistry-only",
        Role::Model,
        "V4-EPIC, §15.3, §21.6",
        "V4-01",
    ),
    entry(
        "field-ecology-v4-fresh-offspring",
        Role::Model,
        "V4-EPIC, §15.3, §21.6",
        "V4-01",
    ),
    entry(
        "field-ecology-v4-fixed-controller",
        Role::Model,
        "V4-EPIC, §15.3, §21.6",
        "V4-01",
    ),
    entry("field-ecology-v5", Role::Model, "V5-EPIC, §17.2", "V5-01"),
    entry(
        "field-ecology-v5-chemistry-only",
        Role::Model,
        "V5-EPIC, §15.3, §21.6",
        "V5-01",
    ),
    entry(
        "field-ecology-v5-fresh-offspring",
        Role::Model,
        "V5-EPIC, §15.3, §21.6",
        "V5-01",
    ),
    entry(
        "field-ecology-v5-fixed-controller",
        Role::Model,
        "V5-EPIC, §15.3, §21.6",
        "V5-01",
    ),
    entry("field-ecology-v6", Role::Model, "V6-EPIC, §17.2", "V6-01"),
    entry(
        "field-ecology-v6-chemistry-only",
        Role::Model,
        "V6-EPIC, §15.3, §21.6",
        "V6-01",
    ),
    entry(
        "field-ecology-v6-fresh-offspring",
        Role::Model,
        "V6-EPIC, §15.3, §21.6",
        "V6-01",
    ),
    entry(
        "field-ecology-v6-fixed-controller",
        Role::Model,
        "V6-EPIC, §15.3, §21.6",
        "V6-01",
    ),
    entry("field-ecology-v7", Role::Model, "V7-EPIC, §17.2", "V7-01"),
    entry(
        "field-ecology-v7-chemistry-only",
        Role::Model,
        "V7-EPIC, §15.3, §21.6",
        "V7-01",
    ),
    entry(
        "field-ecology-v7-fresh-offspring",
        Role::Model,
        "V7-EPIC, §15.3, §21.6",
        "V7-01",
    ),
    entry(
        "field-ecology-v7-fixed-controller",
        Role::Model,
        "V7-EPIC, §15.3, §21.6",
        "V7-01",
    ),
    entry("field-ecology-v8", Role::Model, "V8-EPIC, §17.2", "V8-01"),
    entry(
        "field-ecology-v8-fresh-offspring",
        Role::Model,
        "V8-EPIC, §15.3, §21.6",
        "V8-01",
    ),
    entry(
        "field-ecology-v8-no-push",
        Role::Model,
        "V8-EPIC, §15.3, §21.6",
        "V8-01",
    ),
    entry(
        "field-ecology-v8-pressure",
        Role::Model,
        "V8-EPIC, §5.4, §17.2",
        "V8-01",
    ),
    entry(
        "field-ecology-v8-range",
        Role::Model,
        "V8-EPIC, §6.1, §17.2",
        "V8-01",
    ),
    entry(
        "field-ecology-v8-crossfeed",
        Role::Model,
        "V8-EPIC, §5.3, §17.2",
        "V8-01",
    ),
    entry("channel-weber-104-v8", Role::SensorSchema, "V8-01", "V8-01"),
    entry(
        "independent-channel-recurrent-mlp-v8",
        Role::ControllerFamily,
        "V8-01",
        "V8-01",
    ),
    entry(
        "channel-104-68-catalog-v8",
        Role::TopologyCatalog,
        "V8-01",
        "V8-01",
    ),
    entry("metal-v8", Role::Backend, "V8-03", "V8-03"),
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/ablation.rs::frozen_decisions_preserve_recurrence_newborn_evaluation_and_checkpoint_replay",
        },
        ..entry(
            "field-ecology-v2-frozen-decisions",
            Role::Model,
            "V2-EPIC, §15.3, H2",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/ablation.rs::shuffled_decisions_preserve_action_cohorts_and_own_recurrent_state",
        },
        ..entry(
            "field-ecology-v2-shuffled-decisions",
            Role::Model,
            "V2-EPIC, §15.3, H2",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/ablation.rs::shuffled_inheritance_preserves_newborn_state_and_replays_across_workers_and_checkpoints",
        },
        ..entry(
            "field-ecology-v2-shuffled-inheritance",
            Role::Model,
            "V2-EPIC, §15.3, §21.6",
            "FL-041",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-field::tests/field_layout.rs::minimum_image_is_half_open_and_adds_no_rounding",
        },
        ..entry("periodic", Role::Boundary, "§4.1", "FL-003")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-field::tests/field_layout.rs::actual_f32_allocation_at_1024_squared",
        },
        ..entry("f32", Role::FieldDtype, "§4.2, §10.3", "FL-003")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-field::tests/transport_sources.rs::rectangular_stencil_matches_an_independent_oracle_and_conserves",
        },
        ..entry(
            "positive-five-point-v1",
            Role::TransportScheme,
            "§4.5",
            "FL-004",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-field::tests/transport_sources.rs::cfl_bound_subcycles_instead_of_going_negative",
        },
        ..entry("subcycle", Role::StabilityPolicy, "§4.5, §8.4", "FL-004")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-field::tests/uptake_ledger.rs::exchange_footprints_are_bilinear_local_and_periodic",
        },
        ..entry("grid-cic-v1", Role::ExchangeKernel, "§4.3, §5.1", "FL-005")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-field::tests/fixed_footprint.rs::fixed_world_gaussian_footprint_converges_under_grid_refinement",
        },
        ..entry(
            "fixed-world-gaussian-v1",
            Role::ExchangeKernel,
            "§4.3, §11.6",
            "FL-053",
        )
    },
    // Clearing a tiny reservoir is the last budget stage (§8.2): a
    // reservoir strictly below the threshold is paid in full, recorded as
    // the `tiny-reservoir` flow, and the organism dies of it.
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/lifecycle.rs::tiny_reservoirs_below_the_threshold_are_dissipated_and_recorded",
        },
        ..entry(
            "dissipate-and-record",
            Role::TinyEnergyPolicy,
            "§4.4, §8.2, A.1",
            "FL-012",
        )
    },
    // The ordered tick founds its world (FL-013), so it implements the
    // initial population; FL-015 builds the small-world preset on it.
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/world.rs::founders_follow_appendix_a3_item_1",
        },
        ..entry("zero", Role::InitialVelocity, "A.3 item 1", "FL-013")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/world.rs::founders_follow_appendix_a3_item_1",
        },
        ..entry("uniform", Role::InitialPositions, "A.3 item 1", "FL-013")
    },
    // FL-011's birth stage reports a fixed logical quota shortfall with
    // everything rolled back (`flife_engine::CapacityShortfall`); the
    // ordered tick pauses on it before commit (FL-013).
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/world.rs::a_population_shortfall_pauses_the_tick_and_changes_nothing",
        },
        ..entry(
            "pause-before-commit",
            Role::CapacityPolicy,
            "§7.5",
            "FL-013",
        )
    },
    // §7.5's exhibition-mode birth-rejection policy: the same fixed quotas,
    // enforced by refusing births in admission-key order (a draw on the
    // parent's stable identity and the tick), each refusal reported.
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/emission_births.rs::refused_births_fill_the_free_slots_in_key_order_and_charge_nothing",
        },
        ..entry(
            "refuse-excess-births-v1",
            Role::CapacityPolicy,
            "§7.5",
            "FL-013",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-field::tests/field_layout.rs::appendix_a_initial_field_is_uniform_with_zero_moments",
        },
        ..entry("zero", Role::FieldComposition, "§4.2", "FL-003")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-field::tests/transport_sources.rs::source_totals_do_not_depend_on_resolution_or_position",
        },
        ..entry(
            "fixed-total-power",
            Role::SourceNormalization,
            "§4.3, A.3 item 9",
            "FL-004",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-field::tests/transport_sources.rs::small_supports_deposit_exact_totals",
        },
        ..entry(
            "normalized-truncated-minimum-image-gaussian-v1",
            Role::SourceKernel,
            "A.3 item 9",
            "FL-004",
        )
    },
    // flife-ze4: simultaneous sources accumulated per cell in F64 and rounded
    // once to F32 per tick (matching Phase 9 deposit.rs), eliminating M-fold
    // coherent binade rounding bias in high-source near-empty worlds.
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-field::tests/transport_sources.rs::fused_source_kernel_eliminates_per_source_f32_rounding_bias",
        },
        ..entry(
            "normalized-truncated-minimum-image-gaussian-fused-v1",
            Role::SourceKernel,
            "§4.5, A.3 item 9, flife-ze4",
            "FL-004",
        )
    },
    // FL-004 implemented the arithmetic; FL-010 supplies the semantic draws
    // (`flife_field::seeding`).
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-field::tests/seeding.rs::seeded_directions_match_an_independent_oracle",
        },
        ..entry(
            "seeded-unit-vectors",
            Role::SourceChemistry,
            "A.3 item 7",
            "FL-004",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-field::tests/transport_sources.rs::chemical_directions_stay_inside_the_unit_ball",
        },
        ..entry(
            "fixed-per-source",
            Role::SourceChemistryPolicy,
            "A.3 item 7",
            "FL-004",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-field::tests/seeding.rs::seeded_paths_chain_their_own_directions_and_join_continuously",
        },
        ..entry(
            "seeded-smooth-torus-v1",
            Role::SourcePath,
            "A.3 item 8",
            "FL-004",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/organism_phase.rs::c9_chemistry_is_evaluated_per_packet_not_on_the_mixture",
        },
        ..entry(
            "bounded-affinity-v1",
            Role::ChemistryFamily,
            "§5.3",
            "FL-006",
        )
    },
    // FL-006 implements these traits' representation, norm bound and use
    // (`flife_engine::Affinity`, `flife_engine::MotionResponse`), FL-007
    // sensing at any admitted scale, and FL-010 their founders' draws and
    // mutation as A.3 item 4 specifies (`flife_genome::mutation`).
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-genome::tests/mutation.rs::each_operator_changes_only_its_own_heritable_component",
        },
        ..entry(
            "affinity_direction",
            Role::HeritableTrait,
            "§5.3, A.3 item 4",
            "FL-010",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-genome::tests/mutation.rs::each_operator_changes_only_its_own_heritable_component",
        },
        ..entry(
            "motion_response",
            Role::HeritableTrait,
            "§5.4, A.3 item 4",
            "FL-010",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-genome::tests/mutation.rs::sensing_scale_reflects_at_its_log_bounds",
        },
        ..entry(
            "sensing_scale",
            Role::HeritableTrait,
            "§6.1, A.3 item 4",
            "FL-010",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/organism_phase.rs::organisms_settle_contended_uptake_and_close_the_ledger_every_tick",
        },
        ..entry(
            "per-granted-cell-packet",
            Role::ChemistryEvaluation,
            "§5.3",
            "FL-006",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-neural::tests/sensing.rs::observations_follow_the_abi_order_and_formulas",
        },
        ..entry(
            "energy-moment-gradient-104-v1",
            Role::SensorSchema,
            "§6.1",
            "FL-007",
        )
    },
    entry(
        "body-frame-multiscale-64-v3",
        Role::SensorSchema,
        "V3-05",
        "V3-05",
    ),
    entry(
        "contact-quadrant-28-v4",
        Role::SensorSchema,
        "V4-03",
        "V4-03",
    ),
    entry(
        "multiscale-bond-vision-36-v5",
        Role::SensorSchema,
        "V5-03",
        "V5-03",
    ),
    entry(
        "protoplasm-multiscale-40-v6",
        Role::SensorSchema,
        "V6-01",
        "V6-01",
    ),
    entry(
        "equivariant-particle-nca-32-v7",
        Role::SensorSchema,
        "V7-01",
        "V7-01",
    ),
    entry(
        "excitable-particle-32-v7",
        Role::SensorSchema,
        "V7-01",
        "V7-01",
    ),
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-neural::tests/sensing.rs::observations_follow_the_abi_order_and_formulas",
        },
        ..entry(
            "fixed-local-scales-v1",
            Role::SensorNormalization,
            "§6.1, A.1",
            "FL-007",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-neural::tests/sensing.rs::pyramid_matches_a_slow_direct_oracle",
        },
        ..entry("positive-box-v1", Role::PyramidFilter, "§6.1", "FL-007")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-neural::tests/sensing.rs::knots_take_the_right_hand_interval_and_edges_are_interior",
        },
        ..entry("log-linear-v1", Role::PyramidBlend, "§6.1", "FL-007")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-neural::tests/controller.rs::hand_set_network_matches_independent_known_answers",
        },
        ..entry(
            "independent-dense-mlp-v1",
            Role::ControllerFamily,
            "§6.2, §6.5",
            "FL-008",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-neural::tests/recurrent.rs::gated_recurrent_controller_matches_independent_oracle_and_stays_bounded",
        },
        ..entry(
            "independent-recurrent-mlp-v1",
            Role::ControllerFamily,
            "§6.2, §17.5, §25.2",
            "FL-054",
        )
    },
    entry(
        "independent-skip-recurrent-mlp-v1",
        Role::ControllerFamily,
        "V3-06",
        "V3-06",
    ),
    entry(
        "independent-cellular-recurrent-mlp-v4",
        Role::ControllerFamily,
        "V4-03",
        "V4-03",
    ),
    entry(
        "independent-cellular-recurrent-mlp-v5",
        Role::ControllerFamily,
        "V5-03",
        "V5-03",
    ),
    entry(
        "independent-protoplasm-mlp-v6",
        Role::ControllerFamily,
        "V6-01",
        "V6-01",
    ),
    entry(
        "independent-excitable-mlp-v7",
        Role::ControllerFamily,
        "V7-01",
        "V7-01",
    ),
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-neural::tests/controller.rs::c16_a_tanh_layer_is_not_an_identity",
        },
        ..entry("tanh", Role::HiddenActivation, "§6.2", "FL-008")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-neural::tests/controller.rs::c11_zero_weights_pass_output_biases_through_a_linear_layer",
        },
        ..entry("linear", Role::OutputActivation, "§6.3", "FL-008")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-genome::tests/genomes.rs::genomes_are_sealed_once_and_shared_read_only",
        },
        ..entry("f32", Role::WeightDtype, "§10.3", "FL-009")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/f16_world.rs::an_f16_world_is_deterministic_and_resumes_bit_for_bit",
        },
        ..entry("f16", Role::WeightDtype, "§10.3", "FL-030")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-neural::tests/controller.rs::accumulation_is_f32_bias_first_in_ascending_input_order",
        },
        ..entry("f32", Role::AccumulationDtype, "§10.3", "FL-008")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-core::tests/core_fixtures.rs::stable_phase_is_identity_mod_interval",
        },
        ..entry(
            "stable-identity",
            Role::PhasePolicy,
            "A.3 item 10",
            "FL-002",
        )
    },
    // FL-009 implements the map from raw words to parameters
    // (`flife_genome::init`); FL-010 the founders' semantic words
    // (`flife_genome::founder`).
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-genome::tests/mutation.rs::founders_are_functions_of_the_seed_and_their_identity",
        },
        ..entry(
            "fan-in-scaled-symmetric-v1",
            Role::Initializer,
            "§7.2, A.3 item 2",
            "FL-010",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-genome::tests/genomes.rs::catalog_is_section_6_4_in_order_under_the_parameter_cap",
        },
        ..entry(
            "dense-104-36-catalog-v1",
            Role::TopologyCatalog,
            "§6.4",
            "FL-009",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/recurrent.rs::recurrent_world_stateful_replay_checkpoint_and_energy_costing",
        },
        ..entry(
            "recurrent-104-36-catalog-v1",
            Role::TopologyCatalog,
            "§6.4, §25.2",
            "FL-054",
        )
    },
    entry(
        "skip-recurrent-64-36-catalog-v1",
        Role::TopologyCatalog,
        "V3-06",
        "V3-06",
    ),
    entry(
        "cellular-28-16-catalog-v4",
        Role::TopologyCatalog,
        "V4-03",
        "V4-03",
    ),
    entry(
        "cellular-36-16-catalog-v5",
        Role::TopologyCatalog,
        "V5-03",
        "V5-03",
    ),
    entry(
        "protoplasm-40-28-catalog-v6",
        Role::TopologyCatalog,
        "V6-01",
        "V6-01",
    ),
    entry(
        "excitable-28-12-catalog-v7",
        Role::TopologyCatalog,
        "V7-01",
        "V7-01",
    ),
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-genome::tests/genomes.rs::equal_depth_widening_preserves_the_parent_function",
        },
        ..entry(
            "overlap-plus-zero-output-v1",
            Role::InheritanceMap,
            "A.3 item 5",
            "FL-009",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-genome::tests/genomes.rs::deepening_inserts_an_identity_bridge",
        },
        ..entry(
            "prefix-and-identity-bridge-v1",
            Role::DepthChangeMap,
            "A.3 item 6",
            "FL-009",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-genome::tests/mutation.rs::topology_changes_choose_uniformly_among_the_other_admitted_members",
        },
        ..entry(
            "uniform-other-catalog-member",
            Role::TargetSelection,
            "A.3 item 4",
            "FL-010",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-core::tests/rng.rs::semantic_blocks_match_numpy",
        },
        ..entry(
            "fnp-philox-semantic-v1",
            Role::MutationRng,
            "§16.2, A.3 item 3",
            "FL-010",
        )
    },
    // Rejection, abandonment and the record are FL-010's. The birth
    // transaction (FL-011) keeps the parent's energy and cooldown and issues
    // no identity for a rejected birth
    // (`flife-engine::tests/emission_births.rs::rejected_births_charge_nothing_and_take_no_identity`).
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-genome::tests/mutation.rs::c16_exhausted_no_op_candidates_reject_the_birth_without_charge",
        },
        ..entry(
            "reject-birth-no-charge",
            Role::ExhaustedProposals,
            "A.3 item 4, C.16",
            "FL-010",
        )
    },
    // FL-007 decodes a closed gate or a zero direction as no proposal;
    // FL-011 charges nothing for it (`flife_engine::emission`).
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/emission_births.rs::no_emission_no_charge_for_closed_gates_zero_directions_and_the_dead",
        },
        ..entry(
            "no-emission-no-charge",
            Role::ZeroDirection,
            "§5.5",
            "FL-011",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/emission_births.rs::emission_spends_the_decoded_fraction_of_the_post_motion_budget",
        },
        ..entry("post-motion", Role::EmissionPosition, "§5.5", "FL-011")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/emission_births.rs::deposits_are_first_sensed_and_absorbed_on_the_next_tick",
        },
        ..entry("next-tick", Role::EmissionVisibility, "§5.5", "FL-011")
    },
    // The birth transaction stamps newborns with birth tick `n + 1`, an
    // invalid held output and zero history; the ordered tick (FL-013) first
    // advances them from that committed state.
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/emission_births.rs::newborns_start_inert_and_join_on_the_next_tick",
        },
        ..entry("next-tick", Role::NewbornActivation, "§6.6, §7.4", "FL-011")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/lifecycle.rs::recycling_returns_the_configured_fraction_with_the_genetic_affinity",
        },
        ..entry("genetic-affinity", Role::CorpseDirection, "§7.6", "FL-012")
    },
    // FL-012 refuses a numerical fault by identity and never collects it as
    // a death (`flife_engine::Population`); the ordered tick stops the run
    // with the committed state preserved (FL-013).
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/world.rs::a_numerical_fault_stops_the_run_and_preserves_the_committed_state",
        },
        ..entry(
            "stop-and-preserve",
            Role::NumericalFaultPolicy,
            "§7.6",
            "FL-013",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/world.rs::a_small_headless_ecology_lives_breeds_mutates_emits_and_dies",
        },
        ..entry("cpu-reference", Role::Backend, "§10.1, §18.1", "FL-013")
    },
    entry("metal-v3", Role::Backend, "V3-09", "V3-09"),
    entry("cuda-v3", Role::Backend, "V3-10", "V3-10"),
    entry("metal-v4", Role::Backend, "V4-06", "V4-06"),
    entry("cuda-v4", Role::Backend, "V4-07", "V4-07"),
    entry("metal-v5", Role::Backend, "V5-06", "V5-06"),
    entry("metal-v6", Role::Backend, "V6-02", "V6-02"),
    entry("metal-v7", Role::Backend, "V7-02", "V7-02"),
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-engine::tests/world.rs::c7_compact_and_free_list_worlds_publish_the_same_epochs",
        },
        ..entry("qualified-reference", Role::Determinism, "§16.1", "FL-013")
    },
    // FL-008: F32 bias-first accumulation in ascending input order with no
    // implicit FMA contraction, and `flife-core::numerics::tanh` rounded once
    // to F32.
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-neural::tests/controller.rs::accumulation_is_f32_bias_first_in_ascending_input_order",
        },
        ..entry("specified", Role::MathMode, "§10.3, A.1", "FL-008")
    },
    // FL-036: `flife_runtime::open_journaled` over `flife-store`'s
    // FrankenSQLite command journal. An acceptance, cancellation or outcome
    // is relied on only once the journal's receipt says it is durable, and a
    // process killed at each point of C.14's energy brush recovers with the
    // brush applied once.
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-store::tests/journal.rs::c14_a_crash_at_each_point_recovers_and_a_retry_applies_once",
        },
        ..entry(
            "write-ahead-before-apply",
            Role::CommandDurability,
            "§12.3",
            "FL-036",
        )
    },
    // §12.3's labelled best-effort mode: the session owner holds acceptance
    // in memory and acknowledges it as volatile, lost if the process ends
    // (FL-014). The write-ahead journal above is FL-036's.
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-runtime::tests/session.rs::the_session_admits_volatile_in_memory_and_write_ahead_needs_a_journal",
        },
        ..entry(
            "volatile-in-memory",
            Role::CommandDurability,
            "§12.3",
            "FL-014",
        )
    },
    // FL-017's render feed takes the drop arm. When every slot is leased or
    // displayable it skips the boundary, keeps the last displayable epoch
    // and retries when a lease is released. The world is never touched. An
    // observer whose retention competes with the world's own resources
    // takes the pause arm at a committed boundary. Its first instances are
    // FL-021's inspector snapshots and FL-038's checkpoint pages.
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-runtime::tests/observation.rs::retained_leases_skip_epochs_but_never_change_the_world",
        },
        ..entry(
            "drop-observer-or-pause-unchanged-world",
            Role::ObserverPressure,
            "§7.5, §9.5",
            "FL-017",
        )
    },
    // FL-018: `flife-manim`'s native bulk-world adapter over FrankenManim's
    // `ThreeDJob` and `ThreeDRenderer` (CPU and Metal offscreen/window routes).
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-manim::tests/frame_bytes.rs::a_frames_preparation_is_within_the_views_limit",
        },
        ..entry("franken-manim", Role::PresentationEngine, "§13.1", "FL-018")
    },
    // FL-019's colour mappings: each a fixed function of one render-epoch
    // row (flife-manim's `mapping` module).
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-manim::tests/mapping.rs::categorical_palettes_are_distinct_and_luminous",
        },
        ..entry("founder-lineage-v1", Role::ColorMapping, "§13.4", "FL-019")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-manim::tests/mapping.rs::energy_maps_through_a_fixed_saturating_scale",
        },
        ..entry("energy-lightness-v1", Role::ColorMapping, "§13.4", "FL-019")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-manim::tests/mapping.rs::generations_map_logarithmically_up_to_a_fixed_scale",
        },
        ..entry("generation-log-v1", Role::ColorMapping, "§13.4", "FL-019")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-manim::tests/mapping.rs::motion_hue_is_the_heading_and_its_strength_the_speed",
        },
        ..entry("motion-heading-v1", Role::ColorMapping, "§13.4", "FL-019")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-manim::tests/mapping.rs::categorical_palettes_are_distinct_and_luminous",
        },
        ..entry("topology-catalog-v1", Role::ColorMapping, "§13.4", "FL-019")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-manim::tests/mapping.rs::affinity_is_a_fixed_projection_with_its_recorded_matrix_and_scale",
        },
        ..entry(
            "affinity-projection-v1",
            Role::ColorMapping,
            "§13.4",
            "FL-019",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-manim::tests/mapping.rs::lineage_energy_keeps_the_lineage_hue_and_lightens_with_energy",
        },
        ..entry(
            "founder-lineage-energy-v1",
            Role::ColorMapping,
            "§13.4",
            "FL-019",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-manim::tests/v2_visual_mappings.rs::cell_state_and_polarity_color_mapping_finite_and_distinct",
        },
        ..entry("cell-state-v1", Role::ColorMapping, "V2-16", "V2-16")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-manim::tests/v2_visual_mappings.rs::cell_state_and_polarity_color_mapping_finite_and_distinct",
        },
        ..entry("polarity-v1", Role::ColorMapping, "V2-16", "V2-16")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-manim::tests/v3_cellular.rs::v3_08_inv09_rendering_at_all_zooms_and_styles_never_changes_world_state",
        },
        ..entry("cellular-v3", Role::ColorMapping, "V3-08", "V3-08")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-manim::tests/v3_cellular.rs::v3_08_inv09_rendering_at_all_zooms_and_styles_never_changes_world_state",
        },
        ..entry("epigenetic-v3", Role::ColorMapping, "V3-08", "V3-08")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-studio::tests/cellular_live.rs::cellular_studio_offscreen_runs_live_metal_v4_and_renders_non_empty_frames",
        },
        ..entry("expressed-v4", Role::ColorMapping, "V4-05", "V4-05")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-studio::tests/cellular_live.rs::cellular_studio_offscreen_runs_live_metal_v5_and_renders_non_empty_frames",
        },
        ..entry("darkfield-v5", Role::ColorMapping, "V5-05", "V5-05")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-studio::tests/cellular_live.rs::cellular_studio_offscreen_runs_live_metal_v6_and_renders_non_empty_frames",
        },
        ..entry("protoplasm-v6", Role::ColorMapping, "V6-03", "V6-03")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-studio::tests/cellular_live.rs::cellular_studio_offscreen_runs_live_metal_v7_and_renders_non_empty_frames",
        },
        ..entry("darkfield-v7", Role::ColorMapping, "V7-03", "V7-03")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-backend-metal::tests/v8_metal.rs::a_reopened_world_has_its_colours_before_its_first_tick",
        },
        ..entry("channel-voronoi-v8", Role::ColorMapping, "V8-05", "V8-05")
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-render::tests/interpolation.rs::interpolation_follows_each_organism_on_its_true_path_across_the_seams",
        },
        ..entry(
            "committed-states-one-epoch-late",
            Role::Interpolation,
            "§13.5, C.15",
            "FL-020",
        )
    },
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-studio::tests/timeline.rs::a_recorded_session_replays_frame_for_frame",
        },
        ..entry(
            "simulation-time",
            Role::RecordingClock,
            "§12.2, §13.8",
            "FL-023",
        )
    },
    // FL-036: `flife-store`'s FrankenSQLite run catalog, command journal and
    // experiment catalog (`fsqlite` native engine).
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-store::tests/journal.rs::the_catalog_journals_idempotently_with_distinct_watermarks",
        },
        ..entry("frankensqlite", Role::PersistenceCatalog, "§16.6", "FL-036")
    },
    // FL-037: `flife run --run-dir` and `flife resume`. The client takes no
    // step while a checkpoint is taken and published to the chunk store, so
    // the committed world cannot move under it; a run stopped by a damaged
    // newest checkpoint or by SIGKILL resumes to the uninterrupted run's
    // digest and final checkpoint bytes. Since FL-038 the checkpoint streams
    // into the store a page at a time from the borrowed world, holding at
    // most `flife_cli::CHECKPOINT_FIXED_BYTES` beyond it.
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-cli::tests/resume.rs::a_run_resumes_from_its_newest_restorable_checkpoint_to_the_uninterrupted_state",
        },
        ..entry(
            "pause-and-stream",
            Role::CheckpointMode,
            "§16.5, A.2",
            "FL-037",
        )
    },
    // FL-038: the encoder hands pages to a writer thread through a queue
    // holding at most `[execution] checkpoint_retained_bytes`, and the run
    // steps on once the last page is queued; one checkpoint in flight at a
    // time. Admitted against the memory `maximum_total_bytes` leaves after
    // the genome cap, falling back to `pause-and-stream` with its reason.
    // Its checkpoints are byte-identical to `pause-and-stream`'s.
    AlgorithmEntry {
        status: Status::Implemented {
            evidence: "test:flife-cli::tests/checkpoint_memory.rs::each_mode_stores_the_same_checkpoints_within_its_admitted_peak",
        },
        ..entry(
            "bounded-background",
            Role::CheckpointMode,
            "§16.5, §19.4, A.2",
            "FL-038",
        )
    },
];

/// Resolve `name` for `role`.
///
/// # Errors
/// [`CoreError::UnknownAlgorithm`] when no entry has this name and role.
pub fn lookup(role: Role, name: &str) -> Result<&'static AlgorithmEntry, CoreError> {
    REGISTRY
        .iter()
        .find(|entry| entry.role == role && entry.name == name)
        .ok_or_else(|| CoreError::UnknownAlgorithm {
            role: role.key(),
            name: name.to_owned(),
        })
}

/// Bytes per element of a registered dtype name.
#[must_use]
pub fn dtype_bytes(name: &str) -> Option<u64> {
    match name {
        "f32" => Some(4),
        "f16" => Some(2),
        _ => None,
    }
}
