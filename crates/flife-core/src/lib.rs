//! FrankenLife core contracts (FL-002; plan §18.1, §18.3).
//!
//! - [`ids`]: stable identities and epoch identifiers. They are never
//!   storage slots, never reused, and overflow is refused.
//! - [`clock`]: integer ticks, the rational timestep, exact seconds-to-ticks
//!   conversion, and stable controller phases.
//! - [`units`]: the unit of every numeric schema quantity.
//! - [`error`]: distinct failure classes.
//! - [`registry`]: every named algorithm, policy and dtype a configuration
//!   may use, with its contract, owner and status.
//! - [`config`], [`schema`], [`validate`](mod@validate), [`canonical`]: the
//!   `frankenlife.config.v1` configuration, its table of units and bounds,
//!   the A.2 validator and the canonical serialization with its hash.
//! - [`checkpoint`]: the versioned, hashed checkpoint container and its
//!   bounded byte codecs (FL-016).
//! - [`descriptor`]: the model descriptor and its identity hash.
//! - [`model`]: fixed facts of `field-ecology-v1` and checked capacity
//!   arithmetic.
//! - [`ledger`]: the global energy ledger (INV-03), its residual budget,
//!   and per-organism energy budgets that never spend twice (INV-05).
//! - [`numerics`]: host-independent `exp`, `exp(−x)`, `1 − exp(−x)`, `tanh`,
//!   `sigmoid`, `log₂`, `ln` and turn-angle sine and cosine for the reference
//!   numerical profile.
//! - [`pool`]: cached private Rayon worker pools sized to the exact
//!   `workers - 1` thread budget (caller plus pool = `workers`), with panic
//!   isolation and zero interference with Rayon's global thread pool.
//! - [`rng`]: `fnp-philox-semantic-v1`, semantically addressed Philox words
//!   and the uniform, choice and Box–Muller conventions (FL-010).
//! - [`binary16`]: the compact-F16 profile's weights, exact widening and
//!   the declared rounding from F64 (plan §10.3).

#![forbid(unsafe_code)]

pub mod binary16;
pub mod branching;
pub mod canonical;
pub mod checkpoint;
pub mod clock;
pub mod config;
pub mod descriptor;
pub mod error;
pub mod ids;
pub mod ledger;
pub mod memory;
pub mod model;
pub mod numerics;
pub mod pool;
pub mod registry;
#[cfg(feature = "resident-memory")]
pub mod resident;
pub mod rng;
pub mod schema;
pub mod units;
pub mod v2;
pub mod v3;
pub mod v4;
pub mod v5;
pub mod v6;
pub mod v7;
pub mod v8;
pub mod validate;

pub use branching::{BRANCH_PARAMETER_KEYS, branch_config_changes};
pub use canonical::{Sha256Digest, Sha256Stream};
pub use clock::{Tick, TickSpan, TimeStep};
pub use config::RunConfig;
pub use descriptor::ModelDescriptor;
pub use error::{ConfigIssue, CoreError};
pub use ledger::{
    CompensatedSum, EnergyBudget, EnergyLedger, Flow, FlowClass, Holdings, Ledger, LedgerLog,
    LedgerReport, LedgerState, Payment, ResidualBudget, TickClosure, TickLedger, Transfer,
};
pub use v2::{FeatureOverride, V2Abi, V2Config, V2Feature, V2Profile, apply_feature_overrides};
pub use v3::{V3Abi, V3Config, V3Feature, WORLD_V3_CHUNK_VERSION};
pub use v4::{V4Abi, V4Config, V4Feature, WORLD_V4_CHUNK_VERSION};
pub use v5::{V5Abi, V5Config, V5Feature, WORLD_V5_CHUNK_VERSION};
pub use v6::{V6Abi, V6Config, V6Feature, WORLD_V6_CHUNK_VERSION};
pub use v7::{V7Abi, V7Config, V7Feature, WORLD_V7_CHUNK_VERSION};
pub use v8::{V8Config, V8Number, WORLD_V8_CHUNK_VERSION};
pub use validate::{ValidatedConfig, ValidationReport, validate};
