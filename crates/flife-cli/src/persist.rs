//! Run directories: checkpointed, resumable runs (FL-037; plan §12.3,
//! §16.3–§16.7, Appendix C.13 and C.14).
//!
//! A run directory holds one headless run:
//! - `config.toml`: the configuration's canonical TOML, whose SHA-256 is
//!   the run's configuration hash;
//! - `catalog.db`: FL-036's run catalog and command journal, recording the
//!   run under that hash;
//! - `store/`: FL-035's chunk store of the run's checkpoints.
//!
//! [`crate::run_with`] with a [`Persistence`] creates one, opens a
//! `write-ahead-before-apply` session through the command journal (a
//! `volatile-in-memory` one in memory), and publishes a checkpoint at every
//! multiple of `checkpoint_every` (the founding tick included) and at the
//! end, each indexed in the catalog, keeping the configuration's
//! `retain_recent_checkpoints` newest. [`resume`] recovers the newest
//! checkpoint that loads and restores to this configuration (or the founding
//! world), replays the journal past it, and continues to the requested tick:
//! a resumed run reaches exactly the state of the uninterrupted one. A run
//! that reaches its tick suspends its session rather than closing it, so a
//! command still pending stays pending, in the final checkpoint and the
//! journal alike, and applies when the run is resumed past its tick.
//!
//! A run directory made by [`crate::branch()`] (FL-039) is a branch: its
//! catalog records a session other than [`RUN_SESSION`] and the fork it
//! descends from, and it resumes only from a checkpoint of that session.
//! It has no founding world of its own to fall back to. Nor has a
//! transplant ([`crate::transplant()`], FL-042), whose founding checkpoint
//! holds a host grafted with a package: only a run of [`RUN_SESSION`]
//! falls back to the world its configuration founds.
//!
//! Checkpoints are taken in the configuration's `checkpoint_mode`
//! ([`crate::checkpointing`], FL-038): `pause-and-stream` encodes the
//! committed world straight into the chunk store a page at a time while the
//! client takes no step; `bounded-background` hands the pages to a writer
//! thread through a queue bounded by `checkpoint_retained_bytes` and steps
//! on once every page is queued. Either way the session takes no step while
//! the world is encoded, so the committed world cannot move under it, and a
//! checkpoint is taken only once every journal record has its receipt.
//! Retention keeps the newest checkpoints the store verifies (seal, lengths
//! and hashes, read a buffer at a time); resuming restores them.
//!
//! [`Checkpoints`] is public so that another client of a session (the
//! Studio's `--run`, FL-024) keeps a run directory the same way: a
//! `pause-and-stream` checkpoint is encoded, committed, verified, indexed
//! and retained on the session's own task, at its committed boundary, so
//! it is safe while the session runs.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use asupersync::Cx;

use flife_backend_metal::ControllerChoice;
use flife_core::canonical::{Sha256Digest, Sha256Stream};
use flife_core::checkpoint::{CheckpointManifest, CheckpointReader, ChunkFamily, ChunkSink as _};
use flife_core::ids::{CommandId, OrganismId, SessionId};
use flife_core::{CoreError, Tick, ValidatedConfig};
use flife_engine::{
    Disposition, FieldCarrier, Intervention, MATERIAL_CHANNELS, NumericalProfile, TRAIL_CHANNELS,
    World,
};
use flife_runtime::{
    Admission, Boundary, CancelReason, Cancellation, Command, CommandBook, Durability, Fork,
    Journal, JournalReplay, JournalWriter, Restored, SESSION_CHECKPOINT_CHUNKS, SessionConfig,
    SessionHandle, SessionOwner, Target, checkpoint_into, open_journaled, open_restored,
    restore_from,
};
use flife_store::{ChunkStore, CommandJournal, IndexedCheckpoint, Publication, Stream};
use serde::{Deserialize, Serialize};

use crate::checkpointing::{
    CheckpointAdmission, CheckpointMode, Message, Producer, Queue, WRITER_STOPPED, admit,
};

use crate::run::{
    CheckpointAt, ControllerSummary, Finished, JournalMarks, Plan, RUN_SCHEMA, RUN_SESSION, Record,
    SkippedCheckpoint, Until, drive, finish, found, start, tracker, with_memory,
};

pub use flife_store::Durability as StoreDurability;

/// The run's configuration, as canonical TOML.
pub const CONFIG_FILE: &str = "config.toml";
/// The run catalog and command journal.
pub const CATALOG_FILE: &str = "catalog.db";
/// The chunk store of the run's checkpoints.
pub const STORE_DIR: &str = "store";
/// The run's Appendix B.1 manifest (`frankenlife.run-manifest.v1`).
pub const MANIFEST_FILE: &str = "manifest.json";

/// Where and how a run keeps itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Persistence {
    /// The run directory.
    pub run_dir: PathBuf,
    /// Publish a checkpoint at every multiple of this tick; zero for only
    /// the last one.
    pub checkpoint_every: u64,
    /// How checkpoints are published: `power-loss` flushes before each
    /// commit point, `process-crash` relies on atomic renames.
    pub durability: StoreDurability,
    /// How checkpoints are taken (FL-038). No result depends on it.
    pub mode: CheckpointMode,
    /// The most page bytes a `bounded-background` checkpoint retains.
    pub retained_bytes: u64,
}

impl Persistence {
    /// `config`'s persistence in `run_dir`: a checkpoint every
    /// `[persistence] checkpoint_interval_simulation_seconds`, rounded up
    /// to whole ticks, flushed against power loss, taken in
    /// `[persistence] checkpoint_mode` with `[execution]
    /// checkpoint_retained_bytes`.
    #[must_use]
    pub fn new(run_dir: impl Into<PathBuf>, config: &ValidatedConfig) -> Self {
        let config_values = config.config();
        Self {
            run_dir: run_dir.into(),
            checkpoint_every: config.report().checkpoint_interval_ticks.get(),
            durability: StoreDurability::PowerLoss,
            mode: CheckpointMode::from_name(&config_values.persistence.checkpoint_mode),
            retained_bytes: config_values.execution.checkpoint_retained_bytes,
        }
    }
}

/// A command scheduled from the command line: `amount` energy into field
/// cell `cell` at committed tick `tick` (FL-014's `InjectEnergy`). Written
/// `TICK:X,Y:AMOUNT`.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Injection {
    /// The committed tick whose boundary it applies at.
    pub tick: u64,
    /// The field cell, `[x, y]`.
    pub cell: [u32; 2],
    /// The energy added.
    pub amount: f64,
}

impl FromStr for Injection {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let bad = || format!("`{text}` is not TICK:X,Y:AMOUNT");
        let mut parts = text.split(':');
        let (Some(tick), Some(cell), Some(amount), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(bad());
        };
        let (x, y) = cell.split_once(',').ok_or_else(bad)?;
        Ok(Self {
            tick: tick.trim().parse().map_err(|_| bad())?,
            cell: [
                x.trim().parse().map_err(|_| bad())?,
                y.trim().parse().map_err(|_| bad())?,
            ],
            amount: amount.trim().parse().map_err(|_| bad())?,
        })
    }
}

/// A material brush scheduled from the command line: `amount` energy with
/// the signed composition `direction` into field cell `cell` at committed
/// tick `tick` (FL-022's `InjectMaterial`). Written `TICK:X,Y:AMOUNT:K=V,…`:
/// the direction's nonzero channels, each channel index `K` below
/// [`MATERIAL_CHANNELS`] named at most once, every other channel zero.
/// Admission checks the norm.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    /// The committed tick whose boundary it applies at.
    pub tick: u64,
    /// The field cell, `[x, y]`.
    pub cell: [u32; 2],
    /// The energy to add.
    pub amount: f64,
    /// The composition per unit energy, channel by channel.
    pub direction: [f64; MATERIAL_CHANNELS],
}

impl FromStr for Material {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let bad = || {
            format!(
                "`{text}` is not TICK:X,Y:AMOUNT:K=V,… (channels K below {MATERIAL_CHANNELS}, \
                 each at most once)"
            )
        };
        let mut parts = text.split(':');
        let (Some(tick), Some(cell), Some(amount), Some(channels), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            return Err(bad());
        };
        let (x, y) = cell.split_once(',').ok_or_else(bad)?;
        let direction = parse_direction(channels).ok_or_else(bad)?;
        Ok(Self {
            tick: tick.trim().parse().map_err(|_| bad())?,
            cell: [
                x.trim().parse().map_err(|_| bad())?,
                y.trim().parse().map_err(|_| bad())?,
            ],
            amount: amount.trim().parse().map_err(|_| bad())?,
            direction,
        })
    }
}

/// A region energy brush: `amount` is the total ecological energy shared
/// among cell centres in the periodic disk, not an amount per cell. A disk
/// containing no cell centre uses its centre's containing cell. Written
/// `TICK:X,Y:RADIUS:AMOUNT`, with centre and radius in world units.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RegionInjection {
    /// The committed tick whose boundary it applies at.
    pub tick: u64,
    /// The disk's centre in world units.
    pub center: [f64; 2],
    /// The disk's radius in world units.
    pub radius: f64,
    /// Total energy to add across the disk.
    pub amount: f64,
}

impl FromStr for RegionInjection {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let bad = || format!("`{text}` is not TICK:X,Y:RADIUS:AMOUNT");
        let mut parts = text.split(':');
        let (Some(tick), Some(center), Some(radius), Some(amount), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            return Err(bad());
        };
        let (x, y) = center.split_once(',').ok_or_else(bad)?;
        Ok(Self {
            tick: tick.trim().parse().map_err(|_| bad())?,
            center: [
                x.trim().parse().map_err(|_| bad())?,
                y.trim().parse().map_err(|_| bad())?,
            ],
            radius: radius.trim().parse().map_err(|_| bad())?,
            amount: amount.trim().parse().map_err(|_| bad())?,
        })
    }
}

/// A region material brush: the same total-energy disk as
/// [`RegionInjection`], carrying an admissible signed chemical direction.
/// Written `TICK:X,Y:RADIUS:AMOUNT:K=V,…`; admission checks the geometry,
/// energy and direction norm before any tick is prepared.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RegionMaterial {
    /// The committed tick whose boundary it applies at.
    pub tick: u64,
    /// The disk's centre in world units.
    pub center: [f64; 2],
    /// The disk's radius in world units.
    pub radius: f64,
    /// Total energy to add across the disk.
    pub amount: f64,
    /// The composition per unit energy, channel by channel.
    pub direction: [f64; MATERIAL_CHANNELS],
}

impl FromStr for RegionMaterial {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let bad = || {
            format!(
                "`{text}` is not TICK:X,Y:RADIUS:AMOUNT:K=V,… \
                 (channels K below {MATERIAL_CHANNELS}, each at most once)"
            )
        };
        let (region, channels) = text.rsplit_once(':').ok_or_else(bad)?;
        let region: RegionInjection = region.parse().map_err(|_| bad())?;
        Ok(Self {
            tick: region.tick,
            center: region.center,
            radius: region.radius,
            amount: region.amount,
            direction: parse_direction(channels).ok_or_else(bad)?,
        })
    }
}

/// A total-energy disk brush for the eight-component V2 trail carrier.
/// Written `TICK:X,Y:RADIUS:AMOUNT:K=V,…`; `0=0` adds neutral trail energy.
/// Admission checks geometry, energy, direction and the world's carrier layout.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RegionTrail {
    /// The committed tick whose boundary it applies at.
    pub tick: u64,
    /// The disk's centre in world units.
    pub center: [f64; 2],
    /// The disk's radius in world units.
    pub radius: f64,
    /// Total energy to add across the disk.
    pub amount: f64,
    /// Local trail components per unit energy.
    pub direction: [f64; TRAIL_CHANNELS],
}

impl FromStr for RegionTrail {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let bad = || {
            format!(
                "`{text}` is not TICK:X,Y:RADIUS:AMOUNT:K=V,… \
                 (trail channels K below {TRAIL_CHANNELS}, each at most once)"
            )
        };
        let (region, channels) = text.rsplit_once(':').ok_or_else(bad)?;
        let region: RegionInjection = region.parse().map_err(|_| bad())?;
        Ok(Self {
            tick: region.tick,
            center: region.center,
            radius: region.radius,
            amount: region.amount,
            direction: parse_direction(channels).ok_or_else(bad)?,
        })
    }
}

/// Remove a fraction of one carrier's energy and moments inside a periodic disk.
/// Written `TICK:CARRIER:X,Y:RADIUS:FRACTION`, with `nutrient` or `trail` as the
/// carrier. Zero leaves the field unchanged; one erases that carrier in the disk.
/// Actual removed energy is recorded as external removal, without removing organisms.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RegionFieldRemoval {
    /// The committed tick whose boundary it applies at.
    pub tick: u64,
    /// The independent field carrier to deplete.
    #[serde(with = "field_carrier")]
    pub carrier: FieldCarrier,
    /// The disk's centre in world units.
    pub center: [f64; 2],
    /// The disk's radius in world units.
    pub radius: f64,
    /// Finite fraction of each selected cell's carrier to remove, in `0..=1`.
    pub fraction: f64,
}

mod field_carrier {
    use flife_engine::FieldCarrier;
    use serde::{Deserialize, Deserializer, Serializer};

    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde field serializers require a borrowed value"
    )]
    pub(super) fn serialize<S: Serializer>(
        carrier: &FieldCarrier,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(carrier.name())
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<FieldCarrier, D::Error> {
        let name = String::deserialize(deserializer)?;
        FieldCarrier::from_name(&name)
            .ok_or_else(|| serde::de::Error::unknown_variant(&name, &["nutrient", "trail"]))
    }
}

impl FromStr for RegionFieldRemoval {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let bad = || {
            format!(
                "`{text}` is not TICK:CARRIER:X,Y:RADIUS:FRACTION \
                 (CARRIER nutrient or trail; finite FRACTION in 0..=1)"
            )
        };
        let mut parts = text.split(':');
        let (Some(tick), Some(carrier), Some(center), Some(radius), Some(fraction), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            return Err(bad());
        };
        let (x, y) = center.split_once(',').ok_or_else(bad)?;
        let fraction: f64 = fraction.trim().parse().map_err(|_| bad())?;
        if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
            return Err(bad());
        }
        Ok(Self {
            tick: tick.trim().parse().map_err(|_| bad())?,
            carrier: FieldCarrier::from_name(carrier.trim()).ok_or_else(bad)?,
            center: [
                x.trim().parse().map_err(|_| bad())?,
                y.trim().parse().map_err(|_| bad())?,
            ],
            radius: radius.trim().parse().map_err(|_| bad())?,
            fraction,
        })
    }
}

/// A source edit scheduled at a committed boundary, written
/// `TICK:SOURCE:POWER:K=V,…`. `SOURCE` is the stable zero-based source index;
/// `power` replaces its energy per second and `direction` replaces all
/// composition channels (unspecified channels are zero). At least one
/// channel must be written; `0=0` explicitly requests a zero composition.
/// The edit moves no energy itself. Subsequent source deposition uses the
/// replacement through the ordinary `source-power` ledger flow.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SourceEdit {
    /// The committed tick whose boundary it applies at.
    pub tick: u64,
    /// The stable zero-based source index.
    pub source: u32,
    /// Replacement power in energy per second: finite and nonnegative.
    pub power: f64,
    /// Replacement composition per unit energy, with norm at most one.
    pub direction: [f64; MATERIAL_CHANNELS],
}

impl FromStr for SourceEdit {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let bad = || {
            format!(
                "`{text}` is not TICK:SOURCE:POWER:K=V,… (zero-based source; channels K below \
                 {MATERIAL_CHANNELS}, each at most once)"
            )
        };
        let mut parts = text.split(':');
        let (Some(tick), Some(source), Some(power), Some(channels), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            return Err(bad());
        };
        Ok(Self {
            tick: tick.trim().parse().map_err(|_| bad())?,
            source: source.trim().parse().map_err(|_| bad())?,
            power: power.trim().parse().map_err(|_| bad())?,
            direction: parse_direction(channels).ok_or_else(bad)?,
        })
    }
}

/// A persistent source-path translation, written `TICK:SOURCE:DX,DY`.
/// Displacements are signed world units and compose on the torus in
/// command order. The first affected deposition is the midpoint of the
/// step starting at `tick`; motion, chemistry and power stay unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SourceShift {
    /// The committed tick whose boundary it applies at.
    pub tick: u64,
    /// The stable zero-based source index.
    pub source: u32,
    /// Signed world-unit displacement, x then y.
    pub displacement: [f64; 2],
}

impl FromStr for SourceShift {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let bad = || format!("`{text}` is not TICK:SOURCE:DX,DY (zero-based source)");
        let mut parts = text.split(':');
        let (Some(tick), Some(source), Some(displacement), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(bad());
        };
        let (x, y) = displacement.split_once(',').ok_or_else(bad)?;
        Ok(Self {
            tick: tick.trim().parse().map_err(|_| bad())?,
            source: source.trim().parse().map_err(|_| bad())?,
            displacement: [
                x.trim().parse().map_err(|_| bad())?,
                y.trim().parse().map_err(|_| bad())?,
            ],
        })
    }
}

/// Parse each explicitly named channel once. Semantic limits are checked
/// against the world at command admission, just as for numeric CLI fields.
fn parse_direction<const N: usize>(channels: &str) -> Option<[f64; N]> {
    let mut direction = [0.0; N];
    let mut named = [false; N];
    for entry in channels.split(',') {
        let (channel, value) = entry.split_once('=')?;
        let channel: usize = channel.trim().parse().ok()?;
        let slot = named.get_mut(channel)?;
        if *slot {
            return None;
        }
        *slot = true;
        direction[channel] = value.trim().parse().ok()?;
    }
    Some(direction)
}

/// A removal scheduled from the command line: every organism within
/// `radius` world units of `center` at committed tick `tick` dies, its
/// energy treated by `disposition` (FL-022's `RemoveOrganisms`). Written
/// `TICK:X,Y:RADIUS:DISPOSITION`, the disposition `remove`, `dissipate` or
/// `recycle`.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Removal {
    /// The committed tick whose boundary it applies at.
    pub tick: u64,
    /// The disk's centre in world units, `[x, y]`.
    pub center: [f64; 2],
    /// The disk's radius in world units.
    pub radius: f64,
    /// What becomes of each removed organism's energy.
    #[serde(with = "disposition_name")]
    pub disposition: Disposition,
}

/// Keep the command wire format in the CLI layer; the engine owns the
/// disposition's names and validation without depending on serde.
mod disposition_name {
    use flife_engine::Disposition;
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        value: &Disposition,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(value.name())
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Disposition, D::Error> {
        let name = String::deserialize(deserializer)?;
        Disposition::from_name(&name).ok_or_else(|| {
            serde::de::Error::unknown_variant(&name, &["remove", "dissipate", "recycle"])
        })
    }
}

impl FromStr for Removal {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let bad = || {
            format!("`{text}` is not TICK:X,Y:RADIUS:DISPOSITION (remove, dissipate or recycle)")
        };
        let mut parts = text.split(':');
        let (Some(tick), Some(center), Some(radius), Some(disposition), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            return Err(bad());
        };
        let (x, y) = center.split_once(',').ok_or_else(bad)?;
        Ok(Self {
            tick: tick.trim().parse().map_err(|_| bad())?,
            center: [
                x.trim().parse().map_err(|_| bad())?,
                y.trim().parse().map_err(|_| bad())?,
            ],
            radius: radius.trim().parse().map_err(|_| bad())?,
            disposition: Disposition::from_name(disposition.trim()).ok_or_else(bad)?,
        })
    }
}

/// A seeded introduction scheduled from the command line: `count` new
/// organisms, each endowed with `energy`, placed in field cell `cell` at the
/// end of committed tick `tick` (FL-022's `IntroduceOrganisms`). Written
/// `TICK:X,Y:COUNT:ENERGY`.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Introduction {
    /// The committed tick whose boundary it applies at.
    pub tick: u64,
    /// The field cell, `[x, y]`.
    pub cell: [u32; 2],
    /// How many organisms.
    pub count: u32,
    /// Each one's endowment.
    pub energy: f64,
}

impl FromStr for Introduction {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let bad = || format!("`{text}` is not TICK:X,Y:COUNT:ENERGY");
        let mut parts = text.split(':');
        let (Some(tick), Some(cell), Some(count), Some(energy), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            return Err(bad());
        };
        let (x, y) = cell.split_once(',').ok_or_else(bad)?;
        Ok(Self {
            tick: tick.trim().parse().map_err(|_| bad())?,
            cell: [
                x.trim().parse().map_err(|_| bad())?,
                y.trim().parse().map_err(|_| bad())?,
            ],
            count: count.trim().parse().map_err(|_| bad())?,
            energy: energy.trim().parse().map_err(|_| bad())?,
        })
    }
}

/// Copies of a chosen organism's genome introduced as new external founders.
/// Written `TICK:DONOR:X,Y:COUNT:ENERGY`. The donor is resolved in the
/// committed population at `tick`; if absent, the introduction applies zero.
/// Each clone receives fresh mutable state and its own identity and lineage.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CloneIntroduction {
    /// The committed tick whose boundary it applies at.
    pub tick: u64,
    /// Stable identity of the organism whose immutable genome is copied.
    pub donor: u64,
    /// The destination field cell, `[x, y]`.
    pub cell: [u32; 2],
    /// How many independent copies to introduce, all or none.
    pub count: u32,
    /// Declared external energy endowed to each clone.
    pub energy: f64,
}

impl FromStr for CloneIntroduction {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let bad = || format!("`{text}` is not TICK:DONOR:X,Y:COUNT:ENERGY");
        let mut parts = text.splitn(3, ':');
        let (Some(tick), Some(donor), Some(introduction)) =
            (parts.next(), parts.next(), parts.next())
        else {
            return Err(bad());
        };
        let introduction: Introduction = format!("{tick}:{introduction}")
            .parse()
            .map_err(|_| bad())?;
        Ok(Self {
            tick: introduction.tick,
            donor: donor.trim().parse().map_err(|_| bad())?,
            cell: introduction.cell,
            count: introduction.count,
            energy: introduction.energy,
        })
    }
}

/// A command scheduled from the command line or an experiment condition.
/// Its TOML/JSON representation is a flat table with `kind`, `tick` and
/// the intervention's fields. Material directions contain all 32 channels.
/// Three variants carry those components, so no variant is much larger than
/// the next and the command stays `Copy`.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum ScheduledCommand {
    /// Energy into a field cell.
    #[serde(rename = "inject-energy")]
    Inject(Injection),
    /// Energy with a composition into a field cell.
    #[serde(rename = "inject-material")]
    Material(Material),
    /// Total energy across a disk in world coordinates.
    #[serde(rename = "inject-energy-region")]
    InjectRegion(RegionInjection),
    /// Total energy with a composition across a disk.
    #[serde(rename = "inject-material-region")]
    MaterialRegion(RegionMaterial),
    /// Total energy and eight local components in the trail carrier.
    #[serde(rename = "inject-trail-region")]
    TrailRegion(RegionTrail),
    /// Remove a fraction of one carrier without removing organisms.
    #[serde(rename = "remove-field-region")]
    RemoveFieldRegion(RegionFieldRemoval),
    /// Replace one source's power and composition at a tick boundary.
    #[serde(rename = "edit-source")]
    EditSource(SourceEdit),
    /// Translate one source's moving path, preserving its other settings.
    #[serde(rename = "shift-source")]
    ShiftSource(SourceShift),
    /// Organisms out of a disk.
    #[serde(rename = "remove-organisms")]
    Remove(Removal),
    /// New organisms into a field cell.
    #[serde(rename = "introduce-organisms")]
    Introduce(Introduction),
    /// Independent copies of a chosen donor's genome, with external endowments.
    #[serde(rename = "introduce-clones")]
    IntroduceClones(CloneIntroduction),
}

impl ScheduledCommand {
    /// The committed tick whose boundary it applies at.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        match self {
            Self::Inject(injection) => injection.tick,
            Self::Material(material) => material.tick,
            Self::InjectRegion(region) => region.tick,
            Self::MaterialRegion(region) => region.tick,
            Self::TrailRegion(region) => region.tick,
            Self::RemoveFieldRegion(region) => region.tick,
            Self::EditSource(edit) => edit.tick,
            Self::ShiftSource(shift) => shift.tick,
            Self::Remove(removal) => removal.tick,
            Self::Introduce(introduction) => introduction.tick,
            Self::IntroduceClones(introduction) => introduction.tick,
        }
    }

    /// Its canonical intervention.
    #[must_use]
    pub const fn intervention(&self) -> Intervention {
        match *self {
            Self::Inject(Injection { cell, amount, .. }) => {
                Intervention::InjectEnergy { cell, amount }
            }
            Self::Material(Material {
                cell,
                amount,
                direction,
                ..
            }) => Intervention::InjectMaterial {
                cell,
                amount,
                direction,
            },
            Self::InjectRegion(RegionInjection {
                center,
                radius,
                amount,
                ..
            }) => Intervention::InjectEnergyRegion {
                center,
                radius,
                amount,
            },
            Self::MaterialRegion(RegionMaterial {
                center,
                radius,
                amount,
                direction,
                ..
            }) => Intervention::InjectMaterialRegion {
                center,
                radius,
                amount,
                direction,
            },
            Self::TrailRegion(RegionTrail {
                center,
                radius,
                amount,
                direction,
                ..
            }) => Intervention::InjectTrailRegion {
                center,
                radius,
                amount,
                direction,
            },
            Self::RemoveFieldRegion(RegionFieldRemoval {
                carrier,
                center,
                radius,
                fraction,
                ..
            }) => Intervention::RemoveFieldRegion {
                carrier,
                center,
                radius,
                fraction,
            },
            Self::EditSource(SourceEdit {
                source,
                power,
                direction,
                ..
            }) => Intervention::EditSource {
                source,
                power,
                direction,
            },
            Self::ShiftSource(SourceShift {
                source,
                displacement,
                ..
            }) => Intervention::ShiftSource {
                source,
                displacement,
            },
            Self::Remove(Removal {
                center,
                radius,
                disposition,
                ..
            }) => Intervention::RemoveOrganisms {
                center,
                radius,
                disposition,
            },
            Self::Introduce(Introduction {
                cell,
                count,
                energy,
                ..
            }) => Intervention::IntroduceOrganisms {
                cell,
                count,
                energy,
            },
            Self::IntroduceClones(CloneIntroduction {
                donor,
                cell,
                count,
                energy,
                ..
            }) => Intervention::IntroduceClones {
                donor: OrganismId::new(donor),
                cell,
                count,
                energy,
            },
        }
    }

    /// `injections`, then `materials`, then `removals`, then
    /// `introductions`: the command line's order of identities.
    #[must_use]
    pub fn listed(
        injections: &[Injection],
        materials: &[Material],
        removals: &[Removal],
        introductions: &[Introduction],
    ) -> Vec<Self> {
        injections
            .iter()
            .copied()
            .map(Self::Inject)
            .chain(materials.iter().copied().map(Self::Material))
            .chain(removals.iter().copied().map(Self::Remove))
            .chain(introductions.iter().copied().map(Self::Introduce))
            .collect()
    }

    /// Existing command groups in their established order, followed by
    /// region energy brushes and region material brushes. Adding region
    /// support therefore preserves every legacy command identity.
    #[must_use]
    pub fn listed_with_regions(
        injections: &[Injection],
        materials: &[Material],
        removals: &[Removal],
        introductions: &[Introduction],
        region_injections: &[RegionInjection],
        region_materials: &[RegionMaterial],
    ) -> Vec<Self> {
        let mut commands = Self::listed(injections, materials, removals, introductions);
        commands.extend(region_injections.iter().copied().map(Self::InjectRegion));
        commands.extend(region_materials.iter().copied().map(Self::MaterialRegion));
        commands
    }

    /// Established brush groups followed by source edits, preserving all
    /// existing command identities and each group's command-line order.
    #[must_use]
    pub fn listed_with_sources(
        injections: &[Injection],
        materials: &[Material],
        removals: &[Removal],
        introductions: &[Introduction],
        region_injections: &[RegionInjection],
        region_materials: &[RegionMaterial],
        source_edits: &[SourceEdit],
    ) -> Vec<Self> {
        let mut commands = Self::listed_with_regions(
            injections,
            materials,
            removals,
            introductions,
            region_injections,
            region_materials,
        );
        commands.extend(source_edits.iter().copied().map(Self::EditSource));
        commands
    }
}

impl From<Injection> for ScheduledCommand {
    fn from(injection: Injection) -> Self {
        Self::Inject(injection)
    }
}

impl From<Material> for ScheduledCommand {
    fn from(material: Material) -> Self {
        Self::Material(material)
    }
}

impl From<RegionInjection> for ScheduledCommand {
    fn from(region: RegionInjection) -> Self {
        Self::InjectRegion(region)
    }
}

impl From<RegionMaterial> for ScheduledCommand {
    fn from(region: RegionMaterial) -> Self {
        Self::MaterialRegion(region)
    }
}

impl From<RegionTrail> for ScheduledCommand {
    fn from(region: RegionTrail) -> Self {
        Self::TrailRegion(region)
    }
}

impl From<RegionFieldRemoval> for ScheduledCommand {
    fn from(region: RegionFieldRemoval) -> Self {
        Self::RemoveFieldRegion(region)
    }
}

impl From<SourceEdit> for ScheduledCommand {
    fn from(edit: SourceEdit) -> Self {
        Self::EditSource(edit)
    }
}

impl From<SourceShift> for ScheduledCommand {
    fn from(shift: SourceShift) -> Self {
        Self::ShiftSource(shift)
    }
}

impl From<Removal> for ScheduledCommand {
    fn from(removal: Removal) -> Self {
        Self::Remove(removal)
    }
}

impl From<Introduction> for ScheduledCommand {
    fn from(introduction: Introduction) -> Self {
        Self::Introduce(introduction)
    }
}

impl From<CloneIntroduction> for ScheduledCommand {
    fn from(introduction: CloneIntroduction) -> Self {
        Self::IntroduceClones(introduction)
    }
}

/// The run session's commands for `scheduled`: identities 1, 2, … in
/// order, each for exactly its tick.
#[must_use]
pub fn commands(scheduled: &[ScheduledCommand]) -> Vec<Command> {
    self::scheduled(RUN_SESSION, 1, scheduled)
}

/// `session`'s commands for `scheduled`: identities `first`, `first + 1`,
/// … in order, each for exactly its tick.
pub(crate) fn scheduled(
    session: SessionId,
    first: u64,
    scheduled: &[ScheduledCommand],
) -> Vec<Command> {
    scheduled
        .iter()
        .zip(first..)
        .map(|(command, id)| Command {
            session,
            id: CommandId::new(id),
            target: Target::At {
                tick: Tick::new(command.tick()),
                retarget: false,
            },
            expected_revision: None,
            intervention: command.intervention(),
        })
        .collect()
}

fn storage(operation: &'static str, path: &Path, error: &std::io::Error) -> CoreError {
    CoreError::StorageFailed {
        operation,
        path: path.display().to_string(),
        reason: error.to_string(),
    }
}

/// Whether `run_dir` can become a new run directory: absent, or an empty
/// directory. [`create`] asks it first; a client that must refuse before
/// it opens anything else (the Studio's window) asks it earlier.
///
/// # Errors
/// [`CoreError::StateConflict`] when `run_dir` already holds a run or
/// other files; [`CoreError::StorageFailed`] when it cannot be read.
pub fn vacant(run_dir: &Path) -> Result<(), CoreError> {
    if run_dir.join(CONFIG_FILE).exists() {
        return Err(CoreError::StateConflict {
            operation: "create run directory",
            detail: format!(
                "{} already holds a run: continue it with flife resume",
                run_dir.display()
            ),
        });
    }
    match fs::read_dir(run_dir) {
        Ok(mut entries) => {
            if entries.next().is_some() {
                return Err(CoreError::StateConflict {
                    operation: "create run directory",
                    detail: format!("{} is not empty", run_dir.display()),
                });
            }
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(storage("read run directory", run_dir, &error)),
    }
}

/// Make `run_dir` a new run directory for `config`: create it, or take an
/// empty one, and write `config.toml` durably (written, flushed, renamed
/// into place, and the directory flushed).
///
/// # Errors
/// [`CoreError::StateConflict`] when `run_dir` already holds a run or
/// other files; [`CoreError::StorageFailed`] when the host refuses an
/// operation.
pub fn create(run_dir: &Path, config: &ValidatedConfig) -> Result<(), CoreError> {
    vacant(run_dir)?;
    fs::create_dir_all(run_dir)
        .map_err(|error| storage("create run directory", run_dir, &error))?;
    let temporary = run_dir.join(format!("{CONFIG_FILE}.tmp"));
    let path = run_dir.join(CONFIG_FILE);
    let mut file = File::create(&temporary)
        .map_err(|error| storage("write run configuration", &temporary, &error))?;
    file.write_all(config.canonical_toml().as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|error| storage("write run configuration", &temporary, &error))?;
    drop(file);
    fs::rename(&temporary, &path)
        .map_err(|error| storage("write run configuration", &path, &error))?;
    File::open(run_dir)
        .and_then(|directory| directory.sync_all())
        .map_err(|error| storage("flush run directory", run_dir, &error))
}

/// Write `manifest` (`frankenlife.run-manifest.v1`, Appendix B.1) into
/// `run_dir/manifest.json` through a temporary file renamed into place,
/// flushed under `durability`. Truncates any orphaned `.partial` file from
/// an earlier crash so resuming always succeeds.
///
/// # Errors
/// [`CoreError::StateConflict`] if serialization fails;
/// [`CoreError::StorageFailed`] on filesystem I/O failure.
pub(crate) fn write_manifest(
    run_dir: &Path,
    manifest: &serde_json::Value,
    durability: StoreDurability,
) -> Result<(), CoreError> {
    write_manifest_files(run_dir, manifest, durability, None)
}

/// A timed invocation keeps its full manifest even after another command
/// publishes a new latest manifest for the same run.
fn write_manifest_files(
    run_dir: &Path,
    manifest: &serde_json::Value,
    durability: StoreDurability,
    interval_ticks: Option<(u64, u64)>,
) -> Result<(), CoreError> {
    let mut bytes =
        serde_json::to_vec_pretty(manifest).map_err(|error| CoreError::StateConflict {
            operation: "encode run manifest",
            detail: error.to_string(),
        })?;
    bytes.push(b'\n');
    if let Some((from, to)) = interval_ticks {
        archive_interval(run_dir, &bytes, from, to, durability)?;
    }
    let temporary = run_dir.join(format!("{MANIFEST_FILE}.partial"));
    let path = run_dir.join(MANIFEST_FILE);
    let mut file = File::create(&temporary)
        .map_err(|error| storage("write run manifest", &temporary, &error))?;
    file.write_all(&bytes)
        .map_err(|error| storage("write run manifest", &temporary, &error))?;
    if durability == StoreDurability::PowerLoss {
        file.sync_all()
            .map_err(|error| storage("flush run manifest", &temporary, &error))?;
    }
    drop(file);
    fs::rename(&temporary, &path)
        .map_err(|error| storage("publish run manifest", &path, &error))?;
    if durability == StoreDurability::PowerLoss {
        File::open(run_dir)
            .and_then(|directory| directory.sync_all())
            .map_err(|error| storage("flush run directory", run_dir, &error))?;
    }
    Ok(())
}

/// Publish a content-addressed observation using a separate inode from the
/// replaceable latest manifest. Preserve a conflicting existing file.
fn archive_interval(
    run_dir: &Path,
    bytes: &[u8],
    from: u64,
    to: u64,
    durability: StoreDurability,
) -> Result<(), CoreError> {
    let directory = run_dir.join("intervals");
    fs::create_dir_all(&directory)
        .map_err(|error| storage("create interval directory", &directory, &error))?;
    let digest = Sha256Digest::of(bytes).to_hex();
    let path = directory.join(format!("{from:020}-{to:020}-{digest}.json"));
    let mut staged = tempfile::NamedTempFile::new_in(&directory)
        .map_err(|error| storage("stage wall interval", &directory, &error))?;
    staged
        .write_all(bytes)
        .map_err(|error| storage("write wall interval", staged.path(), &error))?;
    if durability == StoreDurability::PowerLoss {
        staged
            .as_file()
            .sync_all()
            .map_err(|error| storage("flush wall interval", staged.path(), &error))?;
    }
    match staged.persist_noclobber(&path) {
        Ok(_) => {}
        Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => {
            let existing = File::open(&path)
                .map_err(|error| storage("open existing wall interval", &path, &error))?;
            let mut saved = Vec::with_capacity(bytes.len());
            (&existing)
                .take((bytes.len() as u64).saturating_add(1))
                .read_to_end(&mut saved)
                .map_err(|error| storage("read existing wall interval", &path, &error))?;
            if saved != bytes {
                return Err(CoreError::StateConflict {
                    operation: "publish wall interval",
                    detail: format!("existing observation differs at {}", path.display()),
                });
            }
            if durability == StoreDurability::PowerLoss {
                existing
                    .sync_all()
                    .map_err(|error| storage("flush existing wall interval", &path, &error))?;
            }
        }
        Err(error) => return Err(storage("publish wall interval", &path, &error.error)),
    }
    if durability == StoreDurability::PowerLoss {
        File::open(&directory)
            .and_then(|directory| directory.sync_all())
            .map_err(|error| storage("flush interval directory", &directory, &error))?;
    }
    Ok(())
}

/// Destination for writing `manifest.json` when a persisted run or resume
/// completes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RunManifestTarget<'a> {
    pub run_dir: &'a Path,
    pub durability: StoreDurability,
    pub kind: &'static str,
}

/// Build an Appendix B.1 `frankenlife.run-manifest.v1` JSON object for a
/// standalone run directory (`run`, `resume`, `branch`, or `transplant`).
pub(crate) fn build_manifest(
    config: &ValidatedConfig,
    ticks: u64,
    interventions: u64,
    identity: serde_json::Value,
    hardware: serde_json::Value,
    results: serde_json::Value,
    artifacts: Vec<serde_json::Value>,
) -> serde_json::Value {
    let mut manifest = serde_json::json!({
        "schema": crate::experiment::MANIFEST_SCHEMA,
        "identity": identity,
        "source": crate::experiment::source_group(),
        "hardware": hardware,
        "results": results,
        "artifacts": artifacts,
    });
    if let (serde_json::Value::Object(groups), serde_json::Value::Object(out)) = (
        crate::experiment::config_groups(config, ticks, interventions),
        &mut manifest,
    ) {
        out.extend(groups);
    }
    manifest
}

/// Read the transplant parent provenance from `run_dir/transplant.json` if
/// present, so resuming a transplant preserves its origin in `manifest.json`.
fn transplant_parent(run_dir: &Path) -> Option<serde_json::Value> {
    let text = fs::read_to_string(run_dir.join(crate::transplant::TRANSPLANT_FILE)).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    // Older packages always transferred both components. New selective
    // transplants must retain that choice when resume rewrites the manifest.
    let contents = match value.get("graft").and_then(|graft| graft.get("contents")) {
        None => "whole",
        Some(value) => value
            .as_str()
            .filter(|name| matches!(*name, "whole" | "organisms" | "field"))?,
    };
    value.get("package").map(|package| {
        let mut parent = serde_json::json!({
            "kind": "package",
            "package": package,
            "contents": contents,
        });
        if let Some(definition) = value.get("definition") {
            parent["transplant"] = definition.clone();
        }
        parent
    })
}

fn session_parent(run_dir: &Path, closed: &flife_runtime::SessionClosed) -> serde_json::Value {
    let session = closed.book.session();
    let lineage = closed.book.lineage();
    if let Some(fork) = lineage.last() {
        serde_json::json!({
            "kind": "branch",
            "parent_session": fork.parent.get(),
            "admitted": fork.admitted,
            "tick": fork.tick.get(),
            "checkpoint_sha256": fork.checkpoint.to_hex(),
            "lineage": lineage
                .iter()
                .map(|entry| serde_json::json!({
                    "parent": entry.parent.get(),
                    "admitted": entry.admitted,
                    "tick": entry.tick.get(),
                    "sha256": entry.checkpoint.to_hex(),
                }))
                .collect::<Vec<_>>(),
        })
    } else if session != RUN_SESSION {
        transplant_parent(run_dir).unwrap_or(serde_json::Value::Null)
    } else {
        serde_json::Value::Null
    }
}

fn session_artifacts(
    config: &ValidatedConfig,
    checkpoint: Option<(CheckpointAt, Option<&str>)>,
) -> Vec<serde_json::Value> {
    let mut artifacts = vec![serde_json::json!({
        "path": CONFIG_FILE,
        "sha256": config.config_hash().to_hex(),
    })];
    if let Some((at, sha256)) = checkpoint {
        let mut entry = serde_json::json!({
            "kind": "checkpoint",
            "sequence": at.sequence,
            "tick": at.tick,
        });
        if let (Some(digest), serde_json::Value::Object(map)) = (sha256, &mut entry) {
            map.insert(
                "sha256".to_owned(),
                serde_json::Value::String(digest.to_owned()),
            );
        }
        artifacts.push(entry);
    }
    artifacts
}

/// Build and durably write `manifest.json` for a completed persisted run or
/// resume (`flife run --run-dir`, `flife resume`, `flife step`).
#[expect(
    clippy::too_many_arguments,
    reason = "the run directory, the closed session and each B.1 section's own source"
)]
pub(crate) fn write_run_manifest(
    target: RunManifestTarget<'_>,
    closed: &flife_runtime::SessionClosed,
    stop: &crate::run::Stop,
    tally: &crate::observe::Tally,
    digest: &str,
    controllers: &ControllerSummary,
    checkpoint: Option<(CheckpointAt, Option<Sha256Digest>)>,
    wall_seconds: f64,
    wall_interval: Option<&crate::run::WallInterval>,
    closing_observation_error: Option<&CoreError>,
) -> Result<(), CoreError> {
    let config = closed.world.config();
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs());
    let session = closed.book.session();
    let parent = session_parent(target.run_dir, closed);
    let (status, detail) = match stop {
        crate::run::Stop::Reached => ("reached", None),
        crate::run::Stop::WallElapsed { .. } => ("wall-elapsed", None),
        crate::run::Stop::Interrupted => ("interrupted", None),
        crate::run::Stop::CapacityPaused { detail } => ("capacity-paused", Some(detail.clone())),
        crate::run::Stop::Failed { kind, detail, .. } => {
            ("failed", Some(format!("{kind}: {detail}")))
        }
    };
    #[expect(
        clippy::cast_precision_loss,
        reason = "throughput rate is approximate wall telemetry"
    )]
    let ticks_per_second =
        (wall_seconds > 0.0 && tally.ticks > 0).then(|| (tally.ticks as f64) / wall_seconds);
    let digest_hex = checkpoint.and_then(|(_, d)| d.map(|digest| digest.to_hex()));
    let artifacts = session_artifacts(
        config,
        checkpoint.map(|(at, _)| (at, digest_hex.as_deref())),
    );
    let identity = serde_json::json!({
        "run": config.config().name,
        "kind": target.kind,
        "session": session.get(),
        "parent": parent,
        "created_unix_seconds": created,
    });
    let hardware = serde_json::json!({
        "host": crate::experiment::Host::current(),
        "cpu_workers": closed.world.cpu_workers(),
        "controllers": controllers,
    });
    let mut results = serde_json::json!({
        "status": status,
        "tick": closed.boundary.tick.get(),
        "digest": digest,
        "extinct": closed.world.population().is_empty(),
        "live": closed.world.population().len(),
        "ticks_published": tally.ticks,
        "births": tally.births,
        "deaths": tally.deaths,
        "normalized_residual": tally.normalized_residual,
        "wall_seconds": wall_seconds,
        "ticks_per_second": ticks_per_second,
    });
    if let Some(interval) = wall_interval {
        results["wall_interval"] = serde_json::json!(interval);
    }
    if let Some(error) = closing_observation_error {
        results["closing_observation_error"] = serde_json::json!({
            "kind": error.kind(),
            "detail": error.to_string(),
        });
    }
    if let (Some(detail), serde_json::Value::Object(map)) = (detail, &mut results) {
        map.insert("detail".to_owned(), serde_json::Value::String(detail));
    }
    let manifest = build_manifest(
        config,
        closed.boundary.tick.get(),
        closed.book.admitted(),
        identity,
        hardware,
        results,
        artifacts,
    );
    write_manifest_files(
        target.run_dir,
        &manifest,
        target.durability,
        wall_interval.map(|interval| (interval.from_tick, closed.boundary.tick.get())),
    )
}

/// Build and durably write Appendix B.1 `manifest.json` when a kept Studio
/// session (`flife-studio --run` or `--resume`) closes cleanly. Omits step
/// tally fields that the Studio does not accumulate instead of fabricating
/// them, and resolves an omitted checkpoint digest from `catalog.db`.
///
/// # Errors
/// As [`write_manifest`] and the catalog lookup when resolving an uncached
/// checkpoint digest.
pub fn write_studio_manifest(
    run_dir: &Path,
    durability: StoreDurability,
    resumed: bool,
    closed: &flife_runtime::SessionClosed,
    checkpoint: Option<(CheckpointAt, Option<&str>)>,
    wall_seconds: f64,
) -> Result<(), CoreError> {
    let config = closed.world.config();
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs());
    let session = closed.book.session();
    let parent = session_parent(run_dir, closed);
    let resolved_hex = match checkpoint {
        Some((at, None)) => {
            let catalog = run_dir.join(CATALOG_FILE);
            let revision = config.config_hash();
            let indexed = on_plain_thread("read checkpoint digest", move || {
                let mut journal = CommandJournal::open(&catalog)?;
                journal.open_run(session, revision)?;
                Ok(journal
                    .checkpoints()?
                    .into_iter()
                    .find(|entry| entry.sequence == at.sequence)
                    .map(|entry| entry.digest.to_hex()))
            })?;
            match indexed {
                Some(hex) => Some(hex),
                None => {
                    let store =
                        ChunkStore::open(run_dir.join(STORE_DIR), StoreDurability::ProcessCrash)?;
                    Some(store.verify(at.sequence)?.to_hex())
                }
            }
        }
        Some((_, Some(hex))) => Some(hex.to_owned()),
        None => None,
    };
    let artifacts = session_artifacts(
        config,
        checkpoint.map(|(at, _)| (at, resolved_hex.as_deref())),
    );
    let controllers = ControllerSummary::of(&closed.world);
    let (status, detail) = match closed.world.fault() {
        Some(fault) => ("failed", Some(format!("{fault:?}"))),
        None => ("closed", None),
    };
    let identity = serde_json::json!({
        "run": config.config().name,
        "kind": if resumed { "studio-resume" } else { "studio" },
        "session": session.get(),
        "parent": parent,
        "created_unix_seconds": created,
    });
    let hardware = serde_json::json!({
        "host": crate::experiment::Host::current(),
        "cpu_workers": closed.world.cpu_workers(),
        "controllers": controllers,
    });
    let mut results = serde_json::json!({
        "status": status,
        "tick": closed.boundary.tick.get(),
        "digest": closed.world.digest().to_hex(),
        "extinct": closed.world.population().is_empty(),
        "live": closed.world.population().len(),
        "wall_seconds": wall_seconds,
    });
    if let (Some(detail), serde_json::Value::Object(map)) = (detail, &mut results) {
        map.insert("detail".to_owned(), serde_json::Value::String(detail));
    }
    let manifest = build_manifest(
        config,
        closed.boundary.tick.get(),
        closed.book.admitted(),
        identity,
        hardware,
        results,
        artifacts,
    );
    write_manifest(run_dir, &manifest, durability)
}

/// The configuration `run_dir` holds.
///
/// # Errors
/// [`CoreError::StateConflict`] when `run_dir` is not a run directory;
/// [`CoreError::StorageFailed`] when its configuration cannot be read; the
/// configuration's validation errors.
pub fn read_config(run_dir: &Path) -> Result<ValidatedConfig, CoreError> {
    let path = run_dir.join(CONFIG_FILE);
    if !path.is_file() || !run_dir.join(CATALOG_FILE).is_file() {
        return Err(CoreError::StateConflict {
            operation: "resume run",
            detail: format!(
                "{} is not a run directory (it needs {CONFIG_FILE} and {CATALOG_FILE})",
                run_dir.display()
            ),
        });
    }
    let text = fs::read_to_string(&path)
        .map_err(|error| storage("read run configuration", &path, &error))?;
    ValidatedConfig::from_toml(&text)
}

/// Run `work` on a plain thread and wait for it: FrankenSQLite's calls must
/// not run on an Asupersync runtime's thread (`block_on_inline`).
pub(crate) fn on_plain_thread<T: Send>(
    operation: &'static str,
    work: impl FnOnce() -> Result<T, CoreError> + Send,
) -> Result<T, CoreError> {
    std::thread::scope(|scope| match scope.spawn(work).join() {
        Ok(result) => result,
        Err(_) => Err(CoreError::StorageFailed {
            operation,
            path: "a catalog thread".into(),
            reason: "the thread panicked".into(),
        }),
    })
}

/// Open the run's session on committed `world` and its `book`: through the
/// command journal in `run_dir` for `write-ahead-before-apply` (replaying
/// what it holds past the book), in memory otherwise. Either way the
/// catalog records the run under the configuration hash, and refuses one
/// recorded under another.
///
/// # Errors
/// The catalog's and the session's opening errors.
pub fn open_session(
    world: World,
    book: CommandBook,
    limits: SessionConfig,
    run_dir: &Path,
) -> Result<(SessionOwner, SessionHandle), CoreError> {
    let catalog = run_dir.join(CATALOG_FILE);
    match limits.durability {
        Durability::WriteAhead => {
            let (writer, contents) = JournalWriter::spawn(
                move || Ok(Box::new(CommandJournal::open(&catalog)?) as Box<dyn Journal>),
                limits.session,
                limits.revision,
            )?;
            open_journaled(world, book, limits, writer, &contents)
        }
        Durability::Volatile => {
            on_plain_thread("record the run", || {
                CommandJournal::open(&catalog)?
                    .open_run(limits.session, limits.revision)
                    .map(|_| ())
            })?;
            open_restored(world, book, limits)
        }
    }
}

const STREAMED_WORLD_CHUNKS: [ChunkFamily; 2] = [ChunkFamily::Field, ChunkFamily::Genomes];

/// Restore the world and command closure, checking the expected run identity.
/// Field and genome streams are verified before this function returns.
fn restorable<R: Read>(
    held: &[u8],
    streams: BTreeMap<ChunkFamily, R>,
    profile: NumericalProfile,
    revision: Sha256Digest,
    session: SessionId,
) -> Result<Restored, CoreError> {
    let sources = streams
        .into_iter()
        .map(|(family, source)| (family, Box::new(source) as Box<dyn Read + '_>))
        .collect();
    let reader = CheckpointReader::parse_with_sources(held, &SESSION_CHECKPOINT_CHUNKS, sources)?;
    let restored = restore_from(&reader, profile)?;
    if restored.world.config().config_hash() != revision {
        return Err(CoreError::StateConflict {
            operation: "resume run",
            detail: "the checkpoint holds another configuration's world".into(),
        });
    }
    if restored.book.session() != session {
        return Err(CoreError::StateConflict {
            operation: "resume run",
            detail: format!(
                "the checkpoint holds the commands of {}, not {session}",
                restored.book.session()
            ),
        });
    }
    Ok(restored)
}

/// All supported environment layouts start with the committed tick. Check
/// its authenticated bytes before opening the rest of a candidate's world.
fn checkpoint_tick(store: &ChunkStore, sequence: u64) -> Result<u64, CoreError> {
    let (version, bytes) = store.chunk_prefix(sequence, ChunkFamily::Environment)?;
    if !matches!(version, 1 | 3..=5) {
        return Err(CoreError::IncompatibleCheckpoint {
            reason: format!("unknown checkpoint environment version {version}"),
        });
    }
    Ok(u64::from_le_bytes(bytes))
}

/// Insert the preceding held bytes once, then hash exactly what the decoder reads.
struct HashingReader<'a, R> {
    input: R,
    prefix: &'a [u8],
    digest: &'a RefCell<Sha256Stream>,
}

impl<R: Read> Read for HashingReader<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let read = self.input.read(buffer)?;
        let mut digest = self.digest.borrow_mut();
        if !self.prefix.is_empty() {
            digest.update(std::mem::take(&mut self.prefix));
        }
        digest.update(&buffer[..read]);
        Ok(read)
    }
}

/// Reconstruct the exact container SHA while restoring both large chunks,
/// including the sealed prefix and any held chunks between them.
pub(crate) fn identified_checkpoint(
    store: &ChunkStore,
    sequence: u64,
    profile: NumericalProfile,
    revision: Sha256Digest,
    session: SessionId,
) -> Result<(Restored, Sha256Digest), CoreError> {
    let (held, mut files) = store.load_streams(sequence, &STREAMED_WORLD_CHUNKS)?;
    let manifest = CheckpointManifest::parse(&held)?;
    let order: Vec<_> = manifest
        .entries()
        .iter()
        .filter(|entry| files.contains_key(&entry.family))
        .map(|entry| entry.family)
        .collect();
    if order.as_slice() != STREAMED_WORLD_CHUNKS {
        // The format permits a different manifest order. Restore in scientific
        // order, then hash in file order under the same store lock.
        let restored = restorable(&held, files, profile, revision, session)?;
        return Ok((restored, store.verify(sequence)?));
    }
    let digest = RefCell::new(Sha256Stream::new());
    let mut readers = BTreeMap::new();
    let mut rest = held.as_slice();
    let mut preceding = manifest.sealed_length() as u64;
    for entry in manifest.entries() {
        if let Some(input) = files.remove(&entry.family) {
            let (prefix, tail) = usize::try_from(preceding)
                .ok()
                .and_then(|n| rest.split_at_checked(n))
                .ok_or_else(|| CoreError::IncompatibleCheckpoint {
                    reason: "invalid held checkpoint range".into(),
                })?;
            readers.insert(
                entry.family,
                HashingReader {
                    input,
                    prefix,
                    digest: &digest,
                },
            );
            rest = tail;
            preceding = 0;
        } else {
            preceding = preceding
                .checked_add(entry.length)
                .ok_or(CoreError::Overflow {
                    quantity: "held checkpoint bytes",
                })?;
        }
    }
    let restored = restorable(&held, readers, profile, revision, session)?;
    let mut digest = digest.into_inner();
    digest.update(rest);
    Ok((restored, digest.finish()))
}

/// Select an exact checkpoint for a branch or discovery. Multiple
/// checkpoints can share a tick (a paused intervention, for instance).
pub(crate) fn select_checkpoint(
    store: &ChunkStore,
    at: Option<u64>,
    revision: Sha256Digest,
    session: SessionId,
) -> Result<flife_store::Recovered<(Restored, Sha256Digest)>, CoreError> {
    let profile = NumericalProfile::reference_f32()?;
    store.newest(|sequence| {
        if let Some(at) = at {
            let tick = checkpoint_tick(store, sequence)?;
            if tick != at {
                return Err(CoreError::StateConflict {
                    operation: "select checkpoint",
                    detail: format!("checkpoint tick {tick} differs from requested tick {at}"),
                });
            }
        }
        identified_checkpoint(store, sequence, profile, revision, session)
    })
}

fn after_requested_tick(tick: u64, at: u64) -> CoreError {
    CoreError::StateConflict {
        operation: "restore historical run",
        detail: format!("checkpoint tick {tick} is after requested tick {at}"),
    }
}

/// The session the run in `run_dir` records, running configuration
/// `revision`, and its lineage (empty unless it is a branch).
///
/// # Errors
/// [`CoreError::StateConflict`] when the catalog records no run or more
/// than one, or the run under another configuration; the catalog's
/// errors.
pub(crate) fn run_identity(
    run_dir: &Path,
    revision: Sha256Digest,
) -> Result<(SessionId, Vec<Fork>), CoreError> {
    read_run_catalog(run_dir, revision, |session, journal| {
        Ok((session, journal.lineage()?))
    })
}

/// Read from the run's single revision-checked session on its catalog thread.
pub(crate) fn read_run_catalog<T: Send>(
    run_dir: &Path,
    revision: Sha256Digest,
    read: impl FnOnce(SessionId, &CommandJournal) -> Result<T, CoreError> + Send,
) -> Result<T, CoreError> {
    let catalog = run_dir.join(CATALOG_FILE);
    on_plain_thread("read the run catalog", || {
        let mut journal = CommandJournal::open(&catalog)?;
        let runs = journal.runs()?;
        let [(session, _)] = runs.as_slice() else {
            return Err(CoreError::StateConflict {
                operation: "resume run",
                detail: format!(
                    "{} records {} runs; a run directory records one",
                    catalog.display(),
                    runs.len()
                ),
            });
        };
        journal.open_run(*session, revision)?;
        read(*session, &journal)
    })
}

/// The run's checkpoints: its chunk store, the catalog that indexes them,
/// and the mode they are taken in (FL-038).
pub struct Checkpoints {
    /// The store; with the writer while a background checkpoint is in
    /// flight.
    store: Option<ChunkStore>,
    filing: Filing,
    profile: NumericalProfile,
    every: u64,
    admission: CheckpointAdmission,
    last: Option<CheckpointAt>,
    last_sha256: Option<Sha256Digest>,
    in_flight: Option<InFlight>,
}

/// Where and how a published checkpoint is indexed and retained.
#[derive(Clone)]
struct Filing {
    catalog: PathBuf,
    session: SessionId,
    revision: Sha256Digest,
    keep: usize,
}

/// What a published checkpoint's record needs besides the publication.
struct Taken {
    boundary: Boundary,
    mode: CheckpointMode,
    retained_peak: u64,
    paused_seconds: f64,
}

/// A background checkpoint's writer, and what its record needs.
struct InFlight {
    writer: std::thread::JoinHandle<(ChunkStore, Result<Committed, CoreError>)>,
    queue: Arc<Queue>,
    paused_seconds: f64,
}

/// A checkpoint published and verified, not yet indexed.
struct Committed {
    boundary: Boundary,
    publication: Publication,
    digest: Sha256Digest,
    bytes: u64,
}

/// A checkpoint published, verified, indexed and retained.
struct Filed {
    committed: Committed,
    retired: Vec<u64>,
}

impl Filing {
    /// Index `committed` in the catalog. Called only while the session's
    /// journal is idle: every record sent has its receipt, and the client
    /// sends no other until this returns.
    fn index(&self, committed: &Committed) -> Result<(), CoreError> {
        let indexed = IndexedCheckpoint {
            sequence: committed.publication.sequence,
            tick: committed.boundary.tick,
            epoch: committed.boundary.epoch,
            digest: committed.digest,
        };
        let (catalog, session, revision) = (&self.catalog, self.session, self.revision);
        on_plain_thread("index checkpoint", move || {
            let mut journal = CommandJournal::open(catalog)?;
            journal.bind_existing_run(session, revision)?;
            journal.index_checkpoint(indexed)
        })
    }

    /// Index `committed`, then prune intact checkpoints beyond `keep` without
    /// re-reading `committed.publication.sequence` (which was just verified).
    fn file(&self, store: &mut ChunkStore, committed: Committed) -> Result<Filed, CoreError> {
        self.index(&committed)?;
        let retired = store.prune_excess_intact(self.keep, Some(committed.publication.sequence))?;
        Ok(Filed { committed, retired })
    }
}

/// A streamed checkpoint's container size: its sealed prefix and payload.
fn container_bytes(sealed: &[u8]) -> Result<u64, CoreError> {
    let manifest = CheckpointManifest::parse(sealed)?;
    Ok(u64::try_from(sealed.len())
        .unwrap_or(u64::MAX)
        .saturating_add(manifest.payload_length()))
}

/// The background writer: store each chunk as its pages arrive, then
/// commit and verify. Indexing and retention wait for
/// [`Checkpoints::drain`], where the journal is idle. Returns the store
/// either way; on a failure it stops the queue, so the encoder's next call
/// refuses and every queued page is released.
fn write_background(
    mut store: ChunkStore,
    stream: Stream,
    queue: &Queue,
) -> (ChunkStore, Result<Committed, CoreError>) {
    let mut guard = queue.writer_guard();
    let outcome = store_streamed(&mut store, stream, queue);
    if outcome.is_ok() {
        guard.disarm();
    }
    (store, outcome)
}

fn store_streamed(
    store: &mut ChunkStore,
    mut stream: Stream,
    queue: &Queue,
) -> Result<Committed, CoreError> {
    let (sealed, boundary) = loop {
        match queue.next() {
            None => {
                return Err(CoreError::Cancelled {
                    reason: "the checkpoint was abandoned before it was sealed".into(),
                });
            }
            Some(Message::Begin(index, family)) => stream.begin(index, family)?,
            Some(Message::Page(page)) => {
                let written = stream.page(&page);
                queue.written(page);
                written?;
            }
            Some(Message::End(length, digest)) => stream.end(length, digest)?,
            Some(Message::Seal(sealed, boundary)) => break (sealed, boundary),
        }
    };
    let publication = store.commit(stream, &sealed)?;
    let digest = store.verify(publication.sequence)?;
    Ok(Committed {
        boundary,
        publication,
        digest,
        bytes: container_bytes(&sealed)?,
    })
}

fn unavailable() -> CoreError {
    CoreError::StateConflict {
        operation: "checkpoint run",
        detail: "the chunk store was lost with a failed checkpoint writer".into(),
    }
}

impl Checkpoints {
    /// Open the run directory's chunk store under `persistence`'s profile,
    /// for `session`'s run of `config`, admitting its checkpoint mode.
    ///
    /// # Errors
    /// [`admit`]'s refusal; the store's opening errors.
    pub fn open(
        persistence: &Persistence,
        config: &ValidatedConfig,
        session: SessionId,
    ) -> Result<Self, CoreError> {
        let admission = admit(config, persistence.mode, persistence.retained_bytes)?;
        let mut store =
            ChunkStore::open(persistence.run_dir.join(STORE_DIR), persistence.durability)?;
        // Retention keeps the checkpoints saved discoveries pin (FL-042,
        // plan §16.7) unless the configuration says otherwise.
        store.set_preserve_pinned(config.config().persistence.preserve_pinned_discoveries);
        Ok(Self {
            store: Some(store),
            filing: Filing {
                catalog: persistence.run_dir.join(CATALOG_FILE),
                session,
                revision: config.config_hash(),
                keep: usize::try_from(config.config().persistence.retain_recent_checkpoints)
                    .unwrap_or(usize::MAX),
            },
            profile: NumericalProfile::reference_f32()?,
            every: persistence.checkpoint_every,
            admission,
            last: None,
            last_sha256: None,
            in_flight: None,
        })
    }

    /// The checkpoint admission the run's start record reports.
    #[must_use]
    pub const fn admission(&self) -> &CheckpointAdmission {
        &self.admission
    }

    fn store(&mut self) -> Result<&mut ChunkStore, CoreError> {
        self.store.as_mut().ok_or_else(unavailable)
    }

    /// The newest stored checkpoint this run can resume from, and those
    /// passed over, newest first.
    fn recover(&mut self) -> Result<(Option<Restored>, Vec<SkippedCheckpoint>), CoreError> {
        let (profile, revision, session) =
            (self.profile, self.filing.revision, self.filing.session);
        let store = self.store()?;
        let recovered = store.newest(|sequence| {
            identified_checkpoint(store, sequence, profile, revision, session)
        })?;
        let skipped = recovered
            .skipped
            .into_iter()
            .map(|skipped| SkippedCheckpoint {
                sequence: skipped.sequence,
                kind: skipped.kind,
                reason: skipped.reason,
            })
            .collect();
        let restored = match recovered.latest {
            Some((sequence, (restored, digest))) => {
                self.last = Some(CheckpointAt {
                    sequence,
                    tick: restored.world.tick().get(),
                });
                self.last_sha256 = Some(digest);
                Some(restored)
            }
            None => None,
        };
        Ok((restored, skipped))
    }

    /// Whether a checkpoint is due at committed tick `tick`.
    pub(crate) fn due(&self, tick: u64) -> bool {
        self.every > 0 && tick.is_multiple_of(self.every)
    }

    /// The checkpoint interval in ticks; zero for only the last one.
    #[must_use]
    pub const fn every(&self) -> u64 {
        self.every
    }

    /// The newest checkpoint taken, or the one the run started from.
    #[must_use]
    pub const fn last(&self) -> Option<CheckpointAt> {
        self.last
    }

    /// The verified container SHA-256 of [`Checkpoints::last`], if already in
    /// memory.
    #[must_use]
    pub const fn last_sha256(&self) -> Option<Sha256Digest> {
        self.last_sha256
    }

    /// The tick of [`Checkpoints::last`].
    #[must_use]
    pub fn last_tick(&self) -> Option<u64> {
        self.last.map(|last| last.tick)
    }

    /// Pin checkpoint `sequence` for `holder` ([`ChunkStore::pin`]): while
    /// the configuration preserves pins, retention keeps it however many
    /// checkpoints follow. A resumed Studio's timeline replays from the
    /// checkpoint it pins (FL-023). Returns whether the pin is new.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a checkpoint the store does not
    /// hold, or a store lost with a failed checkpoint writer; the store's
    /// errors.
    pub fn pin(&mut self, sequence: u64, holder: &Sha256Digest) -> Result<bool, CoreError> {
        self.store()?.pin(sequence, holder)
    }

    /// Take a checkpoint of `handle`'s committed boundary in the admitted
    /// mode. Returns the records of checkpoints published meanwhile: a
    /// background checkpoint still in flight first (this waits for it),
    /// then, for `pause-and-stream`, this one. A background checkpoint's
    /// record follows when it is drained.
    ///
    /// A `pause-and-stream` checkpoint is encoded, committed, verified,
    /// indexed and retained on the session's task at its committed
    /// boundary, which takes no step and sends its journal nothing
    /// meanwhile; a `bounded-background` one is encoded there and written
    /// by a writer thread while the session steps, then indexed there when
    /// drained. Either way it may be taken while the session runs.
    ///
    /// # Errors
    /// [`SessionHandle::checkpoint_with`]'s; the store's and the catalog's;
    /// [`CoreError::StorageFailed`] when the writer cannot start.
    pub async fn take(
        &mut self,
        handle: &SessionHandle,
        cx: &Cx,
    ) -> Result<Vec<Record>, CoreError> {
        let mut records = self.drain(handle, cx).await?;
        let started = Instant::now();
        match self.admission.mode() {
            CheckpointMode::PauseAndStream => {
                // The whole publication runs on the session's task: it
                // answers the take once every journal record has its
                // receipt, takes no step and sends its journal nothing
                // until the take returns, so the committed world cannot
                // move and the catalog is idle while the checkpoint is
                // indexed, even in a running session. The store goes
                // through a slot, so it comes back whether or not the
                // take ran.
                let slot = Arc::new(Mutex::new(self.store.take()));
                let held = Arc::clone(&slot);
                let filing = self.filing.clone();
                let filed = handle
                    .checkpoint_with(cx, move |world, book, boundary| {
                        let mut guard = held.lock().unwrap_or_else(PoisonError::into_inner);
                        let store = guard.as_mut().ok_or_else(unavailable)?;
                        let mut stream = store.stream()?;
                        let sealed = checkpoint_into(world, book, &mut stream)?;
                        let publication = store.commit(stream, &sealed)?;
                        let digest = store.verify(publication.sequence)?;
                        let committed = Committed {
                            boundary,
                            publication,
                            digest,
                            bytes: container_bytes(&sealed)?,
                        };
                        filing.file(store, committed)
                    })
                    .await;
                self.store = slot.lock().unwrap_or_else(PoisonError::into_inner).take();
                let filed = filed??;
                let taken = Taken {
                    boundary: filed.committed.boundary,
                    mode: CheckpointMode::PauseAndStream,
                    retained_peak: 0,
                    paused_seconds: started.elapsed().as_secs_f64(),
                };
                records.push(self.record(&filed, &taken));
            }
            CheckpointMode::BoundedBackground => {
                let mut store = self.store.take().ok_or_else(unavailable)?;
                let stream = match store.stream() {
                    Ok(stream) => stream,
                    Err(error) => {
                        self.store = Some(store);
                        return Err(error);
                    }
                };
                let sequence = stream.sequence();
                let queue = Queue::new(self.admission.retained_bytes);
                let producer = Producer::new(Arc::clone(&queue));
                let writer_queue = Arc::clone(&queue);
                let writer = std::thread::Builder::new()
                    .name("flife-checkpoint-writer".into())
                    .spawn(move || write_background(store, stream, &writer_queue))
                    .map_err(|error| CoreError::StorageFailed {
                        operation: "start checkpoint writer",
                        path: self.filing.catalog.display().to_string(),
                        reason: error.to_string(),
                    })?;
                let queued = handle
                    .checkpoint_with(cx, move |world, book, boundary| {
                        let mut producer = producer;
                        checkpoint_into(world, book, &mut producer)
                            .and_then(|sealed| producer.seal(sealed, boundary))
                            .map(|()| boundary)
                    })
                    .await;
                self.in_flight = Some(InFlight {
                    writer,
                    queue,
                    paused_seconds: started.elapsed().as_secs_f64(),
                });
                match queued.and_then(|queued| queued) {
                    Ok(boundary) => {
                        self.last = Some(CheckpointAt {
                            sequence,
                            tick: boundary.tick.get(),
                        });
                        self.last_sha256 = None;
                    }
                    Err(error) => {
                        // Join the writer. When it stopped first, its own
                        // error says more than the encoder's refusal.
                        let writer = self.join().map(|_| ());
                        let refused = matches!(
                            &error,
                            CoreError::Cancelled { reason } if reason == WRITER_STOPPED
                        );
                        return Err(match writer {
                            Err(writer) if refused => writer,
                            _ => error,
                        });
                    }
                }
            }
        }
        Ok(records)
    }

    /// Wait for a background checkpoint in flight, if any; index it while
    /// `handle`'s session holds its journal idle, retain, and return its
    /// record. The run takes no step meanwhile, and that wait counts in the
    /// record's `paused_seconds`.
    ///
    /// # Errors
    /// The writer's, [`SessionHandle::checkpoint_with`]'s, the catalog's
    /// and the store's.
    pub async fn drain(
        &mut self,
        handle: &SessionHandle,
        cx: &Cx,
    ) -> Result<Vec<Record>, CoreError> {
        let started = Instant::now();
        let Some((committed, queue, paused_seconds)) = self.join()? else {
            return Ok(Vec::new());
        };
        // Index on the session's task, which answers once every journal
        // record has its receipt and takes no step until this returns: the
        // writer ran while the run stepped and its records were written.
        let filing = self.filing.clone();
        let committed = handle
            .checkpoint_with(cx, move |_, _, _| {
                filing.index(&committed).map(|()| committed)
            })
            .await??;
        let keep = self.filing.keep;
        let retired = self
            .store()?
            .prune_excess_intact(keep, Some(committed.publication.sequence))?;
        let filed = Filed { retired, committed };
        let taken = Taken {
            boundary: filed.committed.boundary,
            mode: CheckpointMode::BoundedBackground,
            retained_peak: queue.peak(),
            paused_seconds: paused_seconds + started.elapsed().as_secs_f64(),
        };
        Ok(vec![self.record(&filed, &taken)])
    }

    /// Join the writer of a background checkpoint in flight, if any, and
    /// take its store back: the checkpoint it committed and verified, its
    /// queue and how long the session paused for it.
    fn join(&mut self) -> Result<Option<(Committed, Arc<Queue>, f64)>, CoreError> {
        let Some(InFlight {
            writer,
            queue,
            paused_seconds,
        }) = self.in_flight.take()
        else {
            return Ok(None);
        };
        let (store, committed) = writer.join().map_err(|_| CoreError::StorageFailed {
            operation: "write checkpoint",
            path: self.filing.catalog.display().to_string(),
            reason: "the checkpoint writer panicked".into(),
        })?;
        self.store = Some(store);
        Ok(Some((committed?, queue, paused_seconds)))
    }

    fn record(&mut self, filed: &Filed, taken: &Taken) -> Record {
        let at = CheckpointAt {
            sequence: filed.committed.publication.sequence,
            tick: taken.boundary.tick.get(),
        };
        if self.last.is_none_or(|last| last.sequence <= at.sequence) {
            self.last = Some(at);
            self.last_sha256 = Some(filed.committed.digest);
        }
        Record::Checkpoint {
            schema: RUN_SCHEMA,
            tick: at.tick,
            epoch: taken.boundary.epoch.get(),
            sequence: at.sequence,
            sha256: filed.committed.digest.to_hex(),
            bytes: filed.committed.bytes,
            chunks: [
                filed.committed.publication.written,
                filed.committed.publication.shared,
            ],
            retired: filed.retired.clone(),
            mode: taken.mode.name(),
            retained_peak: taken.retained_peak,
            paused_seconds: taken.paused_seconds,
        }
    }

    /// Stream committed `world` and its `book` into the store at the
    /// world's boundary (a branch's or a transplant's founding checkpoint),
    /// as [`Checkpoints::take`]'s `pause-and-stream` does: a page at a
    /// time, within [`crate::checkpointing::CHECKPOINT_FIXED_BYTES`], never
    /// the whole container. Each chunk `donor` holds intact is linked from
    /// it rather than kept as written ([`ChunkStore::stream_sharing`]). It
    /// is then committed, verified, indexed in the catalog and retained.
    /// Returns its record and how many chunks were linked.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] while a background checkpoint is in
    /// flight; the encoding's, the store's and the catalog's.
    pub(crate) fn stream_from(
        &mut self,
        world: &World,
        book: &CommandBook,
        donor: Option<&ChunkStore>,
    ) -> Result<(Record, usize), CoreError> {
        if self.in_flight.is_some() {
            return Err(CoreError::StateConflict {
                operation: "stream checkpoint",
                detail: "a background checkpoint is in flight".into(),
            });
        }
        let started = Instant::now();
        let boundary = Boundary {
            tick: world.tick(),
            epoch: world.epoch(),
        };
        let filing = self.filing.clone();
        let store = self.store()?;
        let mut stream = match donor {
            Some(donor) => store.stream_sharing(donor)?,
            None => store.stream()?,
        };
        let sealed = checkpoint_into(world, book, &mut stream)?;
        let publication = store.commit(stream, &sealed)?;
        let linked = publication.linked;
        let digest = store.verify(publication.sequence)?;
        let committed = Committed {
            boundary,
            publication,
            digest,
            bytes: container_bytes(&sealed)?,
        };
        let filed = filing.file(store, committed)?;
        let record = self.record(
            &filed,
            &Taken {
                boundary,
                mode: CheckpointMode::PauseAndStream,
                retained_peak: 0,
                paused_seconds: started.elapsed().as_secs_f64(),
            },
        );
        Ok((record, linked))
    }
}

impl Drop for Checkpoints {
    fn drop(&mut self) {
        // Never leave the writer detached: let it finish (or fail) and
        // join it. Its result was not asked for.
        if let Some(flight) = self.in_flight.take() {
            let _ignored = flight.writer.join();
        }
    }
}

/// A run recovered from its run directory, not yet opened: what [`resume`]
/// continues, and what another client of a session (the Studio's
/// `--resume`, FL-024) opens with [`open_session`].
pub struct Recovered {
    /// The configuration the run directory holds.
    pub config: ValidatedConfig,
    /// The session's limits: the session the catalog records, under the
    /// configuration.
    pub limits: SessionConfig,
    /// The run's checkpoints, the one recovered as their newest.
    pub checkpoints: Checkpoints,
    /// The committed world the newest checkpoint that restores holds, or
    /// the founding world when none does (never for a branch). The command
    /// journal is not yet replayed past it: [`open_session`] does that.
    pub world: World,
    /// Its commands.
    pub book: CommandBook,
    /// The checkpoint recovered; `None` for the founding world.
    pub from: Option<CheckpointAt>,
    /// Newer checkpoints passed over, newest first.
    pub skipped: Vec<SkippedCheckpoint>,
}

/// Recover the run in `run_dir`: its configuration, the session its catalog
/// records, and the newest checkpoint that loads and restores to both (the
/// founding world if none does), with its checkpoints opened under
/// [`Persistence::new`]'s settings as `adjust` leaves them. Repairs a missing
/// index row for the verified checkpoint and reserves all previously indexed sequences.
///
/// # Errors
/// [`CoreError::StateConflict`] when `run_dir` is not a run directory, its
/// catalog records no run, more than one, or the run under another
/// configuration, or none of its checkpoints restores and it is a branch or
/// any other run of a session other than [`RUN_SESSION`] (a transplant);
/// the store's and catalog's errors.
pub fn recover(
    run_dir: &Path,
    adjust: impl FnOnce(&mut Persistence),
) -> Result<Recovered, CoreError> {
    let mut run = load_saved_run(run_dir, adjust)?;
    // A process can stop after publishing the sealed manifest and before
    // indexing it. Reconcile only a fully verified restore, under the store
    // lock. index_checkpoint is idempotent and refuses a conflicting row.
    let selected = run
        .checkpoints
        .last
        .zip(run.checkpoints.last_sha256)
        .map(|(at, digest)| IndexedCheckpoint {
            sequence: at.sequence,
            tick: run.world.tick(),
            epoch: run.world.epoch(),
            digest,
        });
    let catalog = run_dir.join(CATALOG_FILE);
    let limits = &run.limits;
    let highest = on_plain_thread("reconcile checkpoint index", || {
        let mut journal = CommandJournal::open(&catalog)?;
        journal.bind_existing_run(limits.session, limits.revision)?;
        if let Some(checkpoint) = selected {
            journal.index_checkpoint(checkpoint)?;
        }
        journal.highest_checkpoint_sequence()
    })?;
    if let Some(highest) = highest {
        run.checkpoints.store()?.advance_past(highest)?;
    }
    Ok(run)
}

/// Open a saved run for observation without reconciling or changing catalog rows.
pub(crate) fn load_saved_run(
    run_dir: &Path,
    adjust: impl FnOnce(&mut Persistence),
) -> Result<Recovered, CoreError> {
    let config = read_config(run_dir)?;
    let (session, lineage) = run_identity(run_dir, config.config_hash())?;
    let limits = SessionConfig::from_config(session, &config)?;
    let mut persistence = Persistence::new(run_dir, &config);
    adjust(&mut persistence);
    let mut checkpoints = Checkpoints::open(&persistence, &config, session)?;
    let (restored, skipped) = checkpoints.recover()?;
    let (world, book) = match restored {
        Some(restored) => (restored.world, restored.book),
        None if !lineage.is_empty() => {
            return Err(CoreError::StateConflict {
                operation: "resume run",
                detail: format!(
                    "{} is a branch from tick {}, and none of its checkpoints restores; a branch \
                     has no founding world to fall back to",
                    run_dir.display(),
                    crate::branch::fork_tick(&lineage).map_or(0, Tick::get)
                ),
            });
        }
        // Only a founded run's world is its configuration's: a transplant's
        // (or any other session's) is not.
        None if session != RUN_SESSION => {
            return Err(CoreError::StateConflict {
                operation: "resume run",
                detail: format!(
                    "{} records {session}, not a founded run's {RUN_SESSION}, and none of its \
                     checkpoints restores; its world is not the one its configuration founds, \
                     so it has no founding world to fall back to",
                    run_dir.display()
                ),
            });
        }
        None => (
            found(&config)?,
            CommandBook::new(limits.session, limits.revision, limits.command_capacity),
        ),
    };
    let from = checkpoints.last();
    Ok(Recovered {
        config,
        limits,
        checkpoints,
        world,
        book,
        from,
        skipped,
    })
}

/// A run reconstructed at an exact tick, without changing its saved
/// checkpoints or journal.
///
/// The world is the historical state. The book includes the complete
/// *known* command closure, including later acceptances: the journal does
/// not record when a client submitted an acceptance. Continue through
/// `replay` so recorded cancellations take effect at their original
/// boundaries instead of being applied early or lost.
pub struct HistoricalRun {
    /// The saved configuration.
    pub config: ValidatedConfig,
    /// The committed world at the requested tick.
    pub world: World,
    /// All known commands, with outcomes reproduced through this tick.
    pub book: CommandBook,
    /// The remaining recorded outcomes and pending commands.
    pub replay: JournalReplay,
    /// The state checkpoint restored; none for a reconstructed founding world.
    pub from: Option<CheckpointAt>,
    /// The verified container hash of `from`, read while the store is locked.
    pub from_sha256: Option<Sha256Digest>,
    /// Damaged checkpoints and checkpoints after the requested tick,
    /// newest first, with each sequence recorded once.
    pub skipped: Vec<SkippedCheckpoint>,
    /// The full durable journal's watermarks, for a write-ahead run.
    pub journal: Option<JournalMarks>,
    /// The newest restorable checkpoint that supplies a volatile run's
    /// complete known command history; none for a write-ahead run.
    pub history_from: Option<CheckpointAt>,
}

/// Reconstruct the run in `run_dir` at exactly `at`, starting at the newest
/// restorable checkpoint at or before it. Complete known command history
/// comes from the write-ahead journal, or from the newest restorable
/// checkpoint's book for a volatile run. Thus a command accepted after the
/// selected state checkpoint, and a later cancellation, are both replayed.
///
/// An ordinary run may fall back to its configuration's founding world.
/// A branch or transplant must retain a suitable checkpoint: its initial
/// world cannot be reconstructed from configuration alone. A volatile run
/// must retain at least one restorable history checkpoint. A target beyond
/// the saved history continues its known pending commands as normal.
///
/// The source store stays locked while both history and state are read.
/// No checkpoint, command acceptance, terminal outcome, or catalog index
/// is written. The lock is released before simulation begins.
///
/// # Errors
/// Configuration, catalog, and checkpoint errors; a
/// [`CoreError::StateConflict`] when the store is held, no suitable branch
/// or transplant checkpoint survives, or a volatile run has no known
/// history; memory admission and replay failures.
pub fn recover_at(run_dir: &Path, at: u64) -> Result<HistoricalRun, CoreError> {
    let config = read_config(run_dir)?;
    let revision = config.config_hash();
    let store_path = run_dir.join(STORE_DIR);
    if !store_path.is_dir() {
        return Err(CoreError::StateConflict {
            operation: "restore historical run",
            detail: format!("{} has no saved checkpoint store", run_dir.display()),
        });
    }
    let store = ChunkStore::open(store_path, StoreDurability::ProcessCrash)?;
    let (session, lineage) = run_identity(run_dir, revision)?;
    let limits = SessionConfig::from_config(session, &config)?;
    let profile = NumericalProfile::reference_f32()?;
    let (mut history, journal) = match limits.durability {
        Durability::WriteAhead => {
            let catalog = run_dir.join(CATALOG_FILE);
            let history = on_plain_thread("read historical command journal", || {
                CommandJournal::open(&catalog)?.open_run(session, revision)
            })?;
            let marks = history.watermarks();
            (
                Some(history),
                Some(JournalMarks {
                    admitted: marks.admitted,
                    outcomes: marks.outcomes,
                }),
            )
        }
        Durability::Volatile => (None, None),
    };

    let mut history_from = None;
    let recovered = store.newest(|sequence| {
        let tick = checkpoint_tick(&store, sequence)?;
        if tick > at {
            if history.is_none() {
                // A volatile checkpoint can supply later commands even when
                // it is too new to supply the requested scientific state.
                let (held, streams) = store.load_streams(sequence, &STREAMED_WORLD_CHUNKS)?;
                let restored = restorable(&held, streams, profile, revision, session)?;
                history = Some(restored.book.history());
                history_from = Some(CheckpointAt { sequence, tick });
            }
            return Err(after_requested_tick(tick, at));
        }
        let (restored, digest) =
            identified_checkpoint(&store, sequence, profile, revision, session)?;
        if history.is_none() {
            history = Some(restored.book.history());
            history_from = Some(CheckpointAt { sequence, tick });
        }
        Ok((restored, digest))
    })?;
    let history = history.ok_or_else(|| CoreError::StateConflict {
        operation: "restore historical run",
        detail: format!(
            "{} has no restorable checkpoint containing its volatile command history",
            run_dir.display()
        ),
    })?;
    let skipped = recovered
        .skipped
        .into_iter()
        .map(|entry| SkippedCheckpoint {
            sequence: entry.sequence,
            kind: entry.kind,
            reason: entry.reason,
        })
        .collect();
    let (mut world, mut book, from, from_sha256) = match recovered.latest {
        Some((sequence, (restored, digest))) => {
            let from = CheckpointAt {
                sequence,
                tick: restored.world.tick().get(),
            };
            (restored.world, restored.book, Some(from), Some(digest))
        }
        None if !lineage.is_empty() => {
            return Err(CoreError::StateConflict {
                operation: "restore historical run",
                detail: format!(
                    "{} is a branch from tick {} and has no restorable checkpoint at or before \
                     tick {at}; its world cannot be founded from configuration",
                    run_dir.display(),
                    crate::branch::fork_tick(&lineage).map_or(0, Tick::get)
                ),
            });
        }
        None if session != RUN_SESSION => {
            return Err(CoreError::StateConflict {
                operation: "restore historical run",
                detail: format!(
                    "{} records {session} and has no restorable checkpoint at or before tick \
                     {at}; only a founded run of {RUN_SESSION} can reconstruct its initial world \
                     from configuration",
                    run_dir.display()
                ),
            });
        }
        None => (
            found(&config)?,
            CommandBook::new(limits.session, limits.revision, limits.command_capacity),
            None,
            None,
        ),
    };
    book.set_durability(limits.durability);
    drop(store);
    world.admit_memory(false, crate::checkpointing::CHECKPOINT_FIXED_BYTES, 0)?;
    let mut replay = JournalReplay::new(&world, &mut book, &history)?;
    drop(history);
    replay.advance_to(&mut world, &mut book, Tick::new(at))?;
    Ok(HistoricalRun {
        config,
        world,
        book,
        replay,
        from,
        from_sha256,
        skipped,
        journal,
        history_from,
    })
}

/// The committed world checkpoint `sequence` of the run in `run_dir` holds,
/// restored as [`recover`] restores one: a world of `config`, the
/// configuration the run directory holds, with the commands of the session
/// its catalog records. A resumed Studio's timeline replays from it
/// (FL-023). Nothing in `run_dir` is written; its store is locked while the
/// checkpoint is read.
///
/// # Errors
/// [`read_config`]'s and the catalog's, as [`recover`]'s;
/// [`CoreError::StateConflict`] when the catalog records the run under
/// another configuration than `config`, another process holds its store, or
/// the checkpoint holds another configuration's world or another session's
/// commands; [`CoreError::IncompatibleCheckpoint`] for a checkpoint the
/// store does not hold whole; the store's errors.
pub fn restore_checkpoint(
    run_dir: &Path,
    config: &ValidatedConfig,
    sequence: u64,
) -> Result<World, CoreError> {
    restore_checkpoint_checked(run_dir, config, sequence, None)
}

/// Restore the exact checkpoint named by a recorded container SHA-256, even
/// after its run directory has moved. Verify all container bytes before
/// restoring the world, retaining the same store hold through both operations.
/// Configuration and session checks remain those of [`restore_checkpoint`].
///
/// # Errors
/// As [`restore_checkpoint`], and [`CoreError::StateConflict`] if the verified
/// container SHA-256 differs from `expected_sha256`. Hexadecimal is accepted
/// in either case; malformed or truncated digests cannot match.
pub fn restore_checkpoint_verified(
    run_dir: &Path,
    config: &ValidatedConfig,
    sequence: u64,
    expected_sha256: &str,
) -> Result<World, CoreError> {
    restore_checkpoint_checked(run_dir, config, sequence, Some(expected_sha256))
}

fn restore_checkpoint_checked(
    run_dir: &Path,
    config: &ValidatedConfig,
    sequence: u64,
    expected_sha256: Option<&str>,
) -> Result<World, CoreError> {
    // A run directory (before the catalog is opened, which would make one),
    // whose catalog refuses a run recorded under another configuration.
    read_config(run_dir)?;
    let revision = config.config_hash();
    let (session, _) = run_identity(run_dir, revision)?;
    let store = ChunkStore::open(run_dir.join(STORE_DIR), StoreDurability::ProcessCrash)?;
    if let Some(expected) = expected_sha256 {
        let actual = store.verify(sequence)?.to_hex();
        if !actual.eq_ignore_ascii_case(expected) {
            return Err(CoreError::StateConflict {
                operation: "restore a verified checkpoint",
                detail: format!(
                    "checkpoint {sequence} in {} has container SHA-256 {actual}, \
                     but the recording requires {expected}",
                    run_dir.display()
                ),
            });
        }
    }
    let (held, streams) = store.load_streams(sequence, &STREAMED_WORLD_CHUNKS)?;
    let restored = restorable(
        &held,
        streams,
        NumericalProfile::reference_f32()?,
        revision,
        session,
    )?;
    drop(store);
    Ok(restored.world)
}

/// What to resume.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResumeOptions {
    /// The committed tick to reach: a tick, or (`flife step`) a number of
    /// ticks past the one the run resumes at once its journal is replayed.
    pub until: Until,
    /// Emit a progress record at every multiple of this tick; zero for
    /// none.
    pub every: u64,
    /// Threads for the organism phases. No result depends on it.
    pub cpu_workers: Option<NonZeroUsize>,
    /// Where due controllers are evaluated. No result depends on it.
    pub controllers: ControllerChoice,
    /// Publish a checkpoint at every multiple of this tick and at the end;
    /// `None` for the configuration's interval.
    pub checkpoint_every: Option<u64>,
    /// How checkpoints are published.
    pub durability: StoreDurability,
    /// How checkpoints are taken; `None` for the configuration's mode.
    pub checkpoint_mode: Option<CheckpointMode>,
    /// The `bounded-background` page budget; `None` for the
    /// configuration's `checkpoint_retained_bytes`.
    pub retained_bytes: Option<u64>,
    /// Emit a metrics record at every multiple of this committed tick and
    /// at the end; zero for none. Its lineage counts start where the
    /// resumed run does.
    pub metrics_every: u64,
    /// Begin bounded ancestry tracing at the recovered checkpoint when it
    /// has no saved index. An existing index always continues, including
    /// journal replay; false never discards saved history.
    pub trace_ancestry: bool,
}

/// Interventions added when resuming a saved run, in the same group order as
/// [`ScheduledCommand::listed_with_sources`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ResumeCommands {
    /// The first command identity. `None` appends after every recovered
    /// identity, including commands retained only in the journal. Supplying
    /// the same first identity and payload again retries the original batch;
    /// it never applies an accepted command twice.
    pub first_id: Option<u64>,
    /// Accepted command identities to cancel before admitting additions.
    /// A repeat of an earlier requested cancellation is an idempotent retry.
    /// Unknown identities and other terminal outcomes refuse the whole batch.
    pub cancellations: Vec<u64>,
    /// Commands to preflight as a batch before the first resumed step. Targets
    /// name absolute committed boundaries, including the current boundary
    /// when it is still open.
    pub commands: Vec<ScheduledCommand>,
}

/// Validate a complete resumed batch against the replayed session without
/// admitting any of it. Only the owner subsequently publishes acceptances.
pub(crate) fn prepare_resume_commands(
    world: &World,
    book: &CommandBook,
    requested: &ResumeCommands,
) -> Result<Vec<Command>, CoreError> {
    let mut staged = book.clone();
    for &id in &requested.cancellations {
        let cancellation = staged.cancel(CommandId::new(id), world.tick());
        if !matches!(
            cancellation,
            Cancellation::Cancelled { .. }
                | Cancellation::AlreadyTerminal(flife_runtime::Outcome::Cancelled {
                    reason: CancelReason::Requested,
                    ..
                })
        ) {
            return Err(CoreError::StateConflict {
                operation: "cancel resumed commands",
                detail: format!(
                    "command {id} was refused at tick {}: {cancellation:?}; no requested \
                     cancellation or new command was admitted",
                    world.tick().get()
                ),
            });
        }
    }
    if requested.commands.is_empty() {
        return Ok(Vec::new());
    }
    let overflow = || CoreError::Overflow {
        quantity: "resumed command identities",
    };
    let first = match requested.first_id {
        Some(first) => first,
        None => match book.last_command() {
            Some(id) => id.get().checked_add(1).ok_or_else(overflow)?,
            None => 1,
        },
    };
    let count = u64::try_from(requested.commands.len()).map_err(|_| overflow())?;
    first.checked_add(count - 1).ok_or_else(overflow)?;
    let mut commands = Vec::with_capacity(requested.commands.len());
    for (offset, requested) in requested.commands.iter().enumerate() {
        let command = Command {
            session: book.session(),
            id: CommandId::new(first + offset as u64),
            target: Target::At {
                tick: Tick::new(requested.tick()),
                retarget: false,
            },
            expected_revision: None,
            intervention: requested.intervention(),
        };
        if staged.command(command.id).is_none() {
            staged.admitted().checked_add(1).ok_or_else(overflow)?;
            world.check_intervention(&command.intervention)?;
        }
        let admission = staged.admit(
            command,
            world.tick(),
            world.field().grid(),
            world.fault().is_some(),
        );
        if !matches!(admission, Admission::Accepted { .. }) {
            return Err(CoreError::StateConflict {
                operation: "admit resumed commands",
                detail: format!(
                    "{} was refused at tick {}: {admission:?}; no new command was admitted",
                    command.id,
                    world.tick().get()
                ),
            });
        }
        commands.push(command);
    }
    Ok(commands)
}

/// Resume the run in `run_dir` to the committed tick `options.until` names, passing
/// every record to `emit` in order: the start, a [`Record::Resume`] naming
/// the checkpoint recovered (the newest that loads and restores to the
/// run's configuration; the founding world if none does) and those passed
/// over, then progress and checkpoint records, then the end. A
/// `write-ahead-before-apply` run first replays every journaled outcome
/// past the checkpoint, and its pending commands apply at their ticks.
///
/// The tally covers the ticks this call publishes. A branch resumes the
/// same way, as its own session, from its own checkpoints.
///
/// # Errors
/// [`CoreError::StateConflict`] when `run_dir` is not a run directory, its
/// catalog records the run under another configuration, the journal
/// disagrees with the checkpoint, the run is already past `options.until`'s tick,
/// or it is a branch none of whose checkpoints restores; the store's,
/// catalog's and session's errors.
pub fn resume(
    run_dir: &Path,
    options: &ResumeOptions,
    emit: impl FnMut(&Record) + Send + 'static,
) -> Result<Finished, CoreError> {
    resume_with(run_dir, options, &ResumeCommands::default(), emit)
}

/// Resume with additional recorded interventions. The complete batch is
/// checked against the journal-replayed world before any requested cancellation
/// or new acceptance is written. Cancellations free queue capacity before
/// additions are admitted. Existing matching identities are idempotent retries, even after
/// their target boundary has passed. New identities must target an open
/// current or future boundary.
///
/// Every acceptance is reported as [`Record::CommandAccepted`], including its
/// identity and whether it was a retry. Keep `first_id` when retrying after a
/// lost response; omitting it always allocates a new batch.
/// Requested cancellations are reported as [`Record::CommandCancelled`];
/// repeating one preserves its original boundary and outcome cursor.
///
/// # Errors
/// [`resume`]'s errors; invalid commands, late targets, conflicting identity
/// reuse, queue exhaustion, command identity overflow, unknown cancellations,
/// or commands already applied or otherwise ended. A validation
/// refusal admits none of the requested batch. A storage failure can leave a
/// durable prefix; retry it with the original `first_id`.
pub fn resume_with(
    run_dir: &Path,
    options: &ResumeOptions,
    commands: &ResumeCommands,
    emit: impl FnMut(&Record) + Send + 'static,
) -> Result<Finished, CoreError> {
    resume_with_interrupt(run_dir, options, commands, None, emit)
}

/// [`resume_with`] with an optional interruption request. After recovering
/// the run and admitting the requested command batch, the owner observes the
/// token at committed boundaries. It suspends with a durable checkpoint and
/// retains pending commands for the next resume.
///
/// # Errors
/// [`resume_with`]'s errors, including any failure to save the final checkpoint.
pub fn resume_with_interrupt(
    run_dir: &Path,
    options: &ResumeOptions,
    commands: &ResumeCommands,
    interrupt: Option<crate::CancelToken>,
    emit: impl FnMut(&Record) + Send + 'static,
) -> Result<Finished, CoreError> {
    let Recovered {
        config,
        limits,
        checkpoints,
        mut world,
        book,
        from,
        skipped,
    } = recover(run_dir, |persistence| {
        if let Some(every) = options.checkpoint_every {
            persistence.checkpoint_every = every;
        }
        persistence.durability = options.durability;
        if let Some(mode) = options.checkpoint_mode {
            persistence.mode = mode;
        }
        if let Some(retained) = options.retained_bytes {
            persistence.retained_bytes = retained;
        }
    })?;
    let observers_uncheckpointed = options.trace_ancestry && world.ancestry_held().is_none();
    if options.trace_ancestry {
        world.trace_ancestry()?;
    }
    // A recovered checkpoint may predate accepted introductions in the
    // durable tail. Count those too before admitting the observer. Including
    // introductions already applied by that tail is conservative: replay
    // refounds the tracker, while pending ones can add later lineages.
    let journal_lineages =
        if options.metrics_every > 0 && limits.durability == Durability::WriteAhead {
            on_plain_thread("count journaled introduction lineages", || {
                let history = CommandJournal::open(&run_dir.join(CATALOG_FILE))?
                    .open_run(limits.session, limits.revision)?;
                Ok(history
                    .accepted
                    .iter()
                    .filter(|(command, _)| book.command(command.id).is_none())
                    .map(|(command, _)| match command.intervention {
                        Intervention::IntroduceOrganisms { count, .. }
                        | Intervention::IntroduceClones { count, .. } => {
                            usize::try_from(count).unwrap_or(usize::MAX)
                        }
                        _ => 0,
                    })
                    .fold(0_usize, usize::saturating_add))
            })?
        } else {
            0
        };
    let extra_lineages = book
        .schedule()
        .filter_map(|(_, _, id)| book.command(id))
        .map(|command| match command.intervention {
            Intervention::IntroduceOrganisms { count, .. }
            | Intervention::IntroduceClones { count, .. } => {
                usize::try_from(count).unwrap_or(usize::MAX)
            }
            _ => 0,
        })
        .chain(commands.commands.iter().map(|command| match command {
            ScheduledCommand::Introduce(intro) => {
                usize::try_from(intro.count).unwrap_or(usize::MAX)
            }
            ScheduledCommand::IntroduceClones(intro) => {
                usize::try_from(intro.count).unwrap_or(usize::MAX)
            }
            _ => 0,
        }))
        .fold(journal_lineages, usize::saturating_add);
    let observers = if options.metrics_every > 0 {
        crate::metrics::Tracker::bound_bytes(&world, extra_lineages)
    } else {
        0
    };
    let memory = crate::run::configure_with_observers(
        &mut world,
        options.cpu_workers,
        options.controllers,
        Some(checkpoints.admission()),
        observers,
    )?;
    let cpu_workers = world.cpu_workers();
    let controllers = ControllerSummary::of(&world).backend;
    let metrics = tracker(&world, options.metrics_every)?;
    let (owner, handle) = open_session(world, book, limits, run_dir)?;
    let clock = Instant::now();
    let plan = Plan {
        start: with_memory(
            start(
                &config,
                // The session sets the tick it resolves `until` to.
                options.until.resolve(0),
                cpu_workers,
                controllers,
                options.metrics_every,
            ),
            memory,
        ),
        until: options.until,
        every: options.every,
        commands: Vec::new(),
        resumed_commands: Some(commands.clone()),
        resumed: Some((from, skipped)),
        observers_uncheckpointed,
        founding_checkpoint: false,
        metrics,
        region: None,
        stop_request: interrupt.map(crate::run::StopRequest::Save),
    };
    let driven = drive(owner, handle, plan, Some(checkpoints), emit, clock)?;
    let kind = match options.until {
        Until::Tick(_) | Until::WallSeconds(_) => "resume",
        Until::Current | Until::Past(_) => "step",
    };
    finish(
        driven,
        Some(RunManifestTarget {
            run_dir,
            durability: options.durability,
            kind,
        }),
        limits.durability,
        clock,
    )
}

#[cfg(test)]
mod tests {
    use super::{
        CloneIntroduction, Injection, Introduction, Material, RegionFieldRemoval, RegionInjection,
        RegionMaterial, RegionTrail, Removal, ScheduledCommand, SourceEdit, SourceShift,
    };
    use flife_engine::{
        Disposition, FieldCarrier, Intervention, MATERIAL_CHANNELS, TRAIL_CHANNELS,
    };

    #[test]
    fn interval_retry_preserves_distinct_evidence_at_the_same_boundary()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::{MANIFEST_FILE, StoreDurability, write_manifest_files};

        let root = tempfile::tempdir()?;
        let first = serde_json::json!({ "results": { "elapsed_millis": 19 } });
        let second = serde_json::json!({ "results": { "elapsed_millis": 20 } });
        let save = |manifest| {
            write_manifest_files(
                root.path(),
                manifest,
                StoreDurability::PowerLoss,
                Some((7, 7)),
            )
        };
        save(&first)?;
        save(&first)?;
        let directory = root.path().join("intervals");
        let first_path = std::fs::read_dir(&directory)?
            .next()
            .expect("first interval")?
            .path();
        assert_eq!(std::fs::read_dir(&directory)?.count(), 1);
        save(&second)?;
        assert_eq!(std::fs::read_dir(&directory)?.count(), 2);
        let latest = root.path().join(MANIFEST_FILE);
        let latest_bytes = std::fs::read(&latest)?;
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&latest_bytes)?,
            second
        );

        std::fs::write(&first_path, b"damaged evidence")?;
        assert!(matches!(
            save(&first),
            Err(flife_core::CoreError::StateConflict { .. })
        ));
        assert_eq!(std::fs::read(&first_path)?, b"damaged evidence");
        assert_eq!(std::fs::read(latest)?, latest_bytes);
        Ok(())
    }

    /// JSON designs are read back by pooled analysis. The wire representation
    /// must retain the exact runtime payload, including signed zero, all 32
    /// material channels and integer identities beyond F64's exact range.
    #[test]
    fn scheduled_json_roundtrips_preserve_canonical_command_bits() {
        let scheduled = [
            ScheduledCommand::from(
                "2:1,2:1.0000000000000002"
                    .parse::<Injection>()
                    .expect("energy"),
            ),
            ScheduledCommand::from(
                "2:1,2:1.2345678901234567:0=-0.0,7=0.6"
                    .parse::<Material>()
                    .expect("material"),
            ),
            ScheduledCommand::from(
                "3:-0.0,1.0000000000000002:0.5:1e-300"
                    .parse::<RegionInjection>()
                    .expect("energy region"),
            ),
            ScheduledCommand::from(
                "3:-0.0,1.0000000000000002:0.5:1.25:0=-0.0,7=0.6"
                    .parse::<RegionMaterial>()
                    .expect("material region"),
            ),
            ScheduledCommand::from(
                "3:-0.0,1.0000000000000002:0.5:1.25:0=-0.0,7=0.6"
                    .parse::<RegionTrail>()
                    .expect("trail region"),
            ),
            ScheduledCommand::from(
                "3:trail:-0.0,1.0000000000000002:0.5:0.30000000000000004"
                    .parse::<RegionFieldRemoval>()
                    .expect("trail removal"),
            ),
            ScheduledCommand::from(
                "3:nutrient:1,2:0.5:-0.0"
                    .parse::<RegionFieldRemoval>()
                    .expect("nutrient no-op"),
            ),
            ScheduledCommand::from(
                "4:0:1.0000000000000002:0=-0.0,7=0.6"
                    .parse::<SourceEdit>()
                    .expect("source"),
            ),
            ScheduledCommand::from(
                "4:-0.0,1.0000000000000002:0.5:recycle"
                    .parse::<Removal>()
                    .expect("removal"),
            ),
            ScheduledCommand::from(
                "5:1,2:3:1.2345678901234567"
                    .parse::<Introduction>()
                    .expect("founders"),
            ),
            ScheduledCommand::from(
                "5:18446744073709551615:1,2:3:1.0000000000000002"
                    .parse::<CloneIntroduction>()
                    .expect("clones"),
            ),
        ];
        for command in scheduled {
            let text = serde_json::to_string(&command).expect("serialize schedule");
            let restored: ScheduledCommand = serde_json::from_str(&text).expect("read schedule");
            assert_eq!(
                super::commands(&[restored])[0].canonical_bytes(),
                super::commands(&[command])[0].canonical_bytes(),
                "{text}"
            );
        }
    }

    #[test]
    fn clone_introductions_parse_exact_donor_and_existing_introduction_fields() {
        let cloning: CloneIntroduction = " 40 : 18446744073709551615 : 3 , 7 : 2 : 12.5 "
            .parse()
            .expect("clone introduction");
        assert_eq!(
            cloning,
            CloneIntroduction {
                tick: 40,
                donor: u64::MAX,
                cell: [3, 7],
                count: 2,
                energy: 12.5,
            }
        );
        let command = ScheduledCommand::from(cloning);
        assert_eq!(command.tick(), 40);
        assert_eq!(
            command.intervention(),
            Intervention::IntroduceClones {
                donor: flife_core::ids::OrganismId::new(u64::MAX),
                cell: [3, 7],
                count: 2,
                energy: 12.5,
            }
        );
        for invalid in [
            "40:3,7:2:12.5",
            "40:1:3,7:2:12.5:extra",
            "40:-1:3,7:2:12.5",
            "40:18446744073709551616:3,7:2:12.5",
            "-1:1:3,7:2:12.5",
            "40:1:3,7,8:2:12.5",
            "40:1:3,7:-1:12.5",
            "40:1:3,7:2:no",
        ] {
            assert!(invalid.parse::<CloneIntroduction>().is_err(), "{invalid}");
        }
    }

    #[test]
    fn source_edits_require_an_explicit_replacement_power_and_composition() {
        let edit: SourceEdit = " 40 : 3 : 2.5 : 0 = 0.6 , 7 = -0.0 , 31 = -0.8 "
            .parse()
            .expect("source edit");
        let mut direction = [0.0; MATERIAL_CHANNELS];
        direction[0] = 0.6;
        direction[7] = -0.0;
        direction[31] = -0.8;
        assert_eq!(edit.tick, 40);
        assert_eq!(edit.source, 3);
        assert_eq!(edit.power.to_bits(), 2.5_f64.to_bits());
        assert_eq!(
            edit.direction.map(f64::to_bits),
            direction.map(f64::to_bits)
        );
        let scheduled = ScheduledCommand::from(edit);
        assert_eq!(scheduled.tick(), 40);
        assert_eq!(
            scheduled.intervention(),
            Intervention::EditSource {
                source: 3,
                power: 2.5,
                direction,
            }
        );
        let off: SourceEdit = "0:0:0:0=0".parse().expect("explicitly zero");
        assert_eq!(off.power.to_bits(), 0.0_f64.to_bits());
        assert_eq!(off.direction.map(f64::to_bits), [0; MATERIAL_CHANNELS]);
        for bad in [
            "",
            "1:0:2",
            "1:0:2:",
            "1:0:2:0=1:extra",
            "1:0:2:0=1,0=0",
            "1:0:2:32=0",
            "1:0:2:31",
            "1:0:2:0=bad",
            "1:-1:2:0=0",
            "1:4294967296:2:0=0",
            "-1:0:2:0=0",
            "1:0:bad:0=0",
        ] {
            assert!(bad.parse::<SourceEdit>().is_err(), "{bad}");
        }
    }

    #[test]
    fn source_shifts_parse_and_serialize_exact_signed_displacements() {
        let shift: SourceShift = " 40 : 3 : -12.5 , -0.0 ".parse().expect("source shift");
        assert_eq!((shift.tick, shift.source), (40, 3));
        assert_eq!(
            shift.displacement.map(f64::to_bits),
            [(-12.5_f64).to_bits(), (-0.0_f64).to_bits()]
        );
        let scheduled = ScheduledCommand::from(shift);
        assert_eq!(scheduled.tick(), 40);
        assert_eq!(
            scheduled.intervention(),
            Intervention::ShiftSource {
                source: 3,
                displacement: [-12.5, -0.0],
            }
        );
        let encoded = serde_json::to_value(scheduled).expect("encode");
        assert_eq!(encoded["kind"], "shift-source");
        let decoded: ScheduledCommand = serde_json::from_value(encoded).expect("decode");
        assert_eq!(
            super::commands(&[decoded])[0].canonical_bytes(),
            super::commands(&[scheduled])[0].canonical_bytes()
        );
        for bad in [
            "",
            "1:0:2",
            "1:0:2,3:extra",
            "1:0:2,3,4",
            "1:-1:2,3",
            "-1:0:2,3",
            "1:4294967296:2,3",
            "1:0:no,3",
        ] {
            assert!(bad.parse::<SourceShift>().is_err(), "{bad}");
        }
    }

    #[test]
    fn source_edits_follow_the_established_command_groups_without_renumbering_them() {
        let injection: Injection = "9:0,0:1".parse().expect("cell");
        let region: RegionInjection = "8:1,1:1:2".parse().expect("region");
        let material: RegionMaterial = "7:1,1:1:3:0=0".parse().expect("material");
        let edits = ["2:0:0:0=0", "1:1:12:5=-1"]
            .map(|text| text.parse::<SourceEdit>().expect("source edit"));
        let brushes = ScheduledCommand::listed_with_regions(
            &[injection],
            &[],
            &[],
            &[],
            &[region],
            &[material],
        );
        let listed = ScheduledCommand::listed_with_sources(
            &[injection],
            &[],
            &[],
            &[],
            &[region],
            &[material],
            &edits,
        );
        assert_eq!(&listed[..brushes.len()], brushes.as_slice());
        assert_eq!(
            &listed[brushes.len()..],
            &[
                ScheduledCommand::EditSource(edits[0]),
                ScheduledCommand::EditSource(edits[1])
            ]
        );
        let commands = super::commands(&listed);
        assert_eq!(
            commands
                .iter()
                .map(|command| command.id.get())
                .collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 5]
        );
        assert_eq!(
            listed
                .iter()
                .map(ScheduledCommand::tick)
                .collect::<Vec<_>>(),
            vec![9, 8, 7, 2, 1],
            "identity order does not sort away each group's command-line order"
        );
    }

    #[test]
    fn region_brushes_parse_world_coordinates_total_energy_and_signed_composition() {
        let region: RegionInjection = " 40 : 3.5 , 7.25 : 2 : 12.5 ".parse().expect("region");
        assert_eq!(
            region,
            RegionInjection {
                tick: 40,
                center: [3.5, 7.25],
                radius: 2.0,
                amount: 12.5,
            }
        );
        let material: RegionMaterial = "40:3.5,7.25:2:12.5:0=0.6,31=-0.8"
            .parse()
            .expect("material region");
        let mut direction = [0.0; MATERIAL_CHANNELS];
        direction[0] = 0.6;
        direction[31] = -0.8;
        assert_eq!(material.direction, direction);
        let old = Injection {
            tick: 1,
            cell: [0, 0],
            amount: 1.0,
        };
        let listed =
            ScheduledCommand::listed_with_regions(&[old], &[], &[], &[], &[region], &[material]);
        assert_eq!(listed[0], ScheduledCommand::Inject(old));
        assert_eq!(listed[1].tick(), 40);
        assert_eq!(
            listed[1].intervention(),
            Intervention::InjectEnergyRegion {
                center: [3.5, 7.25],
                radius: 2.0,
                amount: 12.5,
            }
        );
        assert_eq!(
            listed[2].intervention(),
            Intervention::InjectMaterialRegion {
                center: [3.5, 7.25],
                radius: 2.0,
                amount: 12.5,
                direction,
            }
        );
        for bad in ["", "1:2,3:4", "1:2,3:4:5:6", "-1:2,3:4:5", "1:2,3,4:5:6"] {
            assert!(bad.parse::<RegionInjection>().is_err(), "{bad}");
        }
        for bad in [
            "1:2,3:4:5",
            "1:2,3:4:5:",
            "1:2,3:4:5:32=1",
            "1:2,3:4:5:0=0.5,0=0.5",
            "1:2,3:4:5:0=1:6",
        ] {
            assert!(bad.parse::<RegionMaterial>().is_err(), "{bad}");
        }
    }

    #[test]
    fn trail_regions_parse_exactly_eight_local_channels() {
        let region: RegionTrail = "40:3.5,-0.0:2:12.5:0=0.6,7=-0.8"
            .parse()
            .expect("trail region");
        let mut direction = [0.0; TRAIL_CHANNELS];
        direction[0] = 0.6;
        direction[7] = -0.8;
        assert_eq!(region.direction, direction);
        assert_eq!(region.center[1].to_bits(), (-0.0_f64).to_bits());
        let scheduled = ScheduledCommand::from(region);
        assert_eq!(scheduled.tick(), 40);
        assert_eq!(
            scheduled.intervention(),
            Intervention::InjectTrailRegion {
                center: [3.5, -0.0],
                radius: 2.0,
                amount: 12.5,
                direction,
            }
        );
        let encoded = serde_json::to_value(scheduled).expect("encode");
        assert_eq!(encoded["kind"], "inject-trail-region");
        assert_eq!(encoded["direction"].as_array().expect("channels").len(), 8);
        let neutral: RegionTrail = "0:0,0:1:1:0=0".parse().expect("neutral energy");
        assert_eq!(neutral.direction, [0.0; TRAIL_CHANNELS]);
        for bad in [
            "1:2,3:4:5",
            "1:2,3:4:5:",
            "1:2,3:4:5:8=1",
            "1:2,3:4:5:31=1",
            "1:2,3:4:5:0=0.5,0=0.5",
            "1:2,3:4:5:0=1:6",
        ] {
            assert!(bad.parse::<RegionTrail>().is_err(), "{bad}");
        }
        for count in [7, 9, MATERIAL_CHANNELS] {
            let mut invalid = encoded.clone();
            invalid["direction"] = serde_json::json!(vec![0.0; count]);
            assert!(serde_json::from_value::<ScheduledCommand>(invalid).is_err());
        }
    }

    #[test]
    fn field_removal_regions_name_the_carrier_and_a_bounded_fraction() {
        let region: RegionFieldRemoval = " 40 : trail : 3.5 , -0.0 : 2 : 0.25 "
            .parse()
            .expect("trail removal");
        let command = ScheduledCommand::from(region);
        assert_eq!(command.tick(), 40);
        assert_eq!(region.center[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(
            command.intervention(),
            Intervention::RemoveFieldRegion {
                carrier: FieldCarrier::Trail,
                center: [3.5, -0.0],
                radius: 2.0,
                fraction: 0.25,
            }
        );
        let encoded = serde_json::to_value(command).expect("encoded command");
        assert_eq!(
            encoded,
            serde_json::json!({
                "kind": "remove-field-region", "tick": 40, "carrier": "trail",
                "center": [3.5, -0.0], "radius": 2.0, "fraction": 0.25,
            })
        );
        for fraction in ["0", "-0.0", "1"] {
            let removal: RegionFieldRemoval = format!("0:nutrient:0,0:1:{fraction}")
                .parse()
                .expect("inclusive fraction endpoints");
            assert_eq!(removal.carrier, FieldCarrier::Nutrient);
            assert_eq!(
                removal.fraction.to_bits(),
                fraction.parse::<f64>().expect("fraction").to_bits()
            );
        }
        for invalid in [
            "",
            "1:trail:2,3:4",
            "1:trail:2,3:4:0.5:extra",
            "-1:trail:2,3:4:0.5",
            "1:trail:2,3,4:1:0.5",
            "1:unknown:2,3:4:0.5",
            "1:0:2,3:4:0.5",
            "1:trail:2,3:4:-0.1",
            "1:trail:2,3:4:1.0000000000000002",
            "1:trail:2,3:4:NaN",
            "1:trail:2,3:4:inf",
            "1:trail:2,3:4:-inf",
        ] {
            assert!(invalid.parse::<RegionFieldRemoval>().is_err(), "{invalid}");
        }
        for invalid in [
            serde_json::json!("unknown"),
            serde_json::json!(0),
            serde_json::Value::Null,
        ] {
            let mut malformed = encoded.clone();
            malformed["carrier"] = invalid;
            assert!(serde_json::from_value::<ScheduledCommand>(malformed).is_err());
        }
    }

    /// `TICK:X,Y:COUNT:ENERGY`, in that order, and nothing else.
    #[test]
    fn an_introduction_is_tick_cell_count_and_energy() {
        assert_eq!(
            "40:3,7:12:2.5".parse::<Introduction>(),
            Ok(Introduction {
                tick: 40,
                cell: [3, 7],
                count: 12,
                energy: 2.5,
            })
        );
        assert_eq!(
            " 1 : 0 , 31 : 1 : 1e-3 ".parse::<Introduction>(),
            Ok(Introduction {
                tick: 1,
                cell: [0, 31],
                count: 1,
                energy: 0.001,
            })
        );
        for bad in [
            "",
            "40:3,7:12",
            "40:3,7:12:2.5:1",
            "40:3:12:2.5",
            "40:3,7:-1:2.5",
            "40:3,7:1.5:2.5",
            "40:3,7:4294967296:2.5",
            "40:3,7:12:x",
            "-1:3,7:12:2.5",
        ] {
            assert!(bad.parse::<Introduction>().is_err(), "{bad}");
        }
    }

    /// `TICK:X,Y:AMOUNT:K=V,…`: named channels below the channel count,
    /// each once, the rest zero; nothing else.
    #[test]
    fn a_material_is_tick_cell_amount_and_named_channels() {
        let mut direction = [0.0; MATERIAL_CHANNELS];
        direction[0] = 0.6;
        direction[31] = -0.8;
        assert_eq!(
            "40:3,7:2.5:0=0.6,31=-0.8".parse::<Material>(),
            Ok(Material {
                tick: 40,
                cell: [3, 7],
                amount: 2.5,
                direction,
            })
        );
        let mut direction = [0.0; MATERIAL_CHANNELS];
        direction[4] = 1.0;
        assert_eq!(
            " 1 : 0 , 0 : 1 : 4 = 1 ".parse::<Material>(),
            Ok(Material {
                tick: 1,
                cell: [0, 0],
                amount: 1.0,
                direction,
            })
        );
        for bad in [
            "",
            "40:3,7:2.5",
            "40:3,7:2.5:",
            "40:3:2.5:0=1",
            "40:3,7:2.5:32=0.5",
            "40:3,7:2.5:1=0.5,1=0.2",
            "40:3,7:2.5:1",
            "40:3,7:2.5:x=0.5",
            "40:3,7:2.5:1=y",
            "40:3,7:2.5:1=0.5:9",
        ] {
            assert!(bad.parse::<Material>().is_err(), "{bad}");
        }
    }

    /// Injections, then materials, then removals, then introductions, each
    /// in the order given: the identities 1, 2, … the command line assigns.
    #[test]
    fn listed_commands_are_injections_then_materials_then_removals_then_introductions() {
        let injection = |tick| Injection {
            tick,
            cell: [1, 2],
            amount: 1.0,
        };
        let material = |tick| Material {
            tick,
            cell: [3, 4],
            amount: 2.0,
            direction: [0.0; MATERIAL_CHANNELS],
        };
        let removal = Removal {
            tick: 1,
            center: [5.0, 6.0],
            radius: 1.0,
            disposition: Disposition::Remove,
        };
        let introduction = |tick| Introduction {
            tick,
            cell: [7, 8],
            count: 3,
            energy: 1.0,
        };
        assert_eq!(
            ScheduledCommand::listed(
                &[injection(9), injection(8)],
                &[material(7), material(6)],
                &[removal],
                &[introduction(5), introduction(4)]
            ),
            vec![
                ScheduledCommand::Inject(injection(9)),
                ScheduledCommand::Inject(injection(8)),
                ScheduledCommand::Material(material(7)),
                ScheduledCommand::Material(material(6)),
                ScheduledCommand::Remove(removal),
                ScheduledCommand::Introduce(introduction(5)),
                ScheduledCommand::Introduce(introduction(4)),
            ]
        );
    }

    /// `TICK:X,Y:RADIUS:DISPOSITION`, in that order, and nothing else.
    #[test]
    fn a_removal_is_tick_centre_radius_and_disposition() {
        assert_eq!(
            "66:9.5,2:3.25:recycle".parse::<Removal>(),
            Ok(Removal {
                tick: 66,
                center: [9.5, 2.0],
                radius: 3.25,
                disposition: Disposition::Recycle,
            })
        );
        assert_eq!(
            " 3 : 5 , 6 : 2 : remove ".parse::<Removal>(),
            Ok(Removal {
                tick: 3,
                center: [5.0, 6.0],
                radius: 2.0,
                disposition: Disposition::Remove,
            })
        );
        for bad in [
            "",
            "3:5,6:2",
            "3:5:2:remove",
            "3:5,6:2:erase",
            "3:5,6:2:remove:1",
            "x:5,6:2:dissipate",
            "3:5,6:r:dissipate",
        ] {
            assert!(bad.parse::<Removal>().is_err(), "{bad}");
        }
    }

    /// `TICK:X,Y:AMOUNT`, in that order, and nothing else.
    #[test]
    fn an_injection_is_tick_cell_and_amount() {
        assert_eq!(
            "66:9,2:3.5".parse::<Injection>(),
            Ok(Injection {
                tick: 66,
                cell: [9, 2],
                amount: 3.5,
            })
        );
        assert_eq!(
            " 3 : 5 , 6 : 2 ".parse::<Injection>(),
            Ok(Injection {
                tick: 3,
                cell: [5, 6],
                amount: 2.0,
            })
        );
        for bad in [
            "",
            "3:5,6",
            "3:5:2.0",
            "3:5,6:2.0:1",
            "x:5,6:2.0",
            "3:5,-6:2.0",
            "3:5,6:y",
        ] {
            assert!(bad.parse::<Injection>().is_err(), "{bad}");
        }
    }
}
