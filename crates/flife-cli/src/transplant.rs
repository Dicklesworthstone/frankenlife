//! Transplants (FL-042; plan §14.5): a local package grafted into a host
//! world as it is founded, made a new run directory.
//!
//! [`transplant`] reads and verifies a package ([`read_package`]), founds
//! the host from its configuration, grafts the selected package components into it
//! ([`World::graft`]) with the disk's centre moved to the requested
//! position, snapped to whole cells so that cells land on cells, and writes
//! the grafted world as the founding checkpoint of a new run directory.
//! `flife resume` continues it.
//!
//! - With `Whole` (the default), the run directory's configuration is the host's, and everything
//!   outside the disk is the host's: its field, sources, organisms and
//!   identity allocators. The package's field cells replace the host's
//!   under them, every plane; the host's founders inside the disk are
//!   displaced; the package's organisms enter as founders with the host's
//!   next identities, kin kept as kin. The ledger opens at the grafted
//!   world's holdings: the host's, less what was displaced, plus the
//!   package's endowment.
//! - `Organisms` replaces only the host organisms in the disk, preserving
//!   every host field plane. `Field` replaces only the selected cells and
//!   preserves the host population, genomes and identities. Only transferred
//!   components contribute to the reported displacement and endowment.
//! - The grafted world is not the world its configuration founds, so the
//!   run has no founding world to fall back to. Its catalog records a
//!   transplant session ([`transplant_session`]: the package container's
//!   SHA-256, the host configuration's hash, the offset and the name), never
//!   [`RUN_SESSION`], and [`crate::persist::recover`] refuses a run of
//!   another session none of whose checkpoints restores.
//! - `transplant.json` in the run directory holds the record the command
//!   emits: the package, the host, what the graft did, the founding
//!   checkpoint and the memory admission. It is written last, to a
//!   temporary name renamed into place.
//! - Memory (FL-043) is admitted as a run's is, against the host's
//!   `[execution] maximum_total_bytes`: the host world's terms, the
//!   founding checkpoint's (streamed, `pause-and-stream`, whatever the
//!   configuration's mode) and, as the package term, the package's restored
//!   world ([`World::held_bytes`]), what its restore held beside it
//!   ([`World::restored_bytes`]: the retained chunks and the larger
//!   of the field and genome windows), and what the graft makes before it releases the
//!   host's selected parts ([`World::graft_bytes_with_contents`]).
//!   Reading holds the package's world and its restore's bytes at once,
//!   before the host is founded; the graft holds that world, the host's and
//!   its own parts. The sum bounds both. No controller backend is installed: the
//!   transplant takes no step.
//!
//! Every refusal (a position outside the host, a run directory that holds
//! anything, a checkpoint the host's budget cannot take, a package that
//! does not verify, incompatible selected field or organism components,
//! a disk that wraps onto itself in a narrower host, a package
//! organism the host's limits refuse, a population or genome quota too
//! small, a memory budget too small for the host and the package together)
//! comes before anything is written. A failure while the run directory is
//! written (the host refusing a write, or the founding checkpoint's
//! encoding) leaves no run that silently refounds: before the catalog exists the
//! directory is not a run directory, and after it, with no checkpoint that
//! restores, `flife resume` refuses it; once the founding checkpoint is
//! published it is a run that resumes, missing only `transplant.json`.
//!
//! [`World::graft`]: flife_engine::World::graft
//! [`World::held_bytes`]: flife_engine::World::held_bytes
//! [`World::restored_bytes`]: flife_engine::World::restored_bytes
//! [`World::graft_bytes_with_contents`]: flife_engine::World::graft_bytes_with_contents

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use flife_core::canonical::Sha256Digest;
use flife_core::ids::SessionId;
use flife_core::memory::total;
use flife_core::{CoreError, Holdings, ValidatedConfig};
pub use flife_engine::GraftContents;
use flife_engine::{NumericalProfile, World};
use flife_field::FieldGrid;
use flife_runtime::{CommandBook, Journal as _, SessionConfig};
use flife_store::CommandJournal;
use serde::{Deserialize, Serialize};

use crate::branch::BRANCH_NAME_MAX_BYTES;
use crate::checkpointing::{self, CheckpointMode};
use crate::discovery::publish;
use crate::memory::MemoryAdmission;
use crate::package::{Package, PackageSource, read_package, read_package_manifest};
use crate::persist::{
    CATALOG_FILE, CONFIG_FILE, Checkpoints, Persistence, StoreDurability, build_manifest, create,
    on_plain_thread, vacant, write_manifest,
};
use crate::run::{CheckpointAt, RUN_SCHEMA, RUN_SESSION, Record, found};

/// The record a transplant run directory keeps.
pub const TRANSPLANT_FILE: &str = "transplant.json";

/// A package-founded experimental condition. Scientific identity contains
/// exact geometry and verified content identifiers, never a machine's path.
/// Deserialized designs can be analyzed without the original package; only
/// the resolver supplies an execution location.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundingTransplant {
    #[serde(skip)]
    directory: PathBuf,
    /// SHA-256 of the package's world container.
    pub package_sha256: String,
    /// Scientific digest of the cropped world.
    pub package_digest: String,
    /// Canonical package metadata with the informational source path removed.
    pub manifest_sha256: String,
    /// Exact source crop centre.
    pub crop_center_bits: [u64; 2],
    /// Exact source crop radius.
    pub crop_radius_bits: u64,
    /// Exact requested destination in host world units.
    pub at_bits: [u64; 2],
    /// whole, organisms or field.
    pub contents: String,
}

impl PartialEq for FoundingTransplant {
    fn eq(&self, other: &Self) -> bool {
        self.package_sha256 == other.package_sha256
            && self.package_digest == other.package_digest
            && self.manifest_sha256 == other.manifest_sha256
            && self.crop_center_bits == other.crop_center_bits
            && self.crop_radius_bits == other.crop_radius_bits
            && self.at_bits == other.at_bits
            && self.contents == other.contents
    }
}

fn manifest_identity(package: &Package) -> Result<String, CoreError> {
    let mut normalized = package.clone();
    normalized.source.run_dir.clear();
    let bytes = serde_json::to_vec(&normalized)
        .map_err(|error| conflict(format!("encode founding package: {error}")))?;
    Ok(Sha256Digest::of(&bytes).to_hex())
}

impl FoundingTransplant {
    fn of(
        directory: PathBuf,
        package: &Package,
        at: [f64; 2],
        contents: GraftContents,
    ) -> Result<Self, CoreError> {
        Ok(Self {
            directory,
            package_sha256: package.world.sha256.clone(),
            package_digest: package.world.digest.clone(),
            manifest_sha256: manifest_identity(package)?,
            crop_center_bits: package.crop.center_bits,
            crop_radius_bits: package.crop.radius_bits,
            at_bits: at.map(f64::to_bits),
            contents: contents.name().into(),
        })
    }

    fn selected(&self) -> Result<GraftContents, CoreError> {
        match self.contents.as_str() {
            "whole" => Ok(GraftContents::Whole),
            "organisms" => Ok(GraftContents::Organisms),
            "field" => Ok(GraftContents::Field),
            other => Err(conflict(format!(
                "unknown founding transplant contents {other:?}"
            ))),
        }
    }

    fn offset(&self, config: &ValidatedConfig) -> Result<[i64; 2], CoreError> {
        let at = self.at_bits.map(f64::from_bits);
        let center = self.crop_center_bits.map(f64::from_bits);
        let radius = f64::from_bits(self.crop_radius_bits);
        let shape = &config.config().world;
        let sides = [shape.width, shape.height];
        if !radius.is_finite()
            || radius <= 0.0
            || !(0..2).all(|axis| {
                center[axis].is_finite()
                    && at[axis].is_finite()
                    && (0.0..sides[axis]).contains(&at[axis])
            })
        {
            return Err(conflict(
                "invalid founding transplant crop or destination".into(),
            ));
        }
        for digest in [
            &self.package_sha256,
            &self.package_digest,
            &self.manifest_sha256,
        ] {
            if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return Err(conflict(
                    "invalid founding transplant content identity".into(),
                ));
            }
        }
        let grid = FieldGrid::from_config(config)?;
        let cells = [grid.cell_width(), grid.cell_height()];
        let moved = [0, 1].map(|axis| ((at[axis] - center[axis]) / cells[axis]).round());
        if moved.iter().any(|&value| {
            !value.is_finite() || value < i64::MIN as f64 || value >= -(i64::MIN as f64)
        }) {
            return Err(conflict(
                "founding transplant offset exceeds whole-cell coordinates".into(),
            ));
        }
        Ok(moved.map(|value| value as i64))
    }

    /// A package-founded run must never be recovered by regenerating the
    /// host's unrelated random founders after losing its checkpoints.
    pub(crate) fn session(&self, config: &ValidatedConfig) -> Result<SessionId, CoreError> {
        let definition = serde_json::to_vec(self)
            .map_err(|error| conflict(format!("encode founding transplant identity: {error}")))?;
        let name = format!("experiment:{}", Sha256Digest::of(&definition).to_hex());
        let session = transplant_session_with_contents(
            &self.package_sha256,
            config.config_hash(),
            self.offset(config)?,
            &name,
            self.selected()?,
        );
        if session == RUN_SESSION {
            return Err(conflict(
                "founding transplant identity collides with a fresh run".into(),
            ));
        }
        Ok(session)
    }

    fn check_package(&self, package: &Package) -> Result<(), CoreError> {
        let actual = Self::of(
            PathBuf::new(),
            package,
            self.at_bits.map(f64::from_bits),
            self.selected()?,
        )?;
        if self != &actual {
            return Err(conflict(
                "the transplant package changed after the experiment was resolved".into(),
            ));
        }
        Ok(())
    }

    /// Release the package and all graft scratch before the caller grants
    /// the runtime backend its separate memory allowance.
    pub(crate) fn found(
        &self,
        config: &ValidatedConfig,
        workers: Option<NonZeroUsize>,
        checkpoint_bytes: u64,
    ) -> Result<(World, FoundingTransplantRecord), CoreError> {
        let session = self.session(config)?;
        if self.directory.as_os_str().is_empty() {
            return Err(conflict(
                "a package-founded run needs a resolved package directory".into(),
            ));
        }
        self.check_package(&read_package_manifest(&self.directory)?)?;
        let (package, crop) = read_package(&self.directory, NumericalProfile::reference_f32()?)?;
        self.check_package(&package)?;
        let mut world = crate::run::found_on(config, workers)?;
        let contents = self.selected()?;
        let memory = world.admit_memory_beside(
            false,
            checkpoint_bytes,
            0,
            total([
                crop.held_bytes(),
                crop.restored_bytes(),
                world.graft_bytes_with_contents(&crop, contents),
            ]),
        )?;
        let host = TransplantHost {
            config_hash: config.config_hash().to_hex(),
            founders: u64::try_from(world.population().len()).unwrap_or(u64::MAX),
            digest: world.digest().to_hex(),
        };
        let disk = package.crop.disk();
        let graft = world.graft_with_contents(
            &crop,
            disk.center,
            disk.radius,
            self.offset(config)?,
            contents,
        )?;
        drop(crop);
        let record = FoundingTransplantRecord {
            schema: RUN_SCHEMA.into(),
            record: "experiment-founding-transplant".into(),
            definition: self.clone(),
            package: TransplantPackage {
                dir: self.directory.display().to_string(),
                sha256: package.world.sha256,
                digest: package.world.digest,
                source: package.source,
            },
            host,
            graft: GraftRecord::of(graft, self.at_bits.map(f64::from_bits), contents),
            session: session.get(),
            memory,
        };
        Ok((world, record))
    }
}

/// Resolve a package path without retaining a restored donor world. The
/// bounded declaration is pinned now and authenticated again for every job.
pub(crate) fn resolve_founding_transplant(
    directory: &Path,
    at: [f64; 2],
    contents: GraftContents,
) -> Result<FoundingTransplant, CoreError> {
    let package = read_package_manifest(directory)?;
    let directory = std::fs::canonicalize(directory)
        .map_err(|error| conflict(format!("resolve package {}: {error}", directory.display())))?;
    FoundingTransplant::of(directory, &package, at, contents)
}

/// Actual founding state and its startup admission, separate from the
/// configured host and the later controller-backend admission.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundingTransplantRecord {
    /// Versioned run schema.
    pub schema: String,
    /// experiment-founding-transplant.
    pub record: String,
    /// Content-bound scientific input.
    pub definition: FoundingTransplant,
    /// Verified package and its informational location.
    pub package: TransplantPackage,
    /// Host before the selected graft.
    pub host: TransplantHost,
    /// What was actually transferred.
    pub graft: GraftRecord,
    /// Durable session, distinct from an ordinary founded run.
    pub session: u64,
    /// Peak admission for package restoration and graft staging.
    pub memory: MemoryAdmission,
}

impl FoundingTransplantRecord {
    pub(crate) fn publish(
        &self,
        directory: &Path,
        durability: StoreDurability,
    ) -> Result<(), CoreError> {
        let mut text = serde_json::to_string_pretty(self)
            .map_err(|error| conflict(format!("encode founding transplant: {error}")))?;
        text.push('\n');
        publish(directory, TRANSPLANT_FILE, text.as_bytes(), durability)
    }
}

/// What to transplant, and where.
#[derive(Debug, Clone, PartialEq)]
pub struct TransplantOptions {
    /// Where the package's disk centre goes in the host: a world position,
    /// snapped to the nearest whole-cell move.
    pub at: [f64; 2],
    /// Transfer both components (`Whole`), only the package's organisms,
    /// or only its field. The unselected host component is preserved.
    pub contents: GraftContents,
    /// The transplant's name, part of its identity; the new directory's
    /// name if `None`.
    pub name: Option<String>,
    /// How the founding checkpoint and the record are written.
    pub durability: StoreDurability,
}

/// The package a transplant grafted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransplantPackage {
    /// Its directory, as given.
    pub dir: String,
    /// Its world container's SHA-256.
    pub sha256: String,
    /// The cropped world's digest.
    pub digest: String,
    /// Where it was cut from.
    pub source: PackageSource,
}

/// The host a transplant grafted into.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransplantHost {
    /// Its configuration's canonical hash: the run's.
    pub config_hash: String,
    /// Its founders.
    pub founders: u64,
    /// The founded host's digest, before the graft.
    pub digest: String,
}

/// Energy held, as a record reports it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeldEnergy {
    /// In the field.
    pub field: f64,
    /// In organisms.
    pub organisms: f64,
    /// Their sum.
    pub total: f64,
}

impl From<Holdings> for HeldEnergy {
    fn from(holdings: Holdings) -> Self {
        Self {
            field: holdings.field(),
            organisms: holdings.organisms(),
            total: holdings.total(),
        }
    }
}

/// What the graft did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraftRecord {
    /// `whole`, `organisms` or `field`: which package components were transferred.
    pub contents: String,
    /// The position asked for.
    pub at: [f64; 2],
    /// Where the disk's centre went: the package's centre moved by
    /// `offset` whole cells, wrapped.
    pub center: [f64; 2],
    /// The disk's radius in world units.
    pub radius: f64,
    /// Whole cells the disk moved by, in x and y.
    pub offset: [i64; 2],
    /// Host cells replaced.
    pub cells: u64,
    /// The energy they held.
    pub displaced_field: f64,
    /// Host founders displaced.
    pub displaced_organisms: u64,
    /// Their energy.
    pub displaced_organism_energy: f64,
    /// Organisms grafted.
    pub organisms: u64,
    /// The new lineages they form.
    pub lineages: u64,
    /// The host's holdings before the graft.
    pub before: HeldEnergy,
    /// The selected package components' endowment; the excluded component is zero.
    pub endowment: HeldEnergy,
    /// The grafted world's holdings.
    pub after: HeldEnergy,
}

impl GraftRecord {
    fn of(graft: flife_engine::Graft, at: [f64; 2], contents: GraftContents) -> Self {
        Self {
            contents: contents.name().into(),
            at,
            center: graft.center,
            radius: graft.radius,
            offset: graft.offset,
            cells: graft.cells,
            displaced_field: graft.displaced_field,
            displaced_organisms: graft.displaced_organisms,
            displaced_organism_energy: graft.displaced_organism_energy,
            organisms: graft.organisms,
            lineages: graft.lineages,
            before: graft.before.into(),
            endowment: graft.endowment.into(),
            after: graft.after.into(),
        }
    }
}

/// The session a transplant named `name` runs: the first eight bytes,
/// little-endian, of the SHA-256 of `frankenlife.transplant-session.v1`, a
/// zero byte, the package container's SHA-256 (hex), the host
/// configuration's hash, the offset's two little-endian `i64`s and the name.
#[must_use]
pub fn transplant_session(
    package: &str,
    host: Sha256Digest,
    offset: [i64; 2],
    name: &str,
) -> SessionId {
    transplant_session_with_contents(package, host, offset, name, GraftContents::Whole)
}

/// The session identity for the explicitly selected transplant contents.
/// Whole-colony transplants retain their original identity. Selective
/// transplants use a separate domain and bind their component selection,
/// so identical source, host, offset and name cannot conflate the controls.
#[must_use]
pub fn transplant_session_with_contents(
    package: &str,
    host: Sha256Digest,
    offset: [i64; 2],
    name: &str,
    contents: GraftContents,
) -> SessionId {
    let mut input = if contents == GraftContents::Whole {
        b"frankenlife.transplant-session.v1\0".to_vec()
    } else {
        let mut prefix = b"frankenlife.transplant-session.v2\0".to_vec();
        prefix.extend_from_slice(contents.name().as_bytes());
        prefix.push(0);
        prefix
    };
    input.extend_from_slice(package.as_bytes());
    input.extend_from_slice(host.as_bytes());
    for step in offset {
        input.extend_from_slice(&step.to_le_bytes());
    }
    input.extend_from_slice(name.as_bytes());
    let digest = Sha256Digest::of(&input);
    let mut first = [0_u8; 8];
    first.copy_from_slice(&digest.as_bytes()[..8]);
    SessionId::new(u64::from_le_bytes(first))
}

fn conflict(detail: String) -> CoreError {
    CoreError::StateConflict {
        operation: "transplant package",
        detail,
    }
}

/// Graft the package in `package_dir` into a host founded from `host`, at
/// `options.at`, as the new (or empty) run directory `run_dir` (see the
/// [module documentation](self)), returning the [`Record::Transplant`] that
/// describes it.
///
/// # Errors
/// [`CoreError::StateConflict`] for a name that is empty or too long, a
/// position outside the host's world, `run_dir` holding a run or other
/// files, and [`read_package`]'s and [`World::graft`]'s refusals;
/// [`CoreError::NumericalInvalid`] for a disk the host's measurement
/// refuses or a package organism the host's limits refuse;
/// [`CoreError::BudgetExhausted`] when the host cannot take the grafted
/// organisms, or its memory budget cannot take its founding checkpoint, or
/// its world and the package's together (FL-043); the store's and
/// catalog's errors.
///
/// [`World::graft`]: flife_engine::World::graft
pub fn transplant(
    package_dir: &Path,
    host: &ValidatedConfig,
    run_dir: &Path,
    options: &TransplantOptions,
) -> Result<Record, CoreError> {
    let name = match &options.name {
        Some(name) => name.clone(),
        None => run_dir
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
    };
    if name.is_empty() || name.len() > BRANCH_NAME_MAX_BYTES {
        return Err(conflict(format!(
            "a transplant name is 1 to {BRANCH_NAME_MAX_BYTES} bytes, not {}",
            name.len()
        )));
    }
    // The cheap refusals first: the host's sides are its configuration's.
    let world_shape = &host.config().world;
    let side = [world_shape.width, world_shape.height];
    if !(0..2)
        .all(|axis| options.at[axis].is_finite() && (0.0..side[axis]).contains(&options.at[axis]))
    {
        return Err(conflict(format!(
            "{:?} lies outside the host's {} × {} world",
            options.at, side[0], side[1]
        )));
    }
    vacant(run_dir)?;
    // The founding checkpoint is streamed whatever the configuration's
    // mode. Its term, then the whole peak (FL-043), are admitted before the
    // run directory is made, as a run's are.
    let persistence = Persistence {
        checkpoint_every: 0,
        durability: options.durability,
        mode: CheckpointMode::PauseAndStream,
        ..Persistence::new(run_dir, host)
    };
    let checkpointing = checkpointing::admit(host, persistence.mode, persistence.retained_bytes)?;
    let (package, crop) = read_package(package_dir, NumericalProfile::reference_f32()?)?;
    let mut world = found(host)?;
    let memory = world.admit_memory_beside(
        false,
        checkpointing.peak_bytes,
        0,
        total([
            crop.held_bytes(),
            crop.restored_bytes(),
            world.graft_bytes_with_contents(&crop, options.contents),
        ]),
    )?;
    let grid = *world.field().grid();
    let disk = package.crop.disk();
    let cell = [grid.cell_width(), grid.cell_height()];
    // Bounded by the two worlds' sides over a cell: exact as an i64.
    let offset =
        [0, 1].map(|axis| ((options.at[axis] - disk.center[axis]) / cell[axis]).round() as i64);
    let host_digest = world.digest();
    let founders = u64::try_from(world.population().len()).unwrap_or(u64::MAX);
    let graft =
        world.graft_with_contents(&crop, disk.center, disk.radius, offset, options.contents)?;
    drop(crop);

    let revision = host.config_hash();
    let session = transplant_session_with_contents(
        &package.world.sha256,
        revision,
        offset,
        &name,
        options.contents,
    );
    if session == RUN_SESSION {
        return Err(conflict(format!(
            "the transplant's session is {RUN_SESSION}, a founded run's: rename it"
        )));
    }
    let limits = SessionConfig::from_config(session, host)?;
    let mut book = CommandBook::new(session, revision, limits.command_capacity);
    book.set_durability(limits.durability);

    create(run_dir, host)?;
    let catalog = run_dir.join(CATALOG_FILE);
    on_plain_thread("record the transplant", || {
        CommandJournal::open(&catalog)?
            .open_run(session, revision)
            .map(|_| ())
    })?;
    let mut checkpoints = Checkpoints::open(&persistence, host, session)?;
    let (published, _) = checkpoints.stream_from(&world, &book, None)?;
    let Record::Checkpoint {
        sequence,
        sha256,
        bytes,
        ..
    } = published
    else {
        return Err(conflict("the founding checkpoint was not published".into()));
    };
    let transplant_package = TransplantPackage {
        dir: package_dir.display().to_string(),
        sha256: package.world.sha256,
        digest: package.world.digest,
        source: package.source,
    };
    let grafted_digest = world.digest().to_hex();
    let live = world.population().len();
    let record = Record::Transplant {
        schema: RUN_SCHEMA,
        name: name.clone(),
        session: session.get(),
        package: transplant_package.clone(),
        host: TransplantHost {
            config_hash: revision.to_hex(),
            founders,
            digest: host_digest.to_hex(),
        },
        graft: GraftRecord::of(graft, options.at, options.contents),
        checkpoint: CheckpointAt {
            sequence,
            tick: world.tick().get(),
        },
        sha256: sha256.clone(),
        bytes,
        digest: grafted_digest.clone(),
        memory: Box::new(memory),
    };
    let mut text =
        serde_json::to_string_pretty(&record).map_err(|error| CoreError::StateConflict {
            operation: "encode transplant",
            detail: error.to_string(),
        })?;
    text.push('\n');
    let transplant_sha256 = Sha256Digest::of(text.as_bytes()).to_hex();
    publish(
        run_dir,
        TRANSPLANT_FILE,
        text.as_bytes(),
        options.durability,
    )?;
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs());
    let manifest = build_manifest(
        host,
        world.tick().get(),
        book.admitted(),
        serde_json::json!({
            "run": name,
            "kind": "transplant",
            "session": session.get(),
            "parent": {
                "kind": "package",
                "package": transplant_package,
                "contents": options.contents.name(),
            },
            "created_unix_seconds": created,
        }),
        serde_json::json!({
            "host": crate::experiment::Host::current(),
            "cpu_workers": serde_json::Value::Null,
            "controllers": serde_json::Value::Null,
        }),
        serde_json::json!({
            "status": "founded",
            "tick": world.tick().get(),
            "digest": grafted_digest,
            "extinct": live == 0,
            "live": live,
        }),
        vec![
            serde_json::json!({
                "path": CONFIG_FILE,
                "sha256": revision.to_hex(),
            }),
            serde_json::json!({
                "kind": "checkpoint",
                "sequence": sequence,
                "tick": world.tick().get(),
                "sha256": sha256,
            }),
            serde_json::json!({
                "path": TRANSPLANT_FILE,
                "sha256": transplant_sha256,
            }),
        ],
    );
    write_manifest(run_dir, &manifest, options.durability)?;
    Ok(record)
}
