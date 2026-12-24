//! Transfer the pinned experiment ending, even if the shard has since resumed the run.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use flife_core::{CoreError, Sha256Digest, ValidatedConfig};
use flife_engine::NumericalProfile;
use flife_runtime::{CommandBook, Durability, Journal, JournalRecord, SessionConfig};
use flife_store::{CatalogedRun, ChunkStore, CommandJournal, IndexedCheckpoint};

use super::{
    RecordFile, RetainedWorld, retained_conflict, retained_input, retained_session,
    verify_retained_world,
};
use crate::persist::{
    CATALOG_FILE, CONFIG_FILE, MANIFEST_FILE, STORE_DIR, ScheduledCommand, StoreDurability, create,
    identified_checkpoint, on_plain_thread, write_manifest,
};
use crate::transplant::FoundingTransplantRecord;

pub(super) struct StagedWorld {
    directory: tempfile::TempDir,
    destination: PathBuf,
}

impl StagedWorld {
    /// The experiment writer lease serializes every attempt at this path.
    pub(super) fn publish(self) -> Result<(), CoreError> {
        fs::rename(self.directory.path(), &self.destination).map_err(|error| {
            RecordFile::storage_error(&self.destination, "publish retained world", &error)
        })
    }
}

/// Build a new journal from the verified boundary rather than copying a live
/// SQLite/WAL pair (which can already contain subsequent command outcomes).
fn write_catalog(
    directory: &Path,
    book: &CommandBook,
    indexed: IndexedCheckpoint,
    durability: Durability,
) -> Result<(), CoreError> {
    on_plain_thread("write imported world catalog", || {
        let mut journal = CommandJournal::open(&directory.join(CATALOG_FILE))?;
        journal.open_run(book.session(), book.revision())?;
        if durability == Durability::WriteAhead {
            let history = book.history();
            for (command, accepted) in history.accepted {
                journal.append(&JournalRecord::Accepted { command, accepted })?;
            }
            for (id, outcome) in history.outcomes {
                journal.append(&JournalRecord::Ended { id, outcome })?;
            }
        }
        journal.index_checkpoint(indexed)?;
        journal.close()
    })
}

/// A shared seed and scientific digest can still have a different future:
/// verify the schedule and receipts against the checkpoint's actual book.
fn checked_book(
    store: &ChunkStore,
    config: &ValidatedConfig,
    indexed: IndexedCheckpoint,
    world: &RetainedWorld,
    protocol: &[ScheduledCommand],
    manifest: &serde_json::Value,
) -> Result<(CommandBook, Durability), CoreError> {
    let session = retained_session(manifest, config)?;
    let (restored, digest) = identified_checkpoint(
        store,
        world.checkpoint,
        NumericalProfile::reference_f32()?,
        config.config_hash(),
        session,
    )?;
    restored
        .world
        .admit_memory(false, crate::checkpointing::CHECKPOINT_FIXED_BYTES, 0)?;
    if digest != indexed.digest
        || restored.world.tick() != indexed.tick
        || restored.world.epoch() != indexed.epoch
        || restored.world.digest().to_hex() != world.world_digest
        || !restored.book.lineage().is_empty()
        || restored.book.is_closed()
    {
        return Err(retained_conflict(format!(
            "{} has an inconsistent experiment ending",
            world.path
        )));
    }
    drop(restored.world);
    let book = restored.book;
    let durability = SessionConfig::from_config(session, config)?.durability;
    let expected = crate::persist::scheduled(session, 1, protocol);
    if book.admitted() != expected.len() as u64
        || expected
            .iter()
            .zip(protocol)
            .enumerate()
            .any(|(order, (command, scheduled))| {
                book.command(command.id)
                    .is_none_or(|actual| actual.content_hash() != command.content_hash())
                    || book.accepted(command.id).is_none_or(|accepted| {
                        accepted.order != order as u64
                            || accepted.effective.get() != scheduled.tick()
                            || accepted.retargeted
                            || accepted.durability != durability
                    })
            })
    {
        return Err(retained_conflict(format!(
            "{} checkpoint command history disagrees with the intervention protocol",
            world.path
        )));
    }
    let provenance = &manifest["provenance"];
    if provenance["interventions"].as_u64() != Some(book.admitted())
        || ((!protocol.is_empty() || provenance.get("intervention_outcomes").is_some())
            && provenance["intervention_outcomes"]
                != serde_json::json!(super::intervention_outcomes(&book)))
    {
        return Err(retained_conflict(format!(
            "{} checkpoint command outcomes disagree with its manifest",
            world.path
        )));
    }
    Ok((book, durability))
}

pub(super) fn stage(
    source: &Path,
    dest_runs: &Path,
    row: &CatalogedRun,
    world: &RetainedWorld,
    protocol: &[ScheduledCommand],
    job_id: Sha256Digest,
    already_cataloged: bool,
) -> Result<Option<StagedWorld>, CoreError> {
    let dest_root = dest_runs
        .parent()
        .ok_or_else(|| retained_conflict("missing experiment directory"))?;
    let destination = dest_root.join(&world.path);
    let exists = match fs::symlink_metadata(&destination) {
        Ok(metadata) if metadata.is_dir() => true,
        Ok(_) => {
            return Err(retained_conflict(format!(
                "{} is not a world directory",
                destination.display()
            )));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        Err(e) => {
            return Err(RecordFile::storage_error(
                &destination,
                "inspect retained world",
                &e,
            ));
        }
    };
    let mut manifest: serde_json::Value = serde_json::from_str(&row.manifest)
        .map_err(|error| retained_conflict(error.to_string()))?;
    let (donor, config, indexed) = retained_input(source, row, world)?;
    if already_cataloged && exists {
        checked_book(&donor, &config, indexed, world, protocol, &manifest)?;
        drop(donor);
        verify_retained_world(dest_root, row, world)?;
        return Ok(None);
    }
    if exists {
        // A crash can leave a complete, published import before its catalog
        // row. Never appropriate an unrelated local run attempt at this path.
        let marker = fs::read(destination.join(MANIFEST_FILE))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok());
        if marker
            .as_ref()
            .and_then(|v| v["identity"]["job_id"].as_str())
            != Some(&job_id.to_hex())
        {
            return Err(retained_conflict(format!(
                "{} already holds another world attempt",
                destination.display()
            )));
        }
        verify_retained_world(dest_root, row, world)?;
    }
    let directory = tempfile::Builder::new()
        .prefix(".flife-world-import-")
        .tempdir_in(dest_runs)
        .map_err(|e| RecordFile::storage_error(dest_runs, "stage retained world", &e))?;
    create(directory.path(), &config)?;
    let mut store = ChunkStore::open(directory.path().join(STORE_DIR), StoreDurability::PowerLoss)?;
    store.copy_checkpoint_from(&donor, world.checkpoint)?;
    drop(donor);
    let (book, durability) = checked_book(&store, &config, indexed, world, protocol, &manifest)?;
    store.pin(world.checkpoint, &job_id)?;
    drop(store);
    write_catalog(directory.path(), &book, indexed, durability)?;
    if let Some(founding) = manifest["provenance"].get("founding_transplant") {
        let founding: FoundingTransplantRecord = serde_json::from_value(founding.clone())
            .map_err(|error| retained_conflict(error.to_string()))?;
        founding.publish(directory.path(), StoreDurability::PowerLoss)?;
    }
    // Keep the original execution provenance and point only to local artifacts.
    manifest["identity"]["job_id"] = serde_json::json!(job_id.to_hex());
    manifest["identity"]["session"] = serde_json::json!(book.session().get());
    manifest["artifacts"] = serde_json::json!([
        {"path": CONFIG_FILE, "sha256": row.config_hash},
        {"kind": "checkpoint", "sequence": world.checkpoint, "tick": world.tick,
         "sha256": world.checkpoint_sha256},
    ]);
    write_manifest(directory.path(), &manifest, StoreDurability::PowerLoss)?;
    Ok((!exists).then_some(StagedWorld {
        directory,
        destination,
    }))
}
