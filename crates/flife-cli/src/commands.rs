//! Recorded interventions and their outcomes for a saved run.
//!
//! The same recovery and journal replay used by a resumed owner establishes
//! the current boundary, without opening an owner or publishing anything.
//! The source store remains locked while history is read. As with inspection,
//! opening the store may clear a crashed writer's temporary files.

use std::collections::BTreeSet;
use std::path::Path;

use flife_core::CoreError;
use flife_core::ids::CommandId;
use flife_engine::{Intervention, TRAIL_CHANNELS};
use flife_runtime::{
    CancelReason, CommandStatus, Durability, Journal, Outcome, Target, VOLATILE_IN_MEMORY,
    WRITE_AHEAD_BEFORE_APPLY, replay_journal,
};
use flife_store::CommandJournal;
use serde::Serialize;

use crate::persist::{CATALOG_FILE, Recovered, load_saved_run, on_plain_thread};
use crate::run::{CheckpointAt, SkippedCheckpoint};

/// The saved-command listing's schema.
pub const COMMANDS_SCHEMA: &str = "frankenlife.commands.v1";

/// Which recorded commands to report.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CommandsOptions {
    /// Specific identities; an empty list selects every accepted command.
    /// Unknown identities are an error. Repeated identities appear once.
    pub ids: Vec<u64>,
    /// Include only commands that have not reached a terminal outcome.
    pub pending: bool,
}

/// The original boundary request, before admission resolves it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum CommandTarget {
    /// The first boundary that was still open when admission ran.
    NextAdmissible,
    /// An explicit committed boundary.
    At {
        /// The requested tick.
        tick: u64,
        /// Whether admission was allowed to move a late target.
        retarget: bool,
    },
}

/// A command's current state, including its exact terminal outcome.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case", tag = "state")]
pub enum CommandState {
    /// Accepted and awaiting its effective boundary.
    Pending,
    /// Sealed into a candidate, including one paused at capacity.
    Sealed,
    /// Applied and published.
    Applied {
        /// The committed boundary at which it applied.
        tick: u64,
        /// The published tick containing the change.
        published: u64,
        /// The resource epoch of that publication.
        epoch: u64,
        /// Energy moved, as reported by the intervention.
        applied: f64,
        /// Its position in the terminal-outcome stream.
        cursor: u64,
    },
    /// Ended before publication.
    Cancelled {
        /// The committed boundary at which cancellation won.
        boundary: u64,
        /// `requested` or `session-closed`.
        reason: &'static str,
        /// Its position in the terminal-outcome stream.
        cursor: u64,
    },
    /// Unable to apply.
    Failed {
        /// The recorded failure.
        detail: String,
        /// Its position in the terminal-outcome stream.
        cursor: u64,
    },
}

impl From<&CommandStatus> for CommandState {
    fn from(status: &CommandStatus) -> Self {
        match status {
            CommandStatus::Pending => Self::Pending,
            CommandStatus::Sealed => Self::Sealed,
            CommandStatus::Terminal(outcome) => match outcome {
                Outcome::Applied {
                    tick,
                    published,
                    epoch,
                    applied,
                    cursor,
                } => Self::Applied {
                    tick: tick.get(),
                    published: published.get(),
                    epoch: epoch.get(),
                    applied: *applied,
                    cursor: *cursor,
                },
                Outcome::Cancelled {
                    boundary,
                    reason,
                    cursor,
                } => Self::Cancelled {
                    boundary: boundary.get(),
                    reason: match reason {
                        CancelReason::Requested => "requested",
                        CancelReason::SessionClosed => "session-closed",
                    },
                    cursor: *cursor,
                },
                Outcome::Failed { detail, cursor } => Self::Failed {
                    detail: detail.clone(),
                    cursor: *cursor,
                },
            },
        }
    }
}

/// The exact accepted intervention payload.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum CommandIntervention {
    /// Energy added to one field cell.
    InjectEnergy {
        /// Cell coordinates.
        cell: [u32; 2],
        /// External energy.
        amount: f64,
    },
    /// Energy and signed material added to one field cell.
    InjectMaterial {
        /// Cell coordinates.
        cell: [u32; 2],
        /// External energy.
        amount: f64,
        /// All 32 chemical components per unit energy.
        direction: [f64; 32],
    },
    /// Energy distributed over a periodic disk.
    InjectEnergyRegion {
        /// Disk centre in world units.
        center: [f64; 2],
        /// Disk radius in world units.
        radius: f64,
        /// Total external energy.
        amount: f64,
    },
    /// Energy and signed material distributed over a periodic disk.
    InjectMaterialRegion {
        /// Disk centre in world units.
        center: [f64; 2],
        /// Disk radius in world units.
        radius: f64,
        /// Total external energy.
        amount: f64,
        /// All 32 chemical components per unit energy.
        direction: [f64; 32],
    },
    /// Energy and signed trail components distributed over a periodic disk.
    InjectTrailRegion {
        /// Disk centre in world units.
        center: [f64; 2],
        /// Disk radius in world units.
        radius: f64,
        /// Total external energy.
        amount: f64,
        /// All eight local trail components per unit energy.
        direction: [f64; TRAIL_CHANNELS],
    },
    /// A proportional removal of one carrier's energy and composition.
    RemoveFieldRegion {
        /// `nutrient` or `trail`.
        carrier: &'static str,
        /// Disk centre in world units.
        center: [f64; 2],
        /// Disk radius in world units.
        radius: f64,
        /// Fraction of the selected carrier removed, in `0..=1`.
        fraction: f64,
    },
    /// Replacement source power and composition.
    EditSource {
        /// The source's stable identity.
        source: u32,
        /// Energy per second; zero disables supply.
        power: f64,
        /// All 32 chemical components per unit energy.
        direction: [f64; 32],
    },
    /// A persistent translation of a source's seeded path on the torus.
    ShiftSource {
        /// The source's stable identity.
        source: u32,
        /// Signed displacement in world units, x then y.
        displacement: [f64; 2],
    },
    /// Organisms removed from a periodic disk.
    RemoveOrganisms {
        /// Disk centre in world units.
        center: [f64; 2],
        /// Disk radius in world units.
        radius: f64,
        /// `remove`, `dissipate` or `recycle`.
        disposition: &'static str,
    },
    /// Founder-drawn organisms introduced into a field cell.
    IntroduceOrganisms {
        /// Cell coordinates.
        cell: [u32; 2],
        /// Number of organisms.
        count: u32,
        /// External energy per organism.
        energy: f64,
    },
    /// Exact copies of a live donor's genome introduced into a field cell.
    IntroduceClones {
        /// The donor's stable organism identity, never a storage slot.
        donor: u64,
        /// Cell coordinates.
        cell: [u32; 2],
        /// Number of organisms.
        count: u32,
        /// External energy per organism.
        energy: f64,
    },
}

impl From<Intervention> for CommandIntervention {
    fn from(intervention: Intervention) -> Self {
        match intervention {
            Intervention::InjectEnergy { cell, amount } => Self::InjectEnergy { cell, amount },
            Intervention::InjectMaterial {
                cell,
                amount,
                direction,
            } => Self::InjectMaterial {
                cell,
                amount,
                direction,
            },
            Intervention::InjectEnergyRegion {
                center,
                radius,
                amount,
            } => Self::InjectEnergyRegion {
                center,
                radius,
                amount,
            },
            Intervention::InjectMaterialRegion {
                center,
                radius,
                amount,
                direction,
            } => Self::InjectMaterialRegion {
                center,
                radius,
                amount,
                direction,
            },
            Intervention::InjectTrailRegion {
                center,
                radius,
                amount,
                direction,
            } => Self::InjectTrailRegion {
                center,
                radius,
                amount,
                direction,
            },
            Intervention::RemoveFieldRegion {
                carrier,
                center,
                radius,
                fraction,
            } => Self::RemoveFieldRegion {
                carrier: carrier.name(),
                center,
                radius,
                fraction,
            },
            Intervention::EditSource {
                source,
                power,
                direction,
            } => Self::EditSource {
                source,
                power,
                direction,
            },
            Intervention::ShiftSource {
                source,
                displacement,
            } => Self::ShiftSource {
                source,
                displacement,
            },
            Intervention::RemoveOrganisms {
                center,
                radius,
                disposition,
            } => Self::RemoveOrganisms {
                center,
                radius,
                disposition: disposition.name(),
            },
            Intervention::IntroduceOrganisms {
                cell,
                count,
                energy,
            } => Self::IntroduceOrganisms {
                cell,
                count,
                energy,
            },
            Intervention::IntroduceClones {
                donor,
                cell,
                count,
                energy,
            } => Self::IntroduceClones {
                donor: donor.get(),
                cell,
                count,
                energy,
            },
        }
    }
}

/// One accepted command in admission order, with its original identity.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ListedCommand {
    /// The original session; inherited commands can name an ancestor.
    pub session: u64,
    /// The stable identity used for cancellation and retry.
    pub id: u64,
    /// Position in admission order, from zero.
    pub order: u64,
    /// The boundary assigned by admission.
    pub effective_tick: u64,
    /// Whether admission moved the requested boundary.
    pub retargeted: bool,
    /// How the original acceptance was held.
    pub durability: &'static str,
    /// The canonical original command's SHA-256, including its identity.
    pub content_sha256: String,
    /// The original boundary request.
    pub target: CommandTarget,
    /// The configuration revision the original request required, if any.
    pub expected_revision: Option<String>,
    /// The original accepted payload.
    pub intervention: CommandIntervention,
    /// The latest known state after checkpoint recovery and journal replay.
    pub status: CommandState,
}

/// A complete or filtered listing of a run's recorded command history.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CommandListing {
    /// `commands`.
    pub record: &'static str,
    /// [`COMMANDS_SCHEMA`].
    pub schema: &'static str,
    /// The source directory, as given.
    pub run_dir: String,
    /// The current session, which can inherit commands from earlier sessions.
    pub session: u64,
    /// The configuration revision.
    pub revision: String,
    /// The committed boundary after replaying retained journal outcomes.
    pub tick: u64,
    /// The checkpoint restored before replay, if any.
    pub checkpoint: Option<CheckpointAt>,
    /// Newer checkpoints that failed recovery, newest first.
    pub skipped: Vec<SkippedCheckpoint>,
    /// The current session's command durability.
    pub durability: &'static str,
    /// Total accepted commands, before filtering.
    pub admitted: u64,
    /// Total terminal outcomes, before filtering.
    pub outcomes: u64,
    /// Total unfinished commands, including sealed commands, before filtering.
    pub unfinished: usize,
    /// Selected commands in admission order.
    pub commands: Vec<ListedCommand>,
}

/// List recorded commands from the same recovered state a resume would open.
///
/// The store remains locked through recovery and journal replay. No session
/// is opened, no simulation tick beyond recorded outcomes is requested, and
/// no checkpoint, acceptance or outcome is published. Recovery restores a
/// complete world so that a journal's terminal outcomes are verified.
///
/// # Errors
/// Recovery and journal errors, replay or memory-admission errors, or a
/// requested identity that was never accepted by this run.
pub fn commands(run_dir: &Path, options: &CommandsOptions) -> Result<CommandListing, CoreError> {
    let Recovered {
        limits,
        checkpoints: _checkpoints,
        mut world,
        mut book,
        from,
        skipped,
        ..
    } = load_saved_run(run_dir, |_| {})?;
    world.admit_memory(false, crate::checkpointing::CHECKPOINT_FIXED_BYTES, 0)?;
    if limits.durability == Durability::WriteAhead {
        let history = on_plain_thread("read saved commands", || {
            CommandJournal::open(&run_dir.join(CATALOG_FILE))?
                .open_run(limits.session, limits.revision)
        })?;
        replay_journal(&mut world, &mut book, &history)?;
    }
    let selected: BTreeSet<CommandId> = options.ids.iter().copied().map(CommandId::new).collect();
    for &id in &selected {
        if book.command(id).is_none() {
            return Err(CoreError::StateConflict {
                operation: "list saved commands",
                detail: format!("{id} was never accepted by session {}", book.session()),
            });
        }
    }
    let mut rows = Vec::new();
    for (command, accepted) in book.history().accepted {
        if !selected.is_empty() && !selected.contains(&command.id) {
            continue;
        }
        let status = book
            .status(command.id)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "list saved commands",
                detail: format!("{} has an acceptance without a status", command.id),
            })?;
        if options.pending && matches!(status, CommandStatus::Terminal(_)) {
            continue;
        }
        rows.push(ListedCommand {
            session: command.session.get(),
            id: command.id.get(),
            order: accepted.order,
            effective_tick: accepted.effective.get(),
            retargeted: accepted.retargeted,
            durability: durability_name(accepted.durability),
            content_sha256: command.content_hash().to_hex(),
            target: match command.target {
                Target::NextAdmissible => CommandTarget::NextAdmissible,
                Target::At { tick, retarget } => CommandTarget::At {
                    tick: tick.get(),
                    retarget,
                },
            },
            expected_revision: command.expected_revision.map(|revision| revision.to_hex()),
            intervention: command.intervention.into(),
            status: status.into(),
        });
    }
    Ok(CommandListing {
        record: "commands",
        schema: COMMANDS_SCHEMA,
        run_dir: run_dir.display().to_string(),
        session: book.session().get(),
        revision: book.revision().to_hex(),
        tick: world.tick().get(),
        checkpoint: from,
        skipped,
        durability: durability_name(limits.durability),
        admitted: book.admitted(),
        outcomes: book.outcome_cursor(),
        unfinished: book.unfinished(),
        commands: rows,
    })
}

pub(crate) const fn durability_name(durability: Durability) -> &'static str {
    match durability {
        Durability::Volatile => VOLATILE_IN_MEMORY,
        Durability::WriteAhead => WRITE_AHEAD_BEFORE_APPLY,
    }
}
