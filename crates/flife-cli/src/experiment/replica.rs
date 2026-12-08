//! Verify independently executed copies of a job against the evidence that will be kept.

use std::path::Path;

use flife_core::CoreError;
use flife_store::CatalogedRun;
use serde_json::Value;

use crate::trajectories::Records;

fn conflict(ordinal: u64, detail: &str) -> CoreError {
    CoreError::StateConflict {
        operation: "import experiment shard",
        detail: format!("run {ordinal} conflicts with another execution: {detail}"),
    }
}

fn omit(value: &mut Value, fields: &[&str]) {
    if let Some(object) = value.as_object_mut() {
        for key in fields {
            object.remove(*key);
        }
    }
}

fn manifest_facts(mut manifest: Value) -> Value {
    omit(&mut manifest, &["hardware"]);
    if let Some(identity) = manifest.get_mut("identity") {
        omit(identity, &["created_unix_seconds"]);
    }
    if let Some(source) = manifest.get_mut("source") {
        omit(source, &["target"]);
    }
    if let Some(results) = manifest.get_mut("results") {
        omit(results, &["wall_seconds", "ticks_per_second"]);
    }
    if let Some(records) = manifest.pointer_mut("/artifacts/0") {
        omit(records, &["sha256"]);
    }
    manifest
}

fn record_facts(mut record: Value) -> Value {
    match record["record"].as_str() {
        Some("start") => omit(&mut record, &["cpu_workers", "controllers", "memory"]),
        Some("progress") => omit(&mut record, &["wall_seconds"]),
        Some("metrics") => {
            omit(&mut record, &["sample_seconds"]);
            if let Some(window) = record.get_mut("window") {
                omit(window, &["record_seconds"]);
            }
        }
        Some("checkpoint") => omit(&mut record, &["paused_seconds"]),
        Some("end") => {
            omit(&mut record, &["controllers", "wall_seconds"]);
            if let Some(persisted) = record.get_mut("persisted") {
                omit(persisted, &["run_dir"]);
            }
        }
        _ => {}
    }
    record
}

// JSON values compare +0.0 and -0.0 equal. Signed zero is meaningful in
// controller, field and command payloads, so keep the IEEE representation.
fn same_facts(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(a), Value::Number(b)) if a.is_f64() && b.is_f64() => {
            a.as_f64().map(f64::to_bits) == b.as_f64().map(f64::to_bits)
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_facts(x, y))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, x)| b.get(key).is_some_and(|y| same_facts(x, y)))
        }
        _ => left == right,
    }
}

/// Verify each file against its own catalog and every scientific record
/// against its peer. Keep the original source, manifest and raw artifact together.
pub(super) fn verify(
    primary: &CatalogedRun,
    primary_file: &Path,
    incoming: &CatalogedRun,
    incoming_file: &Path,
    incoming_manifest: Value,
) -> Result<(), CoreError> {
    let ordinal = incoming.ordinal;
    if primary.condition != incoming.condition
        || primary.split != incoming.split
        || primary.seed != incoming.seed
        || primary.config_hash != incoming.config_hash
        || primary.status != incoming.status
        || primary.result != incoming.result
        || !matches!(incoming.status.as_str(), "reached" | "capacity-paused")
    {
        return Err(conflict(ordinal, "identity or scientific result differs"));
    }
    let original = serde_json::from_str(&primary.manifest)
        .map_err(|_| conflict(ordinal, "invalid original manifest"))?;
    if !same_facts(
        &manifest_facts(original),
        &manifest_facts(incoming_manifest),
    ) {
        return Err(conflict(ordinal, "scientific manifests differ"));
    }

    let mut a = Records::open(primary_file)?;
    let mut b = Records::open(incoming_file)?;
    let mut index = 0_u64;
    loop {
        match (a.next()?, b.next()?) {
            (None, None) => break,
            (Some(left), Some(right)) => {
                if !same_facts(&record_facts(left), &record_facts(right)) {
                    return Err(conflict(
                        ordinal,
                        &format!("scientific records differ at record {index}"),
                    ));
                }
            }
            _ => return Err(conflict(ordinal, "numbers of records differ")),
        }
        index += 1;
    }
    if a.digest() != primary.records_sha256 || b.digest() != incoming.records_sha256 {
        return Err(conflict(ordinal, "records SHA-256 mismatch"));
    }
    Ok(())
}
