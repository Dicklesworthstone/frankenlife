//! Verify independently executed copies of a job against the evidence that will be kept.

use std::path::Path;

use flife_core::CoreError;
use flife_store::CatalogedRun;
use serde_json::Value;

use super::RunResult;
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

fn founding_facts(founding: &mut Value) {
    omit(founding, &["memory"]);
    if let Some(package) = founding.get_mut("package") {
        omit(package, &["dir"]);
        if let Some(source) = package.get_mut("source") {
            omit(source, &["run_dir"]);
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
    if let Some(founding) = manifest
        .get_mut("provenance")
        .and_then(|provenance| provenance.get_mut("founding_transplant"))
    {
        founding_facts(founding);
    }
    if let Some(artifacts) = manifest.get_mut("artifacts").and_then(Value::as_array_mut) {
        if let Some(records) = artifacts.first_mut() {
            omit(records, &["sha256"]);
        }
        // A worker may have interrupted a previous attempt at this ordinal.
        // Each path is validated locally. The pinned checkpoint, hashes and
        // tick must still agree, including every unknown artifact field.
        for artifact in artifacts.iter_mut().skip(1) {
            if artifact["kind"].as_str() == Some("world") {
                omit(artifact, &["path"]);
            }
        }
    }
    manifest
}

fn record_facts(mut record: Value) -> Value {
    match record["record"].as_str() {
        Some("start") => {
            omit(&mut record, &["cpu_workers", "controllers", "memory"]);
            if let Some(founding) = record.get_mut("transplant") {
                founding_facts(founding);
            }
        }
        Some("progress") => omit(&mut record, &["wall_seconds"]),
        Some("metrics") => {
            omit(&mut record, &["sample_seconds"]);
            if let Some(window) = record.get_mut("window") {
                omit(window, &["record_seconds"]);
            }
        }
        Some("checkpoint") => omit(&mut record, &["paused_seconds", "chunks", "retained_peak"]),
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

/// The observed founding record is the source for an imported run's
/// transplant.json. Bind it to the hashed native records before reusing it.
pub(super) fn check_founding_record(
    path: &Path,
    row: &CatalogedRun,
    manifest: &Value,
) -> Result<(), CoreError> {
    let Some(founding) = manifest["provenance"].get("founding_transplant") else {
        return Ok(());
    };
    let mut records = Records::open(path)?;
    let opening = records
        .next()?
        .ok_or_else(|| conflict(row.ordinal, "missing founding start record"))?;
    if opening["record"].as_str() != Some("start")
        || opening["schema"].as_str() != Some(crate::RUN_SCHEMA)
        || opening["seed"].as_u64() != Some(row.seed)
        || opening["config_hash"].as_str() != Some(row.config_hash.as_str())
        || opening["founders"] != manifest["provenance"]["founders"]
        || !same_facts(&opening["transplant"], founding)
    {
        return Err(conflict(
            row.ordinal,
            "founding start record disagrees with the transplant manifest",
        ));
    }
    Ok(())
}

/// The row and its peer must describe one complete execution of this job.
fn check_boundary(
    record: &Value,
    first: bool,
    row: &CatalogedRun,
    result: &RunResult,
) -> Result<bool, CoreError> {
    let ordinal = row.ordinal;
    let kind = record["record"]
        .as_str()
        .ok_or_else(|| conflict(ordinal, "record has no kind"))?;
    if record["schema"].as_str() != Some(crate::RUN_SCHEMA) {
        return Err(conflict(ordinal, "unexpected record schema"));
    }
    if first {
        if kind != "start"
            || record["seed"].as_u64() != Some(row.seed)
            || record["config_hash"].as_str() != Some(row.config_hash.as_str())
        {
            return Err(conflict(ordinal, "start record disagrees with the catalog"));
        }
    } else if kind == "start" {
        return Err(conflict(ordinal, "duplicate start record"));
    } else if kind == "end"
        && (record["tick"].as_u64() != Some(result.tick)
            || result.digest.is_none()
            || record["digest"].as_str() != result.digest.as_deref()
            || record["stop"]["end"].as_str() != Some(result.status.as_str()))
    {
        return Err(conflict(ordinal, "end record disagrees with the catalog"));
    }
    Ok(kind == "end")
}

/// Verify each file against its own catalog and every scientific record
/// against its peer. Keep the original source, manifest and raw artifact together.
pub(super) fn verify(
    primary: &CatalogedRun,
    primary_file: &Path,
    incoming: &CatalogedRun,
    incoming_file: &Path,
    incoming_manifest: Value,
    result: &RunResult,
) -> Result<(), CoreError> {
    let ordinal = incoming.ordinal;
    if primary.condition != incoming.condition
        || primary.split != incoming.split
        || primary.seed != incoming.seed
        || primary.config_hash != incoming.config_hash
        || primary.status != incoming.status
        || primary.result != incoming.result
        || !matches!(
            incoming.status.as_str(),
            "reached" | "capacity-paused" | "failed"
        )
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
    let mut ended = false;
    loop {
        match (a.next()?, b.next()?) {
            (None, None) if ended => break,
            (None, None) => return Err(conflict(ordinal, "missing start or end record")),
            (Some(left), Some(right)) => {
                if ended {
                    return Err(conflict(ordinal, "records follow the cataloged ending"));
                }
                ended = check_boundary(&left, index == 0, primary, result)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independently_retried_world_paths_keep_the_exact_checkpoint_identity() {
        let first = serde_json::json!({
            "source":{"revision":"rev", "target":"x86_64"},
            "artifacts":[{"path":"records","sha256":"aaa"},
                {"kind":"world","path":"runs/world-000001-000001","checkpoint":1,
                 "tick":42,"checkpoint_sha256":"bbb","world_digest":"ccc"}]
        });
        let mut retry = first.clone();
        retry["source"]["target"] = Value::from("aarch64");
        retry["artifacts"][0]["sha256"] = Value::from("ddd");
        retry["artifacts"][1]["path"] = Value::from("runs/world-000001-000002");
        let facts = manifest_facts(first);
        assert!(same_facts(&facts, &manifest_facts(retry.clone())));
        retry["artifacts"][1]["checkpoint_sha256"] = Value::from("different");
        assert!(!same_facts(&facts, &manifest_facts(retry)));
    }
}
