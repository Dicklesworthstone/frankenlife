//! Complete carrier endpoints remain available without metric recordings,
//! including discovery selection and catalog-only pooled analysis.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "small real experiments and independent raw-plane assertions"
)]

use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use flife_cli::experiment::{DISCOVERY, HELD_OUT, RUNS_DIR};
use flife_cli::{
    ControllerChoice, EXPERIMENT_CATALOG_FILE, Experiment, ExperimentOptions, MEASURES, Report,
    RunResult, Spec, analyze, found, import_shards,
};
use flife_core::{CoreError, RunConfig, V2Config, validate};
use flife_engine::{Intervention, Stepped};
use flife_store::ExperimentCatalog;
use serde_json::{Value, json};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");
const CARRIERS: &str = "extra_measures = [\"nutrient_energy\", \"trail_energy\"]";

fn directory(label: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "flife-carrier-experiments-{label}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&path).expect("fixture directory");
    path
}

fn design(
    dual: bool,
    discovery: u64,
    held_out: &[u64],
    extras: &str,
    selection: Option<&str>,
) -> Result<Experiment, CoreError> {
    let mut config = RunConfig::from_toml(PRESET).expect("preset");
    config.world.width = 16.0;
    config.world.height = 16.0;
    config.world.grid_width = 16;
    config.world.grid_height = 16;
    config.population.initial_count = 8;
    config.population.maximum_count = 64;
    config.population.initial_energy = 10.0;
    config.sources.count = 0;
    config.sources.sigma_world_units = 1.5;
    config.field_initialization.energy_per_cell = 8.0;
    config.reproduction.maximum_attempt_rate_per_second = 0.0;
    config.emission.maximum_fractional_rate_per_second = 0.0;
    config.execution.cpu_workers = 1;
    config.execution.command_durability = "volatile-in-memory".into();
    if dual {
        config.model = "field-ecology-v2".into();
        config.v2 = Some(V2Config {
            profile: "minimal".into(),
            enabled_features: vec!["dual-carrier-trails".into()],
            ..Default::default()
        });
    }
    let base = validate(config).expect("small live world").canonical_toml();
    let selection = selection.map_or_else(String::new, |measure| {
        format!("[select]\nmeasure = \"{measure}\"\nrule = \"max\"\n")
    });
    let mut conditions = "[[conditions]]\nname = \"control\"\n".to_owned();
    for (name, amount) in [("low", 2), ("high", 8)] {
        conditions.push_str(&format!("\n[[conditions]]\nname = \"{name}\"\n"));
        if dual {
            conditions.push_str(&format!(
                "[[conditions.interventions]]\nkind = \"inject-trail-region\"\n\
                 tick = 0\ncenter = [0.5, 0.5]\nradius = 1.0\namount = {amount}.0\n\
                 direction = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n"
            ));
        }
    }
    let spec: Spec = toml::from_str(&format!(
        "schema = \"frankenlife.experiment.v1\"\nname = \"carrier-endpoints\"\n\
         hypothesis = \"Complete carrier holdings survive reporting and selection\"\n\
         base = \"unused.toml\"\nticks = 2\nmetrics_every = 0\ncontrol = \"control\"\n\
         selection = \"Use declared discovery endpoints only; retain all outcomes\"\n\
         {extras}\n[seeds]\ndiscovery = [{discovery}]\nheld_out = {held_out:?}\n\
         {selection}\n{conditions}"
    ))
    .expect("specification");
    Experiment::new(spec, &base)
}

fn run(experiment: &Experiment, out: &Path) -> Report {
    flife_cli::experiment(
        experiment,
        out,
        ExperimentOptions {
            cpu_workers: Some(NonZeroUsize::MIN),
            controllers: ControllerChoice::Cpu,
        },
        |_| {},
    )
    .expect("real experiment")
}

/// A direct engine run supplies the independent plane sums and digest;
/// it does not use experiment result production or the carrier helper.
fn check_endpoints(experiment: &Experiment, report: &Report) {
    for run in &report.runs {
        assert_eq!(run.result.status, "reached");
        let index = experiment
            .conditions
            .iter()
            .position(|condition| condition.name == run.condition)
            .expect("declared condition");
        let config = experiment
            .configuration(index, run.seed)
            .expect("configuration");
        let mut world = found(&config).expect("independent world");
        while world.tick().get() < 2 {
            let amount = match run.condition.as_str() {
                "low" => 2.0,
                "high" => 8.0,
                _ => 0.0,
            };
            let injection = [Intervention::InjectTrailRegion {
                center: [0.5, 0.5],
                radius: 1.0,
                amount,
                direction: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }];
            let commands = if world.tick().get() == 0 && amount > 0.0 {
                injection.as_slice()
            } else {
                &[]
            };
            assert!(matches!(
                world.step_with(commands).expect("independent tick"),
                Stepped::Published(_)
            ));
        }
        let measures = run.result.measures.expect("completed measures");
        assert!(measures.last.is_none(), "metrics are disabled");
        let carriers = measures
            .field_carriers
            .expect("declared complete endpoints");
        let nutrient: f64 = world.field().energy().iter().map(|&v| f64::from(v)).sum();
        let trail: f64 = world
            .field()
            .trail_energy()
            .expect("enabled trail")
            .iter()
            .map(|&v| f64::from(v))
            .sum();
        assert_eq!(carriers.nutrient.to_bits(), nutrient.to_bits());
        assert_eq!(carriers.trail.map(f64::to_bits), Some(trail.to_bits()));
        let digest = world.digest().to_hex();
        assert_eq!(run.result.digest.as_deref(), Some(digest.as_str()));
    }
}

#[test]
fn carrier_endpoints_support_discovery_selection_and_pooled_effects_without_metrics() {
    let root = directory("selection");
    let a = design(true, 11, &[21], CARRIERS, Some("trail_energy")).expect("design A");
    let b = design(true, 12, &[22], CARRIERS, Some("trail_energy")).expect("design B");
    let left = root.join("left");
    let right = root.join("right");
    let reports = [run(&a, &left), run(&b, &right)];
    for (experiment, report) in [(&a, &reports[0]), (&b, &reports[1])] {
        check_endpoints(experiment, report);
        assert_eq!(report.selection.selected.as_deref(), Some("high"));
        assert_eq!(report.runs.len(), 5, "three discovery and two held-out runs");
        assert_eq!(report.measures.len(), MEASURES.len() + 2);
        assert_eq!(report.measures[MEASURES.len()].name, "nutrient_energy");
        assert_eq!(report.measures[MEASURES.len() + 1].name, "trail_energy");
        for comparison in &report.comparisons {
            let effect = &comparison.effects["trail_energy"];
            assert_eq!(effect.n, 1);
            assert!(effect.undefined_seeds.is_empty());
            assert_eq!(effect.control_mean, 0.0);
            assert!(effect.mean_difference > 0.0);
            if comparison.split == HELD_OUT {
                assert_eq!(comparison.condition, "high");
            }
        }
    }
    let pooled = analyze(&[&left, &right]).expect("pool declared endpoints");
    assert_eq!(pooled.measures.len(), MEASURES.len() + 2);
    for comparison in &pooled.comparisons {
        let effect = &comparison.effects["trail_energy"];
        assert_eq!(effect.n, 2);
        assert!(effect.undefined_seeds.is_empty());
        let independent: Vec<_> = reports
            .iter()
            .map(|report| {
                report
                    .comparisons
                    .iter()
                    .find(|part| {
                        part.condition == comparison.condition && part.split == comparison.split
                    })
                    .expect("reported part")
                    .effects["trail_energy"]
                    .differences[0]
            })
            .collect();
        assert_eq!(effect.differences, independent);
        assert_eq!(effect.p_two_sided, Some(0.5));
    }
    let imported = root.join("imported");
    let summary = import_shards(&a, &imported, std::slice::from_ref(&left))
        .expect("import complete declared endpoints");
    assert_eq!(summary.imported, reports[0].runs.len());
    assert_eq!(
        serde_json::to_value(run(&a, &imported)).expect("imported report"),
        serde_json::to_value(&reports[0]).expect("original report")
    );
}

#[test]
fn carrier_opt_in_preserves_legacy_designs_results_and_pooled_analysis() {
    let root = directory("legacy");
    let a = design(false, 11, &[], "", None).expect("default design");
    let explicit = design(false, 11, &[], "extra_measures = []", None).expect("empty extras");
    assert_eq!(a.identity(), explicit.identity());
    assert_eq!(a.design(), explicit.design());
    assert_eq!(MEASURES.len(), 33, "the default declaration remains unchanged");
    let declaration: Value = serde_json::from_str(a.design()).expect("design JSON");
    assert_eq!(
        declaration["measures"],
        json!(MEASURES.iter().map(|measure| measure.name).collect::<Vec<_>>())
    );
    assert!(declaration.get("extra_measures").is_none());
    for extra in [
        "extra_measures = [\"unknown\"]",
        "extra_measures = [\"trail_energy\", \"trail_energy\"]",
        "extra_measures = [\"final_live\"]",
    ] {
        assert!(design(false, 11, &[], extra, None).is_err(), "{extra}");
    }
    assert!(design(false, 11, &[], "", Some("trail_energy")).is_err());
    let opted = design(false, 11, &[], CARRIERS, None).expect("opted-in design");
    assert_ne!(a.identity(), opted.identity());

    let b = design(false, 12, &[], "", None).expect("other default design");
    let left = root.join("left");
    let right = root.join("right");
    for report in [run(&a, &left), run(&b, &right)] {
        assert_eq!(report.measures.len(), MEASURES.len());
        for row in report.runs {
            assert_eq!(row.result.status, "reached");
            let encoded = serde_json::to_value(&row.result).expect("catalog result");
            assert!(encoded["measures"].get("field_carriers").is_none());
            let decoded: RunResult = serde_json::from_value(encoded).expect("legacy result shape");
            assert_eq!(decoded, row.result);
            assert_eq!(decoded.measures.expect("measures").field_carriers, None);
        }
    }
    let pooled = analyze(&[&left, &right]).expect("legacy catalogs still pool");
    assert_eq!(pooled.measures.len(), MEASURES.len());
    assert!(pooled.comparisons.iter().all(|comparison| {
        !comparison.effects.contains_key("trail_energy")
            && !comparison.effects.contains_key("nutrient_energy")
    }));
    let extra_catalog = root.join("other-declaration");
    fs::create_dir_all(&extra_catalog).expect("catalog directory");
    drop(
        ExperimentCatalog::open(
            &extra_catalog.join(EXPERIMENT_CATALOG_FILE),
            &opted.identity().to_hex(),
            opted.design(),
        )
        .expect("catalog with additional declarations"),
    );
    let mismatch = analyze(&[&left, &extra_catalog]).expect_err("different declarations refuse");
    assert!(mismatch.to_string().contains("other measures"));
}

#[test]
fn carrier_catalogs_distinguish_unavailable_trails_from_unrecorded_endpoints() {
    let root = directory("availability");
    let a = design(false, 31, &[], CARRIERS, None).expect("single-carrier design A");
    let b = design(false, 32, &[], CARRIERS, None).expect("single-carrier design B");
    let left = root.join("left");
    let right = root.join("right");
    for report in [run(&a, &left), run(&b, &right)] {
        for row in report.runs {
            let carriers = row
                .result
                .measures
                .expect("measures")
                .field_carriers
                .expect("recorded");
            assert!(carriers.nutrient > 0.0);
            assert_eq!(carriers.trail, None);
        }
    }
    let pooled = analyze(&[&left, &right]).expect("explicit absence is valid evidence");
    for comparison in &pooled.comparisons {
        assert_eq!(comparison.split, DISCOVERY);
        let trail = &comparison.effects["trail_energy"];
        assert_eq!(trail.n, 0);
        assert_eq!(trail.undefined_seeds, [31, 32]);
        assert!(trail.differences.is_empty());
        assert_eq!(comparison.effects["nutrient_energy"].n, 2);
    }
    let rows = ExperimentCatalog::read(&left.join(EXPERIMENT_CATALOG_FILE))
        .expect("source catalog")
        .runs()
        .expect("recorded runs");
    for label in ["missing-payload", "missing-trail", "negative-nutrient"] {
        let destination = root.join(label);
        fs::create_dir_all(destination.join(RUNS_DIR)).expect("malformed catalog directory");
        let mut catalog = ExperimentCatalog::open(
            &destination.join(EXPERIMENT_CATALOG_FILE),
            &a.identity().to_hex(),
            a.design(),
        )
        .expect("copied catalog");
        for mut row in rows.clone() {
            let mut result: Value = serde_json::from_str(&row.result).expect("result");
            match label {
                "missing-payload" => {
                    result["measures"]
                        .as_object_mut()
                        .expect("measures")
                        .remove("field_carriers");
                }
                "missing-trail" => {
                    result["measures"]["field_carriers"]
                        .as_object_mut()
                        .expect("carriers")
                        .remove("trail");
                }
                _ => result["measures"]["field_carriers"]["nutrient"] = json!(-1.0),
            }
            row.result = serde_json::to_string(&result).expect("malformed result");
            let mut manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
            manifest["result"] = result;
            row.manifest = serde_json::to_string(&manifest).expect("matching malformed result");
            let records = format!("run-{:06}.ndjson", row.ordinal);
            fs::copy(
                left.join(RUNS_DIR).join(&records),
                destination.join(RUNS_DIR).join(records),
            )
            .expect("copy genuine records with unchanged hashes");
            catalog.record(&row).expect("controlled catalog mutation");
        }
        drop(catalog);
        assert!(
            analyze(&[&destination, &right]).is_err(),
            "{label} must not become absence"
        );
        let imported = root.join(format!("{label}-import"));
        let error = import_shards(&a, &imported, std::slice::from_ref(&destination))
            .expect_err("incomplete declared observations must not be imported");
        let expected = if label == "missing-trail" {
            "trail"
        } else {
            "field_carriers"
        };
        assert!(
            error.to_string().contains(expected),
            "reject the incomplete endpoint, not an unrelated artifact error: {error}"
        );
        assert!(
            ExperimentCatalog::read(&imported.join(EXPERIMENT_CATALOG_FILE))
                .expect("destination catalog")
                .runs()
                .expect("destination rows")
                .is_empty(),
            "failed validation publishes no rows"
        );
        assert_eq!(
            fs::read_dir(imported.join(RUNS_DIR)).expect("artifacts").count(),
            0
        );
    }
}
