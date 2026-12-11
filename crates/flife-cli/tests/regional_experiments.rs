//! Declared regional endpoints survive selection, catalog analysis and sharding.
//! The oracle reads a real world's raw population and six independently known
//! seam cells; it never calls the production regional measurement helper.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "small live experiments and independent endpoint assertions"
)]

use std::collections::BTreeSet;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use flife_cli::experiment::{DISCOVERY, HELD_OUT, RUNS_DIR};
use flife_cli::{
    ControllerChoice, Disk, EXPERIMENT_CATALOG_FILE, EnsembleOptions, EnsembleOutcome, Experiment,
    ExperimentOptions, MEASURES, REPORT_FILE, Report, RunResult, ShardSpec, Spec, Tracker, analyze,
    found, import_shards, run_ensemble,
};
use flife_core::ids::LineageId;
use flife_core::memory::bytes_for;
use flife_core::{CoreError, RunConfig, V2Config, validate};
use flife_engine::{Intervention, Stepped};
use flife_store::ExperimentCatalog;
use serde_json::{Value, json};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");
const REGION: Disk = Disk {
    center: [0.0, 0.5],
    radius: 1.25,
};
const NAMES: [&str; 8] = [
    "region_live",
    "region_lineages_alive",
    "region_cells",
    "region_organism_energy",
    "region_field_energy",
    "region_nutrient_energy",
    "region_trail_energy",
    "region_total_energy",
];
const EXTRAS: &str = r#"extra_measures = [
    "region_live", "region_lineages_alive", "region_cells",
    "region_organism_energy", "region_field_energy", "region_nutrient_energy",
    "region_trail_energy", "region_total_energy"
]"#;

fn directory(label: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "flife-regional-experiments-{label}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&path).expect("fixture directory");
    path
}

fn base(dual: bool) -> String {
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
    validate(config).expect("small live world").canonical_toml()
}

fn design(
    dual: bool,
    discovery: u64,
    held_out: &[u64],
    extras: &str,
    selection: Option<&str>,
    region: Option<Disk>,
) -> Result<Experiment, CoreError> {
    let region = region.map_or_else(String::new, |disk| {
        format!(
            "[measurement_region]\ncenter = {:?}\nradius = {:?}\n",
            disk.center, disk.radius
        )
    });
    let selection = selection.map_or_else(String::new, |measure| {
        format!("[select]\nmeasure = \"{measure}\"\nrule = \"max\"\n")
    });
    let mut conditions = String::new();
    for (name, amount) in [("control", 0), ("low", 2), ("high", 8)] {
        conditions.push_str(&format!(
            "\n[[conditions]]\nname = \"{name}\"\n\
             [[conditions.interventions]]\nkind = \"introduce-organisms\"\n\
             tick = 1\ncell = [15, 0]\ncount = 2\nenergy = 3.0\n"
        ));
        if dual && amount > 0 {
            conditions.push_str(&format!(
                "[[conditions.interventions]]\nkind = \"inject-trail-region\"\n\
                 tick = 0\ncenter = [0.0, 0.5]\nradius = 1.25\namount = {amount}.0\n\
                 direction = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n"
            ));
        }
    }
    let spec: Spec = toml::from_str(&format!(
        "schema = \"frankenlife.experiment.v1\"\nname = \"regional-endpoints\"\n\
         hypothesis = \"Declared disk endpoints survive the experiment pipeline\"\n\
         base = \"unused.toml\"\nticks = 2\nmetrics_every = 0\ncontrol = \"control\"\n\
         selection = \"Select on discovery endpoints; retain every outcome\"\n\
         {extras}\n{region}\n[seeds]\ndiscovery = [{discovery}]\nheld_out = {held_out:?}\n\
         {selection}\n{conditions}"
    ))
    .expect("specification");
    Experiment::new(spec, &base(dual))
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

fn options(parallel: usize) -> EnsembleOptions {
    EnsembleOptions {
        cpu_workers: Some(NonZeroUsize::MIN),
        controllers: ControllerChoice::Cpu,
        parallel: NonZeroUsize::new(parallel).expect("positive parallelism"),
        ..EnsembleOptions::default()
    }
}

fn empty_catalog(experiment: &Experiment, directory: &Path) {
    fs::create_dir_all(directory).expect("catalog directory");
    drop(
        ExperimentCatalog::open(
            &directory.join(EXPERIMENT_CATALOG_FILE),
            &experiment.identity().to_hex(),
            experiment.design(),
        )
        .expect("empty catalog"),
    );
}

fn check_endpoints(experiment: &Experiment, report: &Report) {
    assert_eq!(report.measurement_region, Some(REGION));
    for run in &report.runs {
        assert_eq!(run.result.status, "reached");
        let condition = experiment
            .conditions
            .iter()
            .position(|condition| condition.name == run.condition)
            .expect("declared condition");
        let config = experiment
            .configuration(condition, run.seed)
            .expect("configuration");
        let mut world = found(&config).expect("independent world");
        let amount = match run.condition.as_str() {
            "low" => 2.0,
            "high" => 8.0,
            _ => 0.0,
        };
        for tick in 0..2 {
            let commands = if tick == 1 {
                vec![Intervention::IntroduceOrganisms {
                    cell: [15, 0],
                    count: 2,
                    energy: 3.0,
                }]
            } else if amount > 0.0 {
                vec![Intervention::InjectTrailRegion {
                    center: [0.0, 0.5],
                    radius: 1.25,
                    amount,
                    direction: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                }]
            } else {
                Vec::new()
            };
            assert!(matches!(
                world.step_with(&commands).expect("independent tick"),
                Stepped::Published(_)
            ));
        }
        let measures = run.result.measures.expect("completed measures");
        assert!(measures.last.is_none(), "metrics are disabled");
        assert!(measures.field_carriers.is_none(), "no global carrier opt-in");
        let measured = measures.region.expect("declared regional endpoints");
        let mut organisms = 0_u64;
        let mut lineages = BTreeSet::new();
        let mut organism_energy = 0.0;
        for organism in world.population().iter() {
            let dx = organism.position[0].abs();
            let dy = (organism.position[1] - 0.5).abs();
            let dx = dx.min(16.0 - dx);
            let dy = dy.min(16.0 - dy);
            if dx * dx + dy * dy <= 1.25 * 1.25 {
                organisms += 1;
                lineages.insert(organism.lineage);
                organism_energy += organism.energy;
            }
        }
        assert!(
            organisms >= 2,
            "both final-boundary introductions are inside"
        );
        assert_eq!(measured.organisms, organisms);
        assert_eq!(
            measured.lineages,
            u64::try_from(lineages.len()).expect("count")
        );
        assert_eq!(measured.organism_energy.to_bits(), organism_energy.to_bits());

        // Cell centres are (x + 0.5, y + 0.5). This disk contains exactly
        // columns 0/15 in rows 0/1/15, including both periodic seams.
        let mut nutrient = 0.0;
        let mut trail = 0.0;
        let mut field = 0.0;
        let trail_plane = world.field().trail_energy().expect("enabled trail");
        for index in [0, 15, 16, 31, 240, 255] {
            let n = f64::from(world.field().energy()[index]);
            let t = f64::from(trail_plane[index]);
            nutrient += n;
            trail += t;
            field += n;
            field += t;
        }
        assert_eq!(measured.cells, 6);
        assert_eq!(measured.field_carriers.nutrient.to_bits(), nutrient.to_bits());
        assert_eq!(
            measured.field_carriers.trail.map(f64::to_bits),
            Some(trail.to_bits())
        );
        assert_eq!(measured.field_energy.to_bits(), field.to_bits());
        assert_eq!(
            measured.total_energy.to_bits(),
            (organism_energy + field).to_bits()
        );
        // Exercise every declared reader against the independently verified
        // holdings, so a miswired endpoint cannot hide behind valid payloads.
        let expected = [
            organisms as f64,
            lineages.len() as f64,
            6.0,
            organism_energy,
            field,
            nutrient,
            trail,
            organism_energy + field,
        ];
        for ((name, value), declared) in NAMES
            .iter()
            .zip(expected)
            .zip(&experiment.measures()[MEASURES.len()..])
        {
            assert_eq!(declared.name, *name);
            assert_eq!(
                (declared.read)(&measures).map(f64::to_bits),
                Some(value.to_bits())
            );
        }
        let digest = world.digest().to_hex();
        assert_eq!(run.result.digest.as_deref(), Some(digest.as_str()));
    }
}

#[test]
fn seam_endpoints_support_discovery_selection_and_pooled_held_out_effects_without_metrics() {
    let root = directory("selection");
    let a = design(
        true,
        11,
        &[21],
        EXTRAS,
        Some("region_trail_energy"),
        Some(REGION),
    )
    .expect("design A");
    let b = design(
        true,
        12,
        &[22],
        EXTRAS,
        Some("region_trail_energy"),
        Some(REGION),
    )
    .expect("design B");
    let left = root.join("left");
    let right = root.join("right");
    let reports = [run(&a, &left), run(&b, &right)];
    for (experiment, report) in [(&a, &reports[0]), (&b, &reports[1])] {
        check_endpoints(experiment, report);
        assert_eq!(report.selection.selected.as_deref(), Some("high"));
        assert_eq!(report.runs.len(), 5, "three discovery and two held-out runs");
        assert_eq!(
            report.measures[MEASURES.len()..]
                .iter()
                .map(|m| m.name)
                .collect::<Vec<_>>(),
            NAMES
        );
        for comparison in &report.comparisons {
            for name in NAMES {
                let effect = &comparison.effects[name];
                assert_eq!(effect.n, 1, "{name}");
                assert!(effect.undefined_seeds.is_empty(), "{name}");
            }
            let trail = &comparison.effects["region_trail_energy"];
            assert_eq!(trail.control_mean, 0.0);
            assert!(trail.mean_difference > 0.0);
            let cells = &comparison.effects["region_cells"];
            assert_eq!(cells.control_mean, 6.0);
            assert_eq!(cells.differences, [0.0]);
            if comparison.split == HELD_OUT {
                assert_eq!(comparison.condition, "high");
            }
        }
    }
    let pooled = analyze(&[left.as_path(), right.as_path()])
        .expect("pool declared regional endpoints");
    assert_eq!(pooled.measurement_region, Some(REGION));
    for comparison in &pooled.comparisons {
        for name in NAMES {
            let effect = &comparison.effects[name];
            assert_eq!(effect.n, 2, "{name}");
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
                        .effects[name]
                        .differences[0]
                })
                .collect();
            assert_eq!(effect.differences, independent, "{name}");
        }
        assert_eq!(
            comparison.effects["region_trail_energy"].p_two_sided,
            Some(0.5)
        );
    }
    let imported = root.join("imported");
    let summary = import_shards(&a, &imported, std::slice::from_ref(&left))
        .expect("import completed regional observations");
    assert_eq!(summary.imported, reports[0].runs.len());
    assert_eq!(run(&a, &imported), reports[0]);
}

#[test]
fn optional_regions_preserve_legacy_shapes_and_observe_without_changing_worlds() {
    let root = directory("legacy");
    let legacy = design(true, 31, &[], "", None, None).expect("legacy design");
    let explicit =
        design(true, 31, &[], "extra_measures = []", None, None).expect("explicit empty extras");
    assert_eq!(legacy.identity(), explicit.identity());
    assert_eq!(legacy.design(), explicit.design());
    let declaration: Value = serde_json::from_str(legacy.design()).expect("design JSON");
    assert!(declaration.get("measurement_region").is_none());
    let measured = design(true, 31, &[], EXTRAS, None, Some(REGION)).expect("regional design");
    assert_ne!(legacy.identity(), measured.identity());
    let old_directory = root.join("old");
    let old = run(&legacy, &old_directory);
    let new = run(&measured, &root.join("new"));
    assert!(
        serde_json::to_value(&old)
            .expect("report")
            .get("measurement_region")
            .is_none()
    );
    for (before, after) in old.runs.iter().zip(&new.runs) {
        assert_eq!(
            before.result.digest, after.result.digest,
            "measurement is state-neutral"
        );
        let encoded = serde_json::to_value(&before.result).expect("legacy result");
        assert!(encoded["measures"].get("region").is_none());
        let decoded: RunResult = serde_json::from_value(encoded).expect("legacy result shape");
        assert_eq!(decoded, before.result);
        assert_eq!(decoded.measures.expect("measures").region, None);
    }
    let other = design(true, 32, &[], "", None, None).expect("other legacy design");
    let other_directory = root.join("other");
    empty_catalog(&other, &other_directory);
    let pooled = analyze(&[old_directory.as_path(), other_directory.as_path()])
        .expect("legacy catalogs still analyze");
    assert!(
        serde_json::to_value(pooled)
            .expect("analysis")
            .get("measurement_region")
            .is_none()
    );
}

#[test]
fn regions_require_declared_endpoints_and_valid_geometry_in_every_resolved_condition() {
    for (extras, region, selection) in [
        (EXTRAS, None, None),
        ("", Some(REGION), None),
        ("extra_measures = [\"trail_energy\"]", Some(REGION), None),
        (
            "extra_measures = [\"region_cells\", \"region_cells\"]",
            Some(REGION),
            None,
        ),
        (
            "extra_measures = [\"region_cells\"]",
            Some(REGION),
            Some("region_trail_energy"),
        ),
    ] {
        assert!(design(false, 11, &[], extras, selection, region).is_err());
    }
    let valid = design(false, 11, &[], EXTRAS, None, Some(REGION)).expect("valid region");
    for disk in [
        Disk {
            radius: 0.0,
            ..REGION
        },
        Disk {
            radius: -1.0,
            ..REGION
        },
        Disk {
            radius: 8.01,
            ..REGION
        },
        Disk {
            radius: f64::NAN,
            ..REGION
        },
        Disk {
            center: [-0.1, 0.5],
            ..REGION
        },
        Disk {
            center: [16.0, 0.5],
            ..REGION
        },
        Disk {
            center: [0.0, f64::INFINITY],
            ..REGION
        },
    ] {
        let mut spec = valid.spec.clone();
        spec.measurement_region = Some(disk);
        assert!(Experiment::new(spec, &base(false)).is_err(), "{disk:?}");
    }
    let mut spec = valid.spec.clone();
    spec.measurement_region = Some(Disk {
        center: [15.75, 0.5],
        ..REGION
    });
    Experiment::new(spec.clone(), &base(false)).expect("disk fits the original dimensions");
    spec.conditions[1]
        .set
        .insert("world.width".into(), toml::Value::Float(15.0));
    let error = Experiment::new(spec, &base(false)).expect_err("region must fit each condition");
    assert!(error.to_string().contains("measurement"), "{error}");

    let root = directory("different-disks");
    let other = Disk {
        radius: 1.0,
        ..REGION
    };
    assert_ne!(
        valid.identity(),
        design(false, 11, &[], EXTRAS, None, Some(other))
            .expect("same seeds and a different disk")
            .identity()
    );
    for (name, disk, seed) in [("left", REGION, 11), ("right", other, 12)] {
        let experiment = design(false, seed, &[], EXTRAS, None, Some(disk)).expect("design");
        let path = root.join(name);
        empty_catalog(&experiment, &path);
    }
    let left = root.join("left");
    let right = root.join("right");
    let error = analyze(&[left.as_path(), right.as_path()])
        .expect_err("different measurement regions cannot pool");
    assert!(error.to_string().contains("region"), "{error}");
}

#[test]
fn absent_trails_are_undefined_while_present_zero_trails_are_measured() {
    let root = directory("availability");
    for dual in [false, true] {
        let experiment = design(dual, 41, &[], EXTRAS, None, Some(REGION)).expect("design");
        let report = run(&experiment, &root.join(if dual { "dual" } else { "single" }));
        let control = report
            .runs
            .iter()
            .find(|row| row.condition == "control")
            .expect("control");
        let region = control
            .result
            .measures
            .expect("measures")
            .region
            .expect("region");
        assert!(region.field_carriers.nutrient > 0.0);
        assert_eq!(region.field_carriers.trail, dual.then_some(0.0));
        let encoded = serde_json::to_value(region).expect("endpoint");
        assert_eq!(
            encoded["field_carriers"]["trail"],
            if dual { json!(0.0) } else { Value::Null }
        );
        for comparison in &report.comparisons {
            let trail = &comparison.effects["region_trail_energy"];
            assert_eq!(trail.n, usize::from(dual));
            if dual {
                assert!(trail.undefined_seeds.is_empty());
                assert!(trail.mean_difference > 0.0);
            } else {
                assert_eq!(trail.undefined_seeds, [41]);
                assert!(trail.differences.is_empty());
            }
            assert_eq!(comparison.effects["region_nutrient_energy"].n, 1);
        }
    }
    let single = root.join("single");
    let other = design(false, 42, &[], EXTRAS, None, Some(REGION)).expect("other single carrier");
    let other_directory = root.join("other-single");
    run(&other, &other_directory);
    let pooled = analyze(&[single.as_path(), other_directory.as_path()])
        .expect("explicitly absent trails are valid");
    assert!(pooled.comparisons.iter().all(|part| {
        part.split == DISCOVERY
            && part.effects["region_trail_energy"].n == 0
            && part.effects["region_trail_energy"].undefined_seeds == [41, 42]
            && part.effects["region_nutrient_energy"].n == 2
    }));
}

#[test]
fn incomplete_or_impossible_completed_regions_refuse_report_analysis_and_import() {
    let root = directory("corrupt");
    let experiment = design(
        false,
        51,
        &[],
        EXTRAS,
        Some("region_nutrient_energy"),
        Some(REGION),
    )
    .expect("design with discovery selection");
    let mut other = experiment.spec.clone();
    other.seeds.discovery = vec![52];
    let other = Experiment::new(other, &base(false)).expect("other compatible design");
    let other_directory = root.join("other");
    empty_catalog(&other, &other_directory);
    let source = root.join("source");
    run(&experiment, &source);
    let rows = ExperimentCatalog::read(&source.join(EXPERIMENT_CATALOG_FILE))
        .expect("source catalog")
        .runs()
        .expect("source rows");
    for label in [
        "missing-region",
        "missing-trail",
        "negative-energy",
        "impossible-organisms",
        "impossible-lineages",
        "impossible-cells",
        "empty-organisms",
        "empty-cells",
        "zero-lineages",
        "wrong-total",
    ] {
        let destination = root.join(label);
        fs::create_dir_all(destination.join(RUNS_DIR)).expect("catalog directory");
        let mut catalog = ExperimentCatalog::open(
            &destination.join(EXPERIMENT_CATALOG_FILE),
            &experiment.identity().to_hex(),
            experiment.design(),
        )
        .expect("copied catalog");
        for mut row in rows.clone() {
            let mut result: Value = serde_json::from_str(&row.result).expect("result");
            match label {
                "missing-region" => {
                    result["measures"]
                        .as_object_mut()
                        .expect("measures")
                        .remove("region");
                }
                "missing-trail" => {
                    result["measures"]["region"]["field_carriers"]
                        .as_object_mut()
                        .expect("carriers")
                        .remove("trail");
                }
                "negative-energy" => {
                    result["measures"]["region"]["organism_energy"] = json!(-1.0);
                }
                "impossible-organisms" => {
                    result["measures"]["region"]["organisms"] = json!(65);
                }
                "impossible-lineages" => {
                    result["measures"]["region"]["lineages"] = json!(65);
                }
                "impossible-cells" => result["measures"]["region"]["cells"] = json!(257),
                "empty-organisms" => {
                    assert!(
                        result["measures"]["region"]["organism_energy"]
                            .as_f64()
                            .expect("introduced organisms hold energy")
                            > 0.0
                    );
                    // Keep both energies and their coherent total intact;
                    // only the empty population contradicts those holdings.
                    result["measures"]["region"]["organisms"] = json!(0);
                    result["measures"]["region"]["lineages"] = json!(0);
                }
                "empty-cells" => {
                    assert!(
                        result["measures"]["region"]["field_energy"]
                            .as_f64()
                            .expect("selected cells hold energy")
                            > 0.0
                    );
                    result["measures"]["region"]["cells"] = json!(0);
                }
                "zero-lineages" => {
                    assert!(
                        result["measures"]["region"]["organisms"]
                            .as_u64()
                            .expect("introduced organisms are present")
                            > 0
                    );
                    result["measures"]["region"]["lineages"] = json!(0);
                }
                _ => result["measures"]["region"]["total_energy"] = json!(1.0),
            }
            row.result = serde_json::to_string(&result).expect("controlled malformed result");
            let mut manifest: Value = serde_json::from_str(&row.manifest).expect("manifest");
            manifest["results"]["result"] = result;
            row.manifest = serde_json::to_string(&manifest).expect("matching manifest");
            let records = format!("run-{:06}.ndjson", row.ordinal);
            fs::copy(
                source.join(RUNS_DIR).join(&records),
                destination.join(RUNS_DIR).join(records),
            )
            .expect("genuine records preserve their hashes");
            catalog.record(&row).expect("controlled catalog mutation");
        }
        drop(catalog);
        let expected = if label == "missing-trail" {
            "trail"
        } else {
            "region"
        };
        // Catalog-only analysis has no configuration body from which to
        // recover the grid size; report/import/selection do have that bound.
        if label != "impossible-cells" {
            let error = analyze(&[destination.as_path(), other_directory.as_path()])
                .expect_err("invalid regional evidence cannot become missing observations");
            assert!(error.to_string().contains(expected), "{label}: {error}");
        }
        for report_only in [false, true] {
            let error = run_ensemble(
                &experiment,
                &destination,
                &EnsembleOptions {
                    report_only,
                    ..options(1)
                },
                |_| {},
            )
            .expect_err("discovery selection and reporting reject invalid regional evidence");
            assert!(error.to_string().contains(expected), "{error}");
        }
        assert!(
            !destination.join(REPORT_FILE).exists(),
            "no report was published"
        );
        let imported = root.join(format!("{label}-import"));
        let error = import_shards(&experiment, &imported, std::slice::from_ref(&destination))
            .expect_err("invalid regions cannot be imported");
        assert!(error.to_string().contains(expected), "{error}");
        assert!(
            ExperimentCatalog::read(&imported.join(EXPERIMENT_CATALOG_FILE))
                .expect("destination catalog")
                .runs()
                .expect("destination rows")
                .is_empty()
        );
        assert_eq!(
            fs::read_dir(imported.join(RUNS_DIR))
                .expect("artifacts")
                .count(),
            0
        );
    }
}

#[test]
fn regional_reports_match_across_workers_and_independent_shards() {
    let root = directory("shards");
    let experiment = design(true, 61, &[], EXTRAS, None, Some(REGION)).expect("design");
    let serial = root.join("serial");
    run(&experiment, &serial);
    let expected = fs::read(serial.join(REPORT_FILE)).expect("serial report");
    let parallel = root.join("parallel");
    assert!(matches!(
        run_ensemble(&experiment, &parallel, &options(2), |_| {}).expect("parallel ensemble"),
        EnsembleOutcome::Complete(_)
    ));
    assert_eq!(
        fs::read(parallel.join(REPORT_FILE)).expect("parallel report"),
        expected
    );
    let mut shards = Vec::new();
    for index in 1..=2 {
        let directory = root.join(format!("shard-{index}"));
        assert!(matches!(
            run_ensemble(
                &experiment,
                &directory,
                &EnsembleOptions {
                    shard: Some(ShardSpec::from_one_based(index, 2).expect("shard")),
                    ..options(2)
                },
                |_| {},
            )
            .expect("shard run"),
            EnsembleOutcome::Partial { .. }
        ));
        shards.push(directory);
    }
    let assembled = root.join("assembled");
    assert!(matches!(
        run_ensemble(
            &experiment,
            &assembled,
            &EnsembleOptions {
                imports: shards,
                report_only: true,
                ..options(1)
            },
            |_| {},
        )
        .expect("catalog-only report"),
        EnsembleOutcome::Complete(_)
    ));
    assert_eq!(
        fs::read(assembled.join(REPORT_FILE)).expect("assembled report"),
        expected
    );
}

#[test]
fn regional_scratch_is_admitted_without_metrics_and_added_to_the_tracker_bound() {
    let root = directory("memory");
    let template = design(false, 71, &[], EXTRAS, None, Some(REGION)).expect("design");
    let scratch = bytes_for::<LineageId>(64);
    for metrics_every in [0, 1] {
        let mut spec = template.spec.clone();
        spec.metrics_every = metrics_every;
        let experiment = Experiment::new(spec, &base(false)).expect("measurement cadence");
        let world = found(&experiment.configuration(0, 71).expect("configuration"))
            .expect("independent world");
        let tracker = if metrics_every == 0 {
            0
        } else {
            Tracker::bound_bytes(&world, 2)
        };
        let plain = flife_cli::memory::admit(&world, ControllerChoice::Cpu, None, tracker)
            .expect("plain run admission");
        let directory = root.join(format!("metrics-{metrics_every}"));
        let report = run(&experiment, &directory);
        assert!(report.runs.iter().all(|row| row.result.status == "reached"));
        let records = fs::read_to_string(directory.join(RUNS_DIR).join("run-000001.ndjson"))
            .expect("run records");
        let start = records
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).expect("record"))
            .find(|record| record["record"] == "start")
            .expect("start record");
        assert_eq!(start["memory"]["render"], json!(tracker + scratch));
        assert_eq!(start["memory"]["peak_bytes"], json!(plain.peak_bytes + scratch));

        if metrics_every == 0 {
            // This budget fits the identical world without the regional
            // observer, but is one byte short with its bounded lineage list.
            let mut tight = RunConfig::from_toml(&base(false)).expect("base configuration");
            tight.execution.maximum_total_bytes = plain.peak_bytes + scratch - 1;
            let tight = validate(tight).expect("valid tight budget").canonical_toml();
            let observed = Experiment::new(experiment.spec.clone(), &tight).expect("tight design");
            let refused = root.join("refused");
            for row in run(&observed, &refused).runs {
                assert_eq!(row.result.status, "error");
                assert!(row.result.detail.expect("admission error").contains("peak memory"));
                let records = fs::read_to_string(
                    refused.join(RUNS_DIR).join(format!("run-{:06}.ndjson", row.ordinal)),
                )
                .expect("refused run records");
                assert!(records.lines().all(|line| {
                    serde_json::from_str::<Value>(line).expect("record")["record"] != "start"
                }));
            }
            let mut unobserved = experiment.spec.clone();
            unobserved.extra_measures.clear();
            unobserved.measurement_region = None;
            let unobserved = Experiment::new(unobserved, &tight).expect("same world budget");
            assert!(run(&unobserved, &root.join("fits-without-region"))
                .runs
                .iter()
                .all(|row| row.result.status == "reached"));
        }
    }
}
