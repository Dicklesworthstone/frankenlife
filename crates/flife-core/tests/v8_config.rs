//! `field-ecology-v8` configuration: the shipped preset validates, its rule
//! constants reach the canonical text, and out-of-range rules are refused.

use flife_core::model::{V8_GENOME_LENGTH, is_v8_model};
use flife_core::{CoreError, ModelDescriptor, ValidatedConfig};

const PRESET: &str = include_str!("../../../presets/foam-uniform-v8.toml");

fn swap(from: &str, to: &str) -> String {
    assert_eq!(PRESET.matches(from).count(), 1, "`{from}` must occur once");
    PRESET.replace(from, to)
}

#[expect(clippy::panic, reason = "test helper")]
fn issues(text: &str) -> Vec<String> {
    match ValidatedConfig::from_toml(text) {
        Err(CoreError::InvalidConfig(found)) => found.into_iter().map(|i| i.path).collect(),
        other => panic!("expected refused configuration, got {other:?}"),
    }
}

#[test]
fn the_preset_validates_as_a_pure_field_model() {
    let config = ValidatedConfig::from_toml(PRESET).expect("preset validates");
    assert!(is_v8_model(&config.config().model));
    assert!(config.inv08_pure_field());
    assert_eq!(V8_GENOME_LENGTH, 3192);
    assert_eq!(config.report().default_parameter_count, 3192);
}

#[test]
fn the_canonical_text_round_trips_every_v8_key() {
    let config = ValidatedConfig::from_toml(PRESET).expect("preset validates");
    let again = ValidatedConfig::from_toml(&config.canonical_toml()).expect("canonical parses");
    assert_eq!(config.config(), again.config());
    assert_eq!(config.config_hash(), again.config_hash());
}

#[test]
fn number_keys_are_unique_because_they_name_shader_constants() {
    let config = ValidatedConfig::from_toml(PRESET).expect("preset validates");
    let numbers = config.config().v8.as_ref().expect("[v8]").numbers();
    let mut keys: Vec<_> = numbers.iter().map(|n| n.key).collect();
    keys.sort_unstable();
    let total = keys.len();
    keys.dedup();
    assert_eq!(keys.len(), total);
}

#[test]
fn a_changed_constant_changes_the_run_and_a_control_changes_the_model() {
    let base = ValidatedConfig::from_toml(PRESET).expect("preset validates");
    let light = ValidatedConfig::from_toml(&swap(
        "amplitude = 0.0008290250601896186",
        "amplitude = 0.0007",
    ))
    .expect("dimmer light validates");
    assert_ne!(base.config_hash(), light.config_hash());
    let control = ValidatedConfig::from_toml(&swap(
        "model = \"field-ecology-v8\"",
        "model = \"field-ecology-v8-fresh-offspring\"",
    ))
    .expect("control validates");
    assert_ne!(
        ModelDescriptor::of(&base).canonical_text(),
        ModelDescriptor::of(&control).canonical_text()
    );
}

#[test]
fn pressure_belongs_to_its_own_model_and_reaches_the_canonical_text() {
    let table = "[v8.pressure]\nrest_density = 2.0\npressure_strength = 1.0\n\n[v8.life]";
    let model = "model = \"field-ecology-v8-pressure\"";
    let named = swap("model = \"field-ecology-v8\"", model);
    let config = ValidatedConfig::from_toml(&named.replace("[v8.life]", table)).expect("validates");
    assert!(config.inv08_pure_field());
    let canonical = config.canonical_toml();
    assert!(canonical.contains("[v8.pressure]"), "{canonical}");
    let again = ValidatedConfig::from_toml(&canonical).expect("canonical parses");
    assert_eq!(config.config_hash(), again.config_hash());

    let plain = ValidatedConfig::from_toml(PRESET).expect("preset validates");
    assert!(!plain.canonical_toml().contains("[v8.pressure]"));
    for text in [named, swap("[v8.life]", table)] {
        let found = issues(&text);
        assert!(found.iter().any(|p| p == "v8.pressure"), "{found:?}");
    }
}

#[test]
fn the_far_sense_belongs_to_its_own_model_and_fits_the_world() {
    let table = "[v8.range]\nmaximum_range = 24.0\nfar_strength = 0.5\n\
                 range_cost = 1e-6\n\n[v8.life]";
    let model = "model = \"field-ecology-v8-range\"";
    let named = swap("model = \"field-ecology-v8\"", model);
    let whole = named.replace("[v8.life]", table);
    let config = ValidatedConfig::from_toml(&whole).expect("validates");
    assert!(config.inv08_pure_field());
    let canonical = config.canonical_toml();
    assert!(canonical.contains("[v8.range]"), "{canonical}");
    let again = ValidatedConfig::from_toml(&canonical).expect("canonical parses");
    assert_eq!(config.config_hash(), again.config_hash());

    let plain = ValidatedConfig::from_toml(PRESET).expect("preset validates");
    assert!(!plain.canonical_toml().contains("[v8.range]"));
    for text in [named, swap("[v8.life]", table)] {
        let found = issues(&text);
        assert!(found.iter().any(|p| p == "v8.range"), "{found:?}");
    }
    for range in ["0.5", "100000.0"] {
        let found = issues(&whole.replace("range = 24.0", &format!("range = {range}")));
        assert!(
            found.iter().any(|p| p == "v8.range.maximum_range"),
            "{range}: {found:?}"
        );
    }
}

#[test]
fn rules_that_would_break_the_field_or_the_budget_are_refused() {
    for (from, to, path) in [
        (
            "diffusion_max = 0.22",
            "diffusion_max = 0.4",
            "v8.field.diffusion_max",
        ),
        (
            "decay_min = 0.00018377850891612192",
            "decay_min = 0.0",
            "v8.field.decay_max",
        ),
        (
            "absorb_fraction = 0.30269200405999097",
            "absorb_fraction = 1.5",
            "v8.uptake.absorb_fraction",
        ),
        (
            "maximum_speed = 0.8",
            "maximum_speed = 2.0",
            "v8.motion.maximum_speed",
        ),
        (
            "mode = \"uniform\"",
            "mode = \"spotlights\"",
            "v8.light.mode",
        ),
        (
            "lit_channels = 8",
            "lit_channels = 33",
            "v8.light.lit_channels",
        ),
        (
            "maximum_count = 1572864",
            "maximum_count = 2100000",
            "execution.maximum_allocated_genome_bytes",
        ),
        ("width = 512.0", "width = 256.0", "world.width"),
        (
            "hidden_widths = [16]",
            "hidden_widths = [8]",
            "controller.hidden_widths",
        ),
    ] {
        let text = if from == "width = 512.0" {
            PRESET.replacen(from, to, 1)
        } else {
            swap(from, to)
        };
        let found = issues(&text);
        assert!(
            found.iter().any(|p| p == path),
            "{path} missing from {found:?}"
        );
    }
}

#[test]
fn the_v8_table_belongs_only_to_v8_models() {
    let found = issues(&swap(
        "model = \"field-ecology-v8\"",
        "model = \"field-ecology-v7\"",
    ));
    assert!(found.iter().any(|p| p == "v8"), "{found:?}");
}
