//! The model descriptor (plan §18.3 `ModelDescriptor`, B.1).
//!
//! The descriptor identifies the scientific model a run uses: its schema,
//! the type and unit of every model and numerics parameter, the named
//! component chosen for each algorithm role, and the numerical profile. It
//! excludes parameter values (the configuration hash covers those), run
//! identity, execution resources and presentation. Two runs that differ
//! only in, say, `world.diffusion` or `presentation.width` share a model
//! descriptor and differ in configuration hash. Registry status, contract
//! references and owners are not part of the identity, so implementing a
//! component never changes the model.

use std::fmt::Write as _;

use crate::canonical::Sha256Digest;
use crate::config::CONFIG_SCHEMA;
use crate::model::{
    is_v2_model, is_v3_model, is_v4_model, is_v5_model, is_v6_model, is_v7_model, is_v8_model,
};
use crate::registry::{self, AlgorithmEntry};
use crate::schema::{self, Kind, Scope, Value};
use crate::validate::ValidatedConfig;

/// The descriptor format version.
pub const DESCRIPTOR_SCHEMA: &str = "frankenlife.model-descriptor.v1";

/// A model descriptor in canonical text form, with its digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescriptor {
    canonical: String,
    digest: Sha256Digest,
    components: Vec<(String, &'static AlgorithmEntry)>,
}

impl ModelDescriptor {
    /// Describe a validated configuration's model.
    #[must_use]
    pub fn of(config: &ValidatedConfig) -> Self {
        let mut canonical = String::with_capacity(8 * 1024);
        let mut components = Vec::new();
        let v2_model = is_v2_model(&config.config().model);
        let v3_model = is_v3_model(&config.config().model);
        let v4_model = is_v4_model(&config.config().model);
        let v5_model = is_v5_model(&config.config().model);
        let v6_model = is_v6_model(&config.config().model);
        let v7_model = is_v7_model(&config.config().model);
        let v8_model = is_v8_model(&config.config().model);
        let _ = writeln!(canonical, "{DESCRIPTOR_SCHEMA}");
        let _ = writeln!(canonical, "model\t{}", config.config().model);
        let _ = writeln!(canonical, "config-schema\t{CONFIG_SCHEMA}");
        for field in schema::fields(config.config()) {
            if !matches!(field.scope, Scope::Model | Scope::Numerics) {
                continue;
            }
            let path = field.path();
            let mut component = |name: &str, role| {
                let _ = writeln!(canonical, "component\t{path}\t{name}");
                if let Ok(entry) = registry::lookup(role, name) {
                    components.push((path.clone(), entry));
                }
            };
            match (field.kind, field.value) {
                (Kind::Name(role), Value::Str(name)) if path != "model" => component(name, role),
                (Kind::NameList(role), Value::StrList(names)) => {
                    for name in names {
                        component(name, role);
                    }
                }
                (Kind::Float(unit, _), _) => {
                    let _ = writeln!(canonical, "parameter\t{path}\tfloat\t{unit}");
                }
                (Kind::Int(unit, _), _) => {
                    let _ = writeln!(canonical, "parameter\t{path}\tinteger\t{unit}");
                }
                (Kind::IntList(unit), _) => {
                    let _ = writeln!(canonical, "parameter\t{path}\tinteger-list\t{unit}");
                }
                (Kind::Bool, Value::Bool(value)) => {
                    if v2_model || v3_model || v4_model || v5_model || v6_model || v7_model {
                        let _ = writeln!(canonical, "parameter\t{path}\tbool\t{value}");
                    } else {
                        let _ = writeln!(canonical, "parameter\t{path}\tbool\tswitch");
                    }
                }
                (Kind::Text, Value::Str(text))
                    if v2_model && path.starts_with("v2.") && path != "v2.profile" =>
                {
                    let _ = writeln!(canonical, "v2_mode\t{path}\t{text}");
                }
                (Kind::Text, Value::Str(text)) if v3_model && path.starts_with("v3.") => {
                    let _ = writeln!(canonical, "v3_mode\t{path}\t{text}");
                }
                (Kind::Text, Value::Str(text)) if v4_model && path.starts_with("v4.") => {
                    let _ = writeln!(canonical, "v4_mode\t{path}\t{text}");
                }
                (Kind::Text, Value::Str(text)) if v5_model && path.starts_with("v5.") => {
                    let _ = writeln!(canonical, "v5_mode\t{path}\t{text}");
                }
                (Kind::Text, Value::Str(text)) if v6_model && path.starts_with("v6.") => {
                    let _ = writeln!(canonical, "v6_mode\t{path}\t{text}");
                }
                (Kind::Text, Value::Str(text)) if v7_model && path.starts_with("v7.") => {
                    let _ = writeln!(canonical, "v7_mode\t{path}\t{text}");
                }
                (Kind::Text, Value::Str(text)) if v8_model && path.starts_with("v8.") => {
                    let _ = writeln!(canonical, "v8_mode\t{path}\t{text}");
                }
                _ => {}
            }
        }
        if v2_model {
            if let Some(v2) = config.config().v2.as_ref() {
                for slug in v2.enabled_scientific_slugs_sorted() {
                    let _ = writeln!(canonical, "v2_feature\t{slug}");
                }
            }
            let _ = writeln!(
                canonical,
                "v2_inv08_pure_field\t{}",
                config.inv08_pure_field()
            );
            let _ = writeln!(canonical, "v2_abi\t{}", config.v2_abi().descriptor_tag());
        }
        if v3_model && let Some(v3) = config.config().v3.as_ref() {
            for slug in v3.enabled_scientific_slugs_sorted() {
                let _ = writeln!(canonical, "v3_feature\t{slug}");
            }
            let _ = writeln!(canonical, "v3_inv08_pure_field\ttrue");
            let _ = writeln!(canonical, "v3_abi\t{}", v3.abi().descriptor_tag());
        }
        if v4_model && let Some(v4) = config.config().v4.as_ref() {
            for slug in v4.enabled_scientific_slugs_sorted() {
                let _ = writeln!(canonical, "v4_feature\t{slug}");
            }
            let _ = writeln!(
                canonical,
                "v4_inv08_pure_field\t{}",
                v4.inv08_pure_field()
            );
            let _ = writeln!(canonical, "v4_abi\t{}", v4.abi().descriptor_tag());
        }
        if v5_model && let Some(v5) = config.config().v5.as_ref() {
            for slug in v5.enabled_scientific_slugs_sorted() {
                let _ = writeln!(canonical, "v5_feature\t{slug}");
            }
            let _ = writeln!(
                canonical,
                "v5_inv08_pure_field\t{}",
                v5.inv08_pure_field()
            );
            let _ = writeln!(canonical, "v5_abi\t{}", v5.abi().descriptor_tag());
        }
        if v6_model && let Some(v6) = config.config().v6.as_ref() {
            for slug in v6.enabled_scientific_slugs_sorted() {
                let _ = writeln!(canonical, "v6_feature\t{slug}");
            }
            let _ = writeln!(
                canonical,
                "v6_inv08_pure_field\t{}",
                v6.inv08_pure_field()
            );
            let _ = writeln!(canonical, "v6_abi\t{}", v6.abi().descriptor_tag());
        }
        if v7_model && let Some(v7) = config.config().v7.as_ref() {
            for slug in v7.enabled_scientific_slugs_sorted() {
                let _ = writeln!(canonical, "v7_feature\t{slug}");
            }
            let _ = writeln!(
                canonical,
                "v7_inv08_pure_field\t{}",
                v7.inv08_pure_field()
            );
            let _ = writeln!(canonical, "v7_abi\t{}", v7.abi().descriptor_tag());
        }
        if v8_model {
            let _ = writeln!(canonical, "v8_inv08_pure_field\ttrue");
            let _ = writeln!(canonical, "v8_abi\t{}", crate::v8::V8Config::abi_tag());
        }
        let digest = Sha256Digest::of(canonical.as_bytes());
        Self {
            canonical,
            digest,
            components,
        }
    }

    /// The canonical text (tab-separated lines).
    #[must_use]
    pub fn canonical_text(&self) -> &str {
        &self.canonical
    }

    /// SHA-256 of the canonical text: the model identity.
    #[must_use]
    pub const fn digest(&self) -> Sha256Digest {
        self.digest
    }

    /// Each model component with its registry entry, in schema order.
    #[must_use]
    pub fn components(&self) -> &[(String, &'static AlgorithmEntry)] {
        &self.components
    }
}
