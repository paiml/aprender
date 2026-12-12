//! Primitive manifests and the registry (Part II, Section 6).
//!
//! A manifest declares a primitive's typed parameters, its typed outputs with their
//! comparison class, its `wasm_replay` class and its contracts. Registration is by row:
//! the registry holds exactly the manifests it was given, nothing is discovered.

use crate::schema::{from_yaml_strict, Bound, CompareClass, ParseError};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use thiserror::Error;

/// Who provides the primitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    /// Code `aprender` owns.
    Owned,
    /// A pinned WebAssembly plugin (Phase 5).
    Plugin,
}

/// How the browser view replays the primitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WasmReplay {
    /// Same output bytes as native (`NB-PARITY-001`).
    Exact,
    /// Float outputs agree within the declared bound.
    Tolerance,
    /// The browser shows the recorded output only.
    InspectOnly,
}

/// A parameter type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ParamType {
    /// A reference: `inputs.<id>` or `<earlier step id>.<output id>`.
    Ref,
    /// One of the declared `values`.
    Enum,
    /// A boolean.
    Bool,
    /// A string.
    String,
    /// An unsigned 32-bit integer (a JSON number in the record).
    U32,
    /// An unsigned 64-bit integer (a decimal string in the record).
    U64,
    /// A signed 64-bit integer (a decimal string in the record).
    I64,
    /// A finite 64-bit float.
    F64,
    /// A list; the element type is `items`.
    List,
    /// A nested map under a named schema (checked by that schema, a later slice).
    Config,
}

/// One declared parameter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamSpec {
    /// The type.
    #[serde(rename = "type")]
    pub ty: ParamType,
    /// For `ref`: the output kinds it accepts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub accepts: Vec<String>,
    /// For `enum`: the allowed values.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub values: Vec<String>,
    /// For `list`: the element type (not itself a list).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub items: Option<ParamType>,
    /// For `config`: the schema name (`SimConfig`, `TrainSpec`, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// Required only when a referenced input has this kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_if: Option<String>,
    /// The parameter may be omitted.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub optional: bool,
}

impl ParamSpec {
    /// A step must give this parameter. `required_if` makes it conditional; resolving the
    /// condition needs output kinds at run time, so the shape check treats it as optional.
    #[must_use]
    pub fn is_required(&self) -> bool {
        !self.optional && self.required_if.is_none()
    }
}

/// One declared output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputSpec {
    /// What the output is (`tensor`, `csr`, `figure`, …).
    pub kind: String,
    /// The comparison class.
    pub compare: CompareClass,
    /// Default bound of a `float` or `metric` output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_bound: Option<Bound>,
}

fn default_true() -> bool {
    true
}

/// A primitive manifest (`contracts/primitives/<name>.yaml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrimitiveManifest {
    /// Dotted name, e.g. `sparse.pca`.
    pub primitive: String,
    /// The Rust function path the strict resolver binds to.
    pub binds: String,
    /// Owned or plugin.
    pub provider: Provider,
    /// Typed parameters.
    #[serde(default)]
    pub params: BTreeMap<String, ParamSpec>,
    /// Typed outputs.
    #[serde(default)]
    pub outputs: BTreeMap<String, OutputSpec>,
    /// Browser replay class.
    pub wasm_replay: WasmReplay,
    /// Contract ids.
    #[serde(default)]
    pub contracts: Vec<String>,
    /// Contracts evaluated on real inputs and outputs at run time.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runtime_checks: Vec<String>,
    /// `false` when outputs may differ in bytes within one execution class.
    #[serde(default = "default_true")]
    pub bytes_within_class: bool,
}

/// Why a manifest or the registry is refused.
#[derive(Debug, Error)]
pub enum ManifestError {
    /// Malformed manifest.
    #[error(transparent)]
    Parse(#[from] ParseError),
    /// Two manifests for one name.
    #[error("primitive {0} is registered twice")]
    Duplicate(String),
    /// A manifest that contradicts itself.
    #[error("manifest {primitive}: {reason}")]
    Invalid {
        /// Primitive name.
        primitive: String,
        /// What is wrong.
        reason: String,
    },
    /// The manifest has no canonical form.
    #[error(transparent)]
    Jcs(#[from] crate::jcs::JcsError),
}

impl PrimitiveManifest {
    /// Parse and self-check one manifest.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError`] on a malformed or self-contradicting manifest.
    pub fn from_yaml_str(text: &str) -> Result<Self, ManifestError> {
        let m: Self = from_yaml_strict(text)?;
        m.validate()?;
        Ok(m)
    }

    fn invalid(&self, reason: String) -> ManifestError {
        ManifestError::Invalid {
            primitive: self.primitive.clone(),
            reason,
        }
    }

    /// Internal consistency: a dotted name, an element type exactly on lists, values on
    /// enums and lists of enums, a schema on configs, and no bound on a `bytes` output.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError::Invalid`] naming the first contradiction.
    pub fn validate(&self) -> Result<(), ManifestError> {
        self.refuse_non_finite()?;
        if !is_dotted_name(&self.primitive) {
            return Err(self.invalid("name must be dotted lowercase segments".into()));
        }
        for (name, p) in &self.params {
            if let Some(reason) = param_spec_problem(p) {
                return Err(self.invalid(format!("param {name}: {reason}")));
            }
        }
        for (name, o) in &self.outputs {
            if o.compare == CompareClass::Bytes && o.default_bound.is_some() {
                return Err(self.invalid(format!("output {name}: a bytes output has no bound")));
            }
        }
        Ok(())
    }

    /// Refuse a non-finite `default_bound` before the manifest is serialised, since
    /// `to_value` would write it as `null`.
    fn refuse_non_finite(&self) -> Result<(), ManifestError> {
        for o in self.outputs.values() {
            if let Some(b) = &o.default_bound {
                crate::jcs::check_finite(b.value)?;
            }
        }
        Ok(())
    }

    /// SHA-256 of the manifest's canonical JSON form; recorded as `manifest_sha256`.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError::Jcs`] when the manifest has no canonical form.
    pub fn sha256(&self) -> Result<String, ManifestError> {
        self.refuse_non_finite()?;
        let value = serde_json::to_value(self).map_err(|e| self.invalid(e.to_string()))?;
        Ok(crate::jcs::canonical_sha256(&value)?)
    }
}

fn param_spec_problem(p: &ParamSpec) -> Option<&'static str> {
    if (p.ty == ParamType::List) != p.items.is_some() {
        return Some("`items` is required on a list and only there");
    }
    if matches!(p.items, Some(ParamType::List | ParamType::Config)) {
        return Some("list elements must be scalar or ref");
    }
    let needs_values =
        p.ty == ParamType::Enum || (p.ty == ParamType::List && p.items == Some(ParamType::Enum));
    if needs_values != !p.values.is_empty() {
        return Some("`values` is required on an enum (or list of enum) and only there");
    }
    if (p.ty == ParamType::Config) != p.schema.is_some() {
        return Some("`schema` is required on a config and only there");
    }
    None
}

fn is_dotted_name(s: &str) -> bool {
    let mut parts = 0;
    for seg in s.split('.') {
        let ok = seg.starts_with(|c: char| c.is_ascii_lowercase())
            && seg
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
        if !ok {
            return false;
        }
        parts += 1;
    }
    parts >= 2
}

/// Check `value` against a declared type. `Ref` only checks the reference's grammar; its
/// target is a shape ([`crate::shapes`]). Returns a short reason on a mismatch.
#[must_use]
pub fn type_problem(spec: &ParamSpec, value: &Value) -> Option<String> {
    match spec.ty {
        ParamType::List => {
            let Value::Array(items) = value else {
                return Some("expected a list".into());
            };
            let elem = ParamSpec {
                ty: spec.items.unwrap_or(ParamType::String),
                items: None,
                ..spec.clone()
            };
            items.iter().find_map(|v| type_problem(&elem, v))
        }
        ParamType::Enum => match value.as_str() {
            Some(s) if spec.values.iter().any(|v| v == s) => None,
            _ => Some(format!("expected one of {:?}", spec.values)),
        },
        ty => scalar_problem(ty, value),
    }
}

fn scalar_problem(ty: ParamType, value: &Value) -> Option<String> {
    let ok = match ty {
        ParamType::Ref => value.as_str().is_some_and(|s| parse_ref(s).is_some()),
        ParamType::Bool => value.is_boolean(),
        ParamType::String => value.is_string(),
        ParamType::U32 => value.as_u64().is_some_and(|u| u32::try_from(u).is_ok()),
        ParamType::U64 => value.as_u64().is_some(),
        ParamType::I64 => value.as_i64().is_some(),
        ParamType::F64 => value.as_f64().is_some_and(f64::is_finite),
        ParamType::Config => value.is_object(),
        ParamType::Enum | ParamType::List => false,
    };
    if ok {
        None
    } else {
        Some(format!("expected {}", type_name(ty)))
    }
}

fn type_name(ty: ParamType) -> &'static str {
    match ty {
        ParamType::Ref => "a reference `inputs.<id>` or `<step>.<output>`",
        ParamType::Enum => "an enum value",
        ParamType::Bool => "a boolean",
        ParamType::String => "a string",
        ParamType::U32 => "a u32",
        ParamType::U64 => "a u64",
        ParamType::I64 => "an i64",
        ParamType::F64 => "a finite f64",
        ParamType::List => "a list",
        ParamType::Config => "a map",
    }
}

/// Split a reference `<scope>.<id>` where both halves are non-empty and the id has no dot.
#[must_use]
pub fn parse_ref(s: &str) -> Option<(&str, &str)> {
    let (scope, id) = s.split_once('.')?;
    if scope.is_empty() || id.is_empty() || id.contains('.') {
        return None;
    }
    Some((scope, id))
}

/// The record's typed form of a parameter value (Part II, Section 7): `u64` and `i64`
/// become decimal strings, every other value is kept. Lists map element-wise.
#[must_use]
pub fn typed_value(spec: &ParamSpec, value: &Value) -> Value {
    let big_int = |v: &Value| match v {
        Value::Number(n) if n.is_u64() || n.is_i64() => Value::String(n.to_string()),
        other => other.clone(),
    };
    match (spec.ty, spec.items, value) {
        (ParamType::U64 | ParamType::I64, _, v) => big_int(v),
        (ParamType::List, Some(ParamType::U64 | ParamType::I64), Value::Array(items)) => {
            Value::Array(items.iter().map(big_int).collect())
        }
        (_, _, v) => v.clone(),
    }
}

/// The set of registered primitives.
#[derive(Debug, Clone, Default)]
pub struct Registry {
    by_name: BTreeMap<String, PrimitiveManifest>,
}

impl Registry {
    /// An empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register one manifest.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError::Duplicate`] when the name is taken, or
    /// [`ManifestError::Invalid`] when the manifest contradicts itself.
    pub fn register(&mut self, manifest: PrimitiveManifest) -> Result<(), ManifestError> {
        manifest.validate()?;
        if self.by_name.contains_key(&manifest.primitive) {
            return Err(ManifestError::Duplicate(manifest.primitive));
        }
        self.by_name.insert(manifest.primitive.clone(), manifest);
        Ok(())
    }

    /// The manifest named `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&PrimitiveManifest> {
        self.by_name.get(name)
    }

    /// Number of registered primitives.
    #[must_use]
    pub fn len(&self) -> usize {
        self.by_name.len()
    }

    /// True when nothing is registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }

    /// Iterate registered manifests in canonical name order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &PrimitiveManifest)> {
        self.by_name.iter().map(|(k, v)| (k.as_str(), v))
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)] // `json!` expands to `to_value(..).unwrap()`
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) const PCA: &str = r"
primitive: sparse.pca
binds: aprender_sparse::pca::randomized_pca
provider: owned
params:
  matrix:     { type: ref, accepts: [csr, masked_csr] }
  impute:     { type: enum, values: [column-mean], required_if: masked_csr }
  components: { type: u32 }
  seed:       { type: u64 }
outputs:
  pcs: { kind: tensor, compare: float, default_bound: { name: subspace, value: 1.0e-6 } }
wasm_replay: tolerance
contracts: [BIO-CSR-001, BIO-DET-001]
";

    pub(crate) const VALIDATE: &str = r"
primitive: bio.validate
binds: aprender_bio::validate
provider: owned
params:
  file: { type: ref }
wasm_replay: exact
contracts: [BIO-STRICT-001]
";

    pub(crate) const DOSAGE: &str = r"
primitive: bio.featurize.dosage
binds: aprender_bio::featurize::dosage
provider: owned
params:
  variants:       { type: ref }
  haploid_policy: { type: enum, values: [refuse, double] }
outputs:
  matrix: { kind: masked_csr, compare: bytes }
wasm_replay: exact
contracts: [BIO-CSR-001, BIO-DET-001]
";

    pub(crate) fn registry() -> Registry {
        let mut r = Registry::new();
        for text in [PCA, VALIDATE, DOSAGE] {
            r.register(PrimitiveManifest::from_yaml_str(text).expect("manifest"))
                .expect("register");
        }
        r
    }

    #[test]
    fn parses_the_spec_manifest() {
        let m = PrimitiveManifest::from_yaml_str(PCA).expect("parse");
        assert_eq!(m.provider, Provider::Owned);
        assert_eq!(m.wasm_replay, WasmReplay::Tolerance);
        assert!(m.bytes_within_class);
        assert_eq!(m.params["seed"].ty, ParamType::U64);
        assert!(!m.params["impute"].is_required());
        assert!(m.params["components"].is_required());
        assert_eq!(m.outputs["pcs"].compare, CompareClass::Float);
    }

    #[test]
    fn manifest_hash_is_stable_and_sensitive() {
        let a = PrimitiveManifest::from_yaml_str(PCA).expect("parse");
        let b = PrimitiveManifest::from_yaml_str(PCA).expect("parse");
        assert_eq!(a.sha256().expect("h"), b.sha256().expect("h"));
        let mut c = a.clone();
        c.params.get_mut("components").expect("p").ty = ParamType::U64;
        assert_ne!(a.sha256().expect("h"), c.sha256().expect("h"));
    }

    /// `to_value` writes NaN and the infinities as `null` with no error, so a non-finite
    /// `default_bound` used to hash equal to `null` and to the other non-finite values.
    /// Each must be refused, and the refusal must name the value.
    #[test]
    fn non_finite_default_bound_is_refused_not_hashed() {
        let base = PrimitiveManifest::from_yaml_str(PCA).expect("parse");
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut m = base.clone();
            m.outputs
                .get_mut("pcs")
                .expect("output")
                .default_bound
                .as_mut()
                .expect("bound")
                .value = x;
            let err = m.sha256().expect_err("a non-finite bound must be refused");
            assert!(err.to_string().contains(&format!("{x}")), "{err}");
        }
    }

    /// Every output is checked, not only the first in key order: `pcs` sorts first, so a
    /// loop that stops after one output would pass here and miss `zz`.
    #[test]
    fn non_finite_bound_on_a_later_output_is_refused() {
        let mut m = PrimitiveManifest::from_yaml_str(PCA).expect("parse");
        let mut later = m.outputs["pcs"].clone();
        later.default_bound.as_mut().expect("bound").value = f64::NAN;
        m.outputs.insert("zz".into(), later);
        let err = m.sha256().expect_err("a non-finite bound must be refused");
        assert!(err.to_string().contains("NaN"), "{err}");
    }

    /// `validate` is the registration gate, so a non-finite `default_bound` must be refused
    /// there as well as when the manifest is hashed.
    #[test]
    fn validate_refuses_non_finite_default_bound() {
        let base = PrimitiveManifest::from_yaml_str(PCA).expect("parse");
        base.validate().expect("the spec manifest is valid");
        let mut m = base.clone();
        m.outputs
            .get_mut("pcs")
            .expect("output")
            .default_bound
            .as_mut()
            .expect("bound")
            .value = f64::NAN;
        let err = m
            .validate()
            .expect_err("validate must refuse a non-finite bound");
        assert!(err.to_string().contains("NaN"), "{err}");
    }

    #[test]
    fn self_contradicting_manifests_are_refused() {
        let base = "binds: x\nprovider: owned\nwasm_replay: exact\n";
        let cases = [
            "primitive: pca\n",
            "primitive: Sparse.pca\n",
            "primitive: a.b\nparams: { x: { type: list } }\n",
            "primitive: a.b\nparams: { x: { type: u32, items: u32 } }\n",
            "primitive: a.b\nparams: { x: { type: list, items: list } }\n",
            "primitive: a.b\nparams: { x: { type: list, items: enum } }\n",
            "primitive: a.b\nparams: { x: { type: list, items: enum, values: [] } }\n",
            "primitive: a.b\nparams: { x: { type: list, items: u32, values: [a] } }\n",
            "primitive: a.b\nparams: { x: { type: enum } }\n",
            "primitive: a.b\nparams: { x: { type: string, values: [a] } }\n",
            "primitive: a.b\nparams: { x: { type: config } }\n",
            "primitive: a.b\noutputs: { o: { kind: t, compare: bytes, default_bound: { name: n, value: 1 } } }\n",
            "primitive: a.b\nunknown: 1\n",
        ];
        for head in cases {
            let text = format!("{head}{base}");
            assert!(
                PrimitiveManifest::from_yaml_str(&text).is_err(),
                "accepted: {text}"
            );
        }
    }

    #[test]
    fn registry_refuses_duplicates() {
        let mut r = registry();
        assert_eq!(r.len(), 3);
        assert!(!r.is_empty());
        let again = PrimitiveManifest::from_yaml_str(PCA).expect("parse");
        assert!(matches!(
            r.register(again),
            Err(ManifestError::Duplicate(_))
        ));
        assert!(r.get("sparse.pca").is_some());
        assert!(r.get("sparse.svd").is_none());
        assert!(Registry::new().is_empty());
    }

    fn spec(ty: ParamType) -> ParamSpec {
        ParamSpec {
            ty,
            accepts: vec![],
            values: vec![],
            items: None,
            schema: None,
            required_if: None,
            optional: false,
        }
    }

    #[test]
    fn type_check_table() {
        let big = u64::from(u32::MAX) + 1;
        let table: Vec<(ParamType, Value, bool)> = vec![
            (ParamType::Ref, json!("inputs.cohort"), true),
            (ParamType::Ref, json!("dosage.matrix"), true),
            (ParamType::Ref, json!("cohort"), false),
            (ParamType::Ref, json!("a.b.c"), false),
            (ParamType::Ref, json!(".b"), false),
            (ParamType::Ref, json!(1), false),
            (ParamType::Bool, json!(true), true),
            (ParamType::Bool, json!("true"), false),
            (ParamType::String, json!("x"), true),
            (ParamType::String, json!(1), false),
            (ParamType::U32, json!(20), true),
            (ParamType::U32, json!(big), false),
            (ParamType::U32, json!(-1), false),
            (ParamType::U32, json!(1.5), false),
            (ParamType::U64, json!(u64::MAX), true),
            (ParamType::U64, json!(-1), false),
            (ParamType::I64, json!(-5), true),
            (ParamType::I64, json!(u64::MAX), false),
            (ParamType::F64, json!(1), true),
            (ParamType::F64, json!(0.25), true),
            (ParamType::F64, json!("0.25"), false),
            (ParamType::Config, json!({"a": 1}), true),
            (ParamType::Config, json!([1]), false),
        ];
        for (ty, v, ok) in table {
            assert_eq!(type_problem(&spec(ty), &v).is_none(), ok, "{ty:?} {v}");
        }
    }

    #[test]
    fn enum_and_list_checks() {
        let mut e = spec(ParamType::Enum);
        e.values = vec!["refuse".into(), "double".into()];
        assert!(type_problem(&e, &json!("refuse")).is_none());
        assert!(type_problem(&e, &json!("drop")).is_some());
        assert!(type_problem(&e, &json!(1)).is_some());
        let mut l = spec(ParamType::List);
        l.items = Some(ParamType::U32);
        assert!(type_problem(&l, &json!([1, 2, 3])).is_none());
        assert!(type_problem(&l, &json!([1, "x"])).is_some());
        assert!(type_problem(&l, &json!(1)).is_some());

        let m = PrimitiveManifest::from_yaml_str(
            "primitive: a.b\nbinds: x\nprovider: owned\nparams:\n  modes: { type: list, items: enum, values: [fast, exact] }\nwasm_replay: exact\n",
        )
        .expect("list of enum with values must be accepted");
        let le = &m.params["modes"];
        assert!(type_problem(le, &json!([])).is_none());
        assert!(type_problem(le, &json!(["fast", "exact"])).is_none());
        assert!(type_problem(le, &json!(["fast", "other"])).is_some());
        assert!(type_problem(le, &json!([1])).is_some());
    }

    #[test]
    fn u64_and_i64_are_written_as_strings() {
        let seed = spec(ParamType::U64);
        assert_eq!(typed_value(&seed, &json!(42)), json!("42"));
        assert_eq!(typed_value(&spec(ParamType::I64), &json!(-3)), json!("-3"));
        assert_eq!(typed_value(&spec(ParamType::U32), &json!(20)), json!(20));
        assert_eq!(typed_value(&spec(ParamType::F64), &json!(1.0)), json!(1.0));
        let mut l = spec(ParamType::List);
        l.items = Some(ParamType::U64);
        assert_eq!(typed_value(&l, &json!([1, 2])), json!(["1", "2"]));
        l.items = Some(ParamType::U32);
        assert_eq!(typed_value(&l, &json!([1, 2])), json!([1, 2]));
    }

    #[test]
    fn parse_ref_table() {
        assert_eq!(parse_ref("inputs.x"), Some(("inputs", "x")));
        assert_eq!(parse_ref("s.o"), Some(("s", "o")));
        for bad in ["", "x", ".x", "x.", "a.b.c"] {
            assert_eq!(parse_ref(bad), None, "{bad}");
        }
    }
}
