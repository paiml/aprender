//! Notebook RDF / N-Triples graph extraction (Slice 5; Part IV, Section 4).
//!
//! Extracts a declarative [`Notebook`], its registered [`PrimitiveManifest`]s, contract index
//! entries, tool manifests, and `apr-notebook.toml` allow-list into a deterministic sorted
//! [`ExtractedGraph`] of RDF triples under [`NB_NS`] (`https://ont.paiml.dev/v1alpha1/nb/`),
//! serializable to canonical W3C N-Triples 1.1 via [`ExtractedGraph::to_ntriples`].

use crate::audit::{ComplyConfig, ExternalDeterminism};
use crate::manifest::{parse_ref, ParamSpec, ParamType, PrimitiveManifest, Registry, WasmReplay};
use crate::schema::{CompareClass, Notebook, Output, State, Step, StepKind};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// Notebook ontology namespace (`nb:`).
pub const NB_NS: &str = "https://ont.paiml.dev/v1alpha1/nb/";
/// RDF namespace (`rdf:`).
pub const RDF_NS: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
/// XML Schema datatype namespace (`xsd:`).
pub const XSD_NS: &str = "http://www.w3.org/2001/XMLSchema#";

const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
const XSD_BOOLEAN: &str = "http://www.w3.org/2001/XMLSchema#boolean";
const XSD_DOUBLE: &str = "http://www.w3.org/2001/XMLSchema#double";
const XSD_INTEGER: &str = "http://www.w3.org/2001/XMLSchema#integer";

/// RDF triple subject (an IRI or a deterministic blank node).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Subject {
    /// Absolute IRI (without angle brackets).
    Iri(String),
    /// Blank node identifier (without leading `_:`).
    Blank(String),
}

/// RDF triple object (an IRI, a blank node, or a literal with optional datatype IRI).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Object {
    /// Absolute IRI (without angle brackets).
    Iri(String),
    /// Blank node identifier (without leading `_:`).
    Blank(String),
    /// Plain string literal (`datatype: None`) or typed literal (`datatype: Some(iri)`).
    Literal {
        /// Lexical form.
        value: String,
        /// Optional datatype IRI (omitted for `xsd:string` plain literals).
        datatype: Option<String>,
    },
}

impl Object {
    /// Construct an IRI object.
    #[must_use]
    pub fn iri(iri: impl Into<String>) -> Self {
        Self::Iri(iri.into())
    }

    /// Construct a blank node object.
    #[must_use]
    pub fn blank(id: impl Into<String>) -> Self {
        Self::Blank(id.into())
    }

    /// Construct a plain string literal object.
    #[must_use]
    pub fn string(value: impl Into<String>) -> Self {
        Self::Literal {
            value: value.into(),
            datatype: None,
        }
    }

    /// Construct an `xsd:integer` literal object.
    #[must_use]
    pub fn integer(value: i128) -> Self {
        Self::Literal {
            value: value.to_string(),
            datatype: Some(XSD_INTEGER.into()),
        }
    }

    /// Construct an `xsd:boolean` literal object.
    #[must_use]
    pub fn boolean(value: bool) -> Self {
        Self::Literal {
            value: if value { "true" } else { "false" }.into(),
            datatype: Some(XSD_BOOLEAN.into()),
        }
    }

    /// Construct an `xsd:double` literal object using W3C XSD 1.1 canonical lexical form
    /// (scientific notation with a decimal point, e.g. `1.0E-6`, or `NaN` / `INF` / `-INF`).
    #[must_use]
    pub fn double(value: f64) -> Self {
        Self::Literal {
            value: format_xsd_double(value),
            datatype: Some(XSD_DOUBLE.into()),
        }
    }
}

fn format_xsd_double(value: f64) -> String {
    if value.is_nan() {
        return "NaN".into();
    }
    if value.is_infinite() {
        return if value.is_sign_positive() {
            "INF"
        } else {
            "-INF"
        }
        .into();
    }
    let raw = format!("{value:E}");
    let idx = raw.find('E').unwrap_or(raw.len());
    let (mantissa, rest) = raw.split_at(idx);
    if mantissa.contains('.') {
        raw
    } else {
        format!("{mantissa}.0{rest}")
    }
}

/// One RDF triple `(subject, predicate, object)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Triple {
    /// Subject node.
    pub subject: Subject,
    /// Predicate IRI.
    pub predicate: String,
    /// Object node or literal.
    pub object: Object,
}

/// Extracted RDF graph holding sorted unique triples.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtractedGraph {
    triples: BTreeSet<Triple>,
}

impl ExtractedGraph {
    /// Insert one triple into the graph.
    ///
    /// Callers constructing [`Subject::Iri`], [`Object::Iri`], or blank-node labels directly
    /// are responsible for supplying valid RFC 3987 IRIs and N-Triples blank-node labels;
    /// [`extract_graph`] percent-encodes all dynamic IRI path segments via `pct_encode_segment`.
    pub fn insert(&mut self, subject: Subject, predicate: impl Into<String>, object: Object) {
        self.triples.insert(Triple {
            subject,
            predicate: predicate.into(),
            object,
        });
    }

    /// All triples in canonical sorted order.
    #[must_use]
    pub fn triples(&self) -> &BTreeSet<Triple> {
        &self.triples
    }

    /// Number of unique triples in the graph.
    #[must_use]
    pub fn len(&self) -> usize {
        self.triples.len()
    }

    /// True when the graph holds no triples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.triples.is_empty()
    }

    /// True when the exact triple is present.
    #[must_use]
    pub fn contains(&self, triple: &Triple) -> bool {
        self.triples.contains(triple)
    }

    /// Serialize the graph to canonical W3C RDF 1.1 N-Triples (§7), sorted in exact UTF-8 byte
    /// order so output matches `LC_ALL=C sort` and is independent of triple insertion order.
    #[must_use]
    pub fn to_ntriples(&self) -> String {
        let mut lines: Vec<String> = self
            .triples
            .iter()
            .map(|t| {
                let mut line = String::new();
                write_subject(&mut line, &t.subject);
                line.push(' ');
                write_iri(&mut line, &t.predicate);
                line.push(' ');
                write_object(&mut line, &t.object);
                line.push_str(" .\n");
                line
            })
            .collect();
        lines.sort();
        lines.concat()
    }
}

/// Contract verification phase recorded in the contract index (`runtime` or `build`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContractCheck {
    /// Evaluated on real inputs and outputs at run time.
    Runtime,
    /// Discharged at build time.
    Build,
}

impl ContractCheck {
    /// Canonical lexical form (`"runtime"` or `"build"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::Build => "build",
        }
    }
}

/// Summary of a declared external tool manifest (`contracts/tools/<name>.yaml`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolManifestSummary {
    /// Tool manifest name.
    pub name: String,
    /// Declared determinism (`bytes`, `metric`, or `none`).
    pub determinism: ExternalDeterminism,
    /// Accepted version range declared by the manifest.
    pub versions: String,
}

/// All inputs to [`extract_graph`].
pub struct ExtractInput<'a> {
    /// Parsed notebook.
    pub notebook: &'a Notebook,
    /// Registered primitive manifests.
    pub registry: &'a Registry,
    /// Contract index (`contract id -> runtime | build`).
    pub contracts: &'a BTreeMap<String, ContractCheck>,
    /// External tool manifests (Phase 3; may be empty in Phases 1–2).
    pub tools: &'a [ToolManifestSummary],
    /// Optional `apr-notebook.toml` allow-list (adds `nb:AllowedTool` and `nb:allowedVersions`).
    pub config: Option<&'a ComplyConfig>,
    /// Optional parsed pinned config objects keyed by reference (`inputs.<id>`), used to lift
    /// `nb:seed`, `nb:integrator`, and `nb:simKind` when `with.config` points to a pinned input.
    pub pinned_configs: &'a BTreeMap<String, Value>,
}

/// Extract a notebook and its surrounding declarations into a canonical RDF graph
/// (Part IV, Section 4).
#[must_use]
pub fn extract_graph(input: &ExtractInput<'_>) -> ExtractedGraph {
    let mut g = ExtractedGraph::default();
    let nb = input.notebook;
    let nb_iri = notebook_iri(&nb.notebook);
    let nb_subj = Subject::Iri(nb_iri.clone());

    let input_nodes = build_input_index(&nb_iri, nb);
    let output_nodes = build_output_index(&nb_iri, nb);

    extract_notebook_node(&mut g, &nb_subj, nb);
    extract_inputs(&mut g, &nb_subj, &nb_iri, nb);
    extract_steps(
        &mut g,
        &nb_subj,
        &nb_iri,
        input,
        &input_nodes,
        &output_nodes,
    );
    extract_manifests(&mut g, input.registry);
    extract_contracts(&mut g, input.contracts);
    extract_tools(&mut g, input.tools, input.config);
    g
}

fn nb_term(local: &str) -> String {
    format!("{NB_NS}{local}")
}

fn notebook_iri(name: &str) -> String {
    format!("{NB_NS}notebook/{}", pct_encode_segment(name))
}

fn input_iri(nb_iri: &str, id: &str) -> String {
    format!("{nb_iri}/input/{}", pct_encode_segment(id))
}

fn step_iri(nb_iri: &str, id: &str) -> String {
    format!("{nb_iri}/step/{}", pct_encode_segment(id))
}

fn output_iri(step_iri: &str, id: &str) -> String {
    format!("{step_iri}/output/{}", pct_encode_segment(id))
}

fn primitive_iri(name: &str) -> String {
    format!("{NB_NS}primitive/{}", pct_encode_segment(name))
}

fn contract_iri(id: &str) -> String {
    format!("{NB_NS}contract/{}", pct_encode_segment(id))
}

fn tool_iri(name: &str) -> String {
    format!("{NB_NS}tool/{}", pct_encode_segment(name))
}

fn build_input_index(nb_iri: &str, nb: &Notebook) -> BTreeMap<String, String> {
    nb.inputs
        .iter()
        .map(|i| (i.id.clone(), input_iri(nb_iri, &i.id)))
        .collect()
}

fn build_output_index(nb_iri: &str, nb: &Notebook) -> BTreeMap<(String, String), String> {
    let mut map = BTreeMap::new();
    for step in &nb.steps {
        let s_iri = step_iri(nb_iri, &step.id);
        for out in &step.outputs {
            map.insert(
                (step.id.clone(), out.id.clone()),
                output_iri(&s_iri, &out.id),
            );
        }
    }
    map
}

fn resolve_ref_iri(
    raw: &str,
    input_nodes: &BTreeMap<String, String>,
    output_nodes: &BTreeMap<(String, String), String>,
) -> Option<String> {
    let (scope, id) = parse_ref(raw)?;
    if scope == "inputs" {
        input_nodes.get(id).cloned()
    } else {
        output_nodes
            .get(&(scope.to_string(), id.to_string()))
            .cloned()
    }
}

fn extract_notebook_node(g: &mut ExtractedGraph, nb_subj: &Subject, nb: &Notebook) {
    g.insert(nb_subj.clone(), RDF_TYPE, Object::iri(nb_term("Notebook")));
    if nb.state == State::Finalized {
        g.insert(
            nb_subj.clone(),
            RDF_TYPE,
            Object::iri(nb_term("FinalizedNotebook")),
        );
    }
    g.insert(
        nb_subj.clone(),
        nb_term("name"),
        Object::string(&nb.notebook),
    );
    g.insert(
        nb_subj.clone(),
        nb_term("version"),
        Object::integer(i128::from(nb.version)),
    );
    let state_str = match nb.state {
        State::Draft => "draft",
        State::Finalized => "finalized",
    };
    g.insert(nb_subj.clone(), nb_term("state"), Object::string(state_str));
    if let Some(apr) = &nb.requires.apr {
        g.insert(nb_subj.clone(), nb_term("requiresApr"), Object::string(apr));
    }
    if let Some(head) = nb.record.as_ref().and_then(|r| r.chain_head.as_deref()) {
        g.insert(nb_subj.clone(), nb_term("chainHead"), Object::string(head));
    }
}

fn extract_inputs(g: &mut ExtractedGraph, nb_subj: &Subject, nb_iri: &str, nb: &Notebook) {
    for inp in &nb.inputs {
        let iri = input_iri(nb_iri, &inp.id);
        let subj = Subject::Iri(iri.clone());
        g.insert(nb_subj.clone(), nb_term("hasInput"), Object::iri(iri));
        g.insert(subj.clone(), RDF_TYPE, Object::iri(nb_term("Input")));
        g.insert(subj.clone(), nb_term("id"), Object::string(&inp.id));
        g.insert(subj.clone(), nb_term("path"), Object::string(&inp.path));
        if let Some(sha) = &inp.sha256 {
            g.insert(subj, nb_term("sha256"), Object::string(sha));
        }
    }
}

fn extract_steps(
    g: &mut ExtractedGraph,
    nb_subj: &Subject,
    nb_iri: &str,
    input: &ExtractInput<'_>,
    input_nodes: &BTreeMap<String, String>,
    output_nodes: &BTreeMap<(String, String), String>,
) {
    let step_ids: BTreeSet<&str> = input.notebook.steps.iter().map(|s| s.id.as_str()).collect();
    for (idx, step) in input.notebook.steps.iter().enumerate() {
        let s_iri = step_iri(nb_iri, &step.id);
        let s_subj = Subject::Iri(s_iri.clone());
        g.insert(
            nb_subj.clone(),
            nb_term("hasStep"),
            Object::iri(s_iri.clone()),
        );
        g.insert(s_subj.clone(), RDF_TYPE, Object::iri(nb_term("Step")));
        g.insert(s_subj.clone(), nb_term("id"), Object::string(&step.id));
        g.insert(
            s_subj.clone(),
            nb_term("index"),
            Object::integer(idx as i128),
        );

        emit_step_kinds(g, &s_subj, step);
        let manifest = step
            .primitive
            .as_deref()
            .and_then(|p| input.registry.get(p));
        emit_step_target(g, &s_subj, step);
        for contract in &step.contracts {
            g.insert(
                s_subj.clone(),
                nb_term("cites"),
                Object::iri(contract_iri(contract)),
            );
        }
        emit_step_params(
            g,
            &s_subj,
            idx,
            step,
            manifest,
            &step_ids,
            input_nodes,
            output_nodes,
        );
        emit_lifted_params(g, &s_subj, step, input.pinned_configs);
        emit_step_outputs(
            g,
            &s_subj,
            &s_iri,
            step,
            manifest,
            input_nodes,
            output_nodes,
        );
    }
}

fn emit_step_kinds(g: &mut ExtractedGraph, s_subj: &Subject, step: &Step) {
    for kind in step.kinds() {
        let class = match kind {
            StepKind::Prose => "ProseStep",
            StepKind::Primitive => "PrimitiveStep",
            StepKind::External => "ExternalStep",
            StepKind::Inert => "InertStep",
        };
        g.insert(s_subj.clone(), RDF_TYPE, Object::iri(nb_term(class)));
        g.insert(
            s_subj.clone(),
            nb_term("kindKey"),
            Object::string(kind.as_str()),
        );
    }
}

fn emit_step_target(g: &mut ExtractedGraph, s_subj: &Subject, step: &Step) {
    if let Some(prim) = &step.primitive {
        g.insert(
            s_subj.clone(),
            nb_term("primitive"),
            Object::iri(primitive_iri(prim)),
        );
        if prim.starts_with("sim.") {
            g.insert(s_subj.clone(), RDF_TYPE, Object::iri(nb_term("SimStep")));
        } else if prim.starts_with("tune.") || prim.starts_with("train.") {
            g.insert(s_subj.clone(), RDF_TYPE, Object::iri(nb_term("TuneStep")));
        } else if prim == "render.figure" {
            g.insert(s_subj.clone(), RDF_TYPE, Object::iri(nb_term("FigureStep")));
        }
    }
    if let Some(tool) = external_tool_name(step) {
        g.insert(s_subj.clone(), nb_term("tool"), Object::iri(tool_iri(tool)));
    }
}

fn external_tool_name(step: &Step) -> Option<&str> {
    let ext = step.external.as_ref()?;
    if let Some(s) = ext.as_str() {
        return Some(s);
    }
    ext.as_object()?.get("tool")?.as_str()
}

/// Heuristic used ONLY when no manifest [`ParamSpec`] exists for a parameter key: returns true
/// when `raw` parses as `<scope>.<id>` and `<scope>` is `"inputs"` or a declared step ID.
///
/// Limitation: without a manifest, a literal string whose prefix happens to match `"inputs"` or
/// a declared step ID (for example `"inputs.csv"`, or `"plot.png"` when a step named `plot`
/// exists) is classified as a reference. Registering the primitive's manifest eliminates this
/// ambiguity.
fn is_known_scope_ref(raw: &str, step_ids: &BTreeSet<&str>) -> bool {
    parse_ref(raw).is_some_and(|(scope, _)| scope == "inputs" || step_ids.contains(scope))
}

fn param_is_ref_like(spec: Option<&ParamSpec>, val: &Value, step_ids: &BTreeSet<&str>) -> bool {
    if let Some(s) = spec {
        return s.ty == ParamType::Ref
            || (s.ty == ParamType::List && s.items == Some(ParamType::Ref))
            || (s.ty == ParamType::Config && val.is_string());
    }
    match val {
        Value::String(s) => is_known_scope_ref(s, step_ids),
        Value::Array(items) => {
            !items.is_empty()
                && items
                    .iter()
                    .all(|v| v.as_str().is_some_and(|s| parse_ref(s).is_some()))
                && items
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| is_known_scope_ref(s, step_ids)))
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_step_params(
    g: &mut ExtractedGraph,
    s_subj: &Subject,
    step_idx: usize,
    step: &Step,
    manifest: Option<&PrimitiveManifest>,
    step_ids: &BTreeSet<&str>,
    input_nodes: &BTreeMap<String, String>,
    output_nodes: &BTreeMap<(String, String), String>,
) {
    for (p_idx, (key, val)) in step.params.iter().enumerate() {
        let bnode = format!("p_{step_idx}_{p_idx}");
        let p_subj = Subject::Blank(bnode.clone());
        g.insert(s_subj.clone(), nb_term("hasParam"), Object::blank(bnode));
        g.insert(p_subj.clone(), RDF_TYPE, Object::iri(nb_term("Param")));
        g.insert(p_subj.clone(), nb_term("key"), Object::string(key));

        let spec = manifest.and_then(|m| m.params.get(key));
        if param_is_ref_like(spec, val, step_ids) {
            emit_ref_param(g, &p_subj, val, input_nodes, output_nodes);
        } else {
            g.insert(p_subj, nb_term("value"), json_to_object(val));
        }
    }
}

fn emit_ref_param(
    g: &mut ExtractedGraph,
    p_subj: &Subject,
    val: &Value,
    input_nodes: &BTreeMap<String, String>,
    output_nodes: &BTreeMap<(String, String), String>,
) {
    g.insert(p_subj.clone(), RDF_TYPE, Object::iri(nb_term("Reference")));
    match val {
        Value::String(s) => emit_single_ref(g, p_subj, s, input_nodes, output_nodes),
        Value::Array(items) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    emit_single_ref(g, p_subj, s, input_nodes, output_nodes);
                } else {
                    g.insert(
                        p_subj.clone(),
                        nb_term("readsUnresolved"),
                        Object::string(item.to_string()),
                    );
                }
            }
        }
        other => {
            g.insert(
                p_subj.clone(),
                nb_term("readsUnresolved"),
                Object::string(other.to_string()),
            );
        }
    }
}

fn emit_single_ref(
    g: &mut ExtractedGraph,
    subj: &Subject,
    raw: &str,
    input_nodes: &BTreeMap<String, String>,
    output_nodes: &BTreeMap<(String, String), String>,
) {
    if let Some(target) = resolve_ref_iri(raw, input_nodes, output_nodes) {
        g.insert(subj.clone(), nb_term("reads"), Object::iri(target));
    } else {
        g.insert(
            subj.clone(),
            nb_term("readsUnresolved"),
            Object::string(raw),
        );
    }
}

fn emit_lifted_params(
    g: &mut ExtractedGraph,
    s_subj: &Subject,
    step: &Step,
    pinned_configs: &BTreeMap<String, Value>,
) {
    let config_val = step.params.get("config").and_then(|v| match v {
        Value::Object(_) => Some(v),
        Value::String(ref_str) => pinned_configs.get(ref_str),
        _ => None,
    });

    let seed = step.params.get("seed").or_else(|| {
        config_val.and_then(|c| {
            c.get("seed")
                .or_else(|| c.get("reproducibility").and_then(|r| r.get("seed")))
        })
    });
    if let Some(v) = seed {
        g.insert(s_subj.clone(), nb_term("seed"), json_to_object(v));
    }

    let is_sim = step
        .primitive
        .as_deref()
        .is_some_and(|p| p.starts_with("sim."));
    if is_sim {
        let integrator = match step.params.get("integrator") {
            Some(v) => v.as_str(),
            None => config_val.and_then(lift_config_integrator),
        };
        if let Some(name) = integrator {
            g.insert(s_subj.clone(), nb_term("integrator"), Object::string(name));
        }

        let sim_kind = match step
            .params
            .get("sim_kind")
            .or_else(|| step.params.get("kind"))
        {
            Some(v) => v.as_str(),
            None => config_val.and_then(lift_config_sim_kind),
        };
        if let Some(kind) = sim_kind {
            g.insert(s_subj.clone(), nb_term("simKind"), Object::string(kind));
        }
    }
}

fn lift_config_integrator(cfg: &Value) -> Option<&str> {
    if let Some(s) = cfg.get("integrator").and_then(Value::as_str) {
        return Some(s);
    }
    let integ = cfg.get("domains")?.get("physics")?.get("integrator")?;
    integ
        .as_str()
        .or_else(|| integ.get("integrator_type").and_then(Value::as_str))
}

fn lift_config_sim_kind(cfg: &Value) -> Option<&str> {
    let sim = cfg.get("simulation")?;
    sim.get("type")
        .and_then(Value::as_str)
        .or_else(|| sim.get("name").and_then(Value::as_str))
}

fn emit_step_outputs(
    g: &mut ExtractedGraph,
    s_subj: &Subject,
    s_iri: &str,
    step: &Step,
    manifest: Option<&PrimitiveManifest>,
    input_nodes: &BTreeMap<String, String>,
    output_nodes: &BTreeMap<(String, String), String>,
) {
    for out in &step.outputs {
        let o_iri = output_iri(s_iri, &out.id);
        let o_subj = Subject::Iri(o_iri.clone());
        g.insert(s_subj.clone(), nb_term("hasOutput"), Object::iri(o_iri));
        g.insert(o_subj.clone(), RDF_TYPE, Object::iri(nb_term("Output")));
        g.insert(o_subj.clone(), nb_term("id"), Object::string(&out.id));

        let spec = manifest.and_then(|m| m.outputs.get(&out.id));
        emit_output_classes(g, &o_subj, out, spec);
        emit_output_fields(g, &o_subj, out, input_nodes, output_nodes);
    }
}

/// Emit output RDF classes (`nb:FloatOutput`, `nb:MetricOutput`, `nb:FrameSetOutput`) using the
/// authoritative manifest spec when registered, falling back to the notebook's `compare` field
/// when unregistered. Because [`emit_output_fields`] still emits the notebook's own `nb:compare`
/// literal verbatim, a manifest-vs-notebook mismatch (e.g. manifest `float` with notebook
/// `compare: bytes`) produces both `rdf:type nb:FloatOutput` and `nb:compare "bytes"` so
/// downstream ontology shapes can flag the contradiction.
fn emit_output_classes(
    g: &mut ExtractedGraph,
    o_subj: &Subject,
    out: &Output,
    spec: Option<&crate::manifest::OutputSpec>,
) {
    let class = spec.map(|s| s.compare).or(out.compare);
    match class {
        Some(CompareClass::Float) => {
            g.insert(
                o_subj.clone(),
                RDF_TYPE,
                Object::iri(nb_term("FloatOutput")),
            );
        }
        Some(CompareClass::Metric) => {
            g.insert(
                o_subj.clone(),
                RDF_TYPE,
                Object::iri(nb_term("MetricOutput")),
            );
        }
        Some(CompareClass::Bytes) | None => {}
    }
    if spec.is_some_and(|s| s.kind == "frame_set") {
        g.insert(
            o_subj.clone(),
            RDF_TYPE,
            Object::iri(nb_term("FrameSetOutput")),
        );
    }
}

fn emit_output_fields(
    g: &mut ExtractedGraph,
    o_subj: &Subject,
    out: &Output,
    input_nodes: &BTreeMap<String, String>,
    output_nodes: &BTreeMap<(String, String), String>,
) {
    if let Some(sha) = &out.sha256 {
        g.insert(o_subj.clone(), nb_term("sha256"), Object::string(sha));
    }
    if let Some(cmp) = out.compare {
        g.insert(
            o_subj.clone(),
            nb_term("compare"),
            Object::string(compare_class_str(cmp)),
        );
    }
    if let Some(bound) = &out.bound {
        g.insert(
            o_subj.clone(),
            nb_term("boundName"),
            Object::string(&bound.name),
        );
        g.insert(
            o_subj.clone(),
            nb_term("boundValue"),
            Object::double(bound.value),
        );
    }
    if let Some(metric) = out.metric.as_ref().and_then(Value::as_object) {
        if let Some(name) = metric.get("name").and_then(Value::as_str) {
            g.insert(o_subj.clone(), nb_term("metricName"), Object::string(name));
        }
        if let Some(data_ref) = metric.get("data").and_then(Value::as_str) {
            if let Some(target) = resolve_ref_iri(data_ref, input_nodes, output_nodes) {
                g.insert(o_subj.clone(), nb_term("metricData"), Object::iri(target));
            } else {
                g.insert(
                    o_subj.clone(),
                    nb_term("readsUnresolved"),
                    Object::string(data_ref),
                );
            }
        }
        if let Some(fps) = metric.get("fps") {
            g.insert(o_subj.clone(), nb_term("fps"), json_to_object(fps));
        }
    }
}

fn extract_manifests(g: &mut ExtractedGraph, registry: &Registry) {
    for (m_idx, (name, manifest)) in registry.iter().enumerate() {
        let subj = Subject::Iri(primitive_iri(name));
        g.insert(subj.clone(), RDF_TYPE, Object::iri(nb_term("Primitive")));
        g.insert(
            subj.clone(),
            nb_term("wasmReplay"),
            Object::string(wasm_replay_str(manifest.wasm_replay)),
        );
        g.insert(
            subj.clone(),
            nb_term("bytesWithinClass"),
            Object::boolean(manifest.bytes_within_class),
        );
        for (p_idx, (key, spec)) in manifest.params.iter().enumerate() {
            let bnode = format!("mp_{m_idx}_{p_idx}");
            let p_subj = Subject::Blank(bnode.clone());
            g.insert(subj.clone(), nb_term("declaresParam"), Object::blank(bnode));
            g.insert(
                p_subj.clone(),
                RDF_TYPE,
                Object::iri(nb_term("DeclaredParam")),
            );
            g.insert(p_subj.clone(), nb_term("key"), Object::string(key));
            g.insert(
                p_subj.clone(),
                nb_term("type"),
                Object::string(param_type_str(spec.ty)),
            );
            for allowed in &spec.values {
                g.insert(
                    p_subj.clone(),
                    nb_term("allowedValue"),
                    Object::string(allowed),
                );
            }
        }
        for (o_idx, (id, spec)) in manifest.outputs.iter().enumerate() {
            let bnode = format!("mo_{m_idx}_{o_idx}");
            let o_subj = Subject::Blank(bnode.clone());
            g.insert(
                subj.clone(),
                nb_term("declaresOutput"),
                Object::blank(bnode),
            );
            g.insert(
                o_subj.clone(),
                RDF_TYPE,
                Object::iri(nb_term("DeclaredOutput")),
            );
            g.insert(o_subj.clone(), nb_term("id"), Object::string(id));
            g.insert(o_subj.clone(), nb_term("kind"), Object::string(&spec.kind));
            g.insert(
                o_subj,
                nb_term("class"),
                Object::string(compare_class_str(spec.compare)),
            );
        }
    }
}

fn extract_contracts(g: &mut ExtractedGraph, contracts: &BTreeMap<String, ContractCheck>) {
    for (id, check) in contracts {
        let subj = Subject::Iri(contract_iri(id));
        g.insert(subj.clone(), RDF_TYPE, Object::iri(nb_term("Contract")));
        g.insert(subj.clone(), nb_term("id"), Object::string(id));
        g.insert(subj, nb_term("check"), Object::string(check.as_str()));
    }
}

fn extract_tools(
    g: &mut ExtractedGraph,
    tools: &[ToolManifestSummary],
    config: Option<&ComplyConfig>,
) {
    for tool in tools {
        let subj = Subject::Iri(tool_iri(&tool.name));
        g.insert(subj.clone(), RDF_TYPE, Object::iri(nb_term("Tool")));
        g.insert(
            subj.clone(),
            nb_term("determinism"),
            Object::string(external_det_str(tool.determinism)),
        );
        g.insert(subj, nb_term("versions"), Object::string(&tool.versions));
    }
    if let Some(cfg) = config {
        for allow in &cfg.external_allow {
            let subj = Subject::Iri(tool_iri(&allow.tool));
            g.insert(subj.clone(), RDF_TYPE, Object::iri(nb_term("Tool")));
            g.insert(subj.clone(), RDF_TYPE, Object::iri(nb_term("AllowedTool")));
            g.insert(
                subj,
                nb_term("allowedVersions"),
                Object::string(&allow.versions),
            );
        }
    }
}

fn json_to_object(val: &Value) -> Object {
    match val {
        Value::Bool(b) => Object::boolean(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Object::integer(i128::from(i))
            } else if let Some(u) = n.as_u64() {
                Object::integer(i128::from(u))
            } else {
                Object::double(n.as_f64().unwrap_or(f64::NAN))
            }
        }
        Value::String(s) => Object::string(s),
        other => Object::string(other.to_string()),
    }
}

const fn compare_class_str(c: CompareClass) -> &'static str {
    match c {
        CompareClass::Bytes => "bytes",
        CompareClass::Float => "float",
        CompareClass::Metric => "metric",
    }
}

const fn wasm_replay_str(r: WasmReplay) -> &'static str {
    match r {
        WasmReplay::Exact => "exact",
        WasmReplay::Tolerance => "tolerance",
        WasmReplay::InspectOnly => "inspect_only",
    }
}

const fn external_det_str(d: ExternalDeterminism) -> &'static str {
    match d {
        ExternalDeterminism::Bytes => "bytes",
        ExternalDeterminism::Metric => "metric",
        ExternalDeterminism::None => "none",
    }
}

const fn param_type_str(ty: ParamType) -> &'static str {
    match ty {
        ParamType::Ref => "ref",
        ParamType::Enum => "enum",
        ParamType::Bool => "bool",
        ParamType::String => "string",
        ParamType::U32 => "u32",
        ParamType::U64 => "u64",
        ParamType::I64 => "i64",
        ParamType::F64 => "f64",
        ParamType::List => "list",
        ParamType::Config => "config",
    }
}

/// Percent-encode a single IRI path segment (RFC 3986 unreserved characters kept verbatim).
fn pct_encode_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(b));
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

fn write_subject(out: &mut String, s: &Subject) {
    match s {
        Subject::Iri(iri) => write_iri(out, iri),
        Subject::Blank(id) => {
            out.push_str("_:");
            out.push_str(id);
        }
    }
}

fn write_object(out: &mut String, o: &Object) {
    match o {
        Object::Iri(iri) => write_iri(out, iri),
        Object::Blank(id) => {
            out.push_str("_:");
            out.push_str(id);
        }
        Object::Literal { value, datatype } => {
            write_nt_literal(out, value);
            if let Some(dt) = datatype {
                out.push_str("^^");
                write_iri(out, dt);
            }
        }
    }
}

fn write_iri(out: &mut String, iri: &str) {
    out.push('<');
    out.push_str(iri);
    out.push('>');
}

/// Serialize a literal per W3C RDF 1.1 N-Triples §7 (Canonical N-Triples): only `\\`, `\"`,
/// `\n` (`U+000A`), and `\r` (`U+000D`) are escaped; all other Unicode scalar values (including
/// TAB `U+0009`, BEL `U+0007`, BS `U+0008`, FF `U+000C`, DEL `U+007F`, and C1 controls) are
/// emitted directly as UTF-8 without `ECHAR` or `UCHAR`.
fn write_nt_literal(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests;
