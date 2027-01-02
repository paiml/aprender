//! ONT-001 §3.6, §5 ONT-4b — the in-house shapes validator: the SHACL Core subset, exactly.
//!
//! Shapes are **authored in a contract's `shape:` block** (YAML — the only syntax the gate path parses) and applied
//! to the graph `extract:pv-contract` produces. The subset is §3.6's table and nothing more at v1alpha1:
//!
//! | implemented | refused at parse (`error: shape uses unsupported <x>`, exit 3) |
//! |---|---|
//! | `targetClass`, or `targetSubjectsOf` (one of the two) | `targetNode`, `targetObjectsOf`, both targets on one shape |
//! | `minCount`, `maxCount` | — |
//! | `datatype`, `class`, `nodeKind` | — |
//! | `in`, `pattern`, `minLength`, `maxLength` | `languageIn`, `uniqueLang` |
//! | `flags`: `i`, `s`, `m` beside a `pattern` | `x`, `q` (`Malformed`) |
//! | `minInclusive`, `maxInclusive`, `minExclusive`, `maxExclusive` (numeric bound) | a non-numeric bound (`Malformed`); a bare YAML number is exact only for `i64`/`u64`, beyond that `serde_yaml` yields a double (or a file parse error), so an exact bound past 64 bits must be written `{integer: "<digits>"}` / `{decimal: "<digits.digits>"}` |
//! | `node` (one level) | recursive / cyclic shapes |
//! | `closed`, `ignoredProperties` | — |
//! | `lessThan`, `lessThanOrEquals`, `equals` (property pairs) | `disjoint` |
//! | `hasValue` (one scalar; `http(s)://…` and `ont:`/`xsd:`/`rdf:`/`prov:` strings name an IRI, the rest a literal) | a non-scalar (`Malformed`) |
//! | a single predicate `path`, or a sequence of them as a list | alternative, inverse, `*`/`+` paths, `/` syntax, `resolves` on a sequence |
//! | `or`, `not` on a node shape, over constraint-only branches | `or`/`not` on a property or nested, a branch with no constraint or with `resolves` |
//! | `qualifiedValueShape` with `qualifiedMinCount` / `qualifiedMaxCount` (same limits as a branch) | `qualifiedValueShapesDisjoint` |
//! | — | `and`/`xone`, `sparql`, and every component not in this table |
//!
//! A key the table does not name is REFUSED, not ignored: an ignored constraint is a shape that reports "conforms"
//! for something it never checked, which is the vacuity R-2 exists to end. `resolves:` is ours, not SHACL — it is
//! accepted here and checked by the extractor (§3.6), so a shape may carry it.
//!
//! Prefixes: `ont:` → `https://ont.paiml.dev/v1alpha1/`, `xsd:`, `rdf:`, `prov:` → their namespaces, and any other
//! `p:name` → `https://ont.paiml.dev/v1alpha1/p/name` (the per-entity-type vocabularies of §3.7: `readme:`, `model:`).
//! An IRI written in full (`http…`) is taken as is.
//!
//! The report is `sh:ValidationReport`-shaped: one result per (focus node, shape, path, component), each naming the
//! focus node and the shape that fired, so a corpus violation is a line a person can act on. Severity is
//! `Violation` unless the property shape says `severity: warning`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ontology::rdf::{ont, Graph, Term, RDF_TYPE};
use crate::ontology::shapes_logic::{relabel, Logic};
use crate::ontology::shapes_strict::{compare_as, found_as, length_as, well_formed_as};

pub const XSD_NS: &str = "http://www.w3.org/2001/XMLSchema#";
pub const RDF_NS: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
pub const PROV_NS: &str = "http://www.w3.org/ns/prov#";

/// Why a `shape:` block could not be read. Both are the DECLARATION's fault (exit 3), never a corpus verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShapeError {
    /// A component outside §3.6's implemented set.
    Unsupported { shape: String, component: String },
    /// A component in the set, written wrong (a non-integer `minCount`, a `pattern` that does not compile, …).
    Malformed { shape: String, what: String },
}

impl std::fmt::Display for ShapeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported { shape, component } => {
                write!(f, "shape {shape} uses unsupported {component}")
            }
            Self::Malformed { shape, what } => write!(f, "shape {shape} is malformed: {what}"),
        }
    }
}

impl std::error::Error for ShapeError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeKind {
    Iri,
    Literal,
    /// This and the three below: the RDF front end only.
    BlankNode,
    BlankNodeOrIri,
    BlankNodeOrLiteral,
    IriOrLiteral,
}

impl NodeKind {
    /// The local name of the `sh:` term.
    #[must_use]
    pub fn sh_name(self) -> &'static str {
        match self {
            Self::Iri => "IRI",
            Self::Literal => "Literal",
            Self::BlankNode => "BlankNode",
            Self::BlankNodeOrIri => "BlankNodeOrIRI",
            Self::BlankNodeOrLiteral => "BlankNodeOrLiteral",
            Self::IriOrLiteral => "IRIOrLiteral",
        }
    }

    fn admits(self, v: &Term) -> bool {
        match self {
            Self::Iri => v.as_iri().is_some(),
            Self::Literal => v.as_literal().is_some(),
            Self::BlankNode => v.is_blank(),
            Self::BlankNodeOrIri => v.as_literal().is_none(),
            Self::BlankNodeOrLiteral => v.as_iri().is_none(),
            Self::IriOrLiteral => !v.is_blank(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    /// `sh:Info`: the RDF front end only.
    Info,
    Warning,
    Violation,
}

/// `xsd:string`, spelled once.
pub const XSD_STRING_IRI: &str = "http://www.w3.org/2001/XMLSchema#string";

/// One entry of a `sh:in` list, as a TERM: its lexical form, datatype, and optional language tag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InEntry {
    pub lexical: String,
    pub datatype: String,
    pub lang: Option<String>,
}

impl InEntry {
    /// Does `(value, datatype, lang)` equal this term?
    #[must_use]
    pub fn matches_literal(&self, value: &str, datatype: &str, lang: Option<&str>) -> bool {
        self.lexical == value && self.datatype == datatype && self.lang.as_deref() == lang
    }
    /// The ONE term a `sh:hasValue` entry names, for the check and the Turtle alike: a string written as
    /// `http(s)://…` or with the `ont:`, `xsd:`, `rdf:` or `prov:` prefix is that IRI; anything else is a literal.
    #[must_use]
    pub fn term(&self) -> Term {
        let iri_like = ["http://", "https://", "ont:", "xsd:", "rdf:", "prov:"]
            .iter()
            .any(|p| self.lexical.starts_with(p))
            && !self
                .lexical
                .contains(|c: char| c.is_whitespace() || "<>\"".contains(c));
        if let Some(tag) = &self.lang {
            Term::lang_string(self.lexical.clone(), tag.clone())
        } else if self.datatype == XSD_STRING_IRI && iri_like {
            Term::Iri(expand(&self.lexical))
        } else {
            Term::typed(self.lexical.clone(), self.datatype.clone())
        }
    }
    /// Does `iri` equal this entry, taken as an IRI (prefixed or written in full)?
    #[must_use]
    pub fn matches_iri(&self, iri: &str) -> bool {
        self.lexical == iri || expand(&self.lexical) == iri
    }
}

impl std::fmt::Display for InEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(tag) = &self.lang {
            write!(f, "{:?}@{tag}", self.lexical)
        } else if self.datatype == XSD_STRING_IRI {
            write!(f, "{:?}", self.lexical)
        } else if self.datatype.is_empty() {
            write!(f, "{}", short(&self.lexical))
        } else {
            write!(f, "{:?}^^{}", self.lexical, short(&self.datatype))
        }
    }
}

/// One `properties[]` entry: a path and its constraints. A sequence path is its predicates joined by a space.
#[derive(Debug, Clone)]
pub struct PropertyShape {
    pub path: String,
    pub min_count: Option<usize>,
    pub max_count: Option<usize>,
    pub datatype: Option<String>,
    pub class: Option<String>,
    pub node_kind: Option<NodeKind>,
    pub r#in: Option<Vec<InEntry>>,
    pub pattern: Option<(String, regex::Regex)>,
    pub min_length: Option<usize>,
    pub max_length: Option<usize>,
    pub node: Option<Box<NodeShape>>,
    /// `sh:lessThan`: every value must be `<` every value of this predicate on the same focus node.
    pub less_than: Option<String>,
    /// `sh:lessThanOrEquals`: every value must be `<=` every value of this predicate on the same focus node.
    pub less_than_or_equals: Option<String>,
    /// `sh:equals`: this path and the named predicate must hold the same set of terms (SHACL §4.5.1).
    pub equals: Option<String>,
    /// `sh:flags`, already applied to `pattern`.
    pub flags: Option<String>,
    /// `sh:hasValue`: this term must be among the values (SHACL §4.8.2).
    pub has_value: Option<InEntry>,
    /// `sh:qualifiedValueShape`: how many values must, and may, conform to an inner shape.
    pub qualified: Option<Qualified>,
    /// `sh:minInclusive`: every value must be a number `>=` this bound (SHACL §4.4.3).
    pub min_inclusive: Option<Term>,
    /// `sh:maxInclusive`: every value must be a number `<=` this bound (SHACL §4.4.4).
    pub max_inclusive: Option<Term>,
    /// `sh:minExclusive`: every value must be a number `>` this bound (SHACL §4.4.1).
    pub min_exclusive: Option<Term>,
    /// `sh:maxExclusive`: every value must be a number `<` this bound (SHACL §4.4.2).
    pub max_exclusive: Option<Term>,
    pub resolves: Option<String>,
    pub severity: Severity,
    /// Logical components, `sh:disjoint`, `sh:message`: empty from YAML.
    pub logic: Logic,
}

/// A node shape: a target class, an open/closed switch, and its property shapes.
#[derive(Debug, Clone)]
pub struct NodeShape {
    /// The contract that declares it (its stem); nested `node` shapes are `<stem>/node/<path local>`.
    pub id: String,
    /// Empty for a nested `node` shape and for a `targetSubjectsOf` shape.
    pub target_class: String,
    /// `sh:targetSubjectsOf`: the focus nodes are the subjects of this predicate (SHACL §2.1.3.4).
    pub target_subjects_of: Option<String>,
    pub closed: bool,
    pub ignored_properties: Vec<String>,
    pub properties: Vec<PropertyShape>,
    /// `sh:or`: the focus node conforms to at least one of these (empty: not declared).
    pub or: Vec<NodeShape>,
    /// `sh:not`: the focus node does not conform to this.
    pub not: Option<Box<NodeShape>>,
    /// `allowEmpty: "<why>"` (#3610): this shape's target class is empty BY DESIGN in the good state — a
    /// `release:RefusalCell` exists only when a cell does not fit. Zero focus nodes then does not refuse the
    /// verdict, but the shape is still named in the gate's `declines[]`. Not SHACL; pv's own key, and it
    /// must carry its reason: an exemption with no reason is a silent one.
    pub allow_empty: Option<String>,
    /// Logical components, `sh:severity`, `sh:message`: empty from YAML.
    pub logic: Logic,
}

/// One `sh:ValidationResult`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ValidationResult {
    pub severity: Severity,
    pub focus: String,
    pub shape: String,
    pub path: Option<String>,
    pub component: &'static str,
    pub message: String,
    /// Per-branch failure reasons for `or` results (`sh:detail`, aprender#10046).
    pub details: Vec<String>,
}

/// The `sh:ValidationReport`: `conforms` iff no result has `Violation` severity.
#[derive(Debug, Clone, Default)]
pub struct Report {
    pub results: Vec<ValidationResult>,
    pub focus_nodes_n: usize,
}

impl Report {
    #[must_use]
    pub fn violations(&self) -> usize {
        self.results
            .iter()
            .filter(|r| r.severity == Severity::Violation)
            .count()
    }
    #[must_use]
    pub fn warnings(&self) -> usize {
        self.results
            .iter()
            .filter(|r| r.severity == Severity::Warning)
            .count()
    }
    #[must_use]
    pub fn conforms(&self) -> bool {
        self.violations() == 0
    }
}

/// Expand a prefixed name to an IRI (see the module doc for the rule).
#[must_use]
pub fn expand(name: &str) -> String {
    if name.starts_with("http://") || name.starts_with("https://") {
        return name.to_string();
    }
    match name.split_once(':') {
        Some(("ont", local)) => ont(local),
        Some(("xsd", local)) => format!("{XSD_NS}{local}"),
        Some(("rdf", local)) => format!("{RDF_NS}{local}"),
        Some(("prov", local)) => format!("{PROV_NS}{local}"),
        Some((prefix, local)) => format!("{}{prefix}/{local}", crate::ontology::rdf::ONT_BASE),
        None => ont(name),
    }
}

const NODE_KEYS: &[&str] = &[
    "targetClass",
    "targetSubjectsOf",
    "and",
    "or",
    "xone",
    "not",
    "node",
    "closed",
    "ignoredProperties",
    "properties",
    "allowEmpty",
    "severity",
    "message",
    "class",
    "datatype",
    "nodeKind",
    "in",
    "pattern",
    "flags",
    "minLength",
    "maxLength",
    "minInclusive",
    "maxInclusive",
    "minExclusive",
    "maxExclusive",
    "hasValue",
    "equals",
    "disjoint",
    "lessThan",
    "lessThanOrEquals",
];
const NODE_VALUE_KEYS: &[&str] = &[
    "class",
    "datatype",
    "nodeKind",
    "in",
    "pattern",
    "flags",
    "minLength",
    "maxLength",
    "minInclusive",
    "maxInclusive",
    "minExclusive",
    "maxExclusive",
    "hasValue",
    "equals",
    "disjoint",
    "lessThan",
    "lessThanOrEquals",
];
const PROPERTY_KEYS: &[&str] = &[
    "path",
    "minCount",
    "maxCount",
    "datatype",
    "class",
    "nodeKind",
    "in",
    "pattern",
    "minLength",
    "maxLength",
    "node",
    "and",
    "or",
    "xone",
    "not",
    "qualifiedValueShape",
    "qualifiedMinCount",
    "qualifiedMaxCount",
    "lessThan",
    "lessThanOrEquals",
    "equals",
    "disjoint",
    "hasValue",
    "flags",
    "minInclusive",
    "maxInclusive",
    "minExclusive",
    "maxExclusive",
    "resolves",
    "severity",
    "message",
];

/// Σ `entity_type_target_class` (v4.16 D-T1, qd4c4): `entity.type` → the class a shape with no `targetClass`
/// targets, as a prefixed name (`readme:Readme`), expanded like any other.
pub type TargetMap = std::collections::BTreeMap<String, String>;

/// Read a contract's `shape:` block with NO Σ map — so a shape without `targetClass` is malformed. The gate
/// reads Σ and calls [`parse_shape_with`].
pub fn parse_shape(stem: &str, doc: &serde_yaml::Value) -> Result<Option<NodeShape>, ShapeError> {
    parse_shape_with(stem, doc, &TargetMap::new())
}

/// Read a contract's `shape:` block. `None` when the contract has no `shape:`. With no `targetClass`, the
/// target is `targets[entity.type]` (Σ `entity_type_target_class`); an unmapped type is malformed, named.
pub fn parse_shape_with(
    stem: &str,
    doc: &serde_yaml::Value,
    targets: &TargetMap,
) -> Result<Option<NodeShape>, ShapeError> {
    let Some(block) = doc.get("shape") else {
        return Ok(None);
    };
    let Some(map) = block.as_mapping() else {
        return Err(ShapeError::Malformed {
            shape: stem.to_string(),
            what: "`shape:` is not a mapping".into(),
        });
    };
    parse_node_shape(stem, map, default_target(doc, targets), 0).map(Some)
}

/// [`parse_shapes_with`] with no Σ map.
pub fn parse_shapes(stem: &str, doc: &serde_yaml::Value) -> Result<Vec<NodeShape>, ShapeError> {
    parse_shapes_with(stem, doc, &TargetMap::new())
}

/// [`parse_shapes`] over the YAML text of a standalone shapes file (#7561). Here every top-level key must be one
/// that is read: a misspelled `shapes:` would otherwise drop its constraints and still report "conforms".
pub fn parse_shapes_str(stem: &str, text: &str) -> Result<Vec<NodeShape>, String> {
    let doc: serde_yaml::Value = serde_yaml::from_str(text).map_err(|e| e.to_string())?;
    let map = doc.as_mapping().ok_or("the shapes file is not a mapping")?;
    for key in map.keys() {
        let key = key.as_str().unwrap_or("?");
        if !["shape", "shapes", "allow_empty"].contains(&key) {
            return Err(format!("unknown top-level key `{key}`"));
        }
    }
    parse_shapes(stem, &doc).map_err(|e| e.to_string())
}

/// Parse `shape:` / `shapes:` blocks from any YAML mapping (either a standalone shape file or a
/// full contract YAML carrying `metadata:` / other top-level sections), resolving `entity.type`
/// target classes through `targets` and preserving `ShapeError::Unsupported` vs `Malformed`.
pub fn parse_shapes_yaml_doc(
    stem: &str,
    text: &str,
    targets: &TargetMap,
) -> Result<Vec<NodeShape>, ShapeError> {
    let doc: serde_yaml::Value = serde_yaml::from_str(text).map_err(|e| ShapeError::Malformed {
        shape: stem.to_string(),
        what: e.to_string(),
    })?;
    if !doc.is_mapping() {
        return Err(ShapeError::Malformed {
            shape: stem.to_string(),
            what: "expected a YAML mapping".into(),
        });
    }
    parse_shapes_with(stem, &doc, targets)
}

/// Every shape a contract declares: its `shape:` block (id = the stem) and each entry of its `shapes:` list
/// (id = the entry's own `id`, required, so a contract may hold several shapes that are armed one by one —
/// ONT-4c1's `ladder-measured` and `ladder-green`). An entry without `id`, or an `id` that repeats within the
/// contract, is malformed.
pub fn parse_shapes_with(
    stem: &str,
    doc: &serde_yaml::Value,
    targets: &TargetMap,
) -> Result<Vec<NodeShape>, ShapeError> {
    let mut out = Vec::new();
    if let Some(s) = parse_shape_with(stem, doc, targets)? {
        out.push(s);
    }
    let Some(list) = doc.get("shapes") else {
        apply_allow_empty(stem, doc, &mut out)?;
        return Ok(out);
    };
    let seq = list.as_sequence().ok_or_else(|| ShapeError::Malformed {
        shape: stem.to_string(),
        what: "`shapes:` is not a list".into(),
    })?;
    if seq.is_empty() {
        return Err(ShapeError::Malformed {
            shape: stem.to_string(),
            what: "`shapes:` is empty: declare at least one shape or drop the key".into(),
        });
    }
    for (i, entry) in seq.iter().enumerate() {
        let map = entry.as_mapping().ok_or_else(|| ShapeError::Malformed {
            shape: stem.to_string(),
            what: format!("shapes[{i}] is not a mapping"),
        })?;
        let id = map
            .get("id")
            .and_then(serde_yaml::Value::as_str)
            .ok_or_else(|| ShapeError::Malformed {
                shape: stem.to_string(),
                what: format!("shapes[{i}] has no `id`"),
            })?;
        if out.iter().any(|s| s.id == id) {
            return Err(ShapeError::Malformed {
                shape: stem.to_string(),
                what: format!("shape id `{id}` repeats"),
            });
        }
        let mut body = map.clone();
        body.remove(serde_yaml::Value::String("id".into()));
        out.push(parse_node_shape(
            id,
            &body,
            default_target(doc, targets),
            0,
        )?);
    }
    apply_allow_empty(stem, doc, &mut out)?;
    Ok(out)
}

/// The contract-level `allow_empty: {<shape id>: "<why>"}` map — the same exemption as a shape's own
/// `allowEmpty`, declared OUTSIDE the shape so a released pv that predates the key still parses the shape
/// (0.69.1 refuses an unknown shape key; the fleet-pinned shapes gate runs it, #4587). An id the contract
/// does not declare, a blank reason, or a shape that also says `allowEmpty` is malformed.
fn apply_allow_empty(
    stem: &str,
    doc: &serde_yaml::Value,
    shapes: &mut [NodeShape],
) -> Result<(), ShapeError> {
    let Some(v) = doc.get("allow_empty") else {
        return Ok(());
    };
    let malformed = |what: String| ShapeError::Malformed {
        shape: stem.to_string(),
        what,
    };
    let map = v
        .as_mapping()
        .ok_or_else(|| malformed("`allow_empty:` is not a mapping".into()))?;
    for (k, reason) in map {
        let id = k
            .as_str()
            .ok_or_else(|| malformed("an `allow_empty:` key is not a shape id".into()))?;
        let reason = match reason.as_str().map(str::trim) {
            Some(r) if !r.is_empty() => r.to_string(),
            _ => {
                return Err(malformed(format!(
                    "`allow_empty.{id}` must be a non-empty reason string"
                )))
            }
        };
        let shape = shapes.iter_mut().find(|s| s.id == id).ok_or_else(|| {
            malformed(format!(
                "`allow_empty.{id}` names no shape in this contract"
            ))
        })?;
        if shape.allow_empty.is_some() {
            return Err(malformed(format!("`{id}` declares allowEmpty twice")));
        }
        shape.allow_empty = Some(reason);
    }
    Ok(())
}

/// Σ `entity_type_target_class[entity.type]`, expanded. No entity type is special-cased (v4.16 D-T1 replaced
/// the `pv-contract`-only rule): a type the map does not carry has no default.
fn default_target(doc: &serde_yaml::Value, targets: &TargetMap) -> Option<String> {
    doc.get("entity")
        .and_then(|e| e.get("type"))
        .and_then(serde_yaml::Value::as_str)
        .and_then(|t| targets.get(t))
        .map(|c| expand(c))
}

fn parse_node_shape(
    id: &str,
    map: &serde_yaml::Mapping,
    default_target: Option<String>,
    depth: usize,
) -> Result<NodeShape, ShapeError> {
    for key in map.keys() {
        let k = key.as_str().unwrap_or("?");
        if !NODE_KEYS.contains(&k) {
            return Err(ShapeError::Unsupported {
                shape: id.to_string(),
                component: k.to_string(),
            });
        }
    }
    let target_subjects_of = subjects_of_target(id, map, depth)?;
    // an explicit subjects-of target replaces the entity type's default class
    let default_target = match target_subjects_of {
        Some(_) => Some(String::new()),
        None => default_target,
    };
    let target_class = match map.get("targetClass").and_then(serde_yaml::Value::as_str) {
        Some(t) => expand(t),
        None => match (depth, default_target) {
            (0, Some(t)) => t,
            (0, None) => {
                return Err(ShapeError::Malformed {
                    shape: id.to_string(),
                    what: "no targetClass (entity.type has no Σ entity_type_target_class mapping)"
                        .into(),
                })
            }
            // a nested `node` shape applies to the value, whatever its class
            (_, _) => String::new(),
        },
    };
    let closed = match map.get("closed") {
        None => false,
        Some(v) => v.as_bool().ok_or_else(|| ShapeError::Malformed {
            shape: id.to_string(),
            what: "`closed` is not a bool".into(),
        })?,
    };
    let ignored_properties = match map.get("ignoredProperties") {
        None => Vec::new(),
        Some(v) => v
            .as_sequence()
            .ok_or_else(|| ShapeError::Malformed {
                shape: id.to_string(),
                what: "`ignoredProperties` is not a list".into(),
            })?
            .iter()
            .filter_map(serde_yaml::Value::as_str)
            .map(expand)
            .collect(),
    };
    let mut properties = Vec::new();
    if let Some(list) = map.get("properties") {
        let seq = list.as_sequence().ok_or_else(|| ShapeError::Malformed {
            shape: id.to_string(),
            what: "`properties` is not a list".into(),
        })?;
        for (i, p) in seq.iter().enumerate() {
            let pm = p.as_mapping().ok_or_else(|| ShapeError::Malformed {
                shape: id.to_string(),
                what: format!("properties[{i}] is not a mapping"),
            })?;
            properties.push(parse_property(id, i, pm, depth)?);
        }
    }
    for (i, q) in properties
        .iter_mut()
        .filter_map(|p| p.qualified.as_mut())
        .enumerate()
    {
        q.shape.id = format!("{id}/qualified/{i}");
    }
    if let Some(self_prop) = parse_node_value_constraints(id, map, depth)? {
        properties.push(self_prop);
    }
    let logic = parse_node_logic(id, map, depth)?;
    Ok(NodeShape {
        id: id.to_string(),
        target_class,
        target_subjects_of,
        closed,
        ignored_properties,
        properties,
        or: parse_or(id, map, depth)?,
        not: map
            .get("not")
            .map(|v| parse_branch(format!("{id}/not"), v, depth).map(Box::new))
            .transpose()?,
        allow_empty: allow_empty_of(id, map, depth)?,
        logic,
    })
}

fn parse_branch_list(
    id: &str,
    map: &serde_yaml::Mapping,
    key: &str,
    depth: usize,
) -> Result<Vec<Vec<NodeShape>>, ShapeError> {
    let Some(v) = map.get(key) else {
        return Ok(Vec::new());
    };
    let seq = v
        .as_sequence()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| malformed_in(id, format!("`{key}` is not a non-empty list")))?;
    let branches = seq
        .iter()
        .enumerate()
        .map(|(i, b)| parse_branch(format!("{id}/{key}/{i}"), b, depth))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(vec![branches])
}

fn parse_node_logic(
    id: &str,
    map: &serde_yaml::Mapping,
    depth: usize,
) -> Result<Logic, ShapeError> {
    let severity = match map.get("severity") {
        None => None,
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| malformed_in(id, "`severity` is not a string".into()))?;
            Some(parse_severity(id, Some(s))?)
        }
    };
    let message = match map.get("message") {
        None => None,
        Some(v) => Some(
            v.as_str()
                .ok_or_else(|| malformed_in(id, "`message` is not a string".into()))?
                .to_string(),
        ),
    };
    let node = match map.get("node") {
        None => Vec::new(),
        Some(v) => vec![parse_branch(format!("{id}/node"), v, depth)?],
    };
    Ok(Logic {
        and: parse_branch_list(id, map, "and", depth)?,
        or: Vec::new(),
        xone: parse_branch_list(id, map, "xone", depth)?,
        not: Vec::new(),
        node,
        disjoint: Vec::new(),
        severity,
        message,
        strict: false,
    })
}

fn parse_node_value_constraints(
    id: &str,
    map: &serde_yaml::Mapping,
    depth: usize,
) -> Result<Option<PropertyShape>, ShapeError> {
    if !NODE_VALUE_KEYS.iter().any(|k| map.contains_key(*k)) {
        return Ok(None);
    }
    let mut pm = serde_yaml::Mapping::new();
    for k in NODE_VALUE_KEYS {
        if let Some(v) = map.get(*k) {
            pm.insert(serde_yaml::Value::String((*k).to_string()), v.clone());
        }
    }
    if let Some(v) = map.get("severity") {
        pm.insert(serde_yaml::Value::String("severity".into()), v.clone());
    }
    if let Some(v) = map.get("message") {
        pm.insert(serde_yaml::Value::String("message".into()), v.clone());
    }
    let mut prop = parse_property_body(id, 0, String::new(), String::new(), &pm, depth)?;
    prop.path.clear();
    Ok(Some(prop))
}

/// `targetSubjectsOf` is one predicate, on a top-level shape, instead of `targetClass`.
fn subjects_of_target(
    id: &str,
    map: &serde_yaml::Mapping,
    depth: usize,
) -> Result<Option<String>, ShapeError> {
    let Some(v) = map.get("targetSubjectsOf") else {
        return Ok(None);
    };
    let malformed = |what: &str| ShapeError::Malformed {
        shape: id.to_string(),
        what: what.into(),
    };
    if depth > 0 {
        return Err(malformed("`targetSubjectsOf` on a nested node shape"));
    }
    if map.contains_key("targetClass") {
        return Err(malformed("both `targetClass` and `targetSubjectsOf`"));
    }
    match v.as_str() {
        Some(p) => Ok(Some(expand(p))),
        None => Err(malformed("`targetSubjectsOf` is not a predicate name")),
    }
}

/// `sh:qualifiedValueShape` with its counts (SHACL §4.7.3).
#[derive(Debug, Clone)]
pub struct Qualified {
    pub shape: Box<NodeShape>,
    pub min: Option<usize>,
    pub max: Option<usize>,
}

impl Qualified {
    /// Does `self` demand everything `other` does: the same inner constraints and counts no looser?
    #[must_use]
    pub fn at_least_as_strict_as(&self, other: &Qualified) -> bool {
        turtle_node(&self.shape, "_:q", &mut TurtleDedup::default())
            == turtle_node(&other.shape, "_:q", &mut TurtleDedup::default())
            && other.min.is_none_or(|a| self.min.is_some_and(|b| b >= a))
            && other.max.is_none_or(|a| self.max.is_some_and(|b| b <= a))
    }
}

fn parse_qualified(
    shape: &str,
    pm: &serde_yaml::Mapping,
    depth: usize,
) -> Result<Option<Qualified>, ShapeError> {
    let count = |key: &str| match pm.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| malformed_in(shape, format!("`{key}` is not a count"))),
    };
    let (min, max) = (count("qualifiedMinCount")?, count("qualifiedMaxCount")?);
    match (pm.get("qualifiedValueShape"), min.or(max)) {
        (None, None) => Ok(None),
        (Some(v), Some(_)) => Ok(Some(Qualified {
            shape: Box::new(parse_branch(format!("{shape}/qualified"), v, depth)?),
            min,
            max,
        })),
        _ => Err(malformed_in(
            shape,
            "`qualifiedValueShape` and a qualified count go together".into(),
        )),
    }
}

/// Validate each value node against `sh:qualifiedValueShape`. Literals have no outgoing triples
/// (so `objects_of` and `predicates_of_term` return empty for them); IRIs and blank nodes are
/// evaluated against their properties in `graph`.
fn check_qualified(
    graph: &Graph,
    p: &PropertyShape,
    values: &[&Term],
    push: &mut impl FnMut(Severity, Option<&str>, &'static str, String),
) {
    let Some(q) = &p.qualified else {
        return;
    };
    let n = values
        .iter()
        .filter(|v| {
            let mut results = Vec::new();
            validate_focus(graph, &q.shape, v, &mut results);
            results.is_empty()
        })
        .count();
    let mut report = |component: &'static str, bound: usize| {
        let message = format!(
            "{n} value(s) of {} conform, {component} is {bound}",
            short(&p.path)
        );
        push(p.severity, Some(&p.path), component, message);
    };
    if let Some(min) = q.min.filter(|min| n < *min) {
        report("qualifiedMinCount", min);
    }
    if let Some(max) = q.max.filter(|max| n > *max) {
        report("qualifiedMaxCount", max);
    }
}

fn logic_has_constraints(l: &Logic) -> bool {
    !l.and.is_empty()
        || !l.or.is_empty()
        || !l.xone.is_empty()
        || !l.not.is_empty()
        || !l.node.is_empty()
        || !l.disjoint.is_empty()
}

/// Can this property ever produce a result? A bare `path`, or `minCount: 0`, never does.
fn constrains(p: &PropertyShape) -> bool {
    p.min_count.is_some_and(|n| n > 0)
        || p.max_count.is_some()
        || p.datatype.is_some()
        || p.class.is_some()
        || p.node_kind.is_some()
        || p.r#in.is_some()
        || p.pattern.is_some()
        || p.min_length.is_some()
        || p.max_length.is_some()
        || p.node.is_some()
        || p.less_than.is_some()
        || p.less_than_or_equals.is_some()
        || p.equals.is_some()
        || p.has_value.is_some()
        || p.qualified.is_some()
        || p.min_inclusive.is_some()
        || p.max_inclusive.is_some()
        || p.min_exclusive.is_some()
        || p.max_exclusive.is_some()
        || p.resolves.is_some()
        || logic_has_constraints(&p.logic)
}

/// One `or` branch or the `not` shape: constraints on the focus node itself, with no target of its own.
/// It must constrain something, and it holds no `resolves` (the extractor does not look inside a branch).
fn parse_branch(id: String, v: &serde_yaml::Value, depth: usize) -> Result<NodeShape, ShapeError> {
    let malformed = |what: &str| ShapeError::Malformed {
        shape: id.clone(),
        what: what.into(),
    };
    let map = v
        .as_mapping()
        .ok_or_else(|| malformed("a branch is not a mapping"))?;
    if depth >= crate::ontology::shacl_core_eval::DEFAULT_MAX_DEPTH {
        return Err(malformed("nested shape depth limit exceeded"));
    }
    if map.contains_key("targetClass") {
        return Err(malformed("a branch has no target of its own"));
    }
    let branch = parse_node_shape(&id, map, None, depth + 1)?;
    let has_logic = !branch.or.is_empty()
        || branch.not.is_some()
        || !branch.logic.and.is_empty()
        || !branch.logic.or.is_empty()
        || !branch.logic.xone.is_empty()
        || !branch.logic.not.is_empty()
        || !branch.logic.node.is_empty();
    if !branch.closed && !has_logic && !branch.properties.iter().any(constrains) {
        return Err(malformed("a branch with no constraint"));
    }
    if branch.properties.iter().any(|p| p.resolves.is_some()) {
        return Err(malformed("`resolves` inside a branch is never checked"));
    }
    Ok(branch)
}

fn parse_or(
    id: &str,
    map: &serde_yaml::Mapping,
    depth: usize,
) -> Result<Vec<NodeShape>, ShapeError> {
    let Some(v) = map.get("or") else {
        return Ok(Vec::new());
    };
    match v.as_sequence() {
        Some(list) if !list.is_empty() => list
            .iter()
            .enumerate()
            .map(|(i, b)| parse_branch(format!("{id}/or/{i}"), b, depth))
            .collect(),
        _ => Err(ShapeError::Malformed {
            shape: id.to_string(),
            what: "`or` is not a non-empty list".into(),
        }),
    }
}

/// SHACL §4.6: `sh:not` fails when its shape conforms; `sh:or` fails when no branch does. A branch conforms
/// only with no result at all, warnings included.
fn check_logic(graph: &Graph, shape: &NodeShape, focus: &Term, out: &mut Vec<ValidationResult>) {
    let eval_branch = |branch: &NodeShape| {
        let mut results = Vec::new();
        validate_focus(graph, branch, focus, &mut results);
        results
    };
    let focus_str = focus_label(focus);
    let severity = shape.logic.severity.unwrap_or(Severity::Violation);
    let mut push = |component: &'static str, message: &str, details: Vec<String>| {
        out.push(ValidationResult {
            severity,
            focus: focus_str.clone(),
            shape: shape.id.clone(),
            path: None,
            component,
            message: message.to_string(),
            details,
        });
    };
    if !shape.or.is_empty() {
        let mut details = Vec::new();
        let mut any_conforms = false;
        for (idx, branch) in shape.or.iter().enumerate() {
            let branch_results = eval_branch(branch);
            if branch_results.is_empty() {
                any_conforms = true;
                break;
            }
            let branch_no = idx + 1;
            for r in branch_results {
                details.push(format!("branch {branch_no}: {}", r.message));
            }
        }
        if !any_conforms {
            push("or", "no `or` branch conforms", details);
        }
    }
    if shape
        .not
        .as_deref()
        .is_some_and(|b| eval_branch(b).is_empty())
    {
        push("not", "the `not` shape conforms", Vec::new());
    }
}

/// `allowEmpty` is a reason string on a TOP-LEVEL shape; a nested `node` shape has no focus set of its own.
fn allow_empty_of(
    id: &str,
    map: &serde_yaml::Mapping,
    depth: usize,
) -> Result<Option<String>, ShapeError> {
    let Some(v) = map.get("allowEmpty") else {
        return Ok(None);
    };
    let malformed = |what: &str| ShapeError::Malformed {
        shape: id.to_string(),
        what: what.into(),
    };
    if depth > 0 {
        return Err(malformed("`allowEmpty` on a nested node shape"));
    }
    match v.as_str().map(str::trim) {
        Some(reason) if !reason.is_empty() => Ok(Some(reason.to_string())),
        _ => Err(malformed("`allowEmpty` must be a non-empty reason string")),
    }
}

fn parse_property(
    shape: &str,
    prop_idx: usize,
    pm: &serde_yaml::Mapping,
    depth: usize,
) -> Result<PropertyShape, ShapeError> {
    check_property_keys(shape, pm)?;
    let (label, path) = parse_path(shape, pm)?;
    parse_property_body(shape, prop_idx, label, path, pm, depth)
}

fn parse_property_logic(
    shape: &str,
    prop_idx: usize,
    label: &str,
    pm: &serde_yaml::Mapping,
    depth: usize,
) -> Result<Logic, ShapeError> {
    let safe_label: String = label
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let branch_stem = format!("{shape}/prop/{prop_idx}/{safe_label}");
    let not = match pm.get("not") {
        None => Vec::new(),
        Some(v) => vec![parse_branch(format!("{branch_stem}/not"), v, depth)?],
    };
    let disjoint = match pm.get("disjoint") {
        None => Vec::new(),
        Some(v) => match v.as_str() {
            Some(p) => vec![expand(p)],
            None => {
                return Err(malformed_in(
                    shape,
                    "`disjoint` is not a predicate name".into(),
                ))
            }
        },
    };
    let message = match pm.get("message") {
        None => None,
        Some(v) => Some(
            v.as_str()
                .ok_or_else(|| malformed_in(shape, "`message` is not a string".into()))?
                .to_string(),
        ),
    };
    Ok(Logic {
        and: parse_branch_list(&branch_stem, pm, "and", depth)?,
        or: parse_branch_list(&branch_stem, pm, "or", depth)?,
        xone: parse_branch_list(&branch_stem, pm, "xone", depth)?,
        not,
        node: Vec::new(),
        disjoint,
        severity: None,
        message,
        strict: false,
    })
}

fn parse_property_body(
    shape: &str,
    prop_idx: usize,
    label: String,
    path: String,
    pm: &serde_yaml::Mapping,
    depth: usize,
) -> Result<PropertyShape, ShapeError> {
    let malformed = |what: String| ShapeError::Malformed {
        shape: shape.to_string(),
        what,
    };
    let count = |k: &str| -> Result<Option<usize>, ShapeError> {
        match pm.get(k) {
            None => Ok(None),
            Some(v) => v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .map(Some)
                .ok_or_else(|| malformed(format!("`{k}` is not a non-negative integer"))),
        }
    };
    let iri_opt = |k: &str| pm.get(k).and_then(serde_yaml::Value::as_str).map(expand);
    let node_kind = parse_node_kind(
        shape,
        pm.get("nodeKind").and_then(serde_yaml::Value::as_str),
    )?;
    // `sh:in` is TERM equality (SHACL §4.5.1), and a term carries its datatype. The YAML scalar's own type is
    // what gives it one: `in: [true]` is `"true"^^xsd:boolean`, `in: [1]` is `xsd:integer`, `in: [a, b]` is
    // `xsd:string`. This used to collapse every entry to its lexical form and compare strings, so a shape
    // `in: ["true"]` accepted `"true"^^xsd:boolean` — which the pinned oracle refuses, and which `make oracle`
    // caught on this row's own shapes (490 results of difference on the real corpus). An entry that expands to
    // an IRI still matches an IRI value, because a `sh:in` over `nodeKind: IRI` is a list of IRIs.
    let r#in = parse_in(shape, pm)?;
    let pattern = parse_pattern(shape, pm)?;
    let node = parse_nested_node(shape, &label, pm, depth)?;
    let severity = parse_severity(
        shape,
        pm.get("severity").and_then(serde_yaml::Value::as_str),
    )?;
    let logic = parse_property_logic(shape, prop_idx, &label, pm, depth)?;
    Ok(PropertyShape {
        path: path.clone(),
        min_count: count("minCount")?,
        max_count: count("maxCount")?,
        datatype: iri_opt("datatype"),
        class: iri_opt("class"),
        node_kind,
        r#in,
        pattern,
        min_length: count("minLength")?,
        max_length: count("maxLength")?,
        node,
        less_than: iri_opt("lessThan"),
        less_than_or_equals: iri_opt("lessThanOrEquals"),
        equals: parse_equals(shape, pm)?,
        has_value: parse_has_value(shape, pm)?,
        flags: parse_flags(shape, pm)?,
        qualified: parse_qualified(shape, pm, depth)?,
        min_inclusive: numeric_bound(shape, pm, "minInclusive")?,
        max_inclusive: numeric_bound(shape, pm, "maxInclusive")?,
        min_exclusive: numeric_bound(shape, pm, "minExclusive")?,
        max_exclusive: numeric_bound(shape, pm, "maxExclusive")?,
        resolves: match pm.get("resolves") {
            None => None,
            Some(v) => Some(
                v.as_str()
                    .ok_or_else(|| malformed("`resolves` is not a string".into()))?
                    .to_string(),
            ),
        },
        severity,
        logic,
    })
}

/// A range facet's bound. The ONLY way to give an integer bound beyond `u64`/`i64` exactly is the typed form
/// `{integer: "<digits>"}` (or `{decimal: "<digits.digits>"}`). A bare YAML number is exact for `i64`/`u64`;
/// beyond that `serde_yaml` yields an `f64` (or fails the file's parse), so it is compared as `xsd:double` with
/// f64 precision. No text rewrite is applied to contract files. A finite YAML number, as a literal term (`5` is `xsd:integer`, `2.5` and `1e3` are
/// `xsd:double`). A string, boolean, list, null, `.nan` or `.inf` is malformed — a bound nothing can be compared
/// to would make the facet reject (or accept) every value without saying why.
fn numeric_bound(
    shape: &str,
    pm: &serde_yaml::Mapping,
    key: &str,
) -> Result<Option<Term>, ShapeError> {
    let Some(v) = pm.get(key) else {
        return Ok(None);
    };
    let bound = match v {
        serde_yaml::Value::Number(n) if n.is_f64() => n
            .as_f64()
            .filter(|f| f.is_finite())
            .map(|f| (f.to_string(), "double")),
        serde_yaml::Value::Number(n) => Some((n.to_string(), "integer")),
        // The exact form: `{integer: "<digits>"}` or `{decimal: "<digits.digits>"}`, any width.
        serde_yaml::Value::Mapping(m) if m.len() == 1 => m.iter().next().and_then(|(k, val)| {
            let (local, text) = (k.as_str()?, val.as_str()?);
            let text = text.trim();
            (matches!(local, "integer" | "decimal")
                && well_formed(text, &format!("{XSD_NS}{local}")))
            .then(|| (text.to_string(), local))
        }),
        _ => None,
    };
    bound
        .map(|(value, local)| Some(Term::typed(value, format!("{XSD_NS}{local}"))))
        .ok_or_else(|| malformed_in(shape, format!("`{key}` is not a finite number")))
}

fn malformed_in(shape: &str, what: String) -> ShapeError {
    ShapeError::Malformed {
        shape: shape.to_string(),
        what,
    }
}

/// A property mapping may carry only the keys of the SHACL Core dialect.
fn check_property_keys(shape: &str, pm: &serde_yaml::Mapping) -> Result<(), ShapeError> {
    for key in pm.keys() {
        let k = key.as_str().unwrap_or("?");
        if !PROPERTY_KEYS.contains(&k) {
            return Err(malformed_in(shape, format!("unknown property key `{k}`")));
        }
    }
    Ok(())
}

/// `path`: a single predicate, a `/` sequence shorthand, or a list of two or more predicates
/// (a SHACL sequence path, §2.3.1.2). Returns the label that names nested shapes, and the expanded
/// predicates joined by a space, which no IRI contains.
fn parse_path(shape: &str, pm: &serde_yaml::Mapping) -> Result<(String, String), ShapeError> {
    let steps: Vec<&str> = match pm.get("path") {
        Some(serde_yaml::Value::String(one)) if !one.starts_with("http") && one.contains('/') => {
            one.split('/').collect()
        }
        Some(serde_yaml::Value::String(one)) => vec![one],
        Some(serde_yaml::Value::Sequence(list)) if list.len() > 1 => list
            .iter()
            .map(|v| v.as_str())
            .collect::<Option<_>>()
            .ok_or_else(|| malformed_in(shape, "a `path` step is not a name".into()))?,
        Some(serde_yaml::Value::Sequence(_)) => {
            return Err(malformed_in(
                shape,
                "a sequence `path` has two or more steps".into(),
            ))
        }
        _ => return Err(malformed_in(shape, "a property has no `path`".into())),
    };
    for path in &steps {
        if path.is_empty()
            || path.contains(char::is_whitespace)
            || (path.contains(['|', '^', '*', '+']) && !path.starts_with("http"))
        {
            return Err(malformed_in(
                shape,
                format!("invalid path `{path}` (expected predicate IRI or sequence)"),
            ));
        }
    }
    if steps.len() > 1 && pm.get("resolves").is_some() {
        return Err(malformed_in(
            shape,
            "`resolves` on a sequence path is never checked".into(),
        ));
    }
    let expanded: Vec<String> = steps.iter().map(|s| expand(s)).collect();
    Ok((steps.join(" "), expanded.join(" ")))
}

/// The terms a path reaches from `focus`. An empty path targets `focus` itself (NodeShape-level
/// constraints). A sequence path reaches a set: one term by two routes counts once.
fn path_values<'g>(graph: &'g Graph, focus: &'g Term, path: &str) -> Vec<&'g Term> {
    if path.is_empty() {
        return vec![focus];
    }
    let mut steps = path.split(' ');
    let first = steps.next().unwrap_or(path);
    let mut values = graph.objects_of(focus, first);
    for step in steps {
        let next: BTreeSet<&Term> = values
            .iter()
            .filter(|v| !matches!(v, Term::Literal { .. }))
            .flat_map(|node| graph.objects_of(node, step))
            .collect();
        values = next.into_iter().collect();
    }
    values
}

fn parse_equals(shape: &str, pm: &serde_yaml::Mapping) -> Result<Option<String>, ShapeError> {
    match pm.get("equals") {
        None => Ok(None),
        Some(v) => match v.as_str() {
            Some(p) => Ok(Some(expand(p))),
            None => Err(malformed_in(
                shape,
                "`equals` is not a predicate name".into(),
            )),
        },
    }
}

fn parse_has_value(shape: &str, pm: &serde_yaml::Mapping) -> Result<Option<InEntry>, ShapeError> {
    use serde_yaml::Value::{Bool, Number, String};
    match pm.get("hasValue") {
        None => Ok(None),
        Some(v @ (String(_) | Number(_) | Bool(_))) => Ok(Some(in_entry(v))),
        Some(_) => Err(malformed_in(shape, "`hasValue` is not a scalar".into())),
    }
}

// `sh:in` is TERM equality (SHACL §4.5.1), and a term carries its datatype. The YAML scalar's own type is
// what gives it one: `in: [true]` is `"true"^^xsd:boolean`, `in: [1]` is `xsd:integer`, `in: [a, b]` is
// `xsd:string`. This used to collapse every entry to its lexical form and compare strings, so a shape
// `in: ["true"]` accepted `"true"^^xsd:boolean` — which the pinned oracle refuses, and which `make oracle`
// caught on this row's own shapes (490 results of difference on the real corpus). An entry that expands to
// an IRI still matches an IRI value, because a `sh:in` over `nodeKind: IRI` is a list of IRIs.
fn parse_in(shape: &str, pm: &serde_yaml::Mapping) -> Result<Option<Vec<InEntry>>, ShapeError> {
    let Some(v) = pm.get("in") else {
        return Ok(None);
    };
    let seq = v
        .as_sequence()
        .ok_or_else(|| malformed_in(shape, "`in` is not a list".into()))?;
    Ok(Some(seq.iter().map(in_entry).collect()))
}

fn in_entry(x: &serde_yaml::Value) -> InEntry {
    match x {
        serde_yaml::Value::String(s) => InEntry {
            lexical: s.clone(),
            datatype: XSD_STRING_IRI.to_string(),
            lang: None,
        },
        serde_yaml::Value::Number(n) => InEntry {
            lexical: n.to_string(),
            datatype: if n.is_f64() {
                format!("{XSD_NS}double")
            } else {
                format!("{XSD_NS}integer")
            },
            lang: None,
        },
        serde_yaml::Value::Bool(b) => InEntry {
            lexical: b.to_string(),
            datatype: format!("{XSD_NS}boolean"),
            lang: None,
        },
        _ => InEntry {
            lexical: String::new(),
            datatype: XSD_STRING_IRI.to_string(),
            lang: None,
        },
    }
}

/// `sh:flags` (SHACL §4.4.3): `i`, `s` and `m`, which mean the same in XPath and here. `x` and `q` do not.
fn parse_flags(shape: &str, pm: &serde_yaml::Mapping) -> Result<Option<String>, ShapeError> {
    let Some(v) = pm.get("flags") else {
        return Ok(None);
    };
    match v.as_str() {
        Some(f)
            if pm.get("pattern").is_some_and(serde_yaml::Value::is_string)
                && f.chars().all(|c| "ism".contains(c)) =>
        {
            Ok(Some(f.to_string()))
        }
        _ => Err(malformed_in(
            shape,
            "`flags` is only `i`, `s` and `m`, beside a `pattern`".into(),
        )),
    }
}

fn parse_pattern(
    shape: &str,
    pm: &serde_yaml::Mapping,
) -> Result<Option<(String, regex::Regex)>, ShapeError> {
    let Some(p) = pm.get("pattern").and_then(serde_yaml::Value::as_str) else {
        return Ok(None);
    };
    let flags = parse_flags(shape, pm)?.unwrap_or_default();
    let re = regex::RegexBuilder::new(p)
        .case_insensitive(flags.contains('i'))
        .dot_matches_new_line(flags.contains('s'))
        .multi_line(flags.contains('m'))
        .build()
        .map_err(|e| malformed_in(shape, format!("`pattern` does not compile: {e}")))?;
    Ok(Some((p.to_string(), re)))
}

/// The nested shape's name for a path label. The steps of a sequence are joined by `.`, which no single step
/// yields, so `[a, name]` and `name` never name the same shape (#5501). Each step keeps what follows its last
/// `:`, `/` or `#`, in IRI-safe characters.
fn path_local(path: &str) -> String {
    let local = |step: &str| -> String {
        let tail = step.rsplit([':', '/', '#']).next().unwrap_or(step);
        tail.chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    };
    path.split(' ').map(local).collect::<Vec<_>>().join(".")
}

/// `node`: nested shape up to [`crate::ontology::shacl_core_eval::DEFAULT_MAX_DEPTH`].
/// Named `<shape>/node/<path local>`.
fn parse_nested_node(
    shape: &str,
    path: &str,
    pm: &serde_yaml::Mapping,
    depth: usize,
) -> Result<Option<Box<NodeShape>>, ShapeError> {
    match pm.get("node") {
        None => Ok(None),
        Some(_) if depth >= crate::ontology::shacl_core_eval::DEFAULT_MAX_DEPTH => Err(
            malformed_in(shape, "node nesting depth limit exceeded".into()),
        ),
        Some(v) => {
            let nm = v
                .as_mapping()
                .ok_or_else(|| malformed_in(shape, "`node` is not a mapping".into()))?;
            Ok(Some(Box::new(parse_node_shape(
                &format!("{shape}/node/{}", path_local(path)),
                nm,
                None,
                depth + 1,
            )?)))
        }
    }
}

/// `nodeKind`: all six W3C SHACL 1.0 `sh:NodeKind` values (with or without `sh:` prefix).
fn parse_node_kind(shape: &str, v: Option<&str>) -> Result<Option<NodeKind>, ShapeError> {
    match v {
        None => Ok(None),
        Some("IRI" | "sh:IRI") => Ok(Some(NodeKind::Iri)),
        Some("Literal" | "sh:Literal") => Ok(Some(NodeKind::Literal)),
        Some("BlankNode" | "sh:BlankNode") => Ok(Some(NodeKind::BlankNode)),
        Some("BlankNodeOrIRI" | "sh:BlankNodeOrIRI") => Ok(Some(NodeKind::BlankNodeOrIri)),
        Some("BlankNodeOrLiteral" | "sh:BlankNodeOrLiteral") => {
            Ok(Some(NodeKind::BlankNodeOrLiteral))
        }
        Some("IRIOrLiteral" | "sh:IRIOrLiteral") => Ok(Some(NodeKind::IriOrLiteral)),
        Some(other) => Err(malformed_in(shape, format!("unknown nodeKind `{other}`"))),
    }
}

/// `severity`: all three W3C SHACL 1.0 `sh:Severity` values (`Violation`, `Warning`, `Info`).
fn parse_severity(shape: &str, v: Option<&str>) -> Result<Severity, ShapeError> {
    match v {
        None | Some("violation" | "Violation" | "sh:Violation") => Ok(Severity::Violation),
        Some("warning" | "Warning" | "sh:Warning") => Ok(Severity::Warning),
        Some("info" | "Info" | "sh:Info") => Ok(Severity::Info),
        Some(other) => Err(malformed_in(shape, format!("unknown severity `{other}`"))),
    }
}

/// `rdfs:subClassOf`.
pub const RDFS_SUBCLASS_OF: &str = "http://www.w3.org/2000/01/rdf-schema#subClassOf";

/// Display form of a focus node in [`ValidationResult::focus`]: bare IRI for IRIs, `_:b<id>` for blanks.
fn focus_label(focus: &Term) -> String {
    match focus {
        Term::Iri(i) => i.clone(),
        Term::Blank(id) => format!("_:b{id}"),
        Term::Literal { .. } => focus.to_string(),
    }
}

/// The SHACL instance relation for any term (IRI or blank node): `node rdf:type T` for some `T` that is
/// `class` or an `rdfs:subClassOf`-ancestor of it (SHACL §2.1.1, the W3C `class-001` cases). Literals are
/// never SHACL instances.
#[must_use]
pub fn is_instance_term(graph: &Graph, node: &Term, class: &str) -> bool {
    if matches!(node, Term::Literal { .. }) {
        return false;
    }
    let target = Term::Iri(class.to_string());
    graph
        .objects_of(node, RDF_TYPE)
        .iter()
        .any(|t| **t == target || is_subclass_of(graph, t, &target))
}

/// The SHACL instance relation for an IRI node: `node rdf:type T` for some `T` that is `class` or an
/// `rdfs:subClassOf`-ancestor of it (SHACL §2.1.1, the W3C `class-001` cases). A graph without `subClassOf`
/// triples — every graph the extractors emit today — reduces to a direct `rdf:type` test.
#[must_use]
pub fn is_instance(graph: &Graph, node: &str, class: &str) -> bool {
    is_instance_term(graph, &Term::Iri(node.to_string()), class)
}

/// `sub rdfs:subClassOf* class`, cycle-safe (supports both IRI and blank-node intermediate classes).
fn is_subclass_of(graph: &Graph, sub: &Term, class: &Term) -> bool {
    if matches!(sub, Term::Literal { .. }) {
        return false;
    }
    let mut seen: BTreeSet<&Term> = BTreeSet::new();
    let mut stack: Vec<&Term> = vec![sub];
    while let Some(c) = stack.pop() {
        if !seen.insert(c) {
            continue;
        }
        for sup in graph.objects_of(c, RDFS_SUBCLASS_OF) {
            if sup == class {
                return true;
            }
            if !matches!(sup, Term::Literal { .. }) {
                stack.push(sup);
            }
        }
    }
    false
}

/// The focus nodes of a class: its instances under [`is_instance_term`] (subclass instances included,
/// both IRIs and blank nodes), in canonical term order.
/// One pass: the classes at or below `class` (the inverse `subClassOf` closure), then every `rdf:type` triple
/// whose object is one of them.
#[must_use]
pub fn instances_closed(graph: &Graph, class: &str) -> Vec<Term> {
    let mut subs: BTreeMap<&Term, Vec<&Term>> = BTreeMap::new();
    for t in graph.iter() {
        if t.predicate == RDFS_SUBCLASS_OF && !matches!(t.object, Term::Literal { .. }) {
            subs.entry(&t.object).or_default().push(&t.subject);
        }
    }
    let root = Term::Iri(class.to_string());
    let mut at_or_below: BTreeSet<&Term> = BTreeSet::new();
    let mut stack: Vec<&Term> = vec![&root];
    while let Some(c) = stack.pop() {
        if !at_or_below.insert(c) {
            continue;
        }
        if let Some(children) = subs.get(c) {
            stack.extend(children.iter().copied());
        }
    }
    let out: BTreeSet<Term> = graph
        .iter()
        .filter(|t| t.predicate == RDF_TYPE && at_or_below.contains(&t.object))
        .map(|t| t.subject.clone())
        .collect();
    out.into_iter().collect()
}

/// A shape's focus nodes: the subjects of its `targetSubjectsOf` predicate, else its target class's instances
/// (both IRIs and blank nodes, in canonical term order).
#[must_use]
pub fn focus_nodes(graph: &Graph, shape: &NodeShape) -> Vec<Term> {
    let Some(predicate) = &shape.target_subjects_of else {
        return instances_closed(graph, &shape.target_class);
    };
    let subjects: BTreeSet<Term> = graph
        .iter()
        .filter(|t| t.predicate == *predicate)
        .map(|t| t.subject.clone())
        .collect();
    subjects.into_iter().collect()
}

/// Validate `graph` against `shapes`, each over its own [`focus_nodes`].
#[must_use]
pub fn validate(graph: &Graph, shapes: &[NodeShape]) -> Report {
    let mut report = Report::default();
    let mut focus_seen: BTreeSet<Term> = BTreeSet::new();
    for shape in shapes {
        for focus in focus_nodes(graph, shape) {
            focus_seen.insert(focus.clone());
            validate_focus(graph, shape, &focus, &mut report.results);
        }
    }
    report.focus_nodes_n = focus_seen.len();
    report.results.sort();
    report.results.dedup();
    report
}

/// Where the checks of one shape on one focus node put their results.
fn sink<'a>(
    out: &'a mut Vec<ValidationResult>,
    shape: &'a str,
    focus: &'a str,
) -> impl FnMut(Severity, Option<&str>, &'static str, String) + 'a {
    move |severity, path, component, message| {
        out.push(ValidationResult {
            severity,
            focus: focus.to_string(),
            shape: shape.to_string(),
            path: path.map(String::from),
            component,
            message,
            details: Vec::new(),
        });
    }
}

pub(crate) fn validate_focus(
    graph: &Graph,
    shape: &NodeShape,
    focus: &Term,
    out: &mut Vec<ValidationResult>,
) {
    let focus_str = focus_label(focus);
    for p in &shape.properties {
        let start = out.len();
        check_property(graph, focus, p, &mut sink(out, &shape.id, &focus_str));
        relabel(&mut out[start..], p.logic.message.as_deref());
    }
    let start = out.len();
    let severity = shape.logic.severity.unwrap_or(Severity::Violation);
    let mut push = sink(out, &shape.id, &focus_str);
    if shape.closed {
        check_closed(graph, shape, focus, &mut push);
    }
    for (component, what) in shape.logic.failed(graph, focus) {
        push(severity, None, component, what.to_string());
    }
    drop(push);
    check_logic(graph, shape, focus, out);
    relabel(&mut out[start..], shape.logic.message.as_deref());
}

/// Every check of one property shape on one focus node.
fn prop_path(p: &PropertyShape) -> Option<&str> {
    (!p.path.is_empty()).then_some(p.path.as_str())
}

fn check_property(
    graph: &Graph,
    focus: &Term,
    p: &PropertyShape,
    push: &mut impl FnMut(Severity, Option<&str>, &'static str, String),
) {
    let values = path_values(graph, focus, &p.path);
    check_counts(p, &values, push);
    for v in &values {
        check_value(graph, p, v, push);
        for (component, what) in p.logic.failed(graph, v) {
            let message = format!("{}: {} {what}", short(&p.path), term_short(v));
            push(p.severity, prop_path(p), component, message);
        }
    }
    check_pairs(graph, focus, p, &values, push);
    check_equals(graph, focus, p, &values, push);
    check_disjoint(graph, focus, p, &values, push);
    check_has_value(p, &values, push);
    check_qualified(graph, p, &values, push);
}

/// `sh:disjoint` (SHACL §4.5.2): one result per value that is also an object of the other predicate.
fn check_disjoint(
    graph: &Graph,
    focus: &Term,
    p: &PropertyShape,
    values: &[&Term],
    push: &mut impl FnMut(Severity, Option<&str>, &'static str, String),
) {
    for other in &p.logic.disjoint {
        let others = graph.objects_of(focus, other);
        for v in values.iter().filter(|v| others.contains(v)) {
            let message = format!(
                "{}: {} is also a value of {}",
                short(&p.path),
                term_short(v),
                short(other)
            );
            push(p.severity, prop_path(p), "disjoint", message);
        }
    }
}

/// `sh:minCount` / `sh:maxCount` on one property of one focus node.
fn check_counts(
    p: &PropertyShape,
    values: &[&Term],
    push: &mut impl FnMut(Severity, Option<&str>, &'static str, String),
) {
    if let Some(min) = p.min_count {
        if values.len() < min {
            push(
                p.severity,
                Some(&p.path),
                "minCount",
                format!(
                    "has {} value(s) of {}, minCount is {min}",
                    values.len(),
                    short(&p.path)
                ),
            );
        }
    }
    if let Some(max) = p.max_count {
        if values.len() > max {
            // name the values (up to five): a `maxCount 0` on a materialized edge — `missingGreenHost`,
            // `receiptHexMismatch` (ONT-4c1) — is only actionable when the message says WHICH host, WHICH file
            let named: Vec<String> = values
                .iter()
                .take(5)
                .map(|v| match v {
                    Term::Blank(id) => format!("_:b{id}"),
                    Term::Iri(i) => short(i),
                    Term::Literal { value, .. } => value.clone(),
                })
                .collect();
            push(
                p.severity,
                Some(&p.path),
                "maxCount",
                format!(
                    "has {} value(s) of {}, maxCount is {max}: {}",
                    values.len(),
                    short(&p.path),
                    named.join(", ")
                ),
            );
        }
    }
}

/// `sh:minInclusive` / `maxInclusive` / `minExclusive` / `maxExclusive` (SHACL §4.4) on one value. A value SPARQL
/// cannot order against the bound (a string, an IRI, an ill-formed number) is NOT in range, so it is a result.
fn check_range(
    p: &PropertyShape,
    v: &Term,
    push: &mut impl FnMut(Severity, Option<&str>, &'static str, String),
) {
    use std::cmp::Ordering::{Equal, Greater, Less};
    let facets: [(&Option<Term>, &'static str, &str, &[std::cmp::Ordering]); 4] = [
        (&p.min_inclusive, "minInclusive", ">=", &[Greater, Equal]),
        (&p.max_inclusive, "maxInclusive", "<=", &[Less, Equal]),
        (&p.min_exclusive, "minExclusive", ">", &[Greater]),
        (&p.max_exclusive, "maxExclusive", "<", &[Less]),
    ];
    for (bound, component, op, allowed) in facets {
        let Some(bound) = bound else { continue };
        let in_range = compare_as(p.logic.strict, v, bound).is_some_and(|o| allowed.contains(&o));
        if !in_range {
            push(
                p.severity,
                prop_path(p),
                component,
                format!(
                    "{}: {} is not {op} {}",
                    short(&p.path),
                    term_short(v),
                    term_short(bound)
                ),
            );
        }
    }
}

/// `sh:lessThan` / `sh:lessThanOrEquals` (SHACL §4.5.3/§4.5.4) on one property of one focus node.
/// SHACL §4.5.1: one result per term that one side holds and the other lacks.
fn check_equals(
    graph: &Graph,
    focus: &Term,
    p: &PropertyShape,
    values: &[&Term],
    push: &mut impl FnMut(Severity, Option<&str>, &'static str, String),
) {
    let Some(other) = p.equals.as_deref() else {
        return;
    };
    let others = graph.objects_of(focus, other);
    let unmatched = values
        .iter()
        .filter(|v| !others.contains(v))
        .chain(others.iter().filter(|w| !values.contains(w)));
    for term in unmatched {
        push(
            p.severity,
            prop_path(p),
            "equals",
            format!(
                "{}: {} is not shared with {}",
                short(&p.path),
                term_short(term),
                short(other)
            ),
        );
    }
}

fn check_has_value(
    p: &PropertyShape,
    values: &[&Term],
    push: &mut impl FnMut(Severity, Option<&str>, &'static str, String),
) {
    let Some(wanted) = &p.has_value else {
        return;
    };
    let term = if p.logic.strict {
        wanted.strict_term()
    } else {
        wanted.term()
    };
    if !values.iter().any(|v| **v == term) {
        push(
            p.severity,
            prop_path(p),
            "hasValue",
            format!("{}: no value is {}", short(&p.path), wanted),
        );
    }
}

fn check_pairs(
    graph: &Graph,
    focus: &Term,
    p: &PropertyShape,
    values: &[&Term],
    push: &mut impl FnMut(Severity, Option<&str>, &'static str, String),
) {
    for (other, strict, component) in [
        (p.less_than.as_deref(), true, "lessThan"),
        (p.less_than_or_equals.as_deref(), false, "lessThanOrEquals"),
    ] {
        let Some(other) = other else { continue };
        // SHACL §4.5.3/§4.5.4: one result per (value, other value) PAIR that is not ordered — the W3C case
        // lessThan-002 expects four results from two values against two, so the pair is named in the message
        // (which also keeps the pairs distinct through `validate`'s dedup). A pair that SPARQL `<` cannot
        // compare (an IRI, a string against a number) is NOT ordered, so it is a result, never a skip.
        let others = graph.objects_of(focus, other);
        for v in values {
            for w in &others {
                let ordered = match compare_as(p.logic.strict, v, w) {
                    Some(std::cmp::Ordering::Less) => true,
                    Some(std::cmp::Ordering::Equal) => !strict,
                    _ => false,
                };
                if !ordered {
                    push(
                        p.severity,
                        prop_path(p),
                        component,
                        format!(
                            "{}: {} is not {} {} of {}",
                            short(&p.path),
                            term_short(v),
                            if strict { "<" } else { "<=" },
                            term_short(w),
                            short(other)
                        ),
                    );
                }
            }
        }
    }
}

/// `sh:closed`: every predicate the focus carries is declared, ignored, or `rdf:type`.
fn check_closed(
    graph: &Graph,
    shape: &NodeShape,
    focus: &Term,
    push: &mut impl FnMut(Severity, Option<&str>, &'static str, String),
) {
    let allowed: BTreeSet<&str> = shape
        .properties
        .iter()
        .filter(|p| !p.path.is_empty())
        .map(|p| p.path.as_str())
        .chain(shape.ignored_properties.iter().map(String::as_str))
        .chain((!shape.logic.strict).then_some(RDF_TYPE))
        .collect();
    let severity = shape.logic.severity.unwrap_or(Severity::Violation);
    for pred in graph.predicates_of_term(focus) {
        if !allowed.contains(pred) {
            push(
                severity,
                Some(pred),
                "closed",
                format!(
                    "carries {}, which the closed shape does not declare",
                    short(pred)
                ),
            );
        }
    }
}

fn check_value(
    graph: &Graph,
    p: &PropertyShape,
    v: &Term,
    push: &mut impl FnMut(Severity, Option<&str>, &'static str, String),
) {
    check_kind_and_type(graph, p, v, push);
    check_lexical(p, v, push);
    check_range(p, v, push);
    if let Some(inner) = &p.node {
        match v {
            Term::Iri(_) | Term::Blank(_) => {
                // One `sh:NodeConstraintComponent` result per VALUE that fails the nested shape, on the outer
                // path, with the nested findings as its detail (SHACL §4.6.2; W3C property/node-001, -002).
                let mut nested = Vec::new();
                validate_focus(graph, inner, v, &mut nested);
                let violations: Vec<String> = nested
                    .iter()
                    .filter(|r| r.severity == Severity::Violation)
                    .map(|r| r.message.clone())
                    .collect();
                if !violations.is_empty() {
                    push(
                        p.severity,
                        Some(&p.path),
                        "node",
                        format!(
                            "value {} fails the nested shape: {}",
                            focus_label(v),
                            violations.join("; ")
                        ),
                    );
                }
            }
            Term::Literal { .. } => push(
                p.severity,
                Some(&p.path),
                "node",
                format!("{v} is a literal; `node` needs an IRI or blank node"),
            ),
        }
    }
}

/// The XSD numeric datatypes SPARQL `<` compares by value, across types (`4 < 4.5` holds for an integer and a
/// decimal).
const NUMERIC_TYPES: &[&str] = &[
    "integer",
    "decimal",
    "double",
    "float",
    "long",
    "int",
    "short",
    "byte",
    "nonNegativeInteger",
    "nonPositiveInteger",
    "positiveInteger",
    "negativeInteger",
    "unsignedLong",
    "unsignedInt",
    "unsignedShort",
    "unsignedByte",
];

/// SPARQL `<` over two terms, as `sh:lessThan` uses it (SHACL §4.5.3): numbers by value across the numeric
/// types; strings, booleans, dates and dateTimes within their own type. `None` for every pair SPARQL cannot
/// order — an IRI, a type mismatch, an ill-formed number — which the caller treats as NOT ordered.
/// Dates and dateTimes compare by lexical form, so this is exact for the corpus's zone-less ISO forms and not for
/// two values in different time zones.
#[must_use]
pub fn compare_terms(a: &Term, b: &Term) -> Option<std::cmp::Ordering> {
    let (
        Term::Literal {
            value: av,
            datatype: ad,
            ..
        },
        Term::Literal {
            value: bv,
            datatype: bd,
            ..
        },
    ) = (a, b)
    else {
        return None;
    };
    let numeric = |d: &str| {
        d.strip_prefix(XSD_NS)
            .is_some_and(|local| NUMERIC_TYPES.contains(&local))
    };
    if numeric(ad) && numeric(bd) {
        let (av, bv) = (av.trim(), bv.trim());
        // An ill-formed lexical form for its own datatype cannot be ordered (SPARQL type error).
        if !well_formed(av, ad) || !well_formed(bv, bd) {
            return None;
        }
        // integer/decimal family on both sides: exact decimal comparison, no f64 rounding.
        if let (Some(x), Some(y)) = (exact_decimal(av, ad), exact_decimal(bv, bd)) {
            return Some(cmp_decimal(&x, &y));
        }
        // double/float on either side: compared as f64 (IEEE-754 is the datatype's own precision; an exact
        // integer or decimal beyond 2^53 compared with a double rounds to the double grid).
        let (x, y) = (xsd_f64(av)?, xsd_f64(bv)?);
        return x.partial_cmp(&y);
    }
    if ad != bd {
        return None;
    }
    match ad.strip_prefix(XSD_NS) {
        Some("string" | "date" | "dateTime") => Some(av.cmp(bv)),
        Some("boolean") => {
            let bool_of = |s: &str| match s {
                "true" | "1" => Some(true),
                "false" | "0" => Some(false),
                _ => None,
            };
            Some(bool_of(av)?.cmp(&bool_of(bv)?))
        }
        _ => None,
    }
}

/// `(negative, integer digits, fraction digits)` of an integer- or decimal-family literal, leading and trailing
/// zeros removed; `None` for `xsd:double` / `xsd:float` or a form that is not plain digits.
fn exact_decimal(value: &str, datatype: &str) -> Option<(bool, String, String)> {
    let local = datatype.strip_prefix(XSD_NS)?;
    if matches!(local, "double" | "float") {
        return None;
    }
    let (neg, rest) = match value.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, value.strip_prefix('+').unwrap_or(value)),
    };
    let (int, frac) = rest.split_once('.').unwrap_or((rest, ""));
    if !int.chars().chain(frac.chars()).all(|c| c.is_ascii_digit()) {
        return None;
    }
    let int = int.trim_start_matches('0').to_string();
    let frac = frac.trim_end_matches('0').to_string();
    let neg = neg && !(int.is_empty() && frac.is_empty());
    Some((neg, int, frac))
}

fn cmp_decimal(a: &(bool, String, String), b: &(bool, String, String)) -> std::cmp::Ordering {
    use std::cmp::Ordering::{Greater, Less};
    match (a.0, b.0) {
        (false, true) => return Greater,
        (true, false) => return Less,
        _ => {}
    }
    let mag =
        a.1.len()
            .cmp(&b.1.len())
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2));
    if a.0 {
        mag.reverse()
    } else {
        mag
    }
}

/// An XSD double/float lexical form as `f64` (`INF`, `-INF`, `NaN` included); an integer or decimal form parses
/// as usual. `NaN` orders against nothing.
fn xsd_f64(value: &str) -> Option<f64> {
    match value {
        "INF" | "+INF" => Some(f64::INFINITY),
        "-INF" => Some(f64::NEG_INFINITY),
        "NaN" => Some(f64::NAN),
        v => v.parse::<f64>().ok(),
    }
}

/// Digit-string judgement for the integer types with no 128-bit cap (`integer` and the four half-bounded
/// ones), so a literal of any width is never narrowed through an `i128` parse. `None` for a capped type.
fn unbounded_integer_well_formed(local: &str, value: &str) -> Option<bool> {
    if !matches!(
        local,
        "integer"
            | "nonNegativeInteger"
            | "positiveInteger"
            | "nonPositiveInteger"
            | "negativeInteger"
    ) {
        return None;
    }
    let (neg, d) = match value.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, value.strip_prefix('+').unwrap_or(value)),
    };
    if d.is_empty() || !d.chars().all(|c| c.is_ascii_digit()) {
        return Some(false);
    }
    let zero = d.chars().all(|c| c == '0');
    Some(match local {
        "nonNegativeInteger" => !neg || zero,
        "positiveInteger" => !neg && !zero,
        "nonPositiveInteger" => neg || zero,
        "negativeInteger" => neg && !zero,
        _ => true,
    })
}

/// Is `value` a well-formed lexical form of the XSD `datatype`? A literal typed `xsd:byte` with the lexical
/// form `300` (or `c`) is ill-formed and violates `sh:datatype` (SHACL §4.1.2; W3C `datatype-ill-formed`). The
/// types checked are the ones the corpus and the vendored cases use; any other datatype is taken as
/// well-formed, because refusing what is not understood would be a verdict about a value never measured.
#[must_use]
pub fn well_formed(value: &str, datatype: &str) -> bool {
    let Some(local) = datatype.strip_prefix(XSD_NS) else {
        return true;
    };
    if let Some((lo, hi)) = integer_range(local) {
        if let Some(ok) = unbounded_integer_well_formed(local, value) {
            return ok;
        }
        return value.parse::<i128>().is_ok_and(|n| n >= lo && n <= hi);
    }
    match local {
        "boolean" => matches!(value, "true" | "false" | "1" | "0"),
        "decimal" => is_decimal(value),
        "double" | "float" => {
            matches!(value, "INF" | "+INF" | "-INF" | "NaN")
                || (value
                    .chars()
                    .all(|c| c.is_ascii_digit() || "+-.eE".contains(c))
                    && value.parse::<f64>().is_ok())
        }
        "date" => is_date(value),
        "dateTime" => is_date_time(value),
        // "string", "anyURI", and every datatype outside the checked set.
        _ => true,
    }
}

/// The value range of each XSD integer type (`integer` itself is unbounded, so i128's).
fn integer_range(local: &str) -> Option<(i128, i128)> {
    Some(match local {
        "integer" => (i128::MIN, i128::MAX),
        "long" => (i128::from(i64::MIN), i128::from(i64::MAX)),
        "int" => (i128::from(i32::MIN), i128::from(i32::MAX)),
        "short" => (i128::from(i16::MIN), i128::from(i16::MAX)),
        "byte" => (i128::from(i8::MIN), i128::from(i8::MAX)),
        "nonNegativeInteger" => (0, i128::MAX),
        "positiveInteger" => (1, i128::MAX),
        "nonPositiveInteger" => (i128::MIN, 0),
        "negativeInteger" => (i128::MIN, -1),
        "unsignedLong" => (0, i128::from(u64::MAX)),
        "unsignedInt" => (0, i128::from(u32::MAX)),
        "unsignedShort" => (0, i128::from(u16::MAX)),
        "unsignedByte" => (0, i128::from(u8::MAX)),
        _ => return None,
    })
}

fn is_decimal(value: &str) -> bool {
    !value.is_empty()
        && value
            .strip_prefix(['+', '-'])
            .unwrap_or(value)
            .chars()
            .all(|c| c.is_ascii_digit() || c == '.')
        && value.chars().filter(|c| *c == '.').count() <= 1
        && value.chars().any(|c| c.is_ascii_digit())
}

fn is_date_time(value: &str) -> bool {
    value
        .split_once('T')
        .is_some_and(|(d, t)| is_date(d) && t.len() >= 8 && t.as_bytes()[2] == b':')
}

/// `YYYY-MM-DD` with an optional timezone suffix.
fn is_date(s: &str) -> bool {
    let core = s.split(['Z', '+']).next().unwrap_or(s);
    let core = if core.len() > 10 { &core[..10] } else { core };
    let b = core.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && [0, 1, 2, 3, 5, 6, 8, 9]
            .iter()
            .all(|&i| b[i].is_ascii_digit())
        && (1..=12).contains(&core[5..7].parse::<u8>().unwrap_or(0))
        && (1..=31).contains(&core[8..10].parse::<u8>().unwrap_or(0))
}

/// `nodeKind`, `datatype`, `class` — the constraints about what KIND of term the value is.
fn check_kind_and_type(
    graph: &Graph,
    p: &PropertyShape,
    v: &Term,
    push: &mut impl FnMut(Severity, Option<&str>, &'static str, String),
) {
    let path = prop_path(p);
    if let Some(kind) = p.node_kind {
        if !kind.admits(v) {
            push(
                p.severity,
                path,
                "nodeKind",
                format!("{v} is not of nodeKind {kind:?}"),
            );
        }
    }
    if let Some(dt) = &p.datatype {
        match v.as_literal() {
            Some((value, actual)) if actual == dt && well_formed_as(p.logic.strict, value, dt) => {}
            Some((value, actual)) if actual == dt => push(
                p.severity,
                path,
                "datatype",
                format!("\"{value}\" is not a well-formed {}", short(dt)),
            ),
            _ => push(
                p.severity,
                path,
                "datatype",
                format!("{v} is not a {}", short(dt)),
            ),
        }
    }
    if let Some(class) = &p.class {
        if !is_instance_term(graph, v, class) {
            push(
                p.severity,
                path,
                "class",
                format!("{v} is not an instance of {}", short(class)),
            );
        }
    }
}

/// `in`, `pattern`, `minLength`, `maxLength` — the constraints on the value's lexical form.
fn check_lexical(
    p: &PropertyShape,
    v: &Term,
    push: &mut impl FnMut(Severity, Option<&str>, &'static str, String),
) {
    let path = prop_path(p);
    let lexical: Option<&str> = match v {
        Term::Blank(_) => None,
        Term::Iri(i) => Some(i.as_str()),
        Term::Literal { value, .. } => Some(value.as_str()),
    };
    if let Some(allowed) = &p.r#in {
        let ok = match v {
            _ if p.logic.strict => allowed.iter().any(|a| a.strict_term() == *v),
            Term::Blank(_) => false,
            Term::Iri(i) => allowed.iter().any(|a| a.matches_iri(i)),
            Term::Literal {
                value,
                datatype,
                lang,
            } => allowed
                .iter()
                .any(|a| a.matches_literal(value, datatype, lang.as_deref())),
        };
        if !ok {
            // The PATH is in the message, not only in the result's `path` field: a reader who gets one line
            // ("quadratic is not one of …") cannot act on it without being told which property said it, and a
            // shape with nine properties produces nine indistinguishable lines (measured on apex's EV-21).
            // The value and the list are TERMS (ONT-4b2: `sh:in` is term equality, so `"1"^^xsd:integer` and
            // `"1"` are different entries), rendered as terms, not as bare lexical forms.
            let listed: Vec<String> = allowed.iter().map(ToString::to_string).collect();
            push(
                p.severity,
                path,
                "in",
                format!(
                    "{}: {} is not one of [{}]",
                    short(&p.path),
                    term_short(v),
                    listed.join(", ")
                ),
            );
        }
    }
    if let Some((src, re)) = &p.pattern {
        if !lexical.is_some_and(|s| found_as(p.logic.strict, re, s)) {
            let shown = lexical.map_or_else(|| term_short(v), |s| format!("{s:?}"));
            push(
                p.severity,
                path,
                "pattern",
                format!("{}: {shown} does not match /{src}/", short(&p.path)),
            );
        }
    }
    let len = lexical.map(|s| length_as(p.logic.strict, s));
    for (limit, cmp, comp, dir) in [
        (p.min_length, true, "minLength", "below"),
        (p.max_length, false, "maxLength", "above"),
    ] {
        if limit.is_some_and(|m| len.is_none_or(|n| if cmp { n < m } else { n > m })) {
            let detail = len.map_or_else(
                || format!("{} has no lexical length", term_short(v)),
                |n| format!("length {n} is {dir} {comp}"),
            );
            push(
                p.severity,
                path,
                comp,
                format!("{}: {detail}", short(&p.path)),
            );
        }
    }
}

/// A term as a message says it: `"ok"` for an xsd:string literal, `"300"^^xsd:byte` for any other typed one,
/// `ont:id` for an IRI, `_:b0` for a blank node. The datatype is shown only when it carries information — `sh:in`
/// is term equality, so a message that hid the datatype would name two different terms the same way.
#[must_use]
pub fn term_short(v: &Term) -> String {
    match v {
        Term::Blank(id) => format!("_:b{id}"),
        Term::Iri(i) => short(i),
        Term::Literal {
            value,
            lang: Some(tag),
            ..
        } => format!("{value:?}@{tag}"),
        Term::Literal {
            value, datatype, ..
        } if datatype == XSD_STRING_IRI => format!("{value:?}"),
        Term::Literal {
            value, datatype, ..
        } => format!("{value:?}^^{}", short(datatype)),
    }
}

/// `<https://ont.paiml.dev/v1alpha1/id>` → `ont:id`, for messages.
#[must_use]
pub fn short(iri: &str) -> String {
    for (ns, prefix) in [
        (crate::ontology::rdf::ONT_BASE, "ont"),
        (XSD_NS, "xsd"),
        (RDF_NS, "rdf"),
        (PROV_NS, "prov"),
    ] {
        if let Some(rest) = iri.strip_prefix(ns) {
            return format!("{prefix}:{rest}");
        }
    }
    iri.to_string()
}

fn turtle_escape(text: &str) -> String {
    crate::ontology::rdf::escape_literal(text)
}

fn turtle_iri(iri: &str) -> String {
    format!("<{}>", crate::ontology::rdf::escape_iri_ref(iri))
}

fn shape_iri(id: &str) -> String {
    let encoded: Vec<String> = id
        .split('/')
        .map(|seg| match seg {
            "." => "%2E".to_string(),
            ".." => "%2E%2E".to_string(),
            other => crate::ontology::rdf::percent_encode(other),
        })
        .collect();
    format!(
        "<{}shape/{}>",
        crate::ontology::rdf::ONT_BASE,
        encoded.join("/")
    )
}

#[derive(Default)]
struct TurtleDedup {
    blocks: BTreeSet<String>,
    subjects: BTreeSet<String>,
}

fn emit_logic_lines(
    logic: &crate::ontology::shapes_logic::Logic,
    emit_severity: bool,
    emit_message: bool,
    line: &mut dyn FnMut(String),
) {
    for group in &logic.and {
        if !group.is_empty() {
            let list: Vec<String> = group.iter().map(|n| shape_iri(&n.id)).collect();
            line(format!("sh:and ( {} )", list.join(" ")));
        }
    }
    for group in &logic.or {
        if !group.is_empty() {
            let list: Vec<String> = group.iter().map(|n| shape_iri(&n.id)).collect();
            line(format!("sh:or ( {} )", list.join(" ")));
        }
    }
    for group in &logic.xone {
        if !group.is_empty() {
            let list: Vec<String> = group.iter().map(|n| shape_iri(&n.id)).collect();
            line(format!("sh:xone ( {} )", list.join(" ")));
        }
    }
    for n in &logic.not {
        line(format!("sh:not {}", shape_iri(&n.id)));
    }
    for n in &logic.node {
        line(format!("sh:node {}", shape_iri(&n.id)));
    }
    for d in &logic.disjoint {
        line(format!("sh:disjoint {}", turtle_iri(d)));
    }
    if emit_severity {
        match logic.severity {
            Some(Severity::Warning) => line("sh:severity sh:Warning".to_string()),
            Some(Severity::Info) => line("sh:severity sh:Info".to_string()),
            Some(Severity::Violation) | None => {}
        }
    }
    if emit_message {
        if let Some(msg) = &logic.message {
            line(format!("sh:message \"{}\"", turtle_escape(msg)));
        }
    }
}

fn logic_children(logic: &crate::ontology::shapes_logic::Logic) -> Vec<&NodeShape> {
    let mut out = Vec::new();
    for g in &logic.and {
        out.extend(g.iter());
    }
    for g in &logic.or {
        out.extend(g.iter());
    }
    for g in &logic.xone {
        out.extend(g.iter());
    }
    out.extend(logic.not.iter());
    out.extend(logic.node.iter());
    out
}

/// The shapes as SHACL Turtle, for the oracle and for anyone running a real processor (§3.6). Deterministic.
#[must_use]
pub fn to_turtle(shapes: &[NodeShape]) -> String {
    let mut out = String::from(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .\n@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n@prefix ont: <https://ont.paiml.dev/v1alpha1/> .\n\n",
    );
    let mut dedup = TurtleDedup::default();
    for s in shapes {
        out.push_str(&turtle_node(s, &shape_iri(&s.id), &mut dedup));
    }
    out
}

fn emit_closed_lines(s: &NodeShape, o: &mut String) {
    if !s.closed {
        return;
    }
    o.push_str("    sh:closed true ;\n");
    let mut ignored: Vec<&str> = Vec::new();
    // #4837: YAML `closed: true` (`!s.logic.strict`) always ignores `rdf:type`; emit it explicitly
    // in `sh:ignoredProperties` so W3C SHACL processors match `check_closed` semantics losslessly.
    if !s.logic.strict {
        ignored.push(RDF_TYPE);
    }
    for p in &s.ignored_properties {
        if !ignored.contains(&p.as_str()) {
            ignored.push(p.as_str());
        }
    }
    if !ignored.is_empty() {
        let list: Vec<String> = ignored.into_iter().map(turtle_iri).collect();
        o.push_str(&format!(
            "    sh:ignoredProperties ( {} ) ;\n",
            list.join(" ")
        ));
    }
}

fn emit_child_nodes(s: &NodeShape, dedup: &mut TurtleDedup, o: &mut String) {
    let mut children: Vec<&NodeShape> = s.or.iter().chain(s.not.as_deref()).collect();
    children.extend(logic_children(&s.logic));
    for p in &s.properties {
        children.extend(p.qualified.as_ref().map(|q| &*q.shape));
        children.extend(p.node.as_deref());
        children.extend(logic_children(&p.logic));
    }
    for child in children {
        o.push_str(&turtle_node(child, &shape_iri(&child.id), dedup));
    }
}

fn turtle_node(s: &NodeShape, subject: &str, dedup: &mut TurtleDedup) -> String {
    let mut body = String::new();
    if let Some(p) = &s.target_subjects_of {
        body.push_str(&format!("    sh:targetSubjectsOf {} ;\n", turtle_iri(p)));
    }
    if !s.target_class.is_empty() {
        body.push_str(&format!(
            "    sh:targetClass {} ;\n",
            turtle_iri(&s.target_class)
        ));
    }
    emit_closed_lines(s, &mut body);
    if let Some(why) = &s.allow_empty {
        body.push_str(&format!(
            "    ont:allowEmpty \"{}\" ;\n",
            turtle_escape(why)
        ));
    }
    for p in &s.properties {
        body.push_str(&turtle_property(p));
    }
    if !s.or.is_empty() {
        let list: Vec<String> = s.or.iter().map(|n| shape_iri(&n.id)).collect();
        body.push_str(&format!("    sh:or ( {} ) ;\n", list.join(" ")));
    }
    if let Some(n) = &s.not {
        body.push_str(&format!("    sh:not {} ;\n", shape_iri(&n.id)));
    }
    let has_node_val = s.properties.iter().any(|p| p.path.is_empty());
    let emit_sev = !has_node_val
        || !s
            .properties
            .iter()
            .any(|p| p.path.is_empty() && Some(p.severity) == s.logic.severity);
    let emit_msg = !has_node_val
        || !s
            .properties
            .iter()
            .any(|p| p.path.is_empty() && p.logic.message == s.logic.message);
    emit_logic_lines(&s.logic, emit_sev, emit_msg, &mut |l| {
        body.push_str(&format!("    {l} ;\n"));
    });
    let block = format!("{subject} a sh:NodeShape ;\n{body}.\n\n");
    if dedup.blocks.contains(&block) || (body.is_empty() && dedup.subjects.contains(subject)) {
        return String::new();
    }
    dedup.blocks.insert(block.clone());
    dedup.subjects.insert(subject.to_string());
    let mut o = block;
    emit_child_nodes(s, dedup, &mut o);
    o
}

/// The string-based (`sh:pattern`, `sh:minLength`, `sh:maxLength`) and property-pair (`sh:lessThan`,
/// `sh:lessThanOrEquals`) lines of one `sh:property` block, in emission order.
fn turtle_string_and_pair_lines(p: &PropertyShape) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some((src, _)) = &p.pattern {
        lines.push(format!("sh:pattern \"{}\"", turtle_escape(src)));
    }
    if let Some(f) = &p.flags {
        lines.push(format!("sh:flags \"{}\"", turtle_escape(f)));
    }
    if let Some(n) = p.min_length {
        lines.push(format!("sh:minLength {n}"));
    }
    if let Some(n) = p.max_length {
        lines.push(format!("sh:maxLength {n}"));
    }
    for (facet, bound) in [
        ("minInclusive", &p.min_inclusive),
        ("maxInclusive", &p.max_inclusive),
        ("minExclusive", &p.min_exclusive),
        ("maxExclusive", &p.max_exclusive),
    ] {
        if let Some(Term::Literal {
            value, datatype, ..
        }) = bound
        {
            lines.push(format!(
                "sh:{facet} \"{}\"^^{}",
                turtle_escape(value),
                turtle_iri(datatype)
            ));
        }
    }
    if let Some(o) = &p.less_than {
        lines.push(format!("sh:lessThan {}", turtle_iri(o)));
    }
    if let Some(o) = &p.less_than_or_equals {
        lines.push(format!("sh:lessThanOrEquals {}", turtle_iri(o)));
    }
    lines
}

fn turtle_literal(v: &InEntry) -> String {
    const RDF_LANG_STRING_IRI: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";
    let text = turtle_escape(&v.lexical);
    if let Some(tag) = &v.lang {
        if crate::ontology::rdf::is_valid_lang_tag(tag) {
            return format!("\"{text}\"@{tag}");
        }
        if !v.datatype.is_empty()
            && v.datatype != XSD_STRING_IRI
            && v.datatype != RDF_LANG_STRING_IRI
        {
            return format!("\"{text}\"^^{}", turtle_iri(&v.datatype));
        }
        return format!("\"{text}\"");
    }
    if v.datatype == XSD_STRING_IRI || v.datatype.is_empty() {
        format!("\"{text}\"")
    } else {
        format!("\"{text}\"^^{}", turtle_iri(&v.datatype))
    }
}

fn turtle_in_entry(v: &InEntry, strict: bool) -> String {
    let term = if strict || v.datatype.is_empty() {
        v.strict_term()
    } else {
        v.term()
    };
    if let Term::Iri(i) = term {
        turtle_iri(&i)
    } else {
        turtle_literal(v)
    }
}

fn emit_property_tail(p: &PropertyShape, line: &mut dyn FnMut(String)) {
    for l in turtle_string_and_pair_lines(p) {
        line(l);
    }
    match p.severity {
        Severity::Warning => line("sh:severity sh:Warning".to_string()),
        Severity::Info => line("sh:severity sh:Info".to_string()),
        Severity::Violation => {}
    }
    if let Some(res) = &p.resolves {
        line(format!("ont:resolves \"{}\"", turtle_escape(res)));
    }
    if let Some(q) = &p.qualified {
        line(format!("sh:qualifiedValueShape {}", shape_iri(&q.shape.id)));
        if let Some(n) = q.min {
            line(format!("sh:qualifiedMinCount {n}"));
        }
        if let Some(n) = q.max {
            line(format!("sh:qualifiedMaxCount {n}"));
        }
    }
    if let Some(inner) = &p.node {
        line(format!("sh:node {}", shape_iri(&inner.id)));
    }
    emit_logic_lines(&p.logic, false, true, line);
}

/// One `sh:property [ … ] ;` block (or direct `sh:NodeShape` constraints when `p.path` is empty).
fn turtle_property(p: &PropertyShape) -> String {
    let mut o = String::new();
    let indent = if p.path.is_empty() {
        "    "
    } else {
        o.push_str("    sh:property [\n");
        "        "
    };
    let mut line = |s: String| o.push_str(&format!("{indent}{s} ;\n"));
    if !p.path.is_empty() {
        if p.path.contains(' ') {
            let items: Vec<String> = p.path.split_whitespace().map(turtle_iri).collect();
            line(format!("sh:path ( {} )", items.join(" ")));
        } else {
            line(format!("sh:path {}", turtle_iri(&p.path)));
        }
    }
    if let Some(n) = p.min_count {
        line(format!("sh:minCount {n}"));
    }
    if let Some(n) = p.max_count {
        line(format!("sh:maxCount {n}"));
    }
    if let Some(d) = &p.datatype {
        line(format!("sh:datatype {}", turtle_iri(d)));
    }
    if let Some(c) = &p.class {
        line(format!("sh:class {}", turtle_iri(c)));
    }
    if let Some(k) = p.node_kind {
        line(format!("sh:nodeKind sh:{}", k.sh_name()));
    }
    if let Some(list) = &p.r#in {
        let items: Vec<String> = list
            .iter()
            .map(|v| turtle_in_entry(v, p.logic.strict))
            .collect();
        line(format!("sh:in ( {} )", items.join(" ")));
    }
    if let Some(o) = &p.equals {
        line(format!("sh:equals {}", turtle_iri(o)));
    }
    if let Some(v) = &p.has_value {
        line(format!(
            "sh:hasValue {}",
            turtle_in_entry(v, p.logic.strict)
        ));
    }
    emit_property_tail(p, &mut line);
    if !p.path.is_empty() {
        o.push_str("    ] ;\n");
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ontology::rdf::{iri, Term};

    fn pv_map() -> TargetMap {
        TargetMap::from([("pv-contract".to_string(), "ont:Contract".to_string())])
    }

    fn shape(yaml: &str) -> NodeShape {
        let doc: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        parse_shape_with("t", &doc, &pv_map()).unwrap().unwrap()
    }

    fn graph_with(id: &str, kind: Option<&str>) -> Graph {
        let mut g = Graph::new();
        let s = iri("contract", id);
        g.insert(s.clone(), RDF_TYPE, Term::iri(ont("Contract")));
        g.insert(s.clone(), ont("id"), Term::string(id));
        if let Some(k) = kind {
            g.insert(s, ont("kind"), Term::string(k));
        }
        g
    }

    const BASE: &str = "entity: {type: pv-contract}\nshape:\n  properties:\n    - {path: ont:id, minCount: 1, maxCount: 1, pattern: '^[a-z0-9-]+$'}\n    - {path: ont:kind, maxCount: 1, in: [kernel, pattern]}\n";

    /// #5501: two `node:` blocks in one shape each get their own IRI, so the Turtle export names every node
    /// shape once (an RDF reader merges two sh:NodeShape of one name into a shape nothing satisfies).
    #[test]
    fn two_nested_nodes_in_one_shape_get_distinct_ids() {
        let yaml = "entity: {type: pv-contract}\nshape:\n  properties:\n    - {path: ont:a, node: {properties: [{path: ont:id, minCount: 1}]}}\n    - {path: ont:b, node: {properties: [{path: ont:kind, minCount: 1}]}}\n";
        let s = shape(yaml);
        let ids: Vec<&str> = s
            .properties
            .iter()
            .filter_map(|p| p.node.as_deref().map(|n| n.id.as_str()))
            .collect();
        assert_eq!(ids.len(), 2, "{ids:?}");
        assert_ne!(ids[0], ids[1], "{ids:?}");
        let ttl = to_turtle(&[s]);
        let subjects: Vec<&str> = ttl
            .lines()
            .filter(|l| l.ends_with(" a sh:NodeShape ;"))
            .filter_map(|l| l.split(' ').next())
            .collect();
        let mut uniq = subjects.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(
            subjects.len(),
            uniq.len(),
            "a node shape is named twice: {subjects:?}"
        );
        assert_eq!(subjects.len(), 3, "{subjects:?}");
    }

    #[test]
    fn allow_empty_carries_its_reason_and_refuses_a_blank_or_nested_one() {
        let with = |v: &str| {
            format!("entity: {{type: pv-contract}}\nshape:\n  allowEmpty: {v}\n  properties: []\n")
        };
        assert_eq!(
            shape(&with("\"none fit\"")).allow_empty.as_deref(),
            Some("none fit")
        );
        assert_eq!(shape(BASE).allow_empty, None);
        for bad in ["\"  \"", "true", "[a]"] {
            let doc: serde_yaml::Value = serde_yaml::from_str(&with(bad)).unwrap();
            assert!(
                matches!(
                    parse_shape_with("t", &doc, &pv_map()),
                    Err(ShapeError::Malformed { what, .. }) if what.contains("non-empty reason")
                ),
                "allowEmpty: {bad} must be refused for its reason"
            );
        }
        let nested = "entity: {type: pv-contract}\nshape:\n  properties:\n    - {path: ont:id, node: {allowEmpty: x, properties: []}}\n";
        let doc: serde_yaml::Value = serde_yaml::from_str(nested).unwrap();
        assert!(matches!(
            parse_shape_with("t", &doc, &pv_map()),
            Err(ShapeError::Malformed { what, .. }) if what.contains("nested node shape")
        ));
    }

    #[test]
    fn an_empty_shapes_list_is_malformed_not_a_contract_with_no_shapes() {
        let doc: serde_yaml::Value =
            serde_yaml::from_str("entity: {type: pv-contract}\nshapes: []\n").unwrap();
        assert!(matches!(
            parse_shapes_with("t", &doc, &pv_map()),
            Err(ShapeError::Malformed { what, .. }) if what.contains("`shapes:` is empty")
        ));
    }

    #[test]
    fn a_contract_level_allow_empty_map_exempts_by_id_and_refuses_a_stray_or_double_one() {
        let list = |extra: &str, own: &str| {
            format!("entity: {{type: pv-contract}}\n{extra}shapes:\n  - {{id: a, {own}properties: []}}\n  - {{id: b, properties: []}}\n")
        };
        let parse = |yaml: &str| {
            let doc: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
            parse_shapes_with("t", &doc, &pv_map())
        };
        let got = parse(&list("allow_empty: {a: \"none fit\"}\n", "")).unwrap();
        assert_eq!(got[0].allow_empty.as_deref(), Some("none fit"));
        assert_eq!(got[1].allow_empty, None, "only the named shape is exempt");
        for bad in [
            list("allow_empty: {z: why}\n", ""),
            list("allow_empty: {a: \"  \"}\n", ""),
            list("allow_empty: [a]\n", ""),
            list("allow_empty: {a: why}\n", "allowEmpty: why, "),
        ] {
            assert!(
                matches!(parse(&bad), Err(ShapeError::Malformed { .. })),
                "must be refused:\n{bad}"
            );
        }
    }

    #[test]
    fn a_conforming_focus_node_yields_no_result() {
        let r = validate(&graph_with("a-1", Some("kernel")), &[shape(BASE)]);
        assert!(r.conforms(), "{:?}", r.results);
        assert_eq!(r.focus_nodes_n, 1);
    }

    #[test]
    fn each_implemented_component_fires_and_names_focus_and_shape() {
        let r = validate(&graph_with("Bad Id", Some("novel")), &[shape(BASE)]);
        let mut comps: Vec<&str> = r.results.iter().map(|x| x.component).collect();
        comps.sort_unstable();
        assert_eq!(comps, vec!["in", "pattern"], "{:?}", r.results);
        assert!(r.results[0].focus.ends_with("/contract/Bad%20Id"));
        assert_eq!(r.results[0].shape, "t");
        let mut g = Graph::new();
        g.insert(iri("contract", "x"), RDF_TYPE, Term::iri(ont("Contract"))); // no ont:id at all
        let r = validate(&g, &[shape(BASE)]);
        assert_eq!(r.results[0].component, "minCount");
    }

    #[test]
    fn target_subjects_of_focuses_every_subject_of_the_predicate() {
        let doc: serde_yaml::Value = serde_yaml::from_str(
            "shape:\n  targetSubjectsOf: ont:kind\n  properties:\n    - {path: ont:id, minCount: 1}\n",
        )
        .unwrap();
        let s = parse_shape_with("t", &doc, &pv_map()).unwrap().unwrap();
        assert_eq!(s.target_class, "", "no class target beside it");
        let mut g = graph_with("a", Some("kernel"));
        g.insert(iri("contract", "b"), ont("kind"), Term::string("pattern")); // untyped, no ont:id
        g.insert(iri("contract", "c"), RDF_TYPE, Term::iri(ont("Contract"))); // no ont:kind
        let r = validate(&g, std::slice::from_ref(&s));
        assert_eq!(r.focus_nodes_n, 2, "a and b, never c");
        assert_eq!(r.results.len(), 1, "{:?}", r.results);
        assert!(r.results[0].focus.ends_with("/contract/b"));
        let ttl = to_turtle(&[s]);
        let line = format!("sh:targetSubjectsOf <{}>", ont("kind"));
        assert!(ttl.contains(&line), "{ttl}");
        assert!(!ttl.contains("sh:targetClass"), "{ttl}");
    }

    #[test]
    fn target_subjects_of_refuses_a_second_target_a_non_string_and_a_nested_use() {
        for yaml in [
            "shape: {targetClass: ont:A, targetSubjectsOf: ont:p, properties: []}\n",
            "shape: {targetSubjectsOf: [ont:p], properties: []}\n",
            "shape: {targetClass: ont:A, properties: [{path: ont:x, node: {targetSubjectsOf: ont:p, properties: []}}]}\n",
        ] {
            let doc: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
            assert!(
                matches!(
                    parse_shape_with("t", &doc, &pv_map()),
                    Err(ShapeError::Malformed { what, .. }) if what.contains("targetSubjectsOf")
                ),
                "must be refused: {yaml}"
            );
        }
    }

    #[test]
    fn has_value_needs_the_term_among_the_values_and_equals_needs_the_same_set() {
        let s = shape(
            "shape:\n  targetClass: ont:Contract\n  properties:\n    - {path: ont:tag, hasValue: core}\n    - {path: ont:dep, hasValue: 'https://x.test/a'}\n    - {path: ont:n, hasValue: 3}\n    - {path: ont:id, equals: ont:name}\n",
        );
        let build = |tag: &str, dep: &str, n: u64, name: &str| {
            let mut g = graph_with("a", None);
            let a = iri("contract", "a");
            g.insert(a.clone(), ont("tag"), Term::string("other"));
            g.insert(a.clone(), ont("tag"), Term::string(tag));
            g.insert(a.clone(), ont("dep"), Term::iri(dep));
            g.insert(a.clone(), ont("n"), Term::integer(n));
            g.insert(a, ont("name"), Term::string(name));
            g
        };
        let comps = |g: &Graph| -> Vec<&'static str> {
            let r = validate(g, std::slice::from_ref(&s));
            r.results.iter().map(|x| x.component).collect()
        };
        assert!(comps(&build("core", "https://x.test/a", 3, "a")).is_empty());
        let mut bad = comps(&build("x", "https://x.test/b", 4, "b"));
        bad.sort_unstable();
        // `equals` reports each term that is on one side only: "a" and "b"
        assert_eq!(
            bad,
            ["equals", "equals", "hasValue", "hasValue", "hasValue"]
        );
        // no value at all still lacks the term
        let mut none = comps(&graph_with("a", None));
        none.sort_unstable();
        assert_eq!(none, ["equals", "hasValue", "hasValue", "hasValue"]);
        let ttl = to_turtle(&[s]);
        for line in [
            "sh:hasValue \"core\" ;".to_string(),
            "sh:hasValue <https://x.test/a> ;".to_string(),
            format!("sh:hasValue \"3\"^^<{XSD_NS}integer> ;"),
            format!("sh:equals <{}> ;", ont("name")),
        ] {
            assert!(ttl.contains(&line), "{line}\n{ttl}");
        }
    }

    #[test]
    fn has_value_names_one_term_and_the_turtle_says_the_same() {
        let one = |v: &str| {
            shape(&format!(
                "shape:\n  targetClass: ont:Contract\n  properties:\n    - {{path: ont:s, hasValue: {v}}}\n"
            ))
        };
        let with = |s: &NodeShape, t: Term| {
            let mut g = graph_with("a", None);
            g.insert(iri("contract", "a"), ont("s"), t);
            validate(&g, std::slice::from_ref(s)).results.is_empty()
        };
        let green = one("'ont:Green'");
        assert!(with(&green, Term::iri(ont("Green"))));
        assert!(!with(&green, Term::string("ont:Green")));
        assert!(to_turtle(&[green]).contains(&format!("sh:hasValue <{}> ;", ont("Green"))));
        let word = one("http-proxy");
        assert!(with(&word, Term::string("http-proxy")));
        assert!(!with(&word, Term::iri(ont("http-proxy"))));
        assert!(to_turtle(&[word]).contains("sh:hasValue \"http-proxy\" ;"));
        let quoted = one("'say \"hi\" \\ x'");
        assert!(to_turtle(&[quoted]).contains("sh:hasValue \"say \\\"hi\\\" \\\\ x\" ;"));
    }

    #[test]
    fn has_value_and_equals_refuse_a_value_that_is_not_a_scalar_or_a_name() {
        for (yaml, key) in [
            ("{path: ont:x, hasValue: [a]}", "hasValue"),
            ("{path: ont:x, hasValue: }", "hasValue"),
            ("{path: ont:x, equals: [ont:y]}", "equals"),
        ] {
            let yaml = format!("shape: {{targetClass: ont:A, properties: [{yaml}]}}\n");
            let doc: serde_yaml::Value = serde_yaml::from_str(&yaml).unwrap();
            assert!(
                matches!(
                    parse_shape_with("t", &doc, &pv_map()),
                    Err(ShapeError::Malformed { what, .. }) if what.contains(key)
                ),
                "must be refused: {yaml}"
            );
        }
    }

    #[test]
    fn flags_change_how_the_pattern_matches_and_are_exported() {
        let s = shape(
            "shape:\n  targetClass: ont:Contract\n  properties:\n    - {path: ont:id, pattern: '^a.b$', flags: is}\n",
        );
        assert!(validate(&graph_with("A\nB", None), std::slice::from_ref(&s)).conforms());
        let ttl = to_turtle(&[s]);
        assert!(ttl.contains("sh:flags \"is\" ;"), "{ttl}");
        let m = shape("shape: {targetClass: ont:Contract, properties: [{path: ont:id, pattern: '^b$', flags: m}]}\n");
        assert!(validate(&graph_with("a\nb", None), &[m]).conforms());
    }

    #[test]
    fn flags_without_a_pattern_or_outside_i_s_m_are_refused() {
        for yaml in [
            "{path: ont:x, flags: i}",
            "{path: ont:x, pattern: 7, flags: i}",
            "{path: ont:x, pattern: a, flags: x}",
            "{path: ont:x, pattern: a, flags: q}",
            "{path: ont:x, pattern: a, flags: [i]}",
        ] {
            let yaml = format!("shape: {{targetClass: ont:A, properties: [{yaml}]}}\n");
            let doc: serde_yaml::Value = serde_yaml::from_str(&yaml).unwrap();
            assert!(
                matches!(
                    parse_shape_with("t", &doc, &pv_map()),
                    Err(ShapeError::Malformed { what, .. }) if what.contains("flags")
                ),
                "must be refused: {yaml}"
            );
        }
    }

    const LOGIC: &str = "shape:\n  targetClass: ont:Contract\n  or:\n    - {properties: [{path: ont:kind, minCount: 1, in: [pattern]}]}\n    - {properties: [{path: ont:name, minCount: 1}]}\n  not: {properties: [{path: ont:id, minCount: 1, in: [banned]}]}\n  properties: []\n";

    #[test]
    fn or_needs_one_branch_to_conform_and_not_needs_its_shape_to_fail() {
        let s = shape(LOGIC);
        let comps = |g: &Graph| -> Vec<&'static str> {
            let r = validate(g, std::slice::from_ref(&s));
            r.results.iter().map(|x| x.component).collect()
        };
        assert!(comps(&graph_with("a", Some("pattern"))).is_empty());
        let mut named = graph_with("a", Some("kernel"));
        named.insert(iri("contract", "a"), ont("name"), Term::string("n"));
        assert!(comps(&named).is_empty(), "the second branch is enough");
        assert_eq!(comps(&graph_with("a", Some("kernel"))), ["or"]);
        assert_eq!(comps(&graph_with("banned", Some("kernel"))), ["not", "or"]);
        let ttl = to_turtle(&[s]);
        for needle in [
            "sh:or ( <",
            "/or/1> ) ;",
            "sh:not <",
            "/not> a sh:NodeShape ;",
        ] {
            assert!(ttl.contains(needle), "{needle}\n{ttl}");
        }
    }

    #[test]
    fn or_and_not_honor_node_shape_severity_and_report_branch_details() {
        // #10044: node-shape `severity: warning` applies to `or` and `not` results.
        let warn_yaml = "shapes:\n  - id: a-or-b\n    targetClass: ont:Contract\n    severity: warning\n    or:\n      - properties: [{path: ont:a, minCount: 1}]\n      - properties: [{path: ont:b, minCount: 1}]\n    not:\n      properties: [{path: ont:id, minCount: 1}]\n";
        let shapes = parse_shapes_str("warn", warn_yaml).expect("parse node severity");
        let report = validate(&graph_with("a", None), &shapes);
        assert!(report.conforms(), "warnings must not fail conformance");
        assert_eq!(report.violations(), 0);
        assert_eq!(report.warnings(), 2);
        assert!(report
            .results
            .iter()
            .all(|r| r.severity == Severity::Warning));

        // #10046: failed `or` carries per-branch failure details.
        let or_res = report
            .results
            .iter()
            .find(|r| r.component == "or")
            .expect("or result present");
        assert_eq!(or_res.details.len(), 2, "details: {:?}", or_res.details);
        assert!(
            or_res.details[0].starts_with("branch 1: ") && or_res.details[0].contains("minCount"),
            "unexpected branch 1 detail: {}",
            or_res.details[0]
        );
        assert!(
            or_res.details[1].starts_with("branch 2: ") && or_res.details[1].contains("minCount"),
            "unexpected branch 2 detail: {}",
            or_res.details[1]
        );
    }

    #[test]
    fn a_branch_that_cannot_be_judged_is_refused() {
        for body in [
            "or: []",
            "or: {properties: []}",
            "or: [{properties: []}]",
            "or: [{properties: [{path: ont:x, minCount: 1}]}, {properties: [{path: ont:y}]}]",
            "or: [{properties: [{path: ont:x, minCount: 0}]}]",
            "or: [{properties: [{path: ont:x, datatype: [xsd:string]}]}]",
            "not: {properties: [{path: ont:x}]}",
            "not: {properties: []}",
            "not: [a]",
            "not: {targetClass: ont:A, properties: [{path: ont:x, minCount: 1}]}",
            "not: {properties: [{path: ont:x, resolves: receipt}]}",
        ] {
            let yaml = format!("shape: {{targetClass: ont:A, {body}}}\n");
            let doc: serde_yaml::Value = serde_yaml::from_str(&yaml).unwrap();
            assert!(
                parse_shape_with("t", &doc, &pv_map()).is_err(),
                "must be refused: {yaml}"
            );
        }
        // Arbitrary-depth nested `not` parses and evaluates double negation cleanly.
        let s = shape("shape: {targetClass: ont:Contract, not: {not: {properties: [{path: ont:id, minCount: 1}]}}}\n");
        assert!(validate(&graph_with("a", None), &[s]).conforms());
    }

    const QUALIFIED: &str = "shape:\n  targetClass: ont:Contract\n  properties:\n    - {path: ont:part, qualifiedValueShape: {properties: [{path: ont:kind, minCount: 1, in: [thumb]}]}, qualifiedMinCount: 1, qualifiedMaxCount: 1}\n    - {path: ont:part, qualifiedValueShape: {properties: [{path: ont:kind, maxCount: 0}]}, qualifiedMaxCount: 0}\n";

    #[test]
    fn qualified_counts_count_only_the_values_that_conform() {
        let s = shape(QUALIFIED);
        let hand = |parts: &[(&str, &str)]| {
            let mut g = graph_with("a", None);
            for (name, kind) in parts {
                let part = iri("part", name);
                g.insert(iri("contract", "a"), ont("part"), Term::iri(part.clone()));
                g.insert(part, ont("kind"), Term::string(*kind));
            }
            let r = validate(&g, std::slice::from_ref(&s));
            r.results.iter().map(|x| x.component).collect::<Vec<_>>()
        };
        assert!(hand(&[("t", "thumb"), ("i", "index")]).is_empty());
        assert_eq!(hand(&[("i", "index")]), ["qualifiedMinCount"]);
        assert_eq!(
            hand(&[("t", "thumb"), ("u", "thumb")]),
            ["qualifiedMaxCount"]
        );
        // A literal has no properties, so it conforms to a shape that only forbids one.
        let mut g = graph_with("a", None);
        g.insert(iri("contract", "a"), ont("part"), Term::string("x"));
        let r = validate(&g, std::slice::from_ref(&s));
        let got: Vec<&str> = r.results.iter().map(|x| x.component).collect();
        assert_eq!(got, ["qualifiedMaxCount", "qualifiedMinCount"]);
        let ttl = to_turtle(&[s]);
        for needle in [
            "sh:qualifiedValueShape <",
            "sh:qualifiedMinCount 1 ;",
            "sh:qualifiedMaxCount 0 ;",
            "/qualified/0> a sh:NodeShape ;",
            "/qualified/1> a sh:NodeShape ;",
        ] {
            assert!(ttl.contains(needle), "{needle}\n{ttl}");
        }
    }

    #[test]
    fn a_qualified_shape_needs_a_count_and_a_count_needs_a_shape() {
        let inner = "{properties: [{path: ont:y, minCount: 1}]}";
        for body in [
            format!("qualifiedValueShape: {inner}"),
            "qualifiedMinCount: 1".to_string(),
            format!("qualifiedValueShape: {inner}, qualifiedMinCount: -1"),
            format!("qualifiedValueShape: {inner}, qualifiedMinCount: 1, qualifiedMaxCount: x"),
            "qualifiedValueShape: {}, qualifiedMinCount: 1".to_string(),
        ] {
            let yaml =
                format!("shape: {{targetClass: ont:A, properties: [{{path: ont:x, {body}}}]}}\n");
            let doc: serde_yaml::Value = serde_yaml::from_str(&yaml).unwrap();
            assert!(
                parse_shape_with("t", &doc, &pv_map()).is_err(),
                "must be refused: {yaml}"
            );
        }
    }

    #[test]
    fn a_sequence_path_takes_each_step_from_the_values_before() {
        let s = shape("shape: {targetClass: ont:Contract, closed: false, properties: [{path: [ont:owner, ont:name], minCount: 1, maxCount: 1, in: [ada]}]}\n");
        let run = |names: &[(&str, &str)]| {
            let mut g = graph_with("a", None);
            for (person, name) in names {
                let who = iri("person", person);
                g.insert(iri("contract", "a"), ont("owner"), Term::iri(who.clone()));
                g.insert(who, ont("name"), Term::string(*name));
            }
            let r = validate(&g, std::slice::from_ref(&s));
            r.results.iter().map(|x| x.component).collect::<Vec<_>>()
        };
        assert_eq!(run(&[]), ["minCount"]);
        // Two routes to one term are one value.
        assert!(run(&[("p", "ada"), ("q", "ada")]).is_empty());
        assert_eq!(run(&[("p", "ada"), ("q", "bob")]), ["in", "maxCount"]);
        let ttl = to_turtle(&[s]);
        let path = format!("sh:path ( <{}> <{}> ) ;", ont("owner"), ont("name"));
        assert!(ttl.contains(&path), "{ttl}");
    }

    #[test]
    fn a_sequence_path_is_two_or_more_single_predicates() {
        for body in [
            "{path: [ont:a]}",
            "{path: []}",
            "{path: [ont:a, 'ont:b|ont:c']}",
            "{path: [ont:a, 1]}",
            "{path: [ont:a, ont:b], resolves: receipt}",
            "{path: 'https://x.test/a https://x.test/b'}",
        ] {
            let yaml = format!("shape: {{targetClass: ont:A, properties: [{body}]}}\n");
            let doc: serde_yaml::Value = serde_yaml::from_str(&yaml).unwrap();
            assert!(
                parse_shape_with("t", &doc, &pv_map()).is_err(),
                "must be refused: {yaml}"
            );
        }
    }

    #[test]
    fn nested_shapes_on_a_sequence_and_on_a_single_path_have_different_names() {
        let s = shape("shape: {targetClass: ont:Contract, properties: [{path: [ont:owner, ont:name], node: {properties: [{path: ont:a, minCount: 1}]}}, {path: ont:name, node: {properties: [{path: ont:b, minCount: 1}]}}]}\n");
        let ids: Vec<&str> = s
            .properties
            .iter()
            .filter_map(|p| p.node.as_deref())
            .map(|n| n.id.as_str())
            .collect();
        assert!(ids[0].ends_with("/node/owner.name"), "{ids:?}");
        assert!(ids[1].ends_with("/node/name"), "{ids:?}");
    }

    #[test]
    fn closed_rejects_an_undeclared_predicate_and_ignores_rdf_type() {
        let mut g = graph_with("a", None);
        g.insert(iri("contract", "a"), ont("extra"), Term::string("x"));
        let s = shape("entity: {type: pv-contract}\nshape:\n  closed: true\n  properties:\n    - {path: ont:id}\n");
        let r = validate(&g, &[s]);
        assert_eq!(r.violations(), 1);
        assert_eq!(r.results[0].component, "closed");
    }

    #[test]
    fn datatype_class_nodekind_and_lengths_fire() {
        let mut g = graph_with("a", None);
        let a = iri("contract", "a");
        g.insert(a.clone(), ont("n"), Term::string("7"));
        g.insert(a.clone(), ont("dep"), Term::string("not-an-iri"));
        let s = shape("entity: {type: pv-contract}\nshape:\n  properties:\n    - {path: ont:n, datatype: xsd:integer, maxLength: 0}\n    - {path: ont:dep, nodeKind: IRI, class: ont:Contract}\n");
        let r = validate(&g, &[s]);
        let mut comps: Vec<&str> = r.results.iter().map(|x| x.component).collect();
        comps.sort_unstable();
        assert_eq!(
            comps,
            vec!["class", "datatype", "maxLength", "nodeKind"],
            "{:?}",
            r.results
        );
    }

    #[test]
    fn a_warning_only_report_conforms_but_counts_the_warning() {
        let g = graph_with("a", Some("novel"));
        let s = shape("entity: {type: pv-contract}\nshape:\n  properties:\n    - {path: ont:kind, in: [kernel], severity: warning}\n");
        let r = validate(&g, &[s]);
        assert!(r.conforms());
        assert_eq!(r.warnings(), 1);
    }

    #[test]
    fn node_one_level_and_arbitrary_depth_validate_recursively() {
        let mut g = graph_with("a", None);
        let a = iri("contract", "a");
        let b = iri("contract", "b");
        let c = iri("contract", "c");
        g.insert(a.clone(), ont("depends_on"), Term::iri(b.clone()));
        g.insert(b.clone(), RDF_TYPE, Term::iri(ont("Contract")));
        g.insert(b.clone(), ont("next"), Term::iri(c.clone()));
        let s = shape("entity: {type: pv-contract}\nshape:\n  properties:\n    - {path: ont:depends_on, node: {properties: [{path: ont:id, minCount: 1}]}}\n");
        let r = validate(&g, &[s]);
        assert_eq!(r.results.len(), 1, "{:?}", r.results);
        assert_eq!(r.results[0].component, "node");

        // Multi-level nested `node` evaluates recursively instead of returning Unsupported.
        let deep = shape(
            "entity: {type: pv-contract}\nshape:\n  properties:\n    - {path: ont:depends_on, node: {properties: [{path: ont:next, node: {properties: [{path: ont:id, minCount: 1}]}}]}}\n",
        );
        let r2 = validate(&g, &[deep]);
        assert_eq!(r2.results.len(), 1, "{:?}", r2.results);
        assert_eq!(r2.results[0].component, "node");
    }

    #[test]
    fn less_than_pairs_fire_per_unordered_pair_and_an_incomparable_pair_is_a_result() {
        // #3611: the slk-post case — `part: {i, n}` with i <= n
        let s = shape(
            "shape:\n  targetClass: ont:Part\n  properties:\n    - {path: ont:i, lessThanOrEquals: ont:n}\n    - {path: ont:lo, lessThan: ont:hi}\n",
        );
        let lit = |v: &str, t: &str| Term::typed(v, format!("{XSD_NS}{t}"));
        let part = |id: &str, pairs: &[(&str, Term)]| {
            let mut g = Graph::new();
            let s = iri("part", id);
            g.insert(s.clone(), RDF_TYPE, Term::iri(ont("Part")));
            for (p, o) in pairs {
                g.insert(s.clone(), ont(p), o.clone());
            }
            g
        };
        let comps = |g: &Graph| -> Vec<&'static str> {
            let mut c: Vec<_> = validate(g, std::slice::from_ref(&s))
                .results
                .iter()
                .map(|r| r.component)
                .collect();
            c.sort_unstable();
            c
        };
        let ok = part(
            "ok",
            &[
                ("i", lit("3", "integer")),
                ("n", lit("3", "integer")),
                ("lo", lit("2.5", "decimal")),
                ("hi", lit("3", "integer")),
            ],
        );
        assert!(comps(&ok).is_empty(), "3 <= 3 and 2.5 < 3 hold");
        let bad = part(
            "bad",
            &[
                ("i", lit("4", "integer")),
                ("n", lit("3", "integer")),
                ("lo", lit("3", "integer")),
                ("hi", lit("3", "integer")),
            ],
        );
        assert_eq!(
            comps(&bad),
            vec!["lessThan", "lessThanOrEquals"],
            "4 <= 3 and 3 < 3 fail"
        );
        // numbers against a string, and an IRI: not comparable, so NOT ordered — a result, never a skip
        let mixed = part(
            "mixed",
            &[
                ("i", lit("1", "integer")),
                ("n", Term::string("a")),
                ("lo", Term::iri(ont("x"))),
                ("hi", lit("3", "integer")),
            ],
        );
        assert_eq!(comps(&mixed), vec!["lessThan", "lessThanOrEquals"]);
        // no value on the other side: no pair, no result (W3C lessThan-001 ValidResource2)
        let lone = part("lone", &[("i", lit("9", "integer"))]);
        assert!(comps(&lone).is_empty());
        // the exported Turtle carries both components, so the oracle sees what the gate checked
        let t = to_turtle(std::slice::from_ref(&s));
        assert!(
            t.contains(&format!("sh:lessThanOrEquals <{}>", ont("n"))),
            "{t}"
        );
        assert!(t.contains(&format!("sh:lessThan <{}>", ont("hi"))), "{t}");
    }

    #[test]
    fn compare_terms_orders_numbers_across_types_and_refuses_mixed_kinds() {
        use std::cmp::Ordering::{Equal, Greater, Less};
        let lit = |v: &str, t: &str| Term::typed(v, format!("{XSD_NS}{t}"));
        assert_eq!(
            compare_terms(&lit("4", "integer"), &lit("4.5", "decimal")),
            Some(Less)
        );
        assert_eq!(
            compare_terms(&lit("10", "int"), &lit("9", "integer")),
            Some(Greater)
        );
        assert_eq!(
            compare_terms(&lit("1e1", "double"), &lit("10", "integer")),
            Some(Equal)
        );
        assert_eq!(
            compare_terms(&lit("2026-09-01", "date"), &lit("2026-09-24", "date")),
            Some(Less)
        );
        assert_eq!(
            compare_terms(&Term::string("a"), &Term::string("b")),
            Some(Less)
        );
        assert_eq!(
            compare_terms(&lit("false", "boolean"), &lit("true", "boolean")),
            Some(Less)
        );
        assert_eq!(
            compare_terms(&lit("1", "integer"), &Term::string("1")),
            None
        );
        assert_eq!(
            compare_terms(&lit("2026-09-01", "date"), &Term::string("2026-09-02")),
            None
        );
        assert_eq!(
            compare_terms(&Term::iri(ont("a")), &Term::iri(ont("b"))),
            None
        );
        assert_eq!(
            compare_terms(&lit("x", "integer"), &lit("1", "integer")),
            None
        );
    }

    #[test]
    fn core_components_evaluate_and_unknown_keys_are_malformed() {
        // Property-level `or` and `/` sequence paths now parse and evaluate as SHACL Core.
        let mut g = graph_with("a", None);
        let a = iri("contract", "a");
        let b = iri("contract", "b");
        g.insert(a.clone(), ont("a"), Term::iri(b.clone()));
        g.insert(b, ont("b"), Term::string("ok"));
        let seq_shape = shape(
            "entity: {type: pv-contract}\nshape:\n  properties:\n    - {path: 'ont:a/ont:b', minCount: 1}\n",
        );
        assert!(validate(&g, &[seq_shape]).conforms());

        let prop_or = shape(
            "entity: {type: pv-contract}\nshape:\n  properties:\n    - path: ont:id\n      or:\n        - {datatype: xsd:integer}\n        - {datatype: xsd:string}\n",
        );
        assert!(validate(&g, &[prop_or]).conforms());

        // Unknown legacy YAML node keys return Unsupported; unknown property keys return Malformed.
        let node_doc: serde_yaml::Value =
            serde_yaml::from_str("shape:\n  unknownKey: x\n").unwrap();
        assert!(matches!(
            parse_shape_with("t", &node_doc, &pv_map()),
            Err(ShapeError::Unsupported { .. })
        ));
        let prop_doc: serde_yaml::Value = serde_yaml::from_str(
            "entity: {type: pv-contract}\nshape:\n  properties: [{path: ont:x, unknownProp: true}]\n",
        )
        .unwrap();
        assert!(matches!(
            parse_shape_with("t", &prop_doc, &pv_map()),
            Err(ShapeError::Malformed { .. })
        ));

        // Non-string severity on a node shape is Malformed (not coerced to Violation).
        let bad_sev: serde_yaml::Value =
            serde_yaml::from_str("entity: {type: pv-contract}\nshape:\n  severity: 123\n").unwrap();
        assert!(matches!(
            parse_shape_with("t", &bad_sev, &pv_map()),
            Err(ShapeError::Malformed { .. })
        ));

        // NodeShape-level value constraints emit directly on sh:NodeShape in to_turtle (no sh:path <>).
        let node_val = shape("entity: {type: pv-contract}\nshape:\n  nodeKind: IRI\n");
        let ttl = to_turtle(&[node_val]);
        assert!(ttl.contains("sh:nodeKind sh:IRI"), "{ttl}");
        assert!(!ttl.contains("sh:path <>"), "{ttl}");

        // Property branch with only `disjoint` is recognized by `constrains`.
        let disj_branch = shape(
            "entity: {type: pv-contract}\nshape:\n  or:\n    - {properties: [{path: ont:a, disjoint: ont:b}]}\n",
        );
        assert!(validate(&g, &[disj_branch]).conforms());
    }

    /// SHACL-PATCH (#7365): `sh:minInclusive` / `maxInclusive` / `minExclusive` / `maxExclusive`, numeric.
    fn range_graph(v: Option<Term>) -> Graph {
        let mut g = Graph::new();
        let s = iri("part", "p");
        g.insert(s.clone(), RDF_TYPE, Term::iri(ont("Part")));
        if let Some(v) = v {
            g.insert(s, ont("n"), v);
        }
        g
    }

    fn num(v: &str, t: &str) -> Term {
        Term::typed(v, format!("{XSD_NS}{t}"))
    }

    fn range_components(facet: &str, bound: &str, v: Term) -> Vec<&'static str> {
        let s = shape(&format!(
            "shape:\n  targetClass: ont:Part\n  properties:\n    - {{path: ont:n, {facet}: {bound}}}\n"
        ));
        validate(&range_graph(Some(v)), &[s])
            .results
            .iter()
            .map(|r| r.component)
            .collect()
    }

    #[test]
    fn range_facets_accept_a_conforming_value_and_flag_a_violating_one() {
        // (facet, bound, conforming value, violating value) over integer, decimal and double values.
        let cases = [
            (
                "minInclusive",
                "5",
                num("5", "integer"),
                num("4", "integer"),
            ),
            (
                "minInclusive",
                "5",
                num("5.5", "decimal"),
                num("4.9", "decimal"),
            ),
            (
                "minInclusive",
                "5",
                num("5e0", "double"),
                num("4.99e0", "double"),
            ),
            (
                "maxInclusive",
                "5",
                num("5", "integer"),
                num("6", "integer"),
            ),
            (
                "maxInclusive",
                "5",
                num("4.5", "decimal"),
                num("5.1", "decimal"),
            ),
            (
                "maxInclusive",
                "5",
                num("5e0", "double"),
                num("5.01e0", "double"),
            ),
            (
                "minExclusive",
                "5",
                num("6", "integer"),
                num("5", "integer"),
            ),
            (
                "minExclusive",
                "5",
                num("5.1", "decimal"),
                num("5.0", "decimal"),
            ),
            (
                "minExclusive",
                "5",
                num("5.5e0", "double"),
                num("5e0", "double"),
            ),
            (
                "maxExclusive",
                "5",
                num("4", "integer"),
                num("5", "integer"),
            ),
            (
                "maxExclusive",
                "5",
                num("4.9", "decimal"),
                num("5.0", "decimal"),
            ),
            (
                "maxExclusive",
                "5",
                num("4.5e0", "double"),
                num("5e0", "double"),
            ),
            (
                "minInclusive",
                "0.5",
                num("1", "integer"),
                num("0", "integer"),
            ),
            (
                "maxInclusive",
                "-1",
                num("-2", "integer"),
                num("0", "integer"),
            ),
        ];
        for (facet, bound, ok, bad) in cases {
            assert!(
                range_components(facet, bound, ok.clone()).is_empty(),
                "{facet} {bound}: {ok:?} must conform"
            );
            assert_eq!(
                range_components(facet, bound, bad.clone()),
                vec![facet],
                "{facet} {bound}: {bad:?} must violate"
            );
        }
    }

    #[test]
    fn range_facets_flag_a_non_numeric_or_iri_value_and_every_value_is_checked() {
        for facet in [
            "minInclusive",
            "maxInclusive",
            "minExclusive",
            "maxExclusive",
        ] {
            assert_eq!(
                range_components(facet, "5", Term::string("5")),
                vec![facet],
                "{facet}: a string is not comparable"
            );
            assert_eq!(
                range_components(facet, "5", Term::iri(ont("x"))),
                vec![facet],
                "{facet}: an IRI is not comparable"
            );
        }
        let s = shape(
            "shape:\n  targetClass: ont:Part\n  properties:\n    - {path: ont:n, minInclusive: 0, maxInclusive: 9}\n",
        );
        let mut g = range_graph(Some(num("3", "integer")));
        g.insert(iri("part", "p"), ont("n"), num("12", "integer"));
        g.insert(iri("part", "p"), ont("n"), num("-1", "integer"));
        let r = validate(&g, &[s]);
        let mut c: Vec<_> = r.results.iter().map(|x| x.component).collect();
        c.sort_unstable();
        assert_eq!(c, vec!["maxInclusive", "minInclusive"], "{r:?}");
        let m = &r.results[0].message;
        assert!(
            m.contains("n:") || m.contains("ont:n") || m.contains('n'),
            "{m}"
        );
    }

    #[test]
    fn range_facets_parse_numbers_and_refuse_a_non_number_bound() {
        for facet in [
            "minInclusive",
            "maxInclusive",
            "minExclusive",
            "maxExclusive",
        ] {
            for good in ["5", "-3", "2.5", "1e3"] {
                let yaml = format!(
                    "shape:\n  targetClass: ont:Part\n  properties:\n    - {{path: ont:n, {facet}: {good}}}\n"
                );
                let doc: serde_yaml::Value = serde_yaml::from_str(&yaml).unwrap();
                assert!(
                    parse_shape_with("t", &doc, &pv_map()).is_ok(),
                    "{facet}: {good} must parse"
                );
            }
            for bad in ["\"five\"", "true", "[1]", ".nan", ".inf", "null"] {
                let yaml = format!(
                    "shape:\n  targetClass: ont:Part\n  properties:\n    - {{path: ont:n, {facet}: {bad}}}\n"
                );
                let doc: serde_yaml::Value = serde_yaml::from_str(&yaml).unwrap();
                assert!(
                    matches!(
                        parse_shape_with("t", &doc, &pv_map()),
                        Err(ShapeError::Malformed { what, .. }) if what.contains(facet)
                    ),
                    "{facet}: {bad} must be Malformed, naming the facet"
                );
            }
        }
    }

    #[test]
    fn range_facets_are_exported_to_turtle() {
        let s = shape(
            "shape:\n  targetClass: ont:Part\n  properties:\n    - {path: ont:n, minInclusive: 1, maxInclusive: 9, minExclusive: 0.5, maxExclusive: 10}\n",
        );
        let t = to_turtle(&[s]);
        for want in [
            "sh:minInclusive \"1\"^^<http://www.w3.org/2001/XMLSchema#integer>",
            "sh:maxInclusive \"9\"^^<http://www.w3.org/2001/XMLSchema#integer>",
            "sh:minExclusive \"0.5\"^^<http://www.w3.org/2001/XMLSchema#double>",
            "sh:maxExclusive \"10\"^^<http://www.w3.org/2001/XMLSchema#integer>",
        ] {
            assert!(t.contains(want), "missing {want} in {t}");
        }
    }

    #[test]
    fn logical_components_evaluate_beside_range_facets_and_unknown_keys_are_malformed() {
        let g = range_graph(Some(num("5", "integer")));
        let s = shape(
            "shape:\n  targetClass: ont:Part\n  properties:\n    - path: ont:n\n      minInclusive: 1\n      and:\n        - {datatype: xsd:integer}\n        - {maxInclusive: 10}\n      not: {in: [0]}\n      xone:\n        - {minInclusive: 5}\n        - {maxExclusive: 2}\n",
        );
        assert!(validate(&g, &[s]).conforms());

        for yaml in [
            "entity: {type: pv-contract}\nshape:\n  properties: [{path: ont:x, sparql: {}}]\n",
            "entity: {type: pv-contract}\nshape:\n  properties: [{path: 'ont:a|ont:b', minInclusive: 1}]\n",
        ] {
            let doc: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
            assert!(
                matches!(parse_shape_with("t", &doc, &pv_map()), Err(ShapeError::Malformed { .. })),
                "{yaml}: expected Malformed"
            );
        }
    }

    /// #7366 lane findings: an ill-formed literal for its datatype is not in range, and the comparison is exact.
    #[test]
    fn range_facets_refuse_ill_formed_literals_for_their_datatype() {
        for (v, t) in [
            ("1.5", "integer"),
            ("INF", "integer"),
            ("INF", "decimal"),
            ("1e2", "decimal"),
            ("inf", "double"),
            ("300", "byte"),
            ("NaN", "decimal"),
        ] {
            for facet in [
                "minInclusive",
                "maxInclusive",
                "minExclusive",
                "maxExclusive",
            ] {
                let bound = if facet.starts_with("min") {
                    "0"
                } else {
                    "1000"
                };
                assert_eq!(
                    range_components(facet, bound, num(v, t)),
                    vec![facet_name(facet)],
                    "{v}^^{t} vs {facet}"
                );
            }
        }
        // Well-formed forms still conform.
        assert!(range_components("minInclusive", "0", num("INF", "double")).is_empty());
        assert!(range_components("minInclusive", "0", num(" 7 ", "integer")).is_empty());
    }

    fn facet_name(f: &str) -> &'static str {
        match f {
            "minInclusive" => "minInclusive",
            "maxInclusive" => "maxInclusive",
            "minExclusive" => "minExclusive",
            _ => "maxExclusive",
        }
    }

    #[test]
    fn range_comparison_is_exact_for_integer_and_decimal() {
        use std::cmp::Ordering::{Equal, Greater, Less};
        // decimal one ulp-of-f64 above an integer bound
        assert_eq!(
            compare_terms(&num("5.0000000000000004", "decimal"), &num("5", "integer")),
            Some(Greater)
        );
        assert_eq!(
            compare_terms(
                &num("9007199254740992.5", "decimal"),
                &num("9007199254740992", "integer")
            ),
            Some(Greater)
        );
        assert_eq!(
            compare_terms(
                &num("9007199254740993", "integer"),
                &num("9007199254740992", "integer")
            ),
            Some(Greater)
        );
        assert_eq!(
            compare_terms(
                &num("9007199254740993", "integer"),
                &num("9007199254740992.0", "decimal")
            ),
            Some(Greater)
        );
        assert_eq!(
            compare_terms(&num("1.50", "decimal"), &num("1.5", "decimal")),
            Some(Equal)
        );
        assert_eq!(
            compare_terms(&num("-0.0", "decimal"), &num("0", "integer")),
            Some(Equal)
        );
        assert_eq!(
            compare_terms(&num("-1.5", "decimal"), &num("-1.25", "decimal")),
            Some(Less)
        );
        // end to end: exclusive bound just above/below
        assert_eq!(
            range_components("minExclusive", "5", num("5.0000000000000004", "decimal")),
            Vec::<&str>::new()
        );
        assert_eq!(
            range_components(
                "maxInclusive",
                "9007199254740992",
                num("9007199254740992.5", "decimal")
            ),
            vec!["maxInclusive"]
        );
    }

    /// FALSIFY-SHP-003: SHACL Core logical operators (`and`, `or`, `not`, `xone`) evaluate on
    /// both node and property shapes; non-Core `sparql` key in YAML is rejected as Unsupported.
    #[test]
    fn sparql_and_logical_core_components_evaluate_and_yaml_sparql_is_unsupported() {
        let g = graph_with("a", None);
        let s = shape(
            "entity: {type: pv-contract}\nshape:\n  and:\n    - {properties: [{path: ont:id, minCount: 1}]}\n  xone:\n    - {properties: [{path: ont:id, datatype: xsd:string}]}\n    - {properties: [{path: ont:id, datatype: xsd:integer}]}\n",
        );
        assert!(validate(&g, &[s]).conforms());

        let doc: serde_yaml::Value =
            serde_yaml::from_str("entity: {type: pv-contract}\nshape:\n  sparql: {}\n").unwrap();
        assert!(matches!(
            parse_shape_with("t", &doc, &pv_map()),
            Err(ShapeError::Unsupported { .. })
        ));
    }

    #[test]
    fn unsupported_components_in_yaml_are_refused_by_name() {
        for (yaml, want) in [
            ("shape:\n  targetNode: ont:x\n", "targetNode"),
            (
                "entity: {type: pv-contract}\nshape:\n  sparql: {}\n",
                "sparql",
            ),
        ] {
            let doc: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
            match parse_shape_with("t", &doc, &pv_map()) {
                Err(ShapeError::Unsupported { component, .. }) => assert_eq!(component, want),
                other => panic!("expected Unsupported({want}), got {other:?}"),
            }
        }
    }

    #[test]
    fn a_shape_with_no_target_and_no_pv_contract_entity_is_malformed() {
        let doc: serde_yaml::Value = serde_yaml::from_str("shape:\n  properties: []\n").unwrap();
        assert!(matches!(
            parse_shape_with("t", &doc, &pv_map()),
            Err(ShapeError::Malformed { .. })
        ));
        let doc: serde_yaml::Value =
            serde_yaml::from_str("shape:\n  targetClass: ont:Contract\n  properties: []\n")
                .unwrap();
        assert_eq!(
            parse_shape_with("t", &doc, &pv_map())
                .unwrap()
                .unwrap()
                .target_class,
            ont("Contract")
        );
    }

    #[test]
    fn turtle_export_is_deterministic_and_names_every_component() {
        let s = shape(BASE);
        let t1 = to_turtle(std::slice::from_ref(&s));
        let t2 = to_turtle(std::slice::from_ref(&s));
        assert_eq!(t1, t2);
        for want in [
            "sh:NodeShape",
            "sh:targetClass",
            "sh:minCount 1",
            "sh:maxCount 1",
            "sh:pattern",
            "sh:in ( \"kernel\" \"pattern\" )",
        ] {
            assert!(t1.contains(want), "{want}\n{t1}");
        }
    }

    #[test]
    fn in_entry_types_each_yaml_scalar_by_its_own_kind() {
        let e = |y: &str| {
            let v: serde_yaml::Value = serde_yaml::from_str(y).expect("yaml");
            let x = in_entry(&v);
            (x.lexical, x.datatype)
        };
        let xsd = |t: &str| format!("{XSD_NS}{t}");
        assert_eq!(e("7"), ("7".to_string(), xsd("integer")));
        assert_eq!(e("1.5"), ("1.5".to_string(), xsd("double")));
        assert_eq!(e("true"), ("true".to_string(), xsd("boolean")));
        assert_eq!(e("false"), ("false".to_string(), xsd("boolean")));
        assert_eq!(e("a"), ("a".to_string(), XSD_STRING_IRI.to_string()));
        assert_eq!(e("[1]"), (String::new(), XSD_STRING_IRI.to_string()));
    }

    #[test]
    fn well_formed_checks_each_xsd_type_it_names() {
        let wf = |v: &str, t: &str| well_formed(v, &format!("{XSD_NS}{t}"));
        // boolean
        assert!(wf("true", "boolean") && wf("0", "boolean"));
        assert!(!wf("yes", "boolean"));
        // decimal
        assert!(wf("1.5", "decimal") && wf("-2", "decimal"));
        assert!(!wf("abc", "decimal"));
        // double / float
        for t in ["double", "float"] {
            assert!(wf("1.5e3", t) && wf("INF", t) && wf("-INF", t) && wf("NaN", t));
            assert!(!wf("abc", t) && !wf("", t));
        }
        // date / dateTime
        assert!(wf("2026-01-02", "date"));
        assert!(!wf("nope", "date"));
        assert!(wf("2026-01-02T10:11:12", "dateTime"));
        assert!(!wf("nope", "dateTime"));
        // non-xsd datatype and unknown local names are taken as well-formed
        assert!(well_formed("x", "http://example.org/t"));
        assert!(wf("anything", "anyURI"));
    }

    #[test]
    fn integer_types_enforce_their_exact_bounds() {
        let wf = |v: &str, t: &str| well_formed(v, &format!("{XSD_NS}{t}"));
        let cases: [(&str, &str, &str); 14] = [
            ("integer", "170141183460469231731687303715884105727", "x"),
            ("long", "9223372036854775807", "9223372036854775808"),
            ("int", "2147483647", "2147483648"),
            ("short", "32767", "32768"),
            ("byte", "127", "128"),
            ("nonNegativeInteger", "0", "-1"),
            ("positiveInteger", "1", "0"),
            ("nonPositiveInteger", "0", "1"),
            ("negativeInteger", "-1", "0"),
            (
                "unsignedLong",
                "18446744073709551615",
                "18446744073709551616",
            ),
            ("unsignedInt", "4294967295", "4294967296"),
            ("unsignedShort", "65535", "65536"),
            ("unsignedByte", "255", "256"),
            ("unsignedByte", "0", "-1"),
        ];
        for (t, ok, bad) in cases {
            assert!(wf(ok, t), "{ok} is a valid xsd:{t}");
            assert!(!wf(bad, t), "{bad} is not a valid xsd:{t}");
        }
        assert!(wf("-32768", "short") && !wf("-32769", "short"));
        assert!(wf("-128", "byte") && !wf("-129", "byte"));
        assert!(wf("-9223372036854775808", "long") && !wf("-9223372036854775809", "long"));
        assert!(wf("-2147483648", "int") && !wf("-2147483649", "int"));
        assert!(wf("-5", "negativeInteger") && wf("-5", "nonPositiveInteger"));
        assert!(wf("-170141183460469231731687303715884105728", "integer"));
        assert!(wf(
            "170141183460469231731687303715884105727",
            "nonNegativeInteger"
        ));
        assert!(wf(
            "170141183460469231731687303715884105727",
            "positiveInteger"
        ));
        assert!(wf(
            "-170141183460469231731687303715884105728",
            "nonPositiveInteger"
        ));
        assert!(wf(
            "-170141183460469231731687303715884105728",
            "negativeInteger"
        ));
    }

    #[test]
    fn is_decimal_requires_digits_one_dot_and_only_digits() {
        for ok in ["1", "1.5", ".5", "5.", "+1", "-1.25"] {
            assert!(is_decimal(ok), "{ok}");
        }
        for bad in [
            "", ".", "+", "-", "1.2.3", "a", "1a", "1.a", "--1", "a.5", "1,5",
        ] {
            assert!(!is_decimal(bad), "{bad}");
        }
    }

    #[test]
    fn prefixes_expand_by_the_stated_rule() {
        assert_eq!(expand("ont:id"), "https://ont.paiml.dev/v1alpha1/id");
        assert_eq!(
            expand("xsd:integer"),
            "http://www.w3.org/2001/XMLSchema#integer"
        );
        assert_eq!(
            expand("readme:kind"),
            "https://ont.paiml.dev/v1alpha1/readme/kind"
        );
        assert_eq!(expand("https://x/y"), "https://x/y");
        assert_eq!(short("https://ont.paiml.dev/v1alpha1/id"), "ont:id");
    }

    // SHACL-PATCH (#7365) review round 2: arbitrary-width integers on the whole facet path.
    const TWO_64: &str = "18446744073709551616";
    const TWO_64_P1: &str = "18446744073709551617";
    const TWO_127: &str = "170141183460469231731687303715884105728";

    fn wide_components(facet: &str, bound: &str, v: Term) -> Vec<&'static str> {
        let yaml = format!(
            "shape:\n  targetClass: ont:Part\n  properties:\n    - {{path: ont:n, {facet}: {bound}}}\n"
        );
        let doc = serde_yaml::from_str::<serde_yaml::Value>(&yaml).unwrap();
        let s = parse_shape_with("t", &doc, &pv_map()).unwrap().unwrap();
        validate(&range_graph(Some(v)), &[s])
            .results
            .iter()
            .map(|r| r.component)
            .collect()
    }

    #[test]
    fn wide_integer_bounds_compare_exactly_at_every_width() {
        let none = Vec::<&str>::new();
        let huge = format!("1{}", "0".repeat(40)); // beyond u128
        let huge_p1 = format!("1{}1", "0".repeat(39));
        let cases = [
            // (facet, bound, value, conforms)
            (
                "minExclusive",
                TWO_64.to_string(),
                TWO_64_P1.to_string(),
                true,
            ),
            (
                "minExclusive",
                TWO_64.to_string(),
                TWO_64.to_string(),
                false,
            ),
            (
                "maxExclusive",
                TWO_64_P1.to_string(),
                TWO_64.to_string(),
                true,
            ),
            ("minInclusive", TWO_64.to_string(), TWO_64.to_string(), true),
            (
                "minExclusive",
                "-9223372036854775809".to_string(),
                "-9223372036854775808".to_string(),
                true,
            ),
            (
                "maxExclusive",
                "-9223372036854775809".to_string(),
                "-9223372036854775809".to_string(),
                false,
            ),
            ("minExclusive", huge.clone(), huge_p1.clone(), true),
            ("minExclusive", huge.clone(), huge.clone(), false),
            ("maxInclusive", huge.clone(), huge_p1, false),
        ];
        for (facet, bound, value, ok) in cases {
            for style in [format!("{{integer: \"{bound}\"}}")] {
                let got = wide_components(&facet, &style, num(&value, "integer"));
                assert_eq!(got.is_empty(), ok, "{facet} {style} vs {value}: {got:?}");
            }
        }
        assert_eq!(none, Vec::<&str>::new());
    }

    #[test]
    fn exact_bound_wrapper_is_validated() {
        for bad in [
            "{integer: \"abc\"}",
            "{integer: 5}",
            "{decimal: \"1e3\"}",
            "{foo: \"5\"}",
            "{integer: \"5\", decimal: \"5\"}",
        ] {
            let yaml = format!(
                "shape:\n  targetClass: ont:Part\n  properties:\n    - {{path: ont:n, minInclusive: {bad}}}\n"
            );
            let doc = serde_yaml::from_str::<serde_yaml::Value>(&yaml).unwrap();
            assert!(
                matches!(
                    parse_shape_with("t", &doc, &pv_map()),
                    Err(ShapeError::Malformed { .. })
                ),
                "{bad} must be malformed"
            );
        }
        assert!(wide_components(
            "minInclusive",
            "{decimal: \"0.1000000000000000000000001\"}",
            num("0.1000000000000000000000001", "decimal")
        )
        .is_empty());
        assert!(!wide_components(
            "minInclusive",
            "{decimal: \"0.1000000000000000000000001\"}",
            num("0.1", "decimal")
        )
        .is_empty());
    }

    #[test]
    fn bare_number_beyond_u64_is_a_double_not_an_exact_integer() {
        // Documented limit: a bare YAML number is exact only for i64/u64. Past that serde_yaml hands the
        // parser an f64, so the bound is an `xsd:double` (compared in f64) and never an exact `xsd:integer`.
        let bound = |yaml: &str| {
            let doc: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
            let pm = doc.as_mapping().unwrap().clone();
            numeric_bound("t", &pm, "minInclusive")
        };
        let exact = bound(&format!("minInclusive: {}", u64::MAX))
            .unwrap()
            .unwrap();
        assert!(matches!(&exact, Term::Literal { datatype, .. } if datatype.ends_with("#integer")));
        for wide in ["1e30", "100000000000000000000000000000000000000000.0"] {
            let t = bound(&format!("minInclusive: {wide}")).unwrap().unwrap();
            assert!(
                matches!(&t, Term::Literal { datatype, .. } if datatype.ends_with("#double")),
                "{wide}: {t:?}"
            );
        }
        // the typed form is the only exact way past u64/i64
        let t = bound(&format!("minInclusive: {{integer: \"{TWO_64}\"}}"))
            .unwrap()
            .unwrap();
        assert!(
            matches!(&t, Term::Literal { value, datatype, .. } if value == TWO_64 && datatype.ends_with("#integer"))
        );
    }

    #[test]
    fn integer_derived_types_are_unbounded_in_their_open_direction() {
        let wf = |v: &str, t: &str| well_formed(v, &format!("{XSD_NS}{t}"));
        let neg_huge = format!("-{TWO_127}0");
        let huge = format!("{TWO_127}0");
        assert!(wf(TWO_127, "nonNegativeInteger") && wf(&huge, "nonNegativeInteger"));
        assert!(
            wf(&huge, "positiveInteger")
                && !wf("0", "positiveInteger")
                && !wf("+000", "positiveInteger")
        );
        assert!(
            wf(&neg_huge, "nonPositiveInteger")
                && wf("-0", "nonPositiveInteger")
                && !wf(&huge, "nonPositiveInteger")
        );
        assert!(
            wf(&neg_huge, "negativeInteger")
                && !wf("-0", "negativeInteger")
                && !wf("1", "negativeInteger")
        );
        assert!(wf("-0", "nonNegativeInteger") && !wf(&neg_huge, "nonNegativeInteger"));
        assert!(
            !wf("", "nonNegativeInteger")
                && !wf("+", "positiveInteger")
                && !wf("1.5", "nonNegativeInteger")
        );
        // bounded types stay bounded
        assert!(!wf(&huge, "unsignedLong") && !wf(&huge, "long"));
        // and they order exactly against a wide bound
        assert_eq!(
            range_components("minInclusive", "0", num(TWO_127, "nonNegativeInteger")),
            Vec::<&str>::new()
        );
    }

    #[test]
    fn blank_object_fails_lexical_and_formats_in_max_count() {
        let yaml = r#"
shape:
  targetClass: ont:Thing
  properties:
    - path: ont:label
      maxCount: 0
      in: ["ok"]
      pattern: "^ok$"
      minLength: 1
      maxLength: 5
"#;
        let shapes = parse_shapes_str("blank-check", yaml).unwrap();
        let mut g = Graph::new();
        g.insert("urn:x", RDF_TYPE, Term::iri(ont("Thing")));
        g.insert("urn:x", ont("label"), Term::blank(7));
        let report = validate(&g, &shapes);
        let comps: BTreeSet<&str> = report.results.iter().map(|r| r.component).collect();
        assert_eq!(
            comps,
            BTreeSet::from(["maxCount", "in", "pattern", "minLength", "maxLength"])
        );
        assert!(report.results.iter().all(|r| r.message.contains("_:b7")));
    }

    #[test]
    fn blank_subject_target_class_is_validated_as_focus_node() {
        let yaml = r#"
shape:
  targetClass: ont:Thing
  properties:
    - path: ont:name
      minCount: 1
"#;
        let shapes = parse_shapes_str("blank-class", yaml).unwrap();
        let mut alloc = crate::ontology::rdf::BlankAllocator::new();
        let bad = alloc.fresh();
        let ok = alloc.fresh();

        let mut g = Graph::new();
        g.insert_term(bad.clone(), RDF_TYPE, Term::iri(ont("Thing")));
        g.insert_term(ok.clone(), RDF_TYPE, Term::iri(ont("Thing")));
        g.insert_term(ok, ont("name"), Term::string("present"));

        let report = validate(&g, &shapes);
        assert_eq!(
            report.focus_nodes_n, 2,
            "both blank-node subjects must be focus nodes"
        );
        assert!(
            !report.conforms(),
            "missing required property on blank focus node must fail"
        );
        assert_eq!(report.results.len(), 1, "{:#?}", report.results);
        assert_eq!(report.results[0].focus, bad.to_string());
        assert_eq!(report.results[0].component, "minCount");
    }

    #[test]
    fn blank_subject_target_subjects_of_is_validated_as_focus_node() {
        let yaml = r#"
shape:
  targetSubjectsOf: ont:tag
  properties:
    - path: ont:tag
      pattern: "^ok$"
"#;
        let shapes = parse_shapes_str("blank-subjects-of", yaml).unwrap();
        let mut g = Graph::new();
        g.insert_term(Term::blank(3), ont("tag"), Term::string("bad"));

        let report = validate(&g, &shapes);
        assert_eq!(report.focus_nodes_n, 1);
        assert!(!report.conforms());
        assert_eq!(report.results.len(), 1, "{:#?}", report.results);
        assert_eq!(report.results[0].focus, "_:b3");
        assert_eq!(report.results[0].component, "pattern");
    }

    #[test]
    fn blank_subject_subclass_closed_pairs_logic_and_nested_constraints() {
        // 1. Blank subclass in rdfs:subClassOf + blank instance, closed shape, equals, lessThan, or/not.
        let yaml = r#"
shape:
  targetClass: ont:Parent
  closed: true
  properties:
    - path: ont:lo
      minCount: 1
      lessThan: ont:hi
    - path: ont:hi
      minCount: 1
      equals: ont:mirror
    - path: ont:mirror
      minCount: 1
  not:
    properties:
      - path: ont:lo
        hasValue: 99
"#;
        let shapes = parse_shapes_str("blank-rich", yaml).unwrap();
        let mut g = Graph::new();
        let sub = Term::blank(10);
        let b = Term::blank(11);
        g.insert_term(sub.clone(), RDFS_SUBCLASS_OF, Term::iri(ont("Parent")));
        g.insert_term(b.clone(), RDF_TYPE, sub);
        g.insert_term(b.clone(), ont("lo"), Term::integer(99));
        g.insert_term(b.clone(), ont("hi"), Term::integer(5));
        g.insert_term(b.clone(), ont("mirror"), Term::integer(6));
        g.insert_term(b.clone(), ont("extra"), Term::string("undeclared"));

        let report = validate(&g, &shapes);
        assert_eq!(report.focus_nodes_n, 1);
        let comps: BTreeSet<&str> = report.results.iter().map(|r| r.component).collect();
        assert_eq!(
            comps,
            BTreeSet::from(["lessThan", "equals", "closed", "not"]),
            "{:#?}",
            report.results
        );
        assert!(report.results.iter().all(|r| r.focus == "_:b11"));

        // 2. Blank node as value of sh:class, sh:node, sh:qualifiedValueShape, and sequence path.
        let val_yaml = r#"
shape:
  targetClass: ont:Owner
  properties:
    - path: ont:ref
      class: ont:Parent
      node:
        properties:
          - path: ont:label
            minCount: 1
      qualifiedValueShape:
        properties:
          - path: ont:label
            hasValue: "good"
      qualifiedMinCount: 1
    - path: [ont:ref, ont:label]
      minCount: 1
      hasValue: "good"
"#;
        let val_shapes = parse_shapes_str("blank-value", val_yaml).unwrap();
        let mut vg = Graph::new();
        let sub2 = Term::blank(20);
        let child = Term::blank(21);
        vg.insert_term(sub2.clone(), RDFS_SUBCLASS_OF, Term::iri(ont("Parent")));
        vg.insert("urn:owner", RDF_TYPE, Term::iri(ont("Owner")));
        vg.insert("urn:owner", ont("ref"), child.clone());
        vg.insert_term(child.clone(), RDF_TYPE, sub2);
        vg.insert_term(child, ont("label"), Term::string("good"));

        let vreport = validate(&vg, &val_shapes);
        assert_eq!(vreport.focus_nodes_n, 1);
        assert!(vreport.conforms(), "{:#?}", vreport.results);

        // Violating blank-node value for sh:class, sh:node, sh:qualifiedValueShape, and sequence path.
        let mut vg_bad = Graph::new();
        let bad_child = Term::blank(22);
        vg_bad.insert("urn:owner", RDF_TYPE, Term::iri(ont("Owner")));
        vg_bad.insert("urn:owner", ont("ref"), bad_child);
        let bad_report = validate(&vg_bad, &val_shapes);
        assert_eq!(bad_report.focus_nodes_n, 1);
        let bad_comps: BTreeSet<&str> = bad_report.results.iter().map(|r| r.component).collect();
        assert!(
            bad_comps.contains("class")
                && bad_comps.contains("node")
                && bad_comps.contains("qualifiedMinCount")
                && bad_comps.contains("minCount"),
            "{:#?}",
            bad_report.results
        );
        assert!(
            bad_report
                .results
                .iter()
                .any(|r| r.component == "node" && r.message.contains("_:b22")),
            "{:#?}",
            bad_report.results
        );
    }
}
