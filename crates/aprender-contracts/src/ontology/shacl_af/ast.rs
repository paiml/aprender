//! PVSHACL-002 Phase 3 PR-1 — W3C SHACL-AF 6-pillar AST, authority boundary, and canonical DAG blank-node derivation.
//!
//! All collections use deterministic [`BTreeMap`]/[`BTreeSet`] iteration (zero `HashMap`/`HashSet`),
//! zero `unsafe`, and zero `.unwrap()`/`.expect()` in production code.

use crate::ontology::path::PropertyPath;
use crate::ontology::rdf::{Term, RDF_TYPE};
use crate::ontology::shacl_verdict::ShaclVerdict;
use std::collections::{BTreeMap, BTreeSet};

/// Maximum nesting depth allowed for any RDF-encoded SHACL-AF `NodeExpr` (F7).
pub const MAX_AF_EXPR_DEPTH: usize = 32;
/// Maximum total AST nodes allowed across any RDF-encoded SHACL-AF `NodeExpr` (F7).
pub const MAX_AF_EXPR_NODES: usize = 4_096;

/// Category of static SHACL-AF parse, safety, or stratification refusal (PVSHACL-002 F3/F7/F8/F10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AfRefusalKind {
    /// RDF-encoded `NodeExpr` graph contains a cycle.
    CyclicNodeExpr,
    /// `NodeExpr` nesting depth exceeds [`MAX_AF_EXPR_DEPTH`].
    ExprDepthExceeded,
    /// `NodeExpr` total node count exceeds [`MAX_AF_EXPR_NODES`].
    ExprNodeBudgetExceeded,
    /// RDF list inside a SHACL-AF declaration is cyclic or malformed.
    CyclicRdfList,
    /// `sh:Function` call graph contains a direct or mutual recursion cycle.
    RecursiveFunctionCycle,
    /// Signed predicate dependency graph contains a negative cycle (unstratifiable).
    UnstratifiableNegativeCycle,
    /// Explicit `sh:order` contradicts stratified dependency order within the same node shape.
    OrderStratumConflict,
    /// Non-allowlisted construct (aggregate, minus, if, order/limit/offset, function, builtin,
    /// CONSTRUCT blank node, or target-predicate write) used inside a recursive SCC stratum (F8).
    NonAllowlistedInRecursiveScc,
    /// Rule head uses a dynamic or non-constant predicate (`?p` or non-constant `sh:predicate`).
    DynamicHeadPredicate,
    /// Rule head writes to an unauthorized or authoritative predicate/base class (F10).
    UnauthorizedRuleHead,
    /// Rule head writes to a predicate read by a target declaration (F8/F10).
    TargetPredicateWrite,
    /// `sh:resultAnnotation` is missing a single IRI `sh:annotationProperty`.
    MissingAnnotationProperty,
    /// Forbidden SPARQL construct (`SAMPLE`, `SERVICE`, `RAND`, `UUID`, `STRUUID`, `NOW`, update).
    ForbiddenSparqlConstruct,
    /// Shared evaluation step, derived-triple, iteration, or string-size budget exhausted (F6/F16).
    BudgetExhausted,
    /// Unsupported, unimplemented, or misplaced/orphaned SHACL-AF construct (fail closed, exit 3).
    UnsupportedAfConstruct,
    /// Malformed SHACL-AF declaration in the shapes graph.
    MalformedAfDeclaration,
}

/// Error returned when parsing or statically stratifying a SHACL-AF program.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("[{kind:?}] {detail}")]
pub struct AfError {
    pub kind: AfRefusalKind,
    pub detail: String,
}

impl AfError {
    /// Construct a new [`AfError`].
    #[must_use]
    pub fn new(kind: AfRefusalKind, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
        }
    }

    /// Map this error into the 4-state [`ShaclVerdict`] lattice (F3).
    ///
    /// All static safety, acyclicity, authority, and stratification refusals map to
    /// [`ShaclVerdict::Refused`] (exit `3`) so `Refused(3)` strictly dominates `Malformed(2)`.
    #[must_use]
    pub const fn verdict(&self) -> ShaclVerdict {
        match self.kind {
            AfRefusalKind::MalformedAfDeclaration => ShaclVerdict::Malformed,
            _ => ShaclVerdict::Refused,
        }
    }

    /// Process exit code (`3` for refusal, `2` for malformed).
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        self.verdict().exit_code()
    }
}

/// Pillar 1: W3C SHACL-AF custom target declaration (`sh:target`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CustomTarget {
    /// `sh:SPARQLTarget` with a `sh:select` query.
    SparqlTarget {
        id: Term,
        owning_shape: Term,
        select: String,
        prefixes: BTreeMap<String, String>,
    },
    /// `sh:SPARQLTargetType` invocation with pre-bound parameter values.
    SparqlTargetType {
        id: Term,
        owning_shape: Term,
        target_type: Term,
        params: BTreeMap<String, Term>,
    },
    /// Node-expression custom target.
    NodeExprTarget {
        id: Term,
        owning_shape: Term,
        expr: NodeExpr,
    },
}

impl CustomTarget {
    /// Return the owning SHACL shape term for this custom target.
    #[must_use]
    pub const fn owning_shape(&self) -> &Term {
        match self {
            Self::SparqlTarget { owning_shape, .. }
            | Self::SparqlTargetType { owning_shape, .. }
            | Self::NodeExprTarget { owning_shape, .. } => owning_shape,
        }
    }
}

/// Pillar 2: W3C SHACL-AF result annotation (`sh:resultAnnotation`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResultAnnotation {
    /// Required single IRI (`sh:annotationProperty`).
    pub annotation_property: String,
    /// Optional SPARQL variable name (`sh:annotationVarName`).
    pub var_name: Option<String>,
    /// Optional static annotation value (`sh:annotationValue`).
    pub value: Option<Term>,
}

/// Body of a Pillar 3 `sh:Function` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FunctionBody {
    /// Node-expression function body (`sh:bodyExpression`).
    BodyExpr(NodeExpr),
    /// `sh:SPARQLFunction` with `sh:select`.
    SparqlSelect {
        select: String,
        prefixes: BTreeMap<String, String>,
    },
    /// `sh:SPARQLFunction` with `sh:ask`.
    SparqlAsk {
        ask: String,
        prefixes: BTreeMap<String, String>,
    },
}

/// Pillar 3: W3C SHACL-AF function declaration (`sh:Function` / `sh:SPARQLFunction`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaclFunction {
    pub id: Term,
    pub params: Vec<String>,
    pub return_type: Option<String>,
    pub body: FunctionBody,
}

/// Pillar 4: W3C SHACL-AF node expression AST (acyclic, bounded depth/nodes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeExpr {
    /// Focus node (`sh:this`).
    This,
    /// Constant RDF term.
    Constant(Term),
    /// Property path evaluation (`sh:path` with optional `sh:nodes` input; defaults to `sh:this`).
    Path {
        path: PropertyPath,
        nodes: Option<Box<NodeExpr>>,
    },
    /// Shape filter (`sh:filterShape` over `sh:nodes`).
    FilterShape { shape: Term, nodes: Box<NodeExpr> },
    /// SHACL function invocation.
    FunctionCall { func: Term, args: Vec<NodeExpr> },
    /// Set union (`sh:union`).
    Union(Vec<NodeExpr>),
    /// Set intersection (`sh:intersection`).
    Intersection(Vec<NodeExpr>),
    /// Set difference (`sh:minus`).
    Minus {
        left: Box<NodeExpr>,
        right: Box<NodeExpr>,
    },
    /// Deduplication (`sh:distinct`).
    Distinct(Box<NodeExpr>),
    /// Count aggregate (`sh:count`).
    Count(Box<NodeExpr>),
    /// Minimum aggregate (`sh:min`).
    Min(Box<NodeExpr>),
    /// Maximum aggregate (`sh:max`).
    Max(Box<NodeExpr>),
    /// Sum aggregate (`sh:sum`).
    Sum(Box<NodeExpr>),
    /// Deterministic sorted string concatenation (`sh:groupConcat`).
    GroupConcat {
        nodes: Box<NodeExpr>,
        separator: Option<String>,
    },
    /// Ordering (`sh:orderBy`).
    OrderBy {
        nodes: Box<NodeExpr>,
        expr: Box<NodeExpr>,
        desc: bool,
    },
    /// Cardinality limit (`sh:limit`).
    Limit { nodes: Box<NodeExpr>, count: u64 },
    /// Offset slice (`sh:offset`).
    Offset { nodes: Box<NodeExpr>, count: u64 },
    /// Non-emptiness check (`sh:exists`).
    Exists(Box<NodeExpr>),
    /// Conditional branch (`sh:if` / `sh:then` / `sh:else`).
    If {
        cond: Box<NodeExpr>,
        then_branch: Box<NodeExpr>,
        else_branch: Box<NodeExpr>,
    },
}

/// Pillar 5: W3C SHACL-AF expression constraint (`sh:expression`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpressionConstraint {
    pub shape_id: Term,
    pub expr: NodeExpr,
    pub messages: Vec<String>,
    pub annotations: Vec<ResultAnnotation>,
}

/// Body of a Pillar 6 SHACL-AF inference rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuleBody {
    /// `sh:TripleRule` with `sh:subject`, `sh:predicate`, `sh:object` node expressions.
    TripleRule {
        subject: Box<NodeExpr>,
        predicate: Box<NodeExpr>,
        object: Box<NodeExpr>,
    },
    /// `sh:SPARQLRule` with a `sh:construct` query.
    SparqlRule {
        construct: String,
        prefixes: BTreeMap<String, String>,
    },
}

/// Pillar 6: W3C SHACL-AF inference rule (`sh:rule`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AfRule {
    pub id: Term,
    pub owning_shape: Term,
    /// Exact fixed-point `sh:order * 1_000_000` (defaults to `0`).
    pub order_micros: i64,
    pub deactivated: bool,
    pub conditions: Vec<Term>,
    pub body: RuleBody,
}

/// Deterministic rule execution sort key (F9): `(stratum, order_micros, shape_id, rule_id)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct RuleSortKey {
    pub stratum: usize,
    pub order_micros: i64,
    pub shape_id: Term,
    pub rule_id: Term,
}

/// Parsed, acyclicity-validated SHACL-AF declarations extracted from a shapes graph.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct AfDocument {
    pub targets: Vec<CustomTarget>,
    pub annotations: BTreeMap<Term, Vec<ResultAnnotation>>,
    pub functions: BTreeMap<Term, ShaclFunction>,
    pub expr_constraints: Vec<ExpressionConstraint>,
    pub rules: Vec<AfRule>,
}

/// Predicate + class-level anti-laundering authority boundary (PVSHACL-002 F10).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorityPolicy {
    /// Namespace prefixes permitted for derived rule-head predicates and `rdf:type` derived classes.
    pub allowed_derived_prefixes: BTreeSet<String>,
    /// Authoritative predicates that rules may NEVER emit.
    pub forbidden_predicates: BTreeSet<String>,
    /// Authoritative base classes that rules may NEVER emit as `rdf:type` objects.
    pub forbidden_base_classes: BTreeSet<String>,
}

impl Default for AuthorityPolicy {
    fn default() -> Self {
        let allowed_derived_prefixes = [
            "https://paiml.com/ont/derived/",
            "https://paiml.com/ont/inferred/",
            "https://ont.paiml.dev/v1alpha1/derived/",
            "https://ont.paiml.dev/v1alpha1/inferred/",
            "http://paiml.com/ns/derived#",
            "http://paiml.com/ns/inferred#",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let forbidden_predicates = [
            "http://www.w3.org/2000/01/rdf-schema#subClassOf",
            "https://ont.paiml.dev/v1alpha1/provedClaim",
            "https://paiml.com/ont/provedClaim",
            "https://ont.paiml.dev/v1alpha1/lean/sorryFree",
            "https://paiml.com/ont/lean/sorryFree",
            "https://ont.paiml.dev/v1alpha1/hf/humanApproved",
            "https://paiml.com/ont/hf/humanApproved",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let forbidden_base_classes = [
            "https://ont.paiml.dev/v1alpha1/Contract",
            "https://paiml.com/ont/Contract",
            "https://ont.paiml.dev/v1alpha1/Statement",
            "https://paiml.com/ont/Statement",
            "https://ont.paiml.dev/v1alpha1/hf/ApprovedRelease",
            "https://paiml.com/ont/hf/ApprovedRelease",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        Self {
            allowed_derived_prefixes,
            forbidden_predicates,
            forbidden_base_classes,
        }
    }
}

impl AuthorityPolicy {
    /// Check whether `iri` belongs to any declared derived/inferred namespace prefix.
    #[must_use]
    pub fn is_derived_iri(&self, iri: &str) -> bool {
        self.allowed_derived_prefixes
            .iter()
            .any(|prefix| iri.starts_with(prefix.as_str()))
    }

    /// Check whether `predicate` is explicitly forbidden (authoritative predicate, `rdfs:subClassOf`, or `sh:*`).
    #[must_use]
    pub fn is_forbidden_predicate(&self, predicate: &str) -> bool {
        predicate.starts_with("http://www.w3.org/ns/shacl#")
            || self.forbidden_predicates.contains(predicate)
    }

    /// Validate a concrete `(predicate_iri, optional_constant_object)` rule head against this policy (F10).
    ///
    /// # Errors
    /// Returns [`AfError`] with [`AfRefusalKind::UnauthorizedRuleHead`] or [`AfRefusalKind::TargetPredicateWrite`].
    pub fn validate_head(
        &self,
        predicate_iri: &str,
        object_iri: Option<&str>,
        target_read_predicates: &BTreeSet<String>,
        rule_id: &Term,
    ) -> Result<(), AfError> {
        if target_read_predicates.contains(predicate_iri) {
            return Err(AfError::new(
                AfRefusalKind::TargetPredicateWrite,
                format!("rule {rule_id} writes target-read predicate <{predicate_iri}>"),
            ));
        }
        if self.is_forbidden_predicate(predicate_iri) {
            return Err(AfError::new(
                AfRefusalKind::UnauthorizedRuleHead,
                format!(
                    "rule {rule_id} writes forbidden authoritative predicate <{predicate_iri}>"
                ),
            ));
        }
        if predicate_iri == RDF_TYPE {
            let Some(cls) = object_iri else {
                return Err(AfError::new(
                    AfRefusalKind::UnauthorizedRuleHead,
                    format!(
                        "rule {rule_id} writes rdf:type with non-constant object; must be a constant derived class IRI"
                    ),
                ));
            };
            if self.forbidden_base_classes.contains(cls) || !self.is_derived_iri(cls) {
                return Err(AfError::new(
                    AfRefusalKind::UnauthorizedRuleHead,
                    format!(
                        "rule {rule_id} writes rdf:type <{cls}> outside allowed derived class namespaces"
                    ),
                ));
            }
            return Ok(());
        }
        if !self.is_derived_iri(predicate_iri) {
            return Err(AfError::new(
                AfRefusalKind::UnauthorizedRuleHead,
                format!(
                    "rule {rule_id} writes predicate <{predicate_iri}> outside allowed derived namespaces"
                ),
            ));
        }
        Ok(())
    }
}

/// Canonical BLAKE3 blank node derived in a non-recursive DAG stratum (PVSHACL-002 F9).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CanonicalBnode {
    /// Deterministic label `af_<32 lowercase hex chars>` (128-bit BLAKE3 prefix).
    pub label: String,
    /// Deterministic 32-bit blank-node ID (high bit set to avoid low sequential collisions).
    pub id: u32,
}

impl CanonicalBnode {
    /// Convert to an in-memory [`Term::Blank`].
    #[must_use]
    pub const fn to_term(&self) -> Term {
        Term::Blank(self.id)
    }
}

fn update_len_prefixed(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn hash_term(hasher: &mut blake3::Hasher, term: &Term) {
    match term {
        Term::Blank(id) => {
            hasher.update(&[0u8]);
            hasher.update(&id.to_be_bytes());
        }
        Term::Iri(iri) => {
            hasher.update(&[1u8]);
            update_len_prefixed(hasher, iri.as_bytes());
        }
        Term::Literal {
            value,
            datatype,
            lang,
        } => {
            hasher.update(&[2u8]);
            update_len_prefixed(hasher, value.as_bytes());
            update_len_prefixed(hasher, datatype.as_bytes());
            match lang {
                Some(l) => {
                    hasher.update(&[1u8]);
                    update_len_prefixed(hasher, l.as_bytes());
                }
                None => {
                    hasher.update(&[0u8]);
                }
            }
        }
    }
}

/// Derive a canonical, cross-arch bit-identical blank node for a non-recursive DAG stratum (F9):
/// `BLAKE3(rule_iri, stratum, sorted_ground_bindings, template_slot)`.
#[must_use]
pub fn canonical_dag_bnode(
    rule_iri: &str,
    stratum: usize,
    sorted_ground_bindings: &BTreeMap<String, Term>,
    template_slot: &str,
) -> CanonicalBnode {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"PVSHACL-AF-DAG-BNODE-V1\0");
    update_len_prefixed(&mut hasher, rule_iri.as_bytes());
    hasher.update(&(stratum as u64).to_be_bytes());
    hasher.update(&(sorted_ground_bindings.len() as u64).to_be_bytes());
    for (var, term) in sorted_ground_bindings {
        update_len_prefixed(&mut hasher, var.as_bytes());
        hash_term(&mut hasher, term);
    }
    update_len_prefixed(&mut hasher, template_slot.as_bytes());
    let digest = hasher.finalize();
    let bytes = digest.as_bytes();
    let mut label = String::with_capacity(3 + 32);
    label.push_str("af_");
    for b in &bytes[..16] {
        use std::fmt::Write as _;
        let _ = write!(&mut label, "{b:02x}");
    }
    let id = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) | 0x8000_0000;
    CanonicalBnode { label, id }
}
